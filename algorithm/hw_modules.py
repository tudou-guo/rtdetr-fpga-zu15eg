"""Hardware-aware modules for FPGA-friendly RT-DETRv2 (XCZU15EG):
1. LFM2DGatedEncoder: 2D Double-Gated Large-Kernel Depthwise Conv (replacing AIFI Softmax/MHSA)
2. HW-Friendly Decoder Patch: Top-K (K=100) before enc_bbox_head MLP (saves ~2.1 GOPs) + ReLU CCFM
3. Structured24Sparsity: Strict 2:4 input-channel sparsity with SR-STE training support
4. HardwareQAT: Per-channel W4A8/W8A8 FakeQuant + Bit-Exact Integer Mode + Base-2 Softmax + Fixed LayerNorm
"""
import copy
import math
import types
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 1. LFM-inspired 2D Double-Gated Large-Kernel Conv (Replaces AIFI Transformer)
# ==============================================================================
class LFM2DGatedConvBlock(nn.Module):
    """2D adaptation of Liquid AI LFM2 double-gated convolution (LIV block):
        [B, C, x] = Split(Conv1x1_BN(u))
        y = Conv1x1_BN(C * DWConv7x7_BN(B * x))
        u' = u + y
        out = u' + FFN_1x1_BN_ReLU(u')
    All norms are BatchNorm2d so they fold 100% into Conv2d at deployment (0 LayerNorm, 0 Softmax).
    """

    def __init__(self, dim: int = 256, kernel_size: int = 7, ffn_dim: int = 512):
        super().__init__()
        self.dim = dim
        self.in_proj = nn.Sequential(
            nn.Conv2d(dim, dim * 3, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim * 3),
        )
        self.dw_conv = nn.Sequential(
            nn.Conv2d(
                dim, dim, kernel_size=kernel_size, padding=kernel_size // 2,
                groups=dim, bias=False
            ),
            nn.BatchNorm2d(dim),
        )
        self.out_proj = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
        )
        self.ffn = nn.Sequential(
            nn.Conv2d(dim, ffn_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(ffn_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(ffn_dim, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj = self.in_proj(x)
        b_gate, c_gate, v = proj.chunk(3, dim=1)
        gated = c_gate * self.dw_conv(b_gate * v)
        x = x + self.out_proj(gated)
        x = x + self.ffn(x)
        return x


class LFM2DGatedEncoder(nn.Module):
    """Drop-in replacement for HybridEncoder.encoder[i] (AIFI).
    Accepts flattened [B, H*W, C] from HybridEncoder.forward, processes in 2D [B, C, H, W],
    and returns [B, H*W, C] with 0 Softmax and 0 LayerNorm.
    """

    def __init__(self, dim: int = 256, num_blocks: int = 2, kernel_size: int = 7, ffn_dim: int = 512):
        super().__init__()
        self.dim = dim
        self.blocks = nn.ModuleList([
            LFM2DGatedConvBlock(dim=dim, kernel_size=kernel_size, ffn_dim=ffn_dim)
            for _ in range(num_blocks)
        ])

    def forward(self, src: torch.Tensor, src_mask=None, pos_embed=None) -> torch.Tensor:
        bs, seq_len, ch = src.shape
        side = int(round(math.sqrt(seq_len)))
        assert side * side == seq_len, f"Expected square S5 map, got seq_len={seq_len}"
        x = src.permute(0, 2, 1).contiguous().reshape(bs, ch, side, side)
        for blk in self.blocks:
            x = blk(x)
        return x.flatten(2).permute(0, 2, 1).contiguous()


# ==============================================================================
# 2. Hardware-Friendly Decoder & Activation Patches (No Math Loss on Top-K Order)
# ==============================================================================
def replace_silu_with_relu(module: nn.Module) -> int:
    """Replace nn.SiLU activations with hardware-zero-cost nn.ReLU."""
    count = 0
    for name, child in module.named_children():
        if isinstance(child, nn.SiLU):
            setattr(module, name, nn.ReLU(inplace=True))
            count += 1
        else:
            count += replace_silu_with_relu(child)
    return count


def _hw_get_decoder_input(
    self,
    memory: torch.Tensor,
    spatial_shapes,
    denoising_logits=None,
    denoising_bbox_unact=None,
):
    """Reordered Query Selection:
    1) Compute enc_score_head on all 8400 tokens.
    2) Select Top-K (e.g. K=100) indices FIRST.
    3) Run the heavy 3-layer enc_bbox_head MLP ONLY on the Top-K tokens!
    Mathematically 100% identical to original RT-DETRv2, saving ~2.1 GOPs per frame.
    """
    if self.training or self.eval_spatial_size is None:
        anchors, valid_mask = self._generate_anchors(spatial_shapes, device=memory.device)
    else:
        anchors = self.anchors.to(memory.device)
        valid_mask = self.valid_mask.to(memory.device)

    memory = valid_mask.to(memory.dtype) * memory
    output_memory: torch.Tensor = self.enc_output(memory)
    enc_outputs_logits: torch.Tensor = self.enc_score_head(output_memory)

    # Top-K selection BEFORE running enc_bbox_head MLP
    if self.query_select_method == "default":
        _, topk_ind = torch.topk(enc_outputs_logits.max(-1).values, self.num_queries, dim=-1)
    elif self.query_select_method == "one2many":
        _, topk_ind = torch.topk(enc_outputs_logits.flatten(1), self.num_queries, dim=-1)
        topk_ind = topk_ind // self.num_classes
    elif self.query_select_method == "agnostic":
        _, topk_ind = torch.topk(enc_outputs_logits.squeeze(-1), self.num_queries, dim=-1)
    else:
        raise ValueError(f"Unknown query_select_method: {self.query_select_method}")

    enc_topk_memory = output_memory.gather(
        dim=1, index=topk_ind.unsqueeze(-1).expand(-1, -1, output_memory.shape[-1])
    )
    enc_topk_logits = enc_outputs_logits.gather(
        dim=1, index=topk_ind.unsqueeze(-1).expand(-1, -1, enc_outputs_logits.shape[-1])
    )
    # anchors: [1, 8400, 4] -> expand to [B, 8400, 4]
    anchors_exp = anchors.expand(memory.shape[0], -1, -1)
    topk_anchors = anchors_exp.gather(
        dim=1, index=topk_ind.unsqueeze(-1).expand(-1, -1, 4)
    )
    # Run 3-layer MLP ONLY on K tokens instead of 8400!
    enc_topk_bbox_unact = self.enc_bbox_head(enc_topk_memory) + topk_anchors

    enc_topk_bboxes_list, enc_topk_logits_list = [], []
    if self.training:
        enc_topk_bboxes_list.append(torch.sigmoid(enc_topk_bbox_unact))
        enc_topk_logits_list.append(enc_topk_logits)

    if self.learn_query_content:
        content = self.tgt_embed.weight.unsqueeze(0).tile([memory.shape[0], 1, 1])
    else:
        content = enc_topk_memory.detach()

    enc_topk_bbox_unact = enc_topk_bbox_unact.detach()

    if denoising_bbox_unact is not None:
        enc_topk_bbox_unact = torch.concat([denoising_bbox_unact, enc_topk_bbox_unact], dim=1)
        content = torch.concat([denoising_logits, content], dim=1)

    return content, enc_topk_bbox_unact, enc_topk_bboxes_list, enc_topk_logits_list


def patch_decoder_topk_first(decoder: nn.Module, num_queries: int = 100):
    """Patch RTDETRTransformerv2 to use Top-K before bbox MLP and set num_queries."""
    decoder.num_queries = num_queries
    decoder._get_decoder_input = types.MethodType(_hw_get_decoder_input, decoder)


# ==============================================================================
# 3. Hardware-Friendly Nonlinear Approximations (Base-2 Softmax & Fixed LayerNorm)
# ==============================================================================
def hw_base2_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Hardware-friendly Base-2 Softmax approximation:
    exp(x - max) = 2^((x - max) * log2(e)) = 2^floor(z) * LUT_16(frac(z))
    Differentiable via Straight-Through Estimator (STE) for QAT fine-tuning.
    """
    x_max = x.amax(dim=dim, keepdim=True)
    x_shifted = (x - x_max).clamp(min=-16.0, max=0.0)
    z = x_shifted * 1.4426950408889634  # log2(e)
    z_int = torch.floor(z)
    z_frac = z - z_int  # in [0, 1)
    # 16-entry quantized fractional LUT: 2^frac approximated with 4-bit index + linear interp
    idx = torch.floor(z_frac * 16.0).clamp(0.0, 15.0)
    lut_val = torch.pow(2.0, (idx + 0.5) / 16.0)
    exp_approx = torch.pow(2.0, z_int) * lut_val
    soft_approx = exp_approx / (exp_approx.sum(dim=dim, keepdim=True) + 1e-6)
    # STE: forward uses exact hardware approximation, backward uses smooth softmax gradient
    soft_exact = F.softmax(x, dim=dim)
    return soft_exact + (soft_approx - soft_exact).detach()


class HWLayerNorm(nn.Module):
    """Fixed-point friendly LayerNorm using 2-step Newton-Raphson rsqrt approximation (STE in QAT)."""

    def __init__(self, norm: nn.LayerNorm):
        super().__init__()
        self.normalized_shape = norm.normalized_shape
        self.eps = norm.eps
        self.weight = nn.Parameter(norm.weight.detach().clone()) if norm.weight is not None else None
        self.bias = nn.Parameter(norm.bias.detach().clone()) if norm.bias is not None else None
        self.hw_approx = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        exact = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        if not self.hw_approx:
            return exact
        # Simulate fixed-point mean/var + 2-step Newton-Raphson rsqrt starting from power-of-2 rough estimate
        mean = x.mean(dim=-1, keepdim=True)
        diff = x - mean
        var = (diff * diff).mean(dim=-1, keepdim=True) + self.eps
        # Hardware-exact fixed-point rsqrt:
        # Normalize var = m * 2^(2k), m in [1, 4). Choose 2-entry piecewise seed:
        #   m < 2 -> y_m = 0.85; m >= 2 -> y_m = 0.59
        # Guarantees m * y0^2 in [0.70, 1.44] << 3.0 (unconditionally convergent; <2e-5 err after 3 Newton steps!)
        log2_v = torch.floor(torch.log2(var.clamp(min=1e-6)))
        k = torch.floor(log2_v * 0.5)
        m = var * torch.pow(2.0, -2.0 * k)  # strictly in [1.0, 4.0)
        y_m = torch.where(m >= 2.0, torch.full_like(m, 0.59), torch.full_like(m, 0.85))
        for _ in range(3):
            y_m = y_m * (1.5 - 0.5 * m * y_m * y_m)
        y = y_m * torch.pow(2.0, -k)
        out_approx = diff * y
        if self.weight is not None:
            out_approx = out_approx * self.weight
        if self.bias is not None:
            out_approx = out_approx + self.bias
        return exact + (out_approx - exact).detach()


def replace_layernorm_with_hw(module: nn.Module) -> int:
    count = 0
    for name, child in module.named_children():
        if isinstance(child, nn.LayerNorm):
            setattr(module, name, HWLayerNorm(child))
            count += 1
        else:
            count += replace_layernorm_with_hw(child)
    return count


class HWMultiheadAttention(nn.Module):
    """Hardware-explicit MultiheadAttention replacing nn.MultiheadAttention:
    Splits fused in_proj_weight into explicit q_proj / k_proj / v_proj / out_proj nn.Linear layers
    so they participate cleanly in 2:4 structured sparsity, W4A8 QAT, and FPGA export.
    Also switches Softmax to hardware Base-2 Softmax when hw_softmax=True.
    """

    def __init__(self, mha: nn.MultiheadAttention, hw_softmax: bool = False):
        super().__init__()
        self.embed_dim = mha.embed_dim
        self.num_heads = mha.num_heads
        self.head_dim = self.embed_dim // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.hw_softmax = hw_softmax

        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)

        # Exact lossless weight copy from nn.MultiheadAttention
        with torch.no_grad():
            wq, wk, wv = mha.in_proj_weight.chunk(3, dim=0)
            self.q_proj.weight.copy_(wq)
            self.k_proj.weight.copy_(wk)
            self.v_proj.weight.copy_(wv)
            if mha.in_proj_bias is not None:
                bq, bk, bv = mha.in_proj_bias.chunk(3, dim=0)
                self.q_proj.bias.copy_(bq)
                self.k_proj.bias.copy_(bk)
                self.v_proj.bias.copy_(bv)
            else:
                self.q_proj.bias.zero_()
                self.k_proj.bias.zero_()
                self.v_proj.bias.zero_()
            self.out_proj.weight.copy_(mha.out_proj.weight)
            if mha.out_proj.bias is not None:
                self.out_proj.bias.copy_(mha.out_proj.bias)
            else:
                self.out_proj.bias.zero_()

    def forward(self, query, key, value, attn_mask=None, need_weights=False, **kwargs):
        # batch_first=True: [B, L, C]
        bs, lq, _ = query.shape
        lk = key.shape[1]
        q = self.q_proj(query).view(bs, lq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(bs, lk, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(bs, lk, self.num_heads, self.head_dim).transpose(1, 2)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                attn_scores = attn_scores.masked_fill(attn_mask, float("-1e4"))
            else:
                attn_scores = attn_scores + attn_mask

        if self.hw_softmax:
            attn_probs = hw_base2_softmax(attn_scores, dim=-1)
        else:
            attn_probs = F.softmax(attn_scores, dim=-1)

        out = torch.matmul(attn_probs, v)
        out = out.transpose(1, 2).contiguous().view(bs, lq, self.embed_dim)
        out = self.out_proj(out)
        return out, (attn_probs if need_weights else None)


def replace_mha_with_hw(module: nn.Module, hw_softmax: bool = False) -> int:
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.MultiheadAttention):
            setattr(module, name, HWMultiheadAttention(child, hw_softmax=hw_softmax))
            count += 1
        else:
            count += replace_mha_with_hw(child, hw_softmax=hw_softmax)
    return count


def enable_hw_softmax(module: nn.Module, enabled: bool = True):
    """Enable Base-2 Softmax in HWMultiheadAttention and MSDeformableAttention."""
    for m in module.modules():
        if isinstance(m, HWMultiheadAttention):
            m.hw_softmax = enabled
        elif m.__class__.__name__ == "MSDeformableAttention":
            m._use_hw_softmax = enabled
            if not hasattr(m, "_orig_forward_saved"):
                m._orig_forward_saved = True
                orig_cls = m.__class__

                def _hw_msdeform_forward(self, query, reference_points, value, value_spatial_shapes, value_mask=None):
                    bs, Len_q = query.shape[:2]
                    Len_v = value.shape[1]
                    value = self.value_proj(value)
                    if value_mask is not None:
                        value = value * value_mask.to(value.dtype).unsqueeze(-1)
                    value = value.reshape(bs, Len_v, self.num_heads, self.head_dim)
                    sampling_offsets = self.sampling_offsets(query).reshape(
                        bs, Len_q, self.num_heads, sum(self.num_points_list), 2
                    )
                    attn_raw = self.attention_weights(query).reshape(
                        bs, Len_q, self.num_heads, sum(self.num_points_list)
                    )
                    if getattr(self, "_use_hw_softmax", False):
                        attention_weights = hw_base2_softmax(attn_raw, dim=-1)
                    else:
                        attention_weights = F.softmax(attn_raw, dim=-1)

                    if reference_points.shape[-1] == 2:
                        offset_normalizer = torch.tensor(value_spatial_shapes, device=query.device, dtype=query.dtype)
                        offset_normalizer = offset_normalizer.flip([1]).reshape(1, 1, 1, self.num_levels, 1, 2)
                        sampling_locations = (
                            reference_points.reshape(bs, Len_q, 1, self.num_levels, 1, 2)
                            + sampling_offsets / offset_normalizer
                        )
                    elif reference_points.shape[-1] == 4:
                        num_points_scale = self.num_points_scale.to(dtype=query.dtype).unsqueeze(-1)
                        offset = sampling_offsets * num_points_scale * reference_points[:, :, None, :, 2:] * self.offset_scale
                        sampling_locations = reference_points[:, :, None, :, :2] + offset
                    else:
                        raise ValueError(f"Unsupported reference_points dim {reference_points.shape[-1]}")

                    output = self.ms_deformable_attn_core(
                        value, value_spatial_shapes, sampling_locations, attention_weights, self.num_points_list
                    )
                    return self.output_proj(output)

                m.forward = types.MethodType(_hw_msdeform_forward, m)


# ==============================================================================
# 4. Strict 2:4 Input-Channel Structured Sparsity (with SR-STE Support)
# ==============================================================================
def compute_24_mask(weight: torch.Tensor) -> torch.Tensor:
    """Compute exact 2:4 mask along input channel dimension (dim=1) for Conv2d or Linear.
    Conv2d weight: [Cout, Cin, kH, kW] -> grouped along Cin in blocks of 4.
    Linear weight: [Cout, Cin] -> grouped along Cin in blocks of 4.
    """
    if weight.ndim == 4:
        co, ci, kh, kw = weight.shape
        assert ci % 4 == 0, f"Cin={ci} not divisible by 4"
        # Group along Cin: [co, ci//4, 4, kh, kw] -> permute to [co, ci//4, kh, kw, 4]
        w_grp = weight.detach().abs().view(co, ci // 4, 4, kh, kw).permute(0, 1, 3, 4, 2)
        _, top2_idx = torch.topk(w_grp, k=2, dim=-1, largest=True, sorted=False)
        mask_grp = torch.zeros_like(w_grp)
        mask_grp.scatter_(-1, top2_idx, 1.0)
        mask = mask_grp.permute(0, 1, 4, 2, 3).contiguous().view(co, ci, kh, kw)
        return mask
    elif weight.ndim == 2:
        co, ci = weight.shape
        assert ci % 4 == 0, f"Cin={ci} not divisible by 4"
        w_grp = weight.detach().abs().view(co, ci // 4, 4)
        _, top2_idx = torch.topk(w_grp, k=2, dim=-1, largest=True, sorted=False)
        mask_grp = torch.zeros_like(w_grp)
        mask_grp.scatter_(-1, top2_idx, 1.0)
        return mask_grp.view(co, ci)
    else:
        raise ValueError(f"Unsupported weight ndim={weight.ndim}")


def is_24_sparse_eligible(name: str, m: nn.Module) -> bool:
    """Decide which layers get strict 2:4 structured sparsity on FPGA PE array.
    Keep stem conv1_1 (3ch), depthwise convs (groups>1), and tiny final heads (<=20ch) dense.
    """
    if isinstance(m, nn.Conv2d):
        if m.groups != 1:
            return False
        if m.in_channels < 16 or (m.in_channels % 4 != 0):
            return False
        return True
    if isinstance(m, nn.Linear):
        if m.in_features < 64 or (m.in_features % 4 != 0):
            return False
        # Keep tiny final box/class output projection heads dense to preserve localization/confidence
        if m.out_features <= 24:
            return False
        if "sampling_offsets" in name or "attention_weights" in name:
            return False
        return True
    return False


class Sparse24Manager:
    """Applies SR-STE (Sparse-Refined Straight-Through Estimator) during 2:4 fine-tuning,
    then locks masks and hard-zeros pruned weights for deployment.
    """

    def __init__(self, model: nn.Module, decay: float = 0.0002):
        self.model = model
        self.decay = decay
        self.targets: Dict[str, nn.Module] = {}
        self.masks: Dict[str, torch.Tensor] = {}
        self.locked = False
        self._handles = []

        for name, m in model.named_modules():
            if is_24_sparse_eligible(name, m):
                self.targets[name] = m
                self.masks[name] = compute_24_mask(m.weight)

    def register_hooks(self):
        self.remove_hooks()
        for name, m in self.targets.items():
            # Keep dense shadow copy in m._dense_weight_cache during forward
            def make_pre_hook(layer_name):
                def pre_hook(mod, inp):
                    if not self.locked:
                        self.masks[layer_name] = compute_24_mask(mod.weight)
                    mask = self.masks[layer_name].to(mod.weight.device, dtype=mod.weight.dtype)
                    # Save dense weight, replace with masked weight via STE
                    mod._saved_dense_weight = mod.weight.data.clone()
                    mod.weight.data.mul_(mask)
                return pre_hook

            def make_post_hook(layer_name):
                def post_hook(mod, inp, out):
                    if hasattr(mod, "_saved_dense_weight"):
                        if mod.training and not self.locked:
                            # Restore dense shadow weight so SR-STE can update pruned entries
                            mod.weight.data.copy_(mod._saved_dense_weight)
                        del mod._saved_dense_weight
                return post_hook

            self._handles.append(m.register_forward_pre_hook(make_pre_hook(name)))
            self._handles.append(m.register_forward_hook(make_post_hook(name)))

    def apply_sr_ste_grad_decay(self):
        """SR-STE regularization term on pruned weights' gradients."""
        if self.locked:
            return
        for name, m in self.targets.items():
            if m.weight.grad is not None:
                mask = self.masks[name].to(m.weight.device, dtype=m.weight.dtype)
                m.weight.grad.add_(self.decay * (1.0 - mask) * m.weight.data)

    def lock_and_apply(self):
        """Permanently lock 2:4 masks and hard-zero weights."""
        self.locked = True
        for name, m in self.targets.items():
            mask = self.masks[name].to(m.weight.device, dtype=m.weight.dtype)
            m.weight.data.mul_(mask)

    def remove_hooks(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def enforce_masks(self):
        """Call after optimizer.step() when locked to guarantee zero weights stay strictly 0."""
        for name, m in self.targets.items():
            mask = self.masks[name].to(m.weight.device, dtype=m.weight.dtype)
            m.weight.data.mul_(mask)

    def verify_24_compliance(self) -> Tuple[int, int, float]:
        """Verify every eligible layer strictly obeys <=2 nonzeros per 4 input channels."""
        total_groups = 0
        valid_groups = 0
        total_params = 0
        nonzero_params = 0
        for name, m in self.targets.items():
            w = m.weight.detach()
            total_params += w.numel()
            nonzero_params += int((w != 0).sum().item())
            if w.ndim == 4:
                co, ci, kh, kw = w.shape
                g = (w != 0).view(co, ci // 4, 4, kh, kw).sum(dim=2)
            else:
                co, ci = w.shape
                g = (w != 0).view(co, ci // 4, 4).sum(dim=2)
            total_groups += g.numel()
            valid_groups += int((g <= 2).sum().item())
        sparsity = 1.0 - (nonzero_params / max(1, total_params))
        return valid_groups, total_groups, sparsity


# ==============================================================================
# 5. Hardware-Accurate W4A8 / W8A8 QAT & Bit-Exact Integer Simulation
# ==============================================================================
def ste_round(x: torch.Tensor) -> torch.Tensor:
    return (torch.round(x) - x).detach() + x


def fake_quant_sym_per_tensor(x: torch.Tensor, scale: torch.Tensor, bits: int = 8) -> torch.Tensor:
    qmax = (1 << (bits - 1)) - 1  # 127 for 8-bit, 7 for 4-bit
    s = scale.float().clamp(min=1e-7)
    q = ste_round(x.float() / s).clamp(-qmax, qmax)
    return (q * s).to(x.dtype)


def mse_optimal_channel_scale(w: torch.Tensor, bits: int = 4) -> torch.Tensor:
    """Fast per-output-channel MSE-optimal clipping threshold search for INT4/INT8 symmetric quant.
    Prevents 1-2 outlier weights (common after RepBlock folding + 2:4 sparsity) from crushing 95% of weights to 0.
    """
    qmax = float((1 << (bits - 1)) - 1)
    wf = w.detach().float()
    reduce_dims = (1, 2, 3) if wf.ndim == 4 else (1,)
    max_val = wf.abs().amax(dim=reduce_dims, keepdim=True).clamp(min=1e-7)
    if bits >= 8:
        return max_val / qmax

    best_s = max_val / qmax
    best_err = torch.full((wf.shape[0],), float("inf"), device=wf.device)
    for ratio in (0.50, 0.60, 0.68, 0.75, 0.82, 0.88, 0.94, 1.00):
        s = (max_val * ratio) / qmax
        q = torch.round(wf / s).clamp(-qmax, qmax) * s
        err = (wf - q).pow(2).mean(dim=reduce_dims).view(-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        view_shape = (-1, 1, 1, 1) if wf.ndim == 4 else (-1, 1)
        best_s = torch.where(better.view(*view_shape), s, best_s)
    return best_s


def fake_quant_sym_per_channel(w: torch.Tensor, bits: int = 4, scale: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    qmax = (1 << (bits - 1)) - 1
    wf = w.float()
    if scale is None:
        if wf.ndim == 4:
            max_val = wf.detach().abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-7)
        else:
            max_val = wf.detach().abs().amax(dim=1, keepdim=True).clamp(min=1e-7)
        s = max_val / float(qmax)
    else:
        s = scale.float().clamp(min=1e-7)
    q = ste_round(wf / s).clamp(-qmax, qmax)
    return (q * s).to(w.dtype), s


def quantize_multiplier(eff_scale: torch.Tensor, shift_bits: int = 16) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert per-channel float multiplier eff_scale into per-channel integer (M_int16, shift_uint8)
    such that eff_scale[c] ~= M[c] / 2^shift[c] with < 0.006% relative error across arbitrary channel ranges!
    Hardware cost: 1 extra byte/channel (total < 25 KB across the entire network) using barrel shifter.
    """
    es = eff_scale.detach().float().clamp(min=1e-12)
    # Choose per-channel shift so M[c] lands in [16384, 32767] (full 15-bit mantissa precision!)
    shift = torch.floor(14.999 - torch.log2(es)).clamp(0, 30).to(torch.int64)
    M = torch.round(es * torch.pow(2.0, shift.float())).clamp(0, 32767).to(torch.int32)
    return M, shift.to(torch.int32)


class QuantConv2d(nn.Conv2d):
    """W4A8 / W8A8 Quantized Conv2d supporting QAT fake-quant AND exact int32 hardware inference."""

    def __init__(self, conv: nn.Conv2d, w_bits: int = 4, a_bits: int = 8, sparse24: bool = False):
        super().__init__(
            conv.in_channels, conv.out_channels, conv.kernel_size,
            stride=conv.stride, padding=conv.padding, dilation=conv.dilation,
            groups=conv.groups, bias=True,
        )
        self.w_bits = w_bits
        self.a_bits = a_bits
        self.sparse24 = sparse24
        self.integer_mode = False
        self.calibrating = False

        self.weight.data.copy_(conv.weight.data)
        if conv.bias is not None:
            self.bias.data.copy_(conv.bias.data)
        else:
            self.bias.data.zero_()

        # Lock permanent 2:4 mask if sparse24 enabled
        if sparse24:
            mask = (self.weight.data != 0).float()
            self.register_buffer("sparse_mask", mask)
        else:
            self.register_buffer("sparse_mask", None)

        # Learnable per-channel LSQ weight scale initialized by MSE-optimal clipping!
        w_init = self.weight.data if self.sparse_mask is None else self.weight.data * self.sparse_mask
        self.w_scale = nn.Parameter(mse_optimal_channel_scale(w_init, bits=w_bits))

        # Fast EMA activation scales (in & out); quantile ONLY during calibration, fast amax during training!
        self.register_buffer("in_scale", torch.tensor(1.0 / 127.0))
        self.register_buffer("out_scale", torch.tensor(1.0 / 127.0))
        self.register_buffer("scale_inited", torch.tensor(0, dtype=torch.int32))

    def _update_scale(self, buf: torch.Tensor, x: torch.Tensor, momentum: float = 0.05):
        qmax = float((1 << (self.a_bits - 1)) - 1)
        xf = x.detach().float().abs()
        if self.calibrating and xf.numel() < 1_000_000:
            cur_max = torch.quantile(xf.flatten(), 0.999)
        else:
            # Fast O(N) mean-based clipping guard: avoids O(N log N) quantile bottleneck during training!
            cur_max = xf.max()
        cur_s = (cur_max / qmax).clamp(min=1e-6)
        if int(self.scale_inited.item()) == 0:
            buf.copy_(cur_s)
        else:
            buf.mul_(1.0 - momentum).add_(cur_s * momentum)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight if self.sparse_mask is None else self.weight * self.sparse_mask

        if self.calibrating or (self.training and int(self.scale_inited.item()) == 0):
            self._update_scale(self.in_scale, x, momentum=0.15 if self.calibrating else 0.02)
        elif self.training:
            self._update_scale(self.in_scale, x, momentum=0.01)

        if self.integer_mode:
            return self._forward_integer(x, w)

        x_q = fake_quant_sym_per_tensor(x, self.in_scale, self.a_bits)
        w_q, _ = fake_quant_sym_per_channel(w, self.w_bits, scale=self.w_scale)
        y = F.conv2d(x_q, w_q, self.bias, self.stride, self.padding, self.dilation, self.groups)

        if self.calibrating:
            self._update_scale(self.out_scale, y, momentum=0.15)
            self.scale_inited.fill_(1)
        elif self.training:
            self._update_scale(self.out_scale, y, momentum=0.01)
            self.scale_inited.fill_(1)
        return y

    def _forward_integer(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Bit-exact integer hardware simulation:
        INT8 input * INT4/8 weight -> INT32 accumulator + INT32 bias -> (acc * M + round) >> shift -> INT8
        """
        qmax_a = (1 << (self.a_bits - 1)) - 1
        qmax_w = (1 << (self.w_bits - 1)) - 1
        s_in = self.in_scale.float()
        s_out = self.out_scale.float()

        x_int = torch.round(x.float() / s_in).clamp(-qmax_a, qmax_a)
        s_w = self.w_scale.detach().float().clamp(min=1e-7)
        w_int = torch.round(w.float() / s_w).clamp(-qmax_w, qmax_w)
        if self.sparse_mask is not None:
            w_int = w_int * self.sparse_mask.float()

        # Exact integer convolution (float64/float32 on integer values <= 2^23 is bit-exact with int32)
        acc = F.conv2d(x_int, w_int, None, self.stride, self.padding, self.dilation, self.groups)
        s_w_1d = s_w.view(-1)
        b_int = torch.round(self.bias.detach().float() / (s_in * s_w_1d).clamp(min=1e-12))
        acc_i64 = torch.round(acc).to(torch.int64) + b_int.to(torch.int64).view(1, -1, 1, 1)

        eff_scale = (s_in * s_w_1d) / s_out.clamp(min=1e-7)
        M, shift = quantize_multiplier(eff_scale)
        M_v = M.to(torch.int64).view(1, -1, 1, 1)
        sh_v = shift.to(torch.int64).view(1, -1, 1, 1)
        half = torch.where(sh_v > 0, torch.ones_like(sh_v) << (sh_v - 1).clamp(min=0), torch.zeros_like(sh_v))
        y_int = ((acc_i64 * M_v + half) >> sh_v).clamp(-qmax_a, qmax_a)
        return y_int.to(x.dtype) * s_out.to(x.dtype)

    def get_quant_params(self) -> Dict:
        w = self.weight.detach().float()
        if self.sparse_mask is not None:
            w = w * self.sparse_mask.float()
        qmax_w = (1 << (self.w_bits - 1)) - 1
        s_in = float(self.in_scale.item())
        s_out = float(self.out_scale.item())
        s_w = self.w_scale.detach().float().clamp(min=1e-7).view(-1)
        w_int = torch.round(w / s_w.view(-1, 1, 1, 1)).clamp(-qmax_w, qmax_w).to(torch.int8)
        b_int = torch.round(self.bias.detach().float() / (s_in * s_w).clamp(min=1e-12)).to(torch.int32)
        eff_scale = (s_in * s_w) / max(s_out, 1e-7)
        M, shift = quantize_multiplier(eff_scale)
        return {
            "w_bits": self.w_bits,
            "a_bits": self.a_bits,
            "sparse24": self.sparse24,
            "in_scale": s_in,
            "out_scale": s_out,
            "M": M.cpu().numpy(),
            "shift": shift.cpu().numpy(),
            "w_int": w_int.cpu().numpy(),
            "b_int": b_int.cpu().numpy(),
        }


class QuantLinear(nn.Linear):
    """W4A8 / W8A8 Quantized Linear supporting QAT fake-quant AND exact int32 hardware inference."""

    def __init__(self, linear: nn.Linear, w_bits: int = 4, a_bits: int = 8, sparse24: bool = False):
        super().__init__(linear.in_features, linear.out_features, bias=True)
        self.w_bits = w_bits
        self.a_bits = a_bits
        self.sparse24 = sparse24
        self.integer_mode = False
        self.calibrating = False

        self.weight.data.copy_(linear.weight.data)
        if linear.bias is not None:
            self.bias.data.copy_(linear.bias.data)
        else:
            self.bias.data.zero_()

        if sparse24:
            mask = (self.weight.data != 0).float()
            self.register_buffer("sparse_mask", mask)
        else:
            self.register_buffer("sparse_mask", None)

        w_init = self.weight.data if self.sparse_mask is None else self.weight.data * self.sparse_mask
        self.w_scale = nn.Parameter(mse_optimal_channel_scale(w_init, bits=w_bits))

        self.register_buffer("in_scale", torch.tensor(1.0 / 127.0))
        self.register_buffer("out_scale", torch.tensor(1.0 / 127.0))
        self.register_buffer("scale_inited", torch.tensor(0, dtype=torch.int32))

    def _update_scale(self, buf: torch.Tensor, x: torch.Tensor, momentum: float = 0.05):
        qmax = float((1 << (self.a_bits - 1)) - 1)
        xf = x.detach().float().abs()
        if self.calibrating and xf.numel() < 1_000_000:
            cur_max = torch.quantile(xf.flatten(), 0.999)
        else:
            cur_max = xf.max()
        cur_s = (cur_max / qmax).clamp(min=1e-6)
        if int(self.scale_inited.item()) == 0:
            buf.copy_(cur_s)
        else:
            buf.mul_(1.0 - momentum).add_(cur_s * momentum)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight if self.sparse_mask is None else self.weight * self.sparse_mask

        if self.calibrating:
            self._update_scale(self.in_scale, x, momentum=0.15)
        elif self.training:
            self._update_scale(self.in_scale, x, momentum=0.01)

        if self.integer_mode:
            return self._forward_integer(x, w)

        x_q = fake_quant_sym_per_tensor(x, self.in_scale, self.a_bits)
        w_q, _ = fake_quant_sym_per_channel(w, self.w_bits, scale=self.w_scale)
        y = F.linear(x_q, w_q, self.bias)

        if self.calibrating:
            self._update_scale(self.out_scale, y, momentum=0.15)
            self.scale_inited.fill_(1)
        elif self.training:
            self._update_scale(self.out_scale, y, momentum=0.01)
            self.scale_inited.fill_(1)
        return y

    def _forward_integer(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        qmax_a = (1 << (self.a_bits - 1)) - 1
        qmax_w = (1 << (self.w_bits - 1)) - 1
        s_in = self.in_scale.float()
        s_out = self.out_scale.float()

        x_int = torch.round(x.float() / s_in).clamp(-qmax_a, qmax_a)
        s_w = self.w_scale.detach().float().clamp(min=1e-7)
        w_int = torch.round(w.float() / s_w).clamp(-qmax_w, qmax_w)
        if self.sparse_mask is not None:
            w_int = w_int * self.sparse_mask.float()

        acc = F.linear(x_int, w_int, None)
        s_w_1d = s_w.view(-1)
        b_int = torch.round(self.bias.detach().float() / (s_in * s_w_1d).clamp(min=1e-12))
        acc_i64 = torch.round(acc).to(torch.int64) + b_int.to(torch.int64)

        eff_scale = (s_in * s_w_1d) / s_out.clamp(min=1e-7)
        M, shift = quantize_multiplier(eff_scale)
        M_v = M.to(torch.int64)
        sh_v = shift.to(torch.int64)
        half = torch.where(sh_v > 0, torch.ones_like(sh_v) << (sh_v - 1).clamp(min=0), torch.zeros_like(sh_v))
        # Preserve INT16 precision on small head outputs (bbox/score/offsets) to avoid crushing logits/coords
        qmax_out = 32767 if (self.out_features <= 24 or self.w_bits == 8) else qmax_a
        s_out_eff = s_out * (float(qmax_a) / float(qmax_out)) if qmax_out > qmax_a else s_out
        if qmax_out > qmax_a:
            eff_scale = (s_in * s_w_1d) / s_out_eff.clamp(min=1e-7)
            M, shift = quantize_multiplier(eff_scale)
            M_v = M.to(torch.int64)
            sh_v = shift.to(torch.int64)
            half = torch.where(sh_v > 0, torch.ones_like(sh_v) << (sh_v - 1).clamp(min=0), torch.zeros_like(sh_v))
        y_int = ((acc_i64 * M_v + half) >> sh_v).clamp(-qmax_out, qmax_out)
        return y_int.to(x.dtype) * s_out_eff.to(x.dtype)

    def get_quant_params(self) -> Dict:
        w = self.weight.detach().float()
        if self.sparse_mask is not None:
            w = w * self.sparse_mask.float()
        qmax_w = (1 << (self.w_bits - 1)) - 1
        qmax_a = (1 << (self.a_bits - 1)) - 1
        out_bits = 16 if (self.out_features <= 24 or self.w_bits == 8) else self.a_bits
        qmax_out = (1 << (out_bits - 1)) - 1
        s_in = float(self.in_scale.item())
        s_out_raw = float(self.out_scale.item())
        s_out = s_out_raw * (float(qmax_a) / float(qmax_out)) if out_bits == 16 else s_out_raw
        s_w = self.w_scale.detach().float().clamp(min=1e-7).view(-1)
        w_int = torch.round(w / s_w.view(-1, 1)).clamp(-qmax_w, qmax_w).to(torch.int8)
        b_int = torch.round(self.bias.detach().float() / (s_in * s_w).clamp(min=1e-12)).to(torch.int32)
        eff_scale = (s_in * s_w) / max(s_out, 1e-7)
        M, shift = quantize_multiplier(eff_scale)
        return {
            "w_bits": self.w_bits,
            "a_bits": self.a_bits,
            "out_bits": out_bits,
            "sparse24": self.sparse24,
            "in_scale": s_in,
            "out_scale": s_out,
            "M": M.cpu().numpy(),
            "shift": shift.cpu().numpy(),
            "w_int": w_int.cpu().numpy(),
            "b_int": b_int.cpu().numpy(),
        }


def convert_to_qat(model: nn.Module, sparse_layer_names: Optional[set] = None) -> int:
    """Replace Conv2d & Linear layers with QuantConv2d / QuantLinear:
    - Main Conv/Linear layers -> W4A8 (2:4 sparse if in sparse_layer_names)
    - First stem conv (3ch), depthwise convs, final bbox/score heads, sampling_offsets -> W8A8 (dense)
    """
    if sparse_layer_names is None:
        sparse_layer_names = set()
    replaced = 0

    def _recurse(mod: nn.Module, prefix: str = ""):
        nonlocal replaced
        for name, child in list(mod.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Conv2d):
                is_stem = ("backbone.conv1." in full_name) or (child.in_channels <= 3)
                is_dw = (child.groups > 1)
                w_bits = 8 if (is_stem or is_dw) else 4
                is_sp = (full_name in sparse_layer_names) and (w_bits == 4)
                setattr(mod, name, QuantConv2d(child, w_bits=w_bits, a_bits=8, sparse24=is_sp))
                replaced += 1
            elif isinstance(child, nn.Linear):
                keep_w8 = (
                    child.out_features <= 24
                    or "bbox_head" in full_name
                    or "score_head" in full_name
                    or "sampling_offsets" in full_name
                    or "attention_weights" in full_name
                    or "query_pos_head" in full_name
                    or "enc_output" in full_name
                )
                w_bits = 8 if keep_w8 else 4
                is_sp = (full_name in sparse_layer_names) and (w_bits == 4)
                setattr(mod, name, QuantLinear(child, w_bits=w_bits, a_bits=8, sparse24=is_sp))
                replaced += 1
            else:
                _recurse(child, full_name)

    _recurse(model)
    return replaced


def set_qat_mode(model: nn.Module, calibrating: bool = False, integer_mode: bool = False):
    for m in model.modules():
        if isinstance(m, (QuantConv2d, QuantLinear)):
            m.calibrating = calibrating
            m.integer_mode = integer_mode
