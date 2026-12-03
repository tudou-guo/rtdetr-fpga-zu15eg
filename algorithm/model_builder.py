"""Model builder, COCO80->VOC20 head transfer, Conv+BN/RepVGG folding, and hardware profiler."""
import copy
import json
import os
import sys
import types
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

# Add official RT-DETRv2 repo to sys.path (clone https://github.com/lyuwenyu/RT-DETR.git into third_party/RT-DETR)
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RTDETR_REPO = os.environ.get(
    "RTDETR_REPO", os.path.join(REPO_ROOT, "third_party", "RT-DETR", "rtdetrv2_pytorch")
)
if not os.path.isdir(RTDETR_REPO):
    raise FileNotFoundError(
        f"Upstream RT-DETR repository not found at '{RTDETR_REPO}'. "
        "Please run: git clone https://github.com/lyuwenyu/RT-DETR.git third_party/RT-DETR "
        "(or set the RTDETR_REPO environment variable)."
    )
if RTDETR_REPO not in sys.path:
    sys.path.insert(0, RTDETR_REPO)

# Stub optional faster_coco_eval used only by unused third_party dataset modules
class _DummyMod(types.ModuleType):
    def __getattr__(self, item):
        if item.startswith("__") and item.endswith("__"):
            raise AttributeError(item)
        return type(f"_Stub_{item}", (), {})

for _mod_name in (
    "faster_coco_eval",
    "faster_coco_eval.utils",
    "faster_coco_eval.utils.pytorch",
    "faster_coco_eval.core",
    "faster_coco_eval.core.mask",
    "faster_coco_eval.core.faster_eval_api",
    "faster_coco_eval.extra",
):
    if _mod_name not in sys.modules:
        _dm = _DummyMod(_mod_name)
        _dm.__path__ = []
        sys.modules[_mod_name] = _dm
        if "." in _mod_name:
            _p, _c = _mod_name.rsplit(".", 1)
            setattr(sys.modules[_p], _c, _dm)

from src.nn.backbone.presnet import PResNet
from src.zoo.rtdetr.hybrid_encoder import HybridEncoder
from src.zoo.rtdetr.rtdetr import RTDETR
from src.zoo.rtdetr.rtdetrv2_decoder import RTDETRTransformerv2
from src.zoo.rtdetr.rtdetrv2_criterion import RTDETRCriterionv2
from src.zoo.rtdetr.matcher import HungarianMatcher

from hw_modules import (
    LFM2DGatedEncoder,
    QuantConv2d,
    QuantLinear,
    patch_decoder_topk_first,
    replace_mha_with_hw,
    replace_silu_with_relu,
)


def build_rtdetrv2_r18_voc(
    num_classes: int = 20,
    num_queries: int = 100,
    eval_spatial_size: Tuple[int, int] = (640, 640),
    use_lfm_encoder: bool = False,
    relu_ccfm: bool = False,
    topk_first: bool = True,
    explicit_mha: bool = True,
) -> RTDETR:
    backbone = PResNet(
        depth=18,
        variant="d",
        num_stages=4,
        return_idx=[1, 2, 3],
        act="relu",
        freeze_at=-1,
        freeze_norm=False,
        pretrained=False,
    )
    encoder = HybridEncoder(
        in_channels=[128, 256, 512],
        feat_strides=[8, 16, 32],
        hidden_dim=256,
        nhead=8,
        dim_feedforward=1024,
        dropout=0.0,
        enc_act="gelu",
        use_encoder_idx=[2],
        num_encoder_layers=1,
        expansion=0.5,
        depth_mult=1.0,
        act="relu" if relu_ccfm else "silu",
        eval_spatial_size=list(eval_spatial_size),
        version="v2",
    )
    if use_lfm_encoder:
        encoder.encoder[0] = LFM2DGatedEncoder(dim=256, num_blocks=2, kernel_size=7, ffn_dim=512)

    decoder = RTDETRTransformerv2(
        num_classes=num_classes,
        hidden_dim=256,
        num_queries=num_queries,
        feat_channels=[256, 256, 256],
        feat_strides=[8, 16, 32],
        num_levels=3,
        num_points=[4, 4, 4],
        nhead=8,
        num_layers=3,
        dim_feedforward=1024,
        dropout=0.0,
        activation="relu",
        num_denoising=100,
        label_noise_ratio=0.5,
        box_noise_scale=1.0,
        eval_spatial_size=list(eval_spatial_size),
        eval_idx=-1,
        cross_attn_method="discrete",
        query_select_method="default",
    )
    if topk_first:
        patch_decoder_topk_first(decoder, num_queries=num_queries)
    if explicit_mha:
        replace_mha_with_hw(decoder, hw_softmax=False)

    model = RTDETR(backbone=backbone, encoder=encoder, decoder=decoder)
    return model


def build_criterion(num_classes: int = 20) -> RTDETRCriterionv2:
    matcher = HungarianMatcher(
        weight_dict={"cost_class": 2, "cost_bbox": 5, "cost_giou": 2},
        alpha=0.25,
        gamma=2.0,
    )
    criterion = RTDETRCriterionv2(
        matcher=matcher,
        weight_dict={"loss_vfl": 1, "loss_bbox": 5, "loss_giou": 2},
        losses=["vfl", "boxes"],
        alpha=0.75,
        gamma=2.0,
        num_classes=num_classes,
    )
    return criterion


def load_coco_pretrained_to_voc(
    model: RTDETR,
    coco_ckpt_path: str,
    class_mapping_json: str,
) -> Tuple[int, int]:
    """Load official COCO-80 rtdetrv2_r18vd_dsp checkpoint into a VOC-20 model,
    precisely slicing all 80-class heads to their matching VOC-20 indices for near-zero cold start!
    Also handles split HWMultiheadAttention weights transparently.
    """
    with open(class_mapping_json, "r", encoding="utf-8") as f:
        mapping = json.load(f)
    voc_to_coco80 = torch.tensor(mapping["voc_to_coco80"], dtype=torch.long)

    ckpt = torch.load(coco_ckpt_path, map_location="cpu", weights_only=False)
    if "ema" in ckpt and "module" in ckpt["ema"]:
        src_sd = ckpt["ema"]["module"]
    elif "model" in ckpt:
        src_sd = ckpt["model"]
    else:
        src_sd = ckpt

    # Expand fused nn.MultiheadAttention keys if destination uses HWMultiheadAttention
    expanded_sd = {}
    for k, v in src_sd.items():
        if k.endswith(".self_attn.in_proj_weight"):
            prefix = k[:-len("in_proj_weight")]
            wq, wk, wv = v.chunk(3, dim=0)
            expanded_sd[prefix + "q_proj.weight"] = wq
            expanded_sd[prefix + "k_proj.weight"] = wk
            expanded_sd[prefix + "v_proj.weight"] = wv
            expanded_sd[k] = v
        elif k.endswith(".self_attn.in_proj_bias"):
            prefix = k[:-len("in_proj_bias")]
            bq, bk, bv = v.chunk(3, dim=0)
            expanded_sd[prefix + "q_proj.bias"] = bq
            expanded_sd[prefix + "k_proj.bias"] = bk
            expanded_sd[prefix + "v_proj.bias"] = bv
            expanded_sd[k] = v
        else:
            expanded_sd[k] = v

    dst_sd = model.state_dict()
    loaded = 0
    sliced = 0
    skipped = []

    for k, dst_t in dst_sd.items():
        if k not in expanded_sd:
            skipped.append(k)
            continue
        src_t = expanded_sd[k]
        if src_t.shape == dst_t.shape:
            dst_sd[k] = src_t.to(dst_t.dtype)
            loaded += 1
        elif ("score_head" in k) and src_t.shape[0] == 80 and dst_t.shape[0] == 20:
            dst_sd[k] = src_t[voc_to_coco80].to(dst_t.dtype)
            sliced += 1
        elif ("denoising_class_embed" in k) and src_t.shape[0] == 81 and dst_t.shape[0] == 21:
            idx21 = torch.cat([voc_to_coco80, torch.tensor([80], dtype=torch.long)])
            dst_sd[k] = src_t[idx21].to(dst_t.dtype)
            sliced += 1
        else:
            skipped.append(f"{k} ({tuple(src_t.shape)} vs {tuple(dst_t.shape)})")

    model.load_state_dict(dst_sd, strict=True)
    print(f"[Load COCO->VOC] exact_loaded={loaded}, sliced_cls_heads={sliced}, skipped={len(skipped)}")
    if skipped:
        print("  Skipped keys (expected if LFM/anchors/etc):", skipped[:10])
    return loaded, sliced


def fuse_conv_bn_pair(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    """Mathematically fold BatchNorm2d into preceding Conv2d (with bias=True)."""
    fused = nn.Conv2d(
        conv.in_channels, conv.out_channels, conv.kernel_size,
        stride=conv.stride, padding=conv.padding, dilation=conv.dilation,
        groups=conv.groups, bias=True,
    ).to(conv.weight.device)

    w = conv.weight.detach().float()
    b = conv.bias.detach().float() if conv.bias is not None else torch.zeros(conv.out_channels, device=w.device)
    mean = bn.running_mean.detach().float()
    var = bn.running_var.detach().float()
    gamma = bn.weight.detach().float()
    beta = bn.bias.detach().float()
    scale = gamma / torch.sqrt(var + bn.eps)

    fused.weight.data.copy_((w * scale.view(-1, 1, 1, 1)).to(conv.weight.dtype))
    fused.bias.data.copy_(((b - mean) * scale + beta).to(conv.weight.dtype))
    return fused


def fold_all_rep_blocks(model: nn.Module) -> int:
    """Fold all RepVggBlock (3x3+BN + 1x1+BN) into single 3x3 Conv2d(bias=True) BEFORE 2:4 sparsification."""
    count = 0
    for m in model.modules():
        if hasattr(m, "convert_to_deploy") and m.__class__.__name__ == "RepVggBlock":
            m.convert_to_deploy()
            # Clean up old branches so they don't count as params or get sparsified
            if hasattr(m, "conv1"):
                delattr(m, "conv1")
            if hasattr(m, "conv2"):
                delattr(m, "conv2")
            count += 1
    return count


def fold_all_conv_bn(model: nn.Module) -> int:
    """Fold every Conv2d + BatchNorm2d pair across Backbone, LFM Encoder, CCFM, and Decoder input_proj."""
    folded = 0

    def _recurse(mod: nn.Module):
        nonlocal folded
        # Case 1: ConvNormLayer (has .conv and .norm)
        if hasattr(mod, "conv") and hasattr(mod, "norm") and isinstance(mod.conv, nn.Conv2d) and isinstance(mod.norm, nn.BatchNorm2d):
            mod.conv = fuse_conv_bn_pair(mod.conv, mod.norm)
            mod.norm = nn.Identity()
            folded += 1
            return

        # Case 2: nn.Sequential containing adjacent Conv2d followed by BatchNorm2d
        if isinstance(mod, nn.Sequential):
            keys = list(mod._modules.keys())
            i = 0
            while i < len(keys):
                k = keys[i]
                cur = mod._modules[k]
                if i + 1 < len(keys):
                    k_next = keys[i + 1]
                    nxt = mod._modules[k_next]
                    if isinstance(cur, nn.Conv2d) and isinstance(nxt, nn.BatchNorm2d):
                        mod._modules[k] = fuse_conv_bn_pair(cur, nxt)
                        mod._modules[k_next] = nn.Identity()
                        folded += 1
                        i += 2
                        continue
                _recurse(cur)
                i += 1
            return

        for child in mod.children():
            _recurse(child)

    _recurse(model)
    return folded


@torch.no_grad()
def profile_hw_model(model: nn.Module, img_size: int = 640, device: str = "cpu") -> Dict:
    """Compute exact dense GOPs, 2:4-effective GOPs, and packed W4/W8 + 2:4 index byte sizes."""
    model.eval()
    stats = {
        "dense_gops": 0.0,
        "eff_gops": 0.0,
        "total_params": 0,
        "nonzero_params": 0,
        "packed_weight_bytes": 0,
        "packed_index_bytes": 0,
        "layers": [],
    }
    handles = []

    def make_hook(name):
        def hook(mod, inp, out):
            x = inp[0]
            if isinstance(mod, (nn.Conv2d, QuantConv2d)):
                _, cin, _, _ = x.shape
                _, cout, oh, ow = out.shape
                kh, kw = mod.kernel_size
                dense_ops = 2.0 * cout * (cin // mod.groups) * kh * kw * oh * ow
                w = mod.weight.detach()
                is_sp = getattr(mod, "sparse24", False) or (
                    mod.groups == 1 and cin >= 16 and cin % 4 == 0 and (w == 0).float().mean().item() > 0.45
                )
                w_bits = getattr(mod, "w_bits", 8)
                eff_ops = dense_ops * (0.5 if is_sp else 1.0)
                n_param = w.numel()
                nz = int((w != 0).sum().item())
                if is_sp:
                    # 2 nonzeros per 4 weights -> (n_param/2)*w_bits/8 bytes + (n_param/4)*3/8 index bytes
                    w_bytes = int(round((n_param * 0.5) * w_bits / 8.0))
                    idx_bytes = int(round((n_param * 0.25) * 3.0 / 8.0))
                else:
                    w_bytes = int(round(n_param * w_bits / 8.0))
                    idx_bytes = 0
                stats["dense_gops"] += dense_ops / 1e9
                stats["eff_gops"] += eff_ops / 1e9
                stats["total_params"] += n_param
                stats["nonzero_params"] += nz
                stats["packed_weight_bytes"] += w_bytes
                stats["packed_index_bytes"] += idx_bytes
                stats["layers"].append({
                    "name": name, "type": "Conv2d",
                    "in": list(x.shape[1:]), "out": list(out.shape[1:]),
                    "k": list(mod.kernel_size), "s": list(mod.stride), "g": mod.groups,
                    "w_bits": w_bits, "sparse24": bool(is_sp),
                    "dense_gops": round(dense_ops / 1e9, 4),
                    "eff_gops": round(eff_ops / 1e9, 4),
                    "w_bytes": w_bytes, "idx_bytes": idx_bytes,
                })
            elif isinstance(mod, (nn.Linear, QuantLinear)):
                tokens = x.numel() // x.shape[-1]
                cin, cout = mod.in_features, mod.out_features
                dense_ops = 2.0 * tokens * cin * cout
                w = mod.weight.detach()
                is_sp = getattr(mod, "sparse24", False) or (
                    cin >= 64 and cin % 4 == 0 and cout > 24 and (w == 0).float().mean().item() > 0.45
                )
                w_bits = getattr(mod, "w_bits", 8)
                eff_ops = dense_ops * (0.5 if is_sp else 1.0)
                n_param = w.numel()
                nz = int((w != 0).sum().item())
                if is_sp:
                    w_bytes = int(round((n_param * 0.5) * w_bits / 8.0))
                    idx_bytes = int(round((n_param * 0.25) * 3.0 / 8.0))
                else:
                    w_bytes = int(round(n_param * w_bits / 8.0))
                    idx_bytes = 0
                stats["dense_gops"] += dense_ops / 1e9
                stats["eff_gops"] += eff_ops / 1e9
                stats["total_params"] += n_param
                stats["nonzero_params"] += nz
                stats["packed_weight_bytes"] += w_bytes
                stats["packed_index_bytes"] += idx_bytes
                stats["layers"].append({
                    "name": name, "type": "Linear",
                    "tokens": int(tokens), "cin": cin, "cout": cout,
                    "w_bits": w_bits, "sparse24": bool(is_sp),
                    "dense_gops": round(dense_ops / 1e9, 4),
                    "eff_gops": round(eff_ops / 1e9, 4),
                    "w_bytes": w_bytes, "idx_bytes": idx_bytes,
                })
        return hook

    for name, m in model.named_modules():
        if isinstance(m, (nn.Conv2d, nn.Linear, QuantConv2d, QuantLinear)):
            handles.append(m.register_forward_hook(make_hook(name)))

    dummy = torch.zeros(1, 3, img_size, img_size, device=device)
    _ = model(dummy)
    for h in handles:
        h.remove()

    stats["total_packed_mb"] = round((stats["packed_weight_bytes"] + stats["packed_index_bytes"]) / (1024 * 1024), 3)
    stats["dense_gops"] = round(stats["dense_gops"], 3)
    stats["eff_gops"] = round(stats["eff_gops"], 3)
    return stats
