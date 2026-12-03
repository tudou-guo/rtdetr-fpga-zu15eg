"""End-to-end 4-stage FPGA-aware RT-DETRv2 training & compression pipeline on RTX 5060 (8GB):
  Stage 1: baseline    - Transfer COCO-80 rtdetrv2_r18vd_dsp -> VOC-20 FP32 Teacher baseline
  Stage 2: lfm_hw      - Replace AIFI with 2D LFM Double-Gated Conv + Top-K=100 first + ReLU CCFM (distill + finetune)
  Stage 3: sparse24    - Fold RepVggBlocks -> Strict 2:4 Input-Channel Sparsity (SR-STE + mask-lock finetune)
  Stage 4: qat_w4a8    - Fold all Conv+BN -> W4A8 QAT + Base-2 Softmax + Fixed LayerNorm + Bit-Exact Integer Eval
"""
import argparse
import copy
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataset_voc import VocCocoDataset, collate_fn, evaluate_coco
from hw_modules import (
    LFM2DGatedEncoder,
    QuantConv2d,
    QuantLinear,
    Sparse24Manager,
    convert_to_qat,
    enable_hw_softmax,
    is_24_sparse_eligible,
    patch_decoder_topk_first,
    replace_layernorm_with_hw,
    replace_silu_with_relu,
    set_qat_mode,
)
from model_builder import (
    build_criterion,
    build_rtdetrv2_r18_voc,
    fold_all_conv_bn,
    fold_all_rep_blocks,
    load_coco_pretrained_to_voc,
    profile_hw_model,
)

# Default paths (relative to repo root; override via CLI flags or environment variables)
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("RTDETR_DATA_DIR", os.path.join(REPO_ROOT, "data"))
CKPT_DIR = os.environ.get("RTDETR_CKPT_DIR", os.path.join(REPO_ROOT, "checkpoints"))
VOC_IMG_DIR = os.environ.get("VOC_IMG_DIR", os.path.join(REPO_ROOT, "VOCdevkit", "VOC2007", "JPEGImages"))
COCO_PRETRAINED = os.path.join(CKPT_DIR, "rtdetrv2_r18vd_dsp_3x_coco.pth")
METRICS_FILE = os.path.join(CKPT_DIR, "pipeline_metrics.json")


def load_metrics_log() -> Dict:
    if os.path.exists(METRICS_FILE):
        with open(METRICS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_metrics_log(stage_key: str, entry: Dict):
    log = load_metrics_log()
    log[stage_key] = entry
    with open(METRICS_FILE, "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)


def make_dataloaders(batch_size: int = 8, val_batch_size: int = 16, num_workers: int = 2, max_train: int = 0):
    train_ds = VocCocoDataset(
        VOC_IMG_DIR, os.path.join(DATA_DIR, "voc_train.json"), img_size=640, is_train=True, max_samples=max_train
    )
    val_ds = VocCocoDataset(
        VOC_IMG_DIR, os.path.join(DATA_DIR, "voc_val.json"), img_size=640, is_train=False
    )
    test_ds = VocCocoDataset(
        VOC_IMG_DIR, os.path.join(DATA_DIR, "voc_test.json"), img_size=640, is_train=False
    )
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
        pin_memory=True, drop_last=True, collate_fn=collate_fn,
        persistent_workers=(num_workers > 0),
        prefetch_factor=2 if num_workers > 0 else None,
    )
    # Keep val/test workers=0 on 16GB Windows host to prevent multiprocessing RAM bloat & paging
    val_loader = DataLoader(
        val_ds, batch_size=val_batch_size, shuffle=False, num_workers=0,
        pin_memory=True, drop_last=False, collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        test_ds, batch_size=val_batch_size, shuffle=False, num_workers=0,
        pin_memory=True, drop_last=False, collate_fn=collate_fn,
    )
    return train_loader, val_loader, test_loader


def build_optimizer(model: nn.Module, lr: float, backbone_lr_mult: float = 0.1, weight_decay: float = 1e-4):
    bb_decay, bb_no_decay, other_decay, other_no_decay = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_no_decay = (p.ndim <= 1) or ("bias" in name) or ("norm" in name) or ("bn" in name) or ("scale" in name)
        if name.startswith("backbone."):
            (bb_no_decay if is_no_decay else bb_decay).append(p)
        else:
            (other_no_decay if is_no_decay else other_decay).append(p)
    groups = []
    if bb_decay:
        groups.append({"params": bb_decay, "lr": lr * backbone_lr_mult, "weight_decay": weight_decay})
    if bb_no_decay:
        groups.append({"params": bb_no_decay, "lr": lr * backbone_lr_mult, "weight_decay": 0.0})
    if other_decay:
        groups.append({"params": other_decay, "lr": lr, "weight_decay": weight_decay})
    if other_no_decay:
        groups.append({"params": other_no_decay, "lr": lr, "weight_decay": 0.0})
    return torch.optim.AdamW(groups, lr=lr, weight_decay=weight_decay)


def train_one_epoch(
    model: nn.Module,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    train_loader: DataLoader,
    device: torch.device,
    epoch: int,
    total_epochs: int,
    grad_accum: int = 2,
    teacher: Optional[nn.Module] = None,
    distill_weight: float = 0.0,
    sparse_mgr: Optional[Sparse24Manager] = None,
    enforce_qat_sparse: bool = False,
    use_amp: bool = True,
    print_freq: int = 300,
) -> float:
    model.train()
    if teacher is not None:
        teacher.eval()
    optimizer.zero_grad(set_to_none=True)

    # Optional hook to capture multi-scale encoder outputs for feature distillation
    # Teacher runs ONLY backbone + encoder (no decoder!) in bfloat16 for minimal RAM/VRAM overhead
    s_feats = []
    h_s = None
    if teacher is not None and distill_weight > 0.0:
        h_s = model.encoder.register_forward_hook(lambda m, i, o: s_feats.append(o))

    running_loss = 0.0
    n_steps = 0
    t0 = time.time()

    for step, (imgs, targets) in enumerate(train_loader, start=1):
        imgs = imgs.to(device, non_blocking=True)
        targets_dev = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]

        s_feats.clear()
        t_out_feats = None

        if teacher is not None and distill_weight > 0.0:
            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    t_out_feats = teacher.encoder(teacher.backbone(imgs))

        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outputs = model(imgs, targets_dev)
                loss_dict = criterion(outputs, targets_dev)
                loss = sum(loss_dict[k] * criterion.weight_dict[k] for k in loss_dict if k in criterion.weight_dict)
                if t_out_feats is not None and s_feats:
                    d_loss = 0.0
                    for sf, tf in zip(s_feats[0], t_out_feats):
                        d_loss = d_loss + F.mse_loss(sf.float(), tf.float().detach())
                    loss = loss + distill_weight * (d_loss / len(s_feats[0]))
        else:
            outputs = model(imgs, targets_dev)
            loss_dict = criterion(outputs, targets_dev)
            loss = sum(loss_dict[k] * criterion.weight_dict[k] for k in loss_dict if k in criterion.weight_dict)
            if t_out_feats is not None and s_feats:
                d_loss = sum(F.mse_loss(sf, tf.float().detach()) for sf, tf in zip(s_feats[0], t_out_feats))
                loss = loss + distill_weight * (d_loss / len(s_feats[0]))

        if not torch.isfinite(loss):
            print(f"  [WARN] Non-finite loss at step {step}, skipping batch")
            optimizer.zero_grad(set_to_none=True)
            continue

        (loss / grad_accum).backward()

        if step % grad_accum == 0 or step == len(train_loader):
            if sparse_mgr is not None:
                sparse_mgr.apply_sr_ste_grad_decay()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            if sparse_mgr is not None and sparse_mgr.locked:
                sparse_mgr.enforce_masks()
            if enforce_qat_sparse:
                for m in model.modules():
                    if isinstance(m, (QuantConv2d, QuantLinear)) and m.sparse_mask is not None:
                        m.weight.data.mul_(m.sparse_mask)

        running_loss += float(loss.item())
        n_steps += 1
        if step % print_freq == 0 or step == len(train_loader):
            elapsed = time.time() - t0
            ips = (step * imgs.shape[0]) / max(elapsed, 1e-3)
            print(
                f"  Epoch [{epoch}/{total_epochs}] Step [{step}/{len(train_loader)}] "
                f"loss={running_loss / n_steps:.4f} ({ips:.1f} img/s)",
                flush=True,
            )

    if h_s is not None:
        h_s.remove()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return running_loss / max(n_steps, 1)


# ==============================================================================
# Stage 1: FP32 Teacher Baseline on VOC2007 (rtdetrv2_r18vd_dsp -> VOC-20)
# ==============================================================================
def run_stage1_baseline(args, device):
    print("\n" + "=" * 72)
    print("STAGE 1: FP32 Teacher Baseline (RT-DETRv2-R18-dsp -> VOC2007 20 classes)")
    print("=" * 72, flush=True)

    train_loader, val_loader, test_loader = make_dataloaders(args.batch_size, args.val_batch_size, args.workers)
    model = build_rtdetrv2_r18_voc(
        num_classes=20, num_queries=300, use_lfm_encoder=False, relu_ccfm=False, topk_first=False, explicit_mha=True
    ).to(device)
    load_coco_pretrained_to_voc(model, COCO_PRETRAINED, os.path.join(DATA_DIR, "class_mapping.json"))

    # Zero-shot evaluation right after COCO->VOC head slicing!
    zs_metrics = evaluate_coco(model, val_loader, os.path.join(DATA_DIR, "voc_val.json"), device, num_top_queries=300)
    print(f"[Zero-Shot COCO->VOC] val mAP@0.5={zs_metrics['mAP_50']:.4f}, mAP@0.5:0.95={zs_metrics['mAP_50_95']:.4f}", flush=True)

    criterion = build_criterion(num_classes=20).to(device)
    optimizer = build_optimizer(model, lr=args.lr, backbone_lr_mult=0.1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)

    best_map50 = zs_metrics["mAP_50"]
    save_path = os.path.join(CKPT_DIR, "stage1_teacher_fp32.pth")
    torch.save({"model": model.state_dict(), "metrics": zs_metrics, "epoch": 0}, save_path)

    for ep in range(1, args.epochs + 1):
        loss = train_one_epoch(model, criterion, optimizer, train_loader, device, ep, args.epochs, grad_accum=args.grad_accum)
        scheduler.step()
        val_m = evaluate_coco(model, val_loader, os.path.join(DATA_DIR, "voc_val.json"), device, num_top_queries=300)
        print(f"  -> Val Epoch {ep}: mAP@0.5={val_m['mAP_50']:.4f}, mAP@0.5:0.95={val_m['mAP_50_95']:.4f}, loss={loss:.4f}", flush=True)
        if val_m["mAP_50"] >= best_map50:
            best_map50 = val_m["mAP_50"]
            torch.save({"model": model.state_dict(), "metrics": val_m, "epoch": ep}, save_path)

    # Final eval on test split using best checkpoint
    best_sd = torch.load(save_path, map_location=device, weights_only=False)["model"]
    model.load_state_dict(best_sd)
    test_m = evaluate_coco(model, test_loader, os.path.join(DATA_DIR, "voc_test.json"), device, num_top_queries=300)
    prof = profile_hw_model(model, 640, device=str(device))
    print(f"[Stage 1 DONE] Best Val mAP@0.5={best_map50:.4f} | Test mAP@0.5={test_m['mAP_50']:.4f}, mAP@0.5:0.95={test_m['mAP_50_95']:.4f} | GOPs={prof['dense_gops']}", flush=True)
    save_metrics_log("stage1_baseline", {
        "zero_shot_val": zs_metrics, "best_val_mAP_50": best_map50, "test": test_m,
        "dense_gops": prof["dense_gops"], "params": prof["total_params"],
    })


# ==============================================================================
# Stage 2: Hardware-Homogeneous Refactor (LFM 2D Gated Conv + Top-K=100 + ReLU CCFM)
# ==============================================================================
def run_stage2_lfm_hw(args, device):
    print("\n" + "=" * 72)
    print("STAGE 2: Replace AIFI -> 2D LFM Double-Gated Conv + Top-K=100 + ReLU CCFM")
    print("=" * 72, flush=True)

    teacher_ckpt = os.path.join(CKPT_DIR, "stage1_teacher_fp32.pth")
    save_path = os.path.join(CKPT_DIR, "stage2_lfm_hw_fp32.pth")
    train_loader, val_loader, test_loader = make_dataloaders(args.batch_size, args.val_batch_size, args.workers)

    student = build_rtdetrv2_r18_voc(
        num_classes=20, num_queries=100, use_lfm_encoder=True, relu_ccfm=False, topk_first=True, explicit_mha=True
    ).to(device)

    if args.resume and os.path.exists(save_path):
        ckpt = torch.load(save_path, map_location=device, weights_only=False)
        student.load_state_dict(ckpt["model"], strict=True)
        m_pre = ckpt.get("metrics", {"mAP_50": 0.0, "mAP_50_95": 0.0})
        print(f"[Stage 2 Resume] Loaded {save_path} (prev val mAP@0.5={m_pre['mAP_50']:.4f})", flush=True)
    else:
        teacher = build_rtdetrv2_r18_voc(
            num_classes=20, num_queries=300, use_lfm_encoder=False, relu_ccfm=False, topk_first=False, explicit_mha=True
        ).to(device)
        teacher.load_state_dict(torch.load(teacher_ckpt, map_location=device, weights_only=False)["model"])
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad = False

        t_sd = teacher.state_dict()
        s_sd = student.state_dict()
        copied = 0
        for k, v in s_sd.items():
            if k in t_sd and t_sd[k].shape == v.shape:
                s_sd[k] = t_sd[k]
                copied += 1
        student.load_state_dict(s_sd, strict=True)
        print(f"[Stage 2 Init] Transferred {copied}/{len(s_sd)} tensors from Teacher into LFM-HW Student", flush=True)

        # --- Phase 2A: Fast feature alignment of new LFM2DGatedEncoder to Teacher's AIFI F5 ---
        print("\n--- Phase 2A: Frozen Feature Alignment (LFM 2D Gated Conv <-> AIFI F5) ---", flush=True)
        for p in student.parameters():
            p.requires_grad = False
        for p in student.encoder.encoder[0].parameters():
            p.requires_grad = True

        opt_align = torch.optim.AdamW(student.encoder.encoder[0].parameters(), lr=2e-3, weight_decay=1e-4)
        align_epochs = args.align_epochs
        sched_align = torch.optim.lr_scheduler.CosineAnnealingLR(opt_align, T_max=align_epochs, eta_min=1e-4)

        for ep in range(1, align_epochs + 1):
            student.encoder.encoder[0].train()
            tot_loss = 0.0
            t0 = time.time()
            for step, (imgs, _) in enumerate(train_loader, start=1):
                imgs = imgs.to(device, non_blocking=True)
                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        feats = teacher.backbone(imgs)
                        s5_proj = teacher.encoder.input_proj[2](feats[2])
                        h, w = s5_proj.shape[2:]
                        src_flat = s5_proj.flatten(2).permute(0, 2, 1)
                        pos = teacher.encoder.build_2d_sincos_position_embedding(w, h, 256, 10000.0).to(device)
                        f5_t = teacher.encoder.encoder[0](src_flat, pos_embed=pos)

                opt_align.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    f5_s = student.encoder.encoder[0](src_flat.detach())
                    loss = F.mse_loss(f5_s.float(), f5_t.float()) + 0.5 * (
                        1.0 - F.cosine_similarity(f5_s.float(), f5_t.float(), dim=-1).mean()
                    )
                loss.backward()
                opt_align.step()
                tot_loss += float(loss.item())
                if step % 500 == 0 or step == len(train_loader):
                    print(
                        f"  Align Ep [{ep}/{align_epochs}] Step [{step}/{len(train_loader)}] "
                        f"f5_loss={tot_loss / step:.5f} ({time.time()-t0:.1f}s)",
                        flush=True,
                    )
            sched_align.step()

        # Keep lightweight bf16 encoder-only teacher for Phase 2B distillation (both use SiLU CCFM -> 100% aligned!)
        teacher.decoder = nn.Identity()
        teacher.to(dtype=torch.bfloat16)
        if device.type == "cuda":
            torch.cuda.empty_cache()

        m_pre = evaluate_coco(student, val_loader, os.path.join(DATA_DIR, "voc_val.json"), device, num_top_queries=100)
        print(f"[Post-Align Zero-Finetune] val mAP@0.5={m_pre['mAP_50']:.4f}, mAP@0.5:0.95={m_pre['mAP_50_95']:.4f}", flush=True)
        torch.save({"model": student.state_dict(), "metrics": m_pre, "epoch": 0}, save_path)

    # --- Phase 2B: End-to-End Unfrozen Fine-Tuning (LFM + SiLU-LUT CCFM + Top-K=100) ---
    print("\n--- Phase 2B: Full Unfrozen Fine-Tuning (LFM + SiLU-LUT CCFM + Top-K=100) ---", flush=True)
    for p in student.parameters():
        p.requires_grad = True
    for name, p in student.named_parameters():
        if "sampling_offsets" in name:
            p.requires_grad = False

    criterion = build_criterion(num_classes=20).to(device)
    optimizer = build_optimizer(student, lr=args.lr, backbone_lr_mult=0.1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)

    best_map50 = m_pre["mAP_50"]
    distill_t = teacher if (not args.resume) else None

    for ep in range(1, args.epochs + 1):
        loss = train_one_epoch(
            student, criterion, optimizer, train_loader, device, ep, args.epochs,
            grad_accum=args.grad_accum, teacher=distill_t, distill_weight=(0.3 if distill_t is not None else 0.0),
        )
        scheduler.step()
        val_m = evaluate_coco(student, val_loader, os.path.join(DATA_DIR, "voc_val.json"), device, num_top_queries=100)
        print(f"  -> Val Epoch {ep}: mAP@0.5={val_m['mAP_50']:.4f}, mAP@0.5:0.95={val_m['mAP_50_95']:.4f}, loss={loss:.4f}", flush=True)
        if val_m["mAP_50"] >= best_map50:
            best_map50 = val_m["mAP_50"]
            torch.save({"model": student.state_dict(), "metrics": val_m, "epoch": ep}, save_path)

    student.load_state_dict(torch.load(save_path, map_location=device, weights_only=False)["model"])
    test_m = evaluate_coco(student, test_loader, os.path.join(DATA_DIR, "voc_test.json"), device, num_top_queries=100)
    prof = profile_hw_model(student, 640, device=str(device))
    print(f"[Stage 2 DONE] Best Val mAP@0.5={best_map50:.4f} | Test mAP@0.5={test_m['mAP_50']:.4f}, mAP@0.5:0.95={test_m['mAP_50_95']:.4f} | GOPs={prof['dense_gops']}", flush=True)
    save_metrics_log("stage2_lfm_hw", {
        "post_align_val": m_pre, "best_val_mAP_50": best_map50, "test": test_m,
        "dense_gops": prof["dense_gops"], "params": prof["total_params"],
    })


# ==============================================================================
# Stage 3: Fold RepVggBlocks -> Strict 2:4 Structured Sparsity (SR-STE + Lock)
# ==============================================================================
def run_stage3_sparse24(args, device):
    print("\n" + "=" * 72)
    print("STAGE 3: Fold RepBlocks -> Strict 2:4 Structured Sparsity Fine-Tuning")
    print("=" * 72, flush=True)

    stage2_ckpt = os.path.join(CKPT_DIR, "stage2_lfm_hw_fp32.pth")
    train_loader, val_loader, test_loader = make_dataloaders(args.batch_size, args.val_batch_size, args.workers)

    # Use homogeneous LFM+SiLU-LUT FP32 Stage-2 model as lightweight encoder-only bf16 teacher!
    teacher = build_rtdetrv2_r18_voc(
        num_classes=20, num_queries=100, use_lfm_encoder=True, relu_ccfm=False, topk_first=True, explicit_mha=True
    ).to(device)
    teacher.load_state_dict(torch.load(stage2_ckpt, map_location=device, weights_only=False)["model"])
    teacher.decoder = nn.Identity()  # free decoder VRAM; only encoder features used for distillation
    teacher.eval().to(dtype=torch.bfloat16)
    for p in teacher.parameters():
        p.requires_grad = False

    model = build_rtdetrv2_r18_voc(
        num_classes=20, num_queries=100, use_lfm_encoder=True, relu_ccfm=False, topk_first=True, explicit_mha=True
    ).to(device)
    model.load_state_dict(torch.load(stage2_ckpt, map_location=device, weights_only=False)["model"])

    # CRITICAL: Fold RepVggBlocks into single 3x3 Conv2d BEFORE 2:4 sparsity so center pixels never become 3:4/4:4!
    n_rep = fold_all_rep_blocks(model)
    print(f"[Fold RepVggBlock] Folded {n_rep} RepVggBlocks into single 3x3 Conv2d(bias=True)", flush=True)
    # Verify lossless Rep folding
    m_fold = evaluate_coco(model, val_loader, os.path.join(DATA_DIR, "voc_val.json"), device, num_top_queries=100)
    print(f"[Verify Lossless Rep Fold] val mAP@0.5={m_fold['mAP_50']:.4f}, mAP@0.5:0.95={m_fold['mAP_50_95']:.4f}", flush=True)

    for name, p in model.named_parameters():
        p.requires_grad = ("sampling_offsets" not in name)

    sparse_mgr = Sparse24Manager(model, decay=2e-4)
    sparse_mgr.register_hooks()
    print(f"[2:4 Sparsity] Tracking {len(sparse_mgr.targets)} eligible Conv/Linear layers", flush=True)

    criterion = build_criterion(num_classes=20).to(device)
    optimizer = build_optimizer(model, lr=args.lr, backbone_lr_mult=0.2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)

    lock_epoch = max(1, int(args.epochs * 0.7))
    best_map50 = 0.0
    save_path = os.path.join(CKPT_DIR, "stage3_sparse24_fp32.pth")

    for ep in range(1, args.epochs + 1):
        if ep == lock_epoch + 1 and not sparse_mgr.locked:
            print(f"  [Locking 2:4 Masks permanently at Epoch {ep}]", flush=True)
            sparse_mgr.lock_and_apply()

        loss = train_one_epoch(
            model, criterion, optimizer, train_loader, device, ep, args.epochs,
            grad_accum=args.grad_accum, teacher=teacher, distill_weight=0.5, sparse_mgr=sparse_mgr,
        )
        scheduler.step()
        val_m = evaluate_coco(model, val_loader, os.path.join(DATA_DIR, "voc_val.json"), device, num_top_queries=100)
        print(f"  -> Val Epoch {ep} (locked={sparse_mgr.locked}): mAP@0.5={val_m['mAP_50']:.4f}, mAP@0.5:0.95={val_m['mAP_50_95']:.4f}, loss={loss:.4f}", flush=True)

        # Only save locked best (or update best once locked)
        if (sparse_mgr.locked or ep == args.epochs) and val_m["mAP_50"] >= best_map50:
            best_map50 = val_m["mAP_50"]
            if not sparse_mgr.locked:
                sparse_mgr.lock_and_apply()
            sparse_mgr.enforce_masks()
            torch.save({
                "model": model.state_dict(),
                "sparse_layers": sorted(list(sparse_mgr.targets.keys())),
                "metrics": val_m,
                "epoch": ep,
            }, save_path)

    sparse_mgr.remove_hooks()
    saved = torch.load(save_path, map_location=device, weights_only=False)
    model.load_state_dict(saved["model"])
    vg, tg, sp_ratio = sparse_mgr.verify_24_compliance()
    test_m = evaluate_coco(model, test_loader, os.path.join(DATA_DIR, "voc_test.json"), device, num_top_queries=100)
    prof = profile_hw_model(model, 640, device=str(device))
    print(
        f"[Stage 3 DONE] 2:4 Compliance: {vg}/{tg} groups (100%={vg==tg}), sparsity={sp_ratio*100:.2f}% | "
        f"Best Val mAP@0.5={best_map50:.4f} | Test mAP@0.5={test_m['mAP_50']:.4f}, mAP@0.5:0.95={test_m['mAP_50_95']:.4f} | "
        f"Eff GOPs={prof['eff_gops']} (Dense={prof['dense_gops']})",
        flush=True,
    )
    save_metrics_log("stage3_sparse24", {
        "rep_fold_val": m_fold, "best_val_mAP_50": best_map50, "test": test_m,
        "compliance_valid": vg, "compliance_total": tg, "sparsity_ratio": round(sp_ratio, 4),
        "dense_gops": prof["dense_gops"], "eff_gops": prof["eff_gops"],
    })


# ==============================================================================
# Stage 4: Fold All Conv+BN -> W4A8 QAT + Fixed Nonlinear -> Bit-Exact Integer Eval
# ==============================================================================
def run_stage4_qat_w4a8(args, device):
    print("\n" + "=" * 72)
    print("STAGE 4: Fold Conv+BN -> W4A8 QAT + Base-2 Softmax + Fixed LayerNorm")
    print("=" * 72, flush=True)

    stage2_ckpt = os.path.join(CKPT_DIR, "stage2_lfm_hw_fp32.pth")
    stage3_ckpt = os.path.join(CKPT_DIR, "stage3_sparse24_fp32.pth")
    train_loader, val_loader, test_loader = make_dataloaders(args.batch_size, args.val_batch_size, args.workers)

    teacher = build_rtdetrv2_r18_voc(
        num_classes=20, num_queries=100, use_lfm_encoder=True, relu_ccfm=False, topk_first=True, explicit_mha=True
    ).to(device)
    teacher.load_state_dict(torch.load(stage2_ckpt, map_location=device, weights_only=False)["model"])
    teacher.decoder = nn.Identity()
    teacher.eval().to(dtype=torch.bfloat16)
    for p in teacher.parameters():
        p.requires_grad = False

    model = build_rtdetrv2_r18_voc(
        num_classes=20, num_queries=100, use_lfm_encoder=True, relu_ccfm=False, topk_first=True, explicit_mha=True
    ).to(device)
    fold_all_rep_blocks(model)
    s3_data = torch.load(stage3_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(s3_data["model"])
    sparse_layers = set(s3_data["sparse_layers"])

    # Fold every Conv2d + BatchNorm2d (preserves input-channel 2:4 zeros strictly!)
    n_bn = fold_all_conv_bn(model)
    print(f"[Fold Conv+BN] Folded {n_bn} Conv+BN pairs into pure Conv2d(bias=True)", flush=True)

    # Verify lossless BN fold
    m_bn = evaluate_coco(model, val_loader, os.path.join(DATA_DIR, "voc_val.json"), device, num_top_queries=100)
    print(f"[Verify Lossless BN Fold] val mAP@0.5={m_bn['mAP_50']:.4f}, mAP@0.5:0.95={m_bn['mAP_50_95']:.4f}", flush=True)

    # Convert to W4A8/W8A8 QAT + HW LayerNorm + Base-2 Softmax
    n_ln = replace_layernorm_with_hw(model)
    enable_hw_softmax(model, enabled=True)
    n_q = convert_to_qat(model, sparse_layer_names=sparse_layers)
    model = model.to(device)
    print(f"[QAT Setup] Quantized {n_q} Conv/Linear layers (W4A8 + 2:4 sparse on main layers), {n_ln} HWLayerNorms, Base-2 Softmax enabled", flush=True)

    # Step 4A: Calibration pass (100 batches on train_loader) to initialize EMA activation scales
    model.eval()
    set_qat_mode(model, calibrating=True, integer_mode=False)
    with torch.no_grad():
        for step, (imgs, _) in enumerate(train_loader, start=1):
            imgs = imgs.to(device, non_blocking=True)
            _ = model(imgs)
            if step >= 100:
                break
    set_qat_mode(model, calibrating=False, integer_mode=False)

    m_ptq = evaluate_coco(model, val_loader, os.path.join(DATA_DIR, "voc_val.json"), device, num_top_queries=100, use_amp=False)
    print(f"[Pre-QAT W4A8 PTQ] val mAP@0.5={m_ptq['mAP_50']:.4f}, mAP@0.5:0.95={m_ptq['mAP_50_95']:.4f}", flush=True)

    # Step 4B: QAT Fine-Tuning (keep sampling_offsets frozen, strictly enforce 2:4 masks)
    for name, p in model.named_parameters():
        p.requires_grad = ("sampling_offsets" not in name)

    criterion = build_criterion(num_classes=20).to(device)
    optimizer = build_optimizer(model, lr=args.lr, backbone_lr_mult=0.5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)

    best_map50 = m_ptq["mAP_50"]
    save_path = os.path.join(CKPT_DIR, "stage4_qat_w4a8_24.pth")
    torch.save({
        "model": model.state_dict(),
        "sparse_layers": sorted(list(sparse_layers)),
        "metrics": m_ptq,
        "epoch": 0,
    }, save_path)

    for ep in range(1, args.epochs + 1):
        loss = train_one_epoch(
            model, criterion, optimizer, train_loader, device, ep, args.epochs,
            grad_accum=args.grad_accum, teacher=teacher, distill_weight=0.5,
            enforce_qat_sparse=True, use_amp=True,
        )
        scheduler.step()
        set_qat_mode(model, calibrating=False, integer_mode=False)
        val_m = evaluate_coco(model, val_loader, os.path.join(DATA_DIR, "voc_val.json"), device, num_top_queries=100, use_amp=False)
        print(f"  -> QAT Val Epoch {ep}: mAP@0.5={val_m['mAP_50']:.4f}, mAP@0.5:0.95={val_m['mAP_50_95']:.4f}, loss={loss:.4f}", flush=True)
        if val_m["mAP_50"] >= best_map50:
            best_map50 = val_m["mAP_50"]
            torch.save({
                "model": model.state_dict(),
                "sparse_layers": sorted(list(sparse_layers)),
                "metrics": val_m,
                "epoch": ep,
            }, save_path)

    # Final Bit-Exact Integer Simulation Evaluation on Val & Test!
    model.load_state_dict(torch.load(save_path, map_location=device, weights_only=False)["model"])
    set_qat_mode(model, calibrating=False, integer_mode=False)
    test_fq = evaluate_coco(model, test_loader, os.path.join(DATA_DIR, "voc_test.json"), device, num_top_queries=100, use_amp=False)

    set_qat_mode(model, calibrating=False, integer_mode=True)
    val_int = evaluate_coco(model, val_loader, os.path.join(DATA_DIR, "voc_val.json"), device, num_top_queries=100, use_amp=False)
    test_int = evaluate_coco(model, test_loader, os.path.join(DATA_DIR, "voc_test.json"), device, num_top_queries=100, use_amp=False)

    prof = profile_hw_model(model, 640, device=str(device))
    print(
        f"[Stage 4 DONE]\n"
        f"  FakeQuant Test: mAP@0.5={test_fq['mAP_50']:.4f}, mAP@0.5:0.95={test_fq['mAP_50_95']:.4f}\n"
        f"  BIT-EXACT INT Val : mAP@0.5={val_int['mAP_50']:.4f}, mAP@0.5:0.95={val_int['mAP_50_95']:.4f}\n"
        f"  BIT-EXACT INT Test: mAP@0.5={test_int['mAP_50']:.4f}, mAP@0.5:0.95={test_int['mAP_50_95']:.4f}\n"
        f"  Packed W4/W8 + 2:4 Index Size: {prof['total_packed_mb']:.3f} MB "
        f"(weights={prof['packed_weight_bytes']/1024/1024:.3f} MB, idx={prof['packed_index_bytes']/1024/1024:.3f} MB)\n"
        f"  Effective GOPs: {prof['eff_gops']} (Dense={prof['dense_gops']})",
        flush=True,
    )
    save_metrics_log("stage4_qat_w4a8", {
        "bn_fold_val": m_bn, "pre_qat_ptq_val": m_ptq, "best_qat_val_mAP_50": best_map50,
        "fakequant_test": test_fq, "bit_exact_int_val": val_int, "bit_exact_int_test": test_int,
        "packed_mb": prof["total_packed_mb"], "eff_gops": prof["eff_gops"], "dense_gops": prof["dense_gops"],
    })


def main():
    global DATA_DIR, CKPT_DIR, VOC_IMG_DIR, COCO_PRETRAINED, METRICS_FILE
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["baseline", "lfm_hw", "sparse24", "qat_w4a8"])
    parser.add_argument("--data-dir", default=DATA_DIR, help="Directory containing voc_{train,val,test}.json & class_mapping.json")
    parser.add_argument("--ckpt-dir", default=CKPT_DIR, help="Directory for saving/loading stage checkpoints")
    parser.add_argument("--voc-img-dir", default=VOC_IMG_DIR, help="Path to VOC2007/JPEGImages directory")
    parser.add_argument("--coco-pretrained", default=None, help="Path to rtdetrv2_r18vd_dsp_3x_coco.pth")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--align-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--val-batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    DATA_DIR = os.path.abspath(args.data_dir)
    CKPT_DIR = os.path.abspath(args.ckpt_dir)
    VOC_IMG_DIR = os.path.abspath(args.voc_img_dir)
    COCO_PRETRAINED = os.path.abspath(args.coco_pretrained) if args.coco_pretrained else os.path.join(CKPT_DIR, "rtdetrv2_r18vd_dsp_3x_coco.pth")
    METRICS_FILE = os.path.join(CKPT_DIR, "pipeline_metrics.json")
    os.makedirs(CKPT_DIR, exist_ok=True)

    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    if args.stage == "baseline":
        run_stage1_baseline(args, device)
    elif args.stage == "lfm_hw":
        run_stage2_lfm_hw(args, device)
    elif args.stage == "sparse24":
        run_stage3_sparse24(args, device)
    elif args.stage == "qat_w4a8":
        run_stage4_qat_w4a8(args, device)


if __name__ == "__main__":
    main()
