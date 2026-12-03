"""End-to-end GPU smoke test for LFM, Rep/BN fold, 2:4 sparsity, W4A8 integer fwd, and bit-exact packing."""
import os
import sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from export_fpga_v2 import pack_sparse24_oc_tile, verify_unpack_sparse24_tile
from hw_modules import (
    Sparse24Manager,
    convert_to_qat,
    enable_hw_softmax,
    replace_layernorm_with_hw,
    set_qat_mode,
)
from model_builder import (
    build_criterion,
    build_rtdetrv2_r18_voc,
    fold_all_conv_bn,
    fold_all_rep_blocks,
    profile_hw_model,
)


def main():
    dev = torch.device("cuda")
    m = build_rtdetrv2_r18_voc(
        num_classes=20, num_queries=100, use_lfm_encoder=True, relu_ccfm=True, topk_first=True, explicit_mha=True
    ).to(dev)
    crit = build_criterion(20).to(dev)

    x = torch.rand(2, 3, 640, 640, device=dev)
    targets = [
        {"boxes": torch.tensor([[0.5, 0.5, 0.2, 0.3]], device=dev), "labels": torch.tensor([14], device=dev)},
        {
            "boxes": torch.tensor([[0.3, 0.4, 0.1, 0.2], [0.7, 0.6, 0.2, 0.2]], device=dev),
            "labels": torch.tensor([6, 14], device=dev),
        },
    ]
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = m(x, targets)
        ld = crit(out, targets)
        loss = sum(ld[k] * crit.weight_dict[k] for k in ld if k in crit.weight_dict)
    loss.backward()
    print("1. Train fwd+bwd OK, loss=", round(loss.item(), 4))

    m.eval()
    with torch.no_grad():
        y0 = m(x)["pred_logits"].clone()
    n_rep = fold_all_rep_blocks(m)
    with torch.no_grad():
        y1 = m(x)["pred_logits"].clone()
    n_bn = fold_all_conv_bn(m)
    with torch.no_grad():
        y2 = m(x)["pred_logits"].clone()
    print(
        f"2. Folded {n_rep} RepBlocks (max_diff={float((y0 - y1).abs().max()):.2e}), "
        f"{n_bn} Conv+BN (max_diff={float((y1 - y2).abs().max()):.2e})"
    )

    mgr = Sparse24Manager(m)
    mgr.lock_and_apply()
    vg, tg, sp = mgr.verify_24_compliance()
    print(f"3. 2:4 compliance={vg}/{tg} ({sp * 100:.2f}%)")

    n_ln = replace_layernorm_with_hw(m)
    enable_hw_softmax(m, True)
    n_q = convert_to_qat(m, set(mgr.targets.keys()))
    m.to(dev)
    set_qat_mode(m, calibrating=True, integer_mode=False)
    with torch.no_grad():
        _ = m(x)
    set_qat_mode(m, calibrating=False, integer_mode=True)
    with torch.no_grad():
        _ = m(x)
    prof = profile_hw_model(m, 640, "cuda")
    print(
        f"4. QAT({n_q}) + LN({n_ln}) + IntFwd OK! "
        f"Dense={prof['dense_gops']}G, Eff24={prof['eff_gops']}G, Packed={prof['total_packed_mb']} MB"
    )

    w_test = m.backbone.res_layers[3].blocks[0].branch2a.conv.get_quant_params()["w_int"]
    w_tile = w_test[:32]
    wb, ib, k_iters = pack_sparse24_oc_tile(w_tile)
    assert verify_unpack_sparse24_tile(w_tile, wb, ib, k_iters)
    print(f"5. Group-major 2:4 Pack/Unpack bit-exact verified on Stage5 tile {w_tile.shape}: {len(wb) + len(ib)} bytes")


if __name__ == "__main__":
    main()
