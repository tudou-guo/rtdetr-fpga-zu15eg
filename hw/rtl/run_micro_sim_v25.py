"""
Generate real-weight hex vectors from `sim_v25/xsim_real_tiles.npz` (exported from Stage 4
weights_hw_v2.bin) and run Vivado 2021.1 xvlog/xelab/xsim 7-scenario bit-exact verification!
"""

import os
import shutil
import struct
import subprocess
import sys

import numpy as np

RTL_DIR = os.path.dirname(os.path.abspath(__file__))
SIM_DIR = os.path.join(RTL_DIR, "sim_v25")
IS_WIN = (os.name == "nt")


def resolve_vivado_bin() -> str:
    env_bin = os.environ.get("VIVADO_BIN")
    if env_bin:
        return os.path.abspath(env_bin)
    xilinx_vivado = os.environ.get("XILINX_VIVADO")
    if xilinx_vivado:
        return os.path.join(os.path.abspath(xilinx_vivado), "bin")
    exe = shutil.which("xsim.bat" if IS_WIN else "xsim")
    if exe:
        return os.path.dirname(os.path.abspath(exe))
    raise FileNotFoundError(
        "Vivado bin directory not found. Set VIVADO_BIN or XILINX_VIVADO, or add Vivado bin to PATH."
    )


def vivado_tool(vivado_bin: str, name: str) -> str:
    return os.path.join(vivado_bin, f"{name}.bat" if IS_WIN else name)

CODE3_TO_PAIR = {0: (0, 1), 1: (0, 2), 2: (0, 3), 3: (1, 2), 4: (1, 3), 5: (2, 3)}


def write_hex8(path: str, arr: np.ndarray) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for v in arr.reshape(-1):
            f.write(f"{int(v) & 0xFF:02x}\n")


def write_hex16(path: str, arr: np.ndarray) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for v in arr.reshape(-1):
            f.write(f"{int(v) & 0xFFFF:04x}\n")


def write_hex64(path: str, arr: np.ndarray) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for v in arr.reshape(-1):
            f.write(f"{int(v) & 0xFFFFFFFFFFFFFFFF:016x}\n")


def unpack_params(param_bytes: bytes):
    c48 = np.zeros(32, dtype=np.int64)
    mult = np.zeros(32, dtype=np.int16)
    sh = np.zeros(32, dtype=np.uint8)
    for o in range(32):
        c, m, s, _, _ = struct.unpack_from("<qhBBi", param_bytes, o * 16)
        c48[o] = c
        mult[o] = m
        sh[o] = s
    return c48, mult, sh


def expand_idx3_bytes(ib: bytes, k_iters: int) -> np.ndarray:
    """Expand tight 48B/row (4 groups x 96b) into [k_iters, 4, 32] uint8 codes for TB hex."""
    out = np.zeros((k_iters, 4, 32), dtype=np.uint8)
    for k in range(k_iters):
        for g in range(4):
            bits96 = int.from_bytes(ib[k * 48 + g * 12 : k * 48 + (g + 1) * 12], "little")
            for o in range(32):
                out[k, g, o] = (bits96 >> (3 * o)) & 0x7
    return out


def ref_pe_compute(act_kpc, wlo, whi_or_ib, c48, mult, sh, sparse24, act_mode, out_i16, silu_lut=None):
    """Exact int64 reference matching pe_tile_core_v2.sv (slots 4g+0,4g+1 for dense W8!)."""
    k_iters = act_kpc.shape[0]
    acc = np.zeros((8, 32), dtype=np.int64)
    for k in range(k_iters):
        for g in range(4):
            for o in range(32):
                if sparse24:
                    wb = int(wlo[k * 128 + g * 32 + o])
                    w0 = (wb & 0xF) - 16 if (wb & 0xF) >= 8 else (wb & 0xF)
                    w1 = ((wb >> 4) & 0xF) - 16 if ((wb >> 4) & 0xF) >= 8 else ((wb >> 4) & 0xF)
                    i0, i1 = CODE3_TO_PAIR[int(whi_or_ib[k, g, o])]
                    for p in range(8):
                        acc[p, o] += int(act_kpc[k, p, g * 4 + i0]) * w0 + int(act_kpc[k, p, g * 4 + i1]) * w1
                else:
                    r0 = int(wlo[k * 128 + g * 32 + o])
                    r1 = int(whi_or_ib[k * 128 + g * 32 + o])
                    w0 = r0 - 256 if r0 >= 128 else r0
                    w1 = r1 - 256 if r1 >= 128 else r1
                    for p in range(8):
                        acc[p, o] += int(act_kpc[k, p, g * 4 + 0]) * w0 + int(act_kpc[k, p, g * 4 + 1]) * w1

    out = np.zeros((8, 32), dtype=np.int64)
    qmax = 32767 if out_i16 else 127
    for p in range(8):
        for o in range(32):
            v = (int(acc[p, o]) * int(mult[o]) + int(c48[o])) >> int(sh[o])
            v = max(-qmax, min(qmax, v))
            if not out_i16:
                if act_mode == 1 and v < 0:
                    v = 0
                elif act_mode == 2 and silu_lut is not None:
                    v = int(np.int8(silu_lut[(v & 0xFF) ^ 0x80]))
            out[p, o] = v
    return out


def main() -> None:
    os.makedirs(SIM_DIR, exist_ok=True)
    d = np.load(os.path.join(SIM_DIR, "xsim_real_tiles.npz"))
    rng = np.random.default_rng(2026)

    # --- S2: conv1_1 (Dense W8, k=9, |bias|=1.56e9 -> C48, ReLU) ---
    s2_act = rng.integers(-127, 128, size=(9, 8, 16), dtype=np.int8)
    s2_c48, s2_m, s2_s = unpack_params(d["conv1_1_param"].tobytes())
    s2_exp = ref_pe_compute(s2_act, d["conv1_1_wlo"], d["conv1_1_whi"], s2_c48, s2_m, s2_s, False, 1, False)
    write_hex8(os.path.join(SIM_DIR, "s2_act.hex"), s2_act)
    write_hex8(os.path.join(SIM_DIR, "s2_wlo.hex"), d["conv1_1_wlo"])
    write_hex8(os.path.join(SIM_DIR, "s2_whi.hex"), d["conv1_1_whi"])
    write_hex64(os.path.join(SIM_DIR, "s2_c48.hex"), s2_c48)
    write_hex16(os.path.join(SIM_DIR, "s2_mult.hex"), s2_m)
    write_hex8(os.path.join(SIM_DIR, "s2_sh.hex"), s2_s)
    write_hex8(os.path.join(SIM_DIR, "s2_exp.hex"), s2_exp)

    # --- S3: res0.b0.short (2:4 W4, k=4 < 8, 2 back-to-back tiles w/ req_stall!) ---
    s3_act = rng.integers(-127, 128, size=(2, 4, 8, 16), dtype=np.int8)
    s3_c48, s3_m, s3_s = unpack_params(d["res0_param"].tobytes())
    s3_ib_exp = expand_idx3_bytes(d["res0_ib"].tobytes(), 4)
    s3_e0 = ref_pe_compute(s3_act[0], d["res0_wb"], s3_ib_exp, s3_c48, s3_m, s3_s, True, 0, False)
    s3_e1 = ref_pe_compute(s3_act[1], d["res0_wb"], s3_ib_exp, s3_c48, s3_m, s3_s, True, 0, False)
    write_hex8(os.path.join(SIM_DIR, "s3_act.hex"), s3_act)
    write_hex8(os.path.join(SIM_DIR, "s3_wb.hex"), d["res0_wb"])
    write_hex8(os.path.join(SIM_DIR, "s3_ib.hex"), s3_ib_exp)
    write_hex64(os.path.join(SIM_DIR, "s3_c48.hex"), s3_c48)
    write_hex16(os.path.join(SIM_DIR, "s3_mult.hex"), s3_m)
    write_hex8(os.path.join(SIM_DIR, "s3_sh.hex"), s3_s)
    write_hex8(os.path.join(SIM_DIR, "s3_exp.hex"), np.stack([s3_e0, s3_e1], axis=0))

    # --- S4: lateral_convs.0 (2:4 W4, k=16 + XPM SiLU LUT LAT=2) ---
    s4_act = rng.integers(-127, 128, size=(16, 8, 16), dtype=np.int8)
    s4_c48, s4_m, s4_s = unpack_params(d["lat0_param"].tobytes())
    s4_ib_exp = expand_idx3_bytes(d["lat0_ib"].tobytes(), 16)
    s4_lut_i8 = d["lat0_silu"].view(np.int8)
    s4_exp = ref_pe_compute(s4_act, d["lat0_wb"], s4_ib_exp, s4_c48, s4_m, s4_s, True, 2, False, s4_lut_i8)
    write_hex8(os.path.join(SIM_DIR, "s4_act.hex"), s4_act)
    write_hex8(os.path.join(SIM_DIR, "s4_wb.hex"), d["lat0_wb"])
    write_hex8(os.path.join(SIM_DIR, "s4_ib.hex"), s4_ib_exp)
    write_hex64(os.path.join(SIM_DIR, "s4_c48.hex"), s4_c48)
    write_hex16(os.path.join(SIM_DIR, "s4_mult.hex"), s4_m)
    write_hex8(os.path.join(SIM_DIR, "s4_sh.hex"), s4_s)
    write_hex8(os.path.join(SIM_DIR, "s4_lut.hex"), d["lat0_silu"])
    write_hex8(os.path.join(SIM_DIR, "s4_exp.hex"), s4_exp)

    # --- S5: enc_score_head (Dense W8, k=32 + out_i16_en=1 INT16 bypass!) ---
    s5_act = rng.integers(-127, 128, size=(32, 8, 16), dtype=np.int8)
    s5_c48, s5_m, s5_s = unpack_params(d["score_param"].tobytes())
    s5_exp = ref_pe_compute(s5_act, d["score_wlo"], d["score_whi"], s5_c48, s5_m, s5_s, False, 0, True)
    write_hex8(os.path.join(SIM_DIR, "s5_act.hex"), s5_act)
    write_hex8(os.path.join(SIM_DIR, "s5_wlo.hex"), d["score_wlo"])
    write_hex8(os.path.join(SIM_DIR, "s5_whi.hex"), d["score_whi"])
    write_hex64(os.path.join(SIM_DIR, "s5_c48.hex"), s5_c48)
    write_hex16(os.path.join(SIM_DIR, "s5_mult.hex"), s5_m)
    write_hex8(os.path.join(SIM_DIR, "s5_sh.hex"), s5_s)
    write_hex16(os.path.join(SIM_DIR, "s5_exp.hex"), s5_exp)

    # --- S6: LFM DW7x7 real weights (first 16 channels, 49 taps + 48b C) ---
    dw_w16 = d["dw0_w"][:16, 0, :, :].reshape(16, 49).T.astype(np.int8)  # [49, 16]
    dw_a16 = rng.integers(-127, 128, size=(49, 16), dtype=np.int8)
    dw_c48, dw_m, dw_s = unpack_params(d["dw0_param"].tobytes())
    dw_acc = np.sum(dw_a16.astype(np.int64) * dw_w16.astype(np.int64), axis=0)
    dw_exp = np.array(
        [max(-127, min(127, (int(dw_acc[i]) * int(dw_m[i]) + int(dw_c48[i])) >> int(dw_s[i]))) for i in range(16)],
        dtype=np.int8,
    )
    write_hex8(os.path.join(SIM_DIR, "s6_dw_a.hex"), dw_a16)
    write_hex8(os.path.join(SIM_DIR, "s6_dw_w.hex"), dw_w16)
    write_hex64(os.path.join(SIM_DIR, "s6_dw_c.hex"), dw_c48[:16])
    write_hex16(os.path.join(SIM_DIR, "s6_dw_m.hex"), dw_m[:16])
    write_hex8(os.path.join(SIM_DIR, "s6_dw_s.hex"), dw_s[:16])
    write_hex8(os.path.join(SIM_DIR, "s6_dw_e.hex"), dw_exp)

    # Compile & Run Vivado 2021.1 xsim
    sv_files = [
        os.path.join(RTL_DIR, "dsp48e2_cascade_chain.sv"),
        os.path.join(RTL_DIR, "pe_tile_core_v2.sv"),
        os.path.join(RTL_DIR, "vec_post_unit.sv"),
        os.path.join(RTL_DIR, "tb_v25_micro.sv"),
    ]
    vivado_bin = resolve_vivado_bin()
    glbl_v = os.path.join(os.path.dirname(os.path.normpath(vivado_bin)), "data", "verilog", "src", "glbl.v")

    def run_step(cmd):
        print(f">>> {' '.join(cmd)}", flush=True)
        r = subprocess.run(cmd, cwd=SIM_DIR, capture_output=True, text=True)
        if r.stdout:
            print(r.stdout.strip())
        if r.stderr:
            print(r.stderr.strip(), file=sys.stderr)
        if r.returncode != 0:
            raise SystemExit(r.returncode)

    run_step([vivado_tool(vivado_bin, "xvlog"), "--sv", "-L", "xpm"] + sv_files)
    run_step([vivado_tool(vivado_bin, "xvlog"), glbl_v])
    run_step([
        vivado_tool(vivado_bin, "xelab"),
        "-debug", "typical",
        "-L", "unisims_ver", "-L", "xpm",
        "work.tb_v25_micro", "work.glbl",
        "-s", "v25_micro_snap",
    ])
    run_step([vivado_tool(vivado_bin, "xsim"), "v25_micro_snap", "-runall"])


if __name__ == "__main__":
    main()
