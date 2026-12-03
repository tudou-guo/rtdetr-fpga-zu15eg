#!/usr/bin/env python3
"""
run_v3_xsim_gates.py — Pre-Synth Gate 3 & Gate 4 Automated Vivado xsim Runner
Owned by @vivado-risk-critic (RT-DETRv2 V3.0 "RTD6" Verification)

Runs three mandatory pre-synthesis checks:
  1. Redline Immutability Audit (SHA-256 verification of the 5 zero-touch files:
     pe_tile_core_v2.sv, dsp48e2_cascade_chain.sv, rtdetr_clk_gen.sv,
     rtdetr_v25.xdc, onchip_mem_subsys_v2.sv).
  2. Gate 3 (`tb_v3_axi_stress.sv`): 7-test AXI4 protocol assertion & stress
     suite (4KB boundaries, 40-bit DDR_HIGH/LOW, BVALID barrier trap, in-flight
     SOFT_RST Quiesce-Drain + recovery, Watchdog + SLVERR, 4-engine overlap +
     err_uram_conflict).
  3. Gate 4 (`tb_v3_cmd_chain.sv`): 7-case directed V3.0 Bit-Exact ISA suite +
     real-weight Gate 2 golden slice replay from `hw/rtl/sim_v3/`.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
from typing import List, Optional

RTL_DIR = os.path.dirname(os.path.abspath(__file__))
HW_DIR = os.path.dirname(RTL_DIR)
VIVADO_DIR = os.path.join(HW_DIR, "vivado")
SIM_V3_DIR = os.path.join(RTL_DIR, "sim_v3")
WORK_DIR = os.path.join(SIM_V3_DIR, "xsim_work")
IS_WIN = (os.name == "nt")


def resolve_vivado_bin(override: Optional[str] = None) -> str:
    """Resolve Vivado bin directory from --vivado-bin, VIVADO_BIN, XILINX_VIVADO, or PATH."""
    if override:
        return os.path.abspath(override)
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
        "Vivado bin directory not found. Set VIVADO_BIN or XILINX_VIVADO environment variable, "
        "add Vivado bin to PATH, or pass --vivado-bin /path/to/Vivado/2021.1/bin."
    )


def vivado_tool(vivado_bin: str, name: str) -> str:
    return os.path.join(vivado_bin, f"{name}.bat" if IS_WIN else name)


def resolve_glbl_v(vivado_bin: str) -> str:
    vivado_root = os.path.dirname(os.path.normpath(vivado_bin))
    glbl = os.path.join(vivado_root, "data", "verilog", "src", "glbl.v")
    if not os.path.exists(glbl):
        raise FileNotFoundError(f"Vivado glbl.v not found at {glbl}")
    return glbl


VIVADO_BIN = ""
GLBL_V = ""

# Baseline SHA-256 hashes captured before V3.0 implementation started.
# ANY change to these 5 files is a hard redline violation!
REDLINE_SHA256 = {
    os.path.join(RTL_DIR, "pe_tile_core_v2.sv"):
        "1e33cb9b80ffb0d0d1aedca2d283a473bce35f8987017c21b998616a044af0c2",
    os.path.join(RTL_DIR, "dsp48e2_cascade_chain.sv"):
        "3a83d0d0661dde20c4b1c7851c22a12144489cbd99e8c9507763d264961efe14",
    os.path.join(RTL_DIR, "rtdetr_clk_gen.sv"):
        "e59e2561b5e24a0994ebbd58114dae45121a8d1d89980e52790205e4c3f8da76",
    os.path.join(VIVADO_DIR, "rtdetr_v25.xdc"):
        "0d0e11f9b857783f1f90b009d772f098f6fd8ab2fce06dc01ef285bcaeadaaa0",
    os.path.join(RTL_DIR, "onchip_mem_subsys_v2.sv"):
        "bea4c227952f4456c3eb7bc5018e5d133e0b4faaebe824bac75969d9a09ca5ec",
}

V3_RTL_SOURCES = [
    "dsp48e2_cascade_chain.sv",
    "pe_tile_core_v2.sv",
    "vec_post_unit.sv",
    "onchip_mem_subsys_v2.sv",
    "rtdetr_v3_axi_master.sv",
    "rtdetr_accel_top.sv",
    "rtdetr_accel_wrapper.v",
]


def check_redlines() -> None:
    print("=== [REDLINE AUDIT] Verifying 5 zero-touch files (SHA-256) ===", flush=True)
    bad = []
    for path, expected in REDLINE_SHA256.items():
        if not os.path.exists(path):
            bad.append(f"MISSING: {path}")
            continue
        actual = hashlib.sha256(open(path, "rb").read()).hexdigest()
        ok = (actual == expected)
        print(f"  [{'OK' if ok else 'MODIFIED!'}] {os.path.basename(path):28s} {actual[:16]}...", flush=True)
        if not ok:
            bad.append(f"MODIFIED: {path} (got {actual}, exp {expected})")
    if bad:
        raise RuntimeError("REDLINE VIOLATION DETECTED:\n  " + "\n  ".join(bad))
    print("=== [REDLINE AUDIT PASS] All 5 redline files 100% untouched! ===\n", flush=True)


def write_hex128_le(path: str, raw: bytes) -> int:
    """Write little-endian 128-bit hex lines (32 hex chars/line, MSB first per Verilog $readmemh)."""
    pad = (-len(raw)) % 16
    buf = raw + (b"\x00" * pad)
    n_beats = len(buf) // 16
    with open(path, "w", encoding="utf-8") as f:
        for i in range(n_beats):
            chunk = buf[i * 16 : (i + 1) * 16]
            val = int.from_bytes(chunk, "little")
            f.write(f"{val:032x}\n")
    return n_beats


def write_hex32(path: str, vals: List[int]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for v in vals:
            f.write(f"{int(v) & 0xFFFFFFFF:08x}\n")


def prepare_real_slices(work_dir: str) -> int:
    """
    Convert Gate 2 real-weight golden exports in `hw/rtl/sim_v3/` into
    `slice_<i>_{meta,r0,r1,cmd,exp}.hex` inside `work_dir` for `tb_v3_cmd_chain.sv`.
    Supports manifest JSON (`manifest.json` or `slices.json` or `gate4_manifest.json`)
    pointing to raw `.bin` / `.npy` files. Returns number of prepared slices.
    """
    manifest_path: Optional[str] = None
    for cand in ("gate4_manifest.json", "manifest.json", "slices.json"):
        p = os.path.join(SIM_V3_DIR, cand)
        if os.path.exists(p):
            manifest_path = p
            break
    if manifest_path is None:
        print(f"[INFO] No real-weight manifest found in {SIM_V3_DIR} yet (running directed Gate 4 only).", flush=True)
        return 0

    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    slices = data["slices"] if isinstance(data, dict) and "slices" in data else data
    if not isinstance(slices, list) or len(slices) == 0:
        return 0

    def load_bytes(rel_or_abs: Optional[str]) -> bytes:
        if not rel_or_abs:
            return b""
        p = rel_or_abs if os.path.isabs(rel_or_abs) else os.path.join(SIM_V3_DIR, rel_or_abs)
        if p.endswith(".npy"):
            import numpy as np
            return np.load(p).tobytes()
        with open(p, "rb") as bf:
            return bf.read()

    count = 0
    for idx, sl in enumerate(slices):
        cmd_raw = load_bytes(sl.get("cmd_file") or sl.get("cmds_bin"))
        exp_raw = load_bytes(sl.get("exp_file") or sl.get("expected_bin"))
        r0_raw = load_bytes(sl.get("r0_file") or sl.get("base0_bin") or sl.get("weights_bin"))
        r1_raw = load_bytes(sl.get("r1_file") or sl.get("base1_bin") or sl.get("input_bin"))
        if not cmd_raw or not exp_raw:
            continue

        n_cmd_beats = write_hex128_le(os.path.join(work_dir, f"slice_{count}_cmd.hex"), cmd_raw)
        n_cmd = sl.get("cmd_count", n_cmd_beats // 2)
        n_exp_beats = write_hex128_le(os.path.join(work_dir, f"slice_{count}_exp.hex"), exp_raw)
        has_r0 = 1 if r0_raw else 0
        has_r1 = 1 if r1_raw else 0
        if has_r0:
            write_hex128_le(os.path.join(work_dir, f"slice_{count}_r0.hex"), r0_raw)
        if has_r1:
            write_hex128_le(os.path.join(work_dir, f"slice_{count}_r1.hex"), r1_raw)

        meta = [
            int(n_cmd),
            int(sl.get("pc_start", 0)),
            int(sl.get("pc_end", n_cmd - 1)),
            int(sl.get("out_base_sel", 3)),
            int(sl.get("out_beat_off", 0)),
            int(sl.get("exp_beats", n_exp_beats)),
            has_r0,
            has_r1,
        ]
        write_hex32(os.path.join(work_dir, f"slice_{count}_meta.hex"), meta)
        print(f"  [REAL SLICE {count}] name={sl.get('name', f'slice_{idx}')} cmds={n_cmd} exp_beats={meta[5]}", flush=True)
        count += 1
    return count


def run_cmd(cmd: List[str], cwd: str, log_path: Optional[str] = None) -> str:
    print(f">>> {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    if log_path:
        with open(log_path, "w", encoding="utf-8") as lf:
            lf.write(combined)
    if proc.stdout:
        print(proc.stdout.strip(), flush=True)
    if proc.stderr:
        print(proc.stderr.strip(), file=sys.stderr, flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}")
    return combined


def compile_rtl_and_tbs(work_dir: str, tb_files: List[str]) -> None:
    sv_paths = []
    v_paths = []
    for name in V3_RTL_SOURCES:
        p = os.path.join(RTL_DIR, name)
        if not os.path.exists(p):
            raise FileNotFoundError(f"Required V3.0 RTL source missing: {p}")
        if name.endswith(".sv"):
            sv_paths.append(p)
        else:
            v_paths.append(p)
    for tb in tb_files:
        sv_paths.append(os.path.join(RTL_DIR, tb))

    run_cmd(
        [vivado_tool(VIVADO_BIN, "xvlog"), "--sv", "-i", RTL_DIR, "-L", "xpm"] + sv_paths,
        cwd=work_dir,
        log_path=os.path.join(work_dir, "xvlog_sv.log"),
    )
    run_cmd(
        [vivado_tool(VIVADO_BIN, "xvlog"), "-i", RTL_DIR] + v_paths + [GLBL_V],
        cwd=work_dir,
        log_path=os.path.join(work_dir, "xvlog_v.log"),
    )


def elab_gate(work_dir: str, top: str, snap: str) -> None:
    run_cmd(
        [
            vivado_tool(VIVADO_BIN, "xelab"),
            "-debug", "off",
            "-L", "unisims_ver", "-L", "xpm",
            f"work.{top}", "work.glbl",
            "-s", snap,
        ],
        cwd=work_dir,
        log_path=os.path.join(work_dir, f"xelab_{snap}.log"),
    )


def sim_gate(
    work_dir: str,
    snap: str,
    marker: str,
    plusargs: Optional[List[str]] = None,
    run_tag: Optional[str] = None,
    isolate: bool = False,
) -> str:
    tag = run_tag or snap
    log_file = os.path.join(work_dir, f"xsim_{tag}.log")
    if isolate:
        # Vivado xsim overwrites xsim.dir/<snap>/xsim_script.tcl and xsim.jou in cwd!
        # Isolate each parallel worker into its own directory with a private snapshot copy.
        run_dir = os.path.join(work_dir, f"run_{tag}")
        if os.path.exists(run_dir):
            shutil.rmtree(run_dir)
        os.makedirs(os.path.join(run_dir, "xsim.dir"), exist_ok=True)
        shutil.copytree(
            os.path.join(work_dir, "xsim.dir", snap),
            os.path.join(run_dir, "xsim.dir", snap),
        )
        for hex_path in glob.glob(os.path.join(work_dir, "slice_*.hex")):
            dst = os.path.join(run_dir, os.path.basename(hex_path))
            try:
                os.link(hex_path, dst)
            except OSError:
                shutil.copy2(hex_path, dst)
        exec_cwd = run_dir
    else:
        exec_cwd = work_dir

    xsim_cmd = [
        vivado_tool(VIVADO_BIN, "xsim"),
        snap,
        "-runall",
        "-log", log_file,
    ]
    if plusargs:
        # Windows cmd.exe splits '=' inside .bat arguments; pass via -f option file!
        arg_file = os.path.join(exec_cwd, f"{tag}_plusargs.f")
        with open(arg_file, "w", encoding="utf-8") as af:
            for pa in plusargs:
                af.write(f"-testplusarg {pa}\n")
        xsim_cmd.extend(["-f", arg_file])
    out = run_cmd(xsim_cmd, cwd=exec_cwd)
    if marker not in out:
        raise RuntimeError(f"Gate {tag} did NOT emit expected pass marker '{marker}'!")
    return out


def run_gate(work_dir: str, top: str, snap: str, marker: str, plusargs: Optional[List[str]] = None) -> None:
    elab_gate(work_dir, top, snap)
    sim_gate(work_dir, snap, marker, plusargs=plusargs)


def main() -> None:
    global VIVADO_BIN, GLBL_V
    ap = argparse.ArgumentParser(description="RT-DETRv2 V3.0 Pre-Synth Gate 3 & Gate 4 xsim Runner")
    ap.add_argument("--gate3", action="store_true", help="Run Gate 3 AXI4 stress suite only")
    ap.add_argument("--gate4", action="store_true", help="Run Gate 4 command-chain suite only")
    ap.add_argument("--directed-only", action="store_true", help="Skip Part B real-weight slices in Gate 4")
    ap.add_argument("--skip-directed", action="store_true", help="Skip Part A directed cases in Gate 4")
    ap.add_argument("--skip-redlines", action="store_true", help="Skip redline SHA-256 check (debug only)")
    ap.add_argument("--vivado-bin", default=None, help="Path to Vivado bin/ directory (or set VIVADO_BIN / XILINX_VIVADO)")
    ap.add_argument("--work-dir", default=WORK_DIR, help="Override xsim working directory")
    ap.add_argument("--jobs", type=int, default=4, help="Max parallel isolated xsim workers for Gate 4")
    args = ap.parse_args()

    VIVADO_BIN = resolve_vivado_bin(args.vivado_bin)
    GLBL_V = resolve_glbl_v(VIVADO_BIN)

    work_dir = os.path.abspath(args.work_dir)
    run_g3 = args.gate3 or (not args.gate3 and not args.gate4)
    run_g4 = args.gate4 or (not args.gate3 and not args.gate4)

    os.makedirs(work_dir, exist_ok=True)
    if not args.skip_redlines:
        check_redlines()

    tbs = []
    if run_g3:
        tbs.append("tb_v3_axi_stress.sv")
    if run_g4:
        tbs.append("tb_v3_cmd_chain.sv")

    compile_rtl_and_tbs(work_dir, tbs)

    if run_g3:
        print("\n=== [GATE 3] Running tb_v3_axi_stress (AXI4 Protocol + Quiesce Stress) ===", flush=True)
        run_gate(work_dir, "tb_v3_axi_stress", "v3_gate3_snap", "[GATE3 PASS]")

    if run_g4:
        print("\n=== [GATE 4] Running tb_v3_cmd_chain (Directed ISA + Real-Weight Slices) ===", flush=True)
        n_real = 0 if args.directed_only else prepare_real_slices(work_dir)
        elab_gate(work_dir, "tb_v3_cmd_chain", "v3_gate4_snap")
        jobs = []
        if not args.skip_directed:
            jobs.append(("gate4_directed", ["REAL_SLICE_COUNT=0"]))
        for si in range(n_real):
            jobs.append((
                f"gate4_slice_{si}",
                [f"REAL_SLICE_COUNT={n_real}", "SKIP_DIRECTED=1", f"SLICE_START={si}", f"SLICE_END={si}"],
            ))
        n_workers = max(1, min(len(jobs), int(args.jobs)))
        print(f"  Launching {len(jobs)} isolated xsim Gate 4 jobs (max_workers={n_workers})...", flush=True)
        failures = []
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            futs = {
                ex.submit(sim_gate, work_dir, "v3_gate4_snap", "[GATE4 PASS]", pa, tag, True): tag
                for (tag, pa) in jobs
            }
            for fut in as_completed(futs):
                tag = futs[fut]
                try:
                    fut.result()
                    print(f"  >>> [OK] {tag} PASSED!", flush=True)
                except Exception as exc:
                    print(f"  >>> [FAIL] {tag}: {exc}", file=sys.stderr, flush=True)
                    failures.append((tag, str(exc)))
        if failures:
            raise RuntimeError("Gate 4 failures:\n  " + "\n  ".join(f"{t}: {e}" for t, e in failures))

    print("\n======================================================================")
    print("  ALL REQUESTED V3.0 PRE-SYNTH XSIM GATES PASSED (0 ERRORS)!")
    print("======================================================================")


if __name__ == "__main__":
    main()
