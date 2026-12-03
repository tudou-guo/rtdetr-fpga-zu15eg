#!/usr/bin/env python3
"""
RT-DETRv2-R18-DSP V3.0 ("RTD6") 任意长度视频 N=4 异步流水实时演示与导出工具
- 按每批 60 帧分段喂入 ZU15EG 真芯片 engine.infer_batch_pipelined()（长视频零内存爆炸，稳态 ~18.7 FPS）
- 叠加高清半透明实测 HUD（实测 N=4 流水 FPS、均帧耗时、PL 纯算时间、目标数）与分色检测框
- 自动调用 ffmpeg 转为 H.264/yuv420p（完美兼容 Jupyter <video>、浏览器、Windows 播放器与 PPT）
- 支持 Jupyter 复用已加载的 engine 一键运行 + 内联播放，也支持命令行独立运行
"""

import argparse
import os
import shutil
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

# 20-class Pascal VOC 高对比度配色表 (BGR)
VOC_PALETTE_BGR: List[Tuple[int, int, int]] = [
    (255, 178, 50),   # aeroplane
    (80, 230, 255),   # bicycle
    (120, 255, 180),  # bird
    (255, 140, 100),  # boat
    (200, 130, 255),  # bottle
    (0, 165, 255),    # bus
    (0, 230, 118),    # car
    (255, 105, 180),  # cat
    (180, 180, 80),   # chair
    (140, 220, 140),  # cow
    (160, 140, 255),  # diningtable
    (50, 200, 255),   # dog
    (100, 200, 255),  # horse
    (0, 215, 255),    # motorbike
    (90, 255, 90),    # person
    (120, 220, 120),  # pottedplant
    (230, 230, 100),  # sheep
    (220, 150, 180),  # sofa
    (255, 120, 60),   # train
    (255, 200, 120),  # tvmonitor
]


def _draw_frame_hud(
    bgr: np.ndarray,
    dets: List[Dict[str, Any]],
    frame_idx: int,
    total_frames: int,
    n_slots: int,
    batch_fps: float,
    batch_ms: float,
    hw_pure_ms: float,
) -> np.ndarray:
    """在帧画面上绘制高可读分色检测框 + 顶部半透明 V3.0 FPGA 实测 HUD 条。"""
    vis = bgr.copy()
    h, w = vis.shape[:2]
    scale_base = max(0.45, min(0.95, w / 1100.0))
    box_thick = max(2, int(round(w / 480.0)))

    for d in dets:
        x1, y1, x2, y2 = [int(round(v)) for v in d["box_xyxy_px"]]
        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(0, min(w - 1, x2))
        y2 = max(0, min(h - 1, y2))
        cid = int(d.get("class_id", 0)) % len(VOC_PALETTE_BGR)
        color = VOC_PALETTE_BGR[cid]

        cv2.rectangle(vis, (x1, y1), (x2, y2), color, box_thick, cv2.LINE_AA)
        label = f"{d['class']} {d['score']:.2f}"
        font_sc = max(0.42, scale_base * 0.82)
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_sc, 1)
        ty1 = max(0, y1 - th - base - 6)
        ty2 = ty1 + th + base + 6
        tx2 = min(w, x1 + tw + 8)
        cv2.rectangle(vis, (x1, ty1), (tx2, ty2), color, -1)
        cv2.putText(
            vis, label, (x1 + 4, ty2 - base - 3),
            cv2.FONT_HERSHEY_SIMPLEX, font_sc, (15, 15, 15), 1, cv2.LINE_AA,
        )

    # 顶部半透明黑底 HUD
    bar_h = max(34, int(round(h * 0.058)))
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (12, 16, 22), -1)
    cv2.addWeighted(overlay, 0.72, vis, 0.28, 0.0, vis)

    f_str = f"{frame_idx}/{total_frames}" if total_frames > 0 else f"{frame_idx}"
    hud_left = (
        f"ZU15EG V3.0 FPGA | N={n_slots} Pipe: {batch_fps:.2f} FPS ({batch_ms:.1f} ms/f) | "
        f"PL Pure: {hw_pure_ms:.1f} ms | Frame {f_str} | Objs: {len(dets)}"
    )
    hud_sc = max(0.42, min(0.75, w / 1450.0))
    hud_th = max(1, int(round(hud_sc * 2.2)))
    (htw, hth), _ = cv2.getTextSize(hud_left, cv2.FONT_HERSHEY_SIMPLEX, hud_sc, hud_th)
    if htw > w - 16:
        hud_sc = hud_sc * (w - 16) / float(max(1, htw))
        (htw, hth), _ = cv2.getTextSize(hud_left, cv2.FONT_HERSHEY_SIMPLEX, hud_sc, hud_th)
    ty = (bar_h + hth) // 2
    cv2.putText(vis, hud_left, (10, ty), cv2.FONT_HERSHEY_SIMPLEX, hud_sc, (110, 255, 210), hud_th, cv2.LINE_AA)
    return vis


def _transcode_h264(raw_mp4: str, final_mp4: str) -> bool:
    """使用 ffmpeg 转封装为 H.264 (yuv420p + faststart)，确保浏览器与 PPT 原生播放。"""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-i", raw_mp4,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        final_mp4,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    return res.returncode == 0 and os.path.exists(final_mp4) and os.path.getsize(final_mp4) > 0


def run_video_pipelined_demo(
    engine: Any,
    video_path: str,
    out_path: Optional[str] = None,
    batch_size: int = 60,
    max_frames: Optional[int] = None,
    score_thresh: float = 0.35,
    nms_iou: float = 0.50,
    out_fps: Optional[Union[float, str]] = None,
    play_in_notebook: bool = True,
    max_disp_width: int = 760,
) -> Dict[str, Any]:
    """
    对任意长度视频执行真芯片 V3.0 N=4 Ring-Buffer 异步流水检测，导出带实测 FPS 水印的 MP4 并在 Jupyter 播放。

    参数:
      - engine: 已初始化的 RtdetrV3FpgaEngine 实例
      - video_path: 输入视频路径 (.mp4/.avi/.mov/.mkv)
      - out_path: 输出视频路径（默认同目录 <stem>_v3_detected.mp4）
      - batch_size: 每批送入 infer_batch_pipelined 的帧数（默认 60，兼顾内存与满载稳态 ~18.7 FPS）
      - max_frames: 最多处理帧数（None 表示处理完整视频）
      - score_thresh / nms_iou: 置信度阈值与类别 NMS 阈值
      - out_fps: 输出视频帧率；None=保持原视频帧率，"measured"=按真芯片实测 FPS 封装
      - play_in_notebook: 在 Jupyter 中自动内联播放处理好的视频
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"找不到输入视频: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV 无法打开视频: {video_path}")

    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if not (1.0 <= src_fps <= 120.0):
        src_fps = 20.0
    src_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    est_total = min(src_total, max_frames) if (max_frames is not None and src_total > 0) else (max_frames or src_total)

    if out_path is None:
        stem, _ = os.path.splitext(video_path)
        out_path = f"{stem}_v3_detected.mp4"
    out_dir = os.path.dirname(os.path.abspath(out_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    raw_mp4 = out_path + ".raw_mp4v.mp4"

    write_fps = src_fps if (out_fps is None or out_fps == "measured") else float(out_fps)
    writer = cv2.VideoWriter(raw_mp4, cv2.VideoWriter_fourcc(*"mp4v"), write_fps, (src_w, src_h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"无法创建输出视频写入器: {raw_mp4}")

    print(
        f"[V3.0 视频流水开始] {os.path.basename(video_path)} ({src_w}x{src_h} @ {src_fps:.1f} FPS, "
        f"计划 {est_total if est_total > 0 else '全部'} 帧) | 引擎槽位 N={engine.num_slots}, batch={batch_size}"
    )

    total_frames = 0
    total_fpga_wall_ms = 0.0
    total_hw_pure_ms = 0.0
    total_objs = 0
    batch_idx = 0
    preview_frames: List[bytes] = []

    try:
        while True:
            if max_frames is not None and total_frames >= max_frames:
                break
            want = batch_size if max_frames is None else min(batch_size, max_frames - total_frames)
            chunk_bgr: List[np.ndarray] = []
            for _ in range(want):
                ok, frame = cap.read()
                if not ok:
                    break
                chunk_bgr.append(frame)
            if not chunk_bgr:
                break

            batch_idx += 1
            imgs_i8 = [engine.preprocess_bgr(f) for f in chunk_bgr]
            sizes = [(f.shape[1], f.shape[0]) for f in chunk_bgr]

            pipe = engine.infer_batch_pipelined(
                imgs_i8, is_rgb_int8=True, orig_sizes=sizes,
                score_thresh=score_thresh, nms_iou=nms_iou,
            )
            n_cur = pipe["num_frames"]
            b_wall = float(pipe["batch_wall_ms"])
            b_fps = float(pipe["steady_fps"])
            b_ms = float(pipe["avg_ms_per_frame"])
            b_hw = float(pipe["avg_hw_pure_ms"])
            n_slots = int(pipe["num_slots"])

            total_fpga_wall_ms += b_wall
            total_hw_pure_ms += b_hw * n_cur

            for j, (bgr, r) in enumerate(zip(chunk_bgr, pipe["results"])):
                total_frames += 1
                dets = r["detections"]
                total_objs += len(dets)
                vis = _draw_frame_hud(
                    bgr, dets, total_frames, est_total, n_slots, b_fps, b_ms, b_hw,
                )
                writer.write(vis)
                if play_in_notebook and len(preview_frames) < 180:
                    disp = (
                        cv2.resize(vis, (max_disp_width, int(round(max_disp_width * vis.shape[0] / vis.shape[1]))))
                        if vis.shape[1] > max_disp_width else vis
                    )
                    _, jpg = cv2.imencode(".jpg", disp, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                    preview_frames.append(jpg.tobytes())

            print(
                f"  [Batch {batch_idx:02d}] 帧 {total_frames - n_cur + 1:4d}..{total_frames:4d} | "
                f"N={n_slots} 实测={b_fps:5.2f} FPS ({b_ms:4.1f} ms/帧, PL纯算={b_hw:.1f} ms)"
            )
    finally:
        cap.release()
        writer.release()

    if total_frames == 0:
        if os.path.exists(raw_mp4):
            os.remove(raw_mp4)
        raise RuntimeError("输入视频未读出任何有效帧！")

    overall_fps = (1000.0 * total_frames) / max(total_fpga_wall_ms, 1e-6)
    overall_ms = total_fpga_wall_ms / float(total_frames)
    overall_hw_ms = total_hw_pure_ms / float(total_frames)

    # 若指定 out_fps == "measured"，用 ffmpeg 按实测 FPS 重封装；否则用 H.264 保证 PPT/浏览器原生播放
    h264_ok = False
    if out_fps == "measured" and shutil.which("ffmpeg"):
        cmd = [
            shutil.which("ffmpeg"), "-y", "-loglevel", "error",
            "-r", f"{overall_fps:.3f}", "-i", raw_mp4,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            out_path,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        h264_ok = res.returncode == 0 and os.path.exists(out_path) and os.path.getsize(out_path) > 0
    else:
        h264_ok = _transcode_h264(raw_mp4, out_path)

    if h264_ok:
        os.remove(raw_mp4)
        codec_tag = "H.264 (yuv420p, 兼容浏览器/PPT)"
    else:
        if os.path.exists(out_path):
            os.remove(out_path)
        os.replace(raw_mp4, out_path)
        codec_tag = "MPEG-4 (mp4v)"

    print(
        f"\n[V3.0 视频流水完成] 共 {total_frames} 帧 | 累计检出 {total_objs} 目标 | "
        f"FPGA 稳态平均={overall_fps:.2f} FPS ({overall_ms:.1f} ms/帧, PL纯算={overall_hw_ms:.1f} ms)\n"
        f"  输出视频: {out_path} [{codec_tag}]"
    )

    if play_in_notebook:
        try:
            from IPython.display import Image as IPyImage, Video, display

            if h264_ok:
                fsize = os.path.getsize(out_path)
                if fsize <= 25 * 1024 * 1024:
                    # <=25 MB 直接 base64 内嵌，兼容 PYNQ Jupyter Classic / Lab / 远程浏览器，绝不 404
                    display(Video(
                        out_path, embed=True, width=max_disp_width,
                        html_attributes="controls autoplay loop muted playsinline",
                    ))
                else:
                    rel_src = os.path.relpath(out_path, os.getcwd()).replace("\\", "/")
                    display(Video(
                        rel_src, embed=False, width=max_disp_width,
                        html_attributes="controls autoplay loop muted playsinline",
                    ))
            else:
                # 无 ffmpeg 时使用 Jupyter 原生逐帧实时播放（无闪烁）
                handle = None
                dt_target = 1.0 / max(overall_fps, 1.0)
                for jpg_bytes in preview_frames:
                    t0 = time.perf_counter()
                    if handle is None:
                        handle = display(IPyImage(data=jpg_bytes), display_id=True)
                    else:
                        handle.update(IPyImage(data=jpg_bytes))
                    rem = dt_target - (time.perf_counter() - t0)
                    if rem > 0:
                        time.sleep(rem)
        except Exception as exc:
            print(f"[提示] 内联播放跳过 ({exc})，可直接打开文件播放: {out_path}")

    return {
        "video_path": video_path,
        "out_path": out_path,
        "codec": codec_tag,
        "num_frames": total_frames,
        "total_objs": total_objs,
        "num_slots": int(engine.num_slots),
        "fpga_wall_ms": total_fpga_wall_ms,
        "avg_ms_per_frame": overall_ms,
        "steady_fps": overall_fps,
        "avg_hw_pure_ms": overall_hw_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="RT-DETRv2 V3.0 FPGA 视频 N=4 异步流水演示")
    parser.add_argument("video", type=str, help="输入视频路径 (.mp4/.avi/.mov)")
    parser.add_argument("-o", "--out", type=str, default=None, help="输出检测视频路径 (.mp4)")
    parser.add_argument("--batch", type=int, default=60, help="每批流水帧数 (默认 60)")
    parser.add_argument("--max-frames", type=int, default=None, help="最多处理帧数 (默认完整视频)")
    parser.add_argument("--thresh", type=float, default=0.35, help="置信度阈值 (默认 0.35)")
    parser.add_argument("--nms", type=float, default=0.50, help="类别 NMS IoU 阈值 (默认 0.50)")
    parser.add_argument("--sim", action="store_true", help="离线 C++ 仿真模式（PC 预览用）")
    parser.add_argument("--lib", type=str, default=None, help="指定 lib_rtdetr_ps.so/.dll 路径")
    args = parser.parse_args()

    from pynq_rtdetr import RtdetrV3FpgaEngine, resolve_deploy_file

    base_dir = os.path.dirname(os.path.abspath(__file__))
    bit_path = None if args.sim else resolve_deploy_file("rtdetr_zu15eg.bit", "rtdetr_zu15eg.bit", base_dir)
    weights_path = resolve_deploy_file("weights_hw_v2.bin", "../export_fpga/weights_hw_v2.bin", base_dir)
    manifest_path = resolve_deploy_file("model_manifest_v2.json", "../export_fpga/model_manifest_v2.json", base_dir)

    engine = RtdetrV3FpgaEngine(
        bit_path=bit_path, weights_path=weights_path, manifest_path=manifest_path,
        lib_path=args.lib, use_cpp_sim=args.sim,
    )
    try:
        run_video_pipelined_demo(
            engine, args.video, out_path=args.out, batch_size=args.batch,
            max_frames=args.max_frames, score_thresh=args.thresh, nms_iou=args.nms,
            play_in_notebook=False,
        )
    finally:
        engine.close()


if __name__ == "__main__":
    main()
