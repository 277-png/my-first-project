"""命令行入口：读取视频 -> YOLO 跟踪 -> 多区域越线计数 -> 输出视频与报表。"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from . import render, report
from .config import RunConfig, VEHICLE_CLASSES, VEHICLE_CLASSES_CN, ZoneConfig
from .counter import LineCounter, MultiCounter, VirtualLine


def _parse_line(s: str) -> tuple[float, float, float, float]:
    vals = [float(v) for v in s.replace(" ", "").split(",")]
    if len(vals) != 4:
        raise argparse.ArgumentTypeError("计数线格式应为 x1,y1,x2,y2")
    return tuple(vals)  # type: ignore[return-value]


def _parse_floats(s: str) -> list[float]:
    return [float(v) for v in s.replace(" ", "").split(",") if v != ""]


def build_counters(cfg: RunConfig) -> MultiCounter:
    """根据配置构造多区域计数器。"""
    counters: list[LineCounter] = []
    for z in cfg.zones:
        x1, y1, x2, y2 = z.line
        if z.bounds_x:
            if abs(y2 - y1) > 2:
                raise ValueError(f"区域 {z.name}: 使用 bounds_x 时计数线必须是水平线")
            line = VirtualLine.from_x_bounds(y1, z.bounds_x)
        else:
            line = VirtualLine((x1, y1), (x2, y2), lanes=z.lanes)
        counters.append(LineCounter(
            line, name=z.name, margin=cfg.line_margin, dir_names=z.dir_names,
            min_hits=cfg.min_track_hits, px_per_meter=z.px_per_meter,
            speed_scale=z.speed_scale,
        ))
    if not counters:
        raise ValueError("至少需要配置一个计数区域")
    return MultiCounter(counters)


def reset_tracker(model) -> None:
    """清空跟踪器状态，保证同一进程内多次运行互不干扰。"""
    try:
        if getattr(model, "predictor", None) is not None:
            for tr in getattr(model.predictor, "trackers", []) or []:
                tr.reset()
    except Exception:
        pass


def run_counting(cfg: RunConfig, progress_cb=None) -> dict:
    """执行一次完整的车流统计，返回汇总结果。"""
    from ultralytics import YOLO

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(cfg.source)
    if not cap.isOpened():
        raise FileNotFoundError(f"无法打开视频源：{cfg.source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    model = YOLO(cfg.model)
    multi = build_counters(cfg)

    writer = None
    frame_records: list[dict] = []
    t_start = time.time()
    idx, frame_no, prev_tick = 0, 0, time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if cfg.max_frames and idx >= cfg.max_frames:
            break
        if (frame_no - 1) % cfg.stride != 0:
            frame_no += 1
            continue
        if cfg.resize_width and frame.shape[1] != cfg.resize_width:
            scale = cfg.resize_width / frame.shape[1]
            frame = cv2.resize(frame, (cfg.resize_width, int(frame.shape[0] * scale)))

        t_sec = (frame_no - 1) / fps
        frame_no += 1

        res = model.track(
            frame, persist=True, tracker=cfg.tracker, classes=list(VEHICLE_CLASSES),
            conf=cfg.conf, iou=cfg.iou, imgsz=cfg.imgsz, device=cfg.device, verbose=False,
        )[0]

        dets = []
        boxes = res.boxes
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            cls_ids = boxes.cls.cpu().numpy().astype(int)
            ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None
            for k in range(len(xyxy)):
                x1, y1, x2, y2 = xyxy[k]
                dets.append({
                    "id": int(ids[k]) if ids is not None else -1 - k,
                    "cls": int(cls_ids[k]),
                    "anchor": ((x1 + x2) / 2.0, float(y2)),
                    "box": (x1, y1, x2, y2),
                })

        multi.update(dets, idx, t_sec)

        # ---------- 渲染 ----------
        vis = frame.copy()
        zone_labels = []
        for c in multi.counters:
            render.draw_line(vis, c.line, c.lane_totals())
            zone_labels.append((int(c.line.p1[0]) + 4, int(c.line.p1[1]) - 34, c.name))
        for det in dets:
            st = next((c.tracks[det["id"]] for c in multi.counters
                       if det["id"] in c.tracks), None)
            render.draw_detection(
                vis, det["box"], det["id"], det["cls"],
                VEHICLE_CLASSES.get(det["cls"], str(det["cls"])),
                st.speed_kmh if st else None,
            )
            if st is not None and len(st.flow) > 1:
                render.draw_trail(vis, [(int(x), int(y)) for _, x, y in st.flow], det["cls"])

        summary_now = multi.summary()
        first = multi.counters[0]
        speeds = [first.tracks[d["id"]].speed_kmh for d in dets if d["id"] in first.tracks]
        now = time.time()
        cur_fps = 1.0 / max(now - prev_tick, 1e-6)
        prev_tick = now

        hud_lines = [
            (f"帧 {idx:04d} | {t_sec:5.2f}s | 处理 {cur_fps:4.1f} FPS", 16, (200, 220, 255, 255)),
            (f"总车流：{summary_now['total']} 辆", 24, (120, 255, 180, 255)),
        ]
        for z in summary_now["zones"]:
            dirs = "  ".join(f"{k} {v}" for k, v in z["by_direction"].items())
            hud_lines.append((f"{z['zone']}：{z['total']} 辆（{dirs}）", 16, (255, 255, 255, 255)))
            lanes = " ".join(f"L{k[1:]}:{v}" for k, v in z["by_lane"].items())
            hud_lines.append((f"    车道 {lanes}", 15, (255, 235, 160, 255)))
        hud_lines.append((f"车辆均速：{np.mean(speeds):.1f} km/h" if speeds else "车辆均速：--",
                          16, (160, 210, 255, 255)))
        canvas = render.Canvas(vis)
        render.draw_hud(canvas, {"lines": hud_lines}, width=380)
        for x, y, t in zone_labels:
            canvas.text((x, y), t, size=20, color=(90, 240, 255))
        vis = canvas.result()

        if writer is None and cfg.save_video:
            writer = cv2.VideoWriter(
                str(out_dir / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                fps / max(cfg.stride, 1), (vis.shape[1], vis.shape[0]),
            )
        if writer is not None:
            writer.write(vis)

        frame_records.append({
            "frame": idx,
            "time_sec": round(t_sec, 3),
            "active_vehicles": len(dets),
            "cumulative_total": summary_now["total"],
            "speed_kmh": round(float(np.mean(speeds)), 1) if speeds else 0.0,
        })
        idx += 1
        if progress_cb and idx % 5 == 0:
            progress_cb(idx, total_frames)

    cap.release()
    if writer is not None:
        writer.release()
    elapsed = time.time() - t_start

    # ---------- 汇总 ----------
    events = multi.events
    summary = multi.summary()
    speeds_all = [e["speed_kmh"] for e in events if e["speed_kmh"] > 0]
    summary = {
        "source": str(cfg.source),
        "frames_processed": idx,
        "video_fps": round(fps, 2),
        "duration_sec": round(idx * cfg.stride / fps, 2),
        "elapsed_sec": round(elapsed, 2),
        "throughput_fps": round(idx / elapsed, 2) if elapsed else 0,
        "model": cfg.model,
        "imgsz": cfg.imgsz,
        "conf": cfg.conf,
        "speed_limit_kmh": cfg.speed_limit_kmh,
        **summary,
        "class_names_cn": {VEHICLE_CLASSES_CN.get(k, str(k)): v
                           for k, v in summary["by_class"].items()},
        "avg_speed_kmh": round(float(np.mean(speeds_all)), 2) if speeds_all else 0.0,
        "p85_speed_kmh": round(float(np.percentile(speeds_all, 85)), 2) if speeds_all else 0.0,
        "max_speed_kmh": round(float(np.max(speeds_all)), 2) if speeds_all else 0.0,
        "overspeed_count": sum(1 for s in speeds_all if s > cfg.speed_limit_kmh),
        "avg_concurrent": round(float(np.mean([r["active_vehicles"] for r in frame_records])), 2)
        if frame_records else 0.0,
        "peak_concurrent": int(max([r["active_vehicles"] for r in frame_records], default=0)),
    }

    report.write_events_csv(events, out_dir / "events.csv")
    report.write_frames_csv(frame_records, out_dir / "frames.csv")
    report.write_summary_json(summary, out_dir / "summary.json")
    report.make_charts(frame_records, events, summary, out_dir, cfg.speed_limit_kmh)
    cfg.to_json(out_dir / "run_config.json")
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="基于 Ultralytics YOLO 的多车道车流统计系统",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--source", default="assets/cartraffic03.mp4", help="输入视频路径")
    p.add_argument("--model", default="weights/yolo11n.pt", help="YOLO 权重")
    p.add_argument("--out", default="outputs/run", help="输出目录")
    p.add_argument("--config", default=None, help="多区域配置 JSON（优先于 --line）")
    p.add_argument("--line", type=_parse_line, default=None, help="单区域计数线 x1,y1,x2,y2")
    p.add_argument("--lane-bounds", type=_parse_floats, default=None,
                   help="水平线上的车道边界 x 坐标，如 580,753,932,1097,1272")
    p.add_argument("--zone-name", default="主断面", help="区域名称")
    p.add_argument("--lanes", type=int, default=3, help="车道数（未给边界时按等分）")
    p.add_argument("--px-per-meter", type=float, default=20.0, help="像素/米 标定值")
    p.add_argument("--speed-limit", type=float, default=100.0, help="限速 km/h")
    p.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    p.add_argument("--iou", type=float, default=0.5, help="NMS IoU 阈值")
    p.add_argument("--imgsz", type=int, default=640, help="推理尺寸")
    p.add_argument("--device", default="cpu", help="推理设备 cpu / 0")
    p.add_argument("--stride", type=int, default=1, help="抽帧步长")
    p.add_argument("--resize-width", type=int, default=None, help="缩放画面宽度")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.config:
        cfg = RunConfig.from_json(args.config)
        if args.source:
            cfg.source = args.source
        if args.out != "outputs/run":
            cfg.out_dir = args.out
    else:
        line = args.line or (100, 200, 1100, 200)
        cfg = RunConfig(
            source=args.source, model=args.model, out_dir=args.out,
            zones=[ZoneConfig(
                name=args.zone_name, line=line, lanes=args.lanes,
                bounds_x=args.lane_bounds, px_per_meter=args.px_per_meter,
            )],
            speed_limit_kmh=args.speed_limit, conf=args.conf, iou=args.iou,
            imgsz=args.imgsz, device=args.device, stride=args.stride,
            resize_width=args.resize_width,
        )
    cfg.stride = args.stride
    if args.device != "cpu":
        cfg.device = args.device
    summary = run_counting(cfg)
    print("\n================ 统计结果 ================")
    print(f"总车流      : {summary['total']} 辆（{summary['duration_sec']}s 视频）")
    for z in summary["zones"]:
        print(f"  - {z['zone']}: {z['total']} 辆  {z['by_direction']}  车道 {z['by_lane']}")
    print(f"分车型      : {summary['class_names_cn']}")
    print(f"平均车速    : {summary['avg_speed_kmh']} km/h（P85 {summary['p85_speed_kmh']}，"
          f"最高 {summary['max_speed_kmh']}）")
    print(f"超速车辆    : {summary['overspeed_count']} 辆（限速 {summary['speed_limit_kmh']}）")
    print(f"平均同屏车辆: {summary['avg_concurrent']}（峰值 {summary['peak_concurrent']}）")
    print(f"推理吞吐    : {summary['throughput_fps']} FPS（{cfg.device}）")
    print(f"输出目录    : {Path(cfg.out_dir).resolve()}")
    print("==========================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
