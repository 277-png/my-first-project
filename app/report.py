"""结果落盘：逐事件 CSV、逐帧时序 CSV、汇总 JSON、统计图表。"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import VEHICLE_CLASSES_CN

# 让 matplotlib 支持中文
for _f in ["Microsoft YaHei", "SimHei", "SimSun"]:
    try:
        matplotlib.font_manager.findfont(_f, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [_f]
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

PALETTE = ["#2E86DE", "#EE5253", "#10AC84", "#F39C12", "#8E44AD", "#576574"]


def write_events_csv(events: list[dict], path: str | Path) -> None:
    path = Path(path)
    cols = ["frame", "time_sec", "zone", "track_id", "class_id", "lane", "direction",
            "direction_name", "speed_kmh", "anchor_x", "anchor_y"]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for e in events:
            row = dict(e)
            row["class_id"] = VEHICLE_CLASSES_CN.get(e["class_id"], e["class_id"])
            w.writerow({k: row[k] for k in cols})


def write_frames_csv(frames: list[dict], path: str | Path) -> None:
    path = Path(path)
    cols = ["frame", "time_sec", "active_vehicles", "cumulative_total", "speed_kmh"]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in frames:
            w.writerow({k: r[k] for k in cols})


def write_summary_json(summary: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def make_charts(frames: list[dict], events: list[dict], summary: dict,
                out_dir: str | Path, speed_limit: float = 60.0) -> list[str]:
    """生成 4 张统计图，并拼成一张 dashboard。返回生成的文件路径列表。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []

    times = np.array([f["time_sec"] for f in frames], dtype=float)
    cum = np.array([f["cumulative_total"] for f in frames], dtype=float)
    active = np.array([f["active_vehicles"] for f in frames], dtype=float)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=130)
    fig.suptitle("交通流量统计结果", fontsize=17, fontweight="bold")

    # (1) 累计车流曲线
    ax = axes[0][0]
    ax.plot(times, cum, color=PALETTE[0], lw=2.2, label="累计过车数")
    ax.fill_between(times, cum, color=PALETTE[0], alpha=0.15)
    ax.set_title("(a) 累计过车数随时间变化")
    ax.set_xlabel("时间 / s")
    ax.set_ylabel("累计车辆数 / 辆")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")

    # (2) 分车型柱状图
    ax = axes[0][1]
    class_items = sorted(summary["by_class"].items())
    names = [VEHICLE_CLASSES_CN.get(int(k), str(k)) for k, _ in class_items]
    vals = [v for _, v in class_items]
    bars = ax.bar(names, vals, color=PALETTE[: len(names)])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, str(v), ha="center", va="bottom",
                fontsize=11, fontweight="bold")
    ax.set_title("(b) 各车型过车数量")
    ax.set_ylabel("数量 / 辆")
    ax.grid(axis="y", alpha=0.3)

    # (3) 分车道分方向柱状图
    ax = axes[1][0]
    lane_keys = list(summary["lane_matrix"].keys())
    dir_names = list(summary["by_direction"].keys())
    x = np.arange(len(lane_keys))
    w = 0.8 / max(len(dir_names), 1)
    for i, dn in enumerate(dir_names):
        vals = [summary["lane_matrix"][k].get(dn, 0) for k in lane_keys]
        bars = ax.bar(x + (i - (len(dir_names) - 1) / 2) * w, vals, w, label=dn,
                      color=PALETTE[i])
        for b, v in zip(bars, vals):
            if v:
                ax.text(b.get_x() + b.get_width() / 2, v, str(v), ha="center",
                        va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(lane_keys, fontsize=8)
    ax.set_title("(c) 各车道双向车流量")
    ax.set_ylabel("数量 / 辆")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # (4) 车速分布
    ax = axes[1][1]
    speeds = [e["speed_kmh"] for e in events if e["speed_kmh"] > 0]
    if speeds:
        ax.hist(speeds, bins=12, color=PALETTE[2], edgecolor="white")
        ax.axvline(speed_limit, color=PALETTE[1], ls="--", lw=1.8,
                   label=f"限速 {speed_limit:.0f} km/h")
        ax.set_title(f"(d) 过线车速分布（均值 {np.mean(speeds):.1f} km/h）")
        ax.set_xlabel("车速 / (km/h)")
        ax.set_ylabel("车辆数")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, "无有效速度数据", ha="center", va="center")
        ax.set_title("(d) 过线车速分布")

    # 流量峰值示意：在累计曲线上标出斜率最大的区间
    if len(times) > 2:
        ax = axes[0][0]
        ax.set_title("(a) 累计过车数随时间变化（曲线越陡表示车流越密）")

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    dash = out_dir / "dashboard.png"
    fig.savefig(dash)
    plt.close(fig)
    paths.append(str(dash))

    # 单独保存车辆活跃度曲线（可用于分析拥堵）
    fig2, ax2 = plt.subplots(figsize=(10, 3.6), dpi=130)
    ax2.plot(times, active, color=PALETTE[3], lw=1.6)
    ax2.fill_between(times, active, color=PALETTE[3], alpha=0.2)
    ax2.set_title("画面内同时存在的车辆数（交通密度）")
    ax2.set_xlabel("时间 / s")
    ax2.set_ylabel("车辆数")
    ax2.grid(alpha=0.3)
    fig2.tight_layout()
    dens = out_dir / "density.png"
    fig2.savefig(dens)
    plt.close(fig2)
    paths.append(str(dens))

    return paths
