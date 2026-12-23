"""批量对比实验：不同置信度阈值 / 输入分辨率 / 模型 / 计数断面位置下的统计一致性。

运行后会生成 docs/experiments.md 与 docs/experiments.csv。
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.cli import run_counting                      # noqa: E402
from app.config import RunConfig, ZoneConfig          # noqa: E402

BASE = json.loads((ROOT / "configs" / "demo_highway.json").read_text(encoding="utf-8"))


def variant(name: str, **overrides) -> tuple[str, RunConfig]:
    d = copy.deepcopy(BASE)
    d.update({k: v for k, v in overrides.items() if k != "zones"})
    if "line_y" in overrides:
        for z in d["zones"]:
            z["line"][1] = overrides["line_y"]
            z["line"][3] = overrides["line_y"]
    d["out_dir"] = f"outputs/exp_{name}"
    d["save_video"] = False
    cfg = RunConfig.from_dict(d)
    return name, cfg


EXPERIMENTS = [
    ("baseline", dict()),
    ("conf0.45", dict(conf=0.45)),
    ("imgsz480", dict(imgsz=480)),
    ("yolo11s", dict(model="weights/yolo11s.pt")),
    ("line_y420", dict(line_y=420)),
    ("line_y300", dict(line_y=300)),
]


def main() -> None:
    rows = []
    for name, kw in EXPERIMENTS:
        label, cfg = variant(name, **kw)
        print(f"\n>>> 运行实验 {label} ...", flush=True)
        s = run_counting(cfg)
        rows.append({
            "实验": label,
            "模型": Path(cfg.model).stem,
            "conf": cfg.conf,
            "imgsz": cfg.imgsz,
            "断面y": cfg.zones[0].line[1],
            "总车辆数": s["total"],
            "右幅": s["zones"][0]["total"],
            "左幅": s["zones"][1]["total"],
            "平均车速": s["avg_speed_kmh"],
            "吞吐(FPS)": s["throughput_fps"],
        })

    out = ROOT / "docs"
    out.mkdir(exist_ok=True)
    import csv
    with (out / "experiments.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    lines = ["# 对比实验结果", "",
             "| " + " | ".join(rows[0].keys()) + " |",
             "|" + "---|" * len(rows[0])]
    for r in rows:
        lines.append("| " + " | ".join(str(v) for v in r.values()) + " |")
    (out / "experiments.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n结果已写入 docs/experiments.md")


if __name__ == "__main__":
    main()
