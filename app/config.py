"""全局配置：检测类别、计数区域（多条计数线）、标定参数等。"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

# COCO 数据集中与交通相关的类别索引 -> 名称
VEHICLE_CLASSES: dict[int, str] = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
VEHICLE_CLASSES_CN: dict[int, str] = {
    2: "小汽车", 3: "摩托车", 5: "公交车", 7: "卡车",
}


@dataclass
class ZoneConfig:
    """一个计数区域（一条虚拟计数线）。"""

    name: str = "主线"
    line: tuple[float, float, float, float] = (0, 0, 1, 1)   # x1,y1,x2,y2
    lanes: int = 1                                          # 等分车道数
    bounds_x: list[float] | None = None                     # 水平线上的车道边界 x 坐标
    dir_names: tuple[str, str] = ("驶近", "驶离")             # 两个方向的名称
    px_per_meter: float = 20.0                              # 该区域的像素/米标定值
    speed_scale: float = 1.0                                # 车速校正系数（补偿视频播放速率）

    @classmethod
    def from_dict(cls, d: dict) -> "ZoneConfig":
        return cls(
            name=d.get("name", "主线"),
            line=tuple(d["line"]),  # type: ignore[arg-type]
            lanes=int(d.get("lanes", 1)),
            bounds_x=d.get("bounds_x") or d.get("bounds"),
            dir_names=tuple(d.get("dir_names", ("驶近", "驶离"))),  # type: ignore[arg-type]
            px_per_meter=float(d.get("px_per_meter", 20.0)),
            speed_scale=float(d.get("speed_scale", 1.0)),
        )


@dataclass
class RunConfig:
    """一次统计任务的全部可调参数。"""

    source: str = "assets/cartraffic03.mp4"
    model: str = "weights/yolo11n.pt"
    out_dir: str = "outputs/run"
    zones: list[ZoneConfig] = field(default_factory=list)
    speed_limit_kmh: float = 100.0     # 高速公路限速
    conf: float = 0.25
    iou: float = 0.5
    imgsz: int = 640
    device: str = "cpu"
    tracker: str = "bytetrack.yaml"
    stride: int = 1
    max_frames: int | None = None      # 最多处理多少帧（用于快速试跑）
    save_video: bool = True            # 是否输出标注视频（做对比实验时可关闭）
    resize_width: int | None = None
    line_margin: float = 3.0
    min_track_hits: int = 3

    @classmethod
    def from_dict(cls, d: dict) -> "RunConfig":
        zones = [ZoneConfig.from_dict(z) for z in d.get("zones", [])]
        kwargs = {k: v for k, v in d.items() if k in cls.__dataclass_fields__ and k != "zones"}
        return cls(zones=zones, **kwargs)

    @classmethod
    def from_json(cls, path: str | Path) -> "RunConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8"
        )
