"""画面渲染：计数线、目标框、轨迹尾迹与中文 HUD 信息面板。"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .counter import VirtualLine

_FONT_PATHS = [
    r"C:/Windows/Fonts/msyh.ttc",      # 微软雅黑
    r"C:/Windows/Fonts/msyhbd.ttc",
    r"C:/Windows/Fonts/simhei.ttf",    # 黑体
    r"C:/Windows/Fonts/simsun.ttc",
]
FONT_PATH = next((p for p in _FONT_PATHS if __import__("os").path.exists(p)), None)

# 每个类别对应一种颜色（BGR）
CLASS_COLORS = {
    2: (60, 200, 60),      # 小汽车
    3: (255, 170, 0),      # 摩托车
    5: (0, 140, 255),      # 公交车
    7: (255, 80, 80),      # 卡车
}
LANE_COLORS = [(0, 220, 255), (255, 120, 255), (120, 255, 180), (255, 220, 120)]


def _font(size: int) -> ImageFont.FreeTypeFont:
    if FONT_PATH:
        return ImageFont.truetype(FONT_PATH, size)
    return ImageFont.load_default()


class Canvas:
    """把一帧 OpenCV 图像包装成便于绘制中文的 PIL 画布。"""

    def __init__(self, frame: np.ndarray):
        self._bgr = frame
        self.img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        self.draw = ImageDraw.Draw(self.img, "RGBA")

    def text(self, xy, s, size=18, color=(255, 255, 255), anchor="la", shadow=True):
        f = _font(size)
        x, y = xy
        if shadow:
            self.draw.text((x + 1, y + 1), s, font=f, fill=(0, 0, 0, 160), anchor=anchor)
        self.draw.text((x, y), s, font=f, fill=color, anchor=anchor)

    def panel(self, xy, w, h, radius=10, fill=(0, 0, 0, 130)):
        x, y = xy
        self.draw.rounded_rectangle([x, y, x + w, y + h], radius=radius, fill=fill,
                                    outline=(255, 255, 255, 60), width=1)

    def result(self) -> np.ndarray:
        return cv2.cvtColor(np.array(self.img), cv2.COLOR_RGB2BGR)


def draw_line(img: np.ndarray, line: VirtualLine, active_lane_counts: list[int] | None = None,
              zone_name: str | None = None):
    """绘制虚拟计数线，并按车道分段着色、标注车道号（英文，中文名称由 Canvas 绘制）。"""
    p1 = (int(line.p1[0]), int(line.p1[1]))
    p2 = (int(line.p2[0]), int(line.p2[1]))
    cv2.line(img, p1, p2, (255, 255, 255), 5, cv2.LINE_AA)
    for i in range(line.lanes):
        t0, t1 = line.boundaries[i], line.boundaries[i + 1]
        a = (int(line.p1[0] + line.dx * t0), int(line.p1[1] + line.dy * t0))
        b = (int(line.p1[0] + line.dx * t1), int(line.p1[1] + line.dy * t1))
        color = LANE_COLORS[i % len(LANE_COLORS)]
        cv2.line(img, a, b, color, 3, cv2.LINE_AA)
        mid = ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2)
        cv2.circle(img, mid, 4, color, -1, cv2.LINE_AA)
        label = f"L{i + 1}"
        if active_lane_counts is not None:
            label += f":{active_lane_counts[i]}"
        cv2.putText(img, label, (mid[0] - 22, mid[1] - 12), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, label, (mid[0] - 22, mid[1] - 12), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, color, 1, cv2.LINE_AA)
    cv2.circle(img, p1, 7, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(img, p2, 7, (255, 255, 255), -1, cv2.LINE_AA)


def draw_detection(img: np.ndarray, box, tid, cls_id, cls_name: str, speed: float | None = None):
    x1, y1, x2, y2 = [int(v) for v in box]
    color = CLASS_COLORS.get(cls_id, (200, 200, 200))
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
    label = f"#{tid} {cls_name}"
    if speed is not None and speed > 0:
        label += f" {speed:.0f}km/h"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(img, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), color, -1)
    cv2.putText(img, label, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (0, 0, 0), 1, cv2.LINE_AA)
    # 底边中点的地面接触点
    cx = (x1 + x2) // 2
    cv2.circle(img, (cx, y2), 3, color, -1, cv2.LINE_AA)


def draw_trail(img: np.ndarray, trail: list[tuple[int, int]], cls_id: int):
    color = CLASS_COLORS.get(cls_id, (200, 200, 200))
    for i in range(1, len(trail)):
        alpha = i / len(trail)
        thickness = max(1, int(3 * alpha))
        cv2.line(img, trail[i - 1], trail[i], color, thickness, cv2.LINE_AA)


def draw_hud(canvas: Canvas, stats: dict, pos=(14, 14), width=300):
    """左上角统计面板。"""
    lines = stats["lines"]
    line_h = 26
    h = 18 + line_h * len(lines) + 10
    canvas.panel(pos, width, h, fill=(15, 15, 20, 165))
    x, y = pos[0] + 14, pos[1] + 12
    for i, (s, size, color) in enumerate(lines):
        canvas.text((x, y + i * line_h), s, size=size, color=color)
