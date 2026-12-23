"""用霍夫变换定位画面下部的车道线，输出其在指定扫描行上的 x 坐标。"""
from __future__ import annotations

import argparse

import cv2
import numpy as np


def detect_lane_x(frame: np.ndarray, scan_y: int, band_top: int = 380,
                  band_bottom: int = 660) -> list[tuple[int, float, int]]:
    band = frame[band_top:band_bottom]
    gray = cv2.GaussianBlur(cv2.cvtColor(band, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.dilate(cv2.Canny(gray, 80, 180), np.ones((3, 3), np.uint8))
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=60,
                            minLineLength=80, maxLineGap=40)
    out = []
    if lines is None:
        return out
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        if abs(int(y2) - int(y1)) < 40:
            continue
        slope = (int(x2) - int(x1)) / (int(y2) - int(y1))
        if abs(slope) > 1.2:
            continue
        y = scan_y - band_top
        x = int(x1) + slope * (y - int(y1))
        out.append((round(x), round(float(slope), 2), int(np.hypot(x2 - x1, y2 - y1))))
    return sorted(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="assets/cartraffic01.mp4")
    ap.add_argument("--frame", type=int, default=300)
    ap.add_argument("--scan-y", type=int, default=560)
    a = ap.parse_args()
    cap = cv2.VideoCapture(a.src)
    cap.set(cv2.CAP_PROP_POS_FRAMES, a.frame)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit("读帧失败")
    print(f"扫描行 y={a.scan_y}，结果为 (x, 斜率, 线段长度)：")
    for r in detect_lane_x(frame, a.scan_y):
        print("  ", r)
