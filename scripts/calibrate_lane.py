"""标定辅助脚本：在指定扫描线上找出车道标线的像素位置，并估算 px/m 比例。"""
from __future__ import annotations

import argparse

import cv2
import numpy as np


def scan_row(frame: np.ndarray, y: int, thr: int = 165, min_run: int = 3):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    row = gray[y].astype(int)
    mask = row > thr
    runs, start = [], None
    for x, v in enumerate(mask):
        if v and start is None:
            start = x
        elif not v and start is not None:
            if x - start >= min_run:
                runs.append(((start + x) // 2, x - start))
            start = None
    if start is not None and len(mask) - start >= min_run:
        runs.append(((start + len(mask)) // 2, len(mask) - start))
    return runs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="assets/cartraffic03.mp4")
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--rows", default="420,470,520,560")
    a = ap.parse_args()
    cap = cv2.VideoCapture(a.src)
    cap.set(cv2.CAP_PROP_POS_FRAMES, a.frame)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit("读帧失败")
    h, w = frame.shape[:2]
    print(f"分辨率 {w}x{h}")
    for y in [int(v) for v in a.rows.split(",")]:
        runs = scan_row(frame, y)
        marks = [f"x={c}(w={wd})" for c, wd in runs if 0 < c < w]
        print(f"y={y}: " + "  ".join(marks[:14]))
    np.seterr(all="ignore")
