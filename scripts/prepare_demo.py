"""素材准备脚本：下载演示视频并抽取关键帧，便于标定计数线与车道边界。

用法：
    python scripts/prepare_demo.py --download          # 下载演示视频
    python scripts/prepare_demo.py --indices 0,300     # 抽取指定帧用于标定
"""
from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

import cv2

# 演示视频来源：Hugging Face 数据集（MIT 许可）的高速公路天桥俯拍片段
DEMO_URL = ("https://hf-mirror.com/datasets/parsafaramarzi/"
            "Small-Crowd-and-Traffic-Video-Footages/resolve/main/cartraffic03.mp4")


def download(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"下载 {url}\n  -> {dst}")
    with urllib.request.urlopen(url, timeout=180) as r, dst.open("wb") as f:
        while chunk := r.read(1 << 16):
            f.write(chunk)
    print(f"完成，{dst.stat().st_size / 1e6:.2f} MB")


def grab_frames(src: Path, out_dir: Path, indices: list[int]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"视频信息: {w}x{h}, fps={fps:.2f}, 帧数={n}, 时长={n / max(fps, 1):.2f}s")
    for i in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = cap.read()
        if not ok:
            print(f"  取帧 {i} 失败")
            continue
        p = out_dir / f"frame_{i:04d}.jpg"
        cv2.imwrite(str(p), frame)
        print(f"  已保存 {p}")
    cap.release()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true", help="下载演示视频")
    ap.add_argument("--src", default="assets/cartraffic03.mp4")
    ap.add_argument("--out", default="outputs/frames")
    ap.add_argument("--indices", default="0,318,636")
    a = ap.parse_args()
    src = Path(a.src)
    if a.download or not src.exists():
        download(DEMO_URL, src)
    grab_frames(src, Path(a.out), [int(x) for x in a.indices.split(",")])
