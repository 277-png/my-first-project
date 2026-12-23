"""越线计数核心：虚拟计数线 + 轨迹状态机 + 车道归属 + 速度估计。

设计思路
--------
1. 每条轨迹取"底边中点"作为地面接触点（比中心点更贴合路面，透视误差更小）。
2. 用叉积判断点在计数线的哪一侧，符号翻转即认为发生一次穿越。
3. 为抑制车辆在线上抖动导致的重复计数，引入 line_margin：只有当点离线的
   垂直距离超过 margin 时才更新"确认侧别"。
4. 用穿越点在线段上的参数 t∈[0,1] 定位车道号；车道划分既支持等分，也支持
   由标定得到的显式边界（boundaries），从而与画面中真实车道线对齐。
5. 一个视频可同时挂多条计数线（多断面/多区域），每条线独立维护轨迹状态。
6. 速度由最近若干帧的位移 / 时间差 × 像素-米标定系数得到。
"""
from __future__ import annotations

import bisect
import math
from collections import deque
from dataclasses import dataclass, field

Point = tuple[float, float]


class VirtualLine:
    """一条由两个端点确定的虚拟计数线，可划分为若干车道。"""

    def __init__(self, p1: Point, p2: Point, lanes: int = 1,
                 boundaries: list[float] | None = None):
        self.p1 = (float(p1[0]), float(p1[1]))
        self.p2 = (float(p2[0]), float(p2[1]))
        self.dx = self.p2[0] - self.p1[0]
        self.dy = self.p2[1] - self.p1[1]
        self.len_sq = self.dx * self.dx + self.dy * self.dy
        if self.len_sq < 1e-6:
            raise ValueError("计数线两个端点不能重合")
        self.length = math.sqrt(self.len_sq)

        if boundaries is not None:
            if len(boundaries) < 2:
                raise ValueError("车道边界至少需要两个值")
            self.boundaries = sorted(float(b) for b in boundaries)
            self.lanes = len(self.boundaries) - 1
        else:
            self.lanes = max(1, int(lanes))
            self.boundaries = [i / self.lanes for i in range(self.lanes + 1)]

    # ---------- 几何 ----------
    def cross(self, p: Point) -> float:
        """叉积：正负表示点在线两侧，绝对值正比于垂直距离。"""
        return self.dx * (p[1] - self.p1[1]) - self.dy * (p[0] - self.p1[0])

    def param(self, p: Point) -> float:
        """点在线段方向上的归一化投影参数。"""
        return ((p[0] - self.p1[0]) * self.dx + (p[1] - self.p1[1]) * self.dy) / self.len_sq

    def lane_of(self, p: Point) -> int:
        t = min(max(self.param(p), 0.0), 0.999999)
        idx = bisect.bisect_right(self.boundaries, t) - 1
        return min(max(idx, 0), self.lanes - 1)

    def covers(self, p: Point) -> bool:
        """穿越点是否落在计数线覆盖范围内（两端各留 3% 余量）。"""
        return -0.03 <= self.param(p) <= 1.03

    def point_at(self, t: float) -> Point:
        return (self.p1[0] + self.dx * t, self.p1[1] + self.dy * t)

    @classmethod
    def from_x_bounds(cls, y: float, xs: list[float]) -> "VirtualLine":
        """由水平线上的若干 x 坐标构造带显式车道边界的计数线。"""
        x0, x1 = min(xs), max(xs)
        ts = [(x - x0) / (x1 - x0) for x in sorted(xs)]
        return cls((x0, y), (x1, y), boundaries=ts)


@dataclass
class TrackState:
    """单条轨迹的累计信息。"""

    tid: int
    cls: int
    flow: deque = field(default_factory=lambda: deque(maxlen=30))  # (t, x, y)
    side: int = 0
    hits: int = 0
    counted: set = field(default_factory=set)
    speed_kmh: float = 0.0
    last_point: Point | None = None

    def push(self, t: float, p: Point) -> None:
        self.flow.append((t, p[0], p[1]))
        self.hits += 1
        self.last_point = p

    def estimate_speed(self, px_per_meter: float, window: int = 12) -> float:
        """用滑动窗口两端位移估算瞬时速度(km/h)。"""
        if len(self.flow) < 2:
            return 0.0
        n = min(window, len(self.flow))
        t0, x0, y0 = self.flow[-n]
        t1, x1, y1 = self.flow[-1]
        dt = t1 - t0
        if dt <= 1e-6:
            return 0.0
        return math.hypot(x1 - x0, y1 - y0) / px_per_meter / dt * 3.6


class LineCounter:
    """单条计数线 + 其上的轨迹状态机。"""

    def __init__(self, line: VirtualLine, name: str = "主线", margin: float = 2.0,
                 dir_names: tuple[str, str] = ("正向", "反向"),
                 min_hits: int = 3, px_per_meter: float = 20.0,
                 speed_scale: float = 1.0):
        self.line = line
        self.name = name
        self.margin = margin
        self.dir_names = dir_names
        self.min_hits = min_hits
        self.px_per_meter = px_per_meter
        self.speed_scale = speed_scale
        self.tracks: dict[int, TrackState] = {}
        self.events: list[dict] = []
        self.counts: dict[int, dict[int, dict[int, int]]] = {
            1: {i: {} for i in range(line.lanes)},
            -1: {i: {} for i in range(line.lanes)},
        }

    def update(self, detections: list[dict], frame_idx: int, t_sec: float) -> list[dict]:
        """detections: [{id, cls, anchor(x,y)}]，返回本帧新增的越线事件。"""
        new_events: list[dict] = []
        for det in detections:
            tid = det["id"]
            st = self.tracks.get(tid)
            if st is None:
                st = TrackState(tid=tid, cls=det["cls"])
                self.tracks[tid] = st
            st.cls = det["cls"]
            p = det["anchor"]
            st.push(t_sec, p)
            st.speed_kmh = st.estimate_speed(self.px_per_meter) * self.speed_scale

            side_raw = self.line.cross(p)
            if abs(side_raw) < self.margin:
                continue  # 缓冲区，暂不更新侧别
            side = 1 if side_raw > 0 else -1
            if st.side == 0:
                st.side = side
                continue
            if side == st.side:
                continue

            prev_side = st.side
            st.side = side
            if st.hits < self.min_hits or not self.line.covers(p):
                continue
            if prev_side in st.counted:
                continue
            if not self._motion_consistent(st, side):
                continue  # 位移方向与越线方向矛盾（多为目标 ID 切换/遮挡抖动），丢弃

            lane = self.line.lane_of(p)
            st.counted.add(prev_side)
            self.counts[side][lane][st.cls] = self.counts[side][lane].get(st.cls, 0) + 1
            ev = {
                "frame": frame_idx,
                "time_sec": round(t_sec, 3),
                "zone": self.name,
                "track_id": tid,
                "class_id": st.cls,
                "lane": lane + 1,
                "direction": side,
                "direction_name": self.dir_names[0] if side == 1 else self.dir_names[1],
                "speed_kmh": round(st.speed_kmh, 1),
                "anchor_x": round(p[0], 1),
                "anchor_y": round(p[1], 1),
            }
            self.events.append(ev)
            new_events.append(ev)
        return new_events

    def lane_totals(self) -> list[int]:
        return [sum(self.counts[1][i].values()) + sum(self.counts[-1][i].values())
                for i in range(self.line.lanes)]

    def _motion_consistent(self, st: TrackState, side: int, window: int = 6) -> bool:
        """校验轨迹的位移方向是否与越线方向一致，抑制 ID 切换造成的误计。"""
        if len(st.flow) < 2:
            return True
        n = min(window, len(st.flow))
        t0, x0, y0 = st.flow[-n]
        t1, x1, y1 = st.flow[-1]
        # 叉积的梯度方向即"侧别增大"的方向
        dot = -self.line.dy * (x1 - x0) + self.line.dx * (y1 - y0)
        return dot > 0 if side > 0 else dot < 0

    def summary(self) -> dict:
        by_dir = {self.dir_names[0]: 0, self.dir_names[1]: 0}
        by_lane: dict[str, int] = {}
        by_class: dict[int, int] = {}
        lane_dir: dict[str, dict[str, int]] = {
            f"L{i + 1}": {self.dir_names[0]: 0, self.dir_names[1]: 0}
            for i in range(self.line.lanes)
        }
        for d, lanes in self.counts.items():
            dname = self.dir_names[0] if d == 1 else self.dir_names[1]
            for lane, classes in lanes.items():
                lname = f"L{lane + 1}"
                n = sum(classes.values())
                by_dir[dname] += n
                by_lane[lname] = by_lane.get(lname, 0) + n
                lane_dir[lname][dname] += n
                for cls, c in classes.items():
                    by_class[cls] = by_class.get(cls, 0) + c
        return {
            "zone": self.name,
            "lanes": self.line.lanes,
            "total": sum(by_dir.values()),
            "by_direction": by_dir,
            "by_lane": by_lane,
            "lane_direction": lane_dir,
            "by_class": by_class,
        }


class MultiCounter:
    """多条计数线的组合，对外提供统一的 update / summary 接口。"""

    def __init__(self, counters: list[LineCounter]):
        self.counters = counters

    def update(self, detections: list[dict], frame_idx: int, t_sec: float) -> list[dict]:
        out: list[dict] = []
        for c in self.counters:
            out.extend(c.update(detections, frame_idx, t_sec))
        return out

    @property
    def events(self) -> list[dict]:
        evs = [e for c in self.counters for e in c.events]
        return sorted(evs, key=lambda e: (e["frame"], e["zone"]))

    @property
    def tracks(self) -> dict[int, TrackState]:
        """仅供渲染层查询速度等展示信息（取第一条线的状态）。"""
        return self.counters[0].tracks if self.counters else {}

    def total(self) -> int:
        return sum(c.summary()["total"] for c in self.counters)

    def lane_totals(self, idx: int) -> list[int]:
        return self.counters[idx].lane_totals()

    def summary(self) -> dict:
        zones = [c.summary() for c in self.counters]
        by_dir: dict[str, int] = {}
        by_lane: dict[str, int] = {}
        by_class: dict[int, int] = {}
        lane_matrix: dict[str, dict] = {}
        for z in zones:
            short = z["zone"].split("·")[0]
            for k, v in z["by_direction"].items():
                by_dir[k] = by_dir.get(k, 0) + v
            for k, v in z["by_lane"].items():
                by_lane[f"{short}-{k}"] = v
            for k, v in z["by_class"].items():
                by_class[k] = by_class.get(k, 0) + v
            for lane, dvals in z["lane_direction"].items():
                lane_matrix[f"{short}-{lane}"] = dict(dvals)
        return {
            "total": sum(z["total"] for z in zones),
            "zones": zones,
            "by_direction": by_dir,
            "by_lane": by_lane,
            "by_class": by_class,
            "lane_matrix": lane_matrix,
        }
