# YOLO 车流统计系统（Traffic Counter）

在开源项目 [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) 基础上二次开发的**多车道实时车流统计系统**。
原项目提供的是通用目标检测 / 跟踪能力，本仓库在其之上补齐了"路段级交通流分析"所需的业务逻辑：
多断面（多区域）虚拟线圈、双向分道计数、去重与误计抑制、车速估算、可视化看板与统计报表。

> 课程作业：计算机视觉开源项目复现 + 功能扩展。实验报告见 [docs/实验报告.md](docs/实验报告.md)。

---

## 1. 功能演示

![demo](docs/images/demo_frame.jpg)

画面中彩色线段即为**虚拟计数线（虚拟线圈）**，按标定好的车道边界切分，每段独立计数；
左上角 HUD 实时显示总量、双向流量、分车道流量与车辆均速；每个目标框上显示跟踪 ID、车型与瞬时车速。

![dashboard](docs/images/dashboard.png)

每次运行自动产出四联统计看板与全套结构化数据（详见第 5 节）。

---

## 2. 相对原项目的扩展点

| 能力 | Ultralytics 原始能力 | 本项目扩展 |
|---|---|---|
| 检测 / 跟踪 | `model.track()` 输出框与 ID | 直接复用（ByteTrack） |
| 计数 | 仅 solutions 中固定示例 | **多区域**计数：一次运行可挂多条计数线，各自统计 |
| 车道划分 | 无 | 支持**按标定边界**切分车道（与画面真实车道线对齐），而非简单等分 |
| 方向判定 | 无 | 叉积侧别翻转 + 位移方向一致性校验，区分驶近 / 驶离 |
| 误计抑制 | 无 | `line_margin` 缓冲区、`min_track_hits` 冷启动过滤、ID 切换过滤、每条轨迹每方向只计一次 |
| 车速 | 无 | 滑动窗口像素位移 + 像素/米标定 → km/h，支持逐区域标定与倍速校正 |
| 输出 | 仅画框视频 | 标注视频 + 事件 CSV + 逐帧 CSV + 汇总 JSON + 4 联图表 + 运行配置留档 |
| 工程化 | CLI 参数繁杂 | JSON 配置驱动的区域定义、批量对比实验脚本、可复用 Python API |

---

## 3. 环境配置

- Python 3.10–3.12（推荐 3.12）
- 无需 GPU，CPU 可实时运行（本机 Intel Ultra 5 125H 上 640 分辨率约 11–13 FPS）

```bash
# 1) 创建虚拟环境
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

# 2) 安装依赖（国内建议加镜像）
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 3) 下载演示视频与权重
python scripts/prepare_demo.py --download
#    权重默认从 Ultralytics 官方仓库自动下载；也可手动放到 weights/ 下：
#    https://github.com/ultralytics/assets/releases
```

---

## 4. 快速开始

### 4.1 使用内置配置运行（双断面、双向统计）

```bash
python -m app.cli --config configs/demo_highway.json
```

### 4.2 自定义单条计数线

```bash
python -m app.cli ^
  --source assets/cartraffic03.mp4 ^
  --line 753,520,1272,520 ^
  --lane-bounds 753,932,1097,1272 ^
  --zone-name 主断面 ^
  --px-per-meter 48 ^
  --speed-limit 90 ^
  --out outputs/run1
```

Linux / macOS 请把 `^` 换成 `\`。

### 4.3 常用参数

| 参数 | 说明 |
|---|---|
| `--source` | 输入视频路径 |
| `--line x1,y1,x2,y2` | 计数线两端点坐标 |
| `--lane-bounds` | 水平计数线上的车道边界 x 坐标，须包含左右端点 |
| `--lanes` | 未给边界时按等分车道数 |
| `--px-per-meter` | 像素/米标定值（用于车速换算） |
| `--conf` / `--imgsz` | 检测置信度阈值 / 推理分辨率 |
| `--stride` | 抽帧步长，>1 时加速处理 |
| `--device` | `cpu` 或 `0`（GPU） |

### 4.4 多区域配置（JSON）

```json
{
  "source": "assets/cartraffic03.mp4",
  "model": "weights/yolo11n.pt",
  "out_dir": "outputs/demo_highway",
  "speed_limit_kmh": 90,
  "zones": [
    {
      "name": "右幅·驶离",
      "line": [753, 520, 1272, 520],
      "bounds_x": [753, 932, 1097, 1272],
      "px_per_meter": 48.0,
      "dir_names": ["驶近", "驶离"]
    },
    {
      "name": "左幅·驶近",
      "line": [58, 520, 468, 520],
      "bounds_x": [58, 258, 468],
      "px_per_meter": 57.0,
      "dir_names": ["驶近", "驶离"]
    }
  ]
}
```

- `bounds_x`：该断面上各条车道分界线的 x 坐标（含左右端点），个数 = 车道数 + 1；
  不填则按 `lanes` 等分。
- `px_per_meter`：该断面的像素/米标定值。可用 `scripts/detect_lanes.py` 测出车道宽度（像素），
  再除以真实车道宽度（一般为 3.5 m）得到。
- `dir_names`：`[正向名称, 反向名称]`，正向指叉积侧别由负变正（即向画面下方运动）。

---

## 5. 输出说明

运行结束后 `outputs/<任务名>/` 下会生成：

| 文件 | 内容 |
|---|---|
| `annotated.mp4` | 带计数线、跟踪框、车速与 HUD 的标注视频 |
| `events.csv` | 逐条过车事件：帧号、时间、区域、轨迹 ID、车型、车道、方向、车速、过线坐标 |
| `frames.csv` | 逐帧时序：时间、同屏车辆数、累计流量、平均车速 |
| `summary.json` | 汇总指标：总量、分区域/分方向/分车道/分车型流量、车速统计、超速数、吞吐等 |
| `dashboard.png` | 四联图表：累计流量曲线、车型分布、分车道双向流量、车速分布 |
| `density.png` | 同屏车辆数（交通密度）曲线 |
| `run_config.json` | 本次运行的完整参数留档，便于复现 |

### 作为库调用

```python
from app.cli import run_counting
from app.config import RunConfig

cfg = RunConfig.from_json("configs/demo_highway.json")
summary = run_counting(cfg)
print(summary["total"], summary["by_lane"])
```

---

## 6. 目录结构

```
.
├── app/
│   ├── config.py      # 数据类配置（RunConfig / ZoneConfig）
│   ├── counter.py     # 计数核心：VirtualLine / TrackState / LineCounter / MultiCounter
│   ├── render.py      # 可视化：计数线、目标框、轨迹、中文 HUD
│   ├── report.py      # 落盘：CSV / JSON / 统计图
│   └── cli.py         # 命令行入口与主流程
├── configs/
│   └── demo_highway.json
├── scripts/
│   ├── prepare_demo.py    # 下载演示视频、抽帧
│   ├── detect_lanes.py    # 霍夫变换定位车道线，辅助标定
│   ├── calibrate_lane.py  # 扫描行亮度分析，辅助标定
│   └── run_experiments.py # 批量对比实验
├── docs/
│   ├── 实验报告.md
│   ├── experiments.md
│   └── images/
├── outputs/
└── requirements.txt
```

---

## 7. 关键实现

1. **越线判定**：取检测框底边中点作为地面接触点，对计数线做叉积判断侧别。
   侧别符号翻转即视为一次穿越；为避免车辆骑线抖动导致重复计数，只有当点离线的垂直距离
   超过 `line_margin` 才更新"确认侧别"。
2. **车道归属**：穿越点在线段上的投影参数 `t` 与标定边界 `boundaries` 做二分查找，
   得到车道号，从而支持与画面真实车道线对齐的划分。
3. **误计抑制**：每条轨迹对每个方向只允许计一次；轨迹出现帧数少于 `min_track_hits` 不计数；
   越线时还会校验轨迹最近若干帧的位移方向与越线方向是否一致，过滤 ID 切换 / 遮挡导致的假穿越。
4. **车速估计**：滑动窗口内首尾位移 ÷ 时间差 × 像素/米标定值 × 3.6。
5. **多区域**：每个区域独立维护 `LineCounter`（含各自的轨迹状态表），互不干扰。

---

## 8. 已知限制

- 单应性未做校正，透视下不同深度处像素/米比例不同，车速为断面临近区域的近似值；
  如需更高精度应对整幅画面做逆透视变换（IPM）。
- 目标是**视频设计帧率下的估计值**，若素材本身被重新采样（播放速率改变），
  绝对车速会整体缩放，可通过 `speed_scale` 参数校正。
- 严重遮挡、夜间、雨雪等场景下检测与跟踪 ID 稳定性下降，计数会出现漏计 / 重计。
- 计数线为单条直线（不支持任意异形区域），统计口径为"过线即计"。

---

## 9. 致谢与许可

- 目标检测与跟踪基于 [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)（AGPL-3.0），
  本仓库同样遵循 **AGPL-3.0** 许可。
- 演示视频来自 Hugging Face 数据集
  [Small-Crowd-and-Traffic-Video-Footages](https://huggingface.co/datasets/parsafaramarzi/Small-Crowd-and-Traffic-Video-Footages)（MIT 许可）。
- 数据集与权重版权归各自作者所有，仅供学习研究使用。
