# Smart Car National · V5.3-RDK X5（全国总决赛三等奖开源作品）

[![Award](https://img.shields.io/badge/Award-National%203rd%20Prize%20%E5%9B%BD%E4%B8%89-orange.svg)](#)
[![Platform](https://img.shields.io/badge/Hardware-RDK%20X5%20(10%20TOPS%20BPU)-blue.svg)](#硬件平台)
[![ROS2](https://img.shields.io/badge/ROS%202-TROS%20Humble-22314E.svg)](#软件架构)
[![Model](https://img.shields.io/badge/Model-YOLOv8%20INT8%20(6.8ms)-green.svg)](#深度视觉传感focus17-v8-bpu-yolov8)
[![License](https://img.shields.io/badge/License-MIT-brightgreen.svg)](./LICENSE)

本项目为 **全球校园人工智能算法精英大赛 · 智能车视觉规划赛（全国总决赛三等奖）** 的车端完整实车部署代码（**V5.3 BonusLock + Focus17 v8**），运行于地平线 **RDK X5** 边缘计算平台（TROS Humble / ROS 2）。

系统采用 **单目 CMOS 相机双路并行视觉感知（OpenCV 几何特征 + BPU INT8 YOLOv8 语义检测）** 与 **9 轴 IMU / 霍尔编码器里程计（`/odom`）** 多源融合架构，实现复杂室内赛道下的自主巡线、黄线分级停车、红锥/红禁行区避障、双数字地标配对选边覆盖（BonusLock）及环岛出口识别。

---

## 系统架构与核心亮点

```mermaid
flowchart LR
    CAM["USB CMOS 相机<br/>camera.py (640x480@30fps)"] -->|/image_raw| CV["链路 A：传统视觉规划<br/>line_follower_node (C++)"]
    CAM -->|/image_raw| BPU["链路 B1：BPU 深度检测<br/>bpu_yolov8_node.py (6.8ms)"]
    BPU -->|/hobot_dnn_detection| DEC["链路 B2：配对与视觉伺服<br/>detection_turn_controller"]
    DEC -->|lane_bias| CV
    CV -->|/cmd_vel_follower & /cmd_vel_stop| MUX["三级速度仲裁<br/>cmd_mux_node"]
    DEC -->|/cmd_vel_detection| MUX
    MUX -->|/cmd_vel| DRV["WheelTec 串口底盘驱动<br/>turn_on_wheeltec_robot"]
    DRV -->|/odom & /imu| CV
    DRV -->|/odom| DEC
```

### 1. 传统视觉传感与强抗噪（`src/line_follower/`）
- **HSV 白路分割 + 种子连通域过滤（`white_seed_connected`）**：仅保留与车体正前方连通的可行白路，解决场外白墙/灰地与白路在灰度上不可分的问题；支持黄线像素桥接（`yellow_bridge_white_mask`），避免黄线截断连通域导致丢线。
- **近 / 远 / 顶三带采样与物理厘米投影**：提取近带控制、远带预瞄与顶带（8%–28%）入弯预减速信号，并将近带左右黑线映射为物理厘米距离（`near_left_cm` / `near_right_cm`）。
- **黄线远近双级检测与计数锁存**：远距占比 ≥ `0.005` 预刹至 `0.15 m/s`，近区底部占比 ≥ `0.70` 触发停稳（`1.0 s` 短停 / 终点永久停车），连续 `10` 帧清锁存防重复计数。
- **红色障碍双段 HSV 与几何分类**：跨色相环提取红色目标，按长宽比（≥ `3.0`）与宽度（≥ `30%`）区分 **红色禁行区** 与 **红色锥桶**，结合 `≥ 22.0 cm` 物理通道自由宽度门控执行无碰撞绕行。

### 2. 深度视觉传感：Focus17 v8 BPU YOLOv8（`yolo/` & `models/focus17_v8/`）
- **端侧硬加速链路**：`640×480 BGR8` → 等比 `Letterbox 640×640`（避免地面大倾角数字拉伸）→ 连续内存 `BGR→NV12` → RDK X5 BPU INT8 推理（`best_modified_yolov8.bin`，约 3.6 MB，前向延迟 **6.8 ms**）→ 6 解耦输出头（strides 8/16/32）Sigmoid + 16-bin DFL 解码 → 坐标逆映射与类无关 NMS → 发布 `ai_msgs/PerceptionTargets`。
- **模型精度实证**：`Focus17 v8` 经多相机域差适配与运动模糊/偏色增广训练，在清洗实车测试集上达到 **mAP@0.5 = 84.5%**，支持启动前自动 SHA-256 校验与 `YOLO_MODEL_DIR` 环境变量热切换。

### 3. 时序滤波、主动倒车重测与多源传感融合
- **双牌空间配对与视觉伺服（BonusLock）**：置信度过滤（≥ `0.45`）+ 同站双牌几何配对（`|Δy|≤0.18, |Δx|≥0.06`）+ 多帧投票 + 清晰构图门控；若贴脸仍看不全双牌，依托 `/odom` 位移自动直线倒车 `0.35 m` 并停稳 `0.65 s` 重新观测，锁定后通过 `lane_bias` 闭环伺服引导底盘中轴完全碾过目标数字。
- **视觉 + `/odom` 多源协同**：
  - **环岛出口融合**：`/odom` 当前弯道累计航向角（≥ `85.0°`，含跨弯道重置修复）联合顶带三区白占比（蓝 V 岔口形态）判定出环时机。
  - **出弯角速度阻尼（`exit_straighten`）**：近/远带视觉门控联合 `/odom` 实测角速度（≥ `0.25 rad/s`）施加反向阻尼，抑制直角弯出弯过冲。
- **三级安全仲裁（`cmd_mux_node`）**：严格按 `/cmd_vel_stop`（最高优先） > `/cmd_vel_detection` > `/cmd_vel_follower` 输出底盘速度指令。

---

## 硬件平台

| 组件 | 规格与接口 |
|---|---|
| 主控计算板 | 地平线 **RDK X5**（8 核 Cortex-A55 · 8 GB RAM · 10 TOPS BPU · TROS Humble） |
| 视觉传感器 | USB 工业级 AI 视觉相机（1/2.8" CMOS · FOV 105° · V4L2 MJPEG · `640×480@30fps` · `/dev/video0`） |
| 本体传感器与底盘 | WheelTec 阿克曼底盘（STM32F407VET6 · 9 轴 IMU `±500°/s, ±2g` · 双霍尔编码器电机 · 串口 `/dev/wheeltec_controller`） |

---

## 目录结构

```text
.
├── camera/                 # USB V4L2 相机采集节点 (/image_raw)
├── yolo/                   # RDK X5 BPU YOLOv8 推理与 DFL 解码节点 (/hobot_dnn_detection)
├── models/focus17_v8/      # 板端 INT8 编译模型 best_modified_yolov8.bin、类别表与 SHA256SUMS
├── src/line_follower/      # C++ 巡线感知、障碍避让、数字选边伺服、速度仲裁及 YAML 参数
├── car_ws/                 # WheelTec 底盘串口驱动与 IMU/编码器里程计 ROS 2 功能包
├── tools/                  # 实车同步录制 (record_lap.py) 与 8082 端口实时识别监控页面 (view_recognition.py)
├── build.sh                # 一键编译 car_ws 与 line_follower 工作空间
├── run.sh                  # 一键校验模型、拉起全部 ROS 2 节点并保存参数快照与日志
└── LICENSE                 # MIT 开源协议
```

---

## 在 RDK X5 上快速构建与运行

### 环境依赖
- **操作系统与中间件**：RDK X5 Ubuntu + **TROS Humble**（`/opt/tros/humble`）
- **运行库**：`colcon`、`OpenCV`、`cv_bridge`、`hobot_dnn`（`pyeasy_dnn`）、`ai_msgs`
- **硬件设备**：相机 `/dev/video0`，底盘串口 `/dev/wheeltec_controller`

### 1. 校验模型并编译
```bash
git clone https://github.com/longway2114/smart-car-rdkx5-national.git
cd smart-car-rdkx5-national

# 校验板端 BPU 模型完整性
(cd models/focus17_v8 && sha256sum -c SHA256SUMS)

# 编译底盘驱动与巡线/决策节点
bash build.sh
```

### 2. 启动实车程序
```bash
# 交互输入本场黄线总数（含终点黄线），或直接传参：bash run.sh 4
bash run.sh
```
- 终端提示就绪后，按 **空格键** 开始行驶，再按空格键暂停，按 `Ctrl+C` 安全停车并退出。
- 运行期间可在浏览器访问 `http://<小车IP>:8082` 查看实时识别监控画面；所有参数快照与录制日志自动保存在 `runs/<时间戳>/` 目录。
- 如需切换自定义 BPU 模型目录，可通过环境变量覆盖：
  ```bash
  YOLO_MODEL_DIR=/path/to/your_model bash run.sh 4
  ```

---

## 参数说明

核心视觉、避障、数字选边与环岛融合参数均集中在 [`src/line_follower/config/line_follower_params.yaml`](./src/line_follower/config/line_follower_params.yaml)，绝大多数策略开关均支持修改 YAML 后直接重启生效，无需重新编译。

---

## 开源协议

本项目基于 [MIT License](./LICENSE) 开源，欢迎学习、复现与二次开发，引用或衍生项目请保留原作者版权声明。
