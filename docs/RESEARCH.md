# 开源方案调研与取舍（隔空鼠标 / 手势 / 视线）

> 调研时间：2026-12-29 ～ 2026-12-30。原则：已有成熟部件直接采用，不重复造轮子；但「完整应用」要先核对许可证、活跃度、Windows 适配和是否真能覆盖触控板语义。Star 数与维护状态为调研时点的近似值，采纳前应复查。

## 结论

| 层 | 选型 | 理由 |
|---|---|---|
| 手部关键点 | **MediaPipe Tasks HandLandmarker 1.5.0**（Apache-2.0） | 官方活跃维护；pip 一键安装；21 点手部骨架 + 左右手识别；纯本地 CPU 推理，VM 实测约 9–12 ms/帧，可跑满 30 fps；不依赖 CUDA/外网 |
| 摄像头取流 | **OpenCV `VideoCapture` 5.1**（Apache-2.0，MediaPipe 依赖自动安装） | DirectShow / MSMF 均可；VM 实测 640×480@30 MJPG 稳定 |
| 头部控制 | **本作者 eViacam r2**（GPL-3.0，独立程序） | 原版 eViacam 的头部光流控鼠标已成熟；r2 让它处理摄像头原生分辨率并在过载时逐级降级；作为独立程序与 hands_control 互补，不把 GPL 代码并入本仓库 |
| 视线控制 | **EyeGestures**（GPL-3.0，候选，暂未接入） | 见下 |
| 本仓库 | MIT，自研约 900 行薄客户端 | 「手势 → 触控板语义」这一层没有找到可直接复用且适配 Win11 的成熟库，自己写状态机/滤波/注入，便于按手感调参 |

> 2026-12-31 更新（v0.3.0）：仍以 MediaPipe Hand Landmarker **1.5.0**（当前最新稳定版，2026-12-18）为主力；其 `hand_world_landmarks`（21 点三维米制坐标）现已用于捏合比与手指伸直判定，比纯 2D 更抗手部倾斜。PyPI 存在开发版 `mediapipe-nightly 1.5.1rc20261230`，但属预发布、无新的稳定手部模型，不采用。OpenCV 只负责摄像头取流/预览。对「捏合误触/快捏漏检」优先改判定与状态机（3D 比值、点击/拖拽分离、单帧强捏合通道），而非更换更重的姿态模型。

## 候选项目逐项评估

### 直接采用

1. **google-ai-edge/mediapipe** — Apache-2.0，持续活跃（2026-12 发布 1.5.0）。  
   - 可用任务：`HandLandmarker`（21 点手部）、`GestureRecognizer`（内置 7 种静/动态手势分类）、`FaceLandmarker`/`FaceDetector`（头部、虹膜）、`PoseLandmarker`（身体）。  
   - PyPI `mediapipe 1.5.0` 的 Windows wheel 为 `py3-none-win_amd64`，依赖 `opencv-contrib-python`、`numpy`、`matplotlib` 等；VM 内 Python 3.12.10 实测安装运行正常，Tasks API 无需 GPU。  
   - 本仓库采用 `HandLandmarker`；`GestureRecognizer` 的固定标签（如 Victory/Closed_Fist）不够贴合触控板语义，故几何层自己按关键点计算捏合/指伸。
2. **opencv-contrib-python 5.1.0.95** — Apache-2.0；`VideoCapture` + `imshow` 预览 + 颜色/翻转足够。

### 头部 / 视线 / 其它整机方案

| 项目 | 许可证 / 活跃度 | 能力 | 取舍理由 |
|---|---|---|---|
| **LMKcn/eviacam r2**（基于 cmauri/eviacam 2.1.4） | GPL-3.0；上游 2023-02 后少动，本仓库作者在维护 Windows 构建 | 头部运动光流 → 鼠标移动；原生分辨率追踪 + 过载逐级降分辨率（2026-12-30 发布 r2） | 头部控制直接用它，不重写；GPL 边界决定它作为独立程序存在 |
| **NativeSensors/EyeGestures** | GPL-3.0；约 667★；2026 年仍活跃 | 基于 MediaPipe Face 的网页摄像头视线/凝视估计，带标定与平滑，支持「看向某处」选点 | 视线方向是 hands_control 的下一阶段输入；其模型/标定流程可参考。未接入原因：① GPL-3.0 与本仓库 MIT 分发边界需先定（独立进程调用或仅借鉴算法）；② 视线精度强依赖摄像头位置/光照/个人标定，首个 MVP 先把手势闭环跑通；③ 需要与手势点击/滚动融合，不能只是替换指针移动 |
| **1j01/tracky-mouse** | MIT；约 103★；2026-12 活跃 | 浏览器/Web 技术的头部追踪控鼠标 | 与 eViacam 功能重叠，且语言栈不同；若未来要跨平台 MIT 头部方案可借鉴 |
| **dev-Vanilla/AirCursor**（原 deanilla） | AGPL-3.0；约 22★；2025-05 后未动；v0.0.3-beta | PySide6+pynput+MediaPipe；宣称移动/点击/拖拽/滚动/托盘 | AGPL 限制 + README 自述仅 Ubuntu Xorg 测过 + 早期 beta，不适合当 Windows 底座；可作交互参考 |
| **pentilm/AirCtrl** | MIT；约 251★；2023-06 停更 | Ubuntu 20.04 + CUDA + TensorFlow 2.6 + mediapipe 0.8.6 | 老依赖链，不适配 Win11 |
| **Viral-Doshi/Gesture-Controlled-Virtual-Mouse** | GPL-3.0；约 893★；2023-11 停更 | PyTorch/Eel 界面、语音 | 重、旧、依赖训练模型，延迟与安装成本高 |
| **abhishekprajapatt/gesturemouse / priscilla1207/virtual-mouse** | 许可见 README 矛盾 / MIT；约 22 / 54★ | 极简手势鼠标 | 功能不全（缺右键/拖拽/滚动）或可信度低，不采用 |

### 为什么不是 fork 一个现成手势鼠标？

- 上述完整项目中，Windows 上可直接跑、许可证宽松、维护活跃三者同时满足的没有；
- 触控板式交互的关键是**手势语义融合**（捏合=按下/拖拽、双指=V 滚轮、握拳=抬指、丢手自动松键）与**手感调参**（1-Euro、速度增益、滞回、消抖），这些必须自己掌控；
- 关键感知能力全部复用成熟开源件（MediaPipe 模型与推理、OpenCV 取流），自研部分仅状态机与注入，约 900 行，便于长期维护与加入头部/视线后端。

## 后续可积极采纳的方向

1. **视线**：EyeGestures 或 MediaPipe FaceLandmarker 虹膜特征 → 先做「视线粗定位到候选区域 + 手势确认点击」，避免纯视线点击的误触。
2. **手势识别模型**：MediaPipe `GestureRecognizer` 或自训小分类器放行 OK/点赞/自定义手势；先用几何规则保持可解释。
3. **头部**：可直接调用已发布的 eViacam r2 或复用其归一化光流思路转成 hands_control 的一个输入后端（MIT 代码自己重写，不复制 GPL 代码）。
4. **打包**：PyInstaller/Nuitka 做免 Python 的 Windows 发布包，便于日常使用。
