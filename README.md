# hands_control

用摄像头把 Windows 变成一块「隔空触控板」：**手势在空气里移动、左键点击/拖拽、右键、上下滚动鼠标指针**。画面全部在本机处理，不上传云端。

- 当前版本：**v0.3.1（滑块支持方向键与数值输入微调，2027-01-01）**
- 平台：Windows 10 / 11 x64
- 技术栈：主机 Python 3.12+（实测 3.12.10 / 3.15.3）+ MediaPipe Tasks `HandLandmarker` 1.5.0（本地 CPU 推理，使用 2D 关键点 + 3D `hand_world_landmarks`）+ OpenCV 负责取流/预览
- 开源许可：MIT（本仓库代码）；模型 `models/hand_landmarker.task` 来自 Google MediaPipe 官方模型库（Apache-2.0）

---

## 一、现在能做什么

| 能力 | 状态 |
|---|---|
| 张开手移动 → 指针相对移动（触控板式，1-Euro 滤波 + 速度自适应增益） | ✅ 已实现 |
| 拇指+食指捏合 → 左键：短捏松手=点击；按住或移动=拖拽；轻擦阈值不点击 | ✅ v0.3.0 改进 |
| 快速捏合单帧通道：强捏合（≤`pinch_fast_on`）单帧即确认，缓解 30fps 下快捏漏检 | ✅ v0.3.0 |
| 捏合比/指伸使用 MediaPipe 3D `hand_world_landmarks`（含 2D 回退），降低手倾斜/透视影响 | ✅ v0.3.0 |
| 拇指+中指捏合 → 右键单击（每次捏合只触发一次） | ✅ 已实现 |
| 食指+中指竖起（V 字）→ 滚动模式，上下移动手滚轮；水平移动不滚不点 | ✅ 已实现 |
| 握拳 → 冻结指针（相当于手指离开触控板） | ✅ 已实现 |
| 手移出画面 / 失焦 / F8 暂停 → 自动松开按住的左键（防粘键） | ✅ 已实现 |
| 实时预览窗：骨架、当前手势、FPS、推理耗时 | ✅ 已实现 |
| 相对 / 绝对两种指针模式、灵敏度/加速度/阈值全部可配置 | ✅ 已实现 |
| **Tkinter 控制台 GUI**：常用参数、灵敏度滑杆、映射增删改、保存/干跑/启动/暂停/停止 | ✅ v0.2.0 |
| **自定义手势 → 鼠标动作映射**：左键、右键、滚轮（跟随/向上/向下）、上移/下移/左移/右移、跟随手掌 | ✅ v0.2.0 |
| 托盘图标、独立 exe、双手手势、横向滚动 | ⏳ 后续 |
| 头部运动控制鼠标 | ✅ 另由同作者 [eViacam r2](https://github.com/LMKcn/eviacam/releases/tag/v2.1.4-win64-1080p60-r2) 提供（原生分辨率人脸光流） |
| 眼睛视线指向 | ⏳ 已调研 [EyeGestures](https://github.com/NativeSensors/EyeGestures)，见 `docs/RESEARCH.md`，暂未接入 |

> 阶段定位：先把「隔空触控板」的核心手感跑通（移动 / 左键 / 拖拽 / 右键 / 滚轮 / 急停）。所有识别都在 `hands_control` 进程里完成，画面不落盘、不发网络请求。

## 二、手势说明

| 手势 | 动作 | 细节 |
|---|---|---|
| 🖐 张开手、移动手掌 | 移动指针 | 相对模式默认 `sensitivity=1.6`；慢速移动更稳，快速移动加速（`acceleration=0.4`） |
| 🤏 拇指 + 食指指尖相触（左键） | 左键 | 短捏后松开 = 单击（在松手时触发）；捏住约 0.22 s 或捏住后移动 ≥18 px = 拖拽；松开 = 放下。只擦到进入阈值（未达 `pinch_commit_on`）的弱捏合被忽略 |
| 拇指 + 中指指尖相触 | 右键单击 | 每次捏合只发一次，松开后才能再触发 |
| ✌️ 食指、中指竖起，无名指和小指收起 | 滚轮模式 | 手向下移 = 滚轮向上（自然触控板方向）；手向上移 = 向下滚；此时指针冻结 |
| ✊ 握拳 | 冻结指针 | 重新张开手后从当前位置继续，不会跳变 |
| 手离开画面 | 冻结 + 松键 | 若正在拖拽会自动松开左键 |
| `F8` | 暂停 / 恢复控制 | 全局热键，不需要窗口在前台；暂停时自动松开按住的左键 |
| `F9` / 预览窗里按 `Esc` 或 `Q` | 退出 | 退出时同样会松开按键 |

**v0.3.0 捏合判定**：捏合比和手指伸直判定优先用 MediaPipe 的 `hand_world_landmarks`（21 点三维米制坐标）计算，手倾斜、侧对摄像头时比纯 2D 投影更稳；缺失或全 0 时自动回退 2D。拇指同时靠近多根手指时只认最近的指尖，左右键不误触。默认 `pinch_on=0.30` / `pinch_off=0.50` 滞回；强捏合 `≤ pinch_fast_on=0.22` 时单帧即可确认（快速点击通道），普通捏合需连续 `press_frames=2` 帧。短捏需最深达到 `pinch_commit_on=0.26` 才提交点击；左键 `tap_drag=true` 时短捏松手才点击，按住 `drag_hold_s=0.22` 秒或捏住移动 `drag_move_px=18` 像素后才按下左键进入拖拽，松手/丢手则松开。

## 三、快速开始

前置：Windows 10/11 x64，Python 3.12+（在 **3.12.10** 虚拟机和 **3.15.3** 主机上实测），一个能出 640×480@30 的摄像头。

```powershell
# 在仓库根目录：把依赖装进主机唯一的 Python 环境
setup_runtime.cmd
# 或者手动：
python -m pip install -r requirements.txt
# 模型 models/hand_landmarker.task 已随仓库提供，删了才需要：python tools\download_model.py
```

先安全试跑（只记录动作，**不会动真实鼠标**）：

```powershell
python -m hands_control --dry-run --verbose
# 或双击 run_dry_run.cmd（使用主机 Python）
```

确认预览窗里手势识别正常后，再真实控制：

```powershell
python -m hands_control
# 或双击 run_hands_control.cmd
```

启动时摄像头协商约几秒。预览窗显示当前状态、FPS 和推理耗时。**第一次使用请先把手放在摄像头前确认能识别，按 F8 可随时暂停。**

> 下文命令行示例里的 `python` 就是主机唯一、已装依赖的 Python 环境；也可以直接双击对应 `.cmd`。

### 图形界面（推荐日常使用）

```powershell
python -m hands_control --gui
# 或双击 run_gui.cmd（无控制台窗口，使用主机 Python）
```

GUI 有三个页签，底部是保存与运行按钮，修改值后点「保存配置」或直接点启动按钮（会自动保存到项目根目录 `config.json`）：

| 页签 | 内容 |
|---|---|
| **控制与灵敏度** | 指针相对/绝对模式；灵敏度、加速度、静止平滑 `min_cutoff`、快速跟手 `beta`、四向移动速度；滚轮速度与自然方向、捏合按下/松开阈值、快速点击阈值 `pinch_fast_on`、左键点击/拖拽分离开关、拖拽启动按住时间/位移、捏合确认帧数、滚轮连续间隔；镜像、握拳冻结、启动即启用、实时预览、仅试运行等开关。**每个滑块右侧带可编辑数字框**：点击滑块后 ↑/→ 增加、↓/← 减少（Shift 为 5 倍步长），也可直接在数字框输入数值后按回车或移出焦点生效 |
| **手势 → 鼠标动作** | 表格列出当前映射；选中一行可载入下方编辑，或直接点「添加为新映射」/「更新选中」/「删除选中」/「恢复默认映射」。下拉框提供 10 种手势与 10 种鼠标动作（见下） |
| **摄像头与高级** | 摄像头编号/分辨率/帧率/后端（dshow / msmf / auto / winrt）/像素格式、模型路径浏览、手部检测/跟踪置信度、绝对模式边缘留空、V 字进入滚轮确认帧数、状态日志间隔、逻辑屏宽高、verbose |

**v0.3.1 滑块微调**：滑块获得焦点（鼠标点一下即可）后，方向键 ↑/→ 按步长增加、↓/← 减少，Shift+方向键一次 5 步；右侧数字框（Spinbox）可以直接键入精确数值，Tab/回车/鼠标点到别处时提交并自动限制在滑杆范围内（例如灵敏度 0.20–5.00、捏合阈值 0.15–0.60）。各滑杆步长：灵敏度 0.05、加速度/快速点击阈值/捏合阈值 0.01、平滑 0.02、滚轮速度 0.5、四向移动速度 10 px/s、拖拽位移 1 px。

底部按钮：`保存配置`、`另存为…`、`恢复默认参数`；右侧 `保存并启动控制`（真实鼠标）、`保存并干跑测试`（加 `--dry-run`，不碰真实鼠标）、`暂停 / 恢复 (F8)`、`停止 (F9)`。启动后控制进程在独立子进程运行，日志写入项目根目录 `hands_control-run.log`；GUI 状态栏显示 PID 与退出码。点击停止会发送 F9 让控制进程优雅退出并松开所有按住的按键。

**可绑定的手势**（10 种）：张开手掌、握拳、V 字（食指+中指）、只伸食指、三指（食+中+无名指）、OK 手势（拇指食指成圈、余三指伸直）、拇指捏食指、拇指捏中指、拇指捏无名指、拇指捏小指。

**可绑定的鼠标动作**（按鼠标动作拆分）：

| 类别 | 动作 | 触发方式 |
|---|---|---|
| 左键 | `左键（点击 / 按住拖拽）` | 手势满足即按下，保持手势时移动手掌可拖拽，手势结束松开（快速触发=单击） |
| 右键 | `右键（单击）` | 手势成立时触发一次，需结束后再触发 |
| 滚轮 | `滚轮（跟随手上下移动）`、`滚轮向上（按住连续滚）`、`滚轮向下（按住连续滚）` | 前者按手掌上下位移换算滚轮；后两者按住时按 `wheel_repeat_s` 间隔连续滚 |
| 四向移动 | `鼠标上移`、`鼠标下移`、`鼠标左移`、`鼠标右移` | 保持手势期间按 `digital_speed × sensitivity` 像素/秒连续移动 |
| 自由移动 | `跟随手掌移动（四向自由移动）` | 1-Euro 滤波后的相对（或绝对）指针移动 |

默认映射：拇指捏食指→左键、拇指捏中指→右键、V 字→滚轮（跟随手上下）、张开手掌→跟随手掌移动；握拳默认冻结，也可给它绑定任意动作（绑定了动作后不会再冻结）。同一手势可绑定多个动作（例如张开手掌同时 `鼠标上移` + `鼠标右移` = 斜向移动）。普通点击/右键/连续滚轮默认要连续 `press_frames` 帧确认，但强捏合（≤`pinch_fast_on`）走单帧快速通道；方向与跟随移动从第一帧立即生效；V 字滚轮用 `scroll_frames` 帧确认。`tap_drag=false` 可恢复 v0.2 的“捏合立即按下左键”行为。配置保存在 `config.json`（已从仓库忽略，不入库）。

常用参数：

```powershell
python -m hands_control --mode absolute           # 绝对定位：手掌位置直接映射到屏幕
python -m hands_control --sensitivity 2.2         # 指针更快
python -m hands_control --acceleration 0          # 关闭速度加速
python -m hands_control --width 1280 --height 720 # 请求 720p 采集（VM 里只测过 640x480@30）
python -m hands_control --camera 1 --backend msmf
python -m hands_control --start-paused            # 启动先暂停，按 F8 开始控制
python -m hands_control --print-config            # 打印全部默认配置
python -m hands_control --image some.jpg          # 离线单图检测模型（不碰摄像头/鼠标）
```

配置文件：复制 `config.example.json` 修改，再用 `--config my.json` 加载。所有字段见该文件；常用调参：

| 字段 | 默认 | 说明 |
|---|---|---|
| `mode` | `relative` | `relative` 触控板式相对移动；`absolute` 指向屏幕哪里就到哪里 |
| `sensitivity` | `1.6` | 相对模式增益：手在画面里横向移动 10% 画面宽度，指针约移动 16% 屏宽 |
| `acceleration` / `speed_ref` | `0.4` / `1.5` | 快速移动时额外增益（最高 `sensitivity×(1+acceleration)`）；设 `acceleration=0` 关闭 |
| `min_cutoff` / `beta` | `1.2` / `0.5` | 1-Euro 滤波：`min_cutoff` 越大越跟手越抖，越小越稳越钝；`beta` 越大快速移动延迟越小 |
| `pinch_on` / `pinch_off` | `0.30` / `0.50` | 捏合进入/松开阈值（拇指尖-食指尖距离 ÷ 掌心长度，优先用 3D world landmarks）。容易误触就把 `pinch_on` 调小（如 0.26） |
| `right_pinch_on` / `right_pinch_off` | `0.30` / `0.50` | 右键阈值 |
| `pinch_fast_on` | `0.22` | 强捏合阈值：≤ 此值单帧即可确认（快速点击/快速右键），也用于判定短捏是否足够深 |
| `pinch_commit_on` | `0.26` | 短捏提交点击所需的最深捏合比；只擦到 `pinch_on` 但未达此值的弱捏合不会点击 |
| `tap_drag` | `true` | 左键点击/拖拽分离：短捏松手=点击；按住/移动=拖拽。`false` = 旧版捏合立即按下 |
| `drag_hold_s` / `drag_move_px` | `0.22` / `18.0` | 捏合按住达到该秒数，或捏住后移动达到该屏幕像素数，才按下左键进入拖拽 |
| `press_frames` | `2` | 普通捏合/姿态/按钮连续多少帧确认（强捏合快速通道不受此限；越大越不误触但略慢） |
| `scroll_frames` | `2` | 连续多少帧 V 字进入滚动模式 |
| `scroll_gain` | `12.0` | 手上下移动整幅画面高度对应的滚轮格数（12 格 ≈ 每移动 4% 画面高度滚一格） |
| `scroll_natural` | `true` | `true`：手向下移 = 自然触控板方向（内容跟着手向下）；`false` 反向 |
| `freeze_fist` | `true` | 握拳冻结指针 |
| `mirror` | `true` | 原始摄像头画面左右镜像（自拍镜像）；若你的摄像头驱动已镜像导致方向相反，设 `false` |
| `gesture_map` | 默认 4 条 | 手势→鼠标动作映射数组，每项 `{"gesture","action","enabled"}`；由 GUI 编辑或手改 JSON |
| `digital_speed` | `400` | 四向移动的基础速度（像素/秒，再乘 `sensitivity`）；GUI 可直接调 |
| `wheel_repeat_s` | `0.12` | `wheel_up`/`wheel_down` 按住时自动重复间隔（秒） |
| `capture_width/height/fps` | 640 / 480 / 30 | 采集参数；模型输入尺寸固定，640×480@30 延迟最低。本机主机摄像头实测所有模式上限 30fps（请求 60 只会得到 30 帧），设 `--fps 60` 不能提高实际采样率 |
| `preview` / `dry_run` / `duration` | `true` / `false` / `0` | 预览窗 / 不注入真实鼠标 / 运行 N 秒后退出（用于基准测试） |

> 触发误拖/误点击：先把 `pinch_on` 调到 `0.26~0.28`、`pinch_fast_on` 调到 `0.18~0.20`，或把「拖拽启动按住时间」加大到 250–300 ms；若觉得点击不够灵敏，把 `pinch_fast_on` 调回 `0.22~0.24`。也可先 `--dry-run --verbose` 看日志动作。

### 识别链路、模型与帧率（v0.3.0 说明）

- **OpenCV 只做取流/预览**：`VideoCapture` 读摄像头、预览窗绘制骨架；**手部识别模型是 Google MediaPipe Tasks `HandLandmarker` 1.5.0**（`models/hand_landmarker.task`，float16/latest 官方模型）。手势语义（捏合/点击/拖拽/滚轮/冻结）、3D 比值、1-Euro 平滑与状态机都是本项目在 MediaPipe 关键点之上自行实现。
- **模型有没有更新**：截至 2026-12-31，PyPI 与 GitHub 的最新稳定版仍是 **MediaPipe 1.5.0（2026-12-18）**，本项目已在用；存在开发版 `mediapipe-nightly 1.5.1rc20261230`，但属于预发布，主要改框架/构建，官方没有发布更新的 Hand Landmarker 稳定模型，故不贸然升级。OpenCV 5.1 只负责采集，不提供手势模型。
- **为什么不盲目换模型**：MediaPipe Hand Landmarker 是官方维护、本地 CPU 可跑 30+ fps 的最轻量 21 点手部模型；更大的 RTMPose/YOLO-pose 手部模型精度或抗遮挡更强，但需额外的模型运行时/权重，延迟和部署成本上升，对 640×480 单手的触控板场景收益未证实。先用好现有模型未利用的 `hand_world_landmarks` + 状态机改进更划算。
- **帧率实测**：本机主机摄像头（Integrated Camera，OpenCV DSHOW/MJPG）实测：640×480@30→30.0 fps；640×480 请求 60→实际仍 30.0 fps；1280×720@30→29.9 fps；1280×720 请求 60→实际仍 30.0 fps；请求 1920×1080@30→设备给 1280×720@30。主机 MediaPipe 纯推理均值 12.30 ms、P95 14.02 ms（640×480 帧），说明**瓶颈在摄像头 30fps，而非推理**；把采集帧率调到 60 对这个摄像头无效。VM 真实摄像头 dry-run 29.99 fps。
- **视场角**：FOV 由镜头/传感器硬件决定，软件降分辨率、缩放或裁切都不能扩大视野；只能通过换更广角摄像头（或把摄像头放远/调整角度）改善。

## 四、实机验证记录（win11test 虚拟机 + 主机，2026-12-30 ～ 12-31）

环境：Windows 11 x64 虚拟机（4 vCPU / 8 GB），主机 Integrated Camera 经 VMware USB 直通；VM 内安装 Python 3.12.10、MediaPipe 1.5.0、opencv-contrib-python 5.1.0.95、numpy 2.6.0。摄像头实际出图 640×480@30（MJPG，DirectShow）。

| 测试 | 结果 |
|---|---|
| 单元测试（几何/手势状态机/滤波/配置/鼠标 dry-run/自定义映射/3D world landmarks/tap-drag 状态机/WinRT 暂存） | **73 项全部通过**（主机 Python 3.15.3 与 win11test Python 3.12.10 均通过） |
| 离线模型单图检测（MediaPipe 官方示例图 `woman_hands.jpg`） | 检测到 `Left(0.94)`，五指伸直特征正确，推理约 29 ms（含首次） |
| 真实摄像头 + 预览窗，dry-run 运行 20 s | 600 帧，**29.99 fps**，推理均值 **10.39 ms**、P95 **13.52 ms**、最大 22.7 ms；预览渲染无报错 |
| 真实摄像头无预览，dry-run 运行 15 s | 452 帧 / 15.024 s，**30.08 fps**，推理均值 **10.43 ms**、P95 **12.65 ms**、最大 21.53 ms（启动约 7.5 s，不计入运行 FPS） |
| 真实摄像头前出现真人手部的一次运行（dry-run + F8 测试） | 361 帧中 27 帧检测到手（7.5%）；引擎实际输出 `left_down=1, move=4, left_up=1`；F8 按下日志依次出现 `PAUSED (F8)` → `RESUMED (F8)` → `PAUSED (F8)`，暂停期间无任何动作 |
| Windows 鼠标后端（VM 内真实注入） | 相对移动 `(+60.3,-25.7)` → 光标实际位移 `(+60,-25)`，反向恢复原位精确；`left_down` 按下状态被系统读到、`left_up` 后释放；右键按下/抬起完成 |
| 真实摄像头画面下的人脸自动检测（eViacam 测试旁证） | 上游 Haar 级联在该 VM 画面上未命中；手部 MediaPipe 模型能正常检出（见上） |
| **v0.2 GUI 实测**（win11test，pythonw 启动 `--gui`） | 三页签、滑杆、表格、按钮正常显示；表格中「添加为新映射：只伸食指 → 鼠标上移」并点保存，`config.json` 中确实出现 `point -> move_up`；点「保存并干跑测试」成功启动子进程 30.1 fps，日志中真实手部循环出现 `fist (freeze)`、`drag / left down`、`scroll`、`move up`（自定义映射生效）、`idle`；点「停止 (F9)」后子进程优雅退出，`exit_code=0`、30.1 fps、实测动作 `move=215, left_down=12, left_up=12, right_click=28` |
| **v0.2.1 主机实测（历史：临时外部 venv）** | 默认 `dshow` 经 OpenCV 5.1 打开 Integrated Camera：280 帧 / 10.001 s，28.0 fps、exit 0；强制 `--backend winrt`：212 帧 / 8.024 s，26.42 fps、exit 0 |
| **v0.2.1 GUI 真人实测**（主机） | 从 `run_gui.cmd` 点「保存并启动控制」：日志持续 **29.8–29.9 fps**、手部检出约 82%，状态出现 `move`、`idle`、`right pinch`、`fist (freeze)`，动作日志出现 `move`、`right_click`、`left_down`、`left_up`、`scroll`；无返回码 1 |
| **v0.3.0 算法/VM 实测**（2026-12-31） | **73 项单测全过**（新增 3D world landmarks 的捏合/指伸/回退测试、单帧强捏合点击、弱捏合不点击、按住启动拖拽、移动启动拖拽、关闭 tap_drag 兼容）；win11test：离线单图 `world=True`，食指捏合比从 2D 0.47 变为 3D 0.56；真实摄像头 dry-run **29.99 fps**、推理均值 17.09 ms、exit 0；GUI 逻辑保存 `pinch_on/pinch_fast_on/drag_hold_s/drag_move_px/tap_drag` 通过；GUI 新布局在 VM 截图核对 |
| **v0.3.1 滑块键盘/数值输入实测**（win11test，Tk 8.6） | 鼠标按下滑块后 `focus_is_scale=True`；`<Up>/<Right>/<Down>/<Left>` 对灵敏度依次 2.00→2.05→2.10→2.05→2.00，`Shift+Up`→2.25；数字框输入 3.27 回车→3.27，输入 99 回车自动钳到上限 5.00，输入 0.01 失焦自动钳到下限 0.20；VM 截图确认每行滑块+带上下箭头的数字框显示完整、无裁切；主机/VM 73 项单测仍全过 |
| **v0.3.0 主机摄像头/推理探测** | 640×480@30→30.0 fps；640×480 请求 60→仍 30.0 fps；1280×720@30→29.9 fps；1280×720 请求 60→仍 30.0 fps；请求 1920×1080→实际 1280×720@30；MediaPipe CPU 纯推理 avg 12.30 ms、P95 14.02 ms（40 帧） |
| **v0.2.2 合并到主机唯一 Python 3.15.3 后实测** | 依赖装入主机 `pythoncore-3.15-64`（`numpy` 2.5.5→2.6.0、`opencv-contrib-python` 5.1.0.95、`mediapipe` 1.5.0）；65 项单测全过；`python -m hands_control --dry-run --no-preview --duration 8`：235 帧 / 8.0 s、**29.37 fps**、exit 0；`run_dry_run.cmd` 4 s：120 帧、**29.98 fps**、exit 0；`run_gui.cmd` 启动进程为 `AppData\Local\Python\bin\pythonw.exe -m hands_control --gui`；专用 `%LOCALAPPDATA%\hands_control\venv` 与工作区旧 `.venv` 已删除 |

**未验证 / 边界（如实说明）：**

- 自动化运行期间无法由我摆出持续的标准手势，所以**逐手势的真实手感（点击误触率、拖拽顺手度、滚轮速度、灵敏度主观感受）需要 LMK 本人上手验收**；逻辑层（捏合/拖拽/右键/滚动/冻结/暂停/丢手松键）由 73 项单元测试覆盖。v0.3.0 新默认阈值（`pinch_on=0.30`、`pinch_fast_on=0.22`、`pinch_commit_on=0.26`、`drag_hold_s=0.22`、`drag_move_px=18`）按 MediaPipe 样例与几何推算设定，未针对你的手型做标定；若仍偏松或偏紧可在 GUI 滑杆/数值框微调。
- 未测试 1280×720/1080p 采集下的本程序延迟（VM 直通链路只稳定给 640×480@30；MediaPipe 内部输入尺寸固定，预计推理耗时变化不大，主要增加取流/缩放开销）。
- GUI 在 Windows 11 中文系统上实测（VM：Python 3.12.10、141% 缩放；主机：Python 3.15.3）；更高分辨率/深色主题/多显示器布局未逐一验证。GUI 中文界面未做英文翻译。主机 GUI 实际窗口由 LMK 本人上手验收。
- 仅适配单摄像头、单手、单个主显示器；多显示器/高 DPI 缩放/多手尚未支持。绝对模式使用主屏物理像素。
- 程序未签名、未打包 exe；需要 Python 3.12+ 环境（已提供 `requirements.txt` 与模型文件，可离线运行）。

### v0.2.1 / v0.2.2 修复：主机上 GUI 启动返回码 1 / 摄像头打不开（现已合并为单一环境）

1. **直接原因**：主机原先只有 Python 3.15.3，没有安装项目依赖；GUI 的 `保存并干跑测试` / `保存并启动控制` 会用同一个 Python 启动控制子进程，于是立即报 `hands_control: error: No module named 'mediapipe'` 并返回 1。**v0.2.2 起已合并为单一主机环境**：依赖直接装在主机 Python 3.15.3 中，`setup_runtime.cmd` 只做 `pip install -r requirements.txt`，`run_*.cmd` 使用主机 `python` / `pythonw`，GUI 的 `_child_python()` 使用与 GUI 相同的 Python（自动选同级 `python.exe`）。启动失败时状态栏会显示日志最后一行错误（不再只有返回码）。
2. **第二个坑（本机特有）**：工作区目录带 **Low 强制完整性标签**，在目录里创建的 `.venv\Scripts\python.exe` 以及 `tools\bin\winrt_camera.exe` 都会以 Low 完整性运行，Windows 摄像头隐私策略会拒绝访问（OpenCV 报 `backend generally available but can't be used to capture by index`，WinRT 报 `0x80070005` / `C00DABE0`）。因此**不要在工作区里建 `.venv`**：主机唯一的 Python 装在 `%LOCALAPPDATA%\Python\pythoncore-3.15-64`（Medium 完整性）；WinRT helper 启动前也会被复制到 `%LOCALAPPDATA%\hands_control\bin\winrt_camera.exe` 再运行。
3. **采集兜底**：默认仍按 `dshow`/`msmf`/`auto` 用 OpenCV；若 OpenCV 打不开摄像头，Windows 上会自动尝试 `tools/bin/winrt_camera.exe`（WinRT MediaCapture + MediaFrameReader，C++/WinRT，约 191 KB，源码 `tools/winrt_camera.cpp`），也可在配置/GUI 后端显式选 `winrt`。无网络、无 Python 额外依赖。
4. **排查顺序**：看项目根目录 `hands_control-run.log`；`No module named ...` → 运行 `setup_runtime.cmd`；`cannot open camera` → 确认没有其他程序占用摄像头，或在 GUI「摄像头与高级」把后端切到 `winrt` / `auto`；仍不行把日志最后几行发我。

## 五、隐私与本地处理

- `hands_control` 代码中**没有任何网络请求**：摄像头帧只在进程内存中传给 MediaPipe；只有 21 个手部关键点坐标交给手势状态机；不写视频、不保存截图、不发遥测。
- 首次 `pip install` 与 `tools/download_model.py` 需要联网；仓库已包含 `models/hand_landmarker.task`（7,819,105 字节，SHA-256 `FBC2A30080C3C557093B5DDFC334698132EB341044CCEE322CCF8BCF3607CDE1`），之后可断网运行。
- 模型来自 `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task`（官方 MediaPipe 模型库）。MediaPipe 是 Google 的开源库；本项目只调用其本地 Tasks API。

## 六、代码结构

```
hands_control/
  __main__.py / cli.py     命令行入口与参数
  config.py                Settings 数据类、JSON 加载与校验
  mappings.py              10 种手势、10 种鼠标动作的中文词表与 Mapping 数据类
  landmarks.py             21 点手部几何：掌心/指伸/捏合/归一化
  filters.py               1-Euro 自适应低通滤波器
  gestures.py              可配置映射的触控板手势状态机（纯逻辑，可单测）
  mouse.py                 Windows 鼠标注入 + DryRun 记录器
  tracker.py               MediaPipe HandLandmarker 封装（本地推理）
  app.py                   采集循环、预览绘制、热键、统计
  gui.py                   Tkinter 控制台：参数/灵敏度/映射编辑/启动与停止
  winrt_camera.py          WinRT helper 的子进程封装（OpenCV 采集失败时的备用摄像头通道）
models/hand_landmarker.task  MediaPipe 手部关键点模型
tools/download_model.py     模型下载与 SHA-256 校验
tools/winrt_camera.cpp      WinRT MediaCapture 采集 helper 源码（C++/WinRT）
tools/bin/winrt_camera.exe  预编译 helper（x64，约 191 KB；运行时复制到 %LOCALAPPDATA%\hands_control\bin）
tests/                      65 项单元测试 + 合成手部关键点生成器
config.example.json         全量默认配置
docs/RESEARCH.md            开源方案调研与取舍
setup_runtime.cmd           在主机唯一 Python 环境中安装/更新依赖
run_hands_control.cmd       启动真实控制
run_dry_run.cmd             启动安全 dry-run
run_gui.cmd                 启动图形控制台
```

架构数据流：

```
摄像头帧 (OpenCV/DirectShow 640x480@30；失败时自动切 WinRT helper 640x480@30)
  → MediaPipe HandLandmarker（本机 CPU XNNPACK，约 9–12 ms/帧）
  → HandObservation（21 个归一化关键点）
  → extract_features（掌心位置、指伸、捏合比）
  → GestureEngine（读取 Settings.gesture_map；逐手势判定 → 逐动作语义）
  → Action(move / left_down / left_up / right_click / scroll / warp)
  → WindowsMouse（SetCursorPos 精确线性移动 + mouse_event 按键/滚轮；或 DryRunMouse）
```

为什么移动用 `SetCursorPos` 而不是相对 `mouse_event`：实测 `mouse_event` 的相对位移会被 Windows「提高指针精确度」曲线放大（请求 +60px 实得 +97px，且正反向不对称），手感不可控；`SetCursorPos` 逐帧基于当前光标位置位移，实测 +60/−26 精确线性，且仍与真实鼠标兼容（每次读取当前坐标再叠加）。

## 七、测试

```powershell
python -m unittest discover -s tests -v
```

不依赖摄像头和 MediaPipe 的纯逻辑测试：几何提取、方向/镜像、左右键互斥与滞回、点击/拖拽/右键单次触发、V 字滚轮方向与冻结、握拳、丢手/暂停自动松键、绝对模式、1-Euro 滤波、配置校验、命令行与 DryRun 鼠标；v0.2 新增映射校验与 JSON 往返、四向移动方向/速度/灵敏度缩放、斜向组合、按住连续滚轮上下、自定义姿态触发点击/拖拽/右键、握拳覆盖冻结、禁用映射、自定义手势滚轮跟随、WinRT helper 暂存路径、单图/摄像头/命令测试共 65 项。

真实模型/摄像头自检：

```powershell
python -m hands_control --image path\to\hand.jpg   # 单图检测，返回码 0 = 检出手
python -m hands_control --dry-run --no-preview --duration 10 --log-interval 2
```

## 八、路线图

- **v0.2（已完成）**：Tkinter GUI 控制台、灵敏度滑杆、自定义手势→鼠标动作映射（左键/右键/滚轮/四向移动/跟随手掌）、配置保存与一键干跑/启动/停止。
- **v0.3（已完成）**：3D world landmarks 捏合/指伸判定、左键点击/拖拽分离、单帧强捏合快速通道、收紧默认阈值、GUI 新增快速点击/拖拽参数。
- **v0.4**：手势参数自校准向导（引导捏合 3 秒自动算阈值）、托盘图标、打包独立 exe（PyInstaller）、横向滚动/缩放、映射方案切换。
- **v0.5**：头部姿态备用输入（复用本仓库同一套状态机与滤波，接 MediaPipe Face Landmarker 或 eViacam 风格光流）；多显示器与 DPI 适配；每应用配置。
- **视线**：评估接入 EyeGestures 做「看向哪里 → 指针候选位置」，与手势点击/滚动组合；需先解决 GPL-3.0 许可边界与标定体验（见 `docs/RESEARCH.md`）。
- **更深的手势**：双手捏合缩放、OK 手势确认、自定义手势录制。

## 九、相关项目与致谢

- [google-ai-edge/mediapipe](https://github.com/google-ai-edge/mediapipe) — 手部 21 点关键点本地推理（Apache-2.0），本项目主力引擎。
- [LMKcn/eviacam](https://github.com/LMKcn/eviacam) — 本作者的 Enable Viacam Windows 社区构建：r2 支持摄像头原生分辨率人脸光流追踪与过载自适应降级，可作为头部控制方案，与 hands_control 互补。
- [NativeSensors/EyeGestures](https://github.com/NativeSensors/EyeGestures) — 视线追踪候选（GPL-3.0，见调研文档，暂未接入）。
- 其余候选（AirCursor、gesturemouse、virtual-mouse 等）的对比见 `docs/RESEARCH.md`。

## 十、许可

本仓库代码采用 MIT License，见 `LICENSE`。第三方依赖及其许可证：

- MediaPipe / LiteRT：Apache-2.0
- OpenCV（opencv-contrib-python）：Apache-2.0
- NumPy：BSD-3-Clause
- `models/hand_landmarker.task`：MediaPipe 官方发布的模型文件（Apache-2.0）
