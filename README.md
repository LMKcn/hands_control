# hands_control

用摄像头控制 Windows 鼠标：**内置 eVIacam 增强头部控制（头动移指针、闭眼点击/左右单眼闭合、握拳暂停/张开恢复）＋ 手势隔空触控板（相对/绝对/偏移速度，当前搁置但保留可用）**。画面全部在本机处理，不上传云端；可打包成单个 exe。

- 当前版本：**v0.5.3（右键功能可选（默认关闭，所有闭眼统一左键）；界面措辞统一为闭/睁；模型区新增打开所在文件夹按钮；参考点改为刚体一致性校验（平移+旋转角速度/半径统一、剔除离群点、运动离散整体放弃并回退仅用肩线）；2027-01-02）**
- 平台：Windows 10 / 11 x64
- 技术栈：主机 Python 3.12+（实测 3.12.10 / 3.15.3）+ MediaPipe Tasks `HandLandmarker`（手势 + 握拳暂停）、`FaceLandmarker`（头部移动 + eyeBlink/eyeSquint/eyeWide blendshapes）与 `PoseLandmarker` lite（躯干 ROI 提示/后备肩线）+ OpenCV 取流/预览/稀疏光流（Lucas-Kanade）跟踪躯干参考点；PyInstaller 打包单文件 exe
- 开源许可：MIT（本仓库代码）；模型 `models/hand_landmarker.task`、`models/face_landmarker.task`、`models/pose_landmarker_lite.task` 来自 Google MediaPipe 官方模型库（Apache-2.0）；v0.4.x 的外部 eViacam 启动模块 `eviacam.py` 保留作历史/兼容，v0.5.0 GUI 不再调用外部 eViacam（GPLv3 程序不随本仓库分发）

---

## 一、现在能做什么

| 能力 | 状态 |
|---|---|
| 张开手移动 → 指针相对移动（触控板式，1-Euro 滤波 + 速度自适应增益） | ✅ 已实现 |
| **偏移速度模式**：握拳→张开把当前手位设为原点，手的偏移坐标作为指针速度；手离开画面/暂停即停并删除原点；死区范围可调 | ✅ v0.4.0 |
| 拇指+食指捏合 → 左键：短捏松手=点击；按住或移动=拖拽；轻擦阈值不点击 | ✅ v0.3.0 改进 |
| 快速捏合单帧通道：强捏合（≤`pinch_fast_on`）单帧即确认，缓解 30fps 下快捏漏检 | ✅ v0.3.0 |
| 捏合比/指伸使用 MediaPipe 3D `hand_world_landmarks`（含 2D 回退），降低手倾斜/透视影响 | ✅ v0.3.0 |
| **3D+2D 双视图共识**：3D 度量距离与 2D 投影同时认为指尖靠近才判捏合（取较大比值）；手指伸直取 3D/2D 任一伸直（OR）防止转动手腕时把张开手掌误判为握拳/捏合 | ✅ v0.4.1 |
| 拇指+中指捏合 → 右键单击（每次捏合只触发一次） | ✅ 已实现 |
| 食指+中指竖起（V 字）→ 滚动模式，上下移动手滚轮；水平移动不滚不点 | ✅ 已实现 |
| 握拳 → 冻结指针（相当于手指离开触控板） | ✅ 已实现 |
| 手移出画面 / 失焦 / F8 暂停 → 自动松开按住的左键（防粘键） | ✅ 已实现 |
| 实时预览窗：骨架、当前手势、FPS、推理耗时 | ✅ 已实现 |
| **预览窗置顶**：可勾选“预览窗固定在最上层（置顶）”（`preview_always_on_top` / `--preview-on-top`） | ✅ v0.4.1 |
| **内置 eVIacam 增强头部控制**：MediaPipe Face Landmarker 鼻尖跟踪 → 相对移动指针；灵敏度/加速度/平滑/静止死区可调；不再依赖外部 `eViacam.exe`，没有顶部点击选项栏 | ✅ v0.5.0 |
| **动态躯干参考点（刚体一致性，替代固定肩线）**：启动前几秒（默认 2 秒，可调）从下巴下方、双肩宽度范围内的衣领/肩/衣服纹理自动选点，前后向 Lucas-Kanade 光流逐帧跟踪；参考点按**刚体运动**（平移 + 以座椅为圆心的旋转，所有内点同一角速度、线速度与半径成正比）拟合与推进，不随多数点运动的离群点被剔除；若点间运动相互离散/无多数一致则整组放弃，**回退到仅用 Pose 肩线**（Pose 不可用才退眼中点/鼻尖）；手部及其扩展包围盒内的点不会入选；丢点自动重选；预览按 R 重选 | ✅ v0.5.3 |
| **Pose 肩线后备（v0.5.1 引入）**：`PoseLandmarker` lite 取双肩中点；动态躯干参考未选够点、被剔除或运动离散时，回退到**仅用 Pose 肩线**作为参考（Pose 不可用时才退眼中点/鼻尖）；`head_use_shoulders=false` 可关闭肩线后备 | ✅ v0.5.1 / 后备 v0.5.3 |
| **闭眼点击 / 左右单眼闭合（右键功能可选）**：**默认不启用右键功能**，无论左眼、右眼还是双眼闭合都只触发左键单击；勾选「启用右键功能」后才按双眼/仅左眼/仅右眼三个动作映射执行（默认左键/左键/右键，也可设无动作或双击）；默认单次闭合 ≥200 ms（可调 30–2000 ms），阈值可调；闭眼期间指针冻结 | ✅ v0.5.0 / 右键可选 v0.5.3 |
| **握拳暂停 / 张开手掌恢复**：画面中出现稳定握拳 → 暂停头部控制；稳定张开手掌 → 恢复（v0.5.1 修复：帧间保持上次手部姿势，握拳不再要求先张开手掌；原先空帧清空稳定计数导致握拳不暂停） | ✅ v0.5.1 |
| **手/拳遮挡眼睛抑制**：手部关键点落入眼框时暂停该段闭眼判定 0.25 s，冻结指针、不触发点击，不再把被手遮住的眼睛误判为闭眼 | ✅ v0.5.1 |
| **个人睁/闭眼模型 v2（小眼睛/眼镜适配 + 单眼闭合专项）**：校准窗口按键 `O` 双眼睁、`C` 双眼闭、`L` 只闭左眼、`R` 只闭右眼、`T` 训练保存 `eye_model.json`、`X` 清空；每眼一个 40×20 CLAHE 灰度眼图（800 维）+ eyeBlink/eyeSquint/eyeWide（803 维）的 L2 逻辑回归，训练时 ±1 像素抖动增强；单眼闭合样本同时用于闭眼侧与对侧睁眼训练；运行时替换通用 eyeBlink 分数，阈值可调；旧 v1 24×12 模型拒绝加载并提示重训 | ✅ v0.5.2 |
| **三次双眼闭合回中**：连续 3 次双眼闭合（默认 2.5 s 窗口内，次数 2–6 可调）触发回中：忽略头部动作 1.0 s（开启后可调 0.3–5 s），期间冻结指针、抑制闭眼点击；结束后以回正后的头位重新设基线不跳变；触发回中的那次不触发点击（前两次仍按映射：未启用右键功能时均为左键单击；启用右键后把「双眼同时闭合」设为无动作可免前两次点击） | ✅ v0.5.2 / 说明修正 v0.5.3 |
| **打开模型所在文件夹**：闭眼模型区「打开模型所在文件夹…」按钮一键打开 `eye_model.json` 所在目录（源码为仓库根，exe 为 exe 同目录） | ✅ v0.5.3 |
| **GUI 三大区重构**：手势控制 / eVIacam 头部控制各自包含全部调节项、保存与启动按钮；摄像头/预览置顶/模型/日志等共享项归入「全局设置」 | ✅ v0.5.0 |
| **单文件 exe**：PyInstaller 将 GUI、手势与头部引擎（含躯干参考光流）、MediaPipe 模型（手/人脸/姿态）打包为一个 `hands_control.exe`（150,055,568 字节 ≈ 143 MiB，主机/VM 实测可运行；主机请用 `run_exe.cmd`） | ✅ v0.5.3 |
| 相对 / 绝对 / 偏移速度三种指针模式、灵敏度/加速度/阈值全部可配置 | ✅ v0.4.0 |
| **Tkinter 控制台 GUI**：常用参数、灵敏度滑杆、映射增删改、保存/干跑/启动/暂停/停止、头部控制页签 | ✅ v0.4.0 |
| **自定义手势 → 鼠标动作映射**：左键、右键、滚轮（跟随/向上/向下）、上移/下移/左移/右移、跟随手掌 | ✅ v0.2.0 |
| 托盘图标、独立 exe、双手手势、横向滚动 | ⏳ 后续 |
| 外部经典 eViacam 启停接入（工作区暂存到 `%LOCALAPPDATA%` 避开 Low 完整性） | ✅ v0.4.1 历史功能；v0.5.0 起 GUI 改用内置增强头部控制，不再调用外部 exe |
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

### 偏移速度模式（v0.4.0，`mode=velocity`）

把张开的手掌当作一根「虚拟摇杆」：手相对原点的偏移**不是位移，而是速度**。

1. 在 GUI「控制与灵敏度 → 指针模式」选 **偏移速度（握拳张开定原点，手的偏移 = 鼠标速度）**（或 `--mode velocity`）。默认映射里的「张开手掌 → 跟随手掌移动」需保持启用（也可把别的姿势绑到 `move_follow`）。
2. **握拳 → 张开**：张开那一帧的手掌位置被记为坐标原点；只张开不先握拳不会动，也不会自动定原点。
3. 手从原点向上/下/左/右偏移，指针就朝对应方向移动；偏移越大越快。映射（画面 640×480 示意）：用户方向 `ox,oy`（已按 `mirror` 纠正左右）每轴先扣掉死区 `velocity_deadzone`（默认 `0.06`，即画面宽/高的 6%），剩余偏移 `ex,ey` 乘以 `velocity_gain`（默认 `2.0`，满幅偏移对应每秒 2 个屏宽的屏速）和屏幕尺寸后对 `dt` 积分：`vx = ex × velocity_gain × screen_width`，`vy = ey × velocity_gain × screen_height`。偏移在死区内时该轴速度为 0（另一轴仍可动）；刚好越过死区从 0 连续增长，不跳变。
4. 预览窗（`preview=true`）会画出原点十字、死区方框以及原点→掌心中心的连线，状态栏显示 `move (velocity)`；未定原点时显示 `velocity (fist-open to set origin)`，握拳时显示 `fist (reset origin)`。
5. **握拳**：立即清除原点并进入待定点状态；再次张开时把当前手位设为新原点。**手离开摄像头画面**（或 F8 暂停、丢跟踪）同样立即停止移动并删除原点；重新出现后只张开手不会恢复原点，必须再次握拳→张开才会重设。点击/右键/滚轮等非握拳手势不会删除原点，松开后继续以同一原点计算速度（拖动中仍可移动）。

调参建议：死区太小容易在原点附近抖动，太大则起步范围大；`velocity_deadzone` 0.04–0.10、`velocity_gain` 1.5–4.0 可按手型与屏幕大小微调。`velocity_gain` 单位是「屏宽/秒（归一化偏移 1.0 时）」。

### 三种指针模式的区别（相对 / 绝对 / 偏移速度）

| 模式 | 原理 | 手感 / 适用 | 注意 |
|---|---|---|---|
| `relative` 相对（触控板式，默认） | 每帧手掌在画面里的**位移增量** × `sensitivity`（快移时再加 `acceleration`）变成指针位移 | 像笔记本触控板：小幅精确移动、手回中后可继续累积；不看手掌在画面里的绝对位置 | 手停下指针就停；速度由手移动快慢决定；可配合张开手掌移动、捏合点击/拖拽 |
| `absolute` 绝对（指向屏幕） | 手掌在画面中的**绝对位置**（按 `absolute_margin` 去掉四边后线性映射）直接对应屏幕坐标；第一帧 `warp` 到对应位置，之后发差值 `move` | 像把摄像头画面当触摸屏：手移到画面哪里指针就到屏幕哪里；大范围定位直观 | 摄像头视场有限，画面外的屏幕区域需要靠边缘映射；手自然抖动会直接传到指针；不是累积位移 |
| `velocity` 偏移速度 | 握拳→张开把当前手位记为原点，手的**偏移坐标（扣死区后）当作速度**，偏移越大指针越快，方向由偏移方向决定 | 像虚拟摇杆：手保持在某偏移处指针持续移动，回到死区内就停；适合长距离巡航 | 只张开不定原点，必须握拳→张开；手离画面/暂停删原点；`velocity_gain` / `velocity_deadzone` 可调 |

`relative` 与 `absolute` 由 `mode` 控制「跟随手掌移动（`move_follow`）」的算法；四向移动动作（`move_up/down/left/right`）仍按 `digital_speed × sensitivity` 连续移动。你当前主机 `config.json` 保存的是 `mode=absolute`；想回到更稳的触控板手感可在 GUI 点「相对（触控板）」，想试新手感点「偏移速度」。

### v0.4.1：3D 距离测量与转腕防误判

- **已有的 3D 测量**：MediaPipe HandLandmarker 的 `hand_world_landmarks` 是 21 个点的米制 3D 预测坐标（不是深度相机实测，是模型推断的 3D）；v0.3.0 起已经用它的 3D 欧氏距离计算捏合比与手指伸直，而不是只用 2D 像素距离。3D 欧氏距离在手腕刚性转动下保持不变（单测用旋转矩阵验证）。
- **为什么仍会误判**：3D world landmarks 在极端手腕角度、遮挡或侧对镜头时会出现预测误差；2D 投影在手腕转向镜头时会被透视压缩（手指看起来变短→被当成握拳；拇指/食指投影靠近→被当成捏合）。只看其中一种都可能误判。
- **v0.4.1 改为双视图共识**：
  * **捏合**：`pinch_index/middle/ring/pinky` 取 3D 比值与 2D 比值的**较大者**（`max`）。也就是 3D 距离与 2D 投影都要足够近才判捏合；单看 3D 的噪声或单看 2D 的透视压缩都不能单独触发。真实捏合时指尖在 2D/3D 都几乎重合，仍然能触发（快速点击通道与 `pinch_on/pinch_off` 阈值含义不变，仍可按手感微调）。
  * **伸指 / 握拳**：每根手指的 `extended` 取 3D 判定与 2D 判定的**逻辑或**（任一视图认为伸直就算伸直）。3D 预测把伸直手指误判为弯曲时，2D 仍能阻止整只手被当成握拳；真实握拳在 2D 和 3D 都表现为收起。
  * 没有有效 3D world landmarks 时自动退回纯 2D，与旧行为一致。单测覆盖：3D 捏合但 2D 张开 → 拒绝；2D 压缩但 3D 张开 → 拒绝；3D/2D 都捏合 → 接收；3D 弯曲但 2D 伸直 → 不算握拳；双视图都收 → 握拳；刚性旋转 3D 坐标后捏合比/伸指判定不变。
- **边界**：这是软件几何层面的抗旋转改进，无法消除模型在极端遮挡/完全侧对镜头时的手部检测误差；若真实手型下捏合变难触发，可把 GUI 的「捏合按下阈值」从 0.30 略调高到 0.32–0.36 再试。

### v0.5.0：内置 eVIacam 增强头部控制（当前主推）

原版 eViacam 的控制逻辑面向行动不便用户（停留点击、顶部点击栏）。v0.5.0 把头部控制内置进统一控制台，用 MediaPipe Face Landmarker 的 478 点人脸 + `eyeBlinkLeft/eyeBlinkRight` blendshape 重建为适合健康用户的控制方式：

- **头动移指针**：跟踪鼻尖（`FaceLandmarker` landmark 1）的归一化坐标，1-Euro 滤波后按相对位移映射为指针位移：`dx_px = (Δx − deadzone) × 屏宽 × head_gain_x × (1 + head_acceleration × min(1, speed/speed_ref))`，`mirror` 控制左右方向。默认 `head_gain_x=head_gain_y=2.5`、`head_acceleration=0.4`、`head_min_cutoff=1.0`、`head_beta=0.5`、`head_deadzone=0.002`；GUI eVIacam 页有对应滑块。
- **闭眼点击（双眼 / 左眼 / 右眼，右键功能可选）**：每个眼睛按 `eyeBlinkLeft` / `eyeBlinkRight` 分数判定开/闭（阈值默认 `0.60`，带 0.08 滞回）；一次闭合 = 从闭眼开始到重新睁开结束。**默认单次闭合时长 ≥ 200 ms 才触发**（`blink_min_ms=200`，GUI 可调 30–2000 ms；`blink_max_ms=1500`，超过视为久闭休息忽略，0=不限）。**v0.5.3 起右键功能是可选项**：`blink_right_click_enabled` 默认 false，此时无论双眼、左眼还是右眼闭合，全部触发**左键单击**（GUI 中三个动作下拉框置灰，避免误触发右键）；勾选「启用右键功能」后才使用 `blink_both_action / blink_left_action / blink_right_action` 映射，可选 `none`(无动作) / `left_click`(左键单击) / `right_click`(右键单击) / `double_click`(左键双击)，映射默认双眼=左键单击、仅左眼闭合=左键单击、仅右眼闭合=右键单击。
  * 双眼同闭（两眼闭合时长都 ≥ 最短时长）→ 双眼动作；只闭一眼（另一眼未达到最短闭合，哪怕有短暂串扰）→ 该单眼动作；短于最短时长的自然瞬目被忽略。
  * **闭眼期间指针冻结**（不移动），点击在睁眼时触发，避免闭眼时指针漂移；人脸丢失会中止未完成的闭合、不触发点击。
  * 预览窗左上角实时显示 `L open/CLOSED 0.xx  R open/CLOSED 0.xx`（eyeBlink 分数），便于按自己的眼镜/眼型微调阈值和时长。
- **握拳暂停 / 张开手掌恢复**：手部模型每 3 帧（`head_hand_interval=3`）检测一次，连续 2 帧（`head_hand_frames=2`）稳定后确认姿势；帧间保持上一次手部姿势（v0.5.1 修复）。**稳定握拳** → 暂停头部控制（不移动指针、不触发闭眼点击，状态显示 `hand pause (fist); open palm to resume`）；**稳定张开手掌** → 恢复。v0.5.1 起握拳本身即可暂停，不再要求先出现过张开手掌（详见下方 v0.5.1 小节）。
- **不再有顶部点击栏**：v0.5.0 的 eVIacam 头部控制是内置引擎，只有可选的预览窗（鼻尖十字、肩线/肩中点、双眼分数/开闭、手部骨架、`hand=... src=...`、动作图例，可在全局设置中置顶），没有原版 eViacam 的顶部点击选项栏；原版 eViacam 的停留点击由闭眼/单眼闭合点击替代。
- **命令行**：`python -m hands_control --head`（或 exe `hands_control.exe --head --config config.json [--dry-run] [--no-preview] [--duration 10]`），`--face-model PATH` 可指定人脸模型，`--pose-model PATH` 可指定肩部姿态模型；`--calibrate-eyes` 打开个人闭眼模型校准窗口。
- **性能实测**：主机 Face Landmarker 推理均值 ~10 ms、VM ~10 ms，手部每 3 帧一次约 13–14 ms；v0.5.1 新增 Pose lite 每 3 帧一次约 13–15 ms；VM 4 vCPU 下真实摄像头 head 模式 **29.8–30.0 fps**，主机（face+hand+pose）29.75–29.8 fps。

### v0.5.1：握拳暂停修复、遮眼抑制、个人眼模型、肩部参考转头

- **握拳暂停失效的根因与修复**：之前 `run_head` 只在每 3 帧运行手部检测的那一帧把 `hand_pose` 传给引擎，中间帧传 `None`；`HandPauseController` 见 `None` 就清零「连续 2 帧」候选计数，所以握拳永远达不到确认条件。现在帧间保持 `last_hand_pose`，`HandPauseController` 改为**任何稳定 fist 即暂停**、稳定 open 即恢复，`other/None` 只清零候选计数、不清已暂停状态；`pose_from_hand` 的 open 判定放宽为 ≥3 指伸直且食指/中指捏合比 > 0.35。主机真实摄像头实测：`hand pose=fist` → 下一行 `hand pause (paused=True)`，状态切到 `hand pause (fist); open palm to resume`，此后不再产生 `move`。
- **手/拳遮挡眼睛不再误判闭眼**：`FaceObservation` 新增 `eye_mid_x/y`、`eye_dist`、`left_eye_box`、`right_eye_box`（眼框按两眼内/外眼角宽度归一化）。`hand_occludes_eyes(face, hand)` 检查任一手部关键点是否落入任一眼框；命中时引擎进入 0.25 s 遮挡冷却，重置闭眼检测器、冻结指针、不触发点击，状态显示 `eye occluded (hand)`。`run_head` 每帧用最近一次手部检测结果计算遮挡。
- **个人睁/闭眼模型（小眼睛/眼镜适配）**：`eye_model.py` 对每只眼取 24×12 灰度归一化眼部 patch（由原始 RGB + 眼框裁剪，共 512 维）加上 eyeBlink 分数（共 289 维），每眼训练一个 L2 逻辑回归分类器（`train_eye_classifier`），保存到 `eye_model.json`（含 mean/std/weights/bias/样本数/阈值/训练时间）。每类每眼最少 3 个样本、建议 8+ 个。运行时若 `eye_model_enabled` 且文件存在，`run_head` 用 `predict_proba` 替换左右眼 eyeBlink 分数（模型读取失败或无眼框时自动回退 blendshape），并采用 `eye_model_threshold`（GUI 可调 0.1–0.9，默认 0.50）作为开闭阈值；启动日志打印 `eye_model=personal` 与已加载样本数。
  - **怎么训练**：GUI「eVIacam 头部控制」→ 闭眼区「采集/训练个人闭眼模型…」按钮（或命令行 `python -m hands_control --calibrate-eyes`）。弹出校准窗口标题 `eye calibration - O=open  C=closed  T=train+save  Q=quit`：
    * 睁眼正对镜头按 **`O`**（或 `1`）记录一次睁眼样本；
    * 闭眼按 **`C`**（或 `0`）记录一次闭眼样本；建议各 8–12 次，距离/角度/光照略有变化，不要只在一个位置连按；建议每类每眼 ≥ 3，个别情况低于 3 时训练会提示样本不足；
    * 按 **`T`**（或 `S`）训练并保存 `eye_model.json`，窗口显示训练集准确率；
    * `R` 清空已采样本；`Q`/`Esc` 退出。
    * 模型文件位置：源码运行时在仓库根目录，exe 运行时在 exe 同目录（即 `%LOCALAPPDATA%\hands_control\app\eye_model.json`，已 gitignore）。GUI 的「个人模型：…」状态标签会显示是否已训练、样本数与阈值。
- **肩部参考点 + 转头/抬头分离**：`pose_tracker.py` 用 MediaPipe `PoseLandmarker` lite（`models/pose_landmarker_lite.task`，5.8 MB）每 3 帧取左右肩（landmark 11/12，可见性阈值 0.30）中点与宽度。`HeadControlEngine` 运动分解：
  * 有肩时：平移分量 = 肩中点位移（肩与鼻一起动 = 身体平移），旋转分量 = 鼻尖 − 肩中点的相对位移（肩不动而鼻动 = 转头/抬头）；
  * 无肩但有眼中点时：平移 = 鼻尖位移，旋转 = 鼻尖 − 眼中点；极旧版本无肩时用鼻尖本身；
  * 有效位移 = 平移 + `head_rotation_gain_x/y` × 旋转（默认 1.5，GUI 可调 -5..5，配置允许 -8..8，负值反向）；平移、旋转各自做 1-Euro 滤波；参考源切换（肩丢失/恢复）时重置基线避免跳变。
  * 配置：`pose_model_path`、`head_use_shoulders`（默认 true）、`head_pose_interval`（默认 3）、`head_rotation_gain_x/y`。
- **GUI 布局修正**：eVIacam 页控件增多后底部按钮和状态行被挤出窗口；手势页与 eVIacam 页改为先 `pack(side="bottom")` 预留操作按钮/状态行/运行时选项，再放可扩展的设置区；eVIacam 页压缩了提示文字，VM 截图确认三页内容与底部按钮全部可见。
- **测试**：主机与 VM 均 **152 项单测通过**（新增个人眼模型 10 项、遮挡几何/抑制、平移 vs 转头分解、旋转增益正负、无肩眼中点回退、pose 丢失、个人阈值、配置钳制与 CLI）。

### v0.5.2：三次双眼闭合回中、40×20 个人眼模型（含单眼闭合专项）、动态躯干参考点

- **三次双眼闭合回中（可选）**：`HeadControlEngine` 记录连续完成的双眼闭合事件（`both`），在 `head_recenter_window_s`（默认 2.5 s）滑动窗口内达到 `head_recenter_blinks`（默认 3，可调 2–6）次即触发回中：
  * 进入 `head_recenter_lock_s`（默认 **1.0 s**，GUI 可调 0.3–5 s，配置允许 0.2–10 s）的忽略期：**鼠标忽略头部动作、指针冻结**，让你可以把头回正；期间也抑制闭眼点击（避免回正时误点）；
  * 忽略期结束后以回正后的头位/参考点**重新设基线**，不会从头位差产生跳变；
  * 触发回中的那一次闭眼不再执行点击（前两次仍按映射执行）。v0.5.3 起：未启用右键功能时所有闭眼（含前两次）均为左键单击；若想前两次不点击，需勾选「启用右键功能」并把「双眼同时闭合」设为「无动作」（并可用单眼闭合作点击）；
  * 单眼闭合、握拳暂停、手遮眼、丢脸、F8 暂停都会打断连续计数；状态栏显示 `recenter (head ignored X.Xs)`，日志 `recenter_count` 累计次数。
  * 配置：`head_recenter_enabled`（默认 true）、`head_recenter_blinks`、`head_recenter_window_s`、`head_recenter_lock_s`。
- **24×12 是否够用 / 分辨率提升**：24×12 只有 288 像素，眼睑边缘与虹膜细节被压缩得较多，小眼睛/眼镜/眯眼时区分度不足。v0.5.2 升级为 **40×20（800 像素）+ CLAHE 对比度均衡**，并加入 **eyeBlink / eyeSquint / eyeWide 三项辅助分数**（每眼 803 维）。为控制小样本过拟合：训练时每个样本生成原始 + 上下左右 ±1 像素抖动共 5 份增强，配合标准化与 L2 正则（`l2=0.05`、700 轮梯度）；更高分辨率（如 64×32）在每人只有十几到几十个样本的线性模型上收益趋于饱和且更易过拟合，40×20 是当前折中，后续若样本多可再升。
- **单眼闭合专项训练**：校准采样由两类扩为四类——`open`（双眼睁）、`closed`（双眼闭）、`wink_left`（只闭左眼、右眼睁）、`wink_right`（只闭右眼、左眼睁）。训练左右眼分类器时**复用全部样本**：左眼分类器用 `open + wink_right` 作睁眼类、`closed + wink_left` 作闭眼类；右眼分类器用 `open + wink_left` 作睁眼类、`closed + wink_right` 作闭眼类。这样单眼闭/睁形态、双眼闭合与单眼闭合的交叉串扰都进入训练，且不增加额外采集负担。
  * **校准窗口新按键**（标题 `eye calibration - O=open C=closed L=winkL R=winkR T=train X=clear Q=quit`）：`O`/`1` 双眼睁开，`C`/`0` 双眼闭合（各 ≥3、建议 8+ 次），`L`/`2` 只闭左眼、`R`/`3` 只闭右眼（各 4–8 次，可选；建议略变距离/角度/光照），`T`/`S` 训练并保存 `eye_model.json`，`X`/Backspace 清空样本，`Q`/`Esc` 退出。窗口顶部实时显示四类样本数、eyeBlink/eyeSquint/eyeWide 分数与眼框；训练后打印各状态计数、左右眼训练样本数与训练集准确率。
  * 模型格式升级为 **version 2**（存 `width=40, height=20, feature_dim=803, state_counts`）。**旧 v0.5.1 的 24×12 / v1 模型不再加载**，启动时日志会提示 `personal eye model ... ignored (legacy: v1 24x12)` 并回退 blendshape；按上面按键重新采一轮即可。仓库根目录的旧 `eye_model.json` 已按你的要求删除。
- **前几秒动态选择躯干参考点（替代固定肩线）**：固定 Pose 肩点常落在画面最底部甚至视场之外，参考线一沉到底。v0.5.2 新增 `torso_ref.py`（v0.5.3 增加刚体一致性校验与离群点剔除，详见 v0.5.3 小节）：
  * **选点阶段**（启动后前 `head_ref_select_s` 秒，默认 2.0 s，GUI 可调 0.5–8 s）：根据人脸鼻尖/眼距估算下巴位置，结合 Pose 双肩宽度取「下巴以下、双肩跨度内」的躯干 ROI（肩在画面外时裁剪到画面）；每帧用 `goodFeaturesToTrack` 提取衣领/肩部/衣服花纹角点，并与上一帧候选做 LK 跟踪累积稳定命中数；**手部关键点及其扩展包围盒会被从 ROI 掩掉**，避免把手当成参考点。选点期间指针保持不动，预览窗显示候选点与 `selecting torso ref`。
  * **锁定与跟踪**：稳定且命中率高的候选按垂直三分带轮流挑选最多 14 点（避免纹理全挤在画面最底部，让参考中心更靠上、接近衣领/胸口），取中位位置为参考点；锁定后每帧用带前后向一致性检查的稀疏 LK 光流跟踪（丢失过多点时自动重新选点），取所有点位移的中位数作为归一化平移量。参考点与鼻尖一起移动=整体平移；参考点基本不动而鼻尖相对它移动=转头/抬头，乘 `head_rotation_gain_x/y` 附加增益。预览窗画绿色参考点与十字（`torso ref`），状态 `src=torso ref_pts=N`。
  * **重选/回退**：预览窗按 **`R`** 可随时重新选点；手遮挡/走出画面导致点数不足会自动重选。若在 `head_ref_select_s + 1.0 s` 宽限期内都选不出足够点（例如纯色衣服、镜头里只有脸部特写没有躯干），标记 failed 后回退到 **Pose 肩线**（Pose 不可用时才退眼中点/鼻尖），不会卡住不动。动态参考可随时关闭（`head_use_torso_ref=false`），此时直接使用 Pose 肩线参考。（v0.5.3 起：参考点运动离散/无多数一致也会被整体拒绝并回退到仅用 Pose 肩线；不再要求肩点在画面内。）
  * 配置：`head_use_torso_ref`（默认 true）、`head_ref_select_s`（默认 2.0）、`head_use_shoulders`（作后备/ROI 提示；关闭动态参考时作主参考）。
- **GUI（v0.5.2）**：eVIacam 页左列改为「参考点 / 头部移动与光标」+「回中（连续双眼闭合后把头回正）」两个区块：动态躯干参考复选框、参考点选择时长、Pose 肩线后备复选框、转头/抬头增益 X/Y、回中开关、忽略时长滑块、触发次数 Spinbox；右列闭眼区说明更新为 40×20/v2 与 O/C/L/R/X 按键；窗口高度与行距重新调整，VM 截图确认三页与底部按钮完整可见、主机 Tk 几何检查内容 bottom 835 < tab 841、按钮 y=852 < 窗口 957。
- **测试**：主机与 VM 均 **169 项单测通过**（v0.5.1 的 152 项 + 回中 5 项、眼模型 v2/单眼闭合 2 项、躯干参考 10 项：ROI 几何、选点与平移跟踪、纹理缺失/特写超时失败、手部排除、无脸等待、引擎选择期冻结、平移/旋转分解、回退、关闭动态参考 + 配置钳制）。

### v0.5.3：右键功能可选、措辞统一为闭/睁、模型文件夹按钮、参考点刚体一致性

- **右键功能可选（默认关闭）**：新增配置 `blink_right_click_enabled`（默认 **false**）与 GUI 复选框「启用右键功能（不选则所有闭眼只触发左键）」：
  * 未勾选时：无论双眼闭合、仅左眼闭合还是仅右眼闭合，`HeadControlEngine._map_blink` 一律映射为**左键单击**；GUI 中三个动作下拉框置灰并提示暂不生效；
  * 勾选后：才按 `blink_both_action / blink_left_action / blink_right_action` 的配置执行（默认左键/左键/右键）；切换时下拉框状态实时更新。
  * 这样在硬件/帧率不足以区分单眼睁闭时，不会再有误触发的右键。
- **措辞统一为“闭/睁”**：GUI、校准窗口、日志、状态、README 中所有旧称均改为明确的“闭眼 / 睁开 / 单眼闭合”；校准窗口标题与叠加文字改为 `O=open C=closed L=left-closed R=right-closed`，日志样本名改为 `LEFT-CLOSED / RIGHT-CLOSED`，预览图例改为 `closed>=...ms`、全左键模式显示 `all=left-click (right-click disabled)`；同时逐项核对了界面文字与实际行为（右键复选框↔下拉框开关↔强制左键；回中提示↔右键关闭时前两次仍为左键单击）。
- **打开模型所在文件夹按钮**：闭眼模型区新增「打开模型所在文件夹…」，调用系统文件管理器打开 `_eye_model_file().parent`（源码运行=仓库根，exe 运行=exe 同目录；目录不存在时自动创建），便于查看/备份 `eye_model.json`；状态栏显示打开的路径。
- **参考点刚体一致性（torso_ref.py）**：
  * 把锁定的多个躯干点视为刚体：每帧用带前后向校验 LK 跟踪，保存每点最近 8 帧轨迹；对每个点取窗口内最早位置到当前位置，用 **Kabsch/Procrustes 拟合 2D 刚体变换**（平移 + 旋转 θ），阈值内点残差 `max(3.5 px, 0.007×min(h,w))`；采用迭代修剪拟合（逐步剔除残差最大的点）找出最大一致内点集。
  * **离群点剔除**：若内点数达到 `max(3, ceil(0.5×当前点数))`，只保留内点继续跟踪，不随多数点移动的点（例如手、背景或从别处飘入的纹理）立即被排除，不再参与参考位移；`last_inlier_ratio/residual` 记录在摘要中。
  * **运动离散则整体放弃并回退仅用肩线**：若内点不足（少于 3 个或不足当前点数一半，例如三个区域朝不同方向动、衣物严重变形、拟合角速度超过 6 rad/s 的合理范围），判定参考点运动不统一/离散 → 整组参考点作废，追踪器进入 `failed`（`last_event=inconsistent`），**不再自动重选**，引擎回退到**仅用 Pose 肩线**（`head_use_shoulders=true` 且 Pose 可用；Pose 不可用时才退眼中点/鼻尖）；预览不再显示失效点，日志打印 `torso reference rejected: points do not share a consistent rigid motion; falling back to the Pose shoulder line`；按 `R` 可重新选点。
  * **平移 + 旋转角速度/半径统一（座椅摆动模型）**：从窗口内点集刚体拟合得到同一角速度 `ω = θ_window / Δt`（6 rad/s 上限、EMA 平滑 0.5），每帧把刚体速度场写成 `d(p) = T + dθ · perp(p)`（`dθ = ω·dt`，`perp(x,y)=(-y,x)`）。先由内点逐帧位移求瞬时平移项 `T`，再按同一 `ω` 与参考点到旋转中心的半径关系推进参考点：`d_ref = T + dθ · perp(ref)`。因此躯干绕座椅/靠背圆心摆动时，离圆心较远的点位移更大、较近的点位移更小（角速度一致、半径决定速度），模型统一处理而不是强行要求所有点位移相同；参考点与鼻尖的差仍提供转头/抬头分量。
  * 配置无新增开关；`head_use_torso_ref` / `head_ref_select_s` / `head_use_shoulders` 沿用。预览绿点只显示当前内点，`src=torso` 时参考点即按刚体推进；摘要新增 `torso_ref_omega / torso_ref_inliers / torso_ref_residual` 便于观察。
- **测试**：主机与 VM 均 **174 项单测通过**（v0.5.2 的 169 项 + 新增 5 项：右键功能默认关闭时三类闭眼全左键/开启后恢复映射；刚体拟合平移+旋转与离群点剔除；绕座椅圆心旋转的参考点跟踪（角速度与半径一致）；三区域运动离散整体拒绝并进入粘性 failed（按 R 重选恢复）；独立运动点被剔除且失败时回退仅用肩线（含肩出画仍用肩线、无 Pose 才退眼中点断言））。

**当前 GUI（v0.5.3）三大区**（顶部标签页；每个控制区自带保存/启动按钮，底部只保留全局状态栏）：

| 大区 | 内容 | 保存/启动按钮 |
|---|---|---|
| **手势控制** | 子页签「灵敏度与控制」「手势 → 鼠标动作」；相对/绝对/偏移速度、灵敏度、加速度、平滑、beta、四向速度、偏移增益/死区、滚轮与捏合/点击/拖拽参数；运行时选项：握拳冻结、启动即启用。 | `保存手势配置`、`保存并干跑测试`、`保存并启动手势控制`、`暂停/恢复(F8)`、`停止(F9)` |
| **eVIacam 头部控制** | 参考点/头部移动：**动态躯干参考点**开关（刚体一致性+离群剔除）、**参考点选择时长**、**Pose 肩线后备**、水平/垂直灵敏度、加速度、静止平滑、beta、静止死区、转头/抬头增益 X/Y、人脸模型路径；**回中**：启用开关、**回中忽略头部时长**、**触发次数**；闭眼/单眼闭合点击：启用闭眼点击、**启用右键功能**、最短/最长闭合时长、闭合阈值、双眼/左眼/右眼动作映射、小眼睛适配（优先个人模型）、个人模型阈值、**采集/训练个人闭眼模型…**、**打开模型所在文件夹…** 按钮与状态；握拳暂停：启用手势暂停、启动即启用。 | `保存 eVIacam 配置`、`保存并干跑测试`、`保存并启动头部控制`、`暂停/恢复(F8)`、`停止(F9)` |
| **全局设置** | 摄像头采集（编号/宽高/帧率/后端/像素格式/镜像）；预览窗与全局界面（显示预览、预览置顶、日志间隔、逻辑屏宽高、verbose）；识别模型与置信度（手部模型、检测/跟踪置信度）；热键说明。 | `保存全局设置`、`另存为…`、`恢复全部默认参数` |

> 每个页签的保存/启动按钮都会把当前全部设置写入同一个 `config.json`（配置不入库）。手势控制与头部控制互斥：启动一方自动停掉另一方。eVIacam 页的「最短闭合时长」默认 200 ms，可直接用右侧 Spinbox 输入或点箭头调整；全部滑块仍支持方向键微调。

### 单文件 exe（v0.5.3）

- 已构建：`release\hands_control.exe`（v0.5.3：150,055,568 字节 ≈ 143 MiB，SHA-256 `BF4D7B5400419685A197E9F6F71BC67B2AC6C579FFF897FD8345374752FF81B8`；`release/` 已 gitignore，不入库）。启动头部/手势控制时 GUI 会用同一个 exe 加命令行参数（`--head` 或默认手势）启动子进程，并在 exe 同目录写 `config.json`、`hands_control-run.log`、`hands_control-head-run.log`。
- **主机上请用 `run_exe.cmd` 启动**：DSH 工作区目录带 Low 完整性标签，直接双击 `release\hands_control.exe` 会因 PyInstaller 无法在普通 `%TEMP%` 创建 `_MEI` 解压目录而弹 `Error: Could not create temporary directory!`。`run_exe.cmd` 会先把 exe 复制到 `%LOCALAPPDATA%\hands_control\app\hands_control.exe`（Medium 完整性，工作区外）再启动；配置与日志就在该目录。也可手动把 `release\hands_control.exe` 复制到任意普通文件夹后双击。
- 重新构建（需 Python 3.12 环境已装 requirements 与 PyInstaller）：`python tools/build_exe.py`，输出 `release\hands_control.exe`。入口是 `tools/app_entry.py`（无参数/`--gui` → GUI，其余参数 → CLI）；打包内容包含 `models/hand_landmarker.task`、`models/face_landmarker.task`、`models/pose_landmarker_lite.task`、`tools/bin/winrt_camera.exe`、`config.example.json`、mediapipe/OpenCV/matplotlib 等依赖。个人眼模型 `eye_model.json` 不打进 exe，由校准窗口在 exe 同目录生成。
- exe 是未签名文件；若从网络/Wiki 下载经浏览器触发 Mark-of-the-Web，Windows SmartScreen 可能提示「已保护你的电脑」，点「更多信息 → 仍要运行」即可；本地构建/拷贝（无 MOTW）不会弹。需要给公众分发并消除提示，需要购买公信 CA 的代码签名证书（OV/EV 或云签名）并积累信誉；自签名证书（像之前 `drop` 的 `CN=LMKdsh`）只在本机导入根证书后有效，对别人无效、也不能消除 SmartScreen。

## 三、快速开始

前置：Windows 10/11 x64，Python 3.12+（在 **3.12.10** 虚拟机和 **3.15.3** 主机上实测），一个能出 640×480@30 的摄像头。

```powershell
# 在仓库根目录：把依赖装进主机唯一的 Python 环境
setup_runtime.cmd
# 或者手动：
python -m pip install -r requirements.txt
# 模型 models/hand_landmarker.task、models/face_landmarker.task、models/pose_landmarker_lite.task 已随仓库提供，删了才需要：
# python tools\download_model.py --model hand   /   --model face   /   --model pose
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

> **v0.4.x 历史 GUI 说明（已由 v0.5.0 三大区取代，仅保留作旧配置/旧功能对照）**：v0.4.x 的第四页签「头部控制（eViacam）」是调用外部 `eViacam.exe` 的接入；v0.5.0 已替换为上文的内置 eVIacam 增强头部控制，不再需要 `eViacam.exe` 或 `eviacam-profile.ini`。以下旧页签表格仅描述 v0.4.x 行为。

| 页签 | 内容 |
|---|---|
| **控制与灵敏度** | 指针**相对 / 绝对 / 偏移速度**三种模式；灵敏度、加速度、静止平滑 `min_cutoff`、快速跟手 `beta`、四向移动速度、**偏移速度增益 `velocity_gain`、偏移死区范围 `velocity_deadzone`**；滚轮速度与自然方向、捏合按下/松开阈值、快速点击阈值 `pinch_fast_on`、左键点击/拖拽分离开关、拖拽启动按住时间/位移、捏合确认帧数、滚轮连续间隔；镜像、握拳冻结、启动即启用、实时预览、**预览窗固定在最上层（置顶）**、仅试运行等开关。**每个滑块右侧带可编辑数字框**：点击滑块后 ↑/→ 增加、↓/← 减少（Shift 为 5 倍步长），也可直接在数字框输入数值后按回车或移出焦点生效 |
| **手势 → 鼠标动作** | 表格列出当前映射；选中一行可载入下方编辑，或直接点「添加为新映射」/「更新选中」/「删除选中」/「恢复默认映射」。下拉框提供 10 种手势与 10 种鼠标动作（见下） |
| **摄像头与高级** | 摄像头编号/分辨率/帧率/后端（dshow / msmf / auto / winrt）/像素格式、模型路径浏览、手部检测/跟踪置信度、绝对模式边缘留空、V 字进入滚轮确认帧数、状态日志间隔、逻辑屏宽高、verbose |
| **头部控制（eViacam）** | 设置/自动检测 `eViacam.exe` 路径；启动与停止 eViacam 头部控制；X/Y 轴速度、加速度等级、平滑度、停留点击时间；摄像头协商模式（默认 `640x480@30`，可填 `auto`/`1280x720@30`/`1920x1080@60` 等）、采集后端（auto/dshow/msmf）、自适应追踪分辨率开关；显示 PID、日志文件与退出状态 |

**v0.3.1 滑块微调**：滑块获得焦点（鼠标点一下即可）后，方向键 ↑/→ 按步长增加、↓/← 减少，Shift+方向键一次 5 步；右侧数字框（Spinbox）可以直接键入精确数值，Tab/回车/鼠标点到别处时提交并自动限制在滑杆范围内（例如灵敏度 0.20–5.00、捏合阈值 0.15–0.60）。各滑杆步长：灵敏度 0.05、加速度/快速点击阈值/捏合阈值 0.01、平滑 0.02、滚轮速度 0.5、四向移动速度 10 px/s、拖拽位移 1 px。

**v0.4.0 偏移速度与头部控制**：

- 「控制与灵敏度」新增 `偏移速度增益`（0.20–8.00，步长 0.05）与 `偏移死区范围`（0.000–0.400，步长 0.005）滑块；使用方法见上文「偏移速度模式」。
- 「头部控制（eViacam）」页签把 [eViacam](https://github.com/LMKcn/eviacam/releases/tag/v2.1.4-win64-1080p60-r2) 作为独立后端接入：点 `启动头部控制（eViacam）` 后，GUI 会
  1. 按顺序寻找 exe：环境变量 `HANDS_CONTROL_EVIACAM` → 本页填写的路径 → 仓库 `eviacam\eViacam.exe` → 仓库 `dist\eViacam\eViacam.exe` 或 `dist\*eViacam*\...\eViacam.exe` → `%LOCALAPPDATA%\hands_control\eviacam\eViacam.exe`（暂存）→ `%LOCALAPPDATA%\Programs\eViacam\eViacam.exe` → `%ProgramFiles%\eViacam\eViacam.exe`。没找到时给出下载地址；点「浏览…」可手动选，点「自动检测」清空手填路径重新查找。
  2. 把当前页签的 X/Y 速度、加速度、平滑度、停留点击时间写入项目根目录的独立配置 `eviacam-profile.ini`，以 `eViacam.exe -c eviacam-profile.ini` 启动（**不改注册表**，也不动你原有 eViacam 配置），配置中 `enabledAtStartup=1`、`runWizardAtStartup=0`，所以启动后自动开始头部跟踪；关闭点击音 `beepOnClick=0`。
  3. 通过环境变量把摄像头协商参数传给 eViacam：`EVIACAM_CAMERA_MODE`（默认 `640x480@30`，跳过约 1–2 分钟的多模式自动协商；填 `auto` 则不设置、由 eViacam 自动协商）、`EVIACAM_CAMERA_BACKEND`、`EVIACAM_CAMERA_ADAPTIVE=on/off`。
  4. 任务栏出现 Enable Viacam 窗口（小预览 320×240 + 顶部点击栏），状态区显示 PID；`停止头部控制` 会强制结束该 eViacam 进程并释放摄像头（eViacam 自己的关闭流程会弹确认框，所以这里不点它的关闭按钮）。高级项（点击栏类型、热键、跟踪框等）可在 eViacam 窗口的「配置」菜单调整；下次从本 GUI 启动时速度/加速度/平滑度/停留时间以本页为准。
- **摄像头互斥**：手势控制与头部控制不能同时占用摄像头。启动头部控制会自动停掉正在运行的手势控制，启动手势控制也会自动停掉头部控制；反之停止后可立即启动另一个。
- 仓库不打包 eViacam 二进制（GPLv3 独立程序，约 113 MB）；请从 [Release r2](https://github.com/LMKcn/eviacam/releases/tag/v2.1.4-win64-1080p60-r2) 下载免安装 zip，把解压后的整个目录放到 `dist\eViacam\`（或任意位置后在页签里选 `eViacam.exe`）。安装版装到 `%LOCALAPPDATA%\Programs\eViacam` 也能自动检测。

**v0.4.1 修复与选项**：

- **eViacam 找不到摄像头（主机已复现并修复）**：主机上报错为 OpenCV `VIDEOIO(DSHOW): backend is generally available but can't be used to capture by index`。根因与 v0.2.1 的 WinRT helper 相同：DSH 工作区目录带 Low Mandatory Integrity Level，直接从 `dist\eViacam\` 启动的 eViacam 继承 Low 完整性，Windows 摄像头隐私策略拒绝其访问；手势控制的 Python 在 `%LOCALAPPDATA%\Python`（Medium）所以正常。现在 `eviacam.py` 的 `stage_runtime()` 在启动前把位于工作区内的 eViacam 运行目录复制到 `%LOCALAPPDATA%\hands_control\eviacam\`（由 Medium 完整性的 GUI/Python 创建，带 `.hands_control_stage.json` 缓存标记，源 exe 大小/mtime 改变才重新复制），再从暂存目录启动；安装在 `%LOCALAPPDATA%\Programs\eViacam` 或 Program Files 的副本在工作区外，直接原样使用。启动状态栏显示实际运行的 exe 路径。若你在 `config.json` 里把 `eviacam_camera_mode` 改成了 `auto`，自动协商在此摄像头上要约 1–2 分钟；建议用默认 `640x480@30`（约 8–10 秒就绪）。
- **预览窗固定在最上层**：GUI「运行时选项」新增复选框「预览窗固定在最上层（置顶）」，对应配置 `preview_always_on_top`（默认 `false`）与命令行 `--preview-on-top`。开启后控制进程用 Win32 `SetWindowPos(HWND_TOPMOST)` 把 OpenCV 预览窗钉在其他窗口上方（非 Windows 回退 `cv2.WND_PROP_TOPMOST`），日志打印 `preview window pinned always-on-top`。
- **3D 抗旋转防误判**：见上文「v0.4.1：3D 距离测量与转腕防误判」。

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
python -m hands_control --mode velocity           # 偏移速度模式：握拳再张开定原点，手的偏移=指针速度
python -m hands_control --mode velocity --velocity-gain 2.5 --velocity-deadzone 0.08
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
| `mode` | `relative` | `relative` 触控板式相对移动；`absolute` 指向屏幕哪里就到哪里；`velocity` 偏移速度模式（握拳→张开定原点，手的偏移坐标=速度；手离画面/暂停删除原点） |
| `velocity_gain` | `2.0` | 偏移速度模式的增益：归一化偏移 1.0（整幅画面）对应该轴的每秒屏宽数（屏/秒），范围 0.05–20；GUI 滑杆 0.20–8.00 |
| `velocity_deadzone` | `0.06` | 偏移速度模式的死区范围：以画面宽/高比例计、每轴独立；偏移在死区内该轴速度为 0，超出部分减去死区后线性映射速度。范围 0–0.45（GUI 滑杆 0–0.40） |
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
| `preview_always_on_top` | `false` | 预览窗置顶（始终显示在最上层）；GUI 复选框或 `--preview-on-top` 开启 |

**v0.4.x 外部 eViacam 兼容字段（v0.5.0 GUI 不再使用，仅为旧 config.json 兼容保留）**：

| 字段 | 默认 | 说明 |
|---|---|---|
| `eviacam_path` | `""` | `eViacam.exe` 路径；空=按上文顺序自动检测 |
| `eviacam_x_speed` / `eviacam_y_speed` | `10` / `10` | 头部左右/上下移动的指针速度（eViacam `xSpeed`/`ySpeed`，0–30） |
| `eviacam_acceleration` | `2` | eViacam 加速度等级 0–5 |
| `eviacam_smoothness` | `2` | eViacam 平滑度 0–8（越大越稳） |
| `eviacam_dwell_s` | `1.0` | 停留点击时间（秒，0.2–5.0；写入 eViacam `dwellTime` 以 0.1 秒为单位） |
| `eviacam_camera_mode` | `640x480@30` | 传给 eViacam 的 `EVIACAM_CAMERA_MODE`；`auto` 或空=不设置、让 eViacam 自动协商 1080p60→…→640x480@30（较慢） |
| `eviacam_camera_backend` | `auto` | `EVIACAM_CAMERA_BACKEND`：auto/dshow/msmf |
| `eviacam_adaptive` | `true` | `EVIACAM_CAMERA_ADAPTIVE`：处理过载时逐级降低追踪分辨率（`false`=始终原生分辨率） |

**v0.5.0 / v0.5.1 / v0.5.2 内置 eVIacam 增强头部控制字段**（GUI「eVIacam 头部控制」页读写；均缺失时用默认值）：

| 字段 | 默认 | 说明 |
|---|---|---|
| `face_model_path` | `models/face_landmarker.task` | MediaPipe Face Landmarker 模型路径 |
| `head_gain_x` / `head_gain_y` | `2.5` / `2.5` | 头动灵敏度：每 1 画面宽/高的鼻尖位移对应多少屏宽/屏高指针位移（0.1–20） |
| `head_acceleration` | `0.4` | 头动快速时的额外增益（0–3） |
| `head_min_cutoff` / `head_beta` | `1.0` / `0.5` | 鼻尖 1-Euro 滤波：越大越跟手，越小越稳；beta 越大快速移动延迟越小 |
| `head_deadzone` | `0.002` | 每帧归一化位移死区（0–0.05），滤掉微抖 |
| `blink_enabled` | `true` | 启用闭眼/单眼闭合点击 |
| `blink_min_ms` / `blink_max_ms` | `200` / `1500` | 单次闭合时长下限（默认 200ms，可调 30–2000）/上限（0=不限） |
| `blink_threshold` | `0.60` | `eyeBlinkLeft/Right` 判定闭眼的 blendshape 分数（0.20–0.98）；使用个人模型时改用 `eye_model_threshold` |
| `blink_right_click_enabled` | `false` | v0.5.3：右键功能开关。false 时无论双眼/左眼/右眼闭合都只触发 `left_click`，下面三个动作映射不生效；true 时才按映射执行 |
| `blink_both_action` / `blink_left_action` / `blink_right_action` | `left_click` / `left_click` / `right_click` | 仅在 `blink_right_click_enabled=true` 时生效：双眼同时闭合 / 仅左眼闭合 / 仅右眼闭合的动作：`none`、`left_click`、`right_click`、`double_click` |
| `head_hand_pause` | `true` | 启用握拳暂停（稳定握拳→暂停；稳定张开手掌→恢复，v0.5.1 起握拳本身即可暂停） |
| `head_hand_frames` / `head_hand_interval` | `2` / `3` | 手部姿势稳定确认帧数 / 每几帧运行一次手部模型 |
| `head_start_enabled` | `true` | 头部控制启动后立即启用（否则先暂停按 F8） |
| `pose_model_path` | `models/pose_landmarker_lite.task` | MediaPipe Pose Landmarker lite 模型路径（v0.5.1） |
| `head_use_shoulders` | `true` | 允许 Pose 双肩中点作后备/ROI 提示；动态躯干参考失败/被拒绝时回退到仅用 Pose 肩线（Pose 可用即用，不再限制肩必须在画面内）；关闭动态躯干参考时作主参考 |
| `head_use_torso_ref` | `true` | v0.5.2：前几秒动态选择躯干/衣领/衣服纹理参考点并用光流跟踪（主参考）；v0.5.3 起按刚体一致性校验（平移+旋转角速度/半径统一、剔除离群点、运动离散整组拒绝并回退仅用肩线） |
| `head_ref_select_s` | `2.0` | v0.5.2：参考点选择时长（秒，0.5–10，GUI 0.5–8）；期间指针不动；失败宽限 1 s 后回退 |
| `head_recenter_enabled` | `true` | v0.5.2：启用三次双眼闭合回中 |
| `head_recenter_blinks` | `3` | v0.5.2：触发回中的连续双眼闭合次数（2–6） |
| `head_recenter_window_s` | `2.5` | v0.5.2：计数窗口（秒，0.8–10）；超时/单眼闭合/握拳/遮挡打断计数 |
| `head_recenter_lock_s` | `1.0` | v0.5.2：回中时忽略头部时长（秒，0.2–10，GUI 0.3–5） |
| `head_pose_interval` | `3` | 每几帧运行一次姿态模型（1–10，v0.5.1） |
| `head_rotation_gain_x` / `head_rotation_gain_y` | `1.5` / `1.5` | 转头/抬头旋转分量附加增益（配置 -8..8，GUI -5..5，负值反向；v0.5.1） |
| `eye_model_enabled` | `true` | 若 `eye_model.json` 存在且为 v2（40×20）则优先使用个人闭眼模型（v0.5.1/0.5.2） |
| `eye_model_path` | `eye_model.json` | 个人眼模型文件（源码运行在仓库根，exe 运行在 exe 同目录；gitignore；v2 含 `state_counts`，旧 v1 不再加载） |
| `eye_model_threshold` | `0.50` | 个人模型闭眼概率阈值（0.1–0.9，v0.5.1） |

> 触发误拖/误点击：先把 `pinch_on` 调到 `0.26~0.28`、`pinch_fast_on` 调到 `0.18~0.20`，或把「拖拽启动按住时间」加大到 250–300 ms；若觉得点击不够灵敏，把 `pinch_fast_on` 调回 `0.22~0.24`。也可先 `--dry-run --verbose` 看日志动作。

### 识别链路、模型与帧率（v0.3.0 说明）

- **OpenCV 只做取流/预览**：`VideoCapture` 读摄像头、预览窗绘制骨架；**手部识别模型是 Google MediaPipe Tasks `HandLandmarker` 1.5.0**（`models/hand_landmarker.task`，float16/latest 官方模型）。手势语义（捏合/点击/拖拽/滚轮/冻结）、3D 比值、1-Euro 平滑与状态机都是本项目在 MediaPipe 关键点之上自行实现。
- **模型有没有更新**：截至 2026-12-31，PyPI 与 GitHub 的最新稳定版仍是 **MediaPipe 1.5.0（2026-12-18）**，本项目已在用；存在开发版 `mediapipe-nightly 1.5.1rc20261230`，但属于预发布，主要改框架/构建，官方没有发布更新的 Hand Landmarker 稳定模型，故不贸然升级。OpenCV 5.1 只负责采集，不提供手势模型。
- **为什么不盲目换模型**：MediaPipe Hand Landmarker 是官方维护、本地 CPU 可跑 30+ fps 的最轻量 21 点手部模型；更大的 RTMPose/YOLO-pose 手部模型精度或抗遮挡更强，但需额外的模型运行时/权重，延迟和部署成本上升，对 640×480 单手的触控板场景收益未证实。先用好现有模型未利用的 `hand_world_landmarks` + 状态机改进更划算。
- **帧率实测**：本机主机摄像头（Integrated Camera，OpenCV DSHOW/MJPG）实测：640×480@30→30.0 fps；640×480 请求 60→实际仍 30.0 fps；1280×720@30→29.9 fps；1280×720 请求 60→实际仍 30.0 fps；请求 1920×1080@30→设备给 1280×720@30。主机 MediaPipe 纯推理均值 12.30 ms、P95 14.02 ms（640×480 帧），说明**瓶颈在摄像头 30fps，而非推理**；把采集帧率调到 60 对这个摄像头无效。VM 真实摄像头 dry-run 29.99 fps。
- **视场角**：FOV 由镜头/传感器硬件决定，软件降分辨率、缩放或裁切都不能扩大视野；只能通过换更广角摄像头（或把摄像头放远/调整角度）改善。

## 四、实机验证记录（win11test 虚拟机 + 主机，2026-12-30 ～ 2027-01-01）

环境：Windows 11 x64 虚拟机（4 vCPU / 8 GB），主机 Integrated Camera 经 VMware USB 直通；VM 内安装 Python 3.12.10、MediaPipe 1.5.0、opencv-contrib-python 5.1.0.95、numpy 2.6.0。摄像头实际出图 640×480@30（MJPG，DirectShow）。

| 测试 | 结果 |
|---|---|
| 单元测试（几何/手势状态机/滤波/配置/鼠标 dry-run/自定义映射/3D world landmarks/tap-drag 状态机/WinRT 暂存） | **73 项全部通过**（主机 Python 3.15.3 与 win11test Python 3.12.10 均通过） |
| 离线模型单图检测（MediaPipe 官方示例图 `woman_hands.jpg`） | 检测到 `Left(0.94)`，五指伸直特征正确，推理约 29 ms（含首次） |
| 真实摄像头 + 预览窗，dry-run 运行 20 s | 600 帧，**29.99 fps**，推理均值 **10.39 ms**、P95 **13.52 ms**、最大 22.7 ms；预览渲染无报错 |
| 真实摄像头无预览，dry-run 运行 15 s | 452 帧 / 15.024 s，**30.08 fps**，推理均值 **10.43 ms**、P95 **12.65 ms**、最大 21.53 ms（启动约 7.5 s，不计入运行 FPS） |
| 真实摄像头前出现真人手部的一次运行（dry-run + F8 测试） | 361 帧中 27 帧检测到手（7.5%）；引擎实际输出 `left_down=1, move=4, left_up=1`；F8 按下日志依次出现 `PAUSED (F8)` → `RESUMED (F8)` → `PAUSED (F8)`，暂停期间无任何动作 |
| Windows 鼠标后端（VM 内真实注入） | 相对移动 `(+60.3,-25.7)` → 光标实际位移 `(+60,-25)`，反向恢复原位精确；`left_down` 按下状态被系统读到、`left_up` 后释放；右键按下/抬起完成 |
| 真实摄像头画面下的人脸自动检测（eViacam 测试旁证） | 2026-12-30 上游 Haar 级联在该 VM 画面上未命中、手部 MediaPipe 模型能正常检出；2027-01-01 复测 eViacam r2 启动后蓝框自动框住人脸、状态栏显示 `30 fps（好）`（见下方 v0.4.0 记录） |
| **v0.2 GUI 实测**（win11test，pythonw 启动 `--gui`） | 三页签、滑杆、表格、按钮正常显示；表格中「添加为新映射：只伸食指 → 鼠标上移」并点保存，`config.json` 中确实出现 `point -> move_up`；点「保存并干跑测试」成功启动子进程 30.1 fps，日志中真实手部循环出现 `fist (freeze)`、`drag / left down`、`scroll`、`move up`（自定义映射生效）、`idle`；点「停止 (F9)」后子进程优雅退出，`exit_code=0`、30.1 fps、实测动作 `move=215, left_down=12, left_up=12, right_click=28` |
| **v0.2.1 主机实测（历史：临时外部 venv）** | 默认 `dshow` 经 OpenCV 5.1 打开 Integrated Camera：280 帧 / 10.001 s，28.0 fps、exit 0；强制 `--backend winrt`：212 帧 / 8.024 s，26.42 fps、exit 0 |
| **v0.2.1 GUI 真人实测**（主机） | 从 `run_gui.cmd` 点「保存并启动控制」：日志持续 **29.8–29.9 fps**、手部检出约 82%，状态出现 `move`、`idle`、`right pinch`、`fist (freeze)`，动作日志出现 `move`、`right_click`、`left_down`、`left_up`、`scroll`；无返回码 1 |
| **v0.3.0 算法/VM 实测**（2026-12-31） | **73 项单测全过**（新增 3D world landmarks 的捏合/指伸/回退测试、单帧强捏合点击、弱捏合不点击、按住启动拖拽、移动启动拖拽、关闭 tap_drag 兼容）；win11test：离线单图 `world=True`，食指捏合比从 2D 0.47 变为 3D 0.56；真实摄像头 dry-run **29.99 fps**、推理均值 17.09 ms、exit 0；GUI 逻辑保存 `pinch_on/pinch_fast_on/drag_hold_s/drag_move_px/tap_drag` 通过；GUI 新布局在 VM 截图核对 |
| **v0.3.1 滑块键盘/数值输入实测**（win11test，Tk 8.6） | 鼠标按下滑块后 `focus_is_scale=True`；`<Up>/<Right>/<Down>/<Left>` 对灵敏度依次 2.00→2.05→2.10→2.05→2.00，`Shift+Up`→2.25；数字框输入 3.27 回车→3.27，输入 99 回车自动钳到上限 5.00，输入 0.01 失焦自动钳到下限 0.20；VM 截图确认每行滑块+带上下箭头的数字框显示完整、无裁切；主机/VM 73 项单测仍全过 |
| **v0.4.0 偏移速度模式实测**（win11test Python 3.12.10 / Tk 8.6） | 新增 26 项与速度模式/eViacam 集成有关的单测，主机与 VM 共 **99 项全过**。覆盖：仅张开不定原点；握拳→张开把当前掌心位置记为原点；偏移超出死区才产生速度且速度与（偏移−死区）成正比；死区按轴独立；镜像；再次握拳清原点并以新位置重设；手离开画面停止并删除原点，重新出现只张开不恢复、必须再握拳→张开；暂停/恢复清原点；点击/右键/滚轮等非握拳手势不删除原点；相对模式不受影响；配置钳制与 CLI。离线合成手部渲染 `_draw_preview` 确认预览画出原点十字、死区框和原点→掌心连线。GUI 脚本化实测：切换到 `velocity`、设 `velocity_gain=3.0`、`velocity_deadzone=0.1` 保存后 `config.json` 中为 `mode=velocity, velocity_gain=3.0, velocity_deadzone=0.1`；从 GUI 点「保存并干跑测试」真实摄像头运行 6 s：**180 帧 / 6.028 s、29.86 fps、exit_code=0**（该次测试时镜头前无人手，`hand_frames=0`，故只验证采集/推理/循环/配置路径，真实手势手感待 LMK 上手） |
| **v0.4.0 eViacam 头部控制接入实测**（win11test + 主机摄像头直通） | eViacam r2 位于 `C:\build\stage\eViacam\eViacam.exe`（此前构建产物，未改动源码）。GUI 第四页签截图核对；填入路径后状态显示「已配置」。点「启动头部控制（eViacam）」：GUI 写出 `eviacam-profile.ini`（`enabledAtStartup=1`、`runWizardAtStartup=0`、`xSpeed=10`、`ySpeed=10`、`acceleration=2`、`smoothness=2`、`dwellTime=10`、`beepOnClick=0`），启动 eViacam PID 4208；`%TEMP%\eviacam-camera.log` 显示 `selected: backend=DSHOW capture=640x480 (measured 29.5 fps) fourcc=MJPG`，随后每 2 秒 `[tracker] tracking 640x480 ... 30.0 frames/s [native]`；任务栏出现 Enable Viacam 窗口且顶部点击栏可见。点「停止头部控制」后进程消失、GUI 状态变为「头部控制已停止（eViacam 进程已结束，摄像头已释放）」，摄像头设备恢复可用。互斥测试：手势控制 dry-run 运行中（PID 8388）点「启动头部控制」，GUI 自动停掉手势子进程并启动 eViacam（PID 4428），停止头部控制后两者均退出、摄像头已释放。另直接以 `-c test-custom.ini` 测试：从启动到选中摄像头自动协商耗时约 104 s（经 1080p60/1080p30/720p60/720p30/640x480@60 均不达标），故集成默认用 `EVIACAM_CAMERA_MODE=640x480@30` 把启动缩短到约 8–10 s；`auto` 模式保留给需要高帧率的真机。VM 内用 `run_gui.cmd` 启动成功（自动选中 `C:\Python312\pythonw.exe`，绕开 WindowsApps 的 python 占位符）；`run_dry_run.cmd --print-config` 也通过 |
| **v0.3.0 主机摄像头/推理探测** | 640×480@30→30.0 fps；640×480 请求 60→仍 30.0 fps；1280×720@30→29.9 fps；1280×720 请求 60→仍 30.0 fps；请求 1920×1080→实际 1280×720@30；MediaPipe CPU 纯推理 avg 12.30 ms、P95 14.02 ms（40 帧） |
| **v0.2.2 合并到主机唯一 Python 3.15.3 后实测** | 依赖装入主机 `pythoncore-3.15-64`（`numpy` 2.5.5→2.6.0、`opencv-contrib-python` 5.1.0.95、`mediapipe` 1.5.0）；65 项单测全过；`python -m hands_control --dry-run --no-preview --duration 8`：235 帧 / 8.0 s、**29.37 fps**、exit 0；`run_dry_run.cmd` 4 s：120 帧、**29.98 fps**、exit 0；`run_gui.cmd` 启动进程为 `AppData\Local\Python\bin\pythonw.exe -m hands_control --gui`；专用 `%LOCALAPPDATA%\hands_control\venv` 与工作区旧 `.venv` 已删除 |

**v0.4.1 实测记录：**

| 测试 | 结果 |
|---|---|
| 单元测试（主机 + win11test） | **109 项全过**（v0.4.1 新增 10 项：eViacam 工作区暂存复制/缓存复用/已暂存直接返回/工作区外安装版不复制/自动检测暂存目录、3D 旋转不变性、3D/2D 捏合与伸指共识 6 项、预览窗置顶配置与 CLI 1 项；原 99 项全部保留） |
| eViacam 暂存启动实测（win11test） | 把 r2 运行目录复制到测试副本 `repo\dist\eViacam\` 后调用 `eviacam.launch(..., root=repo)`：实际启动路径 `C:\Users\dsh\AppData\Local\hands_control\eviacam\eviacam.exe`（暂存目录），PID 3528 存活 15 s；`%TEMP%\eviacam-camera.log` 显示 `trying DSHOW 640x480@30 MJPG` → `selected: backend=DSHOW capture=640x480 (measured 29.5 fps)` → `[tracker] tracking 640x480 ... [native]`；`stop_process` 后进程消失。暂存目录含 `.hands_control_stage.json` 缓存标记 |
| 预览窗置顶实测（win11test，Tk 8.6 / OpenCV 5.1） | `preview_always_on_top=true` + `--preview-on-top` 运行 10 s dry-run：`[hands_control] preview window pinned always-on-top`；用 `GetWindowLongW(hwnd, GWL_EXSTYLE)` 查预览窗 `WS_EX_TOPMOST`：窗口出现后 +0.05/0.3/1.0/2.0 s 均为 `True`（exstyle `0x108`）；运行 301 帧 / 10.015 s、30.06 fps、exit 0 |
| 3D 双视图与新相机链路（win11test） | 离线官方示例图 `sample1.jpg`：`world=True`、`pinch_index=0.56`、五指伸直判定正确；真实摄像头 dry-run 8 s：240 帧 / 8.003 s、**29.99 fps**、推理均值 15.31 ms、exit 0 |
| **主机 eViacam 暂存修复实测**（2027-01-01 20:08） | 修复前用户主机的 `eviacam-run.log` 共 15 行 `WARN ... VIDEOIO(DSHOW): backend is generally available but can't be used to capture by index`（Low 完整性被摄像头隐私拒绝）；修复后用主机 Medium Python 调用 `eviacam.launch(root=工作区)`：源 `dist\eViacam\eViacam.exe`，实际启动 `C:\Users\LMK\AppData\Local\hands_control\eviacam\eviacam.exe`（PID 11868）；`%TEMP%\eviacam-camera.log` 出现 `camera frame 640x480, nominal 29.8 fps, preview 320x240, adaptive tracking on`、`[tracker] tracking 640x480 ... avg 1.58 ms/frame, 30.5 frames/s [native]` 随后 30.0–30.3 fps；进程存活 17 s 后由测试停止。主机 `config.json` 的 `eviacam_camera_mode` 已从 `auto` 重置为快速启动的 `640x480@30`（旧配置备份 `work\config-before-v0.4.1.json`） |

**v0.5.0 实测记录：**

| 测试 | 结果 |
|---|---|
| 单元测试（主机 + win11test） | **138 项全过**（v0.4.1 的 109 项全部保留；v0.5.0 新增 29 项：闭眼检测（双眼/左右单眼/最短与最长闭合/阈值/滞回/串扰/重置）、握拳暂停状态机（独立握拳不暂停/张开→其他→握拳/丢手保持/禁用）、头部引擎（移动比例/镜像/死区/闭眼冻结与不跳变/动作映射/阈值与时长/禁用闭眼/暂停期间屏蔽移动与点击/丢手重置/F8）、`pose_from_hand`、头部配置钳制与 `--head`/`--face-model` CLI） |
| 主机真实摄像头头部控制 dry-run 10 s | 300 帧 / 10.007 s、**29.98 fps**、face 89.3%、face 推理均值 10.31 ms / P95 13.86 ms、手部每 3 帧推理均值 13.89 ms；动作 `move=87, left_down=1, left_up=1, right_click=1`（测试期间自然闭眼/单眼触发了默认映射，说明真实 blendshape 链路通；是否为你想要的闭眼需按预览阈值微调）；exit 0 |
| win11test 真实摄像头（源码）头部控制 dry-run 8 s | 239 帧 / 8.010 s、**29.84 fps**、face 87.9%、face 推理均值 10.39 ms / P95 13.71 ms、手部 78/80 次检出（用户手在画面中），exit 0；另一次 10 s 运行 face 100%、手部 35–59%、出现左右眼分数 0.71/0.61 与 0.96/0.95 的闭眼帧 |
| win11test GUI 三大区截图核对 | v0.5.0 标题；「手势控制」含灵敏度/控制 + 手势→鼠标动作子页与专属保存/干跑/启动/暂停/停止；「eVIacam 头部控制」含头动滑块、人脸模型、闭眼阈值、最短/最长闭合时长（默认 200/1500 ms）、三个闭眼动作下拉框（默认左键单击/左键单击/右键单击）、握拳暂停复选框与专属按钮；「全局设置」含摄像头、镜像、预览、预览置顶、日志、模型与置信度、屏宽高与全局保存/另存/恢复默认。VM 内点击「保存并干跑测试」：子进程 29.7 fps，预览窗显示鼻尖十字、`L open 0.19 R open 0.18`、手部骨架（出现时）、状态 `head tracking`，无顶部点击栏；点停止后子进程退出、GUI 保留 |
| 单文件 exe 构建（win11test, Python 3.12.10, PyInstaller 6.22.3） | `python tools/build_exe.py` 约 84 s 构建出 `release\hands_control.exe`：**145,048,511 字节**，SHA-256 `BCAC763268511AFD2F8D3A3A8F473428395E030271B1B67E30EFC62A83DE88FA`；首次构建因排除 matplotlib 导致 `No module named 'matplotlib'`，改为随包收集后解决 |
| 单文件 exe CLI 模式实测（win11test） | `hands_control.exe --config C:\build\exe_test\config.json --head --dry-run --no-preview --duration 6 --log-interval 2`：exit 0，`[summary] frames=181 elapsed_s=6.044 loop_fps=29.95 face_frames=181 face_pct=100.0 ... infer_avg_ms=9.88 hand_infer_avg_ms=12.62 exit_code=0`；模型已随 exe 打包，无需源码目录 |
| 单文件 exe GUI 模式实测（win11test） | 双击/无参数启动出 0.5.0 三区控制台（配置/日志写在 exe 同目录）；点 eVIacam 页「保存并干跑测试」→ GUI 用同一 exe 启动 `--head --dry-run` 子进程 PID 9776（另还有 PyInstaller 引导父进程），预览正常，30.0 fps、face 88.6%，运行 24.85 s 中 `move=34, left_down=1, left_up=1`；点「停止(F9)」后子进程优雅退出（exit_code=0），GUI 保留；无控制台黑窗 |
| **主机单文件 exe 实测（2027-01-01）** | 直接运行工作区内 `release\hands_control.exe` 复现 `Error: Could not create temporary directory!`（Low 完整性进程无法在普通 `%TEMP%` 建 PyInstaller 解压目录）；按 `run_exe.cmd` 方式复制到 `%LOCALAPPDATA%\hands_control\app\hands_control.exe` 后：`--head --dry-run --no-preview --duration 6` exit 0，`frames=177 elapsed_s=6.033 loop_fps=29.34 face_infer_avg=10.25ms hand_infer_avg=13.06ms exit_code=0`（测试时镜头前无人，face=0%）；wall 19.8 s（含一次性解压/加载 + 2.5 s 相机启动 + 6 s 运行） |
| 代码签名与安全提示调查 | `drop` 项目用自签名证书 `CN=LMKdsh`（`sign_drop.ps1`，导入当前用户 Root）签名；`eViacam.exe` Authenticode `NotSigned`，且主机 `dist\eViacam\eViacam.exe` 与暂存副本只有 `:$DATA` 流、无 Zone.Identifier（MOTW）。因此「GitHub 下载的软件不弹/eviacam 不弹」不等于有安全证明：SmartScreen 主要看 MOTW 与下载信誉；自签名对别的电脑无效，只有公信 CA 的 OV/EV/云签名证书才能向公众证明发布者 |

**v0.5.1 实测记录（2027-01-01）：**

| 测试 | 结果 |
|---|---|
| 单元测试（主机 + win11test） | **152 项全过**（v0.5.0 的 138 项全部保留；v0.5.1 新增 14 项：个人眼模型特征/训练/保存加载/样本收集/眼框裁剪/引擎个人阈值；手遮眼几何与遮挡抑制；平移 vs 转头分解、旋转增益正负、无肩眼中点代理、pose 丢失重播；新配置钳制与 `--pose-model`/`--calibrate-eyes` CLI） |
| 主机真实摄像头（源码）握拳暂停 | `--head --dry-run --no-preview --duration 8 --verbose`：`[2.311s] hand pose=fist src=shoulders occluded=False` → `[2.320s] hand pause (paused=True)`，状态 `hand pause (fist); open palm to resume`，此后无新 `move`；238 帧 / 8.001 s、29.75 fps、face 100%、hand_infer 14.51 ms、pose_infer 13.37 ms、pose_hits=80 |
| 主机真实摄像头（源码）性能对比 | 默认 face+hand+pose（每 3 帧）29.75–29.8 fps（face ~9.6 ms、hand ~11.3 ms、pose ~13.7 ms，face 100%、src=shoulders）；关肩部 29.97 fps；某次偶发 13.3 fps 复测恢复正常（瞬时主机负载） |
| win11test 真实摄像头（源码） | 摄像头直通在重启 VM 后恢复；`--head --dry-run --duration 8 --verbose`：240 帧 / 8.022 s、**29.92 fps**、face 100%、pose_hits=80、src=shoulders；约 5.99 s 握拳 → `hand pause (paused=True)` 后 `move` 停在 41；exit 0 |
| 单文件 exe 构建（win11test, PyInstaller 6.22.3） | `python tools/build_exe.py` 约 102 s 出 `release\hands_control.exe`：**150,028,784 字节**，SHA-256 `B514DC9A6E30E18CD1F2E0B0904E6041DDEAD23949E2440FC80E8F96F99DB498`；包内含 hand/face/pose 三个模型 |
| 单文件 exe CLI 模式实测（win11test 真实摄像头） | `hands_control.exe --config config.json --head --dry-run --no-preview --duration 8`：exit 0，239 帧 / 8.009 s、29.84 fps、face 100%、pose_hits=80、src=shoulders，约 4 s 握拳后状态 `hand pause (fist)`、`move` 停在 25 |
| 单文件 exe 暂存副本实测（主机真实摄像头） | `%LOCALAPPDATA%\hands_control\app\hands_control.exe --head --dry-run --duration 8`：exit 0，240 帧 / 8.018 s、**29.93 fps**、face 100%、pose_hits=80、src=shoulders，握拳后 `hand pause`、`move` 停在 4 |
| 单文件 exe 眼睛校准窗口冒烟（主机） | `--calibrate-eyes --duration 4`：窗口正常创建并退出，exit 0；`[calibration-summary] samples_open=0 samples_closed=0 model_saved=False exit_code=0`（未模拟按键采样） |
| win11test GUI 截图核对 | 0.5.1 三页：手势控制/全局设置未回归；eVIacam 页新增肩部参考、旋转增益 X/Y、小眼睛适配、个人阈值、校准按钮与状态标签，压缩提示文字后底部「保存 eVIacam 配置 / 保存并干跑测试 / 保存并启动头部控制 / 暂停恢复 / 停止」与状态行全部可见无裁切 |

**v0.5.1 未验证 / 需 LMK 亲自验收：**
- **真实闭眼训练/使用**：校准窗口的按键采样与 `eye_model.json` 训练在真实摄像头前由我无法代替（单测已覆盖特征/训练/保存/加载/阈值），需要你在 GUI 点「采集/训练个人闭眼模型…」按 `O`/`C`/`T` 采一轮真实样本后，再看预览左上角的 `L/R open/CLOSED` 是否比通用分数更贴合。
- **转头/抬头真实手感**：肩部检测已真实跑通（pose_hits=80、src=shoulders、约 30 fps），但转头/抬头的方向、增益大小与平移分离是否顺手需要你在屏幕前试；方向反了可把对应 `head_rotation_gain_*` 调成负值，太灵敏就调小/调 0（只用平移）。
- **手遮眼抑制的真实触发**：逻辑与几何由单测覆盖，实际遮挡帧的体验需真人验证（用手遮住一只眼时预览不应显示该眼 CLOSED、指针应冻结）。
- VM 摄像头直通在本次中途曾失败（`Integrated Camera Unknown / CM_PROB_PHANTOM`），重启 VM 后恢复并完成上述真实摄像头实测；若以后 VM 再失去摄像头，真机验证可在主机做。

**未验证 / 边界（如实说明）：**

- 自动化运行期间无法由我摆出持续的标准手势，所以**逐手势的真实手感（点击误触率、拖拽顺手度、滚轮速度、灵敏度主观感受）需要 LMK 本人上手验收**；逻辑层（捏合/拖拽/右键/滚动/冻结/暂停/丢手松键，以及 v0.5.1 的遮眼抑制/肩部参考/个人眼模型、v0.5.2 的回中/眼模型 v2/动态躯干参考、v0.5.3 的右键可选/刚体一致性/离群与离散回退）由 174 项单元测试覆盖。v0.3.0 新默认阈值（`pinch_on=0.30`、`pinch_fast_on=0.22`、`pinch_commit_on=0.26`、`drag_hold_s=0.22`、`drag_move_px=18`）按 MediaPipe 样例与几何推算设定，未针对你的手型做标定；若仍偏松或偏紧可在 GUI 滑杆/数值框微调。
- **v0.4.1 3D 共识的实际手感未由真人摆姿势验证**：转动/侧对镜头时是否仍有极端误判需 LMK 实测；若捏合变难触发可略调高 `pinch_on`；若张开手仍被判握拳请把 `--dry-run --verbose` 日志或短视频表现反馈，我再针对性调 3D/2D 权重。
- **v0.4.0 偏移速度手感的实机验证同样需要 LMK 亲手做**：自动化只验证了逻辑与离线预览。`velocity_gain=2.0`、`velocity_deadzone=0.06` 是保守起点；若觉得慢/快或易抖，在 GUI 调这两个滑杆后重试。测试中镜头前无人手，因此未做“真人手在速度模式下实际移动鼠标”的端到端观察；逻辑层已由合成关键点单测覆盖。
- **eViacam 集成的边界**：本仓库只集成调用，不修改 eViacam 源码、不打包其二进制（GPLv3，113 MB 运行时）；首次使用需按上文下载 r2 zip 并解压到 `dist\eViacam\`。自动化已验证启动/自动启用/30fps 跟踪/强制停止/摄像头释放，但**头部控制的实际手感（X/Y 速度、加速度、平滑度、停留点击时间、点击栏）需 LMK 本人在真实摄像头前验收**；「停止头部控制」会强制终止 eViacam 进程（不弹它自带的退出确认框），eViacam 窗口内临时改的设置若未由本 GUI 重启不会被保留。`auto` 摄像头协商在测试链路上约 1–2 分钟，默认的 `640x480@30` 约 8–10 s。
- 未测试 1280×720/1080p 采集下的本程序延迟（VM 直通链路只稳定给 640×480@30；MediaPipe 内部输入尺寸固定，预计推理耗时变化不大，主要增加取流/缩放开销）。
- GUI 在 Windows 11 中文系统上实测（VM：Python 3.12.10、141% 缩放；主机：Python 3.15.3）；更高分辨率/深色主题/多显示器布局未逐一验证。GUI 中文界面未做英文翻译。主机 GUI 实际窗口由 LMK 本人上手验收。
- 仅适配单摄像头、单手、单个主显示器；多显示器/高 DPI 缩放/多手尚未支持。绝对模式使用主屏物理像素。
- 程序未签名；单文件 exe 已构建（v0.5.3 约 143 MiB），源码运行需要 Python 3.12+ 环境（已提供 `requirements.txt` 与模型文件，可离线运行）。

**v0.5.2 实测记录（2027-01-01 ～ 2027-01-02）：**

| 测试 | 结果 |
|---|---|
| 单元测试（主机 + win11test） | **169 项全过**（v0.5.1 的 152 项全部保留；新增 17 项：回中触发/忽略时长可调/禁用/窗口过期/单眼闭合与握拳打断；眼模型 40×20 分辨率/单眼闭合样本复用/旧 v1 拒绝；躯干参考 ROI 几何/衣服纹理选点与平移跟踪/纹理缺失与特写超时失败/手部包围盒排除/无脸等待/引擎选择期冻结/平移与旋转分解/失败回退/动态参考关闭；配置钳制更新） |
| VM 校准窗口真实相机按键路径（win11test，源码） | 通过 Win32 PostMessage 向 `eye calibration` 窗口发送 `O`×3、`C`×4、`L`×2、`R`×2、`T`：日志 `OPEN sample #1-3`、`CLOSED sample #1-4`、`WINK-LEFT sample #1-2`、`WINK-RIGHT sample #1-2`、`model v2 (40x20) saved: ... states={'open': 3, 'closed': 4, 'wink_left': 2, 'wink_right': 2}; left train open/closed=5/6; right=5/6; train_accuracy left=1.000 right=1.000`，四类样本按设计复用到双眼分类器；`Q` 干净退出。随后 `--head --dry-run` 日志 `personal eye model loaded: ... (v2 40x20; open/closed/winkL/winkR=3/4/2/2; left train open/closed=5/6)`、`eye_model=personal`、`thr=0.5`，29.87 fps。注：这些样本是同一表情下按键采集的路径测试，不代表模型真实识别精度 |
| VM 真实摄像头 exe（v0.5.2 构建，动态躯干参考成功） | `hands_control.exe --config config.json --head --dry-run --no-preview --duration 8`：exit 0，240 帧 / 8.019 s、**29.93 fps**、face 100%、`hand_frames=0`；约 2 s 时 `torso reference locked: 14 points around (0.531,0.944)`，状态 `src=torso ref_pts=14`（随后 14→12 点持续跟踪），`torso_infer_avg_ms=3.58`，`actions={'move': 34, 'left_down': 1, 'left_up': 1}`。（该次为加入垂直分散挑选前、大小 150,046,634 的构建；垂直分散挑选 `_pick_spread` 由合成场景单测覆盖） |
| VM 真实摄像头最终 exe（150,049,805） | `--head --dry-run --no-preview --duration 8`：exit 0，240 帧 / 8.017 s、**29.94 fps**、face 100%；该次测试期间手部在镜头前（hand 22–55%）遮住躯干，按设计 0 候选、超时回退且未卡住；GUI 启动标题 `hands_control 0.5.2 — 手势 + eVIacam 控制台`（配置/日志写 exe 同目录） |
| 主机真实相机探测（动态躯干参考开发过程） | ① 坐姿稍远时（`nose_y=0.633, eye_dist=0.142, shoulder_y=0.953, shoulder_width=0.556`）ROI 有效（像素 219,380..627,466），初版选点 14 个可稳定 LK 跟踪 ≥7 s；但检查保存帧发现初版会把放在脸前/胸口的手当作参考点 → 增加手部关键点圆 + 扩展包围盒排除；② 手遮住嘴和胸口时排除手后 ROI 内 0 候选，按预期超时 failed 并回退；③ 镜头特写（`nose_y≈1.0, eye_dist≈0.235, shoulder_y≈1.12`）躯干出画 → 约 3 s 后 failed，回退肩线（肩在画面内时）/眼中点/鼻尖，主机全程 30 fps |
| 主机最终 exe（暂存副本）真实相机 | `%LOCALAPPDATA%\hands_control\app\hands_control.exe --head --dry-run --no-preview --duration 8`：exit 0，240 帧 / 8.002 s、**29.99 fps**、face 100%、`torso_ref_points=0`（当次画面无可用躯干，按预期回退 `src=nose`→`shoulders`）、握拳暂停触发、`actions={'move': 9}`；wall 21.2 s（含一次性解压/模型加载）；exit 0 |
| GUI 截图与几何核对 | win11test 0.5.2 三页：手势控制、全局设置未回归；eVIacam 页含「参考点/头部移动与光标」+「回中（连续双眼闭合后把头回正）」两个区块（动态躯干参考、选择时长、Pose 肩线后备、增益 X/Y、回中开关/时长/次数）、闭眼区更新为 40×20 v2 与 O/C/L/R/X 按键；底部「保存 eVIacam 配置 / 保存并干跑测试 / 保存并启动头部控制 / 暂停恢复 / 停止」与状态行全部可见。主机 Tk 几何检查：head tab 高 841、内容底部 835、底部按钮 y=852、窗口高 957 |
| 单文件 exe 构建（win11test, PyInstaller 6.22.3） | `python tools/build_exe.py` 约 75.7 s（首次 103.8 s）→ `release\hands_control.exe`：**150,049,805 字节**，SHA-256 `09DAEB22FA1625DEAFFC7AFCBA6E89AF2895E925D8DBB6E924969AD4CCBB30C1`；已复制到主机 `release\` 与 `%LOCALAPPDATA%\hands_control\app\`；VM 已清理测试产物并软关机，主机摄像头归还 |

**v0.5.2 未验证 / 需 LMK 亲自验收：**

- **眼模型 v2 的真实精度**：VM 按键测试只验证了采集/训练/保存/加载路径（样本为同一表情）；请重新采集：双眼睁开 `O`、双眼闭合 `C` 各 8+ 次，只闭左眼 `L`、只闭右眼 `R` 各 4–8 次（略有距离/角度/光照变化），按 `T` 保存；重点看单眼闭合时另一只眼是否被误判为闭合、预览左上角 L/R 分数是否合理。旧 24×12 v1 模型已按你要求删除，新模型在 `%LOCALAPPDATA%\hands_control\app\eye_model.json`（exe）或仓库根（源码）。
- **回中真实手感**：连续三次双眼闭合的节奏是否会被自然闭眼误触发（窗口 2.5 s、次数 3 均可通过配置/界面调整；`head_recenter_blinks` 仅配置，GUI 是 Spinbox 同样可调）；忽略 1 s 是否够把头回正（GUI 可调 0.3–5 s）。若「双眼同时闭合」映射了左键单击，回中前两次仍会点击——不想这样就把该动作设为无动作、用单眼闭合触发点击。自动化无法代替真人做三次闭眼，逻辑由单测覆盖。
- **动态躯干参考点**：真实画面里需能看到衣领/肩/衣服纹理；VM 一次真实摄像头运行成功锁定 14 点并持续跟踪，但随后几次因手挡胸口/镜头太近按预期回退。实际使用中选中的点位置、转头/抬头的增益手感、画面中按 `R` 重选、纯色无纹理衣服导致选点失败时的回退体验，需要你亲自试并在预览窗（绿点/`torso ref` 十字）确认。若失败会回退到 Pose 肩线（仅肩在画面内）/眼中点，不会卡住。
- 自动化期间未模拟真人连续闭眼触发 recenter，也未用真实摄像头验证 v0.5.2 眼模型分类准确率（只验证了链路与合成数据单测）；两项需你上手确认。

**v0.5.3 实测记录（2027-01-02）：**

| 测试 | 结果 |
|---|---|
| 单元测试（主机 + win11test） | **174 项全过**（v0.5.2 的 169 项全部保留；新增 5 项：右键功能默认关闭时双眼/左眼/右眼闭合均输出左键且开启后恢复映射、默认值校验；刚体拟合平移+旋转与离群点剔除；绕座椅下方圆心的旋转场景中参考点随刚体旋转（角速度≈0.21 rad/s、位置误差<7 px、残差<3.5 px）；三区域朝不同方向运动时整组拒绝并进入粘性 failed（按 R 重选恢复）；独立运动点被剔除；失败回退仅用肩线） |
| 主机 Tk 几何与行为核对 | 默认 `blink_right_click_enabled=false`：三个动作下拉框状态均为 `disabled`；切换为 true 后均为 `readonly`，切回 false 恢复 `disabled`；点击「打开模型所在文件夹…」回调打开 `D:\deep seek workzone\hands_control` 并在状态栏显示路径；head tab 高 841、内容底部 835、按钮 y=852、窗口高 957，未溢出 |
| win11test GUI 截图核对（0.5.3） | 标题 `hands_control 0.5.3 — 手势 + eVIacam 控制台`；eVIacam 页：左列「参考点 / 头部移动与光标」（动态躯干参考、选择时长、Pose 肩线后备、增益 X/Y、刚体说明）+「回中（连续双眼闭合后把头回正）」；右列「闭眼点击 / 左右单眼闭合」含「启用闭眼点击」「启用右键功能（不选则所有闭眼只触发左键）」、动作下拉、闭眼模型按钮与「打开模型所在文件夹…」、闭眼阈值等；未勾选右键时三个下拉框置灰，点击勾选后变为可编辑；点击「打开模型所在文件夹…」实际打开资源管理器到 `C:\build\hands_control\repo`，状态栏显示路径；手势/全局页未回归；底部按钮全部可见，所有提示文字完整无遮挡 |
| 主机真实摄像头/最终 exe 冒烟（2027-01-02 00:5x） | 主机暂存 `%LOCALAPPDATA%\hands_control\app\hands_control.exe --head --dry-run --no-preview --duration 8`：exit 0，240 帧 / 8.017 s、**29.94 fps**；启动日志 `closed>=200ms thr=0.6, right_click=False`；测试时镜头前无人（face=0%），约 2 s 后躯干选点超时按设计输出 `torso reference selection failed; falling back to the Pose shoulder line ...`，后续 `src=nose`；摘要 `torso_ref_points=0 torso_ref_omega=0.0 ... exit_code=0`，wall 19.5 s。主机源码另一次 12 s 运行：开头无人导致选点失败、后段人出现后正常回退 `src=shoulders`（30.05 fps），未卡住；当时加载了仓库根新训练的 v2 眼模型（8/11/10/10，`eye_model=personal`） |
| 单文件 exe 构建（win11test, PyInstaller 6.22.3） | `python tools/build_exe.py` 约 102.4 s → `release\hands_control.exe`：**150,055,568 字节**，SHA-256 `BF4D7B5400419685A197E9F6F71BC67B2AC6C579FFF897FD8345374752FF81B8`；VM 中 exe 启动标题 `hands_control 0.5.3 — 手势 + eVIacam 控制台`；已复制到主机 `release\` 与 `%LOCALAPPDATA%\hands_control\app\`；VM 已清理并软关机，主机摄像头归还 |

**v0.5.3 未验证 / 需 LMK 亲自验收：**

- **真实衣物上的刚体一致性**：本轮 win11test 摄像头直通再次失败（`Integrated Camera Status Unknown / CM_PROB_PHANTOM`），主机测试时镜头前无人/仅部分入镜，动态参考没有在真实衣服上完成新的旋转/离群/离散场景验证；这些路径由合成场景单测覆盖（绕座椅下方圆心的旋转、三区域运动离散、独立运动点覆盖）。真实使用时请留意预览窗绿点数量与 `src`：若衣服褶皱/低帧率噪声导致频繁被判定离散而回退肩线，可把参考点选择时长调长重新选点，或关闭动态躯干参考、直接用 Pose 肩线。
- **硬件精度边界（据实说明）**：640×480@30 fps 下，每帧躯干旋转角很小，刚体模型依赖 8 帧窗口（约 0.27 s）累积角度并用 EMA 平滑；若摆动很轻微或衣物纹理很少，旋转估计噪声可能较大、离群剔除/离散判定可能比理想情况更保守（触发回退肩线）。这属于输入分辨率和帧率限制，不能保证对所有坐姿/衣物都达到理想效果；代码选择“宁可回退到稳定肩线，也不拿不可靠点带动指针”。单眼左右区分同样受硬件限制，因此本轮把右键设为可选并默认关闭（所有闭眼统一左键），不再依赖单眼区分来避免误触右键；如果以后个人模型足够准，再勾选「启用右键功能」即可恢复按眼映射。
- **右键功能开启后的映射**：勾选「启用右键功能」后才会恢复双眼/左眼/右眼三个动作下拉（默认左键/左键/右键）；未勾选时下拉置灰。若想用回中且不想要前两次点击，需在启用右键功能后把「双眼同时闭合」设为无动作（或接受未启用右键时回中前两次为左键单击）。
- 眼模型 v2 的新训练仍由你完成（本轮检测到你在仓库根训练了 v2 模型 睁 8 / 闭 11 / 左闭 10 / 右闭 10，加载正常，未改动）；真实单眼识别率、回中节奏等手感仍需你上手确认。

### v0.2.1 / v0.2.2 修复：主机上 GUI 启动返回码 1 / 摄像头打不开（现已合并为单一环境）

1. **直接原因**：主机原先只有 Python 3.15.3，没有安装项目依赖；GUI 的 `保存并干跑测试` / `保存并启动控制` 会用同一个 Python 启动控制子进程，于是立即报 `hands_control: error: No module named 'mediapipe'` 并返回 1。**v0.2.2 起已合并为单一主机环境**：依赖直接装在主机 Python 3.15.3 中，`setup_runtime.cmd` 只做 `pip install -r requirements.txt`，`run_*.cmd` 使用主机 `python` / `pythonw`，GUI 的 `_child_python()` 使用与 GUI 相同的 Python（自动选同级 `python.exe`）。启动失败时状态栏会显示日志最后一行错误（不再只有返回码）。
2. **第二个坑（本机特有）**：工作区目录带 **Low 强制完整性标签**，在目录里创建的 `.venv\Scripts\python.exe` 以及 `tools\bin\winrt_camera.exe` 都会以 Low 完整性运行，Windows 摄像头隐私策略会拒绝访问（OpenCV 报 `backend generally available but can't be used to capture by index`，WinRT 报 `0x80070005` / `C00DABE0`）。因此**不要在工作区里建 `.venv`**：主机唯一的 Python 装在 `%LOCALAPPDATA%\Python\pythoncore-3.15-64`（Medium 完整性）；WinRT helper 启动前也会被复制到 `%LOCALAPPDATA%\hands_control\bin\winrt_camera.exe` 再运行。
3. **采集兜底**：默认仍按 `dshow`/`msmf`/`auto` 用 OpenCV；若 OpenCV 打不开摄像头，Windows 上会自动尝试 `tools/bin/winrt_camera.exe`（WinRT MediaCapture + MediaFrameReader，C++/WinRT，约 191 KB，源码 `tools/winrt_camera.cpp`），也可在配置/GUI 后端显式选 `winrt`。无网络、无 Python 额外依赖。
4. **排查顺序**：看项目根目录 `hands_control-run.log`；`No module named ...` → 运行 `setup_runtime.cmd`；`cannot open camera` → 确认没有其他程序占用摄像头，或在 GUI「摄像头与高级」把后端切到 `winrt` / `auto`；仍不行把日志最后几行发我。

## 五、隐私与本地处理

- `hands_control` 代码中**没有任何网络请求**：摄像头帧只在进程内存中传给 MediaPipe / 光流跟踪；只有 21 个手部关键点坐标交给手势状态机；个人闭眼模型校准只保存标准化统计量、逻辑回归权重、样本计数与阈值到本地 `eye_model.json`，不保存原始图像；不写视频、不保存截图、不发遥测。
- 首次 `pip install` 与 `tools/download_model.py` 需要联网；仓库已包含 `models/hand_landmarker.task`（7,819,105 字节，SHA-256 `FBC2A30080C3C557093B5DDFC334698132EB341044CCEE322CCF8BCF3607CDE1`）、`models/face_landmarker.task`（3,758,596 字节）与 `models/pose_landmarker_lite.task`（5,777,746 字节，SHA-256 `59929E1D1EE95287735DDD833B19CF4AC46D29BC7AFDDBBF6753C459690D574A`），之后可断网运行。
- 模型来自 MediaPipe 官方模型库：`hand_landmarker`、`face_landmarker`、`pose_landmarker_lite`（`https://storage.googleapis.com/mediapipe-models/...`，float16/latest）。MediaPipe 是 Google 的开源库；本项目只调用其本地 Tasks API。

## 六、代码结构

```
hands_control/
  __main__.py / cli.py     命令行入口与参数
  config.py                Settings 数据类、JSON 加载与校验
  mappings.py              10 种手势、10 种鼠标动作的中文词表与 Mapping 数据类
  landmarks.py             21 点手部几何：掌心/指伸/捏合/归一化
  filters.py               1-Euro 自适应低通滤波器
  gestures.py              可配置映射的触控板手势状态机（纯逻辑，可单测）
  face_tracker.py          MediaPipe Face Landmarker 封装（鼻尖、eyeBlinkLeft/Right、eyeSquint/eyeWide、眼框中点/眼框/眼距）
  pose_tracker.py          MediaPipe Pose Landmarker lite 封装（双肩中点/宽度：躯干 ROI 提示与后备参考）
  torso_ref.py             v0.5.2/0.5.3 动态躯干参考：ROI 计算、纹理选点、手部排除、LK 前后向光流、Kabsch 刚体拟合（平移+旋转）、离群点剔除、离散失败回退、角速度/半径统一推进
  eye_model.py             个人睁/闭眼模型 v2：40×20 CLAHE 眼图 + 3 辅助特征、四状态样本（含单眼闭合）、±1px 增强训练、v1 拒绝
  head_engine.py           增强头部控制纯逻辑：平移+旋转分解、闭眼/单眼闭合检测、握拳暂停状态机、遮眼抑制
  eviacam.py               v0.4.x 外部 eViacam 启动模块（保留兼容/历史；v0.5.0 GUI 不再调用）
  mouse.py                 Windows 鼠标注入 + DryRun 记录器
  tracker.py               MediaPipe HandLandmarker 封装（本地推理）
  app.py                   采集循环、预览绘制、热键、统计
  gui.py                   Tkinter 控制台：三模式参数/灵敏度/映射编辑/手势与 eViacam 启动停止
  winrt_camera.py          WinRT helper 的子进程封装（OpenCV 采集失败时的备用摄像头通道）
models/hand_landmarker.task  MediaPipe 手部关键点模型
tools/download_model.py     模型下载与 SHA-256 校验
tools/winrt_camera.cpp      WinRT MediaCapture 采集 helper 源码（C++/WinRT）
tools/bin/winrt_camera.exe  预编译 helper（x64，约 191 KB；运行时复制到 %LOCALAPPDATA%\hands_control\bin）
tests/                      174 项单元测试 + 合成手部关键点生成器
config.example.json         全量默认配置
models/face_landmarker.task MediaPipe Face Landmarker 模型（3,758,596 B，SHA-256 64184E22…BC9FF）
models/pose_landmarker_lite.task MediaPipe Pose Landmarker lite 模型（5,777,746 B，SHA-256 59929E1D…D574A）
tools/app_entry.py          单文件 exe 入口（无参数/--gui → GUI，其余 → CLI）
tools/build_exe.py          PyInstaller 单文件构建脚本（输出 release\hands_control.exe）
release/hands_control.exe   已构建的单文件 exe（v0.5.3 150,055,568 字节 ≈ 143 MiB，已 gitignore，不入库）
eviacam-profile.ini / eviacam-run.log   v0.4.x 外部 eViacam 遗留文件（v0.5.0 不再生成；gitignore）
docs/RESEARCH.md            开源方案调研与取舍
setup_runtime.cmd           在主机唯一 Python 环境中安装/更新依赖
run_hands_control.cmd       启动真实控制
run_dry_run.cmd             启动安全 dry-run
run_gui.cmd                 启动图形控制台（Python 版）
run_exe.cmd                 启动单文件 exe（先暂存到 %LOCALAPPDATA%\hands_control\app，避开工作区 Low 完整性）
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

不依赖摄像头和 MediaPipe 的纯逻辑测试：几何提取、方向/镜像、左右键互斥与滞回、点击/拖拽/右键单次触发、V 字滚轮方向与冻结、握拳、丢手/暂停自动松键、绝对模式、1-Euro 滤波、配置校验、命令行与 DryRun 鼠标；v0.2 新增映射校验与 JSON 往返、四向移动方向/速度/灵敏度缩放、斜向组合、按住连续滚轮上下、自定义姿态触发点击/拖拽/右键、握拳覆盖冻结、禁用映射、自定义手势滚轮跟随、WinRT helper 暂存路径、单图/摄像头/命令测试共 65 项；v0.3 增至 73 项；v0.4 新增 26 项共 99 项；**v0.4.1 新增 10 项共 109 项**：eViacam 工作区 Low 完整性暂存（复制/缓存/已暂存/外部安装版/查找暂存目录）、3D 距离旋转不变性、3D/2D 捏合与伸指共识、预览窗置顶配置与 CLI。；**v0.5.0 新增 29 项共 138 项**：闭眼/单眼闭合检测与时长阈值、握拳暂停状态机、头部移动引擎、`pose_from_hand`、头部配置与 `--head` CLI；**v0.5.1 新增 14 项共 152 项**：个人眼模型特征/训练/保存加载/样本收集/眼框裁剪/个人阈值、手遮眼几何与抑制、平移 vs 转头分解、旋转增益正负、无肩眼中点代理、pose 丢失重播、新配置钳制与 CLI；**v0.5.2 新增 17 项共 169 项**：回中触发/时长可调/禁用/窗口/单眼闭合与握拳打断、眼模型 40×20 分辨率/单眼闭合复用/旧 v1 拒绝、躯干参考 ROI/选点/平移跟踪/无纹理与特写超时/手部排除/选点等待/引擎选择期冻结/平移旋转分解/失败回退/关闭动态参考/配置钳制；**v0.5.3 新增 5 项共 174 项**：右键功能默认关闭时三类闭眼全为左键/开启后按映射/默认关闭、刚体拟合平移旋转与离群点剔除、绕座椅圆心旋转的参考点跟踪、三区域运动离散整体拒绝并失效粘性、独立运动点被剔除、回退仅用肩线。

真实模型/摄像头自检：

```powershell
python -m hands_control --image path\to\hand.jpg   # 单图检测，返回码 0 = 检出手
python -m hands_control --dry-run --no-preview --duration 10 --log-interval 2
```

## 八、路线图

- **v0.2（已完成）**：Tkinter GUI 控制台、灵敏度滑杆、自定义手势→鼠标动作映射（左键/右键/滚轮/四向移动/跟随手掌）、配置保存与一键干跑/启动/停止。
- **v0.3（已完成）**：3D world landmarks 捏合/指伸判定、左键点击/拖拽分离、单帧强捏合快速通道、收紧默认阈值、GUI 新增快速点击/拖拽参数。
- **v0.4（已完成）**：偏移速度鼠标模式（握拳→张开定原点、偏移=速度、离画面/暂停删除原点、死区与增益可调）；GUI 第四页签整合 eViacam r2 头部控制（独立 INI、自动启用、启停、摄像头协商参数、X/Y 速度/加速度/平滑度/停留点击）。
- **v0.5（已完成）**：搁置手势；内置 eVIacam 增强头部控制（Face Landmarker 头动、闭眼/单眼闭合点击默认 ≥200ms、握拳暂停/张开恢复）；GUI 三大区重构；单文件 exe 构建（PyInstaller）。
- **v0.5.1（已完成）**：握拳暂停失效修复（帧间保持手部姿势、握拳即暂停）；手/拳遮挡眼睛抑制；个人睁/闭眼自训练模型（校准窗口 + `eye_model.json`）；肩部参考点与转头/抬头附加增益；eVIacam 页布局修正。
- **v0.5.2（已完成）**：三次双眼闭合回中（可调忽略时长）；个人眼模型 v2（40×20+CLAHE+eyeSquint/eyeWide+±1px 增强+左右单眼闭合专项复用）；前几秒动态选择躯干/衣领/衣服纹理参考点并用光流跟踪（手部排除、动态重选/重选键 R、失败回退肩线/眼中点）。
- **v0.5.3（已完成）**：右键功能可选（默认关闭→所有闭眼统一左键）；措辞统一为闭/睁并核对说明与功能；闭眼模型区打开所在文件夹按钮；参考点刚体一致性（平移+旋转角速度/半径统一）、离群点剔除、运动离散整组拒绝并回退仅用肩线。
- **v0.6**：手势参数自校准向导（引导捏合 3 秒自动算阈值）、托盘图标、横向滚动/缩放、映射方案切换；多显示器与 DPI 适配；每应用配置。
- **视线**：评估接入 EyeGestures 做「看向哪里 → 指针候选位置」，与手势点击/滚动组合；需先解决 GPL-3.0 许可边界与标定体验（见 `docs/RESEARCH.md`）。
- **更深的手势**：双手捏合缩放、OK 手势确认、自定义手势录制。

## 九、相关项目与致谢

- [google-ai-edge/mediapipe](https://github.com/google-ai-edge/mediapipe) — 手部 21 点关键点本地推理（Apache-2.0），本项目主力引擎。
- [LMKcn/eviacam](https://github.com/LMKcn/eviacam) — 本作者的 Enable Viacam Windows 社区构建：r2 支持摄像头原生分辨率人脸光流追踪与过载自适应降级；v0.4.0 起被 hands_control GUI 作为头部控制后端调用。
- [NativeSensors/EyeGestures](https://github.com/NativeSensors/EyeGestures) — 视线追踪候选（GPL-3.0，见调研文档，暂未接入）。
- 其余候选（AirCursor、gesturemouse、virtual-mouse 等）的对比见 `docs/RESEARCH.md`。

## 十、许可

本仓库代码采用 MIT License，见 `LICENSE`。第三方依赖及其许可证：

- MediaPipe / LiteRT：Apache-2.0
- OpenCV（opencv-contrib-python）：Apache-2.0
- NumPy：BSD-3-Clause
- `models/hand_landmarker.task`、`models/face_landmarker.task`、`models/pose_landmarker_lite.task`：MediaPipe 官方发布的模型文件（Apache-2.0）
- Enable Viacam（eViacam）为独立的 GNU GPL v3 程序，不包含在本仓库源码许可内，也不随仓库分发其二进制；v0.5.0 起 GUI 使用内置 Face Landmarker 头部控制，不再需要/调用外部 eViacam（v0.4.x 的 `eviacam.py` 仅作历史兼容保留）。
