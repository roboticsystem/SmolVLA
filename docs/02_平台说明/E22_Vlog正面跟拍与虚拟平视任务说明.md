# E22 · Vlog 正面跟拍与低机位电子平视任务说明（单机零新增硬件）

> 对应代码：`sim/vlog.py`（`VlogPerson` / `VlogEnv` / `VlogPolicy`）、
> `sim/vlog_perception.py`（多人检测 / 属性指令解析 / 外观+时空记忆 ReID）、
> `sim/vlog_view.py`（纯旋转单应虚拟相机 / 构图求解）。
> 预登记：`exp_plan.yaml` E22-Vlog-front / E23-Vlog-reid / E24-Vlog-view。
> 约束：**不新增、不更换、不改装任何硬件**；只做仿真 + `web_sim` 演示；不改真机交付包代码。

## 1. 为什么需要新任务

E11 的「视觉跟随」是**后随**：目标穿场景唯一红马甲，机器人用 `detect_person`
（红色块 + 底边接地测距）做 PID 反应式跟随，成功判据是「可见 + 在
0.9–2.6 m 距离带内」，`reactive` 82.5% 已接近 `oracle` 86.0%。论文题目是
**室内跟随摄像机器人**，实际拍摄需要的是：

- **D1 正面 Vlog 跟拍**：相机在人物**正前方**、对着脸倒退行走（拍 Vlog），
  人物拐角/停步掉头后机器人要重新绕到「人前」；这不是后随 PID 能自然做到的。
- **D2 多人场景语义—视觉选人**：用自然语言/属性指令（如「跟拍穿蓝色上衣、红色
  裤子的人」）在多人中锁定目标，并在遮挡/丢失后靠外观 + 时空记忆重识别（ReID）。
- **D3 低机位电子平视与构图纠正**：现有相机低位固定（仿真 `CAMERA_HEIGHT=0.35 m`，
  真机 `robot.yaml` 实测 `cam_h=0.08 m` 且下俯 7.6°），无云台；原始画面天然
  仰视、近距头顶被裁出上沿。零新增硬件下用**纯旋转单应虚拟相机 + 构图闭环**
  做「电子平视」再配合机器人主动退距/取位，得到正前方平视构图。

## 2. 任务与几何

### 2.1 正面跟拍几何

- 仿真相机：HFOV 64.5°，图像 160×120，`cam_h=0.35 m`，光轴水平。
- 目标站立身高 1.66–1.80 m；脸部中心取 `0.895·height`，头部带 0–17% 身高。
- 原始画面头部不裁切的几何下限：`r_top = H/2 − f·(H_person − cam_h)/d ≥ 0`，
  64.5° HFOV 下 1.70 m 人约需 `d ≥ 2.85 m`（更近时头顶必被裁，`<2.1 m` 时
  整个头部已离开画面）。因此正面工作带设为
  **`[2.85, 3.9] m`，期望 `want_dist = 3.25 m`**（不是 E11 的 0.9–2.6 m）。
- 正面判据：目标朝向 `heading` 与「目标→机器人」方向夹角
  `frontal_deg ≤ 60°`（`front_ok`）。`FrontTCR` = 同时满足
  **可见（含家具/干扰遮挡）+ front_ok + 距离在带内 + 原始画面头部四角完整**的
  步数占比。
- 目标行走速度 `0.10 m/s`（低于机器人 `v_max=0.35 m/s`），给 3.25 m 机位下
  绕到人前留出取位时间；步数预算 600 步（60 s）。

### 2.2 场景族

| 场景 | 布局 | 目标行为 | 干扰 |
|---|---|---|---|
| `front_walk` | 13×11 m 开阔室内（无家具，保证可复现的取位几何） | 绕场地中心 4.4×3.0 m 矩形环，起始在拐角前 ~1 m，目标先朝机器人、随后拐弯沿长边直行 | 无 |
| `front_turn` | 同上 | 朝机器人走 0.8 m 后**停步掉头 180°**（背面朝向机器人，原地保持） | 无 |
| `vlog_crowd` | 同上 | 同 `front_walk` | 2 名静态干扰：干扰 1 **同款上衣异下装且更靠近机器人**，干扰 2 **同款下装异上衣** |
| `vlog_occl` | 同上 | 同 `front_walk` | 2 名干扰，其中 1 名以 0.55 m/s 在机器人前方 1.7 m 处横穿视线（−0.7↔+0.7 m），制造临时遮挡/合并 |
| `vlog_narrow` | 2.2×13 m 窄走廊（0–1 个物体） | 目标沿长轴朝机器人慢走过来 | 无 |
| `vlog_light` | 13×11 m | 同 `front_walk` | 曝光 0.85 + 眩光 0.15 + 光度增强 0.25 |

目标外观由 6 色调色板（红/蓝/绿/黄/紫/青）上/下装组合 + 身高 + 肤色/头发结构构成；
指令模板为「跟拍穿{上装色}上衣、{下装色}裤子的人」，与 `parse_instruction` 对称。
合成外观**不做真实人脸身份认证**，不采集/存储生物特征；检测器只用图像观测。

### 2.3 低机位电子平视（虚拟相机）

- **视角问题**：相机高 0.35 m、光轴水平看 3.25 m 处 1.7 m 人脸，仰角
  `atan((0.895·1.7−0.35)/3.25) ≈ 19°`，原始画面是仰视且头部近上沿。
- **虚拟相机模型**（`sim/vlog_view.py`）：相机坐标系 x 右、y 上、z 前，
  `f=(W/2)/tan(HFOV/2)`、`cx=(W−1)/2`、`cy=H/2`。
  虚拟相机只相对原相机旋转（yaw 右正、pitch 上正、零滚转）+ 数字变焦：
  `R_cam = camera_axes(yaw, pitch)`，输出像素 `u,v` 的反向映射方向为
  `d_raw = dx·r_c + dy·u_c + f_c`，`dx=(u−cx)/f_v, dy=(cy−v)/f_v`，
  再投影回原始像素采样。纯旋转单应无深度依赖；`solve_view_for_target`
  用不动点迭代求使目标脸落到输出 `(0.50W, 0.38H)`（上三分之一居中）的
  yaw/pitch，并在尺度容差内略增 zoom 直到 `valid_area_frac≥0.93` 或到缩放上限。
- **指标**：
  - `pitch_before_deg`：原始光轴水平时目标脸仰角（仰视程度，物理机位不变）；
  - `pitch_after_deg`：虚拟相机光轴俯仰（电子补偿）；
  - `view_pitch_err_deg = |pitch_used − required_pitch|`（构图所需俯仰误差）；
  - `composition_pass_rate`：`raw_face_in ∧ front_ok ∧ in_front ∧
    face_center_err ≤ 0.14 ∧ face_scale_err ≤ 0.40 ∧ valid_area_frac ≥ 0.75`；
  - `raw_face_clip_rate` / `delivered_clip_rate`（可见步中头框被裁比例）；
  - `valid_area_frac`：虚拟输出粗网格落在原始 FOV 内的比例；
  - `usable_clip_rate`：连续 ≥5 s 满足构图+正面+带内的步数占比。
- **边界（必须如实写）**：虚拟平视是旋转/裁剪合成，**不改变物理低位机位**；
  依赖头部在原始 FOV 内，近距（<2.4 m）头部已出画无法恢复；为让虚拟画面上沿
  不超出原始 FOV 需要放大 zoom，带来分辨率损失与 `valid_area_frac` 折中；
  这些在 E24 中作为边界条件报告，不声称「已改变物理机位/真实云台」。

## 3. 感知、选人与 ReID（`sim/vlog_perception.py`）

- **多人检测**：HSV 阈值 + 调色板色相分类 → 皮肤/头发/上装/下装掩码 →
  头部连通域锚点 → 沿列向下扫衣物行得到上/下装主导色与身体框 →
  底边接地测距 `d = f·cam_h/(y_bot − horizon − 0.5)`（与 E1b/E11 同源）。
  正/侧/背面由**由衣物框推出的头部 ROI** 内肤色/头发比例 + 左右不对称度判别
  （颈部肤色带已排除，避免背面被误判正面）。近距（头顶出画）若常规检测为空，
  退化为衣物身体块检测（只给方位/距离/颜色，不给朝向）。
- **属性指令**：`parse_instruction` 解析 `{上装色}上衣`、`{下装色}裤子`，
  兼容「上蓝下黄」简写。
- **Tracker（外观 + 时空记忆 + 切换迟滞）**：世界坐标低通平滑 + 2.4 s 窗口
  线性回归估速（含速度死区防静止抖动）→ 贪心关联（位置门控 + 外观匹配）→
  目标保持/延迟切换（`lost_switch_s=2.0`，记忆保持 30 s）→ 输出选中目标的
  位置/速度/朝向（朝向优先用速度方向，低速时用正/背面线索，掉头后背面防抖
  更新）。消融臂：`vlog_color_only`（单帧仅上衣色）、`vlog_nearest`（忽略指令
  只选最近）。
- **已知边界**：160×120 下 1 px 测距量化约 ±0.1–0.3 m，靠低通+回归平滑；
  目标与遮挡者/干扰体素合并时会误锁（`vlog_occl` 阴性边界）；真机需换成轻量
  行人检测/ReID 模型，不在本次声称已完成。

## 4. 策略族与基线公平性

| 策略 | 取位 | 视角 | 选人 | 说明 |
|---|---|---|---|---|
| `vlog_rear` | 后随 PID | 原始 | 指令+记忆 | E11 反应式口径（同 Vlog 感知），不做人前取位/视角纠正 |
| `vlog_front` | 人前取位+倒退 | 原始 | 指令+记忆 | D1 单独效果 |
| `vlog_front_view` | 人前取位+倒退 | 电子平视 | 指令+记忆 | D1+D3 |
| `vlog_full` | 人前取位+倒退 | 电子平视 | 指令+记忆+切换迟滞 | D1+D2+D3（单人多场景与 front_view 行为等价，D2 在多人场景体现） |
| `vlog_color_only` | 人前取位+倒退 | 电子平视 | 单帧仅上衣色 | D2 消融 |
| `vlog_nearest` | 人前取位+倒退 | 电子平视 | 最近邻 | D2 消融 |
| `vlog_oracle` | 真值取位 | 真值脸部几何 | 真值 | 上界臂，单独标注 |

非 oracle 臂只消费 `obs["image"/"lidar"/"state"/"instruction"]`；真值仅用于
`VlogEnv.metrics()` 与 `vlog_oracle`。取位控制要点：
① 目标朝向 `p_front = target + want·[cos h, sin h]`（朝向来自速度/正背面线索）；
② 到达机位点附近（带迟滞）→ 转向对准目标并 PID 保持距离（面向目标倒退，
后方激光净空不足时限速+偏转）；
③ 视野丢失 → 冻结机位点/记忆目标绕行（避免过期速度外推），到点转向重新捕获；
④ 绕行中显式绕开目标本体（侧向过点），避免穿过目标近距丢头。

## 5. 可复现命令

```bash
# 几何自测
python -m sim.vlog_view
# 感知自测
python -m sim.vlog_perception
# 端到端自测（含确定性检查）
python -m sim.vlog --selftest
# 单策略/单场景冒烟
python -m sim.vlog --policies vlog_rear,vlog_front,vlog_full,vlog_oracle \
  --scenarios front_walk,front_turn,vlog_crowd --episodes 3 --workers 16
# 正式/冒烟评测脚本（并行）
python scripts/eval_vlog_front.py --episodes 3 --workers 16 \
  --out export/vlog_front_smoke.json --md export/vlog_front_smoke.md
python scripts/eval_vlog_reid.py --episodes 3 --workers 16 \
  --out export/vlog_reid_smoke.json --md export/vlog_reid_smoke.md
python scripts/eval_vlog_view.py --episodes 3 --workers 16 \
  --out export/vlog_view_smoke.json --md export/vlog_view_smoke.md
# 配对检验（同种子；正式扩样直接改 --episodes、--json）
python scripts/stats/vlog_pairs.py --json export/vlog_front_smoke.json \
  --pairs "vlog_full|vlog_rear,vlog_front_view|vlog_front" --metric FrontTCR
# E11 回归（默认渲染路径逐位不变）
python -m sim.follow --policies reactive --scenarios normal --episodes 2
```

> 结果产物落 `export/`（`.gitignore` 约定不入库）；正式扩样需要把
> `--episodes` 扩到 200（seed `5000+19·ep`，5 种子级复核另行登记），本机 16 进程
> 每 60 回合约 1 分钟；本次交付含 n=3 冒烟预实验与完整脚本。
