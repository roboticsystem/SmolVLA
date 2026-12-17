# E22–E24 · Vlog 正面跟拍 / 多人选人 / 电子平视 — 冒烟预实验汇总

> **口径声明（先读）**：本文件含两级证据——
> ① **冒烟预实验（n=3/格，seed = 5000 + 19·ep，max_steps=600，camera_augment=0.25）**
> 用于打通管线与验证方向；
> ② **中期扩样（n=50/格，同种子集前 50，20 进程并行；见 §6）**，用于得到更稳的
> 均值与配对检验（FrontTCR 回合级阈值 0.5 的精确 McNemar+bootstrap+Holm）。
> ③ **正式 200 回合/格（见 §7）**：2026-12-15 已按预登记完成（E22/E24：4 臂×4 场景×200
> =3200 回合；E23：5 臂×2 场景×200=2000 回合；seed=5000+19·ep，max_steps=600）。
> 因单人场景下 `vlog_full` 与 `vlog_front_view` 策略配置逐字段一致，正式跑只跑
> `vlog_full` 并做别名合并（E22 结果同时作为 E24 的 `vlog_front_view` 行）。
> `export/` 按仓库 `.gitignore` 约定不入库，本文件保留可复算命令与表格结果。

## 1. 复现命令与验证

```bash
python -m sim.vlog_view            # 几何自测：像素重投影 1.8e-14 px，构图求解 ≤0.094 px
python -m sim.vlog_perception      # 指令解析 + 台架检测自测
python -m sim.vlog --selftest      # 端到端冒烟 + 同种子确定性（相同 seed 结果逐位一致）
python scripts/eval_vlog_front.py --episodes 3 --workers 16 \
  --out export/vlog_front_smoke.json --md export/vlog_front_smoke.md
python scripts/eval_vlog_reid.py --episodes 3 --workers 16 \
  --out export/vlog_reid_smoke.json --md export/vlog_reid_smoke.md
python scripts/eval_vlog_view.py --episodes 3 --workers 16 \
  --out export/vlog_view_smoke.json --md export/vlog_view_smoke.md
python scripts/stats/vlog_pairs.py --json export/vlog_front_smoke.json \
  --pairs "vlog_full|vlog_rear,vlog_front_view|vlog_front" --metric FrontTCR \
  --out export/vlog_front_smoke_pairs.md
```

- **E11 回归**：改动前后 `python -m sim.follow --policies reactive --scenarios normal --episodes 2`
  输出 JSON 逐位一致（`a==b` 为 True），确认新渲染/感知默认路径未污染 E11。
- **单位测试**：`sim/vlog_view.py`：像素→方向→像素最大误差 1.8e-14 px；
  `solve_view_for_target` 100 个随机方向构图求解最大误差 0.094 px。
- **自测**：`VlogEnv` 首回合 `vlog_full front_walk` 40 步 FrontTCR=100%、构图 82.5%、
  同种子重复确定。

## 2. E22 正面跟拍冒烟（`export/vlog_front_smoke.md`，n=3）

| 场景 | 策略 | FrontTCR | front_rate | 构图 | 仰角纠偏° | valid | 碰撞 | vis | band |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| front_turn | vlog_rear | 0.133 | 0.133 | 0.000 | 13.61 | 1.000 | 0 | 1.000 | 1.000 |
| front_turn | vlog_front | 0.608 | 0.613 | 0.000 | 15.21 | 1.000 | 0 | 0.748 | 0.682 |
| front_turn | vlog_full | 0.608 | 0.613 | 0.393 | 1.55 | 0.740 | 0 | 0.748 | 0.682 |
| front_turn | vlog_oracle | 0.637 | 0.678 | 0.576 | 0.08 | 0.621 | 0 | 0.798 | 0.660 |
| front_walk | vlog_rear | 0.166 | 0.166 | 0.000 | 13.31 | 1.000 | 0 | 1.000 | 1.000 |
| front_walk | vlog_front | 0.429 | 0.495 | 0.000 | 15.86 | 1.000 | 0 | 0.551 | 0.483 |
| front_walk | vlog_full | 0.429 | 0.495 | 0.305 | 2.26 | 0.644 | 0 | 0.551 | 0.483 |
| front_walk | vlog_oracle | 0.639 | 0.684 | 0.420 | 0.02 | 0.587 | 0 | 0.684 | 0.692 |
| vlog_light | vlog_rear | 0.166 | 0.166 | 0.000 | 13.26 | 1.000 | 0 | 1.000 | 1.000 |
| vlog_light | vlog_full | 0.566 | 0.629 | 0.297 | 0.84 | 0.676 | 6 | 0.664 | 0.616 |
| vlog_narrow | vlog_rear | 0.633 | 0.633 | 0.000 | 13.59 | 1.000 | 0 | 1.000 | 1.000 |
| vlog_narrow | vlog_full | 0.633 | 0.633 | 0.354 | 5.08 | 0.741 | 0 | 0.938 | 0.698 |

**解读（含阴性/边界）**

1. **D1 正面取位有效**：`front_turn`（目标停步掉头 180°）`vlog_full` FrontTCR 0.608
   vs `vlog_rear` 0.133（+47.5 pp），接近 `oracle` 0.637；`front_walk` 0.429 vs 0.166
   （+26.3 pp）；`vlog_light` 0.566 vs 0.166（+40.0 pp）。
2. **直道窄走廊无 FrontTCR 增益（如实报告）**：`vlog_narrow` 三者均 0.633 —— 目标
   沿直道迎面走，后随 PID 恰好也在人前，D1 的差异只能体现在拐角/掉头与取位；
   构图指标仍有 0.354 vs 0（见 E24）。
3. **冒烟 n=3 不足以做显著性声称**：`vlog_pairs.py` 跑通配对格式；`front_turn/light`
   3/3 回合命中但精确 McNemar p=0.25（b=3,c=0），正式 200 回合再报 p 与 Holm。
4. `vlog_front` 与 `vlog_full` 在单人场景数值一致（D2 只在多人场景生效），
   `vlog_front` 构图恒为 0（未开启 D3）。

## 3. E23 多人语义—视觉选人/ReID 冒烟（`export/vlog_reid_smoke.md`，n=3）

| 场景 | 策略 | FrontTCR | 构图 | wrong_sel_rate | switches | 碰撞 | vis |
|---|---|---:|---:|---:|---:|---:|---:|
| vlog_crowd | vlog_color_only | 0.107 | 0.021 | **0.774** | 58.3 | 140 | 0.205 |
| vlog_crowd | vlog_nearest | 0.062 | 0.006 | **0.570** | 54.3 | 271 | 0.261 |
| vlog_crowd | vlog_rear | 0.166 | 0.000 | 0.000 | 0 | 0 | 0.894 |
| vlog_crowd | vlog_full | **0.291** | **0.179** | **0.004** | 0.3 | 1 | 0.419 |
| vlog_crowd | vlog_oracle | 0.639 | 0.420 | 0.000 | 0 | 0 | 0.681 |
| vlog_occl | vlog_color_only | 0.052 | 0.015 | 0.498 | 9.0 | 107 | 0.171 |
| vlog_occl | vlog_nearest | 0.040 | 0.009 | 0.531 | 52.7 | 154 | 0.246 |
| vlog_occl | vlog_rear | 0.070 | 0.000 | 0.063 | 1.0 | 0 | 0.546 |
| vlog_occl | vlog_full | 0.035 | 0.010 | **0.554** | 3.0 | 0 | 0.306 |
| vlog_occl | vlog_oracle | 0.565 | 0.370 | 0.000 | 0 | 0 | 0.604 |

**解读**

1. **D2 在 `vlog_crowd` 成立（方向明确）**：干扰 1 与目标同款上衣且摆得更近，
   单帧仅上衣色 `vlog_color_only` 被最近干扰者持续吸走（wrong 0.774、切换 58.3 次、
   碰撞 140）；仅最近人 `vlog_nearest` 更差（wrong 0.570、碰撞 271）；完整属性 +
   外观/时空记忆 + 切换迟滞 `vlog_full` 的 wrong 仅 0.004、切换 0.3 次、
   FrontTCR 0.291 高于 rear 0.166 与两条消融（0.107/0.062），但低于 oracle 0.639
   （感知/取位仍有差距，如实报告）。
2. **`vlog_occl` 是已知失败边界（阴性归档）**：移动遮挡者横穿视线时与目标在图像中
   粘连/合并，检测器给出的混合外观与偏移位置使 `vlog_full` wrong 0.554、
   FrontTCR 0.035（oracle 0.565 说明几何上可达，瓶颈在感知合并/ReID）；
   后续需外观实例分割/遮挡感知关联或换真机 ReID，不在本次声称已解决。
3. `vlog_rear` 的 wrong_sel 低是因为它不做前向取位、不靠近目标，在 crowd 里
   避让/丢失少——但它 FrontTCR/front_rate 只有 0.166；不能用它证明选人正确。

## 4. E24 低机位电子平视与构图纠正冒烟（`export/vlog_view_smoke.md`，n=3）

| 场景 | 策略 | FrontTCR | 构图 | view_pitch_err° | pitch_before→after° | valid | center_err | scale_err |
|---|---|---:|---:|---:|---|---:|---:|---:|
| front_turn | vlog_front（raw） | 0.608 | 0.000 | 15.21 | 21.78→0.00 | 1.000 | 1.261 | 1.683 |
| front_turn | vlog_front_view | 0.608 | **0.393** | **1.55** | 21.78→17.83 | 0.740 | 0.408 | 2.595 |
| front_walk | vlog_front（raw） | 0.429 | 0.000 | 15.86 | 22.83→0.00 | 1.000 | 2.030 | 1.765 |
| front_walk | vlog_front_view | 0.429 | **0.305** | **2.26** | 22.83→17.69 | 0.644 | 0.635 | 3.923 |
| vlog_light | vlog_front（raw） | 0.566 | 0.000 | 14.59 | 21.19→0.00 | 1.000 | 1.194 | 1.187 |
| vlog_light | vlog_front_view | 0.566 | **0.297** | **0.84** | 21.19→17.96 | 0.676 | 0.465 | 2.272 |
| vlog_narrow | vlog_front（raw） | 0.633 | 0.000 | 19.09 | 25.78→0.00 | 1.000 | 0.511 | 0.522 |
| vlog_narrow | vlog_front_view | 0.633 | **0.354** | **5.08** | 25.78→17.86 | 0.741 | 0.323 | 0.766 |
| vlog_narrow | vlog_oracle | 0.633 | 0.632 | 0.06 | — | 0.623 | — | — |

**解读与边界**

1. **D3 电子平视有效**：同一控制策略下，开启虚拟相机（`vlog_front_view`）使
   `composition_pass_rate` 从 0 提升到 0.297–0.393（oracle 0.420–0.632），
   `view_pitch_err` 从 13.3–19.1° 降到 0.84–5.08°，且 **FrontTCR 完全持平**
   （视角不改变取位/控制，符合预期）；构图通过率未到 1 的原因：
   `valid_area_frac`（原始 FOV 上方余量不足）与 `face_scale_err` 边界折中。
2. **物理边界**：`pitch_before` 约 21–26°（低位相机必须上仰看 3.25 m 处人脸）；
   `pitch_after` 约 17–18° 是虚拟相机电子俯仰；`valid_area_frac` 0.64–0.74 表示虚拟
   画面顶部约 26–36% 落在原始 FOV 外（黑边/无有效像素），且需要约 2× 数字变焦
   才能让脸部尺度与构图同时成立；`face_center_err`/`face_scale_err` 的均值含未通过
   步（丢失/近距/离群时置 1 与 1），故看逐帧分布比均值更有意义（通过步误差远低）。
   这属于**虚拟平视**，不是物理机位/云台改变。
3. **`vlog_front` raw 的 valid=1.000 并非更好**：它没有做虚拟俯仰补偿，
   构图通过率恒 0、仰角偏差约 15–19°；`vlog_oracle` 用真值脸部几何+完美感知
   得到最高构图（0.42–0.63），作为上界。

## 5. 结论与下一步（对应预登记）

- **本轮可声称**：零新增硬件下建立了正面 Vlog 跟拍任务、多人属性指令选人/ReID、
  低机位虚拟平视三项仿真能力与完整可复现评测链路；冒烟预实验显示 D1（0.43–0.61
  vs 0.13–0.17）、D2（crowd：wrong 0.004 vs 0.57–0.77）、D3（构图 0.30–0.39 vs 0，
  纠偏 0.8–5.1° vs 14.6–19.1°）方向一致；D1 在直道窄走廊无增益、D2 在遮挡合并场景
  失败为已归档边界/阴性结果。
- **不能声称**：任何真机结论、200 回合正式显著性或板载 FPS/P95；也未做真实人脸
  身份认证/生物特征存储。
- **下一步**：① 把 E22–E24 扩到 200 回合/格 + 5 种子复核 + Holm，补齐 `outcome`；
  ② 遮挡合并：引入部件级外观/遮挡感知关联，或换真机轻量行人检测/ReID 重测；
  ③ D3 视角边界：评估更广角采集/更高分辨率对 valid_area_frac 与分辨率代价的改善，
  以及真机 `robot.yaml` 相机俯仰 7.6° 的对应标定（仅列为下一阶段，本次不改真机包）；
  ④ 真机上板 Vlog 版：标定 `cam_h=0.08 m` 下的新工作距离带（预计需更远或调整安装
  角度——涉及硬件约束，另立决策，不得暗改 BOM）。


---

## 6. 中期扩样 n=50/格（`export/vlog_{front,reid}_exp50.*`）

> 2026-12-15 追加；20 进程并行；E22 为 4 臂 × 3 场景 × 50 = 600 回合（232 s），
> E23 为 5 臂 × 2 场景 × 50 = 500 回合（348 s）。`vlog_full` 与 `vlog_front_view`
> 在无多人场景下同一策略对象，数值逐位相同。

### 6.1 E22/E24 正面与电子平视（`vlog_front_exp50.md`，n=50）

| 场景 | 策略 | FrontTCR | front_rate | 构图 | 仰角纠偏° | valid | 碰撞 | vis | band |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| front_turn | vlog_rear | 0.126 | 0.126 | 0.000 | 14.31 | 1.000 | 45.1 | 1.000 | 1.000 |
| front_turn | vlog_front（raw） | 0.583 | 0.600 | 0.000 | 15.99 | 1.000 | 0.76 | 0.74 | 0.67 |
| front_turn | vlog_front_view（=full） | 0.583 | 0.600 | **0.231** | **1.81** | 0.740 | 0.76 | 0.74 | 0.67 |
| front_turn | vlog_oracle | 0.634 | 0.678 | 0.384 | 0.08 | 0.590 | 0 | 0.80 | 0.66 |
| front_walk | vlog_rear | 0.167 | 0.167 | 0.000 | 13.68 | 1.000 | 0 | 0.98 | 1.000 |
| front_walk | vlog_front（raw） | 0.415 | 0.510 | 0.000 | 16.05 | 1.000 | 4.12 | 0.56 | 0.50 |
| front_walk | vlog_front_view | 0.415 | 0.510 | **0.126** | **2.13** | 0.620 | 4.12 | 0.56 | 0.50 |
| front_walk | vlog_oracle | 0.644 | 0.691 | 0.237 | 0.02 | 0.558 | 0 | 0.69 | 0.69 |
| vlog_light | vlog_rear | 0.167 | 0.167 | 0.000 | 13.65 | 1.000 | 0 | 0.99 | 1.000 |
| vlog_light | vlog_front（raw） | 0.349 | 0.442 | 0.000 | 16.22 | 1.000 | 2.54 | 0.51 | 0.43 |
| vlog_light | vlog_front_view | 0.349 | 0.442 | **0.112** | **2.74** | 0.608 | 2.54 | 0.51 | 0.43 |
| vlog_light | vlog_oracle | 0.644 | 0.691 | 0.243 | 0.02 | 0.558 | 0 | 0.69 | 0.69 |

**配对检验（FrontTCR 回合阈值 0.5，配对 McNemar + bootstrap 4000，`export/vlog_front_exp50_pairs.md`）**

| 场景 | 比较 | n | Δ均值 | bootstrap 95% CI | b/c | p | p_holm |
|---|---|---:|---:|---|---:|---:|---:|
| front_turn | front_view vs rear | 50 | +0.454 | [+0.431, +0.468] | 49/0 | 3.55e-15 | 7.11e-15 |
| front_walk | front_view vs rear | 50 | +0.247 | [+0.191, +0.297] | 29/0 | 3.73e-09 | 7.45e-09 |
| vlog_light | front_view vs rear | 50 | +0.182 | [+0.126, +0.236] | 22/0 | 4.77e-07 | 9.54e-07 |

**D3 构图配对检验（composition_pass_rate 阈值 0.2，同种子 `front_view` vs `front`）**

| 场景 | n | Δ均值 | bootstrap 95% CI | b/c | p_holm |
|---|---:|---:|---|---:|---:|
| front_turn | 50 | +0.231 | [+0.160, +0.304] | 22/0 | 4.77e-07 |
| front_walk | 50 | +0.126 | [+0.082, +0.174] | 15/0 | 6.10e-05 |
| vlog_light | 50 | +0.112 | [+0.070, +0.156] | 11/0 | 9.77e-04 |

- 结论与冒烟一致且更稳：D1 正面取位在掉头/拐角/光照扰动下显著优于后随基线
  （+18.2~+45.4 pp，p_holm ≤ 1e-6），但与 oracle 仍有 4.1–29.5 pp 差距
  （感知/取位过渡损失、`vis_rate` 0.51–0.74）；`vlog_front` raw 的 `valid=1`
  只是未做虚拟补偿，构图恒 0、仰角偏差约 16°。
- D3 电子平视显著提升构图通过率（+0.112~+0.231，p_holm ≤ 1e-3）且 FrontTCR 逐位持平
  （视角不改变运动控制）；构图绝对通过率仅 0.11–0.23，受 `valid_area_frac` 0.61–0.74
  与缩放/尺度误差边界限制，不夸大为「接近 100% 平视」；`vlog_narrow` 与多人/遮挡
  场景该级扩样未跑，仍以 §3/§4 冒烟 n=3 为准。

### 6.2 E23 多人选人/ReID（`vlog_reid_exp50.md`，n=50）

| 场景 | 策略 | FrontTCR | 构图 | wrong_sel | switches | 碰撞 | vis |
|---|---|---:|---:|---:|---:|---:|---:|
| vlog_crowd | vlog_color_only | 0.100 | 0.020 | **0.730** | 40.6 | 51.6 | 0.27 |
| vlog_crowd | vlog_nearest | 0.100 | 0.010 | **0.630** | 90.2 | 103.3 | 0.36 |
| vlog_crowd | vlog_rear | 0.167 | 0.000 | 0.010 | 0.02 | 0 | 0.89 |
| vlog_crowd | vlog_full | **0.333** | **0.104** | **0.024** | **0.16** | 0.92 | 0.48 |
| vlog_crowd | vlog_oracle | 0.644 | 0.237 | 0.000 | 0 | 0 | 0.68 |
| vlog_occl | vlog_color_only | 0.044 | 0.008 | 0.455 | 13.0 | 94.6 | 0.23 |
| vlog_occl | vlog_nearest | 0.044 | 0.004 | 0.672 | 40.1 | 130.9 | 0.17 |
| vlog_occl | vlog_rear | 0.067 | 0.000 | 0.319 | 0.52 | 0 | 0.61 |
| vlog_occl | vlog_full | 0.078 | 0.017 | 0.281 | 1.70 | 4.60 | 0.27 |
| vlog_occl | vlog_oracle | 0.560 | 0.216 | 0.000 | 0 | 0 | 0.61 |

**配对检验（FrontTCR 阈值 0.5，`export/vlog_reid_exp50_pairs.md`）**

| 场景 | 比较 | n | Δ均值 | [CI] | b/c | p_holm |
|---|---|---:|---:|---|---:|---:|
| vlog_crowd | full vs color_only | 50 | +0.230 | [+0.171,+0.289] | 18/0 | 2.29e-05 |
| vlog_crowd | full vs nearest | 50 | +0.227 | [+0.167,+0.286] | 18/0 | 2.29e-05 |
| vlog_crowd | full vs rear | 50 | +0.160 | [+0.107,+0.213] | 18/0 | 2.29e-05 |
| vlog_occl | full vs color_only/nearest/rear | 50 | +0.033/+0.040/+0.006 | 跨0或微正 | 0/0 | 1（不显著） |

- D2 在 `vlog_crowd` 显著成立：完整属性+时空记忆把 wrong_sel 从 0.63–0.73 压到 0.024、
  切换从 40–90 次降到 0.16 次，FrontTCR +16~23 pp（均 p_holm=2.3e-5）；
  oracle 0.644 说明感知/取位与上界仍有差距。
- `vlog_occl` 仍为**阴性边界**：移动遮挡者与目标图像合并导致 full wrong_sel 0.281、
  FrontTCR 0.078，与 rear 无显著差异（McNemar 0/0）；不删除、不粉饰，归因到
  遮挡合并/实例关联缺失，需后续部件级外观或遮挡感知关联。vlog_narrow 与 5 种子级
  正式 200 回合复核仍待做。


---

## 7. 正式 200 回合/格结果（预登记主结果）

> 产物：`export/vlog_front.{json,md}`、`export/vlog_view.{json,md}`（alias）、
> `export/vlog_reid.{json,md}`、`export/vlog_front_pairs.md`、`export/vlog_view_pairs.md`、
> `export/vlog_reid_pairs.md`。E22/E24 3200 回合（20 进程，37m49s，逐格 checkpoint）；
> E23 2000 回合（10 进程并行期间系统负载高，49m35s）。
> 复算：`python scripts/stats/vlog_pairs.py --json export/vlog_front.json ...`
> （FrontTCR 回合阈值 0.5；composition 阈值 0.2；bootstrap 4000；Holm 族内）。

### 7.1 E22 正面跟拍（`vlog_front.json`，n=200/格）

| 场景 | 策略 | FrontTCR | front_rate | 构图 | 仰角纠偏° | valid | 碰撞 | vis | band |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| front_turn | vlog_rear | 0.131 | 0.131 | 0.000 | 14.27 | 1.000 | 31.6 | 1.000 | 1.000 |
| front_turn | vlog_front（raw） | 0.581 | 0.599 | 0.000 | 15.99 | 1.000 | 0.41 | 0.74 | 0.67 |
| front_turn | vlog_full | 0.581 | 0.599 | **0.242** | **1.82** | 0.740 | 0.41 | 0.74 | 0.67 |
| front_turn | vlog_oracle | 0.633 | 0.680 | 0.386 | 0.08 | 0.592 | 0.01 | 0.80 | 0.66 |
| front_walk | vlog_rear | 0.174 | 0.174 | 0.000 | 13.69 | 1.000 | 0 | 0.99 | 1.000 |
| front_walk | vlog_front（raw） | 0.413 | 0.500 | 0.000 | 16.00 | 1.000 | 3.52 | 0.56 | 0.49 |
| front_walk | vlog_full | 0.413 | 0.500 | **0.147** | **2.17** | 0.630 | 3.52 | 0.56 | 0.49 |
| front_walk | vlog_oracle | 0.646 | 0.691 | 0.275 | 0.02 | 0.571 | 0 | 0.69 | 0.70 |
| vlog_light | vlog_rear | 0.174 | 0.174 | 0.000 | 13.67 | 1.000 | 0 | 1.000 | 1.000 |
| vlog_light | vlog_front（raw） | 0.380 | 0.472 | 0.000 | 16.52 | 1.000 | 2.15 | 0.53 | 0.45 |
| vlog_light | vlog_full | 0.380 | 0.472 | **0.137** | **2.81** | 0.620 | 2.15 | 0.53 | 0.45 |
| vlog_light | vlog_oracle | 0.646 | 0.691 | 0.275 | 0.02 | 0.571 | 0 | 0.69 | 0.70 |
| vlog_narrow | vlog_rear | **0.599** | 0.631 | 0.000 | 13.98 | 1.000 | 31.25 | 0.99 | 0.94 |
| vlog_narrow | vlog_front（raw） | 0.575 | 0.605 | 0.000 | 17.91 | 1.000 | 38.26 | 0.84 | 0.63 |
| vlog_narrow | vlog_full | 0.575 | 0.605 | **0.293** | **3.92** | 0.730 | 38.26 | 0.84 | 0.63 |
| vlog_narrow | vlog_oracle | 0.598 | 0.632 | 0.562 | 0.06 | 0.602 | 20.44 | 0.78 | 0.63 |

**E22 配对检验（`export/vlog_front_pairs.md`，FrontTCR 阈值 0.5）**

| 场景 | 比较 | n | Δ均值 | 95% CI | b/c | p_holm |
|---|---|---:|---:|---|---:|---:|
| front_turn | full vs rear | 200 | +0.451 | [+0.440,+0.459] | 192/0 | 6.37e-58 |
| front_turn | full vs oracle | 200 | −0.051 | [−0.062,−0.043] | 0/8 | 0.0078 |
| front_walk | full vs rear | 200 | +0.239 | [+0.213,+0.265] | 114/0 | 1.93e-34 |
| front_walk | full vs oracle | 200 | −0.233 | [−0.260,−0.207] | 0/86 | 2.59e-26 |
| vlog_light | full vs rear | 200 | +0.205 | [+0.178,+0.233] | 96/0 | 2.52e-29 |
| vlog_light | full vs oracle | 200 | −0.267 | [−0.294,−0.239] | 0/104 | 1.97e-31 |
| vlog_narrow | full vs rear | 200 | −0.023 | [−0.037,−0.011] | 1/12 | 0.0068 |
| vlog_narrow | full vs oracle | 200 | −0.022 | [−0.037,−0.009] | 0/9 | 0.0068 |

**结论（E22）**：D1 正面取位在 `front_turn`（+45.1 pp）、`front_walk`（+23.9 pp）、
`vlog_light`（+20.5 pp）显著优于同感知口径后随基线（p_holm ≤ 2.5e-29），但仍显著
低于 oracle（5.1–26.7 pp，取位过渡丢失/碰撞/感知误差）；**`vlog_narrow` 直道窄走廊
上 full 反而显著低于 rear 2.3 pp（1/12，p_holm=0.0068）**，如实归档为 D1 的阴性
边界（直道后随 PID 已接近最优，主动换位引入额外碰撞/丢失；D3 构图仍提升 +0.293）。

### 7.2 E24 电子平视与构图（`vlog_view.json`，n=200/格）

| 场景 | 构图 full vs front raw | view_pitch_err° full vs raw | composition 配对（阈值0.2） | valid |
|---|---|---:|---|---:|
| front_turn | **0.242** vs 0.000 | **1.82** vs 15.99 | Δ+0.242，b/c 93/0，p_holm=2.0e-28 | 0.740 |
| front_walk | **0.147** vs 0.000 | **2.17** vs 16.00 | Δ+0.147，b/c 62/0，p_holm=4.3e-19 | 0.630 |
| vlog_light | **0.137** vs 0.000 | **2.81** vs 16.52 | Δ+0.137，b/c 56/0，p_holm=2.8e-17 | 0.620 |
| vlog_narrow | **0.293** vs 0.000 | **3.92** vs 17.91 | Δ+0.293，b/c 168/0，p_holm=5.3e-51 | 0.730 |

FrontTCR 四场景逐位持平（视角不改变控制）；`pitch_before` 21.9–25.6°、
`pitch_after` 17.7–18.3°，`valid_area_frac` 0.62–0.74。D3 显著改善构图/纠偏，
但绝对构图通过率仅 0.14–0.29（黑边/尺度边界），不夸大为完全平视。

### 7.3 E23 多人选人/ReID（`vlog_reid.json`，n=200/格）

| 场景 | 策略 | FrontTCR | 构图 | wrong_sel | switches | init_sel_correct | 碰撞 | vis |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| vlog_crowd | vlog_color_only | 0.111 | 0.026 | 0.659 | 40.03 | 0.04 | 28.9 | 0.33 |
| vlog_crowd | vlog_nearest | 0.111 | 0.015 | 0.563 | 92.33 | 0.01 | 71.0 | 0.41 |
| vlog_crowd | vlog_rear | 0.174 | 0.000 | 0.004 | 0.02 | 0.99 | 0 | 0.92 |
| vlog_crowd | vlog_full | **0.327** | **0.105** | **0.014** | **0.21** | 0.99 | 2.67 | 0.48 |
| vlog_crowd | vlog_oracle | 0.646 | 0.275 | 0.000 | 0 | 1.00 | 0 | 0.69 |
| vlog_occl | vlog_color_only | 0.044 | 0.006 | 0.454 | 14.85 | 0.92 | 73.3 | 0.24 |
| vlog_occl | vlog_nearest | 0.037 | 0.004 | 0.664 | 47.13 | 0.92 | 118.6 | 0.22 |
| vlog_occl | vlog_rear | 0.073 | 0.000 | 0.333 | 0.42 | 1.00 | 0 | 0.61 |
| vlog_occl | vlog_full | 0.075 | 0.023 | 0.234 | 1.55 | 1.00 | 3.23 | 0.27 |
| vlog_occl | vlog_oracle | 0.569 | 0.246 | 0.000 | 0 | 1.00 | 0 | 0.61 |

**E23 配对检验（`export/vlog_reid_pairs.md`，FrontTCR 阈值 0.5）**

| 场景 | 比较 | n | Δ均值 | 95% CI | b/c | p_holm |
|---|---|---:|---:|---|---:|---:|
| vlog_crowd | full vs color_only | 200 | +0.216 | [+0.188,+0.244] | 73/0 | 6.35e-22 |
| vlog_crowd | full vs nearest | 200 | +0.215 | [+0.188,+0.243] | 73/0 | 6.35e-22 |
| vlog_crowd | full vs rear | 200 | +0.153 | [+0.127,+0.179] | 73/0 | 6.35e-22 |
| vlog_occl | full vs color_only | 200 | +0.031 | [+0.021,+0.044] | 2/0 | 1（不显著） |
| vlog_occl | full vs nearest | 200 | +0.038 | [+0.027,+0.050] | 2/0 | 1（不显著） |
| vlog_occl | full vs rear | 200 | +0.002 | [−0.009,+0.014] | 2/0 | 1（不显著） |

**结论（E23）**：D2 在 `vlog_crowd` 显著成立（FrontTCR +15.3~21.6 pp，p_holm=6.35e-22；
wrong_sel 0.014 vs 0.563–0.659；切换 0.21 vs 40–92；初始选人正确率 0.99 vs 0.01–0.04）；
`vlog_occl` 仍是遮挡合并阴性边界（与三基线差异不显著，p_holm=1，wrong_sel 仍 0.234），
保留归档。`vlog_rear` 的 crowd wrong_sel 低（0.004）是因其不靠近/不选人，FrontTCR 仅 0.174。

### 7.4 总结与仍存边界

- 三个子创新在正式 200 回合/格上均有明确主效应与显著性，同时保留了两个明确阴性边界：
  `vlog_narrow` 直道 D1 无增益且略损、`vlog_occl` 遮挡合并 ReID 失败。
- 与 oracle 仍有明显差距（D1 5–27 pp、D2 crowd 31.9 pp、D3 构图绝对值 0.14–0.29），
  原因包括取位过渡丢失、感知量化/漏检、虚拟视场上方余量与缩放边界；不夸大结论。
- 真机验证、真实 ReID 模型、板载 FPS/P95 与更广角/高分辨率相机评估仍不在本轮范围。

---

## 8. 相关方法对比与「找对 / 走错」分解（2026-12-17 补，协议 v2）

### 8.1 为什么有 v2：三处物理修正

评审意见指出「只有基线对比、缺相关工作」。补对比实验前，先修了三处会污染对比的物理问题
（都在 `sim/vlog.py`，只影响 `vlog_crowd` / `vlog_occl`）：

1. `_step_person_clear`：人物之间、人物与车之间不再穿模；侧向让行失败时按「离最近的人/车最远」
   的方向滑出，避免永久卡死。
2. `_min_clearance`：脱困判据与重叠判据共用同一组长+0.04/0.05 m 的安全边界，保证「不穿模」
   与「能脱困」不互相打架。
3. `_clear_of_target_path`：干扰行人不再压在被跟随者的走位路线上（原来最近只有 0.55 m，
   人物避让会把目标卡在原地，导致可见率坍塌——测的就不是选人了）。

> **口径不可混用**：E22–E24 的 crowd/occl 数字是 v1（修复前），本章 §8 的 E25 是 v2。
> 两版之间的绝对值差异归因于物理修正，不是算法变化；`front_walk` 等无行人场景不受影响
> （回归：`vlog_full|front_walk` 前两回合 FrontTCR 与 v1 逐位一致）。

### 8.2 外部方法对比（E25，n=200/格，同场景、同种子集、同判据）

| 方法 | 类别 | crowd FrontTCR | occl FrontTCR | crowd wrong_sel | crowd switches |
|---|---|---:|---:|---:|---:|
| **vlog_full（本方法）** | 外观+时空记忆+迟滞 | **0.338** | 0.072 | **0.012** | **0.2** |
| vlog_bev_mem | BEV 证据图记忆 | 0.336 | 0.094 | 0.024 | 0.2 |
| vlog_kf_mem | 卡尔曼滤波记忆 | 0.278 | **0.123** | 0.040 | 0.3 |
| vlog_sort | SORT 式（卡尔曼+IoU 匈牙利） | 0.123 | 0.035 | 0.254 | 4.5 |
| vlog_bytetrack | ByteTrack 式（两阶段关联） | 0.124 | 0.035 | 0.250 | 4.4 |
| vlog_color_only | 仅颜色匹配（无记忆） | 0.111 | 0.045 | 0.540 | 42.0 |
| vlog_nearest | 最近人（无属性） | 0.111 | 0.047 | 0.623 | 53.5 |
| vlog_rear | 机位对照（后随） | 0.174 | 0.023 | 0.003 | 0.0 |
| vlog_oracle | 真值目标上界 | 0.659 | 0.572 | 0.000 | 0.0 |

### 8.3 配对检验（同回合 McNemar + Holm，m=7）

| 场景 | 比较 | ΔFrontTCR | 95% CI | b/c | p_holm |
|---|---|---:|---|---|---:|
| crowd | sort vs full | −0.215 | [−0.240, −0.189] | 0/62 | 1.7e-18 |
| crowd | bytetrack vs full | −0.214 | [−0.239, −0.188] | 0/62 | 1.7e-18 |
| crowd | color_only vs full | −0.227 | [−0.254, −0.200] | 0/63 | 1.5e-18 |
| crowd | nearest vs full | −0.227 | [−0.255, −0.201] | 0/63 | 1.5e-18 |
| crowd | rear vs full | −0.164 | [−0.189, −0.139] | 0/63 | 1.5e-18 |
| crowd | kf_mem vs full | −0.060 | [−0.095, −0.024] | 26/53 | 6.4e-3 |
| crowd | bev_mem vs full | −0.002 | [−0.008, +0.004] | 0/0 | 1 |
| occl | kf_mem vs full | **+0.051** | [+0.024, +0.083] | 17/1 | **1.0e-3** |
| occl | bev_mem vs full | +0.022 | [+0.011, +0.035] | 1/0 | 1 |
| occl | 其余四臂 vs full | −0.025 ~ −0.049 | 均不含 0 之外的小幅差 | 0/2 | 1 |

### 8.4 「找对 / 走错」分解（`export/walk_find_decomp_v2.md`）

| 场景 | 方法 | P(找对) | E[FrontTCR\|找对] | 贡献① | P(找错) | E[FrontTCR\|找错] | 贡献② |
|---|---|---:|---:|---:|---:|---:|---:|
| crowd | **full** | 0.970 | 0.344 | 0.333 | 0.030 | 0.157 | 0.005 |
| crowd | color_only | 0.000 | — | 0.000 | 1.000 | 0.111 | 0.111 |
| crowd | sort | 0.165 | 0.132 | 0.022 | 0.835 | 0.122 | 0.102 |
| crowd | kf_mem | 0.875 | 0.300 | 0.262 | 0.125 | 0.128 | 0.016 |
| crowd | rear | 0.995 | 0.174 | 0.173 | 0.005 | 0.148 | 0.001 |
| occl | **full** | 0.710 | 0.080 | 0.057 | 0.290 | 0.052 | 0.015 |
| occl | **kf_mem** | 0.295 | 0.303 | 0.089 | 0.705 | 0.048 | 0.034 |
| occl | rear | 0.995 | 0.023 | 0.023 | 0.005 | 0.148 | 0.001 |

### 8.5 结论（可直接写进论文）

1. **外观+时空记忆在人群场景显著优于经典跟踪器**：相对 SORT 式/ByteTrack 式 −21.5 pp
   （p_holm 1.7e-18），相对仅颜色/最近邻 −22.7 pp。分解给出原因：经典跟踪器
   P(找对) 只有 0.165，找错项贡献了它 0.124 里的 0.102；本方法 P(找对)=0.970，
   找错项只剩 0.005。
2. **遮挡场景下卡尔曼记忆反而更好**：+5.1 pp（p_holm 1.0e-3）。分解显示两者互补——
   本方法「认对率高（0.710）但认对时跟不上（0.080）」，卡尔曼记忆「认对率低（0.295）
   但认对时跟得稳（0.303）」。这解释了两者在遮挡下的差异来源，而不是笼统说「哪个更好」。
3. **BEV 证据图与本方法无差异**（0/0 discordant）：在本场景它没有改变任何一回合的判据
   结论，说明「分布 vs 单点」在这两个场景里不是关键变量。
4. **`vlog_rear` 是纯「走错」对照**：P(找对)=0.995、E[FrontTCR|找对]=0.174，
   与选人无关，是机位问题——这正是 D1 正面取位的贡献点。

### 8.6 导航侧相关方法（同口径 n=200，`export/e25_nav_arms.json`）

协议与 E20 完全一致：calib 单房间、`ep_base=9000, stride=37, max_steps=200`。
`sweep_det` 复算得 **29.5%**，与 E20 记录的 29.5% 一致，说明口径可复现。

| 方法 | 类别 | SR（n=200） | SPL | NE (m) | 说明 |
|---|---|---:|---:|---:|---|
| `geodesic` | 窗口测地规划 | **98.0%** [95,99] | 0.980 | 0.70 | **用真值目标**，规划上界，非可部署 |
| `astar` | 栅格 A* | 54.5% [48,61] | 0.545 | 1.63 | **用真值目标**，非可部署 |
| `reactive` | 视觉伺服（无记忆） | 43.0% [36,50] | 0.413 | 1.77 | 经典反应式，可部署 |
| `sweep_det` | 纯规则（自转扫描+色块检测） | 29.5% [24,36] | 0.278 | 2.36 | 强规则基线，可部署 |
| `hier_vla` | 本方法（分层仲裁） | 26.0% | — | — | **E20 口径**，需模型服务 |
| `hier` | 规则分层（零特权零模型） | 15.0% [11,21] | 0.143 | 2.45 | 可部署 |

**怎么读这张表（必须如实说）**：

1. 该基准是**单房间、目标基本可见**的接近任务，`reactive`（纯视觉伺服）天然占优，
   **本方法 26.0% 低于它 17 个百分点**——这是事实，不能回避。它的价值不在这张表上：
   E20 的失败分解显示 hier_vla 的 `never_found = 0`，而纯视觉伺服与纯规则在「目标不在视野」
   时的失败无人兜底；本方法的增益要用「找对」类指标与跨指令泛化来验证，而不是这个基准的 SR。
2. `geodesic` 98.0%、`astar` 54.5% 用了真值目标，属**规划/感知上界**，只能说明「若目标状态完备，
   规划层可到多高」，不能和可部署方法并列排名。
3. 由此得到一条明确的实验边界：**要证明本方法，必须用带遮挡/目标出视野/多人干扰的场景**
   （即 E22–E25 的 Vlog 家族与 E11/E12 的跟随场景），单房间接近基准不适合作为主证据。

### 8.7 E27 组合臂（外观绑定选人 + 卡尔曼状态）：假设部分成立，按预注册判据保留 full 为主线

**做了什么**（`sim/vlog_perception.py` `HybridMemTracker`；`sim/vlog.py` `vlog_hybrid`）：
把 E25 的两个因子分开——**选人**（关联门限、候选打分、迟滞切换）完全沿用 `vlog_full`
的指数平滑状态 `tr.xy`；**对外输出的状态** `xy`/`vel`（策略用它估目标朝向、算机位点、
上报 `_policy_sel_xy`）改由一路与 `kf_mem` 同参的卡尔曼滤波给出。不改任何判据。

**主结果（n=200/格，协议 v2）**

| 场景 | 方法 | FrontTCR | front | comp | vpitch | wrong_sel | switches | in_band | vis |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| crowd | vlog_full | **0.338** | 0.461 | 0.118 | 3.23 | 0.012 | 0.24 | **0.413** | 0.514 |
| crowd | vlog_hybrid | 0.162 | 0.441 | 0.046 | 9.66 | 0.014 | 0.80 | 0.291 | 0.481 |
| crowd | vlog_kf_mem | 0.278 | 0.403 | 0.086 | 2.68 | 0.040 | 0.31 | 0.427 | 0.444 |
| occl | vlog_full | 0.072 | 0.157 | 0.021 | 4.85 | 0.139 | 2.09 | 0.352 | 0.252 |
| occl | **vlog_hybrid** | **0.217** | **0.332** | **0.077** | 5.44 | 0.317 | 1.74 | 0.420 | **0.400** |
| occl | vlog_kf_mem | 0.123 | 0.203 | 0.033 | 4.36 | 0.260 | 2.00 | **0.440** | 0.348 |

**配对检验（`export/vlog_hybrid_pairs.md`，McNemar + Holm，m=2）**

| 场景 | 比较 | ΔFrontTCR | 95% CI | b/c | p_holm |
|---|---|---:|---|---|---:|
| crowd | hybrid vs full | **−0.176** | [−0.203, −0.148] | 5/61 | 5.3e-13 |
| crowd | hybrid vs kf_mem | −0.116 | [−0.140, −0.092] | 3/32 | 4.2e-7 |
| occl | hybrid vs full | **+0.145** | [+0.109, +0.182] | 52/0 | 8.9e-16 |
| occl | hybrid vs kf_mem | +0.094 | [+0.054, +0.132] | 46/10 | 1.2e-6 |

**分解（`export/walk_find_decomp_e27.md`）：两个场景的机制不同**

| 场景 | 方法 | P(找对) | E[FrontTCR\|找对] | 贡献① | 贡献② | 实测 FrontTCR |
|---|---|---:|---:|---:|---:|---:|
| crowd | full | 0.970 | **0.344** | 0.333 | 0.005 | 0.338 |
| crowd | hybrid | 0.960 | 0.163 | 0.157 | 0.005 | 0.162 |
| occl | full | **0.710** | 0.080 | 0.057 | 0.015 | 0.072 |
| occl | hybrid | 0.345 | **0.497** | 0.171 | 0.045 | 0.217 |
| occl | kf_mem | 0.295 | 0.303 | 0.089 | 0.034 | 0.123 |

- **crowd 掉在「走对」，不是选人**：hybrid P(找对)=0.960 与 full 的 0.970 几乎相同，
  但 E[FrontTCR|找对] 从 0.344 掉到 0.163；带内率 0.291 vs 0.413、pitch 误差 9.66° vs 3.23°。
- **occl 嬴在「走对」**：hybrid 的 E[FrontTCR|找对]=0.497 是三臂最高（full 0.080、
  kf_mem 0.303），但 P(找对) 只有 0.345，低于 full 的 0.710。

**机制**（10 种子逐步模式统计）：crowd 下 hybrid 只有 **13%** 时间处于 `front` 模式
（full 40%、kf_mem 35%），**80%** 时间在 `relocate_mem`；原因是卡尔曼匀速外推在目标
拐弯/停步后仍沿用旧速度、位置漂移（seed 5000：k=120→165 时 `sel_xy` 的 y 从 4.24 漂到
3.78，真值一直是 4.21–4.22），机位点随之偏移，机器人反复「重取位」。遮挡场景相反：
短期遮挡期间卡尔曼外推比 full 的指数平滑更贴近真实位置（occl 下 `front` 模式 23% vs 7%，
带内率 0.420 vs 0.352）。

**按预注册判据的裁决**（E27 决策规则第二条）：*「只在 occl 更好但 crowd 变差 → 保留 full
为主方案，hybrid 作为遮挡模式的可选分支」* → **不更换主线**，保留 `vlog_full`；
`vlog_hybrid` 仅作为遮挡条件的记录性可选分支，**不并入主线**——理由：部署时无法预知当前是否
处于遮挡（没有可用的 mode 标签），而 crowd 的 −17.6 pp 显著且常见，代价大于收益。
同时保留一条可执行的后续线索：若要做「遮挡自适应」，需要一个因果可观测的切换信号
（例如连续丢检计数或可见率滑窗），而不是把两套状态无条件并行——本轮证明「并行取长补短」
并不可行。
