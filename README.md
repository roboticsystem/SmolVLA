# SmolVLA —— 面向端侧语义导航的 VLA 增强框架

> 室内跟随/语义导航机器人（RDK-X3 + 差速底盘）· 毕业设计代码库
>
> 核心主张：**观测完备性**（Observation Completeness）——
> VLA 导航性能的瓶颈在于"给模型什么信息"，而非"给多少数据"。

## 在线演示（公网）

仿真演示系统（2D 户型图 / 3D 场景 / 车载相机 / 策略切换 / 语音指令）部署在 DGX Spark，公网入口：

**https://sim.uwis.cn/**

> 架构：浏览器 → 服务器 nginx → localtunnel（uwis-vla-sim.loca.lt，`scripts/deploy/lt_tunnel.sh` 守护）→ web_sim(:8020) → SmolVLA 推理(:8000) + 语音 ASR(:8010)。
> 旧 Coolify 反向隧道（coolify.uwis.cn:18025）因回程 TCP 大包丢包已废弃。

## 核心结果（仿真，400 回合完全配对，×5 种子）

| 增强 | SR 提升 | 统计 |
|---|---|---|
| 感知特征通道（基线 11.5%） | **+13 pp → 24.5%** | p = 1.1×10⁻⁴ |
| 时序记忆（历史帧记忆） | +7.75 pp | 显著 |
| 架构效应 vs 数据效应分离 | 架构显著 / 数据不显著 | p = 0.0067 / 0.215 |
| LoRA vs 全参微调 | 1.2% 参数 ≥ 451M 全参 | 边缘（p=0.069） |
| 端侧蒸馏 + chunk 缓存 | 时延 −93%，≈140× 算力缓解 | 见 E6/E8 |
| 方位信息通道（特权探针上界） | 47.5%（oracle 配方模仿上界，通道专属） | 见 E13/E18 |
| 分层混合 hier_vla（E20，可部署） | **26.0% vs 纯模型 13.5%（+12.5pp）** | p_holm = 4.9×10⁻⁴，≥ 锚点 24.5% |

> 配方 × 特征 2×2 补齐（E17/E18）确立**示范-学生信息一致性**原则：
> 特征增益兑现的条件是示范策略实际使用的信息 ⊆ 学生特征通道；
> 可部署路线的现实天花板仍为锚点 ~24.5%。
> E20 分层仲裁「可见即规划（规则执行层），不可见即模型（VLA 搜索层）」
> 首次在可部署口径越过锚点（26.0%），已定为 P18 真机上板基线。
> P18 真机 bring-up 已完成（2026-11-13）：雷达/相机/桥接/执行全链路贯通，
> RDK-X3 实车实现「检出→对准→逼近→停稳」端到端案例（T4，停稳保持 ≥5s）。

阴性结果与失败根因分析见 `docs/03_结果与诊断/`（答辩方法论素材）。

## 仓库结构

```
SmolVLA/
├── smolvla_finetune_sim.py    # 训练/评测主干（推理服务依赖此文件在根目录）
├── smolvla_sim_data.py        # 数据管线与归一化口径
├── smolvla_lora.py            # E2 LoRA 微调（注入/训练）
├── smolvla_idas.py            # E5 IDAS 辅助监督
├── web_sim.py / web_sim.html  # 网页版仿真演示（在线演示后端 :8020，static/ 为前端依赖）
├── sim/                       # 语义导航仿真测试床（E1，纯 Python：numpy+h5py）
├── exp_plan.yaml              # 实验事前登记（27 条目：E1–E24 主线与补充 + P18-real + AUDIT 归档，含 outcome 与阴性结果）
├── scripts/
│   ├── train/                 # LoRA / IDAS / 蒸馏 / chunk / DAgger
│   ├── deploy/                # ONNX 导出 / INT8 量化 / 基准 / 算子普查
│   ├── experiments/           # E2/E5 扫描与多种子驱动
│   ├── real/                  # E10 sim→real：真机数据回填 / 共训合并 / 受控评测 / 统计量导出
│   └── stats/                 # Holm 多重比较校正 / 失败样本与 bootstrap 置信区间
├── ros2_ws/                   # ROS2 五节点（camera/lidar/odom/vla_bridge/control）
├── deliver/                   # 真机交付包（README/server/tools/config/ros2_ws/docs；模型不入库）
├── deliver_v1/                # 真机交付包 v1（server/tools/ros2_ws/models/ft_detf 统计量；权重不入库）
├── docker/
│   ├── ros2_sim/              # ROS2 Humble + Gazebo + TurtleBot3 + Nav2 容器
│   │   └── README_Spark.md    # DGX Spark (ARM64) 适配说明
│   ├── sim_testbed/           # sim/ 测试床容器
│   ├── scripts/               # 推理服务/冒烟/态势页等运维脚本
│   └── gazebo/                # 自定义世界（俯视相机）与 launch
└── docs/                      # 大纲 / 平台 / 结果 / 部署 / 工作总结
```

## 快速开始

### 环境

```bash
python3.12 -m venv .venv_smolvla && source .venv_smolvla/bin/activate
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
pip install -e ./lerobot -c requirements-smolvla.txt   # lerobot 源码需另行获取（见下）
```

> `lerobot/`（第三方框架源码）与 `models/smolvla_base/`（基座权重）体积大且非原创，
> 不入库。获取方式见 `docs/04_部署/部署可行性评估.md` 或联系作者。

### 仿真评测（sim 测试床，零 ROS 依赖）

```bash
python -m sim.run_eval --policy oracle --episodes 15
```

### 真机推理服务（D2 路线：板端采数据 → 服务端 GPU 推理）

```bash
python deliver_v1/server/infer_server.py --project <本仓库根目录> \
    --ckpt deliver_v1/models/ft_detf --config deliver/config/robot.yaml --port 8000
# 契约：POST {image_bgr(hex), h, w, scan[], state[5], instruction} → {action:[v,ω]}
# 注意：--config 必须显式指定（HSV 标定文件在 deliver/config/，服务默认路径不存在）
```

### ROS2 仿真容器（含 DGX Spark ARM64 适配）

见 `docker/ros2_sim/README_Spark.md`。

### Vlog 正面跟拍 / 多人选人 / 电子平视（D，仿真）

```bash
python -m sim.vlog --selftest                 # 几何/感知/策略自测
python -m sim.vlog --policies vlog_rear,vlog_full,vlog_oracle \
  --scenarios front_walk,front_turn,vlog_crowd --episodes 3 --workers 16
python scripts/eval_vlog_front.py --episodes 3 --workers 16
python scripts/eval_vlog_reid.py  --episodes 3 --workers 16
python scripts/eval_vlog_view.py  --episodes 3 --workers 16
```

> 零新增硬件：正面取位（`front_walk`/`front_turn`/`vlog_narrow`/`vlog_light`）、
> 多人属性指令选人 ReID（`vlog_crowd`/`vlog_occl`）、低机位纯旋转单应虚拟平视
> 与构图闭环。任务/指标见 `docs/02_平台说明/E22_Vlog正面跟拍与虚拟平视任务说明.md`；
> 冒烟（n=3）见 `docs/03_结果与诊断/E22_E24_Vlog结果汇总.md`；`web_sim.html`
> 策略下拉已加入 `vlog_*` 与 Vlog 场景（仍默认 E11c 演示）。
> 备注：结果文件均落 `export/`（gitignored；正式 200 回合扩样由脚本直接重跑）。

## 实验规范

- 事前登记：`exp_plan.yaml`（27 条目，含 blocker 与 unblock 条件）
- 统计：≥5 随机种子、配对检验（精确 McNemar / bootstrap 4000 次）、Holm 族校正
- 阴性结果全部归档（12 条），防止过度声称

## 文档索引

| 文档 | 内容 |
|---|---|
| `docs/01_大纲与设计/毕业论文实验流程大纲.md` | 实验设计总纲（E1–E20 主线） |
| `docs/02_平台说明/E1_仿真测试床说明.md` | 自建测试床设计与精度验证 |
| `docs/03_结果与诊断/主创新A_诊断报告.md` | §4.1–4.26 全部实验与根因分析 |
| `docs/03_结果与诊断/结果表_主创新A.md` | 表 1–8b，全部数字可复现 |
| `docs/03_结果与诊断/E21_本机补充实验_2026-12.md` | E2b 微调超参敏感性 / E7 板载 CPU 代理 / E1b 定位噪声扩样本 |
| `docs/02_平台说明/E22_Vlog正面跟拍与虚拟平视任务说明.md` | E22–E24 Vlog 任务/几何/指标/场景/边界（D） |
| `docs/03_结果与诊断/E22_E24_Vlog结果汇总.md` | Vlog 冒烟预实验汇总（n=3，正式扩样待做） |
| `docs/04_部署/` | 端侧部署路线与可行性评估 |
