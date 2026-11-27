# supermimic_d1 — 用 SuperMimic 方法训练 D1 / D1H 运动控制策略

用 SuperMimic 的「可微世界模型 + BPTT 直通策略优化」范式替代 `ddc_ddt-new` 中的
NP3O/PPO，训练 D1（轮足四足）与 D1H（轮足双足）的**速度跟踪运动控制策略**
（非动作模仿/运动跟踪）。

详细方法背景见 `/Users/sammy/rl/supermimic_ddc_plan.md`（总计划）。

## 目录结构

```
supermimic_d1/
├── pyproject.toml                     # 包定义（依赖 supermimic + mjlab）
├── src/supermimic_d1/
│   ├── __init__.py                    # 注册 D1-Flat-Velocity / D1H-Flat-Velocity 任务
│   ├── constants.py                   # 关节名/增益/动作缩放（从 ddc_ddt-new 移植）
│   ├── assets/                        # D1、D1H 的 MJCF（d1h 含 meshes）
│   ├── robots/                        # mjlab EntityCfg（位置执行器 + 轮速执行器）
│   ├── rewards/
│   │   ├── wm_rewards.py              # 世界模型内奖励（BPTT 的真实训练信号）
│   │   └── sim_rewards.py             # 真实环境奖励项（采集期日志，与 WM 奖励同构）
│   ├── representations.py             # 无 mocap 依赖的 GenCoord 表示层
│   ├── tasks/
│   │   ├── env_cfgs.py                # D1/D1H 速度任务环境配置（平面地形）
│   │   └── task_spec.py               # velocity 任务槽（goal = 速度命令）
│   ├── envs/locomotion_world_model_env.py  # 想象环境（替代 motion tracking 的 WM env）
│   ├── runners/d1_runner.py           # 训练主循环（采集 ↔ WM学习/BPTT策略学习 交替）
│   ├── data/
│   └── scripts/
│       ├── train.py                   # 训练入口
│       ├── play.py                    # 真实环境评测
│       ├── collect_random.py          # 消融 B：随机/脚本激励采数（mjlab）
│       └── collect_teacher.py         # 消融 A：NP3O(PPO) 老师采数（Isaac Gym，GPU 机器）
└── README.md
```

## 环境准备（GPU 机器）

SuperMimic 基于 mjlab（MuJoCo Warp，需要 CUDA GPU）。按 supermimic 的 README
准备好 uv 环境后，把本仓库作为可编辑包装进同一个环境：

```bash
cd /path/to/supermimic           # supermimic 仓库（已有 uv 环境）
uv pip install -e /path/to/supermimic_d1
```

依赖关系：`supermimic_d1` 复用 supermimic 的 `ReplayBuffer / WorldModelLearner /
BpttPolicyLearner / ActorCriticPolicyLearner / Dynamics / MultiEncoderAE / Logger`，
只替换了「任务/奖励/想象环境/Runner」四层，不复制训练算法代码。

## 命令行用法

所有命令在 `supermimic` 仓库根目录（uv 环境内）执行。

### 0. 快速自检（先跑这个）

```bash
# 任务是否注册成功（应列出 D1-Flat-Velocity 和 D1H-Flat-Velocity）
uv run python -c "import mjlab.tasks, supermimic_d1; \
  from mjlab.tasks.registry import list_tasks; print(list_tasks())"
```

### 1. 双路数据采集（消融）

**路线 A —— PPO 老师（推荐先做，需要 Isaac Gym + ddc_ddt-new 的 checkpoint）：**

```bash
uv run src/supermimic_d1/scripts/collect_teacher.py d1h_flat \
  --ddc-root /path/to/ddc_ddt-new \
  --checkpoint /path/to/ddc_ddt-new/logs/d1h_flat/<时间戳>/model_20000.pt \
  --num-envs 512 --steps 2000 \
  --output data/d1h_teacher.npz
```

说明：
- 老师策略只在 Isaac Gym 里「开车录像」，输出 mjlab 布局的
  `full_state`（轮子角度掩蔽为 0，轮速保留），**不参与任何梯度更新**。
- `--checkpoint` 是 `OnConstraintPolicyRunner` 的存档（`model_*.pt`）。
- D1 同理：`collect_teacher.py d1_flat --checkpoint .../model_*.pt --output data/d1_teacher.npz`。

**路线 B —— 随机激励（无老师，纯 mjlab）：**

```bash
# 纯随机动作
uv run src/supermimic_d1/scripts/collect_random.py D1H-Flat-Velocity \
  --mode random --num-envs 512 --steps 2000 --output data/d1h_random.pt

# 或脚本化激励（站立/小扰动交替，覆盖站立附近动态）
uv run src/supermimic_d1/scripts/collect_random.py D1H-Flat-Velocity \
  --mode scripted --num-envs 512 --steps 2000 --output data/d1h_scripted.pt
```

### 2. 训练（世界模型 + 策略）

```bash
# D1H，双路数据混合预热
uv run src/supermimic_d1/scripts/train.py D1H-Flat-Velocity \
  --num-envs 4096 \
  --data data/d1h_teacher.npz data/d1h_random.pt \
  --runner.run_name d1h-wm-ablation-mix

# 消融对照 1：只用 PPO 老师数据
uv run src/supermimic_d1/scripts/train.py D1H-Flat-Velocity \
  --data data/d1h_teacher.npz --runner.run_name d1h-wm-teacher-only

# 消融对照 2：只用随机数据
uv run src/supermimic_d1/scripts/train.py D1H-Flat-Velocity \
  --data data/d1h_random.pt --runner.run_name d1h-wm-random-only

# D1 同理
uv run src/supermimic_d1/scripts/train.py D1-Flat-Velocity \
  --data data/d1_teacher.npz --runner.run_name d1-wm-teacher-only
```

常用训练参数（tyro 风格）：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--runner.policy` | `actor-critic` | 策略学习器：`actor-critic`（GAE+critic，推荐）或 `bptt` |
| `--runner.policy.lr` | 2e-4 | 策略学习率 |
| `--runner.policy.horizon` | 32 | 想象 rollout 步数 |
| `--runner.wm.horizon` | 32 | WM 训练序列长度 |
| `--runner.wm.batch-size` | — | WM 批大小（见 `WorldModelLearnerCfg`） |
| `--runner.replay-ratio` | 16 | 每步采集对应的 WM/策略更新次数 |
| `--runner.history-length` | 1 | 观测历史长度（>1 需 proprio 模式，当前默认即 proprio） |
| `--runner.actor-obs` | `proprio` | 部署形态本体观测（轮子角度已掩蔽） |
| `--runner.slot-mix.velocity` | 1.0 | velocity 任务槽占比（当前单槽，勿改） |
| `--runner.termination-softness` | 0.05 | 软终止 sigmoid 陡度（替代 PPO 硬终止） |
| `--wm-path` | — | 从旧 `world_model.pt` 热启动世界模型 |
| `--device` | 自动 | `cuda:0` 等 |

日志/checkpoint 写入 `logs/<task_id>/<时间戳>/`（`world_model.pt`、`actor.pt`、
`critic.pt`），同步上传 W&B（项目 `supermimic-d1`；离线可用
`WANDB_MODE=offline`）。

### 3. 评测

```bash
uv run src/supermimic_d1/scripts/play.py D1H-Flat-Velocity \
  --actor logs/D1H-Flat-Velocity/<时间戳>/actor.pt --num-envs 16
```

输出平均线速度跟踪误差。与 NP3O 基线对比时，用同一组速度命令网格分别测
ddc_ddt-new 的 play 脚本与本脚本。

## 与 ddc_ddt-new（PPO）的对应关系

| ddc_ddt-new (NP3O/PPO) | supermimic_d1 |
|---|---|
| `d1h_flat_config.py` 奖励 scales | `rewards/wm_rewards.py` `D1H_REWARD_CFG`（逐项移植） |
| `d1_flat_config.py` 奖励 scales | `rewards/wm_rewards.py` `D1_REWARD_CFG` |
| 动作 schema `position_and_wheel_velocity_targets_v1` | `tasks/env_cfgs.py` 的 `joint_pos` + `wheel_vel` 两个动作项 |
| 轮子角度观测掩蔽 `_get_observed_dof_pos` | `tasks/env_cfgs.py::_mask_wheel_pos` |
| NP3O cost 项（限位/力矩） | 并入 WM 奖励（`dof_pos_limits` 项）+ 软终止 |
| PPO clipped 更新 | 冻结世界模型内的 BPTT / ActorCritic（GAE）更新 |
| 命令课程（tracking>80% 放宽范围） | `mdp.commands_vel` 分段课程 |

## 已知差异 / 注意事项

1. **仿真器**：ddc_ddt-new 用 Isaac Gym（100Hz 控制用于 d1h），本仓库用 mjlab
   （默认 50Hz 控制 timestep=0.005 × decimation=4）。PD 增益、动作缩放按 ddc
   数值移植，但 MJCF 接触参数（轮子 condim=3、摩擦 0.6）是重新设定的，首次训练
   前建议先跑 `collect_random.py --mode scripted` 检查机器人能否站稳。
2. **接触类奖励未移植**（碰撞、足底力）：世界模型内没有接触信息，策略训练信号
   只用状态+动作可计算的项；接触类惩罚留在真实环境做日志。
3. **消融注意事项**：老师数据来自 Isaac Gym，随机数据来自 mjlab——两路除了
   「探索来源」还叠加了「仿真器差异」。严格消融可在 mjlab 里用
   `collect_random.py` 与「mjlab 内跑老师策略」对比（后者需移植 NP3O 观测，
   暂未实现）。
4. **`collect_teacher.py` 中的 Isaac Gym 接口**是按 ddc_ddt-new 的
   `task_registry` 写的骨架，字段名（`env.root_states`、`env.dof_pos`、
   `runner.get_inference_policy` 等）需要在 GPU 机器上对一遍实际 API。
5. **楼梯/斜坡**：当前任务配置是平面地形。地形课程在 mjlab 侧已有基建
   （`terrain_levels_vel`），启用前需确认世界模型对接触变化的预测精度。

## 验证状态

- [x] MJCF 可被 MuJoCo 编译（本地验证）
- [ ] mjlab 环境实机冒烟测试（需 CUDA GPU）
- [ ] 数据采集脚本实机运行
- [ ] 训练收敛 + 与 NP3O 基线对比
