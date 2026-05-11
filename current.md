# 当前改动状态 — 2026-05-08

## 修改的文件

### agent_ppo/conf/train_env_conf_standard_locomotion.toml
- `num_envs=4096`, `num_cols=40`（硬件拉满）
- `max_init_terrain_level=0`（最低难度起步）
- 上台阶 `pyramid_stairs_inv=0.44`（最高比例）
- `feet_air_time=2.5` / `threshold=0.05`（强抬腿奖励）
- `max_foot_air_time`阈值=1.8s（给高抬腿留时间）
- 关节约束全面放轻：`action_rate=-0.1`、`hip_to_default=-0.05`、`dof_pos_limits=-0.2`、`joint_position_penalty=-0.05`
- `correct_base_height` 只罚蹲低不罚站高（代码在 reward_process.py）
- `forward_velocity` 带姿态门控（`gravity_xy/0.15`）

### agent_ppo/conf/conf.py
- `LocomotionConfig`：`num_steps_per_env=144`、`num_mini_batches=8`、`num_learning_epochs=12`
- `min_normalized_std=[0.04,0.03,0.04]*4`、`entropy_coef=0.005`
- `lr_warmup_steps=200`、`schedule="fixed"`
- `StageConfig` 新增 `lr_warmup_steps=0`、`schedule="adaptive"`（基类默认）

### agent_ppo/agent.py
- 透传 `schedule=stage.schedule` 和 `lr_warmup_steps=stage.lr_warmup_steps` 给 AlgorithmPPO

### agent_ppo/algorithm/algorithm_ppo.py
- 新增 `lr_warmup_steps` 参数，learn() 前 200 步 LR 从 20% 线性升到 100%
- 预热只在窗口内生效，结束后不干预（兼容 adaptive schedule）

### agent_ppo/feature/reward_process.py
- `_reward_correct_base_height` 改为只罚蹲低（`torch.clip(target-z, min=0)`）
- `_reward_forward_velocity` 姿态门控用 `gravity_xy/0.15`
- 追加 `_reward_energy`、`_reward_hip_to_default`、`_reward_feet_regulation`、`_reward_trot_gait`、`_reward_foot_symmetry`、`_reward_legs_distance`、`_reward_feet_contact_forces`、`_reward_x_command_hip_regular` 等方法

### agent_ppo/conf/train_env_conf_track_nav.toml
- Track 导航备用配置（需切 `Config.CURRENT = NavConfig`，暂未使用）

### agent_ppo/conf/monitor_builder.py
- 加 `air_time_variance_penalty` 监控面板

### agent_ppo/workflow/train_workflow.py
- 无改动

### 根目录
- AGENTS.md：项目上下文和经验教训
- .gitignore：`__pycache__/` + `*.pyc`

## 未改动的文件
- `agent_ppo/model/actor_critic.py`（原始 PPO 模型）
- `agent_ppo/feature/definition.py`（RolloutStorage）
- `agent_ppo/feature/policy_observation_process.py`（原始透传）
- `agent_ppo/feature/critic_observation_process.py`（原始透传）
- `agent_diy/` 下所有文件（未动）

## 关键配置备忘
- 只改 `agent_ppo/`，不碰 `agent_diy/`
- 每个 TOML reward 必须有对应 `_reward_<name>()` 方法（框架在 env.reset 时校验）
- 工具框架（tools/kaiwudrl/common_python）工作区里不存在
- 续训：改参数→重启训练→平台自动加载最新 .pkl
- 当前正负比约 1:1，抬腿导向为主
