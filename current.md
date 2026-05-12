# 当前改动状态

## 修改的文件

### agent_ppo/conf/train_env_conf_standard_locomotion.toml
- `num_envs=4096`, `num_cols=40`（硬件拉满）
- `max_init_terrain_level=0`（最低难度起步）
- 地形比例：坡 20% / 台阶 79% / 迷宫 1%，其中上台阶 `pyramid_stairs_inv=0.44`
- `feet_air_time=2.5` / `threshold=0.05`（强抬腿奖励）
- `max_foot_air_time` 阈值=1.8s（高抬腿窗口）
- 关节约束放轻：`action_rate=-0.1`、`hip_to_default=-0.05`、`dof_pos_limits=-0.2`、`joint_position_penalty=-0.05`
- `correct_base_height` 只罚蹲低（reward_process.py 里实现）

### agent_ppo/conf/conf.py
- `LocomotionConfig`：`num_steps_per_env=144`、`num_mini_batches=8`、`num_learning_epochs=12`
- `min_normalized_std=[0.04,0.03,0.04]*4`、`entropy_coef=0.01`
- `lr_warmup_steps=200`、`schedule="fixed"`
- `StageConfig` 基类默认：`lr_warmup_steps=0`、`schedule="adaptive"`
- `NavConfig` 继承 StageConfig，用于 track 导航阶段（暂未使用）

### agent_ppo/agent.py
- 透传 `schedule=stage.schedule` 和 `lr_warmup_steps=stage.lr_warmup_steps` 给 AlgorithmPPO

### agent_ppo/algorithm/algorithm_ppo.py
- 新增 `lr_warmup_steps` 参数
- learn() 里 LR 预热：前 200 步从 20%（6e-5）线性升到 100%（3e-4）
- 预热只在窗口内生效，结束后不干预（兼容 adaptive/fixed schedule）

### agent_ppo/feature/reward_process.py
- `_reward_correct_base_height`：只罚蹲低（`torch.clip(target-z, min=0)`），不罚站高
- `_reward_forward_velocity`：姿态门控 `gravity_xy/0.15`
- 新增方法：`_reward_energy`、`_reward_hip_to_default`、`_reward_trot_gait`、`_reward_foot_symmetry`、`_reward_max_foot_air_time`、`_reward_legs_distance`、`_reward_feet_regulation`、`_reward_feet_contact_forces`、`_reward_x_command_hip_regular`、`_reward_approach_goal`、`_reward_heading_velocity`、`_reward_navigation_time`、`_reward_termination`
- 所有 sensor 相关方法有安全降级（`getattr`/`hasattr` 返回零）

### agent_ppo/conf/track_nav.toml
- Track 导航备用（需切 `Config.CURRENT=NavConfig`，暂未使用）

### agent_ppo/conf/monitor_builder.py
- 5 个组 25 个面板：算法指标(4)、正向奖励(3)、步态质量(6)、安全能耗(9)、导航(3)

### 根目录
- `AGENTS.md`：项目上下文、关键规则、踩坑经验
- `current.md`：当前文件（每次改动覆写）

## 未改动的文件
- `agent_ppo/model/actor_critic.py`（原始 PPO Actor-Critic）
- `agent_ppo/feature/definition.py`（RolloutStorage）
- `agent_ppo/feature/policy_observation_process.py`（原始透传）
- `agent_ppo/feature/critic_observation_process.py`（原始透传）
- `agent_ppo/workflow/train_workflow.py`（原始训练循环）
- `agent_diy/` 下所有文件
- `tools/`、`kaiwudrl/`、`common_python/`（运行时框架，不在工作区）
