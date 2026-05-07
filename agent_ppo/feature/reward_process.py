# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
RewardProcess — custom reward processor.
RewardProcess — 自定义奖励处理器。

This file keeps the original two example rewards from agent_ppo plus adds
locomotion-quality and navigation rewards needed for the track-navigation stage.
本文件保留 agent_ppo 原有两个示例 reward，并追加导航训练所需的运动质量与导航 reward。

Other generic locomotion rewards (track_lin_vel_xy / joint_acc / action_rate, etc.)
are inherited from RewardProcessBase (see tools/base_env/base_reward.py).
Players only need to activate them in the TOML; no need to re-implement them here.
其余通用 locomotion reward 继承自 RewardProcessBase，
选手在 TOML 中激活即可，无需在此重复实现。
"""

import torch

from tools.base_env.base_reward import RewardProcessBase


class RewardProcess(RewardProcessBase):
    # =========================================================================
    # Original rewards from agent_ppo baseline (kept unchanged)
    # 来自 agent_ppo baseline 的原始 reward（保持不变）
    # =========================================================================

    def _reward_reach_goal(self, threshold: float = 0.6):
        """Reward for reaching the maze exit (returns 1.0 when distance < 0.6 m).
        到达迷宫出口奖励（distance < 0.6 m 时返回 1.0）。

        Note:
            The threshold must match the threshold of _goal_reached_termination
            in tools/unitree_rl_lab/.../velocity_env_cfg.py (currently 0.6 m),
            otherwise a "termination-reward dead zone" will appear.
            threshold 必须与 velocity_env_cfg.py 中 _goal_reached_termination
            的 threshold 一致（当前 0.6 m），否则会产生"终止-奖励死区"。
        """
        if not hasattr(self.env, "goal_positions") or self.env.goal_positions is None:
            return torch.zeros(self.env.num_envs, device=self.env.device)

        robot = self._get_robot_asset()
        robot_pos = robot.data.root_pos_w[:, :2]
        goal_pos = self.env.goal_positions[:, :2]
        dist = torch.norm(goal_pos - robot_pos, dim=1)
        return (dist < threshold).float()

    def _reward_forward_velocity(self):
        """Forward velocity reward: x-direction velocity in the robot body frame.
        前向速度奖励：机器人本体坐标系下 x 方向速度（越大越好）。
        """
        robot = self._get_robot_asset()
        return robot.data.root_lin_vel_b[:, 0]

    # =========================================================================
    # Navigation-specific rewards (activated in track_nav TOML only)
    # 导航专用 reward（仅在 track_nav TOML 中激活）
    # =========================================================================

    def _reward_termination(self):
        """Penalize real failures (terminated AND NOT timed-out AND NOT goal-reached).

        惩罚真正的失败（被终止且非超时截断且非到达目标）。

        Returns:
            Float tensor (num_envs,): 1.0 for real failures, 0.0 otherwise.
        """
        term_mgr = self.env.termination_manager
        failure = term_mgr.terminated & ~term_mgr.time_outs

        if "goal_reached" in term_mgr.active_terms:
            goal_done = term_mgr.get_term("goal_reached")
            failure = failure & ~goal_done

        return failure.float()

    def _reward_feet_stumble(self):
        """Penalize feet hitting vertical surfaces (stair edges, walls).

        惩罚脚撞到垂直面。阈值 5× 对齐 legged_gym 原版。
        """
        sensor_cfg = self._get_foot_sensor_cfg()
        contact_sensor = self.env.scene.sensors[sensor_cfg.name]

        forces_z = torch.abs(contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2])
        forces_xy = torch.linalg.norm(contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :2], dim=2)

        return torch.any(forces_xy > 5 * forces_z, dim=1).float()

    def _reward_obstacle_evasion(
        self,
        command_name: str = "base_velocity",
        obstacle_threshold: float = -0.3,
        near_x_end: int = 10,
        body_y_start: int = 3,
        body_y_end: int = 13,
        turn_std: float = 0.5,
    ):
        """Penalize forward-blocked path when robot is not actively turning.

        惩罚前方被障碍阻挡时未主动转向。
        """
        asset = self._get_robot_asset()
        sensor = self.env.scene.sensors["height_scanner"]

        scan = sensor.data.pos_w[:, 2:3] - sensor.data.ray_hits_w[..., 2]
        grid = scan.view(self.env.num_envs, 16, 16)

        window = grid[:, body_y_start:body_y_end, :near_x_end]

        col_blocked = (window < obstacle_threshold).any(dim=-1).float()
        blocked = col_blocked.mean(dim=-1)

        yaw_rate = torch.abs(asset.data.root_ang_vel_b[:, 2])
        not_evading = torch.exp(-yaw_rate / turn_std)

        cmd = self.env.command_manager.get_command(command_name)
        has_fwd_cmd = (cmd[:, 0] > 0.05).float()

        return blocked * not_evading * has_fwd_cmd

    def _reward_navigation_time(self):
        """Per-step penalty to encourage fast navigation.

        每步固定惩罚，鼓励快速到达出口。
        """
        return torch.ones(self.env.num_envs, device=self.env.device)
