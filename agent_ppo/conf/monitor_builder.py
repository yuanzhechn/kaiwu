#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""

from kaiwudrl.common.monitor.monitor_config_builder import MonitorConfigBuilder


def build_monitor():
    monitor = MonitorConfigBuilder()

    config_dict = (
        monitor.title("四足机器人导航")
        # ==============================================================
        # Group 1: Algorithm training loss metrics
        # ==============================================================
        .add_group(group_name="算法指标", group_name_en="algorithm")
        .add_panel(name="总损失", name_en="total_loss", type="line")
            .add_metric(metrics_name="total_loss", expr="avg(total_loss{})")
            .end_panel()
        .add_panel(name="价值损失", name_en="value_loss", type="line")
            .add_metric(metrics_name="value_loss", expr="avg(value_loss{})")
            .end_panel()
        .add_panel(name="策略损失", name_en="policy_loss", type="line")
            .add_metric(metrics_name="policy_loss", expr="avg(policy_loss{})")
            .end_panel()
        .add_panel(name="熵损失", name_en="entropy_loss", type="line")
            .add_metric(metrics_name="entropy_loss", expr="avg(entropy_loss{})")
            .end_panel()
        .end_group()
        # ==============================================================
        # Group 2: 速度 + 抬腿 正向奖励
        # ==============================================================
        .add_group(group_name="正向奖励", group_name_en="positive_reward")
        .add_panel(name="线速度跟踪", name_en="reward_track_lin_vel_xy", type="line")
            .add_metric(metrics_name="reward_track_lin_vel_xy",
                        expr="avg(reward_track_lin_vel_xy{})")
            .end_panel()
        .add_panel(name="前向速度", name_en="reward_forward_velocity", type="line")
            .add_metric(metrics_name="reward_forward_velocity",
                        expr="avg(reward_forward_velocity{})")
            .end_panel()
        .add_panel(name="足端腾空", name_en="reward_feet_air_time", type="line")
            .add_metric(metrics_name="reward_feet_air_time",
                        expr="avg(reward_feet_air_time{})")
            .end_panel()
        .end_group()
        # ==============================================================
        # Group 3: 步态质量惩罚
        # ==============================================================
        .add_group(group_name="步态质量", group_name_en="gait_quality")
        .add_panel(name="对称方差", name_en="reward_air_time_variance_penalty", type="line")
            .add_metric(metrics_name="reward_air_time_variance_penalty",
                        expr="avg(reward_air_time_variance_penalty{})")
            .end_panel()
        .add_panel(name="最大腾空时间", name_en="reward_max_foot_air_time", type="line")
            .add_metric(metrics_name="reward_max_foot_air_time",
                        expr="avg(reward_max_foot_air_time{})")
            .end_panel()
        .add_panel(name="足端对称", name_en="reward_foot_symmetry", type="line")
            .add_metric(metrics_name="reward_foot_symmetry",
                        expr="avg(reward_foot_symmetry{})")
            .end_panel()
        .add_panel(name="Trot步态", name_en="reward_trot_gait", type="line")
            .add_metric(metrics_name="reward_trot_gait",
                        expr="avg(reward_trot_gait{})")
            .end_panel()
        .add_panel(name="髋对称", name_en="reward_x_command_hip_regular", type="line")
            .add_metric(metrics_name="reward_x_command_hip_regular",
                        expr="avg(reward_x_command_hip_regular{})")
            .end_panel()
        .add_panel(name="绊倒惩罚", name_en="reward_feet_stumble", type="line")
            .add_metric(metrics_name="reward_feet_stumble",
                        expr="avg(reward_feet_stumble{})")
            .end_panel()
        .end_group()
        # ==============================================================
        # Group 4: 安全 + 能耗 惩罚
        # ==============================================================
        .add_group(group_name="安全与能耗", group_name_en="safety_energy")
        .add_panel(name="非脚掌接触", name_en="reward_undesired_contacts", type="line")
            .add_metric(metrics_name="reward_undesired_contacts",
                        expr="avg(reward_undesired_contacts{})")
            .end_panel()
        .add_panel(name="躯干姿态", name_en="reward_flat_orientation", type="line")
            .add_metric(metrics_name="reward_flat_orientation",
                        expr="avg(reward_flat_orientation{})")
            .end_panel()
        .add_panel(name="竖直跳动", name_en="reward_lin_vel_z", type="line")
            .add_metric(metrics_name="reward_lin_vel_z",
                        expr="avg(reward_lin_vel_z{})")
            .end_panel()
        .add_panel(name="身体高度", name_en="reward_correct_base_height", type="line")
            .add_metric(metrics_name="reward_correct_base_height",
                        expr="avg(reward_correct_base_height{})")
            .end_panel()
        .add_panel(name="关节力矩", name_en="reward_joint_torques", type="line")
            .add_metric(metrics_name="reward_joint_torques",
                        expr="avg(reward_joint_torques{})")
            .end_panel()
        .add_panel(name="能耗", name_en="reward_energy", type="line")
            .add_metric(metrics_name="reward_energy",
                        expr="avg(reward_energy{})")
            .end_panel()
        .add_panel(name="关节加速度", name_en="reward_joint_acc", type="line")
            .add_metric(metrics_name="reward_joint_acc",
                        expr="avg(reward_joint_acc{})")
            .end_panel()
        .add_panel(name="动作频率", name_en="reward_action_rate", type="line")
            .add_metric(metrics_name="reward_action_rate",
                        expr="avg(reward_action_rate{})")
            .end_panel()
        .add_panel(name="髋关节偏离", name_en="reward_hip_to_default", type="line")
            .add_metric(metrics_name="reward_hip_to_default",
                        expr="avg(reward_hip_to_default{})")
            .end_panel()
        .end_group()
        # ==============================================================
        # Group 5: 导航奖励
        # ==============================================================
        .add_group(group_name="导航奖励", group_name_en="navigation")
        .add_panel(name="接近目标", name_en="reward_approach_goal", type="line")
            .add_metric(metrics_name="reward_approach_goal",
                        expr="avg(reward_approach_goal{})")
            .end_panel()
        .add_panel(name="到达目标", name_en="reward_reach_goal", type="line")
            .add_metric(metrics_name="reward_reach_goal",
                        expr="avg(reward_reach_goal{})")
            .end_panel()
        .add_panel(name="避障", name_en="reward_obstacle_evasion", type="line")
            .add_metric(metrics_name="reward_obstacle_evasion",
                        expr="avg(reward_obstacle_evasion{})")
            .end_panel()
        .end_group()
        .build()
    )
    return config_dict
