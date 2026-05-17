#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright (c) 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Monitor panels for PPO locomotion training.
"""

from kaiwudrl.common.monitor.monitor_config_builder import MonitorConfigBuilder


def _line_panel(builder, name, key):
    return (
        builder.add_panel(name=name, name_en=key, type="line")
        .add_metric(metrics_name=key, expr=f"avg({key}{{}})")
        .end_panel()
    )


def build_monitor():
    monitor = MonitorConfigBuilder()

    config = monitor.title("Go2 standard locomotion")

    config = config.add_group(group_name="Algorithm", group_name_en="algorithm")
    for name, key in (
        ("Total loss", "total_loss"),
        ("Value loss", "value_loss"),
        ("Policy loss", "policy_loss"),
        ("Entropy loss", "entropy_loss"),
        ("Learning rate", "learning_rate"),
        ("Approx KL", "approx_kl"),
        ("Clip fraction", "clip_fraction"),
        ("Grad norm", "grad_norm"),
        ("Explained variance", "explained_variance"),
        ("Action std mean", "action_std_mean"),
        ("Action std min", "action_std_min"),
        ("Action std max", "action_std_max"),
    ):
        config = _line_panel(config, name, key)
    config = config.end_group()

    config = config.add_group(group_name="Platform score", group_name_en="reward_score")
    for name, key in (
        ("Total score", "total_score"),
        ("Forward score", "forward_score"),
        ("Time score", "step_score"),
        ("Pose score", "pose_score"),
        ("Energy score", "energy_score"),
        ("Completed count", "completed_count"),
        ("Abnormal count", "abnormal_count"),
        ("Timeout count", "timeout_count"),
        ("Average steps", "step_avg"),
    ):
        config = _line_panel(config, name, key)
    config = config.end_group()

    config = config.add_group(group_name="Reward", group_name_en="reward")
    for name, key in (
        ("Velocity tracking", "reward_track_lin_vel_xy"),
        ("Yaw tracking", "reward_track_ang_vel_z"),
        ("Forward velocity", "reward_forward_velocity"),
        ("Forward progress", "reward_standard_forward_progress"),
        ("Time pressure", "reward_standard_time_pressure"),
        ("Pose quality", "reward_platform_pose_quality"),
        ("Pose deviation", "reward_platform_pose_deviation"),
        ("Energy", "reward_energy"),
        ("Navigation time", "reward_navigation_time"),
        ("Flat orientation", "reward_flat_orientation"),
        ("Base height", "reward_correct_base_height"),
        ("Action rate", "reward_action_rate"),
        ("Joint torques", "reward_joint_torques"),
        ("Joint acceleration", "reward_joint_acc"),
        ("Feet air time", "reward_feet_air_time"),
        ("Air-time variance", "reward_air_time_variance_penalty"),
        ("Max foot air time", "reward_max_foot_air_time"),
        ("Foot symmetry", "reward_foot_symmetry"),
        ("Contact forces", "reward_feet_contact_forces"),
        ("Termination", "reward_termination"),
    ):
        config = _line_panel(config, name, key)
    config = config.end_group()

    return config.build()
