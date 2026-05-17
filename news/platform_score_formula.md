# 平台最终评分公式

来源：`tools/base_env/base_scorer.py`

## Standard

```text
total_score
= 0.4 * forward_score
 + 0.2 * time_score
 + 0.2 * energy_score
 + 0.2 * pose_score
```

### 子分

```text
forward_score = min(d_forward / L_forward_score, 1.0) * 100
```

其中：

```text
d_forward = max_episode(||current_xy - episode_start_xy||_2)
```

```text
time_score = max(0, 1 - traverse_step / max_steps) * 100
```

仅在首次走穿后生效；未走穿则 `time_score = 0`。

```text
pose_score = 100 * exp(-5 * mean_pose_deviation)
```

```text
mean_pose_deviation = episode_mean(|roll| + |pitch|)
```

```text
energy_score = 100 * exp(-0.01 * mean_energy)
```

```text
mean_energy = episode_mean(sum(|joint_vel| * |applied_torque|))
```

## Track

```text
total_score
= completion_coeff
 * (0.4 * time_score + 0.4 * pose_score + 0.2 * energy_score)
```

### 完成系数

```text
completion_coeff = 1  if goal_reached
completion_coeff = 0  otherwise
```

### 子分

```text
time_score = max(0, 1 - actual_steps / max_steps) * 100
```

```text
pose_score = 100 * exp(-5 * mean_pose_deviation)
```

```text
mean_pose_deviation = episode_mean(|roll| + |pitch|)
```

```text
energy_score = 100 * exp(-0.01 * mean_energy)
```

```text
mean_energy = episode_mean(sum(|joint_vel| * |applied_torque|))
```

## 说明

- `pose_score` 和 `energy_score` 是平台最终评分，不是训练 reward。
- `BaseScorer` 里还会按 `terrain_type`、`terrain_type_l{level}`、`track_l{col}` 维度分别输出同样的指标。
- `standard` 的 `forward_score` 是前进距离分，`track` 不使用它。
