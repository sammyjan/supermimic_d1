"""Differentiable world-model env for D1/D1H locomotion (no mocap).

Replaces supermimic's motion-tracking ``WorldModelEnv``:

- Goal: body-frame velocity command ``[vx_b, vy_b, wz_b]`` sampled by the real
  env at reset and carried through the replay buffer (``command`` field).
- Reward: ``rewards/wm_rewards.py`` locomotion terms on the imagined state.
- Termination: soft probability from base height + upright tilt (mirrors the
  real env's ``bad_orientation`` / ``base_too_low`` rules).
"""

from __future__ import annotations

import torch
from tensordict import TensorDict

from supermimic.tasks.task_spec import TaskSpec, build_actor_obs_td

from supermimic_d1.rewards.wm_rewards import (
  LocoRewardCfg,
  locomotion_wm_reward,
  upright_cos_threshold,
)

_FALL_ANGLE = upright_cos_threshold(70.0)  # g_b_z above this = fallen


class LocomotionWorldModelEnv:
  """Differentiable world-model env for velocity-controlled locomotion.

  Observations: sensor ``history`` (B, H, sensor_dim), privileged ``critic``
  (= rep_state + goal + sim_ctx) and one ``goal_velocity`` tensor (B, 3).
  State lives only between ``reset()`` and successive ``step()`` calls.
  """

  def __init__(
    self,
    dynamics,  # supermimic.models.Dynamics
    representation,  # supermimic_d1.representations.D1GenCoordRepresentation
    env,  # mjlab RslRlVecEnvWrapper
    task_specs: list[TaskSpec],
    history_length: int,
    termination_softness: float,
    reward_cfg: LocoRewardCfg,
  ) -> None:
    if task_specs[0].name != "velocity":
      raise ValueError("task_specs[0] must be the velocity task")
    self.dynamics = dynamics
    self.representation = representation
    self.task_specs = task_specs
    self.history_length = history_length
    self.reward_cfg = reward_cfg

    from supermimic_d1.rewards.wm_rewards import max_step_reward as _max_step_reward

    self.max_step_reward = _max_step_reward(reward_cfg, env.unwrapped.step_dt)

    if termination_softness <= 0.0:
      raise ValueError(
        f"termination_softness must be positive, got {termination_softness}"
      )
    self._termination_softness = termination_softness

    robot = env.unwrapped.scene["robot"]
    self._soft_joint_pos_limits = robot.data.soft_joint_pos_limits[0].to(
      next(dynamics.parameters()).device
    )
    self._default_joint_pos = robot.data.default_joint_pos[0].to(
      self._soft_joint_pos_limits.device
    )
    # Base height termination threshold matches the env cfg (0.15 m).
    self._min_base_height = 0.15
    # Height slack scaled like the tracking thresholds.
    self._height_threshold = 0.25

  # ------------------------------------------------------------------
  # State machine
  # ------------------------------------------------------------------

  def reset(self, batch: TensorDict) -> TensorDict:
    full_states = batch["state"]
    self.aux_state = self.representation.extract_aux_state(full_states).detach()
    self.rep_state = self.representation.represent(full_states).detach()
    self.joint_state = self.representation.joint_state(self.rep_state)
    self.last_actions = batch["prev_action"].detach()
    self.sim_ctx = batch["sim_ctx"]
    self.commands = batch["command"].detach()
    if self.history_length > 1:
      self._past_sensors = self._warmstart_past_sensors(batch)
    self._latest_sensor = self._synth_sensor()
    return self.get_observations()

  def step(
    self, actions: torch.Tensor
  ) -> tuple[TensorDict, torch.Tensor, torch.Tensor]:
    self.aux_state, self.rep_state = self.dynamics(
      self.rep_state, actions, self.aux_state, self.sim_ctx
    )
    self.joint_state = self.representation.joint_state(self.rep_state)

    rewards = locomotion_wm_reward(
      self.rep_state,
      self.joint_state,
      actions,
      self.last_actions,
      self.commands,
      self._soft_joint_pos_limits,
      self._default_joint_pos,
      self.reward_cfg,
    )[0]
    term_prob = self._compute_term_prob()
    self.last_actions = actions

    if self.history_length > 1:
      self._past_sensors = torch.cat(
        [self._past_sensors[:, 1:], self._latest_sensor.unsqueeze(1)], dim=1
      )
    self._latest_sensor = self._synth_sensor()

    return self.get_observations(), rewards, term_prob

  def _synth_sensor(self) -> torch.Tensor:
    return self.representation.compute_actor_sensor(
      self.rep_state,
      self.sim_ctx,
      aux_state=self.aux_state,
      joint_state=self.joint_state,
      last_action=self.last_actions,
      noisy=True,
    )

  def get_observations(self) -> TensorDict:
    history = self._latest_sensor.unsqueeze(1)
    if self.history_length > 1:
      history = torch.cat([self._past_sensors, history], dim=1)
    goal = self._task_goal_obs()
    critic = torch.cat([self.rep_state, goal, self.sim_ctx], dim=-1)
    return build_actor_obs_td({"velocity": goal}, history, critic)

  def _task_goal_obs(self) -> torch.Tensor:
    return self.commands

  # ------------------------------------------------------------------
  # Soft termination: height + tilt, mirroring the real env's rules
  # ------------------------------------------------------------------

  def _compute_term_prob(self) -> torch.Tensor:
    z = self.rep_state[..., 0]
    g_b = self.rep_state[..., 1:4]
    # Height error relative to the standing band [min, min + threshold].
    height_err = torch.clamp(
      self._min_base_height + self._height_threshold - z, min=0.0
    ) / self._height_threshold
    # Tilt: g_b_z rises toward 0 as the robot tips over (upright = -1).
    tilt_err = torch.clamp(g_b[..., 2] - _FALL_ANGLE, min=0.0) / abs(_FALL_ANGLE)
    normalized_error = torch.maximum(height_err, tilt_err)
    return torch.sigmoid((normalized_error - 1.0) / self._termination_softness)

  def _warmstart_past_sensors(self, batch: TensorDict) -> torch.Tensor:
    noisy = self.representation.add_proprio_noise(batch["sensor_window"][:, :-1])
    pad = batch["pad_mask"][:, :-1]
    first_real = (~pad).int().argmax(dim=1)
    shared = noisy[torch.arange(len(noisy), device=noisy.device), first_real]
    return torch.where(pad.unsqueeze(-1), shared.unsqueeze(1), noisy)


def sample_loco_start(
  buffer, history_length: int, batch_size: int
) -> TensorDict:
  """Start states for :meth:`LocomotionWorldModelEnv.reset` (buffer sampled)."""
  if history_length == 1:
    return buffer.sample(1, batch_size).squeeze(1)
  window, padded = buffer.sample_causal(history_length, batch_size)
  return window[:, -1].set("sensor_window", window["actor_obs"]).set(
    "pad_mask", padded
  )
