"""Locomotion reward spec shared by the real env and the world-model env.

Ported from ddc_ddt-new ``d1_flat_config.py`` / ``d1h_flat_config.py`` reward
functions. The world-model env version (``locomotion_wm_reward``) is THE policy
training signal (BPTT); the real-env terms in ``sim_rewards.py`` mirror it for
data-collection logging and baseline comparison.

DDC convention kept: most penalties are gated by ``clamp(-g_b_z, 0, 1)`` so a
fallen robot stops accumulating them (they are then dominated by termination).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch


@dataclass
class LocoRewardCfg:
  """Per-robot reward weights and constants (ddc_ddt-new scales)."""

  weights: dict[str, float] = field(default_factory=dict)
  tracking_sigma: float = 0.25
  base_height_target: float = 0.435
  command_dependent_sigma: bool = True  # ddc d1h tracking sigma style
  upright_gate: bool = True  # multiply penalties by clamp(-g_z, 0, 1)


D1_REWARD_CFG = LocoRewardCfg(
  weights={
    "track_lin_vel": 2.0,
    "track_ang_vel": 1.0,
    "lin_vel_z": -2.0,
    "orientation": -1.0,
    "orientation_y": -10.0,
    "ang_vel_xy": -0.05,
    "base_height": -1.0,
    "action_rate": -0.01,
    "upward": 0.5,
    "dof_pos_limits": -10.0,
    "keep_still": -0.5,
  },
  base_height_target=0.45,
)

D1H_REWARD_CFG = LocoRewardCfg(
  weights={
    "track_lin_vel_x": 30.0,
    "track_lin_vel_y": 20.0,
    "track_ang_vel": 15.0,
    "lin_vel_z": -1.0,
    "orientation": -10.0,
    "ang_vel_xy": -0.05,
    "base_height": -10.0,
    "action_rate": -0.1,
    "upward": 2.0,
    "dof_pos_limits": 0.0,  # ddc d1h costs.pos_limit = 0
    "keep_still": -0.5,
  },
  base_height_target=0.435,
)


def _gate(g_b: torch.Tensor, enabled: bool) -> torch.Tensor:
  if not enabled:
    return torch.ones(g_b.shape[0], device=g_b.device)
  return torch.clamp(-g_b[..., 2], 0.0, 1.0)


def _tracking_sigma(error_cmd: torch.Tensor, base_sigma: float) -> torch.Tensor:
  """ddc d1h style command-magnitude-dependent sigma."""
  return base_sigma * (0.1 + error_cmd.abs()) / (0.25 + error_cmd.abs())


def locomotion_wm_reward(
  rep_state: torch.Tensor,
  joint_state: torch.Tensor,
  action: torch.Tensor,
  last_action: torch.Tensor,
  command: torch.Tensor,
  soft_joint_pos_limits: torch.Tensor,
  default_joint_pos: torch.Tensor,
  cfg: LocoRewardCfg,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
  """Per-env scalar locomotion reward from world-model state.

  ``rep_state`` layout (gencoord): ``[z(1), g_b(3), v_b(3), w_b(3), qj(N), vj(N)]``.
  ``command`` is the body-frame velocity command ``[vx_b, vy_b, wz_b]``.
  Returns ``(total_reward (E,), per-term dict)`` — all differentiable.
  """
  w = cfg.weights
  N = joint_state.shape[-1] // 2
  z = rep_state[..., 0]
  g_b = rep_state[..., 1:4]
  v_b = rep_state[..., 4:7]
  w_b = rep_state[..., 7:10]
  qj = rep_state[..., 10 : 10 + N]
  gate = _gate(g_b, cfg.upright_gate)

  terms: dict[str, torch.Tensor] = {}

  # --- Velocity tracking (ddc d1h style; d1 uses the same shape without the
  # per-axis split when lin_vel_y weight is absent). ---
  base_height_sigma = torch.clamp(z / cfg.base_height_target, 0.0, 1.0) + 0.2

  def _track(axis: int) -> torch.Tensor:
    err = torch.clamp(torch.square(command[..., axis] - v_b[..., axis]), 0.0, 1.0)
    if cfg.command_dependent_sigma:
      sigma = _tracking_sigma(command[..., axis], cfg.tracking_sigma)
    else:
      sigma = torch.full_like(err, cfg.tracking_sigma)
    return torch.exp(-err / sigma) * base_height_sigma

  if "track_lin_vel_x" in w:
    terms["track_lin_vel_x"] = _track(0)
  if "track_lin_vel_y" in w:
    terms["track_lin_vel_y"] = _track(1)
  if "track_lin_vel" in w:
    err = torch.sum(torch.square(command[..., :2] - v_b[..., :2]), dim=-1)
    terms["track_lin_vel"] = torch.exp(-err / cfg.tracking_sigma) * gate

  ang_err = torch.square(command[..., 2] - w_b[..., 2])
  if cfg.command_dependent_sigma:
    ang_sigma = _tracking_sigma(command[..., 2], cfg.tracking_sigma)
  else:
    ang_sigma = torch.full_like(ang_err, cfg.tracking_sigma)
  terms["track_ang_vel"] = torch.exp(-ang_err / ang_sigma) * base_height_sigma

  # --- Posture / stability penalties (gated, as in ddc). ---
  terms["lin_vel_z"] = gate * torch.square(v_b[..., 2])
  terms["orientation"] = gate * torch.sum(torch.square(g_b[..., :2]), dim=-1)
  if "orientation_y" in w:
    terms["orientation_y"] = gate * torch.square(g_b[..., 1])
  terms["ang_vel_xy"] = gate * torch.sum(torch.square(w_b[..., :2]), dim=-1)
  terms["base_height"] = gate * torch.square(z - cfg.base_height_target)
  terms["upward"] = 1.0 - torch.clamp(g_b[..., 2], -1.0, 1.0)

  # --- Smoothness / effort. ---
  terms["action_rate"] = gate * torch.sum(torch.square(action - last_action), dim=-1)

  # --- Joint limits (soft, matching ddc dof_pos_limits). ---
  lo, hi = soft_joint_pos_limits[..., 0], soft_joint_pos_limits[..., 1]
  out_of_limits = -(qj - lo).clamp(max=0.0) + (qj - hi).clamp(min=0.0)
  terms["dof_pos_limits"] = gate * torch.sum(out_of_limits, dim=-1)

  # --- Keep still at zero command (ddc keep_still). ---
  still = (torch.norm(command[..., :2], dim=-1) < 0.1).float()
  terms["keep_still"] = still * (1.0 + 10.0 * torch.norm(v_b[..., :2], dim=-1))

  total = torch.zeros_like(z)
  for name, value in terms.items():
    weight = w.get(name, 0.0)
    if weight != 0.0:
      total = total + weight * value
  return total, terms


def max_step_reward(cfg: LocoRewardCfg, step_dt: float) -> float:
  """Analytic per-step reward ceiling: sum of positive weights, dt-scaled."""
  return step_dt * sum(w for w in cfg.weights.values() if w > 0.0)


def upright_cos_threshold(limit_angle_deg: float = 70.0) -> float:
  """g_b_z below this value counts as fallen (mirrors mdp.bad_orientation)."""
  return -math.cos(math.radians(limit_angle_deg))
