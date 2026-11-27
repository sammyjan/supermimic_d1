"""Real-env (mjlab) reward terms mirroring the ddc_ddt-new locomotion rewards.

These run during world-model data collection; they are the same quantities as
``rewards/wm_rewards.py`` computed from simulator state, so collected returns
and imagined returns stay comparable. The world-model reward is the actual
training signal.
"""

from __future__ import annotations

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg

from supermimic_d1.rewards.wm_rewards import LocoRewardCfg, _gate, _tracking_sigma

_DEFAULT = SceneEntityCfg("robot")


def _robot(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg):
  return env.scene[asset_cfg.name]


def _cmd(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Body-frame velocity command ``[vx_b, vy_b, wz_b]``."""
  return env.command_manager.get_term(command_name).generated_commands  # type: ignore[attr-defined]


def _g_b(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  return _robot(env, asset_cfg).data.projected_gravity_b


def ddc_track_lin_vel_x(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  asset_cfg: SceneEntityCfg = _DEFAULT,
  cfg: LocoRewardCfg | None = None,
) -> torch.Tensor:
  cfg = cfg or LocoRewardCfg()
  robot = _robot(env, asset_cfg)
  v_b = robot.data.root_link_lin_vel_b
  z = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  sigma_flag = torch.clamp(z / cfg.base_height_target, 0.0, 1.0) + 0.2
  cmd = _cmd(env, command_name)
  err = torch.clamp(torch.square(cmd[:, 0] - v_b[:, 0]), 0.0, 1.0)
  sigma = _tracking_sigma(cmd[:, 0], cfg.tracking_sigma)
  return torch.exp(-err / sigma) * sigma_flag


def ddc_track_lin_vel_y(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  asset_cfg: SceneEntityCfg = _DEFAULT,
  cfg: LocoRewardCfg | None = None,
) -> torch.Tensor:
  cfg = cfg or LocoRewardCfg()
  robot = _robot(env, asset_cfg)
  v_b = robot.data.root_link_lin_vel_b
  z = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  sigma_flag = torch.clamp(z / cfg.base_height_target, 0.0, 1.0) + 0.2
  cmd = _cmd(env, command_name)
  err = torch.clamp(torch.square(cmd[:, 1] - v_b[:, 1]), 0.0, 1.0)
  sigma = _tracking_sigma(cmd[:, 1], cfg.tracking_sigma)
  return torch.exp(-err / sigma) * sigma_flag


def ddc_track_ang_vel(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  asset_cfg: SceneEntityCfg = _DEFAULT,
  cfg: LocoRewardCfg | None = None,
) -> torch.Tensor:
  cfg = cfg or LocoRewardCfg()
  robot = _robot(env, asset_cfg)
  w_b = robot.data.root_link_ang_vel_b
  z = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  sigma_flag = torch.clamp(z / cfg.base_height_target, 0.0, 1.0) + 0.2
  cmd = _cmd(env, command_name)
  err = torch.square(cmd[:, 2] - w_b[:, 2])
  sigma = _tracking_sigma(cmd[:, 2], cfg.tracking_sigma)
  return torch.exp(-err / sigma) * sigma_flag


def ddc_upward(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT
) -> torch.Tensor:
  return 1.0 - torch.clamp(_g_b(env, asset_cfg)[:, 2], -1.0, 1.0)


def ddc_orientation(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT,
  cfg: LocoRewardCfg | None = None,
) -> torch.Tensor:
  cfg = cfg or LocoRewardCfg()
  return _gate(_g_b(env, asset_cfg), cfg.upright_gate) * torch.sum(
    torch.square(_g_b(env, asset_cfg)[:, :2]), dim=1
  )


def ddc_orientation_y(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT,
  cfg: LocoRewardCfg | None = None,
) -> torch.Tensor:
  cfg = cfg or LocoRewardCfg()
  return _gate(_g_b(env, asset_cfg), cfg.upright_gate) * torch.square(
    _g_b(env, asset_cfg)[:, 1]
  )


def ddc_lin_vel_z(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT,
  cfg: LocoRewardCfg | None = None,
) -> torch.Tensor:
  cfg = cfg or LocoRewardCfg()
  v_b = _robot(env, asset_cfg).data.root_link_lin_vel_b
  return _gate(_g_b(env, asset_cfg), cfg.upright_gate) * torch.square(v_b[:, 2])


def ddc_ang_vel_xy(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT,
  cfg: LocoRewardCfg | None = None,
) -> torch.Tensor:
  cfg = cfg or LocoRewardCfg()
  w_b = _robot(env, asset_cfg).data.root_link_ang_vel_b
  return _gate(_g_b(env, asset_cfg), cfg.upright_gate) * torch.sum(
    torch.square(w_b[:, :2]), dim=1
  )


def ddc_base_height(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT,
  cfg: LocoRewardCfg | None = None,
) -> torch.Tensor:
  cfg = cfg or LocoRewardCfg()
  robot = _robot(env, asset_cfg)
  z = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  return _gate(_g_b(env, asset_cfg), cfg.upright_gate) * torch.square(
    z - cfg.base_height_target
  )


def ddc_keep_still(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  asset_cfg: SceneEntityCfg = _DEFAULT,
) -> torch.Tensor:
  v_b = _robot(env, asset_cfg).data.root_link_lin_vel_b
  cmd = _cmd(env, command_name)
  still = (torch.norm(cmd[:, :2], dim=1) < 0.1).float()
  return still * (1.0 + 10.0 * torch.norm(v_b[:, :2], dim=1))


def ddc_joint_vel_penalty(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT
) -> torch.Tensor:
  return torch.sum(torch.square(_robot(env, asset_cfg).data.joint_vel), dim=1)


def ddc_joint_acc_penalty(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT
) -> torch.Tensor:
  return torch.sum(torch.square(_robot(env, asset_cfg).data.joint_acc), dim=1)
