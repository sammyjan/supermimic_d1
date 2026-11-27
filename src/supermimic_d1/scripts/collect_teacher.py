"""Ablation arm A: collect world-model data with the NP3O (PPO) teacher.

Runs the existing ddc_ddt-new Isaac Gym training env, drives it with a trained
NP3O checkpoint, and records the mjlab-layout ``full_state`` transitions the
SuperMimic world model consumes:

    full_state = [root_pos(3), root_quat(4), qj(N), root_lin_vel_w(3),
                  root_ang_vel_w(3), vj(N)]

with wheel angles masked to 0 (ddc ``_get_observed_dof_pos`` convention) and
wheel velocities kept. Requires the GPU box with Isaac Gym and a checkpoint
from ``ddc_ddt-new`` (e.g. ``logs/d1h_flat/.../model_*.pt``).

NOTE: the Isaac Gym side must be run with the ddc_ddt-new repo on sys.path
(``--ddc-root``). This script never trains anything — it only records
(state, action) pairs produced by the frozen teacher.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("task", choices=("d1_flat", "d1h_flat"), help="ddc task name")
  parser.add_argument(
    "--ddc-root", type=Path, required=True, help="Path to the ddc_ddt-new repo"
  )
  parser.add_argument(
    "--checkpoint", type=Path, required=True,
    help="NP3O checkpoint (OnConstraintPolicyRunner save format)",
  )
  parser.add_argument("--num-envs", type=int, default=512)
  parser.add_argument("--steps", type=int, default=2000, help="env steps to collect")
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args()

  import torch  # noqa: PLC0415 — after isaacgym for import-order safety

  # --- ddc_ddt-new imports (Isaac Gym only). ---
  sys.path.insert(0, str(args.ddc_root.resolve()))

  from utils.task_registry import task_registry  # ddc_ddt-new

  env_cls, env_cfg, train_cfg = task_registry.get_cfgs(args.task)
  env_cfg.env.num_envs = args.num_envs
  train_cfg.runner.resume = True
  train_cfg.runner.resume_path = str(args.checkpoint)

  env = task_registry.make_env(args.task, env_cfg)
  runner = task_registry.make_alg_runner(env=env, cfg=train_cfg)
  policy = runner.get_inference_policy(device=env.device)

  from supermimic_d1.constants import (
    D1_WHEEL_JOINTS,
    D1H_WHEEL_JOINTS,
  )

  wheel_joint_names = D1_WHEEL_JOINTS if args.task == "d1_flat" else D1H_WHEEL_JOINTS

  # --- State extraction: ddc tensors -> mjlab full_state layout. ---
  dof_names = list(env.dof_names)  # Isaac Gym DOF order == URDF/MJCF order
  wheel_idx = [dof_names.index(n) for n in wheel_joint_names]
  name2idx = {n: i for i, n in enumerate(dof_names)}

  def full_state_from_ddc() -> np.ndarray:
    """(num_envs, 13 + 2N) float32, mjlab layout, wheel angles masked."""
    n = env.num_envs
    root_pos = env.root_states[:, 0:3] - env.env_origins[:, 0:3]
    root_quat = env.root_states[:, 3:7]
    dof_pos = env.dof_pos.clone()
    dof_pos[:, wheel_idx] = 0.0  # hide unbounded wheel angles
    # ddc root_states[7:10] / [10:13] are world-frame lin/ang velocities.
    root_lin_vel_w = env.root_states[:, 7:10]
    root_ang_vel_w = env.root_states[:, 10:13]
    dof_vel = env.dof_vel
    return torch.cat(
      [root_pos, root_quat, dof_pos, root_lin_vel_w, root_ang_vel_w, dof_vel],
      dim=-1,
    ).cpu().numpy()

  chunks: dict[str, list[np.ndarray]] = {
    "state": [], "action": [], "prev_action": [], "command": [],
    "terminated": [], "truncated": [],
  }
  # sim_ctx: world-model DR conditioning unknown on the Isaac Gym side; zeros
  # are safe (normalizer maps them to the DR-range mean once training resumes).
  zero_ctx = np.zeros((args.num_envs, 4), dtype=np.float32)

  obs_dict = env.reset()
  for _ in range(args.steps):
    obs = obs_dict["obs"] if isinstance(obs_dict, dict) else obs_dict
    critic_obs = (
      obs_dict.get("privileged_obs") if isinstance(obs_dict, dict) else None
    )
    prev_action_np = env.actions.cpu().numpy() if hasattr(env, "actions") else None
    with torch.inference_mode():
      actions = policy(obs.detach(), critic_obs)

    state_np = full_state_from_ddc()
    command_np = env.commands[:, :3].cpu().numpy()  # ddc: [vx, vy, wz]

    obs_dict, _rews, dones, extras = env.step(actions)
    time_outs = extras.get("time_outs")
    truncated = (
      time_outs.bool().cpu().numpy()
      if time_outs is not None
      else np.zeros(env.num_envs, dtype=bool)
    )
    terminated = dones.bool().cpu().numpy() & ~truncated

    chunks["state"].append(state_np)
    chunks["action"].append(actions.cpu().numpy())
    if prev_action_np is not None:
      chunks["prev_action"].append(prev_action_np)
    chunks["command"].append(command_np)
    chunks["terminated"].append(terminated)
    chunks["truncated"].append(truncated)
    chunks["sim_ctx_placeholder"] = [zero_ctx]

  out = {
    "state": np.concatenate(chunks["state"]),
    "action": np.concatenate(chunks["action"]),
    "prev_action": np.concatenate(chunks["prev_action"]),
    "command": np.concatenate(chunks["command"]).astype(np.float32),
    "terminated": np.concatenate(chunks["terminated"]),
    "truncated": np.concatenate(chunks["truncated"]),
  }
  args.output.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(args.output, **out)
  print(f"[INFO] Saved {out['state'].shape[0]} teacher transitions to {args.output}")


if __name__ == "__main__":
  main()
