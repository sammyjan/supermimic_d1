"""Evaluate a trained D1/D1H actor in the real mjlab env.

Reports per-command tracking error. Requires a display for the viewer (or run
headless by passing --headless to skip rendering).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mjlab.tasks  # noqa: F401
import torch
from tensordict import TensorDict
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper

import supermimic_d1  # noqa: F401  (registers tasks)
from supermimic.models import MultiEncoderAE
from supermimic_d1.constants import D1_CMD_RANGES, D1H_CMD_RANGES
from supermimic_d1.tasks.env_cfgs import d1_flat_env_cfg, d1h_flat_env_cfg
from supermimic_d1.tasks.task_spec import resolve_loco_task_specs

TASK_INFO = {
  "D1-Flat-Velocity": (d1_flat_env_cfg, D1_CMD_RANGES, 16),
  "D1H-Flat-Velocity": (d1h_flat_env_cfg, D1H_CMD_RANGES, 8),
}


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("task", choices=sorted(TASK_INFO))
  parser.add_argument("--actor", type=Path, required=True, help="actor.pt path")
  parser.add_argument("--num-envs", type=int, default=16)
  parser.add_argument("--steps", type=int, default=500)
  parser.add_argument("--device", default="cuda:0")
  args = parser.parse_args()

  cfg_factory, cmd_ranges, num_actions = TASK_INFO[args.task]
  env_cfg = cfg_factory(play=True)
  env_cfg.scene.num_envs = args.num_envs
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=args.device))

  task_specs = resolve_loco_task_specs(
    {k: tuple(v) for k, v in cmd_ranges.items()}
  )
  obs, _ = env.reset()
  obs_dim = obs["actor"].shape[-1]
  actor = MultiEncoderAE(
    obs_dim=obs_dim,
    action_dim=env.num_actions,
    task_specs=task_specs,
    slot_mix={"velocity": 1.0},
    latent_dim=32,
    hidden_dims=(2048, 1024, 512, 256),
    latent_bc_weight=0.0,
    history_length=1,
  ).to(args.device)
  actor.load_state_dict(torch.load(args.actor, map_location=args.device))
  actor.eval()

  command_term = env.unwrapped.command_manager.get_term("twist")
  errors = []
  with torch.inference_mode():
    for _ in range(args.steps):
      sensor = obs["actor"].to(args.device)
      goal = command_term.generated_commands.to(args.device)
      actions = actor(
        TensorDict(
          {"history": sensor.unsqueeze(1), "goal_velocity": goal},
          batch_size=[sensor.shape[0]],
          device=args.device,
        )
      )
      obs, rewards, dones, _ = env.step(actions)
      v_b = env.unwrapped.scene["robot"].data.root_link_lin_vel_b
      errors.append(
        (goal[:, :2] - v_b[:, :2]).norm(dim=-1).cpu()
      )
      if dones.any():
        obs, _ = env.reset()

  err = torch.cat(errors)
  print(f"[INFO] Mean lin-vel tracking error: {err.mean():.3f} m/s "
        f"(p90 {err.quantile(0.9):.3f})")


if __name__ == "__main__":
  main()
