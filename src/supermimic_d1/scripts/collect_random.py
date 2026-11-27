"""Collect world-model training data in the mjlab env WITHOUT a teacher.

Two behaviour modes (ablation arm B):
- ``random``   — uniform random actions (covers the state space broadly).
- ``scripted`` — alternating stand / spin-in-place phases with small random
  leg jitter (covers near-standing dynamics the random policy leaves fast).

Writes transitions matching the runner's replay-buffer schema to ``.pt``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mjlab.tasks  # noqa: F401
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper

import supermimic_d1  # noqa: F401  (registers tasks)
from supermimic_d1.constants import D1_CMD_RANGES, D1H_CMD_RANGES
from supermimic_d1.tasks.env_cfgs import d1_flat_env_cfg, d1h_flat_env_cfg

TASK_CFGS = {
  "D1-Flat-Velocity": (d1_flat_env_cfg, D1_CMD_RANGES, 16),
  "D1H-Flat-Velocity": (d1h_flat_env_cfg, D1H_CMD_RANGES, 8),
}


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("task", choices=sorted(TASK_CFGS))
  parser.add_argument("--mode", choices=("random", "scripted"), default="random")
  parser.add_argument("--num-envs", type=int, default=512)
  parser.add_argument("--steps", type=int, default=2000, help="env steps to collect")
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--device", default="cuda:0")
  args = parser.parse_args()

  cfg_factory, cmd_ranges, num_actions = TASK_CFGS[args.task]
  env_cfg = cfg_factory(play=False)
  env_cfg.scene.num_envs = args.num_envs
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=args.device))

  fields: dict[str, list[torch.Tensor]] = {
    "state": [], "action": [], "prev_action": [], "command": [],
    "terminated": [], "truncated": [], "sim_ctx": [],
  }

  obs, _ = env.reset()
  device = args.device
  command_term = env.unwrapped.command_manager.get_term("twist")
  sim_ctx_read = None  # imported lazily to avoid a hard supermimic dep at parse time
  from supermimic.sim_context import SimContext

  sim_ctx_read = SimContext.from_env(env.unwrapped)

  phase_len = 100  # scripted-mode phase length in steps
  for t in range(args.steps):
    if args.mode == "random":
      actions = torch.rand(args.num_envs, num_actions, device=device) * 2.0 - 1.0
    else:
      phase = (t // phase_len) % 4
      if phase == 0:  # stand still: force zero commands (no set_command API)
        command_term._commands.zero_()  # noqa: SLF001
      actions = (
        torch.rand(args.num_envs, num_actions, device=device) * 2.0 - 1.0
      ) * 0.2

    curr_states = obs["full_state"].to(device)
    prev_action = env.unwrapped.action_manager.action.clone()
    command = command_term.generated_commands.to(device).clone()
    sim_ctx = sim_ctx_read.read(env.unwrapped)

    next_obs, _rewards, dones, extras = env.step(actions)
    truncated = extras.get(
      "time_outs", torch.zeros(args.num_envs, dtype=torch.bool, device=device)
    )
    terminated = dones.bool() & ~truncated

    fields["state"].append(curr_states.cpu())
    fields["action"].append(actions.cpu())
    fields["prev_action"].append(prev_action.cpu())
    fields["command"].append(command.cpu())
    fields["terminated"].append(terminated.cpu())
    fields["truncated"].append(truncated.cpu())
    fields["sim_ctx"].append(sim_ctx.cpu())
    obs = next_obs

  data = {k: torch.cat(v, dim=0) for k, v in fields.items()}
  args.output.parent.mkdir(parents=True, exist_ok=True)
  torch.save(data, args.output)
  n = data["state"].shape[0]
  print(f"[INFO] Saved {n} transitions to {args.output}")


if __name__ == "__main__":
  main()
