"""Train D1/D1H locomotion policies with the SuperMimic world-model + BPTT method.

Usage (from the repo root, with the supermimic uv environment):

    uv run src/supermimic_d1/scripts/train.py D1H-Flat-Velocity \
      --runner.run_name my-experiment \
      --data data/d1h_teacher.pt data/d1h_random.pt
"""

from __future__ import annotations

from dataclasses import dataclass

import mjlab  # noqa: F401  (TYRO_FLAGS)
import mjlab.tasks  # noqa: F401
import torch
import tyro
from mjlab.tasks.registry import list_tasks, load_env_cfg

import supermimic_d1  # noqa: F401  (registers the D1/D1H tasks)
from supermimic_d1.runners.d1_runner import D1LocoRunnerCfg, D1LocomotionRunner
from supermimic_d1.rewards.wm_rewards import D1H_REWARD_CFG, D1_REWARD_CFG

# Per-task wiring: env cfg factory, WM-env reward config, default device hints.
TASK_TABLE = {
  "D1-Flat-Velocity": {"reward_cfg": D1_REWARD_CFG},
  "D1H-Flat-Velocity": {"reward_cfg": D1H_REWARD_CFG},
}


@dataclass
class TrainConfig:
  runner: D1LocoRunnerCfg
  num_envs: int = 4096
  device: str | None = None
  data: tuple[str, ...] = ()
  """Offline transition files to preload (teacher / random collection)."""
  wm_path: str | None = None
  """Warm-start the world model from a previous ``world_model.pt``."""


def main() -> None:
  all_tasks = [t for t in list_tasks() if t in TASK_TABLE]
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )
  args = tyro.cli(
    TrainConfig,
    args=remaining_args,
    default=TrainConfig(runner=D1LocoRunnerCfg()),
    config=mjlab.TYRO_FLAGS,
  )

  device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  print(f"[INFO] Task: {chosen_task}, device: {device}")

  env_cfg = load_env_cfg(chosen_task, play=False)
  env_cfg.scene.num_envs = args.num_envs
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper

  env = RslRlVecEnvWrapper(
    ManagerBasedRlEnv(cfg=env_cfg, device=device)
  )

  runner = D1LocomotionRunner(
    env=env,
    cfg=args.runner,
    task_id=chosen_task,
    reward_cfg=TASK_TABLE[chosen_task]["reward_cfg"],
    device=device,
  )

  if args.wm_path:
    bundle = torch.load(args.wm_path, map_location=device)
    runner.dynamics.load_state_dict(bundle["dynamics"])
    runner.sim_context.load_state_dict(bundle["sim_context"])
    print(f"[INFO] Loaded world model from {args.wm_path}")

  for path in args.data:
    runner.preload_buffer(torch.load(path, map_location=device))

  runner.run()


if __name__ == "__main__":
  main()
