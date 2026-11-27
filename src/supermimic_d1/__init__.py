"""supermimic_d1: SuperMimic world-model + BPTT locomotion training for D1/D1H."""

import mjlab.tasks  # noqa: F401  (registers the stock mjlab tasks)
from mjlab.tasks.registry import load_rl_cfg, register_mjlab_task

from supermimic_d1.tasks.env_cfgs import d1_flat_env_cfg, d1h_flat_env_cfg

_VELOCITY_TASK_ID = "Mjlab-Velocity-Flat-Unitree-G1"

for _task_id, _cfg_fn in (
  ("D1-Flat-Velocity", d1_flat_env_cfg),
  ("D1H-Flat-Velocity", d1h_flat_env_cfg),
):
  try:
    register_mjlab_task(
      task_id=_task_id,
      env_cfg=_cfg_fn(),
      play_env_cfg=_cfg_fn(play=True),
      rl_cfg=load_rl_cfg(_VELOCITY_TASK_ID),
    )
  except ValueError:
    pass  # already registered
