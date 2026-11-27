"""GenCoord representation without motion-tracking dependencies.

GenCoordRepresentation.bind normally pulls the motion command's forward
kinematics (used only by ``world_frame_bodies`` for the tracking reward).
D1/D1H locomotion never calls that path, so we bind without a motion command.
"""

from __future__ import annotations

import torch

from supermimic.representations import (
  GenCoordRepresentation,
  StateRepresentation,
)


class D1GenCoordRepresentation(GenCoordRepresentation):
  """GenCoord representation bound to a locomotion env (no mocap FK).

  ``world_frame_bodies`` is intentionally unsupported: the D1/D1H locomotion
  reward operates on root + joint states only (see rewards/wm_rewards.py).
  """

  def bind(self, env, sim_context) -> None:  # type: ignore[no-untyped-def]
    # StateRepresentation.bind: resolve soft joint pos limits only.
    StateRepresentation.bind(self, env, sim_context)

  def world_frame_bodies(self, aux_state, rep_state):  # type: ignore[no-untyped-def]
    raise RuntimeError(
      "D1GenCoordRepresentation does not support per-body forward kinematics; "
      "locomotion rewards must not call world_frame_bodies."
    )

  def joint_state(self, rep_state: torch.Tensor) -> torch.Tensor:
    # Same layout as the parent: qj, vj are the last 2N channels.
    n = self.num_joints
    return rep_state[..., -2 * n :]
