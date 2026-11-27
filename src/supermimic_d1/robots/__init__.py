"""mjlab EntityCfg builders for D1 and D1H, following the G1 asset_zoo pattern."""

from __future__ import annotations

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg, BuiltinVelocityActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

from .constants import (
  D1_ACTION_SCALE,
  D1_DEFAULT_JOINT_POS,
  D1_INIT_POS,
  D1_WHEEL_JOINTS,
  D1H_ACTION_SCALE,
  D1H_DEFAULT_JOINT_POS,
  D1H_INIT_POS,
  HIP_SCALE_REDUCTION,
  LEG_DAMPING,
  LEG_EFFORT_LIMIT,
  LEG_STIFFNESS,
  WHEEL_DAMPING,
  WHEEL_EFFORT_LIMIT,
  WHEEL_STIFFNESS,
)
from .constants import (
  D1_LEG_JOINTS as D1_POSITION_JOINTS,
)
from .constants import (
  D1H_LEG_JOINTS as D1H_POSITION_JOINTS,
)
from pathlib import Path

_ASSET_DIR = Path(__file__).resolve().parent.parent / "assets"


def _d1_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(_ASSET_DIR / "d1_robot.xml"))


def _d1h_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(_ASSET_DIR / "d1h_robot.xml"))


# ddc_ddt-new applies hip_scale_reduction=0.5 on top of action_scale; fold it
# into a per-joint scale dict so the raw action semantics match NP3O's.
def _pos_action_scale(joint_names: tuple[str, ...], base_scale: float) -> dict[str, float]:
  return {
    name: base_scale * (HIP_SCALE_REDUCTION if "_hip_" in name else 1.0)
    for name in joint_names
  }



def _leg_actuator(joint_names: tuple[str, ...]) -> BuiltinPositionActuatorCfg:
  return BuiltinPositionActuatorCfg(
    target_names_expr=joint_names,
    stiffness=LEG_STIFFNESS,
    damping=LEG_DAMPING,
    effort_limit=LEG_EFFORT_LIMIT,
    armature=0.01,
  )


def _wheel_actuator(joint_names: tuple[str, ...]) -> BuiltinVelocityActuatorCfg:
  return BuiltinVelocityActuatorCfg(
    target_names_expr=joint_names,
    stiffness=WHEEL_STIFFNESS,
    damping=WHEEL_DAMPING,
    effort_limit=WHEEL_EFFORT_LIMIT,
    armature=0.01,
  )


# Collision: feet (wheels) get condim=3 friction contact, everything else condim=1.
_ROBOT_COLLISION = CollisionCfg(
  geom_names_expr=(".*",),
  contype=1,
  conaffinity=1,
  condim={r".*_foot$": 3, ".*": 1},
  priority={r".*_foot$": 1, ".*": 0},
  friction={r".*_foot$": (0.6,)},
)


def _joint_pos_cfg(joint_pos: dict[str, float], pos: tuple[float, float, float]):
  return EntityCfg.InitialStateCfg(
    pos=pos,
    joint_pos=joint_pos,
    joint_vel={".*": 0.0},
  )


D1_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    _leg_actuator(D1_POSITION_JOINTS),
    _wheel_actuator(D1_WHEEL_JOINTS),
  ),
  soft_joint_pos_limit_factor=0.9,
)


def get_d1_robot_cfg() -> EntityCfg:
  return EntityCfg(
    init_state=_joint_pos_cfg(D1_DEFAULT_JOINT_POS, D1_INIT_POS),
    collisions=(_ROBOT_COLLISION,),
    spec_fn=_d1_spec,
    articulation=D1_ARTICULATION,
  )


D1H_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    _leg_actuator(D1H_POSITION_JOINTS),
    _wheel_actuator(D1H_WHEEL_JOINTS),
  ),
  soft_joint_pos_limit_factor=0.9,
)


def get_d1h_robot_cfg() -> EntityCfg:
  return EntityCfg(
    init_state=_joint_pos_cfg(D1H_DEFAULT_JOINT_POS, D1H_INIT_POS),
    collisions=(_ROBOT_COLLISION,),
    spec_fn=_d1h_spec,
    articulation=D1H_ARTICULATION,
  )


D1_POS_ACTION_SCALE = _pos_action_scale(D1_POSITION_JOINTS, D1_ACTION_SCALE)
D1H_POS_ACTION_SCALE = _pos_action_scale(D1H_POSITION_JOINTS, D1H_ACTION_SCALE)
