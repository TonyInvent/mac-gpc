# Modified for the mac-gpc Apple Silicon port.
"""MJLab entity configuration for the Dollhouse G1."""

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

# Public constants are also used by the native MuJoCo backend.
from .parameters import (  # noqa: F401
  ACTION_JOINT_NAMES,
  ACTION_SCALE,
  ACTUATION,
  ANCHOR_BODY,
  ARMATURE_4010,
  ARMATURE_5020,
  ARMATURE_7520_14,
  ARMATURE_7520_22,
  DAMPING_RATIO,
  DEFAULT_JOINT_POS,
  FOOT_GEOMS,
  FOOT_SOLREF_DAMPRATIO,
  FOOT_SOLREF_TIMECONST,
  MJCF_SHA256,
  NATURAL_FREQ,
  NOMINAL_FOOT_FRICTION,
  NUM_ACTIONS,
  PELVIS_BODY,
  ROBOT_ID,
  ROBOTS_REVISION,
  TRACKED_BODIES,
  JointActuation,
  mjcf_path,
  verify_asset,
)


def get_spec() -> mujoco.MjSpec:
  """Canonical MJCF without its placeholder actuators.

  MJLab adds the selected position actuators below. Canonical passive joint
  damping (0.05) and friction loss (0.2) are retained; armature is replaced by
  the BeyondMimic motor-group value through the actuator configuration.
  """
  verify_asset()
  spec = mujoco.MjSpec.from_file(str(mjcf_path()))
  for actuator in list(spec.actuators):
    spec.delete(actuator)
  return spec


def _actuator_cfgs() -> tuple[BuiltinPositionActuatorCfg, ...]:
  # One config per joint, in canonical action order, so ctrl order equals the
  # canonical action order.
  return tuple(
    BuiltinPositionActuatorCfg(
      target_names_expr=(f"^{name}$",),
      stiffness=a.kp,
      damping=a.kd,
      effort_limit=a.effort_limit,
      armature=a.armature,
    )
    for name, a in ACTUATION.items()
  )


FULL_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),
  contype=1,
  conaffinity=1,
  condim={FOOT_GEOMS: 3, ".*_collision": 1},
  priority={FOOT_GEOMS: 1, ".*": 0},
  friction={FOOT_GEOMS: (NOMINAL_FOOT_FRICTION,)},
  solref={FOOT_GEOMS: (FOOT_SOLREF_TIMECONST, FOOT_SOLREF_DAMPRATIO)},
)

INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.76),
  joint_pos=dict(DEFAULT_JOINT_POS),
  joint_vel={".*": 0.0},
)


def get_dollhouse_g1_robot_cfg() -> EntityCfg:
  return EntityCfg(
    init_state=INIT_STATE,
    collisions=(FULL_COLLISION,),
    spec_fn=get_spec,
    articulation=EntityArticulationInfoCfg(
      actuators=_actuator_cfgs(),
      soft_joint_pos_limit_factor=0.9,
    ),
  )
