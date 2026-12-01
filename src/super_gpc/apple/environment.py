"""CPU MuJoCo worlds for Super-GPC's collection, replay and evaluation contracts."""

import copy
import re
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from super_gpc.apple.scene import nominal_model
from super_gpc.asset_zoo.robots.dollhouse_g1 import parameters as G1
from super_gpc.tasks.tracking.mdp import kinematics as K
from super_gpc.tasks.tracking.mdp import observations as O
from super_gpc.tasks.tracking.mdp import rewards as R
from super_gpc.tasks.tracking.mdp.commands import (
  RESET_POSE_RANGE,
  RESET_VELOCITY_RANGE,
  sample_start_pose,
)
from super_gpc.tasks.tracking.mdp.events import CONTEXT_DIM, NOMINAL, RANGES, _bounds
from super_gpc.tasks.tracking.rl.real_env import RealEnv
from super_gpc.tasks.tracking.tracking_env_cfg import DECIMATION, NJMAX


class NativePhysics:
  """Independent G1 MuJoCo worlds, sharing tracking and steering actuation and randomization."""

  def __init__(self, num_envs, device, nominal_physics=False):
    self.num_envs, self.device, self.nominal = num_envs, device, nominal_physics
    if torch.device(device).type != "cpu":
      raise ValueError("native MuJoCo expects CPU tensors")
    self.default_q = torch.tensor([G1.DEFAULT_JOINT_POS[n] for n in G1.ACTION_JOINT_NAMES])
    self.base = nominal_model(discard_visual=True)
    self.models = [copy.copy(self.base) for _ in range(num_envs)]
    self.datas = [mujoco.MjData(m) for m in self.models]
    self.pool = ThreadPoolExecutor(max_workers=min(num_envs, 16))
    self.njmax = NJMAX
    self.jq = [self.base.joint(n).qposadr.item() for n in G1.ACTION_JOINT_NAMES]
    self.jv = [self.base.joint(n).dofadr.item() for n in G1.ACTION_JOINT_NAMES]
    self.feet = [
      i for i in range(self.base.ngeom) if re.fullmatch(G1.FOOT_GEOMS, self.base.geom(i).name)
    ]
    self.torso = self.base.body(G1.ANCHOR_BODY).id
    self.scale = np.array([G1.ACTION_SCALE[n] for n in G1.ACTION_JOINT_NAMES], dtype=np.float32)
    self.limits = torch.tensor(
      np.stack([self.base.joint(n).range for n in G1.ACTION_JOINT_NAMES]), dtype=torch.float32
    )
    mid = self.limits.mean(-1)
    self.soft_lo, self.soft_hi = (mid[:, None] + 0.9 * (self.limits - mid[:, None])).unbind(-1)
    self._ctx = torch.cat(
      [torch.full((len(r),), float(NOMINAL[k])) for k, r in RANGES.items()]
    ).repeat(num_envs, 1)
    self.low, self.high = _bounds(device)
    if not self.nominal:
      cols = [0, 2, 3, 4]
      self._ctx[:, cols] = self.low[cols] + torch.rand(num_envs, 4) * (
        self.high[cols] - self.low[cols]
      )

  @property
  def context(self):
    return self._ctx

  def state(self):
    return torch.tensor(
      np.stack(
        [
          np.concatenate((d.qpos[:7], d.qvel[:6], d.qpos[self.jq], d.qvel[self.jv]))
          for d in self.datas
        ]
      ),
      dtype=torch.float32,
    )

  def randomize_context(self, env_ids):
    if not self.nominal:
      ctx = self.low + torch.rand(len(env_ids), CONTEXT_DIM) * (self.high - self.low)
      ctx[:, [0, 2, 3, 4]] = self._ctx[env_ids][:, [0, 2, 3, 4]]
      self._ctx[env_ids] = ctx

  def reset_state(self, env_ids, pos, quat, lin, ang, joints, joint_vel):
    for row, i in enumerate(env_ids.tolist()):
      m, d = self.models[i], self.datas[i]
      c, b, t = self._ctx[i].numpy(), self.base, self.torso
      strength, gain, arm = np.split(c[5 + G1.NUM_ACTIONS :], 3)
      m.geom_friction[self.feet, 0] = c[0]
      m.body_mass[t] = b.body_mass[t] + c[1]
      m.body_inertia[t] = b.body_inertia[t] * (m.body_mass[t] / b.body_mass[t])
      m.body_ipos[t] = b.body_ipos[t] + c[2:5]
      m.actuator_gainprm[:, 0] = b.actuator_gainprm[:, 0] * strength * gain
      m.actuator_biasprm[:, 1:3] = b.actuator_biasprm[:, 1:3] * (strength * gain)[:, None]
      m.actuator_forcerange[:] = b.actuator_forcerange * strength[:, None]
      m.dof_armature[self.jv] = b.dof_armature[self.jv] * arm
      mujoco.mj_setConst(m, d)
      mujoco.mj_resetData(m, d)
      d.qpos[:3], d.qpos[3:7], d.qpos[self.jq] = pos[row], quat[row], joints[row]
      d.qvel[:3], d.qvel[3:6], d.qvel[self.jv] = lin[row], ang[row], joint_vel[row]
      mujoco.mj_forward(m, d)

  def advance(self, action):
    targets = (
      self.default_q.numpy()
      + self.scale * action.numpy()
      - self._ctx[:, 5 : 5 + G1.NUM_ACTIONS].numpy()
    )
    for target, d in zip(targets, self.datas, strict=True):
      d.ctrl[:] = target

    def advance(i):
      d = self.datas[i]
      before = d.time
      mujoco.mj_step(self.models[i], d, nstep=DECIMATION)
      return (
        not np.isclose(d.time - before, self.models[i].opt.timestep * DECIMATION)
        or not np.isfinite(d.qacc).all()
        or not np.isfinite(d.qacc_warmstart).all()
      )

    invalid = torch.tensor(list(self.pool.map(advance, range(self.num_envs))))
    return invalid

  def _physics_metrics(self):
    return (
      torch.tensor(np.stack([d.actuator_force for d in self.datas])),
      torch.tensor(np.stack([m.actuator_forcerange[:, 1] for m in self.models])),
      torch.tensor([d.nefc for d in self.datas]),
      torch.tensor(np.mean([d.ncon for d in self.datas])),
    )

  def physics_snapshot(self):
    def stack(arrays):
      return torch.from_numpy(np.stack(arrays))

    fields = (
      "geom_friction",
      "body_mass",
      "body_inertia",
      "body_ipos",
      "actuator_gainprm",
      "actuator_biasprm",
      "actuator_forcerange",
      "dof_armature",
    )
    return {
      f: stack([getattr(d, f) for d in self.datas])
      for f in ("qpos", "qvel", "ctrl", "time", "qacc_warmstart")
    } | {f: stack([getattr(m, f) for m in self.models]) for f in fields}


class NativeEnv(NativePhysics, RealEnv):
  def __init__(
    self,
    num_envs,
    device,
    library,
    sampler,
    kin,
    kin_torso,
    gamma,
    episode_steps,
    reset_perturbation=True,
    nominal_physics=False,
    cuda_graphs=False,
    reference_offsets=O.DEFAULT_REFERENCE_OFFSETS,
    reward_scale=1.0,
    reward_anchor=R.ANCHOR,
    sensor_noise=True,
  ):
    super().__init__(num_envs, device, nominal_physics)
    self.reference_offsets = O.validate_reference_offsets(reference_offsets)
    self.reward_scale, self.reward_anchor = reward_scale, reward_anchor
    self.perturb = reset_perturbation
    self.cmd = SimpleNamespace(
      **{
        k: torch.zeros(num_envs, dtype=torch.long)
        for k in ("clip", "frame", "start_bin", "start_frame")
      }
    )
    self._init_episode_buffers(library, sampler, kin, kin_torso, gamma, episode_steps, sensor_noise)

  def _reset_physics(self, env_ids, assignment):
    if assignment is None:
      bins = self.sampler.sample(len(env_ids))
      clip, frame = self.lib.sample_start(bins)
    else:
      clip, frame = (x[env_ids] for x in assignment)
      bins = torch.full_like(clip, -1)
    self.cmd.clip[env_ids], self.cmd.frame[env_ids] = clip, frame
    self.cmd.start_bin[env_ids], self.cmd.start_frame[env_ids] = bins, frame
    self.randomize_context(env_ids)
    ref = self.lib.state(clip, frame)
    pos, quat, lin, ang, joints = sample_start_pose(
      ref,
      RESET_POSE_RANGE if self.perturb else {},
      RESET_VELOCITY_RANGE if self.perturb else {},
      (-0.1, 0.1) if self.perturb else (0.0, 0.0),
      self.limits,
    )
    ang = K.quat_rotate_inv(quat, ang)
    self.reset_state(env_ids, pos, quat, lin, ang, joints, ref[:, 40:67])

  def _step_physics(self, action):
    invalid = self.advance(action)
    self.cmd.frame += 1
    return invalid

  def push_root_xy(self, ids, delta_v):
    for i, dv in zip(ids.tolist(), delta_v.numpy(), strict=True):
      self.datas[i].qvel[:2] += dv
      mujoco.mj_forward(self.models[i], self.datas[i])
