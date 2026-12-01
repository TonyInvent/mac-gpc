"""Native MuJoCo physics for the shared joystick CoLA task."""

import math

import mujoco
import numpy as np
import torch

from super_gpc.apple.environment import NativePhysics
from super_gpc.tasks.steering.rl.cola_env import SteeringEnv
from super_gpc.tasks.steering.steering_env_cfg import FOOT_BODIES


class NativeSteeringEnv(SteeringEnv):
  def __init__(self, cfg, num_envs, device, seed):
    self.worlds = NativePhysics(num_envs, device)
    w = self.worlds
    self.njmax = w.njmax
    self.robot_bodies = [
      i for i in range(1, w.base.nbody) if w.base.body(i).name not in FOOT_BODIES
    ]
    self._init_task(cfg, num_envs, device, seed, torch.stack((w.soft_lo, w.soft_hi), 1), w.limits)

  @property
  def context(self):
    return self.worlds.context

  def state(self):
    return self.worlds.state()

  def _reset_worlds(self, ids):
    w = self.worlds
    w.randomize_context(ids)
    n = len(ids)
    pos = torch.zeros(n, 3)
    pos[:, 2] = 0.76
    half_yaw = (torch.rand(n) - 0.5) * math.pi
    quat = torch.zeros(n, 4)
    quat[:, 0], quat[:, 3] = half_yaw.cos(), half_yaw.sin()
    joints = (
      self.default_q + (torch.rand(n, len(self.default_q)) * 2 - 1) * self.cfg.reset_joint_noise
    )
    joints = joints.clamp(w.limits[:, 0], w.limits[:, 1])
    zero = torch.zeros_like(pos)
    w.reset_state(ids, pos, quat, zero, zero, joints, torch.zeros_like(joints))

  def _advance(self, executed):
    return self.worlds.advance(executed)

  def _actuation_metrics(self):
    force, limit, nefc, _ = self.worlds._physics_metrics()
    return force, limit, nefc

  def _nonfoot_contacts(self, threshold):
    w = self.worlds
    net = np.zeros((self.num_envs, w.base.nbody, 3))
    wrench = np.empty(6)
    for i, (model, data) in enumerate(zip(w.models, w.datas, strict=True)):
      for k in range(data.ncon):
        contact = data.contact[k]
        if contact.efc_address < 0:
          continue
        mujoco.mj_contactForce(model, data, k, wrench)
        force = contact.frame.reshape(3, 3).T @ wrench[:3]
        body_a, body_b = model.geom_bodyid[contact.geom]
        net[i, body_a] -= force
        net[i, body_b] += force
    count = (np.linalg.norm(net[:, self.robot_bodies], axis=-1) > threshold).sum(axis=1)
    return torch.from_numpy(count).float()

  def _physics_snapshot(self):
    return self.worlds.physics_snapshot()
