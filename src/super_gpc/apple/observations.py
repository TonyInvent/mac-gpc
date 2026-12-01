"""Differentiable G1 torso kinematics and Stage 1 observations in MLX."""

import mlx.core as mx


def rotation(q):
  w, x, y, z = (q[..., i] for i in range(4))
  return mx.stack(
    (
      1 - 2 * (y * y + z * z),
      2 * (x * y - w * z),
      2 * (x * z + w * y),
      2 * (x * y + w * z),
      1 - 2 * (x * x + z * z),
      2 * (y * z - w * x),
      2 * (x * z - w * y),
      2 * (y * z + w * x),
      1 - 2 * (x * x + y * y),
    ),
    axis=-1,
  ).reshape(*q.shape[:-1], 3, 3)


def apply_rotation(matrix, vector):
  return (matrix @ vector[..., None])[..., 0]


def cross(a, b):
  x, y, z = (a[..., i] for i in range(3))
  u, v, w = (b[..., i] for i in range(3))
  return mx.stack((y * w - z * v, z * u - x * w, x * v - y * u), axis=-1)


def heading(matrix):
  x, y = matrix[..., 0, 0], matrix[..., 1, 0]
  length = mx.sqrt(x * x + y * y + 1e-12)
  c, s = x / length, y / length
  z, o = mx.zeros_like(x), mx.ones_like(x)
  return mx.stack((c, -s, z, s, c, z, z, z, o), axis=-1).reshape(*x.shape, 3, 3)


class TorsoKinematics:
  """Reuse the upstream parser's validated chain and canonical hinge indices."""

  def __init__(self, chain):
    if chain.body_names != ("torso_link",):
      raise ValueError("expected the torso chain")
    self.links = []
    for i in range(1, len(chain.order)):
      if chain.parents[i] != i - 1:
        raise ValueError("expected one chain from pelvis to torso")
      self.links.append(
        (
          mx.array(chain.offsets[i].numpy()),
          rotation(mx.array(chain.fixed[i].numpy())),
          chain.joint_index[i],
          mx.array(chain.axes[i].numpy()),
        )
      )

  def __call__(self, state):
    pos = state[..., :3]
    quat = state[..., 3:7]
    rot = rotation(quat / mx.maximum(mx.linalg.norm(quat, axis=-1, keepdims=True), 1e-9))
    lin = state[..., 7:10]
    ang = apply_rotation(rot, state[..., 10:13])
    for offset, fixed, j, axis in self.links:
      delta = apply_rotation(rot, offset)
      pos = pos + delta
      lin = lin + cross(ang, delta)
      rot = rot @ fixed
      if j >= 0:
        half = 0.5 * state[..., 13 + j : 14 + j]
        hinge = mx.concatenate((mx.cos(half), axis * mx.sin(half)), axis=-1)
        rot = rot @ rotation(hinge)
        ang = ang + apply_rotation(rot, axis) * state[..., 40 + j : 41 + j]
    return pos, rot, lin, ang


def actor_observation(state, previous, bias, default):
  gravity = -rotation(state[..., 3:7])[..., 2, :]
  return mx.concatenate(
    (state[..., 13:40] + bias - default, state[..., 40:67], state[..., 10:13], gravity, previous),
    axis=-1,
  )


def encoder_features(kin, state, now, future):
  pos, rot, _, _ = kin(state)
  refpos, refrot, _, _ = kin(now)
  fpos, frot, flin, fang = kin(future)
  yaw_inv = mx.swapaxes(heading(rot), -1, -2)
  delta = heading(rot @ mx.swapaxes(refrot, -1, -2))
  transform = (yaw_inv @ delta)[..., None, :, :]
  anchor = mx.concatenate((pos[..., :2], refpos[..., 2:3]), axis=-1)
  rel = (
    apply_rotation(transform, fpos - refpos[..., None, :])
    + apply_rotation(yaw_inv, anchor - pos)[..., None, :]
  )
  cols = mx.swapaxes((transform @ frot)[..., :, :2], -1, -2).reshape(*fpos.shape[:-1], 6)
  frames = mx.concatenate(
    (
      rel,
      cols,
      apply_rotation(transform, flin),
      apply_rotation(transform, fang),
      future[..., 13:67],
    ),
    axis=-1,
  )
  return frames.reshape(*state.shape[:-1], -1)
