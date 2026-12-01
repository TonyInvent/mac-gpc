"""MLX implementation of the upstream Stage 1 reference encoder and action decoder."""

import mlx.core as mx
import mlx.nn as nn

from super_gpc.rl.networks import FSQ_DIM, FSQ_HALF_LEVELS


def fsq(pre: mx.array):
  bounded = FSQ_HALF_LEVELS * mx.tanh(pre)
  floor = mx.floor(bounded)
  fraction = bounded - floor
  odd = floor != 2 * mx.floor(floor / 2)
  codes = mx.where((fraction > 0.5) | ((fraction == 0.5) & odd), floor + 1, floor)
  latent = (bounded + mx.stop_gradient(codes - bounded)) / FSQ_HALF_LEVELS
  return latent, codes, bounded


class Normalizer(nn.Module):
  def __init__(self, dim):
    super().__init__()
    self.mean = mx.zeros(dim)
    self.std = mx.ones(dim)
    self.freeze()

  def __call__(self, x):
    return (x - self.mean) / self.std


def _network(input_dim, output_dim):
  layers = []
  for width in (2048, 1024, 512, 256):
    layers.extend([nn.Linear(input_dim, width), nn.ELU()])
    input_dim = width
  layers.append(nn.Linear(input_dim, output_dim))
  return nn.Sequential(*layers)


class Tracker(nn.Module):
  def __init__(self, encoder_dim, history_dim, action_dim):
    super().__init__()
    self.encoder_norm = Normalizer(encoder_dim)
    self.history_norm = Normalizer(history_dim)
    self.encoder = _network(encoder_dim, FSQ_DIM)
    self.decoder = _network(history_dim + FSQ_DIM, action_dim)
    self.decoder.layers[-1].weight *= 0.01
    self.decoder.layers[-1].bias = mx.zeros(action_dim)

  def load_torch_state(self, state):
    """MLX and PyTorch Linear use the same output-by-input weight layout."""
    weights = []
    for key, tensor in state.items():
      block, rest = key.split(".", 1)
      name = f"{block}.layers.{rest}" if block in ("encoder", "decoder") else key
      weights.append((name, mx.array(tensor.detach().cpu().numpy())))
    self.load_weights(weights, strict=True)

  def encode(self, reference):
    return fsq(self.encoder(self.encoder_norm(reference)))

  def decode(self, latent, history):
    return self.decoder(mx.concatenate((self.history_norm(history), latent), axis=-1))

  def __call__(self, reference, history):
    return self.decode(self.encode(reference)[0], history)
