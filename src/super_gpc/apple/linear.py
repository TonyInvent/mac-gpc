"""Metal dense layers with the upstream trainer's optimizer and state-dict layout."""

import mlx.core as mx
import numpy as np
import torch
from torch import nn


def _host(x):
  # Synchronize the GPU result before the upstream optimizer mutates its weights.
  return torch.from_numpy(np.array(x))


class _Linear(torch.autograd.Function):
  @staticmethod
  def forward(ctx, x, weight, bias):
    ctx.save_for_backward(x, weight)
    a, w, b = (mx.array(t.detach().numpy()) for t in (x, weight, bias))
    return _host(mx.addmm(b, a, w.T))

  @staticmethod
  def backward(ctx, dy):
    x, weight = ctx.saved_tensors
    needs_x, needs_w, needs_b = ctx.needs_input_grad
    g = mx.array(dy.detach().contiguous().numpy())
    flat = g.reshape(-1, g.shape[-1])
    dx = _host(g @ mx.array(weight.detach().numpy())) if needs_x else None
    dw = None
    if needs_w:
      a = mx.array(x.detach().numpy()).reshape(-1, x.shape[-1])
      dw = _host(flat.T @ a)
    return dx, dw, _host(flat.sum(axis=0)) if needs_b else None


def metal_linear(x, weight, bias):
  if torch.onnx.is_in_onnx_export():
    return torch.nn.functional.linear(x, weight, bias)
  return _Linear.apply(x, weight, bias)


class MetalLinear(nn.Linear):
  def forward(self, x):
    return metal_linear(x, self.weight, self.bias)


def enable_mlx_linear(module):
  for name, child in module.named_children():
    if isinstance(child, nn.Linear):
      # meta allocation avoids new weights and preserves the collection RNG stream.
      layer = MetalLinear(child.in_features, child.out_features, device="meta")
      layer.weight, layer.bias = child.weight, child.bias
      setattr(module, name, layer)
    else:
      enable_mlx_linear(child)


def orthogonalize(gradient, coefficients, steps, eps):
  """Torch Muon's BF16 Newton–Schulz iteration on Metal; return a CPU FP32 update."""
  x = mx.array(gradient.detach().numpy()).astype(mx.bfloat16)
  transpose = x.shape[0] > x.shape[1]
  if transpose:
    x = x.T
  norm = mx.linalg.norm(x.astype(mx.float32)).astype(mx.bfloat16)
  x = x / mx.maximum(norm, mx.array(eps, dtype=mx.bfloat16))
  a, b, c = coefficients
  for _ in range(steps):
    gram = x @ x.T
    polynomial = mx.addmm(gram, gram, gram, beta=b, alpha=c)
    x = mx.addmm(x, polynomial, x, beta=a)
  return _host((x.T if transpose else x).astype(mx.float32))
