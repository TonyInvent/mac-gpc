"""Super-GPC's little-endian base-seven codec for the Stage 2 prior."""

import mlx.core as mx

from super_gpc.rl.prior import FSQ_DIM, FSQ_HALF_LEVELS, GROUP, LEVELS, NUM_TOKENS


def codes_to_tokens(codes):
  digits = (mx.round(codes).astype(mx.int32) + FSQ_HALF_LEVELS).reshape(
    *codes.shape[:-1], NUM_TOKENS, GROUP
  )
  basis = mx.array([LEVELS**i for i in range(GROUP)])
  return (digits * basis).sum(axis=-1)


def tokens_to_codes(tokens):
  basis = mx.array([LEVELS**i for i in range(GROUP)])
  digits = (tokens[..., None].astype(mx.int32) // basis) % LEVELS
  return (digits - FSQ_HALF_LEVELS).reshape(*tokens.shape[:-1], FSQ_DIM).astype(mx.float32)
