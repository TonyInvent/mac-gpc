#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>

namespace sprite_gpc {
// The calibrated P0 forward direction is minus sensor Z. The quaternion is WXYZ.
inline double sensor_heading(double w, double x, double y, double z) {
  const double forward_x = -2.0 * (x*z + w*y);
  const double forward_y = -2.0 * (y*z - w*x);
  if (!std::isfinite(forward_x) || !std::isfinite(forward_y) ||
      std::hypot(forward_x, forward_y) < 1e-8)
    throw std::runtime_error("invalid horizontal IMU heading");
  return std::atan2(forward_y, forward_x);
}

struct Command {
  double target = 0.0, replay_heading = 0.0;
  bool initialized = false;
  std::uint32_t rng = 1;

  std::array<float, 998> pack(const std::array<float, 993>& obs,
                              std::optional<double> live_heading) {
    // Offline fixtures carry body gyro and gravity but no absolute quaternion.
    if (initialized && !live_heading) {
      const double gy = obs[988], gz = obs[989], denom = gy*gy + gz*gz;
      if (denom < 1e-8) throw std::runtime_error("singular recorded heading");
      replay_heading -= .02 * (gy*obs[958] + gz*obs[959]) / denom;
    }
    const double yaw = live_heading.value_or(replay_heading);
    if (!initialized) { target = yaw; initialized = true; }
    target = std::remainder(target + .02 * obs[992], 2.0 * std::acos(-1.0));
    const double c = std::cos(target - yaw), s = std::sin(target - yaw);
    std::array<float, 998> input{};
    std::copy_n(obs.begin(), 990, input.begin());
    input[990] = static_cast<float>(c*obs[990] - s*obs[991]);
    input[991] = static_cast<float>(s*obs[990] + c*obs[991]);
    input[992] = static_cast<float>(c);
    input[993] = static_cast<float>(s);
    for (int k = 994; k < 998; ++k) {
      rng ^= rng << 13;
      rng ^= rng >> 17;
      rng ^= rng << 5;
      input[k] = static_cast<float>(rng >> 8) * 0x1p-24f;
    }
    return input;
  }
};
}
