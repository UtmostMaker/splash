#pragma once
#include <metal_stdlib>
using namespace metal;

// Preserve the BF16 store before the activation and its second rounding.
inline bfloat q80_output(bfloat value, float scale, float inv_scale) {
  if (scale == 0.0f) return value;
  const float r = max(0.0f, scale * precise::tanh(float(value) * inv_scale));
  return bfloat(r * r);
}
