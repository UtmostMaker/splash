#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace splash::model {

// The largest of the logits, or nothing when any of them is not finite.
[[nodiscard]] inline std::optional<float> finiteMaximum(std::span<const float> logits) noexcept {
  float high = -std::numeric_limits<float>::infinity();
  bool finite = !logits.empty();
  size_t i = 0;
#if defined(__ARM_NEON)
  // FMAX and FMIN keep a NaN, so one check of the two results covers every lane.
  float32x4_t h[4], l[4];
  for (size_t k = 0; k < 4; ++k) {
    h[k] = vdupq_n_f32(high);
    l[k] = vdupq_n_f32(std::numeric_limits<float>::infinity());
  }
  for (; i + 16 <= logits.size(); i += 16) {
    for (size_t k = 0; k < 4; ++k) {
      const float32x4_t v = vld1q_f32(logits.data() + i + 4 * k);
      h[k] = vmaxq_f32(h[k], v);
      l[k] = vminq_f32(l[k], v);
    }
  }
  if (i) {
    high = vmaxvq_f32(vmaxq_f32(vmaxq_f32(h[0], h[1]), vmaxq_f32(h[2], h[3])));
    const float low = vminvq_f32(vminq_f32(vminq_f32(l[0], l[1]), vminq_f32(l[2], l[3])));
    finite = std::isfinite(high) && std::isfinite(low);
  }
#endif
  for (; i < logits.size(); ++i) {
    finite = finite && std::isfinite(logits[i]);
    high = std::max(high, logits[i]);
  }
  return finite ? std::optional{high} : std::nullopt;
}

// Calls visit(index, logit) in index order for each logit at or above the cutoff.
template <class Visit>
void visitAtLeast(std::span<const float> logits, double cutoff, Visit &&visit) {
  const auto check = [&](size_t i) {
    if (static_cast<double>(logits[i]) >= cutoff) visit(static_cast<uint32_t>(i), logits[i]);
  };
  size_t i = 0;
#if defined(__ARM_NEON)
  // One float below the rounded cutoff, so no block with a match is skipped.
  const float32x4_t bound =
      vdupq_n_f32(std::nextafter(static_cast<float>(cutoff), -std::numeric_limits<float>::infinity()));
  for (; i + 16 <= logits.size(); i += 16) {
    const float *p = logits.data() + i;
    const uint32x4_t hit = vorrq_u32(vorrq_u32(vcgeq_f32(vld1q_f32(p), bound), vcgeq_f32(vld1q_f32(p + 4), bound)),
                                     vorrq_u32(vcgeq_f32(vld1q_f32(p + 8), bound), vcgeq_f32(vld1q_f32(p + 12), bound)));
    if (vmaxvq_u32(hit)) {
      for (size_t k = 0; k < 16; ++k) check(i + k);
    }
  }
#endif
  for (; i < logits.size(); ++i) check(i);
}

} // namespace splash::model
