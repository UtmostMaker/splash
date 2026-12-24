#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace splash::model {

// Picks how many tokens a predictor drafts before each verification: the depth
// with the most expected tokens per millisecond. It learns, for one request,
// how often each draft position is accepted once those before it were, and how
// long a cycle of each depth takes with one or two active lanes.
class DraftDepth final {
public:
  static constexpr uint32_t maximum = 3;

  [[nodiscard]] uint32_t choose(uint32_t fit, size_t lanes) noexcept {
    fit = std::min(fit, maximum);
    ++cycle_;
    if (!fit) return 0;
    auto &costs = costs_[lanes > 1];
    std::array<double, maximum + 1> rates{};
    double expected = 1.0, reach = 1.0;
    uint32_t best = 0;
    for (uint32_t depth = 0; depth <= fit; ++depth) {
      if (depth) expected += reach *= accepted_[depth - 1];
      rates[depth] = expected / cost(costs, depth);
      if (rates[depth] > rates[best]) best = depth;
    }
    // A depth close to the best is timed again now and then, as its cost moves
    // with the context. Without drafts the acceptance would stay unknown.
    for (uint32_t depth = 1; depth <= fit; ++depth) {
      const uint32_t age = cycle_ - costs.seen[depth];
      if (depth != best && rates[depth] > 0.93 * rates[best] && age >= (costs.seen[depth] ? 64u : 4u))
        return depth;
    }
    if (!best && cycle_ - lastDraft_ >= 16u) return 1;
    return best;
  }

  void record(uint32_t drafted, uint32_t accepted, double milliseconds, size_t lanes) noexcept {
    if (drafted > maximum || accepted > drafted || !(milliseconds > 0.0)) return;
    auto &costs = costs_[lanes > 1];
    const double before = cost(costs, drafted);
    // A cycle that also waited for something else must not hide a good depth.
    const double sample = std::min(milliseconds, 1.5 * before);
    costs.milliseconds[drafted] = costs.seen[drafted] ? before + 0.15 * (sample - before) : milliseconds;
    costs.seen[drafted] = std::max(cycle_, 1u);
    costs.latest = drafted;
    if (drafted) lastDraft_ = cycle_;
    for (uint32_t i = 0; i < drafted && i <= accepted; ++i)
      accepted_[i] += 0.06 * ((i < accepted ? 1.0 : 0.0) - accepted_[i]);
  }

private:
  struct Costs final {
    std::array<double, maximum + 1> milliseconds{};
    std::array<uint32_t, maximum + 1> seen{};
    uint32_t latest = 0;
  };

  // Verify rows of an M2 Max plus one predictor pass a draft. Only the ratios
  // matter: they scale the latest timed depth to one not timed yet.
  static constexpr std::array<double, maximum + 1> kPrior{25.0, 31.0, 38.5, 42.0};

  static double cost(const Costs &costs, uint32_t depth) noexcept {
    if (costs.seen[depth]) return costs.milliseconds[depth];
    if (!costs.seen[costs.latest]) return kPrior[depth];
    return costs.milliseconds[costs.latest] * kPrior[depth] / kPrior[costs.latest];
  }

  std::array<Costs, 2> costs_{};
  std::array<double, maximum> accepted_{0.65, 0.60, 0.55};
  uint32_t cycle_ = 0;
  uint32_t lastDraft_ = 0;
};

} // namespace splash::model
