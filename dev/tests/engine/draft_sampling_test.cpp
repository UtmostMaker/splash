// The CPU side of a resident target's sampled decode. The vector scan finds the
// maximum and the tokens at or above a cutoff that a scalar loop finds, at every
// length and offset, and reports any nonfinite logit (model/LogitScan.hpp). The
// draft depth comes close to the best fixed depth under several costs and
// acceptance rates, and drafts again after a run without drafts
// (model/DraftDepth.hpp).
#include "TestChecks.hpp"
#include "model/DraftDepth.hpp"
#include "model/LogitScan.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace splash::model;
using splash::test::require;

namespace {

void scanMatchesScalarLoop() {
  std::mt19937 random(11);
  std::normal_distribution<float> normal(0.0f, 2.5f);
  for (size_t length : {1u, 7u, 15u, 16u, 17u, 100u, 4097u, 261144u}) {
    for (int round = 0; round < (length > 5000 ? 6 : 200); ++round) {
      std::vector<float> values(length + 3);
      for (float &value : values) value = normal(random);
      const std::span<const float> logits = std::span<const float>(values).subspan(round % 3, length);
      float high = logits[0];
      for (float value : logits) high = std::max(high, value);
      require(finiteMaximum(logits) == std::optional{high}, "maximum differs");
      // One cutoff equal to a logit, one between floats, one min_p would give.
      for (double cutoff : {static_cast<double>(logits[length / 2]), high - 1e-9, high + std::log(0.005)}) {
        std::vector<std::pair<uint32_t, float>> expected, found;
        for (size_t i = 0; i < length; ++i)
          if (static_cast<double>(logits[i]) >= cutoff) expected.emplace_back(static_cast<uint32_t>(i), logits[i]);
        visitAtLeast(logits, cutoff, [&](uint32_t i, float value) { found.emplace_back(i, value); });
        require(found == expected, "tokens above the cutoff differ");
      }
    }
  }
}

void scanReportsNonfinite() {
  constexpr float inf = std::numeric_limits<float>::infinity();
  for (float bad : {inf, -inf, std::numeric_limits<float>::quiet_NaN()}) {
    for (size_t at : {0u, 5u, 31u, 32u, 39u}) {
      std::vector<float> values(40, 1.0f);
      values[at] = bad;
      require(!finiteMaximum(values), "nonfinite logit missed");
    }
  }
  require(!finiteMaximum({}), "empty logits have a maximum");
}

double expectedRate(const std::array<double, 4> &cost, const std::array<double, 3> &accept, uint32_t depth) {
  double tokens = 1.0, reach = 1.0;
  for (uint32_t i = 0; i < depth; ++i) tokens += reach *= accept[i];
  return tokens / cost[depth];
}

void depthNearsTheBest() {
  std::mt19937 random(3);
  std::normal_distribution<double> noise(0.0, 0.04);
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  for (const std::array<double, 4> &cost :
       {std::array{25.0, 33.0, 42.0, 47.0}, std::array{25.0, 29.0, 34.0, 35.5}}) {
    for (const std::array<double, 3> &accept :
         {std::array{0.35, 0.30, 0.25}, std::array{0.6, 0.55, 0.5}, std::array{0.9, 0.9, 0.9}}) {
      double best = 0.0;
      for (uint32_t depth = 0; depth <= 3; ++depth) best = std::max(best, expectedRate(cost, accept, depth));
      double milliseconds = 0.0;
      uint64_t tokens = 0;
      for (int request = 0; request < 60; ++request) {
        DraftDepth depths;
        for (uint32_t made = 0; made < 500;) {
          const uint32_t depth = depths.choose(3, 1);
          uint32_t accepted = 0;
          while (accepted < depth && uniform(random) < accept[accepted]) ++accepted;
          const double elapsed = cost[depth] * (1.0 + noise(random));
          depths.record(depth, accepted, elapsed, 1);
          milliseconds += elapsed;
          made += 1 + accepted;
          tokens += 1 + accepted;
        }
      }
      require(static_cast<double>(tokens) / milliseconds > 0.95 * best, "depth choice is far from the best");
    }
  }
}

void depthRespectsLimitsAndRecovers() {
  DraftDepth depths;
  require(depths.choose(0, 1) == 0, "drafted without room");
  for (int i = 0; i < 200; ++i) {
    const uint32_t depth = depths.choose(2, 2);
    require(depth <= 2, "drafted past the room");
    depths.record(depth, 0, 25.0 + 12.0 * depth, 2);
  }
  uint32_t drafts = 0;
  for (int i = 0; i < 64; ++i) {
    const uint32_t depth = depths.choose(3, 2);
    drafts += depth > 0;
    depths.record(depth, 0, 25.0 + 12.0 * depth, 2);
  }
  require(drafts >= 3 && drafts <= 8, "rejected drafts are not probed at a low rate");
}

} // namespace

int main() {
  try {
    scanMatchesScalarLoop();
    scanReportsNonfinite();
    depthNearsTheBest();
    depthRespectsLimitsAndRecovers();
  } catch (const std::exception &error) {
    std::cerr << "draft_sampling_test: FAIL: " << error.what() << '\n';
    return 1;
  }
  std::cout << "draft_sampling_test: PASS\n";
  return 0;
}
