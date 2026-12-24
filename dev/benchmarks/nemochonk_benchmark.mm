// Benchmark, parity verification, and per-pipeline GPU profiler for NemoChonk in Splash.
//
// Usage:
//   nemochonk-benchmark METALLIB GGUF_PATH
//     [--parity REF_JSON]
//     [--bench PROMPTS_JSON] [--repeats N] [--n-predict N] [--out OUT_JSON]
//     [--lanes2-test] [--linear-bench] [--route-test] [--proxy-restore-test] [--proxy-test] [--mtp-bench] [--mtp-prompts JSON] [--profile] [--chunk N] [--max-seq N] [--int8]

#include "metal/BackendInstrumentation.hpp"
#include "metal/MetalBackend.hpp"
#include "model/Bfloat16.hpp"
#include "model/NemoChonk.hpp"
#include "tests/engine/TestAdmission.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <span>
#include <string>
#include <utility>
#include <vector>

using namespace splash;
using namespace splash::model;
using Clock = std::chrono::steady_clock;

namespace splash::model {

struct NemoProxyBenchmark {
  static void enable(NemoChonkModel &m, bool enabled) {
    if (enabled && !m.proxy_.dist) throw std::runtime_error("proxy unavailable");
    m.useProxy_ = enabled;
  }

  // Compare complete target logits and committed state from the same sparse prefix.
  static bool targetParity(NemoChonkModel &m) {
    const uint32_t page = std::min(3072u, m.options_.maxSeqLen - 8) / kv::kPageTokens;
    const uint32_t prefix = page * kv::kPageTokens;
    std::vector<uint32_t> prompt(prefix);
    for (uint32_t j = 0; j < prefix; ++j) prompt[j] = 1032u + (7919u * j) % 100000u;
    const bool saved = m.fastTarget_;
    m.fastTarget_ = false;
    m.reset();
    m.prefill(prompt);
    std::vector<uint8_t> base(m.stateSnapshotBytes()), reference(base.size()), result(base.size());
    std::vector<std::byte> pageRef(m.kvPageBytes()), pageResult(pageRef.size());
    m.captureState(base);
    bool pass = true;
    for (uint32_t n = 1; n <= 8; ++n) {
      std::vector<uint32_t> tokens(n), masks(n, NEMO_ALLOW_ALL);
      for (uint32_t j = 0; j < n; ++j) tokens[j] = 1500u + 977u * j;
      std::vector<float> logits(size_t{n} * m.config_.vocab);
      bool same = true;
      for (bool fast : {false, true}) {
        m.fastTarget_ = fast;
        m.restoreState(prefix, base);
        m.clearPage(page);
        if (n == 1) m.decode(tokens.front());
        else {
          auto cmd = m.submitVerify(tokens, {}, masks);
          m.finishVerify(cmd);
          m.commitVerify(n);
        }
        m.captureState(fast ? result : reference);
        m.readPage(page, fast ? pageResult : pageRef);
        for (uint32_t j = 0; j < n; ++j) {
          const auto row = m.logitsAt(j);
          auto *ref = logits.data() + j * row.size();
          if (!fast) std::memcpy(ref, row.data(), row.size_bytes());
          else if (std::memcmp(ref, row.data(), row.size_bytes())) same = false;
          if (m.argmaxTokenAt(j) == UINT32_MAX) same = false;
        }
      }
      std::printf("Target P=%u N=%u logits=%s state=%s KV=%s\n", prefix, n, same ? "PASS" : "FAIL",
                  result == reference ? "PASS" : "FAIL", pageResult == pageRef ? "PASS" : "FAIL");
      pass &= same && result == reference && pageResult == pageRef;
    }
    m.fastTarget_ = saved;
    m.reset();
    return pass;
  }

  static bool linearBench(NemoChonkModel &m, uint32_t repeats) {
    if (m.backend_.capabilities().appleGpuFamily != 8 || !repeats ||
        m.options_.maxChunkRows < 8 || m.options_.maxSeqLen < kv::kPageTokens + 8)
      throw std::invalid_argument("linear-bench needs Apple8, positive repeats and room for one page plus eight rows");
    struct Case {
      uint32_t layer;
      const ops::Projection *a, *b;
      float clamp;
    };
    std::map<std::string, std::vector<Case>> shapes;
    for (uint32_t i = 0; i < m.layers_.size(); ++i) {
      const auto &l = m.layers_[i];
      const auto add = [&](std::string name, const ops::Projection &a, const ops::Projection *b = nullptr,
                           float clamp = 0) {
        const auto shape = [](const ops::Projection &p) {
          return std::string(p.blocks().segments.front().name()) + ":" + std::to_string(p.outputSize);
        };
        name += " " + shape(a);
        if (b) name += "+" + shape(*b);
        shapes[name + "x" + std::to_string(a.inputSize)].push_back({i, &a, b, clamp});
      };
      if (l.isDsa) {
        add("qkv+k", l.dsaQkv, &l.indexerK);
        add("dsa-out", l.dsaWo);
        add("index-q", l.indexerQB);
      } else {
        add("qkvg+ba", l.qkvg, &l.ba);
        add("gdp-out", l.wo);
      }
      if (l.hasDenseFfn) {
        add("dense-up+relu2", l.ffnUp, nullptr, m.config_.reluClamp);
        add("dense-down", l.ffnDown);
      }
      if (l.hasMoe) {
        add("latent-down", l.latentDown);
        add("latent-up", l.latentUp);
        add("shared-up+relu2", l.sharedUp, nullptr, m.config_.reluClamp);
        add("shared-down", l.sharedDown);
      }
    }
    const bool saved = m.fastTarget_;
    bool pass = true;
    std::printf("Trunk linear A/B, real weights, deterministic BF16 inputs, %u paired GPU samples\n", repeats);
    // Rows 1 and 2, then 3 and 4 as verification packs them.
    for (const uint32_t mode : {1u, 2u, 5u, 6u}) {
      const bool packed = mode > 4;
      const uint32_t rows = packed ? mode - 2 : mode;
      double total[2]{};
      size_t dispatches[2]{}, changed = 0;
      std::printf("N=%u %s, GPU us per layer, effective GB/s, dispatches per shape\n", rows, packed ? "packed" : "single");
      for (const auto &[name, cases] : shapes) {
        const auto &c = cases.front();
        const uint32_t k = c.a->inputSize, n = c.a->outputSize, extra = c.b ? c.b->outputSize : 0;
        const auto buffer = [&](size_t elements) {
          return m.backend_.allocateBuffer(elements * sizeof(uint16_t), metal::BufferStorage::Shared, "test/linear");
        };
        // One independent input and output per block. The MMA plan reads eight padded rows.
        const auto input = buffer(cases.size() * 8 * k);
        const size_t stride = size_t{8} * (n + extra);
        const metal::MetalBuffer outputs[]{buffer(cases.size() * stride), buffer(cases.size() * stride)};
        auto *x = static_cast<uint16_t *>(input.contents());
        uint32_t seed = 1234567u + rows;
        for (size_t j = 0; j < cases.size() * 8 * k; ++j) {
          seed = 1664525u * seed + 1013904223u;
          x[j] = roundBfloat16(float(int(seed >> 16) - 32768) / 8192.0f);
        }
        metal::CommandGraph graphs[2];
        for (unsigned path : {0u, 1u}) {
          m.fastTarget_ = path != 0;
          std::memset(outputs[path].contents(), path ? 0x55 : 0xaa, outputs[path].sizeBytes());
          for (size_t j = 0; j < cases.size(); ++j) {
            const auto &item = cases[j];
            const auto src = input.view(j * 16 * k, 16 * k);
            const auto dst = outputs[path].view(j * stride * 2, 16 * n);
            if (item.b) {
              const auto other = outputs[path].view(j * stride * 2 + 16 * n, 16 * extra);
              m.addTargetLinear(graphs[path], src, {*item.a, dst}, rows, packed,
                                ops::resident::ProjectionOutput{*item.b, other});
            } else {
              m.addTargetLinear(graphs[path], src, {*item.a, dst}, rows, packed, {}, item.clamp);
            }
          }
          dispatches[path] += graphs[path].dispatches().size();
        }
        m.fastTarget_ = saved;
        const std::string kernel(graphs[1].dispatches().front().pipelineName);
        if (kernel.starts_with("q80_")) changed += cases.size();
        std::vector<double> samples[2];
        for (uint64_t rep = 0; rep <= repeats; ++rep) {
          for (unsigned i : {0u, 1u}) {
            const unsigned path = (rep + i) % 2;
            const auto t = m.backend_.submitCommandAsync(graphs[path].command()).wait();
            if (!rep) continue;
            if (!(t.gpuSeconds > 0)) throw std::runtime_error("linear-bench missing GPU timing");
            samples[path].push_back(t.gpuSeconds * 1e6);
          }
        }
        const auto *old = static_cast<const uint16_t *>(outputs[0].contents());
        const auto *now = static_cast<const uint16_t *>(outputs[1].contents());
        const uint32_t stored = rows;
        bool exact = true;
        for (size_t j = 0; j < cases.size() && exact; ++j) {
          for (size_t col = 0; col < stride; ++col) {
            if (col < 8 * n ? col >= stored * n : col - 8 * n >= stored * extra) continue;
            const size_t at = j * stride + col;
            if (old[at] != now[at] || !std::isfinite(widenBfloat16(now[at]))) {
              std::printf("FAIL %s block=%u element=%zu old=%04x new=%04x\n", name.c_str(), cases[j].layer,
                          col, unsigned(old[at]), unsigned(now[at]));
              exact = false;
              break;
            }
          }
        }
        pass &= exact;
        double us[2]{};
        for (unsigned path : {0u, 1u}) {
          auto &v = samples[path];
          std::sort(v.begin(), v.end());
          const double median = (v[v.size() / 2] + v[(v.size() - 1) / 2]) * 0.5;
          total[path] += median;
          us[path] = median / cases.size();
        }
        const auto bytes = [](const ops::Projection &p) {
          const auto &s = p.blocks().segments.front();
          return s.plane0.sizeBytes() + s.plane1.sizeBytes() + s.meta.sizeBytes();
        };
        const double kb = double(bytes(*c.a) + (c.b ? bytes(*c.b) : 0)) / 1000;
        std::printf("  %-36s x%2zu %7.2f -> %7.2f us %4.0f -> %4.0f GB/s %zu -> %zu %s %s\n",
                    name.c_str(), cases.size(), us[0], us[1], kb / us[0], kb / us[1], graphs[0].dispatches().size(),
                    graphs[1].dispatches().size(), kernel.c_str(), exact ? "PASS" : "FAIL");
      }
      std::printf("  Sum of shape medians %.3f -> %.3f ms, dispatches %zu -> %zu, changed %zu groups\n",
                  total[0] / 1000, total[1] / 1000, dispatches[0], dispatches[1], changed);
      if (!changed) throw std::runtime_error("linear-bench did not exercise a fast projection");
    }
    return targetParity(m) && pass;
  }

  static void restoreTest(NemoChonkModel &m) {
    if (!m.hasMtpProposalDist() || m.options_.maxSeqLen < 524 || m.options_.maxChunkRows < 4)
      throw std::invalid_argument("proxy-restore-test needs Q8 MTP, 524 positions and four chunk rows");
    m.reset();
    std::vector<uint32_t> prompt(520);
    std::iota(prompt.begin(), prompt.end(), 40000u);
    m.prefill(prompt);
    const auto boundary = m.length();
    std::vector<uint8_t> snapshot(m.stateSnapshotBytes());
    m.captureState(snapshot);
    const auto propose = [&] {
      const uint32_t anchor = 80000;
      const NemoDecodeLane in{0, {&anchor, 1}, {}, 0, 3, 0, 0.9f, 42};
      auto cmd = m.submitDecode({&in, 1});
      m.finishVerify(cmd);
      std::array<TextProxySampleDist, 3> saved{};
      for (uint32_t j = 0; j < 3; ++j) {
        const auto d = m.mtpProposalDist(j);
        if (std::ranges::any_of(d.candidates, [](uint32_t id) { return id < 1000; }))
          throw std::runtime_error("proxy ignored token mask");
        saved[j] = static_cast<const TextProxySampleDist *>(m.proxy_.dist.contents())[j];
      }
      m.commitVerify(0);
      return saved;
    };
    const auto before = propose();
    std::vector<uint8_t> rolledBack(snapshot.size());
    m.captureState(rolledBack);
    if (snapshot != rolledBack) throw std::runtime_error("proxy rollback changed snapshot");
    m.reset();
    m.weightMemory().release();
    splash::test::restoreWeights(m.weightMemory());
    m.restoreState(boundary, snapshot);
    m.seedDraftVocabulary(prompt, 0);
    const auto after = propose();
    if (std::memcmp(before.data(), after.data(), sizeof(before)) != 0)
      throw std::runtime_error("proxy changed after weight restore");
    std::printf("PASS proxy ring wrap, rollback, state and weight restore, three sampled ranks\n");
  }

  static void routeTest(NemoChonkModel &m) {
    if (!m.hasMtp_ || m.options_.maxChunkRows < 8 || m.config_.experts != 512 || m.config_.expertsPerToken != 10)
      throw std::invalid_argument("route-test needs MTP with 512 experts, top 10 and eight chunk rows");
    auto &s = m.moeScratch_;
    auto bias = m.backend_.allocateBuffer(512 * sizeof(float), metal::BufferStorage::Shared, "test/route-bias");
    const auto *real = static_cast<const float *>(m.mtp_.expProbsB.contents());
    auto *scores = static_cast<float *>(s.groupedInput.contents());
    const uint32_t up = m.config_.moeExpertFfn / GGUF_TILE_COLUMNS, down = m.config_.moeLatent / GGUF_TILE_COLUMNS;
    for (uint32_t rows = 1; rows <= 8; ++rows) {
      for (uint32_t sample = 0; sample < 4; ++sample) {
        for (uint32_t e = 0; e < 512; ++e) {
          static_cast<float *>(bias.contents())[e] = sample < 2 ? 0.0f : real[e];
          for (uint32_t r = 0; r < rows; ++r) {
            const float x = float((e * 719u + r * 421u) % 1031u) / 128 - 4;
            scores[r * 512u + e] = sample == 0 ? 0 : sample == 1 ? float(e % 37) : sample == 2 ? x : x * 32;
          }
        }
        // Atomic grouping may permute an expert's rows. Check both maps before sorting each tile.
        const auto run = [&](bool fused) {
          for (const auto &b : {s.tileCount, s.tileDescriptors, s.selectedExperts, s.routingWeights,
                                s.groupedRoutes, s.routeRows})
            std::memset(b.contents(), fused ? 0xff : 0x55, b.sizeBytes());
          metal::CommandGraph graph;
          if (fused) {
            ops::resident::addLatentRoutesGroup(graph, s, bias, {rows, up, down, m.config_.routedScale});
          } else {
            ops::resident::addBiasedRouteAndGroup(graph, s, bias, m.slotTable_,
                {{rows, m.config_.hidden, 512, 10}, m.config_.routedScale}, {rows, 10, 8, 512, up, down, 0, 0, 0});
          }
          static_cast<void>(m.backend_.submitCommandAsync(graph.command()).wait());
          const auto &count = *static_cast<const MoeTileCount *>(s.tileCount.contents());
          const auto *tiles = static_cast<const MoeTileDescriptor *>(s.tileDescriptors.contents());
          const auto *grouped = static_cast<const uint32_t *>(s.groupedRoutes.contents());
          const auto *inverse = static_cast<const uint32_t *>(s.routeRows.contents());
          const auto *selected = static_cast<const uint32_t *>(s.selectedExperts.contents());
          const uint32_t n = rows * 10u;
          if (count.tiles > n) throw std::runtime_error("invalid route tile count");
          std::vector<uint32_t> result(grouped, grouped + n);
          uint32_t cursor = 0;
          for (uint32_t t = 0; t < count.tiles; ++t) {
            const auto &tile = tiles[t];
            if (tile.first_row != cursor || !tile.rows || tile.rows > n - cursor)
              throw std::runtime_error("invalid route tile");
            for (uint32_t j = cursor; j < cursor + tile.rows; ++j) {
              if (grouped[j] >= n || inverse[grouped[j]] != j || selected[grouped[j]] != tile.expert)
                throw std::runtime_error("invalid grouped route");
            }
            std::sort(result.begin() + cursor, result.begin() + cursor + tile.rows);
            cursor += tile.rows;
          }
          if (cursor != n) throw std::runtime_error("missing grouped routes");
          const auto append = [&](const void *data, size_t bytes) {
            const size_t base = result.size();
            result.resize(base + bytes / sizeof(uint32_t));
            std::memcpy(result.data() + base, data, bytes);
          };
          append(selected, n * sizeof(uint32_t));
          append(s.routingWeights.contents(), n * sizeof(float));
          append(&count, sizeof(count));
          append(tiles, count.tiles * sizeof(*tiles));
          return result;
        };
        const auto ref = run(false);
        if (run(true) != ref) throw std::runtime_error("route parity failed for rows=" + std::to_string(rows) +
                                                       " sample=" + std::to_string(sample));
      }
    }
    std::printf("PASS latent routes, 1..8 rows, exact experts, weights, grids, tiles and route membership\n");
  }

  // Check rows on both sides of plane and proxy tile boundaries.
  static void checkPack(const NemoChonkModel &m) {
    const auto &head = m.lmHead_.blocks().segments.front();
    const auto *q8 = static_cast<const int8_t *>(head.plane0.contents());
    const auto *meta = static_cast<const uint16_t *>(head.meta.contents());
    const auto *ids = static_cast<const uint32_t *>(m.proxy_.ids.contents());
    const auto *codes = static_cast<const uint32_t *>(m.proxy_.codes.contents());
    const auto *scales = static_cast<const uint16_t *>(m.proxy_.scales.contents());
    for (uint32_t row : {0u, 31u, 32u, 63u, 64u, TEXT_PROXY_BASE_ROWS - 1u, TEXT_PROXY_BASE_ROWS}) {
      if (row == TEXT_PROXY_BASE_ROWS && !m.lanes_[0].ring.count) continue;
      const uint32_t tok = row == TEXT_PROXY_BASE_ROWS ? m.lanes_[0].ring.ids[0] : row;
      if (ids[row] != tok) throw std::runtime_error("proxy token map mismatch");
      for (uint32_t b = 0; b < TEXT_PROXY_BLOCKS; ++b) {
        const auto src = quant_tile_index(tok, b, TEXT_PROXY_BLOCKS);
        const uint32_t dst = ((row / 32u) * TEXT_PROXY_GPS + b / 2u) * 32u + row % 32u;
        const float sc = widenFloat16(scales[dst * 2u + b % 2u]);
        double norm = 0, approx = 0;
        for (uint32_t i = 0; i < 32; ++i) {
          const double w = q8[src * 32 + quant_slot(i)] * widenFloat16(meta[src]);
          const uint32_t word = codes[dst * 4 + (b % 2u) * 2 + i / 16u];
          const double v = (double((word >> (2 * (i % 16))) & 3u) - 1.5) * sc;
          if (v * w < 0) throw std::runtime_error("proxy Q8 sign mismatch");
          norm += w * w;
          approx += v * v;
        }
        if (!std::isfinite(approx) || std::abs(norm - approx) > norm * 0.002 + 1e-10)
          throw std::runtime_error("proxy block norm mismatch");
      }
    }
  }

  static bool test(NemoChonkModel &m, std::span<const uint32_t> prompt, uint32_t steps) {
    if (!m.hasMtpProposalDist() || !steps || m.options_.maxSeqLen < 2u || steps > m.options_.maxSeqLen - 2u)
      throw std::invalid_argument("proxy-test needs Q8 MTP, proxy enabled and room for the decode steps");
    const std::array<uint32_t, 4> seed{1, 1032, 33001, 70002};
    if (prompt.empty()) prompt = seed;
    prompt = prompt.first(std::min<size_t>({prompt.size(), 600u, m.options_.maxSeqLen - steps - 1u}));
    m.reset();
    m.prefill(prompt);
    uint32_t tok = m.argmaxToken(), agree = 0;
    double maxError = 0, minSum = INFINITY, maxSum = 0, maxProbError = 0;
    std::map<std::string, double> times;
    constexpr float temp = 0.8f;
    for (uint32_t i = 0; i < steps; ++i) {
      const NemoDecodeLane in{0, {&tok, 1}, {}, NEMO_ALLOW_ALL, 1, 0, temp, 12345ULL + i};
      auto cmd = m.submitDecode({&in, 1});
      m.finishVerify(cmd);
      tok = m.argmaxTokenAt(0);
      const auto dist = m.mtpProposalDist(0);
      const auto sampled = *static_cast<const TextProxySampleDist *>(m.proxy_.dist.contents());
      const double sum = std::accumulate(dist.probs.begin(), dist.probs.end(), 0.0);
      if (!std::isfinite(sum) || std::abs(sum - 1) > 1e-5 || dist.token != m.draftedToken(0))
        throw std::runtime_error("invalid sampled proposal");
      minSum = std::min(minSum, sum);
      maxSum = std::max(maxSum, sum);
      m.commitVerify(1);
      if (!i) checkPack(m);

      // Cache-only synchronization preserves the final predictor readout.
      metal::CommandGraph full, proxy;
      m.addLinear(full, m.mtpHeadOut_, m.lmHead_, m.logitsF32_, 1);
      const uint32_t mask = NEMO_ALLOW_ALL;
      ops::resident::addArgmaxF32(full, m.logitsF32_, m.argmaxBuf_, m.config_.vocab, {&mask, 1}, 32);
      ops::resident::addArgmaxFinish(full, m.argmaxBuf_, m.tokensBuf_, m.mtpCacheTokens_, {m.config_.vocab, 0, 32, 1});
      TextProxyParams params{};
      params.row[0] = {0, TEXT_PROXY_BASE_ROWS + m.lanes_[0].ring.count, mask, 1, 0, 0, 0};
      ops::resident::addProxyProposal(proxy, m.lmHead_, m.proxy_, m.mtpHeadOut_, m.tokensBuf_, m.mtpCacheTokens_,
                                      params, 1);
      auto &backend = m.backend_;
      times["full head + argmax"] += backend.submitCommandAsync(full.command()).wait().gpuSeconds;
      times["proxy total"] += backend.submitCommandAsync(proxy.command()).wait().gpuSeconds;
      if (i < 16) {
        metal::BackendInstrumentation::setDispatchProfiling(backend, true);
        static_cast<void>(backend.submitCommandAsync(proxy.command()).wait());
        metal::BackendInstrumentation::setDispatchProfiling(backend, false);
        for (const auto &t : metal::BackendInstrumentation::takeDispatchProfile(backend))
          times[t.pipelineName] += t.gpuSeconds;
      }
      const auto &greedy = *static_cast<const TextProxySampleDist *>(m.proxy_.dist.contents());
      if (i < 16) {
        const auto &work = *static_cast<const TextProxyScratch *>(m.proxy_.scratch.contents());
        std::vector<TextProxyCandidate> ranked(work.scores, work.scores + TEXT_PROXY_ROWS);
        std::partial_sort(ranked.begin(), ranked.begin() + TEXT_PROXY_TOP, ranked.end(),
                          [](const auto &a, const auto &b) {
                            return a.score == b.score ? a.token < b.token : a.score > b.score;
                          });
        for (uint32_t k = 0; k < TEXT_PROXY_TOP; ++k)
          if (ranked[k].token != greedy.ids[k]) throw std::runtime_error("proxy top 64 mismatch");
      }
      const auto logits = m.logits();
      uint32_t best = UINT32_MAX;
      double peak = -INFINITY, denom = 0;
      bool found = false;
      for (uint32_t k = 0; k < TEXT_PROXY_TOP; ++k) {
        const auto id = sampled.ids[k];
        if (id >= logits.size() || greedy.ids[k] != id || !std::isfinite(sampled.logits[k]) ||
            !std::isfinite(logits[id]) || std::find(sampled.ids, sampled.ids + k, id) != sampled.ids + k)
          throw std::runtime_error("invalid proxy candidate");
        maxError = std::max(maxError, std::abs(double(logits[id]) - sampled.logits[k]));
        if (sampled.logits[k] > peak || (sampled.logits[k] == peak && id < best)) {
          peak = sampled.logits[k];
          best = id;
        }
        found |= sampled.token == id && sampled.probs[k] > 0;
      }
      for (float v : sampled.logits) denom += std::exp((v - peak) / temp);
      for (uint32_t k = 0; k < TEXT_PROXY_TOP; ++k) {
        const double prob = std::exp((sampled.logits[k] - peak) / temp) / denom;
        maxProbError = std::max(maxProbError, std::abs(prob - sampled.probs[k]));
        if (greedy.probs[k] != float(greedy.ids[k] == best)) throw std::runtime_error("invalid greedy proposal");
      }
      if (!found || greedy.token != best || m.argmaxToken() == UINT32_MAX) throw std::runtime_error("proxy sampling mismatch");
      agree += greedy.token == m.argmaxToken();
    }
    std::printf("Proxy %u states, prompt=%zu, agreement=%u/%u (%.2f%%), max logit error=%.9g, "
                "sum=[%.9f, %.9f], max probability error=%.9g\n",
                steps, prompt.size(), agree, steps, 100.0 * agree / steps, maxError, minSum, maxSum, maxProbError);
    for (const auto &[name, t] : times)
      std::printf("  %-28s %.2f us GPU%s\n", name.c_str(),
                  t * 1e6 / (name.starts_with("text_proxy") ? std::min(16u, steps) : steps),
                  name.starts_with("text_proxy") ? " (isolated)" : "");
    return maxError <= 1e-4 && maxProbError <= 1e-5;
  }
};

} // namespace splash::model

namespace {

id loadJsonFile(const std::string &path) {
  NSString *nsPath = [NSString stringWithUTF8String:path.c_str()];
  NSData *data = [NSData dataWithContentsOfFile:nsPath];
  if (!data) throw std::runtime_error("failed to read JSON file: " + path);
  NSError *err = nil;
  id obj = [NSJSONSerialization JSONObjectWithData:data options:0 error:&err];
  if (!obj) {
    throw std::runtime_error("failed to parse JSON " + path + ": " +
                             std::string(err ? [[err localizedDescription] UTF8String] : "unknown"));
  }
  return obj;
}

std::vector<uint32_t> readTokenArray(NSArray *arr) {
  std::vector<uint32_t> out;
  out.reserve([arr count]);
  for (NSNumber *n in arr) out.push_back([n unsignedIntValue]);
  return out;
}

double logSoftmaxOf(std::span<const float> logits, uint32_t target) {
  float maxV = -INFINITY;
  for (float v : logits) maxV = std::max(maxV, v);
  double sumExp = 0.0;
  for (float v : logits) sumExp += std::exp(double(v - maxV));
  return double(logits[target] - maxV) - std::log(sumExp);
}

std::vector<std::pair<uint32_t, double>> topKLogProbs(std::span<const float> logits, size_t k) {
  float maxV = -INFINITY;
  for (float v : logits) maxV = std::max(maxV, v);
  double sumExp = 0.0;
  for (float v : logits) sumExp += std::exp(double(v - maxV));
  const double logZ = std::log(sumExp);

  std::vector<uint32_t> idx(logits.size());
  std::iota(idx.begin(), idx.end(), 0u);
  std::partial_sort(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(k), idx.end(),
                    [&](uint32_t a, uint32_t b) { return logits[a] > logits[b]; });
  std::vector<std::pair<uint32_t, double>> res;
  res.reserve(k);
  for (size_t i = 0; i < k; ++i) {
    const uint32_t id = idx[i];
    res.emplace_back(id, double(logits[id] - maxV) - logZ);
  }
  return res;
}

bool runParity(NemoChonkModel &model, const std::string &refPath) {
  NSDictionary *refs = loadJsonFile(refPath);
  const std::vector<std::string> order{"short", "p512", "p2500", "p6000"};
  bool allOk = true;

  std::printf("\n=== PARITY CHECK vs %s ===\n", refPath.c_str());
  for (const std::string &name : order) {
    NSString *key = [NSString stringWithUTF8String:name.c_str()];
    NSDictionary *entry = refs[key];
    if (!entry) continue;

    const std::vector<uint32_t> prompt = readTokenArray(entry[@"prompt_tokens"]);
    const std::vector<uint32_t> refSeq = readTokenArray(entry[@"all_steps_top1"]);
    NSDictionary *firstStep = entry[@"first_step"];
    const uint32_t refTop1 = [firstStep[@"id"] unsignedIntValue];
    const double refLogprob = [firstStep[@"logprob"] doubleValue];

    model.reset();
    const NemoChonkStepStats pf = model.prefill(prompt);
    const auto logits = model.logits();
    const auto top5 = topKLogProbs(logits, 5);
    const uint32_t gotTop1 = top5[0].first;
    const double gotRefLp = logSoftmaxOf(logits, refTop1);
    const double lpDiff = std::abs(gotRefLp - refLogprob);

    // Check top-5 logprob deltas against llama.cpp.
    double maxTop5Diff = 0.0;
    NSArray *refTop5 = firstStep[@"top_logprobs"];
    for (NSDictionary *item in refTop5) {
      const uint32_t tid = [item[@"id"] unsignedIntValue];
      const double rlp = [item[@"logprob"] doubleValue];
      maxTop5Diff = std::max(maxTop5Diff, std::abs(logSoftmaxOf(logits, tid) - rlp));
    }

    // Run greedy rollout for refSeq.size() tokens.
    std::vector<uint32_t> gotSeq;
    gotSeq.reserve(refSeq.size());
    uint32_t tok = gotTop1;
    gotSeq.push_back(tok);
    for (size_t s = 1; s < refSeq.size(); ++s) {
      (void)model.decode(tok);
      tok = model.argmaxToken();
      gotSeq.push_back(tok);
    }

    size_t matchCount = 0;
    for (size_t s = 0; s < refSeq.size(); ++s) {
      if (gotSeq[s] == refSeq[s]) ++matchCount;
    }

    const bool pass = (gotTop1 == refTop1) && (lpDiff < 0.05) && (matchCount >= std::min<size_t>(refSeq.size(), 8));
    allOk &= pass;
    std::printf("[%s] %-6s (prompt=%4zu): top1=%u (ref=%u) lp_diff=%.5f max_top5_lp_diff=%.5f "
                "greedy=%zu/%zu (prefill %.1f tok/s)\n",
                pass ? "PASS" : "FAIL", name.c_str(), prompt.size(), gotTop1, refTop1, lpDiff, maxTop5Diff,
                matchCount, refSeq.size(), double(prompt.size()) / pf.wallSeconds);
    if (matchCount != refSeq.size()) {
      std::printf("       ref_seq:");
      for (uint32_t t : refSeq) std::printf(" %u", t);
      std::printf("\n       got_seq:");
      for (uint32_t t : gotSeq) std::printf(" %u", t);
      std::printf("\n");
    }
  }
  return allOk;
}

void printProfileTable(const char *title, const std::vector<metal::DispatchTiming> &timings, double fusedMs) {
  struct Agg {
    uint64_t count = 0;
    double ms = 0.0;
  };
  std::map<std::string, Agg> byPipe;
  double totalMs = 0.0;
  for (const auto &d : timings) {
    const double ms = d.gpuSeconds * 1e3;
    byPipe[d.pipelineName].count++;
    byPipe[d.pipelineName].ms += ms;
    totalMs += ms;
  }
  std::vector<std::pair<std::string, Agg>> sorted(byPipe.begin(), byPipe.end());
  std::sort(sorted.begin(), sorted.end(), [](const auto &a, const auto &b) { return a.second.ms > b.second.ms; });

  std::printf("\n=== GPU PROFILE: %s ===\n", title);
  std::printf("Fused GPU time: %.2f ms | Sum of isolated dispatches: %.2f ms (%zu dispatches)\n",
              fusedMs, totalMs, timings.size());
  std::printf("%-48s %6s %9s %7s\n", "Pipeline", "Count", "GPU ms", "Share");
  for (const auto &[name, agg] : sorted) {
    std::printf("%-48s %6llu %9.3f %6.1f%%\n", name.c_str(), agg.count, agg.ms,
                totalMs > 0.0 ? (100.0 * agg.ms / totalMs) : 0.0);
  }
}

void runProfile(metal::MetalBackend &backend, NemoChonkModel &model, const std::vector<uint32_t> &longPrompt) {
  // 1) Dense prefill chunk (512 tokens at pos 0)
  const size_t nDense = std::min<size_t>(model.options().maxChunkRows, longPrompt.size());
  std::span<const uint32_t> denseChunk(longPrompt.data(), nDense);

  model.reset();
  const auto fusedDense = model.prefill(denseChunk); // warmup + fused timing
  model.reset();
  const auto fusedDense2 = model.prefill(denseChunk);

  model.reset();
  metal::BackendInstrumentation::setDispatchProfiling(backend, true);
  (void)model.prefill(denseChunk);
  auto denseTimings = metal::BackendInstrumentation::takeDispatchProfile(backend);
  metal::BackendInstrumentation::setDispatchProfiling(backend, false);
  printProfileTable("Prefill 512 tokens (dense DSA, pos 0..511)", denseTimings, fusedDense2.gpuSeconds * 1e3);

  // 2) Decode at pos 512 (dense DSA)
  const uint32_t tok0 = model.argmaxToken();
  const auto fusedDecDense = model.decode(tok0);
  metal::BackendInstrumentation::setDispatchProfiling(backend, true);
  (void)model.decode(model.argmaxToken());
  auto decDenseTimings = metal::BackendInstrumentation::takeDispatchProfile(backend);
  metal::BackendInstrumentation::setDispatchProfiling(backend, false);
  printProfileTable("Decode 1 token (dense DSA, pos ~513)", decDenseTimings, fusedDecDense.gpuSeconds * 1e3);

  // 3) Sparse prefill chunk & sparse decode (if longPrompt > 2560 tokens)
  if (longPrompt.size() >= 2560 + nDense) {
    model.reset();
    (void)model.prefill(std::span<const uint32_t>(longPrompt.data(), 2560));
    std::span<const uint32_t> sparseChunk(longPrompt.data() + 2560, nDense);
    const auto fusedSparse = model.prefill(sparseChunk);

    model.reset();
    (void)model.prefill(std::span<const uint32_t>(longPrompt.data(), 2560));
    metal::BackendInstrumentation::setDispatchProfiling(backend, true);
    (void)model.prefill(sparseChunk);
    auto sparseTimings = metal::BackendInstrumentation::takeDispatchProfile(backend);
    metal::BackendInstrumentation::setDispatchProfiling(backend, false);
    printProfileTable("Prefill 512 tokens (sparse top-2048 DSA, pos 2560..3071)", sparseTimings,
                      fusedSparse.gpuSeconds * 1e3);

    const auto fusedDecSparse = model.decode(model.argmaxToken());
    metal::BackendInstrumentation::setDispatchProfiling(backend, true);
    (void)model.decode(model.argmaxToken());
    auto decSparseTimings = metal::BackendInstrumentation::takeDispatchProfile(backend);
    metal::BackendInstrumentation::setDispatchProfiling(backend, false);
    printProfileTable("Decode 1 token (sparse top-2048 DSA, pos ~3073)", decSparseTimings,
                      fusedDecSparse.gpuSeconds * 1e3);

    // 4) Verify rows at the same depth, over real tokens so the routes differ from row to row.
    for (const uint32_t rows : {2u, 3u, 4u, 8u}) {
      const std::span<const uint32_t> tokens(longPrompt.data() + 100, rows);
      const std::vector<uint32_t> masks(rows, NEMO_ALLOW_ALL);
      double fused = 0.0;
      std::vector<metal::DispatchTiming> timings;
      for (int pass = 0; pass < 3; ++pass) {
        metal::BackendInstrumentation::setDispatchProfiling(backend, pass == 2);
        auto command = model.submitVerify(tokens, {}, masks);
        const auto stats = model.finishVerify(command);
        if (pass == 1) fused = stats.gpuSeconds * 1e3;
        if (pass == 2) timings = metal::BackendInstrumentation::takeDispatchProfile(backend);
        model.commitVerify(1);
      }
      metal::BackendInstrumentation::setDispatchProfiling(backend, false);
      const std::string title = "Verify " + std::to_string(rows) + " rows (sparse top-2048 DSA, pos ~3075)";
      printProfileTable(title.c_str(), timings, fused);
    }
  }
  (void)fusedDense;
}

double medianOf(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

void runBenchmark(NemoChonkModel &model, const std::string &promptsPath, uint32_t repeats,
                  uint32_t nPredict, const std::string &outPath) {
  NSDictionary *prompts = loadJsonFile(promptsPath);
  const std::vector<std::string> sizes{"512", "2048", "6000"};

  // Warmup (compile all Metal pipelines for both prefill and decode).
  {
    NSArray *arr = prompts[@"512"];
    const std::vector<uint32_t> wToks = readTokenArray(arr);
    model.reset();
    (void)model.prefill(wToks);
    uint32_t t = model.argmaxToken();
    for (int i = 0; i < 4; ++i) {
      (void)model.decode(t);
      t = model.argmaxToken();
    }
  }

  std::printf("\n=== BENCHMARK (repeats=%u, n_predict=%u, chunk=%u, int8=%s, ane_mixer=%s, ane_ffn=%s) ===\n",
              repeats, nPredict, model.options().maxChunkRows,
              model.options().int8Activations == ops::Int8Activations::On ? "on" : "off",
              model.aneMixer() ? "on" : "off", model.aneFfn() ? "on" : "off");

  NSMutableArray *jsonResults = [NSMutableArray array];

  for (const std::string &szKey : sizes) {
    NSArray *arr = prompts[[NSString stringWithUTF8String:szKey.c_str()]];
    if (!arr) continue;
    const std::vector<uint32_t> toks = readTokenArray(arr);

    std::vector<double> pfRates, ttfts, decRates, decGpuRates;
    NSMutableArray *runsJson = [NSMutableArray array];

    for (uint32_t r = 0; r < repeats; ++r) {
      model.reset();
      const auto t0 = Clock::now();
      const NemoChonkStepStats pf = model.prefill(toks);
      const double pfWall = std::chrono::duration<double>(Clock::now() - t0).count();
      uint32_t nextTok = model.argmaxToken();

      // Match llama.cpp eval timing: nPredict - 1 decode steps produce tokens 2..nPredict
      // (first token came from prefill). Report both nPredict-1 wall tok/s and GPU tok/s.
      const uint32_t decSteps = nPredict > 1 ? (nPredict - 1) : 1;
      double decGpu = 0.0;
      const auto d0 = Clock::now();
      for (uint32_t s = 0; s < decSteps; ++s) {
        const NemoChonkStepStats ds = model.decode(nextTok);
        decGpu += ds.gpuSeconds;
        nextTok = model.argmaxToken();
      }
      const double decWall = std::chrono::duration<double>(Clock::now() - d0).count();

      const double pfTokS = double(toks.size()) / pfWall;
      const double decTokS = double(decSteps) / decWall;
      const double decGpuTokS = double(decSteps) / decGpu;
      pfRates.push_back(pfTokS);
      ttfts.push_back(pfWall);
      decRates.push_back(decTokS);
      decGpuRates.push_back(decGpuTokS);

      std::printf("  size=%-4s (n=%4zu) rep=%u: prefill=%.2f tok/s (ttft=%.2fs, gpu=%.2fs) | "
                  "decode=%.2f tok/s (gpu=%.2f tok/s)\n",
                  szKey.c_str(), toks.size(), r + 1, pfTokS, pfWall, pf.gpuSeconds, decTokS, decGpuTokS);
      [runsJson addObject:@{
        @"prompt_n": @(toks.size()),
        @"prefill_tok_s": @(std::round(pfTokS * 100.0) / 100.0),
        @"ttft_s": @(std::round(pfWall * 100.0) / 100.0),
        @"prefill_gpu_s": @(std::round(pf.gpuSeconds * 1000.0) / 1000.0),
        @"decode_tok_s": @(std::round(decTokS * 100.0) / 100.0),
        @"decode_gpu_tok_s": @(std::round(decGpuTokS * 100.0) / 100.0),
        @"generated": @(nPredict),
      }];
    }

    const double medPf = medianOf(pfRates);
    const double medTtft = medianOf(ttfts);
    const double medDec = medianOf(decRates);
    const double medDecGpu = medianOf(decGpuRates);
    std::printf("MEDIAN size=%-4s (n=%4zu): prefill=%.2f tok/s (ttft=%.2fs) | decode=%.2f tok/s (gpu=%.2f tok/s)\n",
                szKey.c_str(), toks.size(), medPf, medTtft, medDec, medDecGpu);

    [jsonResults addObject:@{
      @"size_arg": @(std::stoi(szKey)),
      @"prompt_n": @(toks.size()),
      @"prefill_tok_s": @(std::round(medPf * 100.0) / 100.0),
      @"ttft_s": @(std::round(medTtft * 100.0) / 100.0),
      @"decode_tok_s": @(std::round(medDec * 100.0) / 100.0),
      @"decode_gpu_tok_s": @(std::round(medDecGpu * 100.0) / 100.0),
      @"runs": runsJson,
    }];
  }

  if (!outPath.empty()) {
    NSError *err = nil;
    NSData *data = [NSJSONSerialization dataWithJSONObject:jsonResults
                                                   options:NSJSONWritingPrettyPrinted
                                                     error:&err];
    if (!data) throw std::runtime_error("failed to serialize benchmark JSON");
    if (![data writeToFile:[NSString stringWithUTF8String:outPath.c_str()] atomically:YES])
      throw std::runtime_error("failed to write benchmark JSON to " + outPath);
    std::printf("Wrote benchmark results to %s\n", outPath.c_str());
  }
}

// Keep the one-lane model and two-lane model disjoint in time, including their weights.
void runLanesTest(metal::MetalBackend &backend, const std::string &path, NemoChonkOptions opts, uint32_t steps) {
  constexpr uint32_t pageSize = kv::kPageTokens;
  struct Reference {
    std::vector<uint32_t> prompt, tokens, pages;
    std::vector<float> logits;
    std::vector<uint8_t> state;
    std::vector<std::byte> kv;
  };
  std::array<Reference, 2> refs;
  const auto check = [](bool ok, const char *what, uint32_t lane, uint32_t step) {
    if (!ok) throw std::runtime_error(std::string(what) + " lane " + std::to_string(lane) +
                                      " step " + std::to_string(step));
  };
  if (steps < 8 || steps > opts.maxSeqLen || opts.maxChunkRows < NEMO_MAX_VERIFY_ROWS)
    throw std::invalid_argument("lanes2-test needs at least 8 decode steps and 8 chunk rows");
  uint32_t nextPage = 0;
  for (uint32_t lane : {0u, 1u}) {
    auto &ref = refs[lane];
    ref.prompt.resize(lane ? 2046u : 30u);
    for (uint32_t j = 0; j < ref.prompt.size(); ++j)
      ref.prompt[j] = 1100u + (j * 7919u + 71u * lane) % 6000u;
    ref.prompt.back() = 71000u + lane;
    ref.pages.resize((ref.prompt.size() + steps + pageSize - 1) / pageSize);
    std::iota(ref.pages.begin(), ref.pages.end(), nextPage);
    nextPage += static_cast<uint32_t>(ref.pages.size());
    std::reverse(ref.pages.begin(), ref.pages.end());
  }
  if (nextPage > NemoChonkModel::pageCount(opts.maxSeqLen) || refs[1].prompt.size() + steps > opts.maxSeqLen)
    throw std::invalid_argument("increase --max-seq to fit both prompts and outputs");

  double scalarSeconds = 0;
  {
    opts.lanes = 1;
    NemoChonkModel model(backend, path, opts);
    if (!model.hasMtp()) throw std::runtime_error("lanes2-test requires the MTP companion");
    for (auto &ref : refs) {
      model.reset();
      for (uint32_t j = 0; j < ref.pages.size(); ++j) model.clearPage(j);
      model.prefill(ref.prompt);
      ref.tokens.push_back(model.argmaxToken());
      ref.logits.resize(size_t{steps} * model.config().vocab);
      for (uint32_t j = 0; j < steps; ++j) {
        const auto start = Clock::now();
        model.decode(ref.tokens.back());
        const auto token = model.argmaxToken();
        scalarSeconds += std::chrono::duration<double>(Clock::now() - start).count();
        if (token == UINT32_MAX) throw std::runtime_error("nonfinite scalar logits");
        ref.tokens.push_back(token);
        std::memcpy(ref.logits.data() + size_t{j} * model.config().vocab, model.logits().data(),
                    model.logits().size_bytes());
      }
      ref.state.resize(model.stateSnapshotBytes());
      model.captureState(ref.state);
      const size_t bytes = model.kvPageBytes();
      ref.kv.resize(bytes * ref.pages.size());
      for (uint32_t j = 0; j < ref.pages.size(); ++j)
        model.readPage(j, std::span(ref.kv).subspan(j * bytes, bytes));
    }
  }

  opts.lanes = 2;
  NemoChonkModel model(backend, path, opts);
  if (!model.hasMtp()) throw std::runtime_error("MTP missing on paired load");
  const auto snapshot = [&](uint32_t lane) {
    std::vector<uint8_t> data(model.stateSnapshotBytes());
    model.captureState(data, lane);
    return data;
  };
  std::printf("lanes=1 %.2f tok/s (two independent prompts)\n", 2.0 * steps / scalarSeconds);
  for (bool speculate : {false, true}) {
    for (uint32_t lane : {0u, 1u}) {
      auto &ref = refs[lane];
      model.reset(lane);
      for (uint32_t page : ref.pages) model.clearPage(page);
      std::span<const uint32_t> src(ref.prompt);
      while (!src.empty()) {
        auto chunk = src.first(std::min<size_t>(src.size(), opts.maxChunkRows));
        auto cmd = model.submitChunk(chunk, chunk.size() == src.size(), ref.pages, {}, NEMO_ALLOW_ALL, lane);
        (void)model.finishChunk(cmd);
        src = src.subspan(chunk.size());
      }
      check(model.argmaxToken() == ref.tokens.front(), "prefill", lane, 0);
    }
    std::array<uint32_t, 2> done{};
    double seconds = 0;
    uint32_t drafted = 0, accepted = 0;
    for (uint32_t cycle = 0; done[0] < steps || done[1] < steps; ++cycle) {
      std::array<NemoDecodeLane, 2> batch{};
      std::array<std::array<uint32_t, 4>, 2> inputs{};
      uint32_t width = 0;
      const bool both = done[0] < steps && done[1] < steps;
      for (uint32_t i : {0u, 1u}) {
        const uint32_t lane = i ^ (cycle & 1u);
        if (done[lane] == steps) continue;
        const auto &ref = refs[lane];
        auto &in = inputs[lane];
        in[0] = ref.tokens[done[lane]];
        uint32_t supplied = 1, depth = 0;
        if (speculate && cycle == 1 && lane == 0) {
          depth = 2;
        } else if (speculate && cycle <= 2) {
          // Discard 4+4 and mixed MTP/lookup, then force rejection at 0 versus two accepts.
          supplied = cycle == 2 ? 3 : 4;
          std::copy_n(ref.tokens.begin(), supplied, in.begin());
          if (!lane) in[1] = (in[1] + 1) % model.config().vocab;
        } else if (speculate && both) {
          depth = std::min(steps - done[lane] - 1, lane == (cycle & 1u) ? 1u : 2u);
        }
        batch[width++] = {lane, {in.data(), supplied}, ref.pages, NEMO_ALLOW_ALL, depth, 0, 0.8f,
                          1000ULL * lane + cycle * 4ULL};
      }
      std::array<std::vector<uint8_t>, 2> before;
      const bool discard = speculate && cycle < 2;
      if (discard) before = {snapshot(0), snapshot(1)};
      const auto start = Clock::now();
      auto cmd = model.submitDecode({batch.data(), width});
      const bool verify = cmd.verify;
      if (verify) model.finishVerify(cmd);
      else (void)model.finishChunk(cmd);
      if (model.hasMtpProposalDist()) {
        for (const auto &in : std::span(batch).first(width)) {
          for (uint32_t j = 0; j < in.mtpDepth; ++j) {
            const auto d = model.mtpProposalDist(j, in.lane);
            check(d.token == model.draftedToken(j, in.lane) &&
                  std::abs(std::accumulate(d.probs.begin(), d.probs.end(), 0.0) - 1.0) < 1e-5,
                  "proposal distribution", in.lane, cycle);
          }
        }
      }
      if (discard) {
        check(verify && cmd.rows == (cycle ? 7u : 8u), "packed rows", 0, cycle);
        for (uint32_t lane : {0u, 1u}) {
          model.commitVerify(0, lane);
          check(snapshot(lane) == before[lane] && model.length(lane) == refs[lane].prompt.size(),
                "rollback", lane, cycle);
        }
        continue;
      }
      for (uint32_t i = 0; i < width; ++i) {
        const auto &r = cmd.ranges[i];
        const auto lane = r.lane;
        const auto &ref = refs[lane];
        uint32_t keep = 1;
        while (keep < r.count && model.argmaxTokenAt(r.offset + keep - 1) == model.draftedToken(keep - 1, lane))
          ++keep;
        if (speculate && cycle == 2) {
          check(keep == (lane ? 3u : 1u), "divergence", lane, cycle);
          std::vector<uint8_t> boundary(model.stateSnapshotBytes());
          model.captureVerifySlot(keep - 1, boundary, lane);
          model.commitVerify(keep, lane);
          check(boundary == snapshot(lane), "verification snapshot", lane, cycle);
        } else if (verify) {
          model.commitVerify(keep, lane);
        }
        if (batch[i].mtpDepth) {
          drafted += r.count - 1;
          accepted += keep - 1;
        }
        for (uint32_t j = 0; j < keep; ++j)
          check(model.argmaxTokenAt(r.offset + j) == ref.tokens[done[lane] + j + 1], "greedy", lane, done[lane] + j);
        done[lane] += keep;
        check(model.length(lane) == ref.prompt.size() + done[lane], "position", lane, cycle);
      }
      if (!speculate || cycle > 2) seconds += std::chrono::duration<double>(Clock::now() - start).count();
      for (uint32_t i = 0; i < width; ++i) {
        const auto &r = cmd.ranges[i];
        const auto &ref = refs[r.lane];
        const uint32_t first = r.position - static_cast<uint32_t>(ref.prompt.size());
        for (uint32_t j = first; j < done[r.lane]; ++j) {
          const auto got = model.logitsAt(r.offset + j - first);
          check(!std::memcmp(got.data(), ref.logits.data() + size_t{j} * got.size(), got.size_bytes()),
                "logit bits", r.lane, j);
        }
      }
    }
    for (uint32_t lane : {0u, 1u}) {
      const auto &ref = refs[lane];
      check(snapshot(lane) == ref.state, "GDP or readout bits", lane, steps);
      std::vector<std::byte> page(model.kvPageBytes());
      for (size_t j = 0; j < ref.pages.size(); ++j) {
        model.readPage(ref.pages[j], page);
        check(!std::memcmp(page.data(), ref.kv.data() + j * page.size(), page.size()), "DSA or MTP KV bits", lane, j);
      }
    }
    check(!speculate || drafted, "missing MTP verification", 0, 0);
    std::printf("PASS lanes=2 %s combined %.2f tok/s, MTP accepted %u/%u\n",
                speculate ? "speculative" : "plain", (2.0 * steps - (speculate ? 4 : 0)) / seconds, accepted, drafted);
  }
}

bool runVerifyTest(NemoChonkModel &model) {
  std::printf("\n=== VERIFY TRANSACTIONAL TEST (GDP + DSA + Argmax parity & timing) ===\n");
  bool allOk = true;
  const uint32_t maxBoundary = 3080;
  std::vector<uint32_t> seedPrompt(maxBoundary, 1032u);
  for (size_t i = 0; i < seedPrompt.size(); ++i) {
    seedPrompt[i] = 1032u + static_cast<uint32_t>((i * 17u) % 2000u);
  }

  const std::array<uint32_t, 3> testPositions{28u, 2045u, 3072u};
  for (uint32_t P : testPositions) {
    model.reset();
    model.prefill(std::span<const uint32_t>(seedPrompt).first(P));
    std::vector<uint8_t> snapBase(model.stateSnapshotBytes());
    model.captureState(snapBase);
    const uint32_t anchor = model.argmaxToken();

    std::vector<uint32_t> seqInput(NEMO_MAX_VERIFY_ROWS);
    std::vector<uint32_t> scalarPreds(NEMO_MAX_VERIFY_ROWS);
    std::vector<std::vector<uint8_t>> scalarStates(NEMO_MAX_VERIFY_ROWS, std::vector<uint8_t>(snapBase.size()));
    std::vector<float> scalarLastLogits;
    std::vector<std::vector<float>> scalarLogits;

    uint32_t cur = anchor;
    for (uint32_t k = 0; k < NEMO_MAX_VERIFY_ROWS; ++k) {
      seqInput[k] = cur;
      model.decode(cur);
      const uint32_t pred = model.argmaxToken();
      scalarPreds[k] = pred;
      model.captureState(scalarStates[k]);
      scalarLogits.emplace_back(model.logits().begin(), model.logits().end());
      if (k + 1 == NEMO_MAX_VERIFY_ROWS) {
        const auto lg = model.logits();
        scalarLastLogits.assign(lg.begin(), lg.end());
      }
      cur = pred;
    }

    // Check rollback commitVerify(0) preserves state byte-for-byte
    model.restoreState(P, snapBase);
    std::vector<uint32_t> masks(NEMO_MAX_VERIFY_ROWS, NEMO_ALLOW_ALL);
    auto vcmd0 = model.submitVerify(seqInput, {}, masks);
    model.finishVerify(vcmd0);
    model.commitVerify(0);
    std::vector<uint8_t> afterRollback(snapBase.size());
    model.captureState(afterRollback);
    const bool rbOk = (model.length() == P) && (afterRollback == snapBase);

    // Check bit-exact N=1 and N=2 parity (both use GgufColumn tile like scalar decode),
    // and verify slot==postCommit bit-exactness, length, and finite logits for N=4 and N=8 (GgufRegister MMA).
    bool exactOk = true;
    bool slotOk = true;
    bool finiteOk = true;
    uint32_t tokMatches = 0;
    uint32_t tokTotal = 0;
    float maxLogitDiff = 0.0f;

    std::string bits;
    for (uint32_t N : {1u, 2u, 3u, 4u, 5u, 8u}) {
      model.restoreState(P, snapBase);
      std::vector<uint32_t> subIn(seqInput.begin(), seqInput.begin() + N);
      std::vector<uint32_t> subMasks(N, NEMO_ALLOW_ALL);
      auto vcmd = model.submitVerify(subIn, {}, subMasks);
      model.finishVerify(vcmd);

      for (uint32_t j = 0; j < N; ++j) {
        bool nonfinite = false;
        const uint32_t vp = model.argmaxTokenAt(j, &nonfinite);
        if (nonfinite || vp == UINT32_MAX) {
          std::printf("  FAIL P=%u N=%u row=%u nonfinite\n", P, N, j);
          finiteOk = false;
        }
        ++tokTotal;
        if (vp == scalarPreds[j]) {
          ++tokMatches;
        } else if (N <= 2u) {
          std::printf("  FAIL P=%u N=%u row=%u verify_tok=%u scalar_tok=%u\n", P, N, j, vp, scalarPreds[j]);
          exactOk = false;
        }
        if (N == NEMO_MAX_VERIFY_ROWS && j + 1 == N) {
          const auto vlg = model.logitsAt(j);
          for (size_t v = 0; v < vlg.size(); ++v) {
            maxLogitDiff = std::max(maxLogitDiff, std::fabs(vlg[v] - scalarLastLogits[v]));
          }
        }
      }

      bool sameBits = true;
      for (uint32_t j = 0; j < N; ++j) {
        const auto row = model.logitsAt(j);
        sameBits = sameBits && std::memcmp(row.data(), scalarLogits[j].data(), row.size_bytes()) == 0;
      }

      const uint32_t commitK = (N >= 4u) ? (N - 1u) : N;
      std::vector<uint8_t> slotSnap(snapBase.size());
      model.captureVerifySlot(commitK - 1u, slotSnap);
      model.commitVerify(commitK);
      std::vector<uint8_t> postCommit(snapBase.size());
      model.captureState(postCommit);
      if (model.length() != P + commitK || postCommit != slotSnap) {
        std::printf("  FAIL P=%u N=%u k=%u verify slot mismatch after commit\n", P, N, commitK);
        slotOk = false;
      }
      sameBits = sameBits && postCommit == scalarStates[commitK - 1u];
      bits += " N=" + std::to_string(N) + (sameBits ? ":exact" : ":DIFFERENT");
      if (N <= 2u && postCommit != scalarStates[commitK - 1u]) {
        std::printf("  FAIL P=%u N=%u k=%u N<=2 state mismatch vs scalar\n", P, N, commitK);
        exactOk = false;
      }
      if (commitK < NEMO_MAX_VERIFY_ROWS && N <= 2u) {
        model.decode(seqInput[commitK]);
        const uint32_t contPred = model.argmaxToken();
        if (contPred != scalarPreds[commitK]) {
          std::printf("  FAIL P=%u N=%u k=%u post-commit cont=%u scalar=%u\n",
                      P, N, commitK, contPred, scalarPreds[commitK]);
          exactOk = false;
        }
      }
    }

    const bool posOk = rbOk && exactOk && slotOk && finiteOk;
    if (!posOk) allOk = false;
    std::printf("  P=%-4u: rollback=%s col_exact(N1..2)=%s slot_exact=%s finite=%s tok_match=%u/%u max_logit_diff=%.4f\n",
                P, rbOk ? "PASS" : "FAIL", exactOk ? "PASS" : "FAIL", slotOk ? "PASS" : "FAIL",
                finiteOk ? "PASS" : "FAIL", tokMatches, tokTotal, maxLogitDiff);
    std::printf("    all logits and states against one token at a time:%s\n", bits.c_str());
  }

  // Timing sweep for N=1, 2, 3, 4, 8 at sparse P=3072
  std::vector<uint8_t> snap3k(model.stateSnapshotBytes());
  model.captureState(snap3k);
  std::printf("  Verify cycles at P=3072 (sparse top-2048), GPU ms at 10/50/90 %%, wall median:\n");
  // Equal rows share their experts, spread ones do not. One accepted row a cycle, as after a rejected draft.
  for (const bool spread : {false, true}) {
    for (uint32_t N : {1u, 2u, 3u, 4u, 8u}) {
      const std::vector<uint32_t> masks(N, NEMO_ALLOW_ALL);
      std::vector<double> wall, gpu;
      model.restoreState(3072u, snap3k);
      for (uint32_t r = 0; r < 34u; ++r) {
        std::vector<uint32_t> tin(N, 1032u);
        if (spread)
          for (uint32_t i = 0; i < N; ++i) tin[i] = 1032u + (977u * i + 7919u * r) % 100000u;
        const auto t0 = Clock::now();
        double gpuMs = 0.0;
        if (N == 1u) {
          gpuMs = model.decode(tin[0]).gpuSeconds * 1e3;
        } else {
          auto cmd = model.submitVerify(tin, {}, masks);
          gpuMs = model.finishVerify(cmd).gpuSeconds * 1e3;
          model.commitVerify(1u);
        }
        if (r < 4u) continue;
        wall.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        gpu.push_back(gpuMs);
      }
      std::sort(gpu.begin(), gpu.end());
      std::printf("    %s N=%u: gpu %.1f / %.1f / %.1f wall=%.2f\n", spread ? "spread" : "equal ", N, gpu[3], gpu[15],
                  gpu[27], medianOf(wall));
    }
  }
  return allOk;
}

bool runMtpBench(NemoChonkModel &model, const std::vector<uint32_t> &benchPrompt) {
  if (!model.hasMtp()) {
    std::printf("\n=== MTP BENCH === SKIPPED (hasMtp == false)\n");
    return true;
  }
  std::printf("\n=== MTP BENCH ===\n");
  bool allOk = true;
  const std::vector<uint32_t> ctxSizes{200u, 600u, 2040u, 2060u, 3072u};
  constexpr uint32_t kGenTokens = 64u;
  constexpr uint32_t kRepeats = 3u;

  for (uint32_t ctxLen : ctxSizes) {
    if (ctxLen + kGenTokens + 16u > model.options().maxSeqLen) continue;
    const bool usingReal = benchPrompt.size() >= ctxLen;
    std::vector<uint32_t> prompt(ctxLen);
    if (usingReal) {
      prompt.assign(benchPrompt.begin(), benchPrompt.begin() + ctxLen);
    } else {
      for (uint32_t i = 0; i < ctxLen; ++i) {
        prompt[i] = 2000u + ((i * 7919u + (i >> 3) * 131u) % 6000u);
      }
    }
    model.reset();
    (void)model.prefill(prompt);
    uint32_t seedTok = model.argmaxToken();
    for (uint32_t w = 0; w < 16u; ++w) {
      (void)model.decode(seedTok);
      seedTok = model.argmaxToken();
    }
    const uint32_t basePos = model.length();
    std::vector<uint8_t> snap(model.stateSnapshotBytes());
    model.captureState(snap);

    const bool compare = model.hasMtpProposalDist();
    for (uint32_t mode = 0; mode <= uint32_t(compare); ++mode) {
      NemoProxyBenchmark::enable(model, mode != 0);
      model.restoreState(basePos, snap);
      auto cmd = model.submitVerifyMtp(seedTok, 2u, {}, ~0u);
      model.finishVerify(cmd);
      model.commitVerify(1u);
    }

    std::printf("\n  Context P=%u [%s] (generating %u greedy tokens):\n",
                basePos, usingReal ? "tekken" : "synth", kGenTokens);
    std::vector<uint32_t> refSeq;

    for (uint32_t depth = 0; depth <= 3u; ++depth) {
      for (uint32_t mode = 0; mode <= uint32_t(compare && depth); ++mode) {
        NemoProxyBenchmark::enable(model, mode != 0);
        std::vector<double> wallMs;
        double lastAcceptRate = 0.0;
        double lastCycleAcc = 1.0;
        uint32_t exactMatches = 0;

        for (uint32_t r = 0; r < kRepeats; ++r) {
          model.restoreState(basePos, snap);
          uint32_t tok = seedTok;
          uint32_t emitted = 0;
          uint32_t draftedTotal = 0;
          uint32_t acceptedDraft = 0;
          uint32_t cycles = 0;
          std::vector<uint32_t> seq;
          seq.reserve(kGenTokens);

          const auto t0 = Clock::now();
          if (depth == 0u) {
            for (uint32_t s = 0; s < kGenTokens; ++s) {
              (void)model.decode(tok);
              seq.push_back(tok);
              tok = model.argmaxTokenAt(0);
            }
            emitted = kGenTokens;
            cycles = kGenTokens;
          } else {
            while (emitted < kGenTokens) {
              auto cmd = model.submitVerifyMtp(tok, depth, {}, ~0u);
              model.finishVerify(cmd);
              draftedTotal += depth;
              seq.push_back(tok);
              uint32_t accepted = 1u;
              uint32_t nextAnchor = UINT32_MAX;
              bool stopCycle = false;
              for (uint32_t j = 0; j < depth; ++j) {
                const uint32_t next = model.argmaxTokenAt(j);
                if (next != model.draftedToken(j)) {
                  nextAnchor = next;
                  stopCycle = true;
                  break;
                }
                if (emitted + accepted >= kGenTokens) {
                  stopCycle = true;
                  break;
                }
                seq.push_back(next);
                ++accepted;
                ++acceptedDraft;
              }
              if (!stopCycle) {
                nextAnchor = model.argmaxTokenAt(depth);
              }
              model.commitVerify(accepted);
              emitted += accepted;
              tok = nextAnchor;
              ++cycles;
            }
          }
          const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
          wallMs.push_back(ms);

          if (r == 0u) {
            if (depth == 0u) {
              refSeq = seq;
              exactMatches = kGenTokens;
            } else {
              for (size_t i = 0; i < std::min(seq.size(), refSeq.size()); ++i) {
                if (seq[i] == refSeq[i]) ++exactMatches;
              }
            }
            lastAcceptRate = draftedTotal ? (100.0 * double(acceptedDraft) / double(draftedTotal)) : 0.0;
            lastCycleAcc = cycles ? (double(emitted) / double(cycles)) : 1.0;
          }
        }
        const double medMs = medianOf(wallMs);
        const double tokPerSec = (double(kGenTokens) * 1000.0) / medMs;
        const double msPerTok = medMs / double(kGenTokens);
        if (exactMatches != kGenTokens) allOk = false;
        std::printf("    depth=%u %-6s %.2f tok/s (%.2f ms/tok) | accept=%.1f%% avg_step=%.2f | parity=%u/%u\n",
                    depth, depth ? (mode ? "proxy" : "full") : "target", tokPerSec, msPerTok, lastAcceptRate, lastCycleAcc, exactMatches, kGenTokens);
      }
    }
  }
  return allOk;
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      if (argc < 3) {
        std::fprintf(stderr, "usage: %s METALLIB GGUF_PATH [--parity REF] [--bench PROMPTS] "
                             "[--repeats N] [--n-predict N] [--out JSON] [--lanes2-test] [--linear-bench] [--route-test] [--proxy-restore-test] [--proxy-test] [--mtp-bench] [--mtp-prompts JSON] [--profile] [--chunk N] [--int8]\n",
                     argv[0]);
        return 2;
      }
      const std::string metallibPath = argv[1];
      const std::string ggufPath = argv[2];
      std::string parityPath, benchPath, mtpPromptsPath, outPath;
      uint32_t repeats = 3;
      uint32_t nPredict = 128;
      bool doProfile = false, doLinearBench = false;
      bool doVerifyTest = false;
      bool lanesTest = false;
      bool doMtpBench = false, doProxyTest = false, doRouteTest = false, doRestoreTest = false;
      NemoChonkOptions opts{};

      for (int i = 3; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--parity" && i + 1 < argc) parityPath = argv[++i];
        else if (arg == "--bench" && i + 1 < argc) benchPath = argv[++i];
        else if (arg == "--out" && i + 1 < argc) outPath = argv[++i];
        else if (arg == "--repeats" && i + 1 < argc) repeats = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (arg == "--n-predict" && i + 1 < argc) nPredict = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (arg == "--chunk" && i + 1 < argc) opts.maxChunkRows = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (arg == "--max-seq" && i + 1 < argc) opts.maxSeqLen = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (arg == "--int8") opts.int8Activations = ops::Int8Activations::On;
        else if (arg == "--kv-format" && i + 1 < argc) {
          const std::string fmt = argv[++i];
          if (fmt == "bf16") opts.kvFormat = NemoKvFormat::BFloat16;
          else if (fmt == "fp8") opts.kvFormat = NemoKvFormat::Fp8E4M3;
          else {
            std::fprintf(stderr, "invalid --kv-format (expected bf16 or fp8): %s\n", fmt.c_str());
            return 2;
          }
        }
        else if (arg == "--no-ane-mixer") opts.aneMixer = false;
        else if (arg == "--ane-mixer") opts.aneMixer = true;
        else if (arg == "--ane-gdp-moe-blocks" && i + 1 < argc)
          opts.aneGdpMoeBlocks = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (arg == "--ane-gdp-dense-blocks" && i + 1 < argc)
          opts.aneGdpDenseBlocks = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (arg == "--no-ane-dsa-moe") opts.aneDsaMoe = false;
        else if (arg == "--no-ane-ffn") opts.aneFfn = false;
        else if (arg == "--ane-ffn") opts.aneFfn = true;
        else if (arg == "--ane-ffn-cols" && i + 1 < argc)
          opts.aneFfnBlockCols = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (arg == "--ane-dense-ffn-blocks" && i + 1 < argc)
          opts.aneDenseFfnBlocks = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (arg == "--ane-shared-ffn-blocks" && i + 1 < argc)
          opts.aneSharedFfnBlocks = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (arg == "--ane-min-rows" && i + 1 < argc)
          opts.aneMinRows = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (arg == "--linear-bench") doLinearBench = true;
        else if (arg == "--profile") doProfile = true;
        else if (arg == "--exact-rows" && i + 1 < argc)
          opts.exactVerifyRows = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (arg == "--lanes2-test") lanesTest = true;
        else if (arg == "--verify-test") doVerifyTest = true;
        else if (arg == "--proxy-restore-test") doRestoreTest = true;
        else if (arg == "--route-test") doRouteTest = true;
        else if (arg == "--proxy-test") doProxyTest = true;
        else if (arg == "--mtp-bench") doMtpBench = true;
        else if (arg == "--mtp-prompts" && i + 1 < argc) mtpPromptsPath = argv[++i];
        else {
          std::fprintf(stderr, "unknown argument: %s\n", arg.c_str());
          return 2;
        }
      }

      metal::MetalBackend backend(metallibPath);
      const auto &caps = backend.capabilities();
      std::printf("Device: %s (Apple%u, %u cores)\n", caps.deviceName.c_str(),
                  caps.appleGpuFamily, caps.plannedGpuCores());

      if (lanesTest) {
        runLanesTest(backend, ggufPath, opts, nPredict);
        return 0;
      }
      const auto tLoad = Clock::now();
      NemoChonkModel model(backend, ggufPath, opts);
      const double loadS = std::chrono::duration<double>(Clock::now() - tLoad).count();
      const auto mem = backend.memoryStats();
      std::printf("Loaded NemoChonk in %.2fs | weights=%.2f GiB state=%.1f MiB scratch=%.1f MiB "
                  "ane=%.2f GiB (mixer=%u, ffn=%u blocks) | Metal allocated=%.2f GiB (device=%.2f GiB)\n",
                  loadS, double(model.weightBytes()) / (1024.0 * 1024.0 * 1024.0),
                  double(model.stateBytes()) / (1024.0 * 1024.0),
                  double(model.scratchBytes()) / (1024.0 * 1024.0),
                  double(model.aneBytes()) / (1024.0 * 1024.0 * 1024.0),
                  model.aneMixer() ? model.aneMixer()->totalBlocks() : 0u,
                  model.aneFfn() ? model.aneFfn()->totalBlocks() : 0u,
                  double(mem.allocatedBytes) / (1024.0 * 1024.0 * 1024.0),
                  double(mem.deviceCurrentAllocatedBytes) / (1024.0 * 1024.0 * 1024.0));

      int exitCode = 0;
      if (doLinearBench && !NemoProxyBenchmark::linearBench(model, repeats)) exitCode = 1;
      if (doRouteTest) NemoProxyBenchmark::routeTest(model);
      if (doRestoreTest) NemoProxyBenchmark::restoreTest(model);
      if (!parityPath.empty()) {
        if (!runParity(model, parityPath)) exitCode = 1;
      }
      if (!benchPath.empty()) {
        runBenchmark(model, benchPath, repeats, nPredict, outPath);
      }
      if (doVerifyTest) {
        if (!runVerifyTest(model)) exitCode = 1;
      }
      if (doMtpBench || doProxyTest) {
        std::vector<uint32_t> mtpPrompt;
        const std::string &srcPath = !mtpPromptsPath.empty() ? mtpPromptsPath : benchPath;
        if (!srcPath.empty()) {
          NSDictionary *p = loadJsonFile(srcPath);
          mtpPrompt = readTokenArray(p[@"6000"]);
        }
        if (doProxyTest && !NemoProxyBenchmark::test(model, mtpPrompt, nPredict)) exitCode = 1;
        if (doMtpBench && !runMtpBench(model, mtpPrompt)) exitCode = 1;
      }
      if (doProfile) {
        std::vector<uint32_t> profPrompt;
        if (!benchPath.empty()) {
          NSDictionary *p = loadJsonFile(benchPath);
          profPrompt = readTokenArray(p[@"6000"]);
        } else {
          profPrompt.assign(3200, 1032u);
        }
        runProfile(backend, model, profPrompt);
      }
      if (const auto *ane = model.aneMixer()) {
        const auto &s = ane->served();
        std::printf("ANE mixer summary: commands=%llu evals=%llu ane_total=%.1f ms (%.2f ms/eval)\n",
                    s.commands, s.evaluations, s.milliseconds,
                    s.evaluations ? (s.milliseconds / double(s.evaluations)) : 0.0);
      }
      if (const auto *ffn = model.aneFfn()) {
        const auto &s = ffn->served();
        std::printf("ANE FFN summary:   commands=%llu evals=%llu ane_total=%.1f ms (%.2f ms/eval)\n",
                    s.commands, s.evaluations, s.milliseconds,
                    s.evaluations ? (s.milliseconds / double(s.evaluations)) : 0.0);
      }
      return exitCode;
    } catch (const std::exception &e) {
      std::fprintf(stderr, "nemochonk-benchmark error: %s\n", e.what());
      return 1;
    }
  }
}
