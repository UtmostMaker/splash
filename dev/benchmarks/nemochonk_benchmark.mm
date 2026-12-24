// Benchmark, parity verification, and per-pipeline GPU profiler for NemoChonk in Splash.
//
// Usage:
//   nemochonk-benchmark METALLIB GGUF_PATH
//     [--parity REF_JSON]
//     [--bench PROMPTS_JSON] [--repeats N] [--n-predict N] [--out OUT_JSON]
//     [--lanes2-test] [--profile] [--chunk N] [--max-seq N] [--int8]

#include "metal/BackendInstrumentation.hpp"
#include "metal/MetalBackend.hpp"
#include "model/NemoChonk.hpp"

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
        batch[width++] = {lane, {in.data(), supplied}, ref.pages, NEMO_ALLOW_ALL, depth};
      }
      std::array<std::vector<uint8_t>, 2> before;
      const bool discard = speculate && cycle < 2;
      if (discard) before = {snapshot(0), snapshot(1)};
      const auto start = Clock::now();
      auto cmd = model.submitDecode({batch.data(), width});
      const bool verify = cmd.verify;
      if (verify) model.finishVerify(cmd);
      else (void)model.finishChunk(cmd);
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

    uint32_t cur = anchor;
    for (uint32_t k = 0; k < NEMO_MAX_VERIFY_ROWS; ++k) {
      seqInput[k] = cur;
      model.decode(cur);
      const uint32_t pred = model.argmaxToken();
      scalarPreds[k] = pred;
      model.captureState(scalarStates[k]);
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

    for (uint32_t N : {1u, 2u, 4u, 8u}) {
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

    // Warmup MTP verify pipeline on throwaway step before timing.
    {
      auto cmd = model.submitVerifyMtp(seedTok, 2u, {}, ~0u);
      model.finishVerify(cmd);
      model.commitVerify(1u);
    }

    std::printf("\n  Context P=%u [%s] (generating %u greedy tokens):\n",
                basePos, usingReal ? "tekken" : "synth", kGenTokens);
    std::vector<uint32_t> refSeq;

    for (uint32_t depth = 0; depth <= 3u; ++depth) {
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
      if (depth == 1u && exactMatches != kGenTokens) allOk = false;
      std::printf("    depth=%u: %.2f tok/s (%.2f ms/tok) | accept=%.1f%% avg_step=%.2f | parity=%u/%u\n",
                  depth, tokPerSec, msPerTok, lastAcceptRate, lastCycleAcc, exactMatches, kGenTokens);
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
                             "[--repeats N] [--n-predict N] [--out JSON] [--lanes2-test] [--profile] [--chunk N] [--int8]\n",
                     argv[0]);
        return 2;
      }
      const std::string metallibPath = argv[1];
      const std::string ggufPath = argv[2];
      std::string parityPath, benchPath, mtpPromptsPath, outPath;
      uint32_t repeats = 3;
      uint32_t nPredict = 128;
      bool doProfile = false;
      bool doVerifyTest = false;
      bool lanesTest = false;
      bool doMtpBench = false;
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
        else if (arg == "--profile") doProfile = true;
        else if (arg == "--lanes2-test") lanesTest = true;
        else if (arg == "--verify-test") doVerifyTest = true;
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
      if (!parityPath.empty()) {
        if (!runParity(model, parityPath)) exitCode = 1;
      }
      if (!benchPath.empty()) {
        runBenchmark(model, benchPath, repeats, nPredict, outPath);
      }
      if (doVerifyTest) {
        if (!runVerifyTest(model)) exitCode = 1;
      }
      if (doMtpBench) {
        std::vector<uint32_t> mtpPrompt;
        const std::string &srcPath = !mtpPromptsPath.empty() ? mtpPromptsPath : benchPath;
        if (!srcPath.empty()) {
          NSDictionary *p = loadJsonFile(srcPath);
          mtpPrompt = readTokenArray(p[@"6000"]);
        }
        if (!runMtpBench(model, mtpPrompt)) exitCode = 1;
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
