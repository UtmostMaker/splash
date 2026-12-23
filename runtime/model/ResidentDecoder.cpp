#include "model/ResidentDecoder.hpp"
#include "model/LookupProposals.hpp"

#include "AwakeClock.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace splash::model {
namespace {

constexpr uint32_t kRows = NemoChonkModel::defaultChunkRows;
constexpr uint32_t kEnd = 2, kTools = 5, kCall = 9, kArgs = 32, kThink = 34, kEndThink = 35, kText = 1000;

class Step final : public ModelBatchTicket {
public:
  Step(size_t width, NemoChonkModel &model, ModelTelemetry &metrics)
      : model(model), telemetry(metrics), results(width) {}

  bool ready() const noexcept override { return !pending || pending->ticket.ready(); }

  void drain() {
    if (pending) {
      gpu += verifyPending ? model.finishVerify(*pending).gpuSeconds : model.finishChunk(*pending).gpuSeconds;
      pending.reset();
    }
    for (size_t i = 0; i < results.size(); ++i) {
      if (finish[i]) finish[i](results[i]);
      finish[i] = {};
    }
  }

  std::vector<ModelStepResult> wait() override {
    drain();
    timing.wallMilliseconds = awakeMilliseconds() - started;
    if (results.front().consumedPromptTokens) {
      for (const auto &result : results) telemetry.targetPrefillRows += result.consumedPromptTokens;
      telemetry.totalPrefillGpuSeconds += telemetry.lastPrefillGpuSeconds = gpu;
      telemetry.totalPrefillWallSeconds += telemetry.lastPrefillWallSeconds = timing.wallMilliseconds / 1000.0;
    } else {
      telemetry.totalDecodeGpuSeconds += telemetry.lastDecodeGpuSeconds = gpu;
      telemetry.totalDecodeWallSeconds += telemetry.lastDecodeWallSeconds = timing.wallMilliseconds / 1000.0;
    }
    return std::move(results);
  }

  CommandSample sample() const noexcept override { return timing; }

  NemoChonkModel &model;
  ModelTelemetry &telemetry;
  double started = awakeMilliseconds();
  double gpu = 0.0;
  CommandSample timing;
  std::optional<NemoPendingCommand> pending;
  bool verifyPending = false;
  std::vector<ModelStepResult> results;
  std::array<std::function<void(ModelStepResult &)>, NemoChonkModel::maxLanes> finish;
};

} // namespace

struct ResidentDecoder::StatePool final {
  static constexpr uint32_t kSlots = 32;

  StatePool(metal::MetalBackend &backend, uint64_t slotBytes) : slotBytes(slotBytes) {
    buffers.reserve(kSlots);
    freeIndices.reserve(kSlots);
    for (uint32_t i = 0; i < kSlots; ++i) {
      buffers.push_back(backend.allocateBuffer(slotBytes, metal::BufferStorage::Shared,
                                               "nemochonk/state-snapshot-" + std::to_string(i)));
      freeIndices.push_back(kSlots - 1u - i);
    }
  }

  std::optional<uint32_t> acquire() {
    std::lock_guard lock(mu);
    if (freeIndices.empty()) return std::nullopt;
    const uint32_t idx = freeIndices.back();
    freeIndices.pop_back();
    return idx;
  }

  void release(uint32_t idx) {
    std::lock_guard lock(mu);
    freeIndices.push_back(idx);
  }

  uint64_t slotBytes = 0;
  std::mutex mu;
  std::vector<metal::MetalBuffer> buffers;
  std::vector<uint32_t> freeIndices;
};

struct ResidentDecoder::StateStaging final {
  explicit StateStaging(uint64_t bytes) : buffer(bytes) {}
  std::vector<std::byte> buffer;
  std::atomic<uint32_t> writes{0};
};

namespace {

struct NemoStateSlot final {
  NemoStateSlot(std::shared_ptr<ResidentDecoder::StatePool> pool, uint32_t index)
      : pool(std::move(pool)), index(index) {}
  ~NemoStateSlot() {
    if (pool) pool->release(index);
  }
  NemoStateSlot(const NemoStateSlot &) = delete;
  NemoStateSlot &operator=(const NemoStateSlot &) = delete;

  std::span<uint8_t> span() noexcept {
    auto *p = static_cast<uint8_t *>(pool->buffers[index].contents());
    return {p, pool->slotBytes};
  }
  std::span<const uint8_t> span() const noexcept {
    const auto *p = static_cast<const uint8_t *>(pool->buffers[index].contents());
    return {p, pool->slotBytes};
  }
  std::span<const std::byte> byteSpan() const noexcept {
    const auto *p = static_cast<const std::byte *>(pool->buffers[index].contents());
    return {p, pool->slotBytes};
  }

  std::shared_ptr<ResidentDecoder::StatePool> pool;
  uint32_t index = 0;
};

class NemoStateReservation final : public StateReservation {
public:
  NemoStateReservation(uint64_t owner, std::shared_ptr<NemoStateSlot> s)
      : owner(owner), slot(std::move(s)) {}
  uint64_t owner;
  std::shared_ptr<NemoStateSlot> slot;
};

class NemoCompositeState;

class NemoFileOffload final : public StateOffload {
public:
  NemoFileOffload(std::shared_ptr<SlotFile::Operation> operation,
                  std::shared_ptr<const CompositeState> state,
                  std::shared_ptr<ResidentDecoder::StateStaging> staging,
                  std::shared_ptr<NemoStateSlot> ramSlot = {})
      : ramSlot_(std::move(ramSlot)),
        staging_(std::move(staging)),
        state_(std::move(state)),
        operation_(std::move(operation)) {
    if (staging_) ++staging_->writes;
  }
  ~NemoFileOffload() override {
    if (operation_) operation_->drain();
    if (staging_) --staging_->writes;
    ramSlot_.reset();
  }
  [[nodiscard]] bool ready() const noexcept override { return operation_->ready(); }
  [[nodiscard]] bool finish() override { return operation_->wait(); }
  [[nodiscard]] const std::shared_ptr<const CompositeState> &state() const noexcept override { return state_; }

private:
  std::shared_ptr<NemoStateSlot> ramSlot_;
  std::shared_ptr<ResidentDecoder::StateStaging> staging_;
  std::shared_ptr<const CompositeState> state_;
  std::shared_ptr<SlotFile::Operation> operation_;
};

class NemoCompositeState final : public CompositeState {
public:
  explicit NemoCompositeState(std::shared_ptr<NemoStateSlot> s,
                              std::shared_ptr<SlotFile> file = {},
                              std::shared_ptr<ResidentDecoder::StateStaging> staging = {})
      : slotBytes(s->pool->slotBytes),
        slot(std::move(s)),
        stateFile(std::move(file)),
        staging(std::move(staging)) {}

  NemoCompositeState(uint64_t bytes, std::shared_ptr<SlotFile::Slot> disk, std::shared_ptr<SlotFile> file)
      : slotBytes(bytes), diskSlot(std::move(disk)), stateFile(std::move(file)) {}

  [[nodiscard]] uint64_t bytes() const noexcept override { return slotBytes; }
  [[nodiscard]] uint64_t residentBytes() const noexcept override { return slot ? slotBytes : 0; }
  [[nodiscard]] bool writable() const noexcept override { return slot != nullptr && stateFile != nullptr; }
  [[nodiscard]] bool canOffload() const noexcept override {
    return writable() && stateFile->takesWrite() && staging && staging->writes.load(std::memory_order_relaxed) == 0;
  }
  [[nodiscard]] bool canPersist() const noexcept override { return writable() && stateFile->takesWrite(); }

  [[nodiscard]] std::unique_ptr<StateOffload> offload(std::function<void()> completion) const override {
    if (!canOffload()) return {};
    auto disk = stateFile->acquire(slotBytes);
    if (!disk) return {};
    auto diskState = std::make_shared<NemoCompositeState>(slotBytes, disk, stateFile);
    std::memcpy(staging->buffer.data(), slot->byteSpan().data(), slotBytes);
    std::shared_ptr<SlotFile::Operation> op;
    try {
      op = stateFile->write(std::move(disk), {std::span<const std::byte>(staging->buffer)}, std::move(completion));
      if (!op) throw std::logic_error("resident state file closed with no write in flight");
      return std::make_unique<NemoFileOffload>(std::move(op), std::move(diskState), staging);
    } catch (...) {
      if (op) op->drain();
      throw;
    }
  }

  [[nodiscard]] std::unique_ptr<StateOffload> persist(std::function<void()> completion) const override {
    if (!canPersist()) return {};
    auto disk = stateFile->acquire(slotBytes);
    if (!disk) return {};
    auto diskState = std::make_shared<NemoCompositeState>(slotBytes, disk, stateFile);
    std::shared_ptr<SlotFile::Operation> op;
    try {
      op = stateFile->write(std::move(disk), {slot->byteSpan()}, std::move(completion));
      if (!op) throw std::logic_error("resident state file closed with no write in flight");
      return std::make_unique<NemoFileOffload>(std::move(op), std::move(diskState), nullptr, slot);
    } catch (...) {
      if (op) op->drain();
      throw;
    }
  }

  void label(std::vector<std::byte> bytes) const override {
    if (diskSlot && stateFile) stateFile->label(diskSlot, std::move(bytes));
  }

  uint64_t slotBytes = 0;
  std::shared_ptr<NemoStateSlot> slot;
  std::shared_ptr<SlotFile::Slot> diskSlot;
  std::shared_ptr<SlotFile> stateFile;
  std::shared_ptr<ResidentDecoder::StateStaging> staging;
};

} // namespace

struct ResidentDecoder::Sequence final {
  explicit Sequence(const ModelRequest &request)
      : sampling(request.sampling),
        random(sampling.seed),
        constrained(request.constraint == ConstraintMode::TokenMask),
        ignoreEos((request.flags & RequestIgnoreEndOfSequence) != 0),
        tools(std::ranges::find(request.prompt, kTools) != request.prompt.end()),
        thinking(!request.prompt.empty() && request.prompt.back() == kThink),
        scoreTokens(request.scoreTokens.begin(), request.scoreTokens.end()) {
    if (request.thinkingBudget) budget = *request.thinkingBudget;
    lookup.append(request.prompt);
  }

  uint32_t lane = maxLanes;
  std::vector<float> savedLogits;

  // A peer may overwrite the shared head before this sequence gets its next turn.
  void retainHead(const NemoChonkModel &model, uint32_t row, ModelStepResult &result) {
    if (model.options().lanes == 1) return;
    if (canUseGpuArgmax()) {
      bool bad = false;
      const uint32_t token = model.argmaxTokenAt(row, &bad);
      if (bad || token == UINT32_MAX) result.failure = "invalid target argmax";
      else pendingToken = token;
    } else {
      const auto logits = model.logitsAt(row);
      savedLogits.assign(logits.begin(), logits.end());
    }
  }

  SamplingParameters sampling;
  std::mt19937_64 random;
  bool constrained = false;
  bool ignoreEos = false;
  bool tools = false;
  bool thinking = false;
  std::optional<ThinkingBudget> budget;
  uint32_t prefill = 0;
  uint32_t limit = 0;
  uint32_t generated = 0;
  LookupIndex lookup;
  std::vector<uint32_t> mask;
  std::vector<uint32_t> scoreTokens;
  std::unordered_map<uint32_t, uint32_t> counts;
  std::optional<uint32_t> pendingToken;
  bool gpuArgmaxValid = false;
  double mtpAcceptEma = 0.55;
  double mtpMsPerTok[4] = {25.0, 19.5, 21.0, 22.0};
  uint32_t mtpProbeCounter = 0;
  uint32_t mtpProbeD2Counter = 0;
  uint32_t mtpProbeD3Counter = 0;
  bool mtpMeasuredD2 = false;
  bool mtpMeasuredD3 = false;
  double dflashAccNum = 3.5;
  double dflashAccDen = 5.0;
  uint32_t dflashCooldown = 0;

  uint32_t chooseDFlashDepth(uint32_t maxFit, size_t activeLanes) noexcept {
    if (maxFit == 0u) return 0u;
    if (dflashCooldown > 0u) {
      --dflashCooldown;
      if (dflashCooldown > 0u) return 0u;
      dflashAccNum = std::max(dflashAccNum, 0.48 * dflashAccDen);
      return std::min<uint32_t>(2u, maxFit);
    }
    const double p = std::clamp(dflashAccNum / std::max(dflashAccDen, 1e-6), 0.05, 0.95);
    const bool longCtx = (prefill + generated) > 2048u;
    // M2 Max measured cycle curve: N=1 ~25ms, +1.8..2.6ms per extra verify row, +~3.5ms DFlash2 draft.
    const double singleMs = activeLanes == 1 ? (longCtx ? 25.0 : 23.0) : 28.0;
    const double baseMs = singleMs + (activeLanes == 1 ? 3.5 : 4.5);
    const double rowMs = activeLanes == 1 ? 2.1 : 3.2;
    uint32_t bestK = longCtx ? 1u : 0u;
    double bestRate = longCtx ? 0.0 : (1.0 / singleMs);
    double expected = 1.0, pPow = 1.0;
    for (uint32_t k = 1u; k <= maxFit; ++k) {
      pPow *= p;
      expected += pPow;
      const double rate = expected / (baseMs + rowMs * k);
      if (rate > bestRate) {
        bestRate = rate;
        bestK = k;
      }
    }
    if (bestK == 0u) dflashCooldown = 6u;
    return bestK;
  }

  void recordDFlashOutcome(uint32_t drafted, uint32_t acceptedDraft) noexcept {
    if (!drafted) return;
    const uint32_t denom = std::min(drafted, acceptedDraft + 1u);
    constexpr double decay = 0.85;
    dflashAccNum = decay * dflashAccNum + static_cast<double>(acceptedDraft);
    dflashAccDen = decay * dflashAccDen + static_cast<double>(denom);
  }

  uint32_t chooseMtpDepth(uint32_t maxFit) noexcept {
    if (maxFit == 0u) return 0u;
    if (mtpAcceptEma < 0.28) {
      if (++mtpProbeCounter < 16u) return 0u;
      mtpProbeCounter = 0u;
      return 1u;
    }
    if (maxFit >= 3u) {
      if (mtpAcceptEma >= 0.72 && (!mtpMeasuredD3 || ++mtpProbeD3Counter >= 32u)) {
        mtpProbeD3Counter = 0u;
        return 3u;
      }
      if (mtpMeasuredD3 && mtpAcceptEma >= 0.68 &&
          mtpMsPerTok[3] < std::min(mtpMsPerTok[1], mtpMsPerTok[2]) * 0.98) {
        return 3u;
      }
    }
    if (maxFit < 2u) return 1u;
    if (mtpAcceptEma >= 0.65 && (!mtpMeasuredD2 || ++mtpProbeD2Counter >= 24u)) {
      mtpProbeD2Counter = 0u;
      return 2u;
    }
    if (mtpMeasuredD2 && mtpAcceptEma >= 0.60 && mtpMsPerTok[2] < mtpMsPerTok[1] * 0.98) {
      return 2u;
    }
    return 1u;
  }

  void recordMtpOutcome(uint32_t drafted, uint32_t acceptedDraft, double elapsedMs) noexcept {
    if (drafted == 0u) return;
    const double rate = static_cast<double>(acceptedDraft) / static_cast<double>(drafted);
    mtpAcceptEma = 0.8 * mtpAcceptEma + 0.2 * rate;
    if (mtpAcceptEma >= 0.28) mtpProbeCounter = 0u;
    const double msPerTok = elapsedMs / static_cast<double>(1u + acceptedDraft);
    const uint32_t idx = std::min<uint32_t>(drafted, 3u);
    if (drafted == 2u && !mtpMeasuredD2) {
      mtpMsPerTok[2] = msPerTok;
      mtpMeasuredD2 = true;
    } else if (drafted == 3u && !mtpMeasuredD3) {
      mtpMsPerTok[3] = msPerTok;
      mtpMeasuredD3 = true;
    } else {
      mtpMsPerTok[idx] = 0.75 * mtpMsPerTok[idx] + 0.25 * msPerTok;
    }
  }

  bool budgetNear(uint32_t lookahead = 0) const noexcept {
    return thinking && budget && generated + lookahead >= budget->tokens;
  }

  bool stopsThinking(uint32_t token) const noexcept {
    return thinking && (token == kEndThink || (budget && (token == budget->end.back() || token == budget->alsoEnds)));
  }

  bool hasPenalties() const noexcept {
    return sampling.presencePenalty != 0.0F || sampling.frequencyPenalty != 0.0F || sampling.repetitionPenalty != 1.0F;
  }

  uint32_t allowMask() const noexcept {
    uint32_t m = 0u;
    if (!ignoreEos) m |= NEMO_ALLOW_END;
    if (thinking) m |= NEMO_ALLOW_END_THINK;
    if (tools && !thinking) m |= NEMO_ALLOW_CALL | NEMO_ALLOW_ARGS;
    return m;
  }

  bool canUseGpuArgmax() const noexcept {
    return gpuArgmaxValid && sampling.temperature == 0.0F && !constrained && !hasPenalties() && !budgetNear();
  }

  bool tokenAllowed(uint32_t id) const noexcept {
    if (id < kText && !(id == kEnd && !ignoreEos) && !(id == kEndThink && thinking) &&
        !(tools && !thinking && (id == kCall || id == kArgs))) {
      return false;
    }
    return !constrained || (mask[id / 32] & (1u << (id % 32))) != 0;
  }

  double adjustedScore(uint32_t id, float raw) const {
    double score = raw;
    if (!counts.empty()) {
      if (const auto it = counts.find(id); it != counts.end()) {
        score = score > 0.0 ? score / sampling.repetitionPenalty : score * sampling.repetitionPenalty;
        score -= sampling.presencePenalty + static_cast<double>(it->second) * sampling.frequencyPenalty;
      }
    }
    return score;
  }

  void accept(uint32_t token, ModelStepResult &result) {
    if (stopsThinking(token)) thinking = false;
    if (hasPenalties()) ++counts[token];
    result.outputTokens.push_back(token);
    lookup.append({&token, 1});
    ++generated;
  }

  std::optional<uint32_t> sample(std::span<const float> logits, ModelStepResult &result) {
    if (thinking && budget && generated >= budget->tokens) {
      const uint32_t token = budget->end.at(generated - budget->tokens);
      return tokenAllowed(token) ? std::optional{token} : std::nullopt;
    }
    const auto &p = sampling;
    double bestScore = -INFINITY;
    uint32_t bestId = 0;
    for (uint32_t id = 0; id < logits.size(); ++id) {
      if (!tokenAllowed(id)) continue;
      if (!std::isfinite(logits[id])) {
        result.failure = "nonfinite target logits";
        return std::nullopt;
      }
      const double score = adjustedScore(id, logits[id]);
      if (score > bestScore) {
        bestScore = score;
        bestId = id;
      }
    }
    if (!std::isfinite(bestScore)) return std::nullopt;
    if (p.temperature == 0.0F) return bestId;

    // O(N) threshold pre-filter before sorting (avoids O(V log V) sort over 262K vocab).
    struct Candidate {
      uint32_t id;
      double score;
    };
    const double cutoff = bestScore + p.temperature * std::log(std::max<double>(p.minP, 1e-8));
    std::vector<Candidate> candidates;
    candidates.reserve(256);
    for (uint32_t id = 0; id < logits.size(); ++id) {
      if (!tokenAllowed(id)) continue;
      const double score = adjustedScore(id, logits[id]);
      if (score >= cutoff) candidates.push_back({id, score});
    }
    if (candidates.empty()) candidates.push_back({bestId, bestScore});
    auto higher = [](const Candidate &a, const Candidate &b) {
      return a.score == b.score ? a.id < b.id : a.score > b.score;
    };
    if (p.topK && p.topK < candidates.size()) {
      std::partial_sort(candidates.begin(), candidates.begin() + p.topK, candidates.end(), higher);
      candidates.resize(p.topK);
    } else {
      std::sort(candidates.begin(), candidates.end(), higher);
    }
    double total = 0.0;
    std::vector<Candidate> dist;
    dist.reserve(candidates.size());
    for (const auto &c : candidates) {
      const double weight = std::exp((c.score - bestScore) / p.temperature);
      if (weight >= p.minP) {
        total += weight;
        dist.push_back({c.id, weight});
      }
    }
    if (dist.empty()) return bestId;
    double kept = 0.0;
    size_t keepCount = 0;
    const double topCutoff = total * p.topP;
    for (size_t i = 0; i < dist.size(); ++i) {
      kept += dist[i].score;
      keepCount = i + 1;
      if (kept >= topCutoff) break;
    }
    dist.resize(keepCount);
    const double draw = std::generate_canonical<double, 53>(random) * kept;
    double acc = 0.0;
    for (const auto &c : dist) {
      acc += c.score;
      if (draw <= acc) return c.id;
    }
    return dist.back().id;
  }

  struct VerifySampledResult final {
    bool accepted = false;
    std::optional<uint32_t> token;
  };

  // Lossless speculative rejection sampling against DFlash2's candidate distribution Q.
  VerifySampledResult verifyDFlashSampled(std::span<const float> logits, const NemoDFlashProposalDist &draft,
                                          ModelStepResult &result) {
    const auto &p = sampling;
    double bestScore = -INFINITY;
    uint32_t bestId = 0;
    for (uint32_t id = 0; id < logits.size(); ++id) {
      if (!tokenAllowed(id)) continue;
      if (!std::isfinite(logits[id])) {
        result.failure = "nonfinite target logits";
        return {false, std::nullopt};
      }
      const double score = adjustedScore(id, logits[id]);
      if (score > bestScore) {
        bestScore = score;
        bestId = id;
      }
    }
    if (!std::isfinite(bestScore)) return {false, std::nullopt};

    struct DistEntry {
      uint32_t id;
      double prob;
    };
    const double cutoff = bestScore + p.temperature * std::log(std::max<double>(p.minP, 1e-8));
    std::vector<DistEntry> candidates;
    candidates.reserve(256);
    for (uint32_t id = 0; id < logits.size(); ++id) {
      if (!tokenAllowed(id)) continue;
      const double score = adjustedScore(id, logits[id]);
      if (score >= cutoff) candidates.push_back({id, score});
    }
    if (candidates.empty()) candidates.push_back({bestId, bestScore});
    auto higher = [](const DistEntry &a, const DistEntry &b) {
      return a.prob == b.prob ? a.id < b.id : a.prob > b.prob;
    };
    if (p.topK && p.topK < candidates.size()) {
      std::partial_sort(candidates.begin(), candidates.begin() + p.topK, candidates.end(), higher);
      candidates.resize(p.topK);
    } else {
      std::sort(candidates.begin(), candidates.end(), higher);
    }
    double total = 0.0;
    std::vector<DistEntry> pDist;
    pDist.reserve(candidates.size());
    for (const auto &c : candidates) {
      const double w = std::exp((c.prob - bestScore) / p.temperature);
      if (w >= p.minP) {
        total += w;
        pDist.push_back({c.id, w});
      }
    }
    if (pDist.empty()) pDist.push_back({bestId, 1.0});
    else {
      double kept = 0.0;
      size_t keepCount = 0;
      const double topCutoff = total * p.topP;
      for (size_t i = 0; i < pDist.size(); ++i) {
        kept += pDist[i].prob;
        keepCount = i + 1;
        if (kept >= topCutoff) break;
      }
      pDist.resize(keepCount);
      const double inv = 1.0 / kept;
      for (auto &e : pDist) e.prob *= inv;
    }

    auto qProb = [&](uint32_t id) -> double {
      for (size_t i = 0; i < draft.candidates.size(); ++i)
        if (draft.candidates[i] == id) return std::max<double>(0.0, static_cast<double>(draft.probs[i]));
      return 0.0;
    };
    double pProp = 0.0;
    for (const auto &e : pDist) {
      if (e.id == draft.token) {
        pProp = e.prob;
        break;
      }
    }
    const double qProp = qProb(draft.token);
    const double u = std::generate_canonical<double, 53>(random);
    if (qProp > 0.0 && u * qProp <= pProp) return {true, draft.token};

    auto drawFrom = [&](const std::vector<DistEntry> &d) -> uint32_t {
      const double draw = std::generate_canonical<double, 53>(random);
      double acc = 0.0;
      for (const auto &e : d) {
        acc += e.prob;
        if (draw <= acc) return e.id;
      }
      return d.back().id;
    };
    std::vector<DistEntry> residual;
    residual.reserve(pDist.size());
    double rTotal = 0.0;
    for (const auto &e : pDist) {
      const double diff = e.prob - qProb(e.id);
      if (diff > 0.0) {
        rTotal += diff;
        residual.push_back({e.id, diff});
      }
    }
    if (rTotal > 0.0) {
      const double inv = 1.0 / rTotal;
      for (auto &e : residual) e.prob *= inv;
      return {false, drawFrom(residual)};
    }
    return {false, drawFrom(pDist)};
  }
};

ResidentDecoder::ResidentDecoder(metal::MetalBackend &backend, const std::filesystem::path &directory, uint32_t context,
                                 bool aneEnabled, bool kvFp8, uint32_t maxImagePatches, uint32_t lanes,
                                 std::optional<std::filesystem::path> draftDirectory)
    : pages_(NemoChonkModel::pageCount(context)),
      kvFormat_(kvFp8 ? NemoKvFormat::Fp8E4M3 : NemoKvFormat::BFloat16),
      model_(backend, directory,
             NemoChonkModel::optionsForServing(context, aneEnabled, kvFormat_, maxImagePatches, lanes,
                                               std::move(draftDirectory))),
      statePool_(std::make_shared<StatePool>(backend, model_.stateSnapshotBytes())), active_(lanes) {
  telemetry_.visionArenaBytes = model_.visionArenaBytes();
}

ResidentDecoder::~ResidentDecoder() = default;

uint64_t ResidentDecoder::bytesPerPage(kv::PageForm form) const noexcept {
  return form == kv::PageForm::Full ? model_.kvBytesPerPage() : 0;
}

metal::AllocationResult ResidentDecoder::allocateExtent(uint32_t extent, kv::PageForm form) {
  if (extent || allocated_ || form != kv::PageForm::Full) throw std::logic_error("invalid target extent");
  allocated_ = true;
  return {};
}

void ResidentDecoder::releaseExtent(uint32_t extent) {
  if (extent || !allocated_) throw std::logic_error("invalid target extent");
  allocated_ = false;
}

void ResidentDecoder::copyPages(std::span<const kv::PageCopy> copies) {
  if (!allocated_ || weightMemory().released()) throw std::logic_error("copy of a released target page");
  for (const auto &copy : copies) model_.copyPage(copy.from, copy.to);
}

void ResidentDecoder::clearPages(std::span<const uint32_t> pages) {
  if (!allocated_ || weightMemory().released()) throw std::logic_error("clear of a released target page");
  for (const auto page : pages) model_.clearPage(page);
}

CommandLimits ResidentDecoder::commandLimits() const noexcept {
  return {.commandRows = kRows, .lanes = model_.options().lanes};
}

CommandWork ResidentDecoder::prefillWork(std::span<const PrefillLane> lanes, uint32_t, uint32_t) const {
  CommandWork work;
  const uint64_t topK = model_.config().idxTopK ? uint64_t{model_.config().idxTopK} : 2048ULL;
  for (const PrefillLane &lane : lanes) {
    // 32/40 layers are O(1) GDP and 8/40 DSA layers are capped at top_k keys per row,
    // so prefill time scales linearly with rows rather than quadratically with position.
    work.attentionPairs += uint64_t{lane.rows} * topK;
  }
  work.layerAttentionPairs = work.attentionPairs;
  return work;
}

uint32_t ResidentDecoder::prefillCommandBuffers() const noexcept {
  // ANE offload splits each prefill chunk into >100 short hostBeside command buffers;
  // GPU-only 512-row chunks run in ~1.1s, well within the display-stall budget.
  return (model_.aneMixer() || model_.aneFfn()) ? 8u : 2u;
}

uint32_t ResidentDecoder::prefillTailAlignment() const noexcept {
  return (model_.aneMixer() || model_.aneFfn()) ? 256u : 128u;
}

ResidentDecoder::Sequence &ResidentDecoder::active(uint64_t id) const {
  auto &sequence = *sequences_.at(id);
  if (sequence.lane >= active_.size() || active_[sequence.lane] != id)
    throw std::logic_error("inactive resident sequence");
  return sequence;
}

StateAdmission ResidentDecoder::begin(const ModelRequest &request) {
  if (std::ranges::find(active_, std::optional<uint64_t>{}) == active_.end())
    return {.lane = {}, .failure = StateFailure::ConcurrencyLimit};
  if (!sequences_.emplace(request.id, std::make_unique<Sequence>(request)).second)
    throw std::logic_error("duplicate resident sequence");
  return resume(request);
}

void ResidentDecoder::suspend(uint64_t id) {
  auto &sequence = active(id);
  model_.dropImages(sequence.lane);
  active_[sequence.lane].reset();
  sequence.lane = maxLanes;
  std::vector<float>().swap(sequence.savedLogits);
}

StateAdmission ResidentDecoder::resume(const ModelRequest &request) {
  const auto free = std::ranges::find(active_, std::optional<uint64_t>{});
  if (free == active_.end()) return {.lane = {}, .failure = StateFailure::ConcurrencyLimit};
  const auto lane = static_cast<uint32_t>(free - active_.begin());
  auto &sequence = *sequences_.at(request.id);
  if (sequence.lane != maxLanes) throw std::logic_error("resident lane already assigned");
  sequence.prefill = static_cast<uint32_t>(request.prompt.size());
  sequence.limit = request.maxNewTokens;
  sequence.gpuArgmaxValid = false;
  sequence.pendingToken.reset();
  sequence.mtpAcceptEma = 0.55;
  sequence.mtpMsPerTok[0] = 25.0;
  sequence.mtpMsPerTok[1] = 19.5;
  sequence.mtpMsPerTok[2] = 21.0;
  sequence.mtpMsPerTok[3] = 22.0;
  sequence.mtpProbeCounter = 0;
  sequence.mtpProbeD2Counter = 0;
  sequence.mtpProbeD3Counter = 0;
  sequence.mtpMeasuredD2 = false;
  sequence.mtpMeasuredD3 = false;
  sequence.dflashAccNum = 3.5;
  sequence.dflashAccDen = 5.0;
  sequence.dflashCooldown = 0;
  if (request.prompt.size() > sequence.lookup.tokens().size()) {
    sequence.lookup.append(request.prompt.subspan(sequence.lookup.tokens().size()));
  }
  model_.reset(lane);
  model_.prepareImages(request, lane);
  telemetry_.imageEncodes += static_cast<uint64_t>(request.images.size());
  sequence.lane = lane;
  *free = request.id;
  return {.lane = lane};
}

void ResidentDecoder::end(uint64_t id) {
  if (std::ranges::find(active_, id) != active_.end()) suspend(id);
  sequences_.erase(id);
}

std::unique_ptr<StateRestore> ResidentDecoder::beginRestore(uint64_t id, uint32_t boundary,
                                                            std::shared_ptr<const CompositeState> state, bool,
                                                            std::function<void()> completion) {
  const auto *nemo = dynamic_cast<const NemoCompositeState *>(state.get());
  if (!nemo) {
    throw std::logic_error("invalid resident composite state restore");
  }
  auto &seq = active(id);
  if (nemo->slot) {
    model_.restoreState(boundary, nemo->slot->span(), seq.lane);
    seq.gpuArgmaxValid = false;
    seq.savedLogits.clear();
    seq.pendingToken.reset();
    return {};
  }
  if (!nemo->diskSlot || !stateFile_) {
    throw std::logic_error("invalid disk-backed resident composite state restore");
  }

  class NemoFileRestore final : public StateRestore {
  public:
    NemoFileRestore(NemoChonkModel &model, Sequence &seq, std::shared_ptr<StatePool> pool,
                    std::shared_ptr<SlotFile> stateFile, std::shared_ptr<StateStaging> staging,
                    std::shared_ptr<SlotFile::Slot> diskSlot, uint32_t boundary,
                    std::shared_ptr<std::vector<std::byte>> buffer, std::shared_ptr<SlotFile::Operation> op)
        : model_(model),
          seq_(seq),
          pool_(std::move(pool)),
          stateFile_(std::move(stateFile)),
          staging_(std::move(staging)),
          diskSlot_(std::move(diskSlot)),
          boundary_(boundary),
          buffer_(std::move(buffer)),
          op_(std::move(op)) {}
    ~NemoFileRestore() override {
      if (op_) op_->drain();
    }
    [[nodiscard]] bool ready() const noexcept override { return op_->ready(); }
    void cancel() noexcept override { op_->cancel(); }
    [[nodiscard]] bool finish() override {
      if (!op_->wait()) return false;
      model_.restoreState(boundary_,
                          std::span<const uint8_t>(reinterpret_cast<const uint8_t *>(buffer_->data()), buffer_->size()), seq_.lane);
      seq_.gpuArgmaxValid = false;
      seq_.savedLogits.clear();
      seq_.pendingToken.reset();
      finished_ = true;
      return true;
    }
    [[nodiscard]] std::shared_ptr<const CompositeState> snapshot() override {
      if (!finished_) return {};
      const auto idx = pool_->acquire();
      if (!idx) return {};
      auto slot = std::make_shared<NemoStateSlot>(pool_, *idx);
      std::memcpy(slot->span().data(), buffer_->data(), buffer_->size());
      return std::make_shared<NemoCompositeState>(std::move(slot), stateFile_, staging_);
    }

  private:
    NemoChonkModel &model_;
    Sequence &seq_;
    std::shared_ptr<StatePool> pool_;
    std::shared_ptr<SlotFile> stateFile_;
    std::shared_ptr<StateStaging> staging_;
    std::shared_ptr<SlotFile::Slot> diskSlot_;
    uint32_t boundary_ = 0;
    std::shared_ptr<std::vector<std::byte>> buffer_;
    std::shared_ptr<SlotFile::Operation> op_;
    bool finished_ = false;
  };

  auto buffer = std::make_shared<std::vector<std::byte>>(model_.stateSnapshotBytes());
  auto op = stateFile_->read(nemo->diskSlot, {std::span<std::byte>(*buffer)}, std::move(completion));
  if (!op) throw std::runtime_error("resident state file read failed");
  return std::make_unique<NemoFileRestore>(model_, seq, statePool_, stateFile_, stateStaging_, nemo->diskSlot, boundary,
                                           std::move(buffer), std::move(op));
}

void ResidentDecoder::setStateFile(std::shared_ptr<SlotFile> stateFile) {
  stateFile_ = std::move(stateFile);
  if (stateFile_ && !stateStaging_) {
    stateStaging_ = std::make_shared<StateStaging>(model_.stateSnapshotBytes());
  }
}

bool ResidentDecoder::canSnapshotToDisk() const noexcept {
  return std::ranges::any_of(active_, [](auto id) { return id.has_value(); }) && stateFile_ && stateFile_->takesWrite() && stateStaging_ &&
         stateStaging_->writes.load(std::memory_order_relaxed) == 0;
}

std::unique_ptr<StateOffload> ResidentDecoder::snapshotToDisk(uint64_t id, std::function<void()> completion) {
  const auto lane = active(id).lane;
  if (!canSnapshotToDisk()) return {};
  const uint64_t bytes = model_.stateSnapshotBytes();
  auto disk = stateFile_->acquire(bytes);
  if (!disk) return {};
  auto diskState = std::make_shared<NemoCompositeState>(bytes, disk, stateFile_);
  auto op = [&]() -> std::shared_ptr<SlotFile::Operation> {
    std::shared_ptr<SlotFile::Operation> writeOp;
    model_.captureState(std::span<uint8_t>(reinterpret_cast<uint8_t *>(stateStaging_->buffer.data()), bytes), lane);
    writeOp = stateFile_->write(std::move(disk), {std::span<const std::byte>(stateStaging_->buffer)},
                                std::move(completion));
    if (!writeOp) throw std::logic_error("resident state file closed with no snapshot write in flight");
    return writeOp;
  }();
  return std::make_unique<NemoFileOffload>(std::move(op), std::move(diskState), stateStaging_);
}

std::shared_ptr<const CompositeState> ResidentDecoder::adoptState(const SlotRecord &record, uint32_t) const {
  if (!stateFile_) return {};
  return std::make_shared<NemoCompositeState>(model_.stateSnapshotBytes(), stateFile_->adopt(record), stateFile_);
}

std::shared_ptr<StateReservation> ResidentDecoder::reserveState(uint64_t id, uint32_t,
                                                                metal::AllocationFailure &refusal) {
  active(id);
  const auto idx = statePool_->acquire();
  if (!idx) {
    refusal = metal::AllocationFailure::EngineBudget;
    return {};
  }
  return std::make_shared<NemoStateReservation>(id, std::make_shared<NemoStateSlot>(statePool_, *idx));
}

std::shared_ptr<const CompositeState> ResidentDecoder::snapshot(uint64_t id) {
  const auto lane = active(id).lane;
  const auto idx = statePool_->acquire();
  if (!idx) return {};
  auto slot = std::make_shared<NemoStateSlot>(statePool_, *idx);
  model_.captureState(slot->span(), lane);
  return std::make_shared<NemoCompositeState>(std::move(slot), stateFile_, stateStaging_);
}

std::optional<std::string> ResidentDecoder::provideMask(uint64_t id, std::span<const uint32_t> words,
                                                        std::span<const uint32_t>) {
  if (std::ranges::find(active_, id) == active_.end() || !active(id).constrained || words.size() != NemoChonkModel::vocabulary / 32)
    return "invalid mask for one target row";
  active(id).mask.assign(words.begin(), words.end());
  return {};
}

std::unique_ptr<ModelBatchTicket> ResidentDecoder::submit(const BatchPlan &plan, std::span<const ModelBatchItem> items,
                                                          std::function<void()> completion) {
  if (items.empty() || items.size() > active_.size() ||
      (items.size() == 2 && items[0].requestId == items[1].requestId))
    throw std::logic_error("invalid resident batch");
  auto step = std::make_unique<Step>(items.size(), model_, telemetry_);
  for (size_t i = 0; i < items.size(); ++i) {
    const auto &item = items[i];
    if (item.logicalPosition != model_.length(active(item.requestId).lane))
      throw std::logic_error("unexpected target sequence position");
    step->results[i].requestId = item.requestId;
  }
  if (plan.kind == WorkKind::Prefill) {
    // The chunk arena is shared. Seal each result before reusing its head and readouts.
    for (size_t i = 0; i < items.size(); ++i) {
      if (i) step->drain();
      const auto &item = items[i];
      auto &s = active(item.requestId);
      auto &result = step->results[i];
      result.consumedPromptTokens = item.tokenCount;
      const PrefillLane lane{model_.length(s.lane), item.tokenCount};
      const auto work = prefillWork({&lane, 1}, 0, 1);
      step->timing.work.attentionPairs += work.attentionPairs;
      step->timing.work.layerAttentionPairs += work.layerAttentionPairs;

      uint32_t cursor = 0;
      size_t capIdx = 0;
      std::vector<std::shared_ptr<const CompositeState>> captured;
      captured.reserve(item.stateCaptures.size());

      const uint32_t endPos = item.logicalPosition + item.tokenCount;
      while (capIdx < item.stateCaptures.size() && item.stateCaptures[capIdx].tokens < endPos) {
        const auto &cap = item.stateCaptures[capIdx];
        const uint32_t targetOff = cap.tokens - item.logicalPosition;
        if (targetOff <= cursor) throw std::logic_error("unordered prefill state capture boundary");
        const auto *res = dynamic_cast<const NemoStateReservation *>(cap.reservation.get());
        if (!res || res->owner != item.requestId)
          throw std::logic_error("invalid resident state reservation");
        while (cursor < targetOff) {
          const uint32_t stepRows = std::min(targetOff - cursor, kRows);
          auto sub = model_.submitChunk(item.inputTokens.subspan(cursor, stepRows), false, item.pageTable, {}, NEMO_ALLOW_ALL, s.lane);
          step->gpu += model_.finishChunk(sub).gpuSeconds;
          cursor += stepRows;
        }
        model_.captureState(res->slot->span(), s.lane);
        captured.push_back(std::make_shared<NemoCompositeState>(res->slot, stateFile_, stateStaging_));
        ++capIdx;
      }

      while (item.tokenCount - cursor > kRows) {
        auto sub = model_.submitChunk(item.inputTokens.subspan(cursor, kRows), false, item.pageTable, {}, NEMO_ALLOW_ALL, s.lane);
        step->gpu += model_.finishChunk(sub).gpuSeconds;
        cursor += kRows;
      }

      const uint32_t remaining = item.tokenCount - cursor;
      const bool last = model_.length(s.lane) + remaining == s.prefill;
      std::shared_ptr<NemoStateSlot> endSlot;
      if (capIdx < item.stateCaptures.size()) {
        const auto &cap = item.stateCaptures[capIdx];
        if (cap.tokens != endPos || capIdx + 1 != item.stateCaptures.size())
          throw std::logic_error("unexpected trailing prefill state capture");
        const auto *res = dynamic_cast<const NemoStateReservation *>(cap.reservation.get());
        if (!res || res->owner != item.requestId)
          throw std::logic_error("invalid resident state reservation");
        endSlot = res->slot;
      }

      s.gpuArgmaxValid = last;
      step->pending =
          model_.submitChunk(item.inputTokens.subspan(cursor, remaining), last, item.pageTable,
                             i + 1 == items.size() ? std::move(completion) : std::function<void()>{}, s.allowMask(), s.lane);
      if (last && s.constrained && s.mask.empty() && s.scoreTokens.empty()) {
        result.nextDecodeStage = DecodeStage::ApplyInitialMask;
      }
      step->finish[i] = [this, &s, last, captured = std::move(captured), endSlot = std::move(endSlot)](ModelStepResult &r) mutable {
        if (endSlot) {
          model_.captureState(endSlot->span(), s.lane);
          captured.push_back(std::make_shared<NemoCompositeState>(std::move(endSlot), stateFile_, stateStaging_));
        }
        r.capturedStates = std::move(captured);
        if (last && !s.scoreTokens.empty()) {
          const auto logits = model_.logits();
          for (uint32_t token : s.scoreTokens) {
            if (!std::isfinite(logits[token])) {
              r.failure = "nonfinite target score";
              return;
            }
            r.scoreLogits.push_back(logits[token]);
          }
          r.finished = true;
        } else if (last) {
          s.retainHead(model_, 0, r);
        }
      };
    }
    return step;
  }

  std::array<NemoDecodeLane, maxLanes> batch{};
  std::array<std::array<uint32_t, NEMO_MAX_VERIFY_ROWS>, maxLanes> inputs{};
  uint32_t width = 0, rows = 0;
  for (size_t i = 0; i < items.size(); ++i) {
    const auto &item = items[i];
    auto &s = active(item.requestId);
    auto &result = step->results[i];
    if (s.constrained && s.mask.empty()) throw std::logic_error("target decode without a mask");
    const auto pickToken = [this, &s](uint32_t row, ModelStepResult &r) -> std::optional<uint32_t> {
      if (s.canUseGpuArgmax()) {
        bool nonfinite = false;
        const uint32_t best = model_.argmaxTokenAt(row, &nonfinite);
        if (nonfinite) {
          r.failure = "nonfinite target logits";
          return std::nullopt;
        }
        return best != UINT32_MAX ? std::optional{best} : std::nullopt;
      }
      return s.sample(model_.logitsAt(row), r);
    };

    std::optional<uint32_t> token;
    if (s.pendingToken) {
      token = *s.pendingToken;
      s.pendingToken.reset();
    } else {
      token = s.savedLogits.empty() ? pickToken(0, result) : s.sample(s.savedLogits, result);
      s.savedLogits.clear();
    }
    s.mask.clear();
    if (!token) {
      if (result.failure.empty()) result.failure = "no token satisfies the output constraint";
    } else if (*token == kEnd) {
      result.finished = true;
    }
    if (!token || *token == kEnd) continue;
    s.accept(*token, result);
    if (s.generated == s.limit) {
      result.outputTokensWithoutKv = 1;
      continue;
    }

    const uint32_t curPos = model_.length(s.lane);
    const uint64_t pageCap = uint64_t{item.pageTable.size()} * kv::kPageTokens;
    const uint32_t maxEndPos =
        static_cast<uint32_t>(std::min<uint64_t>({pageCap, model_.options().maxSeqLen, UINT32_MAX}));
    const uint32_t availAfterAnchor = (maxEndPos > curPos + 1u) ? (maxEndPos - curPos - 1u) : 0u;
    const uint32_t remGenAfterAnchor = s.limit - s.generated;
    const bool canSpeculate =
        !s.constrained && s.scoreTokens.empty() && !s.budgetNear(1u) && remGenAfterAnchor >= 2u;
    uint32_t maxProps = 0u;
    if (canSpeculate && availAfterAnchor >= 2u && s.lookup.match().length >= 6u) {
      maxProps = std::min({items.size() == 1 ? 7u : 3u, remGenAfterAnchor - 1u, availAfterAnchor});
    }

    std::vector<uint32_t> props;
    if (maxProps >= 2u) {
      const auto cand = s.lookup.proposals(maxProps);
      props.reserve(cand.size());
      for (uint32_t pt : cand) {
        if (pt < kText || s.budgetNear(1u + static_cast<uint32_t>(props.size()))) break;
        props.push_back(pt);
      }
    }

    if (props.size() < 2u) {
      props.clear();
    }
    uint32_t mtpDepth = 0u;
    uint32_t dflashDepth = 0u;
    if (props.empty() && canSpeculate && curPos >= 1u) {
      if (model_.hasDFlash()) {
        const uint32_t maxDfFit =
            std::min({items.size() == 1 ? SPLASH_DRAFT_PROPOSAL_TOKENS : 3u, remGenAfterAnchor - 1u, availAfterAnchor});
        dflashDepth = s.chooseDFlashDepth(maxDfFit, items.size());
      } else if (model_.hasMtp()) {
        const uint32_t maxMtpFit = std::min({items.size() == 1 ? 3u : 2u, remGenAfterAnchor - 1u, availAfterAnchor});
        mtpDepth = s.chooseMtpDepth(maxMtpFit);
      }
    }

    const uint32_t offset = rows;
    const uint32_t supplied = 1u + static_cast<uint32_t>(props.size());
    const uint32_t count = supplied + mtpDepth + dflashDepth;
    auto &input = inputs[width];
    input[0] = *token;
    std::copy(props.begin(), props.end(), input.begin() + 1);
    const uint64_t draftSeed = dflashDepth ? s.random() : 0u;
    batch[width++] = {s.lane,      {input.data(), supplied}, item.pageTable, s.allowMask(), mtpDepth,
                      dflashDepth, s.sampling.temperature,   draftSeed};
    rows += count;
    s.gpuArgmaxValid = true;
    if (s.constrained) result.nextDecodeStage = DecodeStage::ApplyInitialMask;

    std::shared_ptr<NemoStateSlot> slot;
    uint32_t capture = 0;
    for (const auto &cap : item.stateCaptures) {
      const auto *res = dynamic_cast<const NemoStateReservation *>(cap.reservation.get());
      if (!res || res->owner != item.requestId)
        throw std::logic_error("invalid resident decode state reservation");
      if (cap.tokens > curPos && cap.tokens <= curPos + count) {
        slot = res->slot;
        capture = cap.tokens - curPos;
      }
    }
    const auto stepStart = AwakeClock::now();
    step->finish[i] = [this, &s, offset, count, mtpDepth, dflashDepth, stepStart, props = std::move(props),
                       slot = std::move(slot), capture, pickToken, ticket = step.get()](ModelStepResult &r) mutable {
      if (count == 1) {
        s.retainHead(model_, offset, r);
        if (ticket->verifyPending) model_.commitVerify(1, s.lane);
        if (slot) {
          model_.captureState(slot->span(), s.lane);
          r.capturedStates.push_back(std::make_shared<NemoCompositeState>(std::move(slot), stateFile_, stateStaging_));
        }
        return;
      }
      const uint32_t dfCount = dflashDepth > 0u ? model_.dflashProposalCount(s.lane) : 0u;
      if (dflashDepth > 0u) {
        for (uint32_t j = 0; j < dfCount; ++j) props.push_back(model_.draftedToken(j, s.lane));
      } else {
        for (uint32_t j = 0; j < mtpDepth; ++j) props.push_back(model_.draftedToken(j, s.lane));
      }
      r.draftedTokens = static_cast<uint32_t>(props.size());
      uint32_t accepted = 1u;
      bool stopEarly = false;
      const bool useDFlashSampled =
          dflashDepth > 0u && s.sampling.temperature > 0.0F && !s.constrained && !s.hasPenalties() &&
          !s.budgetNear(dfCount + 1u);
      for (uint32_t j = 0; j < props.size(); ++j) {
        std::optional<uint32_t> next;
        bool matched = false;
        if (useDFlashSampled) {
          const auto ver = s.verifyDFlashSampled(model_.logitsAt(offset + j), model_.dflashProposalDist(j, s.lane), r);
          next = ver.token;
          matched = ver.accepted && next && *next == props[j];
        } else {
          next = pickToken(offset + j, r);
          matched = next && *next == props[j];
        }
        if (!next) {
          if (r.failure.empty()) r.failure = "no token satisfies the output constraint";
          stopEarly = true;
          break;
        }
        if (*next == kEnd) {
          r.finished = true;
          stopEarly = true;
          break;
        }
        if (!matched || s.stopsThinking(*next) || s.budgetNear(1u)) {
          s.pendingToken = *next;
          stopEarly = true;
          break;
        }
        s.accept(*next, r);
        ++r.acceptedDraftTokens;
        ++accepted;
        if (s.generated == s.limit) {
          stopEarly = true;
          break;
        }
      }
      if (!stopEarly && s.generated < s.limit) {
        const std::optional<uint32_t> bonus = pickToken(offset + static_cast<uint32_t>(props.size()), r);
        if (!bonus) {
          if (r.failure.empty()) r.failure = "no token satisfies the output constraint";
        } else if (*bonus == kEnd) {
          r.finished = true;
        } else {
          s.pendingToken = *bonus;
        }
      }
      if (dflashDepth > 0u) {
        s.recordDFlashOutcome(dfCount, r.acceptedDraftTokens);
      } else if (mtpDepth > 0u) {
        s.recordMtpOutcome(mtpDepth, r.acceptedDraftTokens, millisecondsSince(stepStart));
      }
      if (slot && capture <= accepted) {
        model_.captureVerifySlot(capture - 1u, slot->span(), s.lane);
        r.capturedStates.push_back(std::make_shared<NemoCompositeState>(std::move(slot), stateFile_, stateStaging_));
      }
      model_.commitVerify(accepted, s.lane);
      if (r.finished || !r.failure.empty()) s.pendingToken.reset();
    };
  }
  if (width) {
    step->pending = model_.submitDecode({batch.data(), width}, std::move(completion));
    step->verifyPending = step->pending->verify;
  }
  return step;
}

} // namespace splash::model
