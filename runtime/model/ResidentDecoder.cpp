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
  Step(uint64_t requestId, NemoChonkModel &model, ModelTelemetry &metrics)
      : model(model), telemetry(metrics) {
    result.requestId = requestId;
  }

  bool ready() const noexcept override { return !pending || pending->ticket.ready(); }

  std::vector<ModelStepResult> wait() override {
    double gpu = extraGpuSeconds;
    if (pending) {
      gpu += verifyPending ? model.finishVerify(*pending).gpuSeconds : model.finishChunk(*pending).gpuSeconds;
      pending.reset();
    }
    if (finish) finish(result);
    timing.wallMilliseconds = awakeMilliseconds() - started;
    if (result.consumedPromptTokens) {
      telemetry.targetPrefillRows += result.consumedPromptTokens;
      telemetry.totalPrefillGpuSeconds += telemetry.lastPrefillGpuSeconds = gpu;
      telemetry.totalPrefillWallSeconds += telemetry.lastPrefillWallSeconds = timing.wallMilliseconds / 1000.0;
    } else {
      telemetry.totalDecodeGpuSeconds += telemetry.lastDecodeGpuSeconds = gpu;
      telemetry.totalDecodeWallSeconds += telemetry.lastDecodeWallSeconds = timing.wallMilliseconds / 1000.0;
    }
    return {std::move(result)};
  }

  CommandSample sample() const noexcept override { return timing; }

  NemoChonkModel &model;
  ModelTelemetry &telemetry;
  double started = awakeMilliseconds();
  double extraGpuSeconds = 0.0;
  CommandSample timing;
  std::optional<NemoPendingCommand> pending;
  bool verifyPending = false;
  ModelStepResult result;
  std::function<void(ModelStepResult &)> finish;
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
  explicit NemoStateReservation(std::shared_ptr<NemoStateSlot> s) : slot(std::move(s)) {}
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
        images(!request.images.empty()),
        scoreTokens(request.scoreTokens.begin(), request.scoreTokens.end()) {
    if (request.thinkingBudget) budget = *request.thinkingBudget;
    lookup.append(request.prompt);
  }

  SamplingParameters sampling;
  std::mt19937_64 random;
  bool constrained = false;
  bool ignoreEos = false;
  bool tools = false;
  bool thinking = false;
  bool images = false;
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
    if (!std::isfinite(score)) throw std::runtime_error("nonfinite target logits");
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

  std::optional<uint32_t> sample(std::span<const float> logits) {
    if (thinking && budget && generated >= budget->tokens) {
      const uint32_t token = budget->end.at(generated - budget->tokens);
      return tokenAllowed(token) ? std::optional{token} : std::nullopt;
    }
    const auto &p = sampling;
    double bestScore = -INFINITY;
    uint32_t bestId = 0;
    for (uint32_t id = 0; id < logits.size(); ++id) {
      if (!tokenAllowed(id)) continue;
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
};

ResidentDecoder::ResidentDecoder(metal::MetalBackend &backend, const std::filesystem::path &directory, uint32_t context,
                                 bool aneEnabled, bool kvFp8, uint32_t maxImagePatches)
    : pages_(NemoChonkModel::pageCount(context)),
      kvFormat_(kvFp8 ? NemoKvFormat::Fp8E4M3 : NemoKvFormat::BFloat16),
      model_(backend, directory, NemoChonkModel::optionsForServing(context, aneEnabled, kvFormat_, maxImagePatches)),
      statePool_(std::make_shared<StatePool>(backend, model_.stateSnapshotBytes())) {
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
  return {.commandRows = kRows, .lanes = 1};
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

StateAdmission ResidentDecoder::begin(const ModelRequest &request) {
  if (active_) return {.lane = {}, .failure = StateFailure::ConcurrencyLimit};
  sequences_.emplace(request.id, std::make_unique<Sequence>(request));
  return resume(request);
}

void ResidentDecoder::suspend(uint64_t id) {
  if (active_ != id) throw std::logic_error("unknown resident sequence");
  model_.dropImages();
  active_.reset();
}

StateAdmission ResidentDecoder::resume(const ModelRequest &request) {
  if (active_) return {.lane = {}, .failure = StateFailure::ConcurrencyLimit};
  auto &sequence = *sequences_.at(request.id);
  sequence.prefill = static_cast<uint32_t>(request.prompt.size());
  sequence.limit = request.maxNewTokens;
  sequence.images = !request.images.empty();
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
  if (request.prompt.size() > sequence.lookup.tokens().size()) {
    sequence.lookup.append(request.prompt.subspan(sequence.lookup.tokens().size()));
  }
  model_.dropImages();
  model_.reset();
  model_.prepareImages(request);
  telemetry_.imageEncodes += static_cast<uint64_t>(request.images.size());
  active_ = request.id;
  return {.lane = 0};
}

void ResidentDecoder::end(uint64_t id) {
  if (active_ == id) {
    model_.dropImages();
    active_.reset();
  }
  sequences_.erase(id);
}

std::unique_ptr<StateRestore> ResidentDecoder::beginRestore(uint64_t id, uint32_t boundary,
                                                            std::shared_ptr<const CompositeState> state, bool,
                                                            std::function<void()> completion) {
  const auto *nemo = dynamic_cast<const NemoCompositeState *>(state.get());
  if (active_ != id || !nemo) {
    throw std::logic_error("invalid resident composite state restore");
  }
  auto &seq = *sequences_.at(id);
  if (nemo->slot) {
    model_.restoreState(boundary, nemo->slot->span());
    seq.gpuArgmaxValid = false;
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
                          std::span<const uint8_t>(reinterpret_cast<const uint8_t *>(buffer_->data()), buffer_->size()));
      seq_.gpuArgmaxValid = false;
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
  return active_.has_value() && stateFile_ && stateFile_->takesWrite() && stateStaging_ &&
         stateStaging_->writes.load(std::memory_order_relaxed) == 0;
}

std::unique_ptr<StateOffload> ResidentDecoder::snapshotToDisk(uint64_t boundary, std::function<void()> completion) {
  if (!canSnapshotToDisk() || model_.length() != boundary) return {};
  const uint64_t bytes = model_.stateSnapshotBytes();
  auto disk = stateFile_->acquire(bytes);
  if (!disk) return {};
  auto diskState = std::make_shared<NemoCompositeState>(bytes, disk, stateFile_);
  auto op = [&]() -> std::shared_ptr<SlotFile::Operation> {
    std::shared_ptr<SlotFile::Operation> writeOp;
    model_.captureState(std::span<uint8_t>(reinterpret_cast<uint8_t *>(stateStaging_->buffer.data()), bytes));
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
  if (sequences_.find(id) == sequences_.end()) throw std::logic_error("unknown resident sequence");
  const auto idx = statePool_->acquire();
  if (!idx) {
    refusal = metal::AllocationFailure::EngineBudget;
    return {};
  }
  return std::make_shared<NemoStateReservation>(std::make_shared<NemoStateSlot>(statePool_, *idx));
}

std::shared_ptr<const CompositeState> ResidentDecoder::snapshot(uint64_t id) {
  if (active_ != id) throw std::logic_error("unknown resident sequence");
  const auto idx = statePool_->acquire();
  if (!idx) return {};
  auto slot = std::make_shared<NemoStateSlot>(statePool_, *idx);
  model_.captureState(slot->span());
  return std::make_shared<NemoCompositeState>(std::move(slot), stateFile_, stateStaging_);
}

std::optional<std::string> ResidentDecoder::provideMask(uint64_t id, std::span<const uint32_t> words,
                                                        std::span<const uint32_t>) {
  if (active_ != id || !sequences_.at(id)->constrained || words.size() != NemoChonkModel::vocabulary / 32)
    return "invalid mask for one target row";
  sequences_.at(id)->mask.assign(words.begin(), words.end());
  return {};
}

std::unique_ptr<ModelBatchTicket> ResidentDecoder::submit(const BatchPlan &plan, std::span<const ModelBatchItem> items,
                                                          std::function<void()> completion) {
  if (items.size() != 1 || active_ != items.front().requestId || items.front().logicalPosition != model_.length())
    throw std::logic_error("unexpected target sequence position");
  const auto &item = items.front();
  auto &s = *sequences_.at(item.requestId);
  auto step = std::make_unique<Step>(item.requestId, model_, telemetry_);
  auto &result = step->result;
  if (plan.kind == WorkKind::Prefill) {
    result.consumedPromptTokens = item.tokenCount;
    const PrefillLane lane{model_.length(), item.tokenCount};
    step->timing.work = prefillWork({&lane, 1}, 0, 1);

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
      if (!res) throw std::logic_error("invalid resident state reservation");
      auto sub = model_.submitChunk(item.inputTokens.subspan(cursor, targetOff - cursor), false, item.pageTable, {});
      step->extraGpuSeconds += model_.finishChunk(sub).gpuSeconds;
      model_.captureState(res->slot->span());
      captured.push_back(std::make_shared<NemoCompositeState>(res->slot, stateFile_, stateStaging_));
      cursor = targetOff;
      ++capIdx;
    }

    const uint32_t remaining = item.tokenCount - cursor;
    const bool last = model_.length() + remaining == s.prefill;
    std::shared_ptr<NemoStateSlot> endSlot;
    if (capIdx < item.stateCaptures.size()) {
      const auto &cap = item.stateCaptures[capIdx];
      if (cap.tokens != endPos || capIdx + 1 != item.stateCaptures.size())
        throw std::logic_error("unexpected trailing prefill state capture");
      const auto *res = dynamic_cast<const NemoStateReservation *>(cap.reservation.get());
      if (!res) throw std::logic_error("invalid resident state reservation");
      endSlot = res->slot;
    }

    s.gpuArgmaxValid = last;
    step->pending =
        model_.submitChunk(item.inputTokens.subspan(cursor, remaining), last, item.pageTable, std::move(completion), s.allowMask());
    if (last && s.constrained && s.mask.empty() && s.scoreTokens.empty()) {
      result.nextDecodeStage = DecodeStage::ApplyInitialMask;
    }
    step->finish = [this, &s, last, captured = std::move(captured), endSlot = std::move(endSlot)](ModelStepResult &r) mutable {
      if (endSlot) {
        model_.captureState(endSlot->span());
        captured.push_back(std::make_shared<NemoCompositeState>(std::move(endSlot), stateFile_, stateStaging_));
      }
      r.capturedStates = std::move(captured);
      if (last && !s.scoreTokens.empty()) {
        const auto logits = model_.logits();
        for (uint32_t token : s.scoreTokens) r.scoreLogits.push_back(logits[token]);
        r.finished = true;
      }
    };
    return step;
  }

  if (s.constrained && s.mask.empty()) throw std::logic_error("target decode without a mask");
  const auto pickToken = [&](uint32_t row) -> std::optional<uint32_t> {
    if (s.canUseGpuArgmax()) {
      bool nonfinite = false;
      const uint32_t best = model_.argmaxTokenAt(row, &nonfinite);
      if (nonfinite) throw std::runtime_error("nonfinite target logits");
      return best != UINT32_MAX ? std::optional{best} : std::nullopt;
    }
    return s.sample(model_.logitsAt(row));
  };

  std::optional<uint32_t> token;
  if (s.pendingToken) {
    token = *s.pendingToken;
    s.pendingToken.reset();
  } else {
    token = pickToken(0);
  }
  s.mask.clear();
  if (!token) {
    result.failure = "no token satisfies the output constraint";
  } else if (*token == kEnd) {
    result.finished = true;
  } else {
    s.accept(*token, result);
    if (s.generated == s.limit) {
      result.outputTokensWithoutKv = 1;
    } else {
      const uint32_t curPos = model_.length();
      const uint64_t pageCap = uint64_t{item.pageTable.size()} * kv::kPageTokens;
      const uint32_t maxEndPos =
          static_cast<uint32_t>(std::min<uint64_t>({pageCap, model_.options().maxSeqLen, UINT32_MAX}));
      const uint32_t availAfterAnchor = (maxEndPos > curPos + 1u) ? (maxEndPos - curPos - 1u) : 0u;
      const uint32_t remGenAfterAnchor = s.limit - s.generated;
      const bool canSpeculate =
          !s.constrained && !s.images && s.scoreTokens.empty() && !s.budgetNear(1u) && remGenAfterAnchor >= 2u;
      uint32_t maxProps = 0u;
      if (canSpeculate && availAfterAnchor >= 2u && s.lookup.match().length >= 6u) {
        maxProps = std::min({7u, remGenAfterAnchor - 1u, availAfterAnchor});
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
      const uint32_t maxMtpFit = std::min({3u, remGenAfterAnchor - 1u, availAfterAnchor});
      const uint32_t mtpDepth =
          (props.empty() && canSpeculate && model_.hasMtp() && curPos >= 1u) ? s.chooseMtpDepth(maxMtpFit) : 0u;

      if (props.size() >= 2u || mtpDepth >= 1u) {
        const uint32_t totalRows = mtpDepth > 0u ? (1u + mtpDepth) : static_cast<uint32_t>(1u + props.size());
        std::vector<std::pair<uint32_t, std::shared_ptr<NemoStateSlot>>> capSlots;
        for (const auto &cap : item.stateCaptures) {
          const auto *res = dynamic_cast<const NemoStateReservation *>(cap.reservation.get());
          if (!res) throw std::logic_error("invalid resident decode state reservation");
          if (cap.tokens > curPos && cap.tokens <= curPos + totalRows) {
            capSlots.emplace_back(cap.tokens, res->slot);
          }
        }
        s.gpuArgmaxValid = true;
        step->verifyPending = true;
        const auto stepStart = AwakeClock::now();
        if (mtpDepth > 0u) {
          step->pending = model_.submitVerifyMtp(*token, mtpDepth, item.pageTable, s.allowMask(), std::move(completion));
        } else {
          std::vector<uint32_t> verifyTokens;
          verifyTokens.reserve(totalRows);
          verifyTokens.push_back(*token);
          verifyTokens.insert(verifyTokens.end(), props.begin(), props.end());
          std::vector<uint32_t> allowMasks(totalRows, s.allowMask());
          step->pending = model_.submitVerify(verifyTokens, item.pageTable, allowMasks, std::move(completion));
        }
        step->finish = [this, &s, curPos, props = std::move(props), mtpDepth, stepStart,
                        capSlots = std::move(capSlots), pickToken](ModelStepResult &r) mutable {
          if (mtpDepth > 0u) {
            props.clear();
            props.reserve(mtpDepth);
            for (uint32_t j = 0; j < mtpDepth; ++j) {
              props.push_back(model_.draftedToken(j));
            }
          }
          r.draftedTokens = static_cast<uint32_t>(props.size());
          uint32_t accepted = 1u;
          bool stopEarly = false;
          for (uint32_t j = 0; j < props.size(); ++j) {
            const std::optional<uint32_t> next = pickToken(j);
            if (!next) {
              r.failure = "no token satisfies the output constraint";
              stopEarly = true;
              break;
            }
            if (*next == kEnd) {
              r.finished = true;
              stopEarly = true;
              break;
            }
            if (*next != props[j] || s.stopsThinking(*next) || s.budgetNear(1u)) {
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
            const std::optional<uint32_t> bonus = pickToken(static_cast<uint32_t>(props.size()));
            if (!bonus) {
              r.failure = "no token satisfies the output constraint";
            } else if (*bonus == kEnd) {
              r.finished = true;
            } else {
              s.pendingToken = *bonus;
            }
          }
          if (mtpDepth > 0u) {
            s.recordMtpOutcome(mtpDepth, r.acceptedDraftTokens, millisecondsSince(stepStart));
          }
          for (auto &[boundary, slot] : capSlots) {
            if (boundary > curPos && boundary <= curPos + accepted) {
              model_.captureVerifySlot(boundary - curPos - 1u, slot->span());
              r.capturedStates.push_back(std::make_shared<NemoCompositeState>(std::move(slot), stateFile_, stateStaging_));
              break;
            }
          }
          model_.commitVerify(accepted);
          if (r.finished || !r.failure.empty()) {
            s.pendingToken.reset();
          }
        };
      } else {
        std::shared_ptr<NemoStateSlot> replySlot;
        uint32_t replyBoundary = 0;
        if (!item.stateCaptures.empty()) {
          const auto &cap = item.stateCaptures.front();
          const auto *res = dynamic_cast<const NemoStateReservation *>(cap.reservation.get());
          if (!res) throw std::logic_error("invalid resident decode state reservation");
          if (curPos + 1u == cap.tokens) {
            replySlot = res->slot;
            replyBoundary = cap.tokens;
          }
        }
        s.gpuArgmaxValid = true;
        step->pending =
            model_.submitChunk(result.outputTokens, true, item.pageTable, std::move(completion), s.allowMask());
        if (s.constrained) result.nextDecodeStage = DecodeStage::ApplyInitialMask;
        if (replySlot) {
          step->finish = [this, replySlot = std::move(replySlot), replyBoundary](ModelStepResult &r) mutable {
            if (model_.length() == replyBoundary) {
              model_.captureState(replySlot->span());
              r.capturedStates.push_back(
                  std::make_shared<NemoCompositeState>(std::move(replySlot), stateFile_, stateStaging_));
            }
          };
        }
      }
    }
  }
  return step;
}

} // namespace splash::model
