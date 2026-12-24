#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/NemoChonk.h"
#include "model/DFlashDraft.hpp"
#include "model/WeightImages.hpp"
#include "model/WeightMemory.hpp"
#include "model/WeightSource.hpp"
#include "ops/AneNemoFfn.hpp"
#include "ops/AneNemoMixer.hpp"
#include "ops/DraftAttention.hpp"
#include "ops/DraftSelector.hpp"
#include "ops/ExecutionPlans.hpp"
#include "ops/Linear.hpp"
#include "ops/MoE.hpp"
#include "ops/PagedKv.hpp"
#include "ops/Pixtral.hpp"
#include "ops/ResidentOps.hpp"
#include "ops/Vision.hpp"
#include "ops/Weights.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace splash {
struct ModelRequest;
} // namespace splash

namespace splash::model {

class OpenGguf;

struct NemoChonkConfig final {
  uint32_t blocks = 0;
  uint32_t hidden = 0;
  uint32_t vocab = 0;
  uint32_t denseFfn = 0;
  uint32_t attnHeads = 0;
  uint32_t headDim = 0;
  uint32_t idxHeads = 0;
  uint32_t idxDim = 0;
  uint32_t idxTopK = 0;
  uint32_t ssmHeads = 0;
  uint32_t ssmKeyDim = 0;
  uint32_t ssmValDim = 0;
  uint32_t ssmInner = 0;
  uint32_t ssmConvK = 4;
  uint32_t householder = 3;
  uint32_t experts = 0;
  uint32_t expertsPerToken = 0;
  uint32_t moeLatent = 0;
  uint32_t moeExpertFfn = 0;
  float rmsEps = 1e-5f;
  float lnEps = 1e-6f;
  float routedScale = 3.16f;
  float reluClamp = 16.0f;
};

enum class NemoKvFormat : uint8_t { BFloat16, Fp8E4M3 };

struct NemoChonkOptions final {
  uint32_t lanes = 1;
  uint32_t maxSeqLen = 8192;
  uint32_t maxChunkRows = 512;
  NemoKvFormat kvFormat = NemoKvFormat::BFloat16;
  ops::Int8Activations int8Activations = ops::Int8Activations::Off;
  bool aneMixer = true;
  uint32_t aneGdpMoeBlocks = 3;    // 0..4 blocks of [4608, 3072] on GDP+MoE layers (overlapped with Shortcut MoE)
  uint32_t aneGdpDenseBlocks = 1;  // 0..3 blocks of [4608, 3072] on non-MoE GDP layers (1 ANE + 3 GPU balanced)
  bool aneDsaMoe = true;           // Offload dsaQkv [4608, 3072] on DSA+MoE layers (overlapped with Shortcut MoE)
  bool aneFfn = true;              // Channel-split MoE Shared Experts & Dense FFNs onto ANE (FP16 clamped-ReLU^2)
  uint32_t aneFfnBlockCols = 1024; // Intermediate channels per ANE FFN eval (1024, 1536, 2048)
  uint32_t aneDenseFfnBlocks = 3;  // Blocks of aneFfnBlockCols per Dense FFN layer (3072 ANE / 9216 GPU balanced)
  uint32_t aneSharedFfnBlocks = 1; // Blocks of aneFfnBlockCols per MoE Shared Expert layer (1024 ANE / 3072 GPU balanced)
  uint32_t aneMinRows = 256;       // Minimum prefill chunk rows to trigger ANE offload
  bool enableMtp = true;           // Load companion blk.40 MTP predictor when present in directory
  uint32_t exactVerifyRows = 4;    // Largest verification that keeps a lone token's bits. More rows cost too much.
  uint32_t maxImagePatches = 0;    // Maximum Pixtral patches per image (0 disables vision encoder)
  std::optional<std::filesystem::path> draftDirectory; // Optional external DFlash2 draft directory
};

struct NemoDraftConfig final {
  DFlashDraftLayout layout;
  uint32_t maskToken = 0;
  bool blockReadoutTaps = false;
};

struct NemoDFlashProposalDist final {
  uint32_t token = 0;
  std::span<const uint32_t> candidates;
  std::span<const float> probs;
};

struct NemoChonkStepStats final {
  double gpuSeconds = 0.0;
  double wallSeconds = 0.0;
};

struct NemoAneStats final {
  bool configured = false;
  bool active = false;
  bool released = false;
  uint32_t minimumRows = 0;
  uint64_t commands = 0;
  uint64_t evaluations = 0;
  uint64_t allocatedBytes = 0;
  double milliseconds = 0.0;
  std::string description;
};

struct NemoDecodeLane final {
  uint32_t lane;
  std::span<const uint32_t> tokens; // Anchor plus lookup tokens, or the anchor alone for MTP/DFlash2.
  std::span<const uint32_t> pages;
  uint32_t allowMask;
  uint32_t mtpDepth = 0;
  uint32_t dflashDepth = 0;
  float draftTemperature = 0.0f;
  uint64_t draftSeed = 0;
};

struct NemoRows final {
  uint32_t lane, offset, count, position;
};

struct NemoPendingCommand final {
  metal::CommandTicket ticket;
  uint32_t rows = 0;
  bool useAneMixer = false;
  bool useAneFfn = false;
  std::array<NemoRows, 2> ranges{};
  uint32_t width = 1;
  bool verify = false;
  bool isDecode = false;
};

class NemoChonkModel final {
public:
  static constexpr std::string_view family = "NemoChonk-Nano-95B-A7B";
  static constexpr uint32_t maxLanes = 2;
  static constexpr uint32_t vocabulary = 262144;
  static constexpr uint32_t maximumContext = 1048576;
  static constexpr uint32_t defaultChunkRows = 512;
  static constexpr uint32_t kScoreRows = 64;
  static constexpr uint32_t imagePatchPixels = ops::Pixtral::patch;
  static constexpr uint32_t defaultImagePatches = ops::Pixtral::maxSide * ops::Pixtral::maxSide;

  static constexpr uint32_t pageCount(uint32_t context) noexcept {
    return (context + SPLASH_SPECULATIVE_SCRATCH_TOKENS + kv::kPageTokens - 1) / kv::kPageTokens;
  }
  static constexpr uint64_t pageBytes(NemoKvFormat format = NemoKvFormat::BFloat16) noexcept {
    // 8 DSA layers * kv::kPageTokens (32) * (K + V (256 each) + IK (128))
    return format == NemoKvFormat::BFloat16
               ? 8ULL * kv::kPageTokens * (2ULL * 256u * 2u + 128u * 2u)
               : 8ULL * kv::kPageTokens * (2ULL * (256u + 2u) + (128u + 1u));
  }
  static constexpr uint64_t mtpPageBytes = uint64_t{kv::kPageTokens} * (2 * 256 + 128) * sizeof(uint16_t);
  [[nodiscard]] static uint64_t requiredBytes(uint32_t context, bool aneEnabled,
                                              NemoKvFormat format = NemoKvFormat::BFloat16,
                                              bool hasVision = false, uint32_t lanes = 1,
                                              bool hasMtp = false, bool hasDFlash = false) noexcept;
  [[nodiscard]] static uint32_t autoContext(uint64_t budgetBytes, bool aneEnabled,
                                            NemoKvFormat format = NemoKvFormat::BFloat16,
                                            bool hasVision = false, uint32_t lanes = 1,
                                            bool hasMtp = false, bool hasDFlash = false) noexcept;
  [[nodiscard]] static NemoChonkOptions optionsForServing(
      uint32_t context, bool aneEnabled, NemoKvFormat format = NemoKvFormat::BFloat16,
      uint32_t maxImagePatches = 0, uint32_t lanes = 1,
      std::optional<std::filesystem::path> draftDirectory = std::nullopt) noexcept;
  [[nodiscard]] static NemoDraftConfig readDraftConfig(const std::filesystem::path &configPath);
  static void inspectDraft(const std::filesystem::path &configPath);
  [[nodiscard]] static std::vector<std::filesystem::path> findGgufsInDirectory(const std::filesystem::path &path);
  [[nodiscard]] static std::optional<std::filesystem::path> findMtpGgufInDirectory(const std::filesystem::path &path);
  [[nodiscard]] static std::optional<std::filesystem::path> findVisionGgufInDirectory(const std::filesystem::path &path);
  [[nodiscard]] static bool isNemoChonkDirectory(const std::filesystem::path &targetDir) noexcept;
  static void inspect(const std::filesystem::path &targetDir);
  static void inspectVisionGguf(const std::filesystem::path &visionDir,
                                SourceContents contents = SourceContents::Files);

  NemoChonkModel(metal::MetalBackend &backend, const std::filesystem::path &ggufPath,
                 NemoChonkOptions options = {});
  ~NemoChonkModel();
  NemoChonkModel(const NemoChonkModel &) = delete;
  NemoChonkModel &operator=(const NemoChonkModel &) = delete;

  [[nodiscard]] const NemoChonkConfig &config() const noexcept { return config_; }
  [[nodiscard]] const NemoChonkOptions &options() const noexcept { return options_; }
  [[nodiscard]] uint32_t position(uint32_t lane = 0) const { return lanes_.at(lane).position; }
  [[nodiscard]] uint32_t length(uint32_t lane = 0) const { return position(lane); }
  [[nodiscard]] uint64_t weightBytes() const noexcept { return weightBytes_; }
  [[nodiscard]] uint64_t stateBytes() const noexcept { return stateBytes_; }
  [[nodiscard]] uint64_t scratchBytes() const noexcept { return scratchBytes_; }
  [[nodiscard]] uint64_t visionArenaBytes() const noexcept { return encoder_ ? encoder_->arenaBytes() : 0; }
  [[nodiscard]] bool hasVision() const noexcept { return encoder_ != nullptr; }
  [[nodiscard]] uint64_t aneBytes() const noexcept {
    return (aneMixer_ ? aneMixer_->allocatedBytes() : 0) + (aneFfn_ ? aneFfn_->allocatedBytes() : 0);
  }
  [[nodiscard]] const ops::AneNemoMixer *aneMixer() const noexcept { return aneMixer_.get(); }
  [[nodiscard]] const ops::AneNemoFfn *aneFfn() const noexcept { return aneFfn_.get(); }
  [[nodiscard]] bool hasMtp() const noexcept { return hasMtp_; }
  [[nodiscard]] bool hasMtpProposalDist() const noexcept { return useProxy_; }
  [[nodiscard]] NemoDFlashProposalDist mtpProposalDist(uint32_t index, uint32_t lane = 0) const;
  // Lets MTP draft the rare tokens a resumed prompt used lately. Snapshots leave them out.
  void seedDraftVocabulary(std::span<const uint32_t> tokens, uint32_t lane = 0);
  [[nodiscard]] bool hasDFlash() const noexcept { return hasDFlash_; }
  [[nodiscard]] uint32_t dflashProposalCount(uint32_t lane = 0) const;
  [[nodiscard]] NemoDFlashProposalDist dflashProposalDist(uint32_t index, uint32_t lane = 0) const;
  [[nodiscard]] uint64_t kvBytesPerPage() const noexcept {
    return pageBytes(options_.kvFormat) + (hasMtp_ ? mtpPageBytes : 0);
  }
  [[nodiscard]] NemoAneStats aneStats() const;
  [[nodiscard]] WeightMemory &weightMemory() noexcept;

  // Reset all recurrent GDP states and page table to position 0.
  void reset(uint32_t lane = 0);
  void prepareImages(const ::splash::ModelRequest &request, uint32_t lane = 0);
  void dropImages(uint32_t lane = 0);

  // Composite GDP recurrent state snapshot size and capture/restore for prefix cache.
  [[nodiscard]] uint64_t stateSnapshotBytes() const noexcept;
  void captureState(std::span<uint8_t> dst, uint32_t lane = 0) const;
  void restoreState(uint32_t boundary, std::span<const uint8_t> src, uint32_t lane = 0);

  // Paged KV management for Splash's resident server path.
  [[nodiscard]] uint64_t kvPageBytes() const noexcept { return kvBytesPerPage(); }
  void copyPage(uint32_t from, uint32_t to);
  void clearPage(uint32_t page);
  void readPage(uint32_t page, std::span<std::byte> dst) const;
  void writePage(uint32_t page, std::span<const std::byte> src);

  // Asynchronous chunk submission for ResidentDecoder.
  [[nodiscard]] NemoPendingCommand submitChunk(std::span<const uint32_t> tokens, bool computeLogits,
                                               std::span<const uint32_t> pages,
                                               metal::CommandCompletion completion = {},
                                               uint32_t argmaxAllowMask = NEMO_ALLOW_ALL, uint32_t lane = 0);
  [[nodiscard]] NemoChonkStepStats finishChunk(NemoPendingCommand &pending);

  // The engine owns physical pages. Each input must have a private writable tail.
  // For a verify command call finishVerify then commitVerify for every range, including
  // any plain anchor. Otherwise finishChunk advances all lanes directly.
  [[nodiscard]] NemoPendingCommand submitDecode(std::span<const NemoDecodeLane> batch,
                                                 metal::CommandCompletion completion = {});
  // Transactional multi-row verification leaves committed state intact.
  // Call finishVerify(), optionally captureVerifySlot(), then commitVerify(acceptedRows).
  [[nodiscard]] NemoPendingCommand submitVerify(std::span<const uint32_t> tokens,
                                                std::span<const uint32_t> pages,
                                                std::span<const uint32_t> allowMasks,
                                                metal::CommandCompletion completion = {});
  // Propose draftDepth (1..3) tokens via native MTP blk.40, verify [anchor, d1..dD] on target,
  // and resync MTP KV slots all within one GPU command submission.
  [[nodiscard]] NemoPendingCommand submitVerifyMtp(uint32_t anchorToken, uint32_t draftDepth,
                                                   std::span<const uint32_t> pages, uint32_t allowMask,
                                                   metal::CommandCompletion completion = {});
  NemoChonkStepStats finishVerify(NemoPendingCommand &pending);
  void captureVerifySlot(uint32_t rowIndex, std::span<uint8_t> dst, uint32_t lane = 0) const;
  void commitVerify(uint32_t acceptedRows, uint32_t lane = 0);
  [[nodiscard]] uint32_t draftedToken(uint32_t index, uint32_t lane = 0) const;

  // Prefill a sequence of prompt tokens (chunked into <= maxChunkRows commands).
  // Computes FP32 logits for the final token of the sequence.
  NemoChonkStepStats prefill(std::span<const uint32_t> tokens);

  // Decode a single next token and compute its FP32 logits.
  NemoChonkStepStats decode(uint32_t token);

  // Host-readable view of the most recently computed FP32 logits [vocab].
  [[nodiscard]] std::span<const float> logits() const noexcept;
  [[nodiscard]] std::span<const float> logitsAt(uint32_t row) const noexcept;

  // Greedy argmax token id from the most recent logits (honors allowMask passed to submit).
  // Sets *nonfinite = true and returns UINT32_MAX if any allowed logit was NaN or Inf.
  [[nodiscard]] uint32_t argmaxToken(bool *nonfinite = nullptr) const noexcept;
  [[nodiscard]] uint32_t argmaxTokenAt(uint32_t row, bool *nonfinite = nullptr) const noexcept;

private:
  struct LayerWeights final {
    bool isDsa = false;
    bool hasDenseFfn = false;
    bool hasMoe = false;
    uint32_t dsaIndex = 0;
    uint32_t gdpIndex = 0;

    metal::MetalBuffer image;
    metal::MetalBuffer attnNorm, hcAttnRead, hcAttnWrite, hcAttnMix;

    // GDP mixer
    ops::Projection qkvg, ba, wo;
    metal::MetalBuffer ssmConv1d, ssmA, ssmDtB, ssmNorm;

    // DSA mixer
    ops::Projection dsaQkv, dsaWo, indexerQB, indexerK;
    ops::QuantizedSegment indexerProj;
    metal::MetalBuffer idxQNormW, idxQNormB, idxKNormW, idxKNormB;

    // FFN (Dense or MoE)
    metal::MetalBuffer ffnNorm, hcFfnRead, hcFfnWrite, hcFfnMix;
    ops::Projection ffnUp, ffnDown;

    // MoE
    metal::MetalBuffer hcMoeRead, ffnPreExpNorm, ffnRoutedNorm, expProbsB;
    ops::QuantizedSegment router;
    ops::Projection latentDown, latentUp, sharedUp, sharedDown;
    ops::QuantizedSegment routedUp, routedDown;
    ops::ExpertChunks expertChunks;
  };

  struct GdpState final {
    metal::MetalBuffer convState; // FP32 [3, conv_channels]
    metal::MetalBuffer ssmState;  // FP32 [24, 64, 128]
  };

  struct GdpVerifySnap final {
    metal::MetalBuffer convSnaps; // FP32 [NEMO_MAX_VERIFY_ROWS, 3, conv_channels]
    metal::MetalBuffer ssmSnaps;  // FP32 [NEMO_MAX_VERIFY_ROWS, 24, 64, 128]
  };

  struct DsaState final {
    metal::MetalBuffer kCache;   // FP8 E4M3 [totalPositions, 256]
    metal::MetalBuffer kScales;  // UE8M0    [totalPositions, 2]
    metal::MetalBuffer vCache;   // FP8 E4M3 [totalPositions, 256]
    metal::MetalBuffer vScales;  // UE8M0    [totalPositions, 2]
    metal::MetalBuffer ikCache;  // FP8 E4M3 [totalPositions, 128]
    metal::MetalBuffer ikScales; // UE8M0    [totalPositions]
  };

  struct MtpWeights final {
    metal::MetalBuffer image;
    metal::MetalBuffer enorm, hnorm, sharedHeadNorm;
    ops::Projection ehProj;
    metal::MetalBuffer attnNorm;
    ops::Projection dsaQkv, dsaWo, indexerQB, indexerK;
    ops::QuantizedSegment indexerProj;
    metal::MetalBuffer idxQNormW, idxQNormB, idxKNormW, idxKNormB;
    metal::MetalBuffer ffnNorm, ffnPreExpNorm, ffnRoutedNorm, expProbsB;
    ops::QuantizedSegment router;
    ops::Projection latentDown, latentUp, sharedUp, sharedDown;
    ops::QuantizedSegment routedUp, routedDown;
    ops::ExpertChunks expertChunks;
  };

  struct ActiveImage final {
    uint32_t offset = 0;
    uint32_t count = 0;
    metal::MetalBuffer embeddings;
  };

  friend struct NemoProxyBenchmark;
  struct ProxyRing final {
    uint32_t count = 0, cursor = 0;
    std::array<uint32_t, TEXT_PROXY_CTX_ROWS> ids{};
    void note(std::span<const uint32_t> tokens);
  };
  struct Lane final {
    ProxyRing ring;
    uint32_t mtpDrafted = 0;
    std::vector<GdpState> gdp;
    std::vector<ActiveImage> images;
    metal::MetalBuffer pages, prevReadout;
    uint32_t position = 0;
    uint32_t pending = 0;
    uint32_t offset = 0;
    uint32_t predSlot = 0;
    uint32_t dflashDrafted = 0;
    mutable uint32_t dflashCommittedInVerify = 0;
    mutable uint32_t pendingContextStart = 0;
    mutable uint32_t pendingContextRows = 0;
    mutable bool needsDraftRebuild = false;
    std::unique_ptr<DFlashDraftRing> draftRing;
    std::unique_ptr<DFlashContextWindow> draftWindow;
    metal::MetalBuffer pendingContextHidden;
  };
  void stagePages(uint32_t lane, uint32_t count, std::span<const uint32_t> pages);
  void addDsa(metal::CommandGraph &graph, std::span<const NemoRows> ranges, uint32_t rows,
              const LayerWeights *layer, bool cacheOnly, bool packed) const;
  void loadWeights(const std::vector<std::filesystem::path> &ggufPaths);
  void loadMtpWeights();
  void loadDFlashWeights();
  void loadVisionWeights();
  void allocateStateAndScratch();
  void encodePendingDraftContext(metal::CommandGraph &graph, std::span<const uint32_t> laneIds) const;
  void flushPendingDraftContext(uint32_t lane) const;
  void flushDraftTapRows(uint32_t lane, uint32_t srcRowOffset, uint32_t count, uint32_t startPosition) const;
  void initAneMixer();
  void initAneFfn();
  void releaseAne();
  void restoreAne();
  void addShortcutMoe(metal::CommandGraph &graph, const LayerWeights &l, uint32_t rows, bool packed) const;
  void addShortcutMoeWeights(metal::CommandGraph &graph, const metal::MetalBuffer &expProbsB,
                             const ops::QuantizedSegment &router, const ops::Projection &latentDown,
                             const ops::Projection &latentUp, const ops::ExpertChunks &expertChunks,
                             const metal::MetalBuffer &ffnRoutedNorm, uint32_t upFmt, uint32_t dnFmt,
                             uint32_t rows, bool packed, bool draft) const;
  void addMtpPredict(metal::CommandGraph &graph, const metal::MetalBuffer &tokBuf, const metal::MetalBuffer &hidBuf,
                     std::span<const NemoRows> ranges, uint32_t rows, bool cacheOnly) const;
  void addTargetForward(metal::CommandGraph &graph, uint32_t rows, bool computeLogits, uint32_t logitRows,
                        std::span<const uint32_t> argmaxAllowMasks, bool verifyMode, bool useAneMixer,
                        bool useAneFfn, const metal::MetalBuffer &readoutDst,
                        std::span<const NemoRows> ranges) const;
  NemoChonkStepStats runChunk(std::span<const uint32_t> tokens, bool computeLogits);
  NemoPendingCommand submitForward(std::span<const uint32_t> tokens, bool computeLogits, uint32_t logitRows,
                                   std::span<const uint32_t> pages, metal::CommandCompletion completion,
                                   std::span<const uint32_t> argmaxAllowMasks, bool verifyMode, uint32_t lane);
  void addTargetLinear(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                       ops::resident::ProjectionOutput first, uint32_t rows, bool packed,
                       std::optional<ops::resident::ProjectionOutput> second = {}, float clamp = 0) const;
  ops::PreparedInput addLinear(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                               const ops::Projection &proj, const metal::MetalBuffer &output,
                               uint32_t rows, ops::PreparedInput prepared = {}, bool packed = false) const;

  class ManagedWeights;

  metal::MetalBackend &backend_;
  std::unique_ptr<OpenGguf> openGguf_;
  std::unique_ptr<WeightSource> mtpSource_;
  std::unique_ptr<ManagedWeights> weightMemory_;
  NemoChonkConfig config_{};
  NemoChonkOptions options_{};
  uint32_t totalPages_ = 0;
  uint32_t totalPositions_ = 0;
  ops::Linear linearPrefill_;
  ops::Linear linearDecode_;
  bool useMmaMoe_ = true;
  bool fastTarget_ = false;

  metal::MetalBuffer globalImage_;
  ops::EmbeddingWeights tokenEmbd_;
  metal::MetalBuffer outputNorm_;
  metal::MetalBuffer hcHeadRead_;
  ops::Projection lmHead_;

  std::vector<LayerWeights> layers_;
  std::vector<Lane> lanes_;
  // One transaction spans at most eight disjoint snapshot rows across all lanes.
  std::vector<GdpVerifySnap> gdpVerifySnaps_;
  std::vector<DsaState> dsaStates_;
  std::filesystem::path modelSourcePath_;
  ops::resident::TextProxyBuffers proxy_;
  bool useProxy_ = false;
  void initProxy();
  void stageProxy(metal::CommandGraph &graph, std::span<const NemoDecodeLane> batch, TextProxyParams &params);
  bool hasMtp_ = false;
  bool hasDFlash_ = false;
  MtpWeights mtp_{};
  DsaState mtpState_{};
  uint32_t dflashMaskToken_ = 0;
  bool dflashBlockReadoutTaps_ = false;
  std::array<uint32_t, 4> dflashTapBlocks_{};
  DFlashDraftLayout dflashLayout_{};
  DFlashDraftWeights dflashWeights_{};
  std::unique_ptr<ops::ExecutionPlans> dflashPlans_;
  std::unique_ptr<DFlashDraft> dflash_;
  std::shared_ptr<StateAllocationTracker> dflashStateTracker_;
  DFlashDecodeBuffers dflashDecode_{};
  DFlashPrefillBuffers dflashPrefill_{};
  ops::DraftSelectorBuffers dflashSelector_{};
  metal::MetalBuffer dflashInvFreq_;
  metal::MetalBuffer dflashInputTokens_;
  metal::MetalBuffer dflashDraftPositions_;
  metal::MetalBuffer dflashContextPositions_;
  metal::MetalBuffer dflashLengths_;
  metal::MetalBuffer dflashPackMeta_;
  metal::MetalBuffer dflashPendingBuf_;
  metal::MetalBuffer capturedHiddenBuf_;
  uint32_t dflashHeadStorageRows_ = 0;
  std::unique_ptr<OpenGguf> visionGguf_;
  metal::MetalBuffer visionImage_;
  std::unique_ptr<ops::Pixtral> encoder_;

  // Shared constant buffers for MoE.
  metal::MetalBuffer slotTable_;
  metal::MetalBuffer expertScales_;
  metal::MetalBuffer zeroLatent_;
  metal::MetalBuffer zeroHidden_;

  // Scratch buffers.
  metal::MetalBuffer tokensBuf_;
  metal::MetalBuffer streams_;
  metal::MetalBuffer normOut_;
  metal::MetalBuffer shortcutOut_;
  metal::MetalBuffer subUpdate_;
  metal::MetalBuffer routedOut_;
  metal::MetalBuffer lastNormOut_;
  metal::MetalBuffer logitsF32_;
  metal::MetalBuffer argmaxBuf_;

  // GDP scratch.
  metal::MetalBuffer qkvg_;
  metal::MetalBuffer ba_;
  metal::MetalBuffer convOut_;
  metal::MetalBuffer gdpBeta_;
  metal::MetalBuffer gdpDecay_;
  metal::MetalBuffer gdpOutF32_;
  metal::MetalBuffer gdpGated_;

  // DSA scratch.
  metal::MetalBuffer dsaQkv_;
  metal::MetalBuffer dsaIqIn_;
  metal::MetalBuffer dsaIq_;
  metal::MetalBuffer dsaIkRaw_;
  metal::MetalBuffer dsaIw_;
  metal::MetalBuffer dsaScores_;
  metal::MetalBuffer dsaTopkScratch_;
  metal::MetalBuffer dsaTopk_;
  metal::MetalBuffer dsaPartialM_;
  metal::MetalBuffer dsaPartialL_;
  metal::MetalBuffer dsaPartialO_;
  metal::MetalBuffer dsaAttnOut_;

  // Dense FFN & MoE scratch.
  metal::MetalBuffer denseInter_;
  metal::MetalBuffer moeLatent_;
  metal::MetalBuffer moeRouted_;
  metal::MetalBuffer moeNormed_;
  ops::MoeScratch moeScratch_{};
  ops::LinearScratch linearScratch_{};
  metal::MetalBuffer prefillReadouts_;
  metal::MetalBuffer mtpEmb_;
  metal::MetalBuffer mtpPair_;
  metal::MetalBuffer mtpResid_;
  metal::MetalBuffer mtpHeadOut_;
  metal::MetalBuffer mtpCacheTokens_;
  metal::MetalBuffer mtpCacheHidden_;
  std::unique_ptr<ops::AneNemoMixer> aneMixer_;
  std::unique_ptr<ops::AneNemoFfn> aneFfn_;

  uint64_t weightBytes_ = 0;
  uint64_t stateBytes_ = 0;
  uint64_t scratchBytes_ = 0;
  uint64_t savedAneCommands_ = 0;
  uint64_t savedAneEvaluations_ = 0;
  double savedAneMilliseconds_ = 0.0;
};

} // namespace splash::model
