#pragma once

#include "model/DraftDepth.hpp"
#include "model/Model.hpp"
#include "model/NemoChonk.hpp"
#include "model/SlotFile.hpp"
#include "model/StateTransfer.hpp"
#include "model/WeightMemory.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <unordered_map>

namespace splash::model {

// A resident target that owns its recurrent state and DSA KV cache.
// After preemption the engine replays the committed tokens, so no page alone is
// a reusable prompt.
class ResidentDecoder final : public Model, public kv::ExtentStorage {
public:
  struct StatePool;
  struct StateStaging;
  static constexpr uint32_t maxLanes = NemoChonkModel::maxLanes;
  static bool matches(const std::filesystem::path &target) noexcept {
    return NemoChonkModel::isNemoChonkDirectory(target);
  }
  static constexpr uint32_t maximumContext = NemoChonkModel::maximumContext;
  static constexpr uint32_t vocabulary = NemoChonkModel::vocabulary;
  static constexpr uint32_t imagePatchPixels = NemoChonkModel::imagePatchPixels;
  static constexpr uint32_t defaultImagePatches = NemoChonkModel::defaultImagePatches;

  static bool expectsMtp(const std::filesystem::path &target) {
    return NemoChonkModel::optionsForServing(1, false).enableMtp &&
           NemoChonkModel::findMtpGgufInDirectory(target).has_value();
  }
  [[nodiscard]] static uint64_t requiredBytes(uint32_t context, bool aneEnabled,
                                              bool kvFp8 = false, bool hasVision = false, uint32_t lanes = 1,
                                              bool hasMtp = false, bool hasDFlash = false) noexcept {
    return NemoChonkModel::requiredBytes(context, aneEnabled,
                                         kvFp8 ? NemoKvFormat::Fp8E4M3 : NemoKvFormat::BFloat16, hasVision, lanes,
                                         hasMtp, hasDFlash);
  }
  [[nodiscard]] static uint32_t autoContext(uint64_t budgetBytes, bool aneEnabled,
                                            bool kvFp8 = false, bool hasVision = false, uint32_t lanes = 1,
                                            bool hasMtp = false, bool hasDFlash = false) noexcept {
    return NemoChonkModel::autoContext(budgetBytes, aneEnabled,
                                       kvFp8 ? NemoKvFormat::Fp8E4M3 : NemoKvFormat::BFloat16, hasVision, lanes,
                                       hasMtp, hasDFlash);
  }
  [[nodiscard]] static bool aneRequested(bool neuralEngine) noexcept {
    const NemoChonkOptions opts = NemoChonkModel::optionsForServing(1, neuralEngine);
    return opts.aneMixer || opts.aneFfn;
  }

  ResidentDecoder(metal::MetalBackend &backend, const std::filesystem::path &directory, uint32_t context,
                  bool aneEnabled, bool kvFp8 = false, uint32_t maxImagePatches = 0, uint32_t lanes = 1,
                  std::optional<std::filesystem::path> draftDirectory = std::nullopt);
  ~ResidentDecoder() override;

  [[nodiscard]] CommandLimits commandLimits() const noexcept override;
  [[nodiscard]] CommandWork prefillWork(std::span<const PrefillLane> lanes, uint32_t pass,
                                        uint32_t passes) const override;
  [[nodiscard]] uint32_t prefillCommandBuffers() const noexcept override;
  [[nodiscard]] uint32_t prefillTailAlignment() const noexcept override;
  [[nodiscard]] bool capturesInDecode() const noexcept override { return true; }
  [[nodiscard]] StateAdmission begin(const ModelRequest &request) override;
  void suspend(uint64_t id) override;
  [[nodiscard]] StateAdmission resume(const ModelRequest &request) override;
  void end(uint64_t id) override;
  std::unique_ptr<StateRestore> beginRestore(uint64_t id, uint32_t boundary,
                                             std::shared_ptr<const CompositeState> state, bool restoreDraft,
                                             std::function<void()> completion) override;
  void setDraftContextPlan(uint64_t, DraftContextPlan) override {}
  std::shared_ptr<StateReservation> reserveState(uint64_t id, uint32_t tokens,
                                                 metal::AllocationFailure &refusal) override;
  std::shared_ptr<const CompositeState> snapshot(uint64_t id) override;
  [[nodiscard]] bool canSnapshotToDisk() const noexcept override;
  [[nodiscard]] std::unique_ptr<StateOffload> snapshotToDisk(uint64_t id,
                                                               std::function<void()> completion) override;
  void setStateFile(std::shared_ptr<SlotFile> stateFile);
  [[nodiscard]] std::shared_ptr<const CompositeState> adoptState(const SlotRecord &record, uint32_t tokens) const;
  [[nodiscard]] uint64_t kvPageBytes() const noexcept { return model_.kvPageBytes(); }
  [[nodiscard]] uint64_t stateSnapshotBytes() const noexcept { return model_.stateSnapshotBytes(); }
  [[nodiscard]] bool hasMtp() const noexcept { return model_.hasMtp(); }
  [[nodiscard]] bool hasExternalDraft() const noexcept { return model_.hasDFlash(); }
  [[nodiscard]] bool usesFp8Kv() const noexcept { return kvFormat_ == NemoKvFormat::Fp8E4M3; }
  void readPage(uint32_t page, std::span<std::byte> dst) const { model_.readPage(page, dst); }
  void writePage(uint32_t page, std::span<const std::byte> src) { model_.writePage(page, src); }
  uint64_t releaseIdleBuffer(bool) noexcept override { return 0; }
  std::optional<std::string> provideMask(uint64_t id, std::span<const uint32_t> words,
                                         std::span<const uint32_t> forced) override;
  std::unique_ptr<ModelBatchTicket> submit(const BatchPlan &plan, std::span<const ModelBatchItem> items,
                                           std::function<void()> completion) override;

  [[nodiscard]] ModelTelemetry telemetry() const noexcept { return telemetry_; }
  [[nodiscard]] NemoAneStats aneStats() const { return model_.aneStats(); }
  [[nodiscard]] WeightMemory &weightMemory() noexcept { return model_.weightMemory(); }

  uint32_t pageCount() const noexcept override { return pages_; }
  uint32_t extentPages() const noexcept override { return pages_; }
  uint64_t bytesPerPage(kv::PageForm form) const noexcept override;
  metal::AllocationResult allocateExtent(uint32_t extent, kv::PageForm form) override;
  void releaseExtent(uint32_t extent) override;
  void copyPages(std::span<const kv::PageCopy> copies) override;
  void clearPages(std::span<const uint32_t> pages) override;

private:
  struct Sequence;
  ModelTelemetry telemetry_;
  uint32_t pages_ = 0;
  NemoKvFormat kvFormat_ = NemoKvFormat::BFloat16;
  bool allocated_ = false;
  NemoChonkModel model_;
  std::shared_ptr<StatePool> statePool_;
  std::shared_ptr<SlotFile> stateFile_;
  std::shared_ptr<StateStaging> stateStaging_;
  Sequence &active(uint64_t id) const;
  std::vector<std::optional<uint64_t>> active_;
  DraftDepth mtpDepths_;  // What the last request learned, for the next one to start from.
  std::unordered_map<uint64_t, std::unique_ptr<Sequence>> sequences_;
};

} // namespace splash::model
