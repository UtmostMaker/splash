#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/MoE.h"
#include "metal/abi/NemoChonk.h"
#include "ops/MoE.hpp"

#include <cstdint>
#include <optional>
#include <span>

namespace splash::ops {

// Compute-graph dispatch helpers for resident hybrid models (wide residual,
// Gated Delta Product, Dynamic Sparse Attention, biased latent MoE, clamped
// ReLU^2, and parallel argmax).
namespace resident {

struct TextProxyBuffers final {
  metal::MetalBuffer codes, scales, ids, pairs, scratch, dist;
};

void addProxyPack(metal::CommandGraph &graph, const Projection &head, const TextProxyBuffers &b,
                  uint32_t count, bool sequential);

void addProxyProposal(metal::CommandGraph &graph, const Projection &head, const TextProxyBuffers &b,
                      const metal::MetalBuffer &input, const metal::MetalBuffer &tokens,
                      const metal::MetalBuffer &next, const TextProxyParams &params, uint32_t rows);

struct ProjectionOutput final {
  const Projection &weights;
  const metal::MetalBuffer &output;
};

// The caller retains the ordinary projection path for other layouts.
[[nodiscard]] bool tryAddQ80(metal::CommandGraph &graph, const Linear &linear, const LinearScratch &scratch,
                             const metal::MetalBuffer &input, ProjectionOutput first,
                             std::optional<ProjectionOutput> second, uint32_t rows, bool packed, float clamp);

void addBatchColumns(metal::CommandGraph &graph, const Linear &decode, const metal::MetalBuffer &input,
                     const Projection &proj, const metal::MetalBuffer &output, const LinearScratch &scratch,
                     uint32_t rows);

void addWideInitReadRms(metal::CommandGraph &graph, const metal::MetalBuffer &embed, const metal::MetalBuffer &streams,
                        const metal::MetalBuffer &readW, const metal::MetalBuffer &normW,
                        const metal::MetalBuffer &normOut, const metal::MetalBuffer &shortcutReadW,
                        const metal::MetalBuffer &shortcutNormW, const metal::MetalBuffer &shortcutOut,
                        const NemoWideReadParams &params);

void addWideWriteReadRms(metal::CommandGraph &graph, const metal::MetalBuffer &streams,
                         const metal::MetalBuffer &update, const metal::MetalBuffer &addBuf,
                         const metal::MetalBuffer &mixW, const metal::MetalBuffer &writeW,
                         const metal::MetalBuffer &readW, const metal::MetalBuffer &normW,
                         const metal::MetalBuffer &normOut, const metal::MetalBuffer &shortcutReadW,
                         const metal::MetalBuffer &shortcutNormW, const metal::MetalBuffer &shortcutOut,
                         const NemoWideReadParams &params);

void addWideWrite(metal::CommandGraph &graph, const metal::MetalBuffer &streams, const metal::MetalBuffer &update,
                  const metal::MetalBuffer &mixW, const metal::MetalBuffer &writeW, const NemoWideWriteParams &params);

void addGdpDecodeFused(metal::CommandGraph &graph, const metal::MetalBuffer &qkvg, const metal::MetalBuffer &ba,
                       const metal::MetalBuffer &convW, const metal::MetalBuffer &aLog, const metal::MetalBuffer &dtB,
                       const metal::MetalBuffer &normW, const metal::MetalBuffer &convState,
                       const metal::MetalBuffer &ssmState, const metal::MetalBuffer &out, const NemoGdpParams &params);

void addGdpVerifyFused(metal::CommandGraph &graph, const metal::MetalBuffer &qkvg, const metal::MetalBuffer &ba,
                       const metal::MetalBuffer &convW, const metal::MetalBuffer &aLog, const metal::MetalBuffer &dtB,
                       const metal::MetalBuffer &normW, const metal::MetalBuffer &convStateIn,
                       const metal::MetalBuffer &ssmStateIn, const metal::MetalBuffer &convSnaps,
                       const metal::MetalBuffer &ssmSnaps, const metal::MetalBuffer &out, const NemoGdpParams &params);

void addGdpPrefill(metal::CommandGraph &graph, const metal::MetalBuffer &qkvg, const metal::MetalBuffer &ba,
                   const metal::MetalBuffer &convW, const metal::MetalBuffer &aLog, const metal::MetalBuffer &dtB,
                   const metal::MetalBuffer &normW, const metal::MetalBuffer &convState,
                   const metal::MetalBuffer &ssmState, const metal::MetalBuffer &convOut,
                   const metal::MetalBuffer &betaBuf, const metal::MetalBuffer &decayBuf,
                   const metal::MetalBuffer &outF32, const metal::MetalBuffer &outGated, const NemoGdpParams &params);

void addDsaWriteCache(metal::CommandGraph &graph, const metal::MetalBuffer &qkv, const metal::MetalBuffer &ikRaw,
                      const metal::MetalBuffer &kNormW, const metal::MetalBuffer &kNormB,
                      const metal::MetalBuffer &kCache, const metal::MetalBuffer &kScales,
                      const metal::MetalBuffer &vCache, const metal::MetalBuffer &vScales,
                      const metal::MetalBuffer &ikCache, const metal::MetalBuffer &ikScales,
                      const metal::MetalBuffer &pageTable, const NemoDsaWriteParams &params);

void addLayerNorm(metal::CommandGraph &graph, const metal::MetalBuffer &in, const metal::MetalBuffer &weight,
                  const metal::MetalBuffer &bias, const metal::MetalBuffer &out, const NemoNormParams &params);

void addRmsNorm(metal::CommandGraph &graph, const metal::MetalBuffer &in, const metal::MetalBuffer &weight,
                const metal::MetalBuffer &out, const NemoNormParams &params);

void addBf16AddInplace(metal::CommandGraph &graph, const metal::MetalBuffer &dst, const metal::MetalBuffer &src,
                       uint64_t count);

void addMtpPairNorm(metal::CommandGraph &graph, const metal::MetalBuffer &emb, const metal::MetalBuffer &hidden,
                    const metal::MetalBuffer &eNorm, const metal::MetalBuffer &hNorm, const metal::MetalBuffer &dst,
                    const NemoNormParams &params);

void addArgmaxFinish(metal::CommandGraph &graph, const metal::MetalBuffer &partials, const metal::MetalBuffer &outToken,
                     const metal::MetalBuffer &nextTokens, const NemoArgmaxFinishParams &params);

void addPackMtpCache(metal::CommandGraph &graph, const metal::MetalBuffer &srcTokens, const metal::MetalBuffer &readouts,
                     const metal::MetalBuffer &prevReadout, const metal::MetalBuffer &dstTokens,
                     const metal::MetalBuffer &dstHidden, const NemoMtpPackParams &params);

void addPackDFlashVerifyIds(metal::CommandGraph &graph, const metal::MetalBuffer &treeTokens,
                            const metal::MetalBuffer &treeSizes, const metal::MetalBuffer &meta,
                            const metal::MetalBuffer &targetIds, uint32_t lanes);

void addDsaIndexerChunk(metal::CommandGraph &graph, const metal::MetalBuffer &iq, const metal::MetalBuffer &ikCache,
                        const metal::MetalBuffer &ikScales, const metal::MetalBuffer &iw,
                        const metal::MetalBuffer &scores, const metal::MetalBuffer &pageTable,
                        const metal::MetalBuffer &topkScratch, const metal::MetalBuffer &topk,
                        const NemoDsaIndexerParams &params);

void addDsaMqaDecode(metal::CommandGraph &graph, const metal::MetalBuffer &qkv, const metal::MetalBuffer &kCache,
                     const metal::MetalBuffer &kScales, const metal::MetalBuffer &vCache,
                     const metal::MetalBuffer &vScales, const metal::MetalBuffer &topk,
                     const metal::MetalBuffer &partialM, const metal::MetalBuffer &partialL,
                     const metal::MetalBuffer &partialO, const metal::MetalBuffer &pageTable,
                     const metal::MetalBuffer &out, const NemoDsaMqaParams &params);

void addDsaMqaPrefill(metal::CommandGraph &graph, const metal::MetalBuffer &qkv, const metal::MetalBuffer &kCache,
                      const metal::MetalBuffer &kScales, const metal::MetalBuffer &vCache,
                      const metal::MetalBuffer &vScales, const metal::MetalBuffer &topk, const metal::MetalBuffer &out,
                      const metal::MetalBuffer &pageTable, const NemoDsaMqaParams &params);

void addDsaWriteCacheBf16(metal::CommandGraph &graph, const metal::MetalBuffer &qkv, const metal::MetalBuffer &ikRaw,
                          const metal::MetalBuffer &kNormW, const metal::MetalBuffer &kNormB,
                          const metal::MetalBuffer &kCache, const metal::MetalBuffer &vCache,
                          const metal::MetalBuffer &ikCache, const metal::MetalBuffer &pageTable,
                          const NemoDsaWriteParams &params);

void addDsaIndexerChunkBf16(metal::CommandGraph &graph, const metal::MetalBuffer &iq,
                            const metal::MetalBuffer &ikCache, const metal::MetalBuffer &iw,
                            const metal::MetalBuffer &scores, const metal::MetalBuffer &pageTable,
                            const metal::MetalBuffer &topkScratch, const metal::MetalBuffer &topk,
                            const NemoDsaIndexerParams &params);

void addDsaMqaDecodeBf16(metal::CommandGraph &graph, const metal::MetalBuffer &qkv, const metal::MetalBuffer &kCache,
                         const metal::MetalBuffer &vCache, const metal::MetalBuffer &topk,
                         const metal::MetalBuffer &partialM, const metal::MetalBuffer &partialL,
                         const metal::MetalBuffer &partialO, const metal::MetalBuffer &pageTable,
                         const metal::MetalBuffer &out, const NemoDsaMqaParams &params);

void addDsaMqaPrefillBf16(metal::CommandGraph &graph, const metal::MetalBuffer &qkv, const metal::MetalBuffer &kCache,
                          const metal::MetalBuffer &vCache, const metal::MetalBuffer &topk,
                          const metal::MetalBuffer &out, const metal::MetalBuffer &pageTable,
                          const NemoDsaMqaParams &params);

void addClampedRelu2(metal::CommandGraph &graph, const metal::MetalBuffer &buf, const NemoClampedRelu2Params &params);

void addLatentRoutesGroup(metal::CommandGraph &graph, const MoeScratch &scratch, const metal::MetalBuffer &bias,
                          const MoeLatentParams &params);

void addBiasedRouteAndGroup(metal::CommandGraph &graph, const MoeScratch &scratch, const metal::MetalBuffer &bias,
                            const metal::MetalBuffer &slotTable, const MoeBiasedRouteParams &routeParams,
                            const MoeGroupParams &groupParams);

void addLatentExperts(metal::CommandGraph &graph, const metal::MetalBuffer &latent, const MoeScratch &scratch,
                      const metal::MetalBuffer &slotTable, const metal::MetalBuffer &expertScales,
                      const ExpertChunks &chunks, const metal::MetalBuffer &routedNorm,
                      const metal::MetalBuffer &normedOut, uint32_t rows, uint32_t tileRows, uint32_t maxTiles,
                      uint32_t latentDim, uint32_t expertFfn, uint32_t experts, uint32_t expertsPerToken,
                      uint32_t upFmt, uint32_t dnFmt, float rmsEps, bool useMmaMoe, bool packed);

void addArgmaxF32(metal::CommandGraph &graph, const metal::MetalBuffer &logits, const metal::MetalBuffer &partials,
                  uint32_t vocab, uint32_t allowMask, uint32_t groups);

void addArgmaxF32(metal::CommandGraph &graph, const metal::MetalBuffer &logits, const metal::MetalBuffer &partials,
                  uint32_t vocab, std::span<const uint32_t> allowMasks, uint32_t groups);

} // namespace resident
} // namespace splash::ops
