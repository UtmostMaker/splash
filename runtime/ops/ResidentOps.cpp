#include "ops/ResidentOps.hpp"

#include "metal/abi/Gguf.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <string>

namespace splash::ops::resident {

void addProxyPack(metal::CommandGraph &graph, const Projection &head, const TextProxyBuffers &b,
                  uint32_t count, bool sequential) {
  const auto &w = head.blocks().segments.front();
  graph.add("text_proxy_pack_rows_q8", {w.plane0, w.meta, b.pairs, b.codes, b.scales, b.ids},
            uint32_t(sequential), {count, 1, 1}, {TEXT_PROXY_BLOCKS, 1, 1});
}

void addProxyProposal(metal::CommandGraph &graph, const Projection &head, const TextProxyBuffers &b,
                      const metal::MetalBuffer &input, const metal::MetalBuffer &tokens,
                      const metal::MetalBuffer &next, const TextProxyParams &params, uint32_t rows) {
  const auto &w = head.blocks().segments.front();
  graph.add("text_proxy_prep_x", {input, b.scratch}, {1, rows, 1}, {TEXT_PROXY_BLOCKS, 1, 1});
  graph.add("text_proxy_score", {b.scratch, b.codes, b.scales, b.ids}, params,
            {TEXT_PROXY_ROWS / 32u, rows, 1}, {128, 1, 1});
  graph.add("text_proxy_select", {b.scratch}, {TEXT_PROXY_LISTS, rows, 1}, {32, 1, 1});
  graph.add("text_proxy_merge", {b.scratch}, 0u, {TEXT_PROXY_MERGED, rows, 1}, {32, 1, 1});
  graph.add("text_proxy_merge", {b.scratch}, 1u, {1, rows, 1}, {32, 1, 1});
  graph.add("text_proxy_rescore_q8", {input, w.plane0, w.meta, b.scratch, b.dist}, params,
            {TEXT_PROXY_TOP, rows, 1}, {TEXT_PROXY_BLOCKS, 1, 1});
  graph.add("text_proxy_sample", {b.dist, tokens, next}, params, {rows, 1, 1}, {32, 1, 1});
}

bool tryAddQ80(metal::CommandGraph &graph, const Linear &linear, const LinearScratch &scratch,
               const metal::MetalBuffer &input, ProjectionOutput first, std::optional<ProjectionOutput> second,
               uint32_t rows, bool packed, float clamp) {
  if (!rows || rows > 4 || (second && clamp)) return false;
  const uint32_t k = first.weights.inputSize, n = first.weights.outputSize;
  const uint32_t planRows = packed && rows > GGUF_COLUMN_ROWS ? 1u : rows;
  const bool columns = planRows <= GGUF_COLUMN_ROWS;
  const uint32_t stored = columns ? rows : GGUF_TABLE16_ROWS;
  if (k < 256 || k % 64 || input.sizeBytes() < uint64_t{stored} * k * 2) return false;
  const auto eligible = [&](ProjectionOutput t) {
    const auto &p = t.weights;
    if (p.blocks().segments.size() != 1 || p.destination != FloatOutput::BFloat16 ||
        p.inputSize != k || p.rotation || p.lora || p.planeInputs() || p.outputSize % GGUF_TILE_COLUMNS ||
        t.output.sizeBytes() < uint64_t{stored} * p.outputSize * 2) return false;
    const auto &s = p.blocks().segments.front();
    return s.layout == QuantizedSegment::Layout::Planes && s.formatId == GGUF_FMT_Q80 &&
           !s.columnOffset && s.inputSize == k && s.outputSize && s.outputSize == p.outputSize;
  };
  if (!eligible(first) || (second && !eligible(*second))) return false;
  const auto plan = linear.plan(first.weights, planRows);
  const auto config = plan.configuration();
  const float inv = clamp ? 1.0f / clamp : 0.0f;
  if (columns) {
    const auto unsplit = [](const LinearPlan &p) {
      return p.passes().empty() && p.configuration().tile == LinearTile::GgufColumn && p.configuration().splits == 1;
    };
    if (!unsplit(plan) || (second && !unsplit(linear.plan(second->weights, planRows)))) return false;
    const auto &a = first.weights.blocks().segments.front();
    const auto &b = second ? second->weights.blocks().segments.front() : a;
    const uint32_t extra = second ? b.outputSize : 0;
    // The two-way walk needs an even number of groups in each of the eight parts.
    const bool paired = rows <= 2 && n <= 3072 && k % (32 * GGUF_COLUMN_SPLITS * 2) == 0;
    const uint32_t tile = 64 / (GGUF_COLUMN_SPLITS * (paired ? 2u : 1u));
    graph.add(std::string(paired ? "q80_columns_pair_r" : "q80_columns_r") + std::to_string(rows),
              {input, a.plane0, a.meta, first.output, b.plane0, b.meta, second ? second->output : first.output},
              GgufQ80Params{k, n, extra, 1, 1, rows, clamp, inv}, {(n + extra) / tile, 1, 1}, {64, 1, 1});
    return true;
  }
  // Keep the register plan's exact K partitions, including a narrow second projection's own split.
  const auto direct = [&](const LinearPlan &p) {
    const auto size = p.scratchSize();
    return p.passes().empty() && p.input() == LinearInput::Table16F && p.storageRows() == stored &&
           size.partials <= scratch.partials.sizeBytes() && size.counters <= scratch.counters.sizeBytes();
  };
  if (!direct(plan)) return false;
  const auto emit = [&](ProjectionOutput t, uint32_t splits, ProjectionOutput u, uint32_t otherSplits) {
    const auto &s = t.weights.blocks().segments.front(), &v = u.weights.blocks().segments.front();
    const uint32_t width = otherSplits ? v.outputSize : 0;
    metal::DispatchSize grid{s.outputSize / GGUF_TILE_COLUMNS, splits, 1};
    if (width) grid = {(s.outputSize / GGUF_TILE_COLUMNS) * splits + (width / GGUF_TILE_COLUMNS) * otherSplits, 1, 1};
    graph.add("q80_direct_sgf", {input, s.plane0, s.meta, t.output, v.plane0, v.meta, u.output,
                                 scratch.partials, scratch.counters},
              GgufQ80Params{k, s.outputSize, width, splits, otherSplits, rows, clamp, inv},
              grid, {GGUF_REGISTER_THREADS, 1, 1});
  };
  if (second) {
    const auto other = linear.plan(second->weights, rows);
    if (!direct(other)) return false;
    // Both partitions must fit at once. Otherwise reuse the scratch sequentially.
    const auto left = plan.scratchSize(), right = other.scratchSize();
    if (left.partials + right.partials <= scratch.partials.sizeBytes() &&
        left.counters + right.counters <= scratch.counters.sizeBytes()) {
      emit(first, config.splits, *second, other.configuration().splits);
    } else {
      emit(first, config.splits, first, 0);
      emit(*second, other.configuration().splits, *second, 0);
    }
  } else {
    emit(first, config.splits, first, 0);
  }
  return true;
}

void addBatchColumns(metal::CommandGraph &graph, const Linear &decode, const metal::MetalBuffer &input,
                     const Projection &proj, const metal::MetalBuffer &output, const LinearScratch &scratch,
                     uint32_t rows) {
  // Match scalar K partitions and accumulation order even for 3..8 rows.
  const auto scalar = decode.plan(proj, 1);
  const auto &segments = proj.blocks().segments;
  if (segments.size() != 1 || scalar.configuration().tile != LinearTile::GgufColumn)
    throw std::logic_error("unexpected resident projection layout");
  const auto &s = segments.front();
  const uint32_t splits = scalar.configuration().splits;
  graph.add(kernelInstance("gguf_column_batch", proj.destination),
            {input, s.plane0, s.plane1Slot(), s.meta, output, scratch.partials, scratch.counters},
            GgufColumnParams{rows, proj.inputSize, proj.outputSize, s.columnOffset, s.formatId, splits},
            {s.outputSize / GGUF_COLUMN_COLUMNS, splits, 1}, {GGUF_COLUMN_THREADS, 1, 1});
  graph.specialize(std::array{s.formatId, s.formatId, s.formatId});
}

void addWideInitReadRms(metal::CommandGraph &graph, const metal::MetalBuffer &embed, const metal::MetalBuffer &streams,
                        const metal::MetalBuffer &readW, const metal::MetalBuffer &normW,
                        const metal::MetalBuffer &normOut, const metal::MetalBuffer &shortcutReadW,
                        const metal::MetalBuffer &shortcutNormW, const metal::MetalBuffer &shortcutOut,
                        const NemoWideReadParams &params) {
  graph.add("nemo_wide_residual_init_read_rms",
            {embed, streams, readW, normW, normOut, shortcutReadW, shortcutNormW, shortcutOut}, params,
            {params.rows, 1, 1}, {256, 1, 1});
}

void addWideWriteReadRms(metal::CommandGraph &graph, const metal::MetalBuffer &streams,
                         const metal::MetalBuffer &update, const metal::MetalBuffer &addBuf,
                         const metal::MetalBuffer &mixW, const metal::MetalBuffer &writeW,
                         const metal::MetalBuffer &readW, const metal::MetalBuffer &normW,
                         const metal::MetalBuffer &normOut, const metal::MetalBuffer &shortcutReadW,
                         const metal::MetalBuffer &shortcutNormW, const metal::MetalBuffer &shortcutOut,
                         const NemoWideReadParams &params) {
  graph.add("nemo_wide_residual_write_read_rms",
            {streams, update, addBuf, mixW, writeW, readW, normW, normOut, shortcutReadW, shortcutNormW, shortcutOut},
            params, {params.rows, 1, 1}, {256, 1, 1});
}

void addWideWrite(metal::CommandGraph &graph, const metal::MetalBuffer &streams, const metal::MetalBuffer &update,
                  const metal::MetalBuffer &mixW, const metal::MetalBuffer &writeW, const NemoWideWriteParams &params) {
  graph.add("nemo_wide_residual_write", {streams, update, mixW, writeW}, params, {params.rows, 1, 1}, {256, 1, 1});
}

void addGdpDecodeFused(metal::CommandGraph &graph, const metal::MetalBuffer &qkvg, const metal::MetalBuffer &ba,
                       const metal::MetalBuffer &convW, const metal::MetalBuffer &aLog, const metal::MetalBuffer &dtB,
                       const metal::MetalBuffer &normW, const metal::MetalBuffer &convState,
                       const metal::MetalBuffer &ssmState, const metal::MetalBuffer &out, const NemoGdpParams &params) {
  graph.add("nemo_gdp_decode_fused", {qkvg, ba, convW, aLog, dtB, normW, convState, ssmState, out}, params,
            {params.heads, 1, 1}, {32, 8, 1});
}

void addGdpVerifyFused(metal::CommandGraph &graph, const metal::MetalBuffer &qkvg, const metal::MetalBuffer &ba,
                       const metal::MetalBuffer &convW, const metal::MetalBuffer &aLog, const metal::MetalBuffer &dtB,
                       const metal::MetalBuffer &normW, const metal::MetalBuffer &convStateIn,
                       const metal::MetalBuffer &ssmStateIn, const metal::MetalBuffer &convSnaps,
                       const metal::MetalBuffer &ssmSnaps, const metal::MetalBuffer &out, const NemoGdpParams &params) {
  graph.add("nemo_gdp_verify_fused",
            {qkvg, ba, convW, aLog, dtB, normW, convStateIn, ssmStateIn, convSnaps, ssmSnaps, out}, params,
            {params.heads, 1, 1}, {32, 8, 1});
}

void addGdpPrefill(metal::CommandGraph &graph, const metal::MetalBuffer &qkvg, const metal::MetalBuffer &ba,
                   const metal::MetalBuffer &convW, const metal::MetalBuffer &aLog, const metal::MetalBuffer &dtB,
                   const metal::MetalBuffer &normW, const metal::MetalBuffer &convState,
                   const metal::MetalBuffer &ssmState, const metal::MetalBuffer &convOut,
                   const metal::MetalBuffer &betaBuf, const metal::MetalBuffer &decayBuf,
                   const metal::MetalBuffer &outF32, const metal::MetalBuffer &outGated, const NemoGdpParams &params) {
  graph.add("nemo_gdp_conv_silu", {qkvg, convW, convState, convOut}, params,
            {(params.conv_channels + 255) / 256, 1, 1}, {256, 1, 1});
  graph.add("nemo_gdp_prep_qk_gb", {convOut, ba, aLog, dtB, betaBuf, decayBuf}, params,
            {params.heads, params.tokens, 1}, {32, 4, 1});
  graph.add("nemo_gdp_scan", {convOut, betaBuf, decayBuf, ssmState, outF32}, params,
            {params.heads, params.val_dim / 16, 1}, {32, 4, 1});
  graph.add("nemo_gdp_gate_norm", {outF32, qkvg, normW, outGated}, params, {params.heads, params.tokens, 1},
            {params.val_dim, 1, 1});
}

void addDsaWriteCache(metal::CommandGraph &graph, const metal::MetalBuffer &qkv, const metal::MetalBuffer &ikRaw,
                      const metal::MetalBuffer &kNormW, const metal::MetalBuffer &kNormB,
                      const metal::MetalBuffer &kCache, const metal::MetalBuffer &kScales,
                      const metal::MetalBuffer &vCache, const metal::MetalBuffer &vScales,
                      const metal::MetalBuffer &ikCache, const metal::MetalBuffer &ikScales,
                      const metal::MetalBuffer &pageTable, const NemoDsaWriteParams &params) {
  graph.add("nemo_dsa_write_cache",
            {qkv, ikRaw, kNormW, kNormB, kCache, kScales, vCache, vScales, ikCache, ikScales, pageTable}, params,
            {params.rows, 1, 1}, {128, 1, 1});
}

void addLayerNorm(metal::CommandGraph &graph, const metal::MetalBuffer &in, const metal::MetalBuffer &weight,
                  const metal::MetalBuffer &bias, const metal::MetalBuffer &out, const NemoNormParams &params) {
  graph.add("nemo_layernorm_bf16", {in, weight, bias, out}, params, {params.rows, 1, 1}, {256, 1, 1});
}

void addRmsNorm(metal::CommandGraph &graph, const metal::MetalBuffer &in, const metal::MetalBuffer &weight,
                const metal::MetalBuffer &out, const NemoNormParams &params) {
  graph.add("nemo_rmsnorm_bf16", {in, weight, out}, params, {params.rows, 1, 1}, {256, 1, 1});
}

void addBf16AddInplace(metal::CommandGraph &graph, const metal::MetalBuffer &dst, const metal::MetalBuffer &src,
                       uint64_t count) {
  graph.add("nemo_bf16_add_inplace", {dst, src}, count, {(count + 1023) / 1024, 1, 1}, {256, 1, 1});
}

void addMtpPairNorm(metal::CommandGraph &graph, const metal::MetalBuffer &emb, const metal::MetalBuffer &hidden,
                    const metal::MetalBuffer &eNorm, const metal::MetalBuffer &hNorm, const metal::MetalBuffer &dst,
                    const NemoNormParams &params) {
  graph.add("nemo_mtp_pair_norm", {emb, hidden, eNorm, hNorm, dst}, params, {2, params.rows, 1}, {256, 1, 1});
}

void addArgmaxFinish(metal::CommandGraph &graph, const metal::MetalBuffer &partials, const metal::MetalBuffer &outToken,
                     const metal::MetalBuffer &nextTokens, const NemoArgmaxFinishParams &params) {
  graph.add("nemo_argmax_finish", {partials, outToken, nextTokens}, params, {1, 1, 1},
            {32, 1, 1});
}

void addPackMtpCache(metal::CommandGraph &graph, const metal::MetalBuffer &srcTokens, const metal::MetalBuffer &readouts,
                     const metal::MetalBuffer &prevReadout, const metal::MetalBuffer &dstTokens,
                     const metal::MetalBuffer &dstHidden, const NemoMtpPackParams &params) {
  graph.add("nemo_pack_mtp_cache", {srcTokens, readouts, prevReadout, dstTokens, dstHidden}, params,
            {params.count, 1, 1}, {256, 1, 1});
}

void addPackDFlashVerifyIds(metal::CommandGraph &graph, const metal::MetalBuffer &treeTokens,
                            const metal::MetalBuffer &treeSizes, const metal::MetalBuffer &meta,
                            const metal::MetalBuffer &targetIds, uint32_t lanes) {
  if (!lanes || lanes > 8u) throw std::invalid_argument("invalid DFlash verify pack lanes");
  graph.add("nemo_pack_dflash_verify_ids", {treeTokens, treeSizes, meta, targetIds}, lanes, {1, 1, 1}, {32, 1, 1});
}

namespace {
constexpr uint32_t kTopkScratchWords = 2180u;

void addDsaIndexerTopkDispatches(metal::CommandGraph &graph, const metal::MetalBuffer &scores,
                                 const metal::MetalBuffer &topkScratch, const metal::MetalBuffer &topk,
                                 const NemoDsaIndexerParams &params) {
  if (params.q_rows <= NEMO_MAX_VERIFY_ROWS) {
    const uint32_t maxN = params.first_pos + params.q_rows;
    const uint32_t groups = std::clamp((maxN + 1023u) / 1024u, 1u, 64u);
    for (uint32_t pass = 0; pass < 3u; ++pass) {
      const NemoDsaTopkPassParams tp{params.first_pos, params.top_k, groups, pass,
                                     params.q_rows, params.score_stride, kTopkScratchWords, params.min_pos, params.row_offset};
      graph.add("nemo_dsa_topk_decode_hist", {scores, topkScratch}, tp, {groups, params.q_rows, 1}, {256, 1, 1});
      graph.add("nemo_dsa_topk_decode_step", {topkScratch}, tp, {1, params.q_rows, 1}, {256, 1, 1});
    }
    const NemoDsaTopkPassParams gp{params.first_pos, params.top_k, groups, 0u,
                                   params.q_rows, params.score_stride, kTopkScratchWords, params.min_pos, params.row_offset};
    graph.add("nemo_dsa_topk_decode_count", {scores, topkScratch}, gp, {groups, params.q_rows, 1}, {256, 1, 1});
    graph.add("nemo_dsa_topk_decode_scatter", {scores, topkScratch, topk}, gp, {groups, params.q_rows, 1}, {256, 1, 1});
  } else {
    graph.add("nemo_dsa_indexer_topk", {scores, topk}, params, {params.q_rows, 1, 1}, {256, 1, 1});
  }
}
}  // namespace

void addDsaIndexerChunk(metal::CommandGraph &graph, const metal::MetalBuffer &iq, const metal::MetalBuffer &ikCache,
                        const metal::MetalBuffer &ikScales, const metal::MetalBuffer &iw,
                        const metal::MetalBuffer &scores, const metal::MetalBuffer &pageTable,
                        const metal::MetalBuffer &topkScratch, const metal::MetalBuffer &topk,
                        const NemoDsaIndexerParams &params) {
  if (params.q_rows > NEMO_MAX_VERIFY_ROWS) {
    graph.add("nemo_dsa_indexer_scores_prefill", {iq, ikCache, ikScales, iw, scores, pageTable}, params,
              {(params.kv_len + 31u) / 32u, (params.q_rows + 15u) / 16u, 1}, {32, 4, 1});
  } else {
    graph.add("nemo_dsa_indexer_scores", {iq, ikCache, ikScales, iw, scores, pageTable}, params,
              {(params.kv_len + 127u) / 128u, params.q_rows, 1}, {32, 4, 1});
  }
  addDsaIndexerTopkDispatches(graph, scores, topkScratch, topk, params);
}

void addDsaIndexerChunkBf16(metal::CommandGraph &graph, const metal::MetalBuffer &iq,
                            const metal::MetalBuffer &ikCache, const metal::MetalBuffer &iw,
                            const metal::MetalBuffer &scores, const metal::MetalBuffer &pageTable,
                            const metal::MetalBuffer &topkScratch, const metal::MetalBuffer &topk,
                            const NemoDsaIndexerParams &params) {
  if (params.q_rows > NEMO_MAX_VERIFY_ROWS) {
    graph.add("nemo_dsa_indexer_scores_prefill_bf16", {iq, ikCache, iw, scores, pageTable}, params,
              {(params.kv_len + 31u) / 32u, (params.q_rows + 15u) / 16u, 1}, {32, 4, 1});
  } else {
    graph.add("nemo_dsa_indexer_scores_bf16", {iq, ikCache, iw, scores, pageTable}, params,
              {(params.kv_len + 127u) / 128u, params.q_rows, 1}, {32, 4, 1});
  }
  addDsaIndexerTopkDispatches(graph, scores, topkScratch, topk, params);
}

void addDsaMqaDecode(metal::CommandGraph &graph, const metal::MetalBuffer &qkv, const metal::MetalBuffer &kCache,
                     const metal::MetalBuffer &kScales, const metal::MetalBuffer &vCache,
                     const metal::MetalBuffer &vScales, const metal::MetalBuffer &topk,
                     const metal::MetalBuffer &partialM, const metal::MetalBuffer &partialL,
                     const metal::MetalBuffer &partialO, const metal::MetalBuffer &pageTable,
                     const metal::MetalBuffer &out, const NemoDsaMqaParams &params) {
  graph.add("nemo_dsa_mqa_decode_split",
            {qkv, kCache, kScales, vCache, vScales, topk, partialM, partialL, partialO, pageTable}, params,
            {params.splits, 1, params.q_rows}, {32, 16, 1});
  graph.add("nemo_dsa_mqa_decode_reduce", {partialM, partialL, partialO, out}, params,
            {params.n_heads, params.q_rows, 1}, {256, 1, 1});
}

void addDsaMqaPrefill(metal::CommandGraph &graph, const metal::MetalBuffer &qkv, const metal::MetalBuffer &kCache,
                      const metal::MetalBuffer &kScales, const metal::MetalBuffer &vCache,
                      const metal::MetalBuffer &vScales, const metal::MetalBuffer &topk, const metal::MetalBuffer &out,
                      const metal::MetalBuffer &pageTable, const NemoDsaMqaParams &params) {
  graph.add("nemo_dsa_mqa_prefill", {qkv, kCache, kScales, vCache, vScales, topk, out, pageTable}, params,
            {1, 1, params.q_rows}, {32, 4, 1});
}

void addDsaWriteCacheBf16(metal::CommandGraph &graph, const metal::MetalBuffer &qkv, const metal::MetalBuffer &ikRaw,
                          const metal::MetalBuffer &kNormW, const metal::MetalBuffer &kNormB,
                          const metal::MetalBuffer &kCache, const metal::MetalBuffer &vCache,
                          const metal::MetalBuffer &ikCache, const metal::MetalBuffer &pageTable,
                          const NemoDsaWriteParams &params) {
  graph.add("nemo_dsa_write_cache_bf16", {qkv, ikRaw, kNormW, kNormB, kCache, vCache, ikCache, pageTable}, params,
            {params.rows, 1, 1}, {128, 1, 1});
}

void addDsaMqaDecodeBf16(metal::CommandGraph &graph, const metal::MetalBuffer &qkv, const metal::MetalBuffer &kCache,
                         const metal::MetalBuffer &vCache, const metal::MetalBuffer &topk,
                         const metal::MetalBuffer &partialM, const metal::MetalBuffer &partialL,
                         const metal::MetalBuffer &partialO, const metal::MetalBuffer &pageTable,
                         const metal::MetalBuffer &out, const NemoDsaMqaParams &params) {
  graph.add("nemo_dsa_mqa_decode_split_bf16",
            {qkv, kCache, vCache, topk, partialM, partialL, partialO, pageTable}, params,
            {params.splits, 1, params.q_rows}, {32, 16, 1});
  graph.add("nemo_dsa_mqa_decode_reduce", {partialM, partialL, partialO, out}, params,
            {params.n_heads, params.q_rows, 1}, {256, 1, 1});
}

void addDsaMqaPrefillBf16(metal::CommandGraph &graph, const metal::MetalBuffer &qkv, const metal::MetalBuffer &kCache,
                          const metal::MetalBuffer &vCache, const metal::MetalBuffer &topk,
                          const metal::MetalBuffer &out, const metal::MetalBuffer &pageTable,
                          const NemoDsaMqaParams &params) {
  graph.add("nemo_dsa_mqa_prefill_bf16", {qkv, kCache, vCache, topk, out, pageTable}, params,
            {1, 1, params.q_rows}, {32, 4, 1});
}

void addClampedRelu2(metal::CommandGraph &graph, const metal::MetalBuffer &buf, const NemoClampedRelu2Params &params) {
  graph.add("nemo_clamped_relu2_bf16", {buf}, params, {(params.count + 1023) / 1024, 1, 1}, {256, 1, 1});
}

void addLatentRoutesGroup(metal::CommandGraph &graph, const MoeScratch &scratch, const metal::MetalBuffer &bias,
                          const MoeLatentParams &params) {
  if (!params.rows || params.rows > 8u) throw std::invalid_argument("invalid latent route rows");
  graph.add("latent_routes_group", {scratch.groupedInput, bias, scratch.selectedExperts, scratch.routingWeights,
                                    scratch.tileDescriptors, scratch.tileCount, scratch.groupedRoutes, scratch.routeRows},
            params, {1, 1, 1}, {256, 1, 1});
}

void addBiasedRouteAndGroup(metal::CommandGraph &graph, const MoeScratch &scratch, const metal::MetalBuffer &bias,
                            const metal::MetalBuffer &slotTable, const MoeBiasedRouteParams &routeParams,
                            const MoeGroupParams &groupParams) {
  graph.add("moe_route_select_f32_e512_sigmoid_biased_s0",
            {scratch.groupedInput, bias, scratch.selectedExperts, scratch.routingWeights}, routeParams,
            {groupParams.rows, 1, 1}, {SPLASH_MOE_WIDE_EXPERT_SLOTS, 1, 1});
  graph.add("moe_group_routes_e512_s0",
            {scratch.selectedExperts, scratch.tileDescriptors, scratch.tileCount, scratch.groupedRoutes,
             scratch.routeRows, slotTable, scratch.expertSlots},
            groupParams, {1, 1, 1}, {SPLASH_MOE_WIDE_EXPERT_SLOTS, 1, 1});
}

void addLatentExperts(metal::CommandGraph &graph, const metal::MetalBuffer &latent, const MoeScratch &scratch,
                      const metal::MetalBuffer &slotTable, const metal::MetalBuffer &expertScales,
                      const ExpertChunks &chunks, const metal::MetalBuffer &routedNorm,
                      const metal::MetalBuffer &normedOut, uint32_t rows, uint32_t tileRows, uint32_t maxTiles,
                      uint32_t latentDim, uint32_t expertFfn, uint32_t experts, uint32_t expertsPerToken,
                      uint32_t upFmt, uint32_t dnFmt, float rmsEps, bool useMmaMoe, bool packed) {
  const uint32_t upCols = expertFfn / GGUF_TILE_COLUMNS;
  const uint32_t dnCols = latentDim / GGUF_TILE_COLUMNS;

  graph.add("moe_gather_rows",
            {latent, scratch.groupedRoutes, scratch.tileDescriptors, scratch.tileCount, scratch.groupedInput},
            MoeGatherParams{latentDim, expertsPerToken}, {maxTiles, latentDim / 256, 1}, {256, 1, 1});

  const std::string prefix = (useMmaMoe ? "moe_expert_gguf_mma_m" : "moe_expert_gguf_m") + std::to_string(tileRows) +
                             (packed && rows > GGUF_COLUMN_ROWS ? "_batch" : "");
  const std::array<uint32_t, 2> upFmts{upFmt, upFmt};
  const std::array<uint32_t, 2> dnFmts{dnFmt, dnFmt};

  graph.add(prefix + "_up_relu2_s0",
            {scratch.groupedInput, scratch.tileDescriptors, scratch.tileCount, slotTable, slotTable, slotTable,
             scratch.expertIntermediate, slotTable, expertScales},
            MoeGgufExpertParams{latentDim, expertFfn, experts, upFmt, upFmt, experts, experts, MOE_TILES_ALL},
            {upCols, maxTiles, 1}, metal::IndirectGrid{scratch.tileCount, offsetof(MoeTileCount, gate_up_grid)},
            {GGUF_STAGED_THREADS, 1, 1});
  graph.specialize(upFmts);
  graph.addresses(chunks.planes());

  graph.add(prefix + "_down_s0",
            {scratch.expertIntermediate, scratch.tileDescriptors, scratch.tileCount, slotTable, slotTable, slotTable,
             scratch.expertOutput, slotTable, expertScales},
            MoeGgufExpertParams{expertFfn, latentDim, experts, dnFmt, dnFmt, experts, experts, MOE_TILES_ALL},
            {dnCols, maxTiles, 1}, metal::IndirectGrid{scratch.tileCount, offsetof(MoeTileCount, down_grid)},
            {GGUF_STAGED_THREADS, 1, 1});
  graph.specialize(dnFmts);
  graph.addresses(chunks.planes());

  graph.add("nemo_moe_combine_rmsnorm",
            {scratch.expertOutput, scratch.routeRows, scratch.routingWeights, routedNorm, normedOut},
            NemoMoeCombineNormParams{rows, latentDim, expertsPerToken, rmsEps}, {rows, 1, 1}, {256, 1, 1});
}

void addArgmaxF32(metal::CommandGraph &graph, const metal::MetalBuffer &logits, const metal::MetalBuffer &partials,
                  uint32_t vocab, std::span<const uint32_t> allowMasks, uint32_t groups) {
  if (allowMasks.empty() || allowMasks.size() > NEMO_MAX_VERIFY_ROWS) {
    throw std::invalid_argument("invalid argmax row count");
  }
  NemoArgmaxParams params{};
  params.vocab = vocab;
  params.rows = static_cast<uint32_t>(allowMasks.size());
  std::copy(allowMasks.begin(), allowMasks.end(), params.allow_masks);
  graph.add("nemo_argmax_f32", {logits, partials}, params, {groups, params.rows, 1}, {256, 1, 1});
}

void addArgmaxF32(metal::CommandGraph &graph, const metal::MetalBuffer &logits, const metal::MetalBuffer &partials,
                  uint32_t vocab, uint32_t allowMask, uint32_t groups) {
  const std::array<uint32_t, 1> masks{allowMask};
  addArgmaxF32(graph, logits, partials, vocab, masks, groups);
}

} // namespace splash::ops::resident
