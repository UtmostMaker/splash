#pragma clang fp reassociate(off)
#include "metal/kernels/common/gguf_column_tile.h"
#include "metal/kernels/common/token_allowed.h"

using namespace metal;

inline void text_proxy_quantize_block(thread const float (&w)[32], thread uint &out_lo, thread uint &out_hi,
                                      thread half &out_scale) {
  float max_abs = 0.0f;
  float w_norm2 = 0.0f;
  for (uint k = 0; k < 32u; ++k) {
    const float v = w[k];
    max_abs = max(max_abs, fabs(v));
    w_norm2 += v * v;
  }
  uint best_lo = 0u, best_hi = 0u;
  float best_obj = -1.0f;
  float best_nc2 = 1.0f;
  float best_dot = 0.0f;
  if (max_abs > 1e-8f && isfinite(w_norm2) && w_norm2 > 0.0f) {
    constexpr float fracs[6] = {0.48f, 0.54f, 0.60f, 0.66f, 0.72f, 0.78f};
    for (uint s = 0; s < 6u; ++s) {
      const float step = max_abs * fracs[s];
      float d = 0.0f, nc2 = 0.0f;
      uint lo = 0u, hi = 0u;
      for (uint k = 0; k < 32u; ++k) {
        const float v = w[k];
        const uint q = (v < -step) ? 0u : ((v < 0.0f) ? 1u : ((v < step) ? 2u : 3u));
        const float c = float(q) - 1.5f;
        d += v * c;
        nc2 += c * c;
        if (k < 16u) lo |= (q << (2u * k));
        else hi |= (q << (2u * (k - 16u)));
      }
      const float obj = (d > 0.0f) ? (d * d / nc2) : -1.0f;
      if (obj > best_obj) {
        best_obj = obj;
        best_nc2 = nc2;
        best_dot = d;
        best_lo = lo;
        best_hi = hi;
      }
    }
  }
  out_lo = best_lo;
  out_hi = best_hi;
  out_scale = (best_dot > 0.0f && best_nc2 > 0.0f) ? half(sqrt(w_norm2 / best_nc2)) : half(0.0f);
}

inline void text_proxy_pack_store(uint dst_row, uint src_tok, uint lo, uint hi, half sc,
                                  threadgroup uint (&tg_lo)[TEXT_PROXY_BLOCKS],
                                  threadgroup uint (&tg_hi)[TEXT_PROXY_BLOCKS],
                                  threadgroup half (&tg_sc)[TEXT_PROXY_BLOCKS],
                                  device uint4 *proxy_codes, device half2 *proxy_scales, device uint *dv2v,
                                  uint tid) {
  tg_lo[tid] = lo;
  tg_hi[tid] = hi;
  tg_sc[tid] = sc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < TEXT_PROXY_GPS) {
    const uint tile = dst_row >> 5;
    const uint lane_in_tile = dst_row & 31u;
    const ulong out_idx = (ulong(tile) * TEXT_PROXY_GPS + tid) * 32u + lane_in_tile;
    proxy_codes[out_idx] = uint4(tg_lo[2u * tid], tg_hi[2u * tid], tg_lo[2u * tid + 1u], tg_hi[2u * tid + 1u]);
    proxy_scales[out_idx] = half2(tg_sc[2u * tid], tg_sc[2u * tid + 1u]);
  }
  if (!tid) dv2v[dst_row] = src_tok;
}

kernel void text_proxy_pack_rows_q8(device const uchar *codes [[buffer(0)]],
                                    device const half *scales [[buffer(1)]],
                                    device const uint2 *pairs [[buffer(2)]],
                                    device uint4 *proxy_codes [[buffer(3)]],
                                    device half2 *proxy_scales [[buffer(4)]],
                                    device uint *dv2v [[buffer(5)]],
                                    constant uint &sequential [[buffer(6)]],
                                    uint g [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint tg_lo[TEXT_PROXY_BLOCKS];
  threadgroup uint tg_hi[TEXT_PROXY_BLOCKS];
  threadgroup half tg_sc[TEXT_PROXY_BLOCKS];
  const uint dst_row = sequential ? g : pairs[g].x;
  const uint src_tok = sequential ? g : pairs[g].y;
  // Both planes are [tile, block, row in tile].
  const ulong at = quant_tile_index(src_tok, tid, TEXT_PROXY_BLOCKS);
  const float sc = float(scales[at]);
  device const char *c_ptr = reinterpret_cast<device const char *>(codes + at * 32u);
  float w[32];
  for (uint k = 0; k < 32u; ++k) w[k] = float(c_ptr[quant_slot(k)]) * sc;
  uint lo = 0u, hi = 0u;
  half qsc = half(0.0f);
  text_proxy_quantize_block(w, lo, hi, qsc);
  text_proxy_pack_store(dst_row, src_tok, lo, hi, qsc, tg_lo, tg_hi, tg_sc, proxy_codes, proxy_scales, dv2v, tid);
}

kernel void text_proxy_prep_x(device const bfloat *x [[buffer(0)]],
                              device TextProxyScratch *scratch [[buffer(1)]],
                              uint2 g [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kSgs = TEXT_PROXY_BLOCKS / 32u;
  threadgroup float sg_max[kSgs];
  const uint row = g.y;
  device const uint4 *xq = reinterpret_cast<device const uint4 *>(x + ulong(row) * TEXT_PROXY_WIDTH + ulong(tid) * 32u);
  float vals[32];
  float bmax = 0.0f;
  float bsum = 0.0f;
  for (uint q = 0; q < 4u; ++q) {
    const uint4 xv = xq[q];
    const float4 a = float4(as_type<bfloat4>(xv.xy));
    const float4 c = float4(as_type<bfloat4>(xv.zw));
    vals[q * 8u + 0u] = a.x; vals[q * 8u + 1u] = a.y; vals[q * 8u + 2u] = a.z; vals[q * 8u + 3u] = a.w;
    vals[q * 8u + 4u] = c.x; vals[q * 8u + 5u] = c.y; vals[q * 8u + 6u] = c.z; vals[q * 8u + 7u] = c.w;
    bmax = max(bmax, max(max(fabs(a.x), fabs(a.y)), max(fabs(a.z), fabs(a.w))));
    bmax = max(bmax, max(max(fabs(c.x), fabs(c.y)), max(fabs(c.z), fabs(c.w))));
    bsum += (a.x + a.y + a.z + a.w) + (c.x + c.y + c.z + c.w);
  }
  const float sm = simd_max(bmax);
  if (!lane) sg_max[sg] = sm;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float row_max = 0.0f;
  for (uint s = 0; s < kSgs; ++s) row_max = max(row_max, sg_max[s]);
  const float inv = (row_max > 0.0f && isfinite(row_max)) ? (1.0f / row_max) : 1.0f;
  device half4 *xh = reinterpret_cast<device half4 *>(scratch[row].x) + ulong(tid) * 8u;
  for (uint q = 0; q < 8u; ++q) {
    xh[q] = half4(vals[q * 4u + 0u] * inv, vals[q * 4u + 1u] * inv, vals[q * 4u + 2u] * inv, vals[q * 4u + 3u] * inv);
  }
  scratch[row].bias[tid] = -1.5f * bsum * inv;
}

inline float text_proxy_dot16(uint word, device const half4 *xh) {
  const half4 w0 = half4(word & 3u, (word >> 2) & 3u, (word >> 4) & 3u, (word >> 6) & 3u);
  const half4 w1 = half4((word >> 8) & 3u, (word >> 10) & 3u, (word >> 12) & 3u, (word >> 14) & 3u);
  const half4 w2 = half4((word >> 16) & 3u, (word >> 18) & 3u, (word >> 20) & 3u, (word >> 22) & 3u);
  const half4 w3 = half4((word >> 24) & 3u, (word >> 26) & 3u, (word >> 28) & 3u, (word >> 30) & 3u);
  half4 s = w0 * xh[0];
  s = fma(w1, xh[1], s);
  s = fma(w2, xh[2], s);
  s = fma(w3, xh[3], s);
  return float(s.x + s.y) + float(s.z + s.w);
}

kernel void text_proxy_score(device TextProxyScratch *scratch [[buffer(0)]],
                             device const uint4 *codes [[buffer(1)]], device const half2 *scales [[buffer(2)]],
                             device const uint *ids [[buffer(3)]], constant TextProxyParams &p [[buffer(4)]],
                             uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float parts[4][32];
  device TextProxyScratch &s = scratch[g.y];
  const TextProxyRow rp = p.row[g.y];
  const uint row = g.x * 32u + lane;
  const uint physical = row < TEXT_PROXY_BASE_ROWS ? row : row + rp.lane * TEXT_PROXY_CTX_ROWS;
  float acc = 0.0f;
  if (row < rp.active) {
    for (uint gp = sg; gp < TEXT_PROXY_GPS; gp += 4u) {
      const uint idx = ((physical / 32u) * TEXT_PROXY_GPS + gp) * 32u + lane;
      const uint4 q = codes[idx];
      const half2 sc = scales[idx];
      device const half4 *x = reinterpret_cast<device const half4 *>(s.x) + gp * 16u;
      const float a = text_proxy_dot16(q.x, x) + text_proxy_dot16(q.y, x + 4) + s.bias[gp * 2u];
      const float b = text_proxy_dot16(q.z, x + 8) + text_proxy_dot16(q.w, x + 12) + s.bias[gp * 2u + 1u];
      acc = fma(float(sc.x), a, fma(float(sc.y), b, acc));
    }
  }
  parts[sg][lane] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!sg) {
    const float v = (parts[0][lane] + parts[1][lane]) + (parts[2][lane] + parts[3][lane]);
    const uint tok = row < rp.active ? ids[physical] : ~0u;
    const bool ok = tok != ~0u && nemo_token_allowed(tok, rp.allow_mask) && isfinite(v);
    s.scores[row] = TextProxyCandidate{ok ? v : -INFINITY, ok ? tok : ~0u};
  }
}

// Keep the global top 64 even when they cluster in a single tile.
kernel void text_proxy_select(device TextProxyScratch *scratch [[buffer(0)]],
                              uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  device TextProxyScratch &s = scratch[g.y];
  TextProxyCandidate items[8];
  // Keep eight sorted scores in registers and advance only the winning lane.
#pragma unroll
  for (uint i = 0; i < 8; ++i) {
    items[i] = s.scores[g.x * 256u + i * 32u + lane];
#pragma unroll
    for (uint j = i; j > 0; --j) {
      const auto a = items[j - 1], b = items[j];
      if (b.score > a.score || (b.score == a.score && b.token < a.token)) {
        items[j - 1] = b;
        items[j] = a;
      }
    }
  }
  for (uint k = 0; k < TEXT_PROXY_TOP; ++k) {
    const float v = simd_max(items[0].score);
    const uint id = simd_min(items[0].score == v ? items[0].token : ~0u);
    if (!lane) s.lists[g.x * TEXT_PROXY_TOP + k] = TextProxyCandidate{v, id};
    if (items[0].token == id) {
#pragma unroll
      for (uint i = 1; i < 8; ++i) items[i - 1] = items[i];
      items[7] = TextProxyCandidate{-INFINITY, ~0u};
    }
  }
}

kernel void text_proxy_merge(device TextProxyScratch *scratch [[buffer(0)]], constant uint &last [[buffer(1)]],
                             uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  device TextProxyScratch &s = scratch[g.y];
  const uint list = g.x * 32u + lane;
  const uint count = last ? TEXT_PROXY_MERGED : TEXT_PROXY_LISTS;
  device const TextProxyCandidate *src = last ? s.merged : s.lists;
  device TextProxyCandidate *dst = last ? s.top : s.merged;
  uint at = list * TEXT_PROXY_TOP;
  TextProxyCandidate item = {-INFINITY, ~0u};
  if (list < count) item = src[at];
  for (uint k = 0; k < TEXT_PROXY_TOP; ++k) {
    const float v = simd_max(item.score);
    const uint id = simd_min(item.score == v ? item.token : ~0u);
    if (!lane) dst[g.x * TEXT_PROXY_TOP + k] = TextProxyCandidate{v, id};
    if (id != ~0u && item.token == id && k + 1u < TEXT_PROXY_TOP) item = src[++at];
  }
}

// Match the unsplit column tile's half dequantization and eight ordered sums.
kernel void text_proxy_rescore_q8(device const bfloat *x [[buffer(0)]], device uchar *codes [[buffer(1)]],
                                  device uchar *meta [[buffer(2)]], device const TextProxyScratch *scratch [[buffer(3)]],
                                  device TextProxySampleDist *dist [[buffer(4)]], constant TextProxyParams &p [[buffer(5)]],
                                  uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float parts[TEXT_PROXY_BLOCKS];
  threadgroup float sums[GGUF_COLUMN_SPLITS];
  threadgroup half2 unused[1];
  const uint tok = scratch[g.y].top[g.x].token;
  if (tok == ~0u) {
    if (!tid) {
      device TextProxySampleDist &d = dist[p.row[g.y].slot];
      d.ids[g.x] = tok;
      d.logits[g.x] = -INFINITY;
    }
    return;
  }
  float one[1];
  column_dot<FmtQ80, 1>(x + g.y * TEXT_PROXY_WIDTH, 1, TEXT_PROXY_WIDTH, codes, codes, meta,
                        tok, tid, tid + 1, unused, one);
  parts[tid] = one[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < GGUF_COLUMN_SPLITS) {
    constexpr uint span = TEXT_PROXY_BLOCKS / GGUF_COLUMN_SPLITS;
    float sum = 0;
    for (uint j = 0; j < span; ++j) sum += parts[tid * span + j];
    sums[tid] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!tid) {
    float total = 0;
    for (uint i = 0; i < GGUF_COLUMN_SPLITS; ++i) total += sums[i];
    device TextProxySampleDist &d = dist[p.row[g.y].slot];
    d.ids[g.x] = tok;
    d.logits[g.x] = total;
  }
}

kernel void text_proxy_sample(device TextProxySampleDist *dist [[buffer(0)]], device uint *tokens [[buffer(1)]],
                              device uint *next [[buffer(2)]], constant TextProxyParams &p [[buffer(3)]],
                              uint r [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const TextProxyRow rp = p.row[r];
  device TextProxySampleDist &d = dist[rp.slot];
  const float a = d.logits[lane], b = d.logits[lane + 32];
  if (!simd_all(isfinite(a) && isfinite(b))) {
    if (!lane) {
      d.count = 0;
      d.token = 1000u;
      tokens[rp.dst] = 1000u;
      next[r] = 1000u;
    }
    return;
  }
  const float peak = simd_max(max(a, b));
  uint chosen = simd_min(min(a == peak ? d.ids[lane] : ~0u, b == peak ? d.ids[lane + 32] : ~0u));
  threadgroup float probs[TEXT_PROXY_TOP];
  for (uint i = lane; i < TEXT_PROXY_TOP; i += 32) {
    const float delta = d.logits[i] - peak;
    probs[i] = rp.temperature > 0 ? (delta == 0 ? 1.0f : exp(delta / rp.temperature)) : float(d.ids[i] == chosen);
  }
  const float total = simd_sum(probs[lane] + probs[lane + 32]);
  for (uint i = lane; i < TEXT_PROXY_TOP; i += 32) {
    probs[i] /= total;
    d.probs[i] = probs[i];
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  if (lane) return;
  if (rp.temperature > 0) {
    float cdf = 0;
    for (uint i = 0; i < TEXT_PROXY_TOP; ++i) {
      if (probs[i] > 0) chosen = d.ids[i];
      cdf += probs[i];
      if (rp.uniform_draw < cdf) break;
    }
  }
  d.count = TEXT_PROXY_TOP;
  d.token = chosen;
  tokens[rp.dst] = chosen;
  next[r] = chosen;
}
