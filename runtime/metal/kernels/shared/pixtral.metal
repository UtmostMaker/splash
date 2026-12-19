#include "metal/abi/Vision.h"

#include <metal_stdlib>
using namespace metal;

struct PixtralProjParams {
  uint inputs;
  uint outputs;
  uint rows;
};

struct PixtralCopyParams {
  uint start;
  uint width;
  uint count;
};

// Flatten one RGB patch in convolution order (channel, y, x).
kernel void pixtral_patches(device const uchar *pixels [[buffer(0)]],
                            device bfloat *patches [[buffer(1)]],
                            constant VisionGridParams &grid [[buffer(2)]],
                            uint i [[thread_position_in_grid]]) {
  constexpr float mean[] = {0.48145466f, 0.4578275f, 0.40821073f};
  constexpr float deviation[] = {0.26862954f, 0.26130258f, 0.27577711f};
  const uint patch = i / 588u;
  const uint channel = (i / 196u) % 3u;
  const uint y = (patch / grid.grid_width) * 14u + (i / 14u) % 14u;
  const uint x = (patch % grid.grid_width) * 14u + i % 14u;
  const float value = float(pixels[(y * grid.grid_width * 14u + x) * 3u + channel]) / 255.0f;
  patches[i] = bfloat((value - mean[channel]) / deviation[channel]);
}

// Generic BF16 matrix multiply y[rows, outputs] = x[rows, inputs] @ weight[outputs, inputs]^T
// (used for unaligned Pixtral patch convolution width 588 = 147 * 4).
kernel void pixtral_patch_proj(device const bfloat *x [[buffer(0)]],
                               device const bfloat *weight [[buffer(1)]],
                               device bfloat *y [[buffer(2)]],
                               constant PixtralProjParams &p [[buffer(3)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint column = group.x * 8u + sg;
  const uint row0 = group.y * 8u;
  if (column >= p.outputs || row0 >= p.rows) return;
  const uint live = min(8u, p.rows - row0);
  const uint quads = p.inputs / 4u;
  device const bfloat4 *w4 = reinterpret_cast<device const bfloat4 *>(weight + ulong(column) * p.inputs);
  device const bfloat4 *xb4 = reinterpret_cast<device const bfloat4 *>(x + ulong(row0) * p.inputs);

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (uint j = lane; j < quads; j += 32u) {
    const float4 wv = float4(w4[j]);
    for (uint r = 0u; r < live; ++r) {
      acc[r] += dot(float4(xb4[ulong(r) * quads + j]), wv);
    }
  }
  for (uint r = 0u; r < live; ++r) {
    const float total = simd_sum(acc[r]);
    if (lane == 0u) {
      y[ulong(row0 + r) * p.outputs + column] = bfloat(total);
    }
  }
}

kernel void pixtral_norm(device const bfloat *x [[buffer(0)]],
                         device const bfloat *weight [[buffer(1)]],
                         device bfloat *out [[buffer(2)]],
                         uint row [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partial[8];
  float sum = 0.0f;
  for (uint c = tid; c < 2048u; c += 256u) {
    const float v = float(x[ulong(row) * 2048u + c]);
    sum += v * v;
  }
  const float local = simd_sum(sum);
  if (lane == 0u) partial[sg] = local;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float total = 0.0f;
    for (uint j = 0u; j < 8u; ++j) total += partial[j];
    partial[0] = rsqrt(total / 2048.0f + 1e-5f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float scale = partial[0];
  for (uint c = tid; c < 2048u; c += 256u) {
    const ulong i = ulong(row) * 2048u + c;
    out[i] = bfloat(float(x[i]) * scale * float(weight[c]));
  }
}

inline bfloat2 pixtral_rotate(bfloat2 x, float cosine, float sine) {
  return bfloat2(float2(float(x.x) * cosine - float(x.y) * sine,
                        float(x.y) * cosine + float(x.x) * sine));
}

// The two axes take alternating frequencies, rows in the first half of a head.
kernel void pixtral_rope(device bfloat2 *q [[buffer(0)]],
                         device bfloat2 *k [[buffer(1)]],
                         constant VisionGridParams &grid [[buffer(2)]],
                         uint i [[thread_position_in_grid]]) {
  const uint token = i / 1024u;
  const uint pair = i % 64u;
  const uint pos = (pair < 32u) ? (token / grid.grid_width) : (token % grid.grid_width);
  const float angle = float(pos) * pow(10000.0f, -float(2u * (pair % 32u) + pair / 32u) / 64.0f);
  const float cosine = cos(angle);
  const float sine = sin(angle);
  q[i] = pixtral_rotate(q[i], cosine, sine);
  k[i] = pixtral_rotate(k[i], cosine, sine);
}

kernel void pixtral_swiglu(device bfloat *gate [[buffer(0)]],
                           device const bfloat *up [[buffer(1)]],
                           uint i [[thread_position_in_grid]]) {
  const float x = float(gate[i]);
  gate[i] = bfloat(float(up[i]) * x / (1.0f + exp(-x)));
}

// Four adjacent patches per channel, then the next channel.
kernel void pixtral_merge(device const bfloat *x [[buffer(0)]],
                          device bfloat *out [[buffer(1)]],
                          constant VisionGridParams &grid [[buffer(2)]],
                          uint i [[thread_position_in_grid]]) {
  const uint patch = i / 2048u;
  const uint y = patch / grid.grid_width;
  const uint x0 = patch % grid.grid_width;
  const uint token = (y / 2u) * (grid.grid_width / 2u) + x0 / 2u;
  out[ulong(token) * 8192u + (i % 2048u) * 4u + (y % 2u) * 2u + (x0 % 2u)] = x[i];
}

kernel void pixtral_add_inplace(device bfloat *dst [[buffer(0)]],
                                device const bfloat *src [[buffer(1)]],
                                constant uint &count [[buffer(2)]],
                                uint i [[thread_position_in_grid]]) {
  if (i < count) {
    dst[i] = bfloat(float(dst[i]) + float(src[i]));
  }
}

kernel void pixtral_copy_rows(device const bfloat *src [[buffer(0)]],
                              device bfloat *dst [[buffer(1)]],
                              constant PixtralCopyParams &p [[buffer(2)]],
                              uint i [[thread_position_in_grid]]) {
  const uint total = p.count * p.width;
  if (i < total) {
    dst[ulong(p.start) * p.width + i] = src[i];
  }
}
