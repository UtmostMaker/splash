#pragma clang fp reassociate(off)
#include "metal/kernels/common/gguf_column_tile.h"
#include "metal/kernels/common/q80_output.h"

// Keep the column tile's eight K sums inside one simdgroup. Each lane
// computes a whole sum or every other group of 32 in that sum.
template <ushort Rows, uint Ways>
inline void q80_columns(device const bfloat *x, device uchar *w, device uchar *meta, device bfloat *out,
                        uint width, uint base, constant GgufQ80Params &p, uint lane, threadgroup half2 *unused) {
  constexpr uint cols = 32 / (GGUF_COLUMN_SPLITS * Ways);
  const uint local = lane % cols, column = base + local, part = lane / (cols * Ways);
  const uint groups = p.input_size / 32;
  const uint first = part * groups / GGUF_COLUMN_SPLITS, end = (part + 1) * groups / GGUF_COLUMN_SPLITS;
  float sums[Rows] = {};
  if constexpr (Ways == 1) {
    column_dot<FmtQ80, Rows>(x, Rows, p.input_size, w, w, meta, column, first, end, unused, sums);
  } else {
    // Two lanes per part. Add their dots in K order before the next pair.
    for (uint i = 0; i < groups / (2 * GGUF_COLUMN_SPLITS); ++i) {
      const uint g = first + 2 * i + (lane / cols) % 2;
      float one[Rows];
      column_dot<FmtQ80, Rows>(x, Rows, p.input_size, w, w, meta, column, g, g + 1, unused, one);
#pragma unroll
      for (ushort r = 0; r < Rows; ++r) {
        const ushort src = ushort(part * 2 * cols + local);
        sums[r] += simd_shuffle(one[r], src);
        sums[r] += simd_shuffle(one[r], ushort(src + cols));
      }
    }
  }
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) {
    float total = 0;
#pragma unroll
    for (uint i = 0; i < GGUF_COLUMN_SPLITS; ++i)
      total += simd_shuffle(sums[r], ushort(i * Ways * cols + local));
    if (lane < cols) out[r * width + column] = q80_output(bfloat(total), p.scale, p.inv_scale);
  }
}

// Put the narrow projection first so its last tile cannot delay the mixer.
#define Q80_COLUMNS(Name, Rows, Ways)                                                                         \
  kernel void Name(device const bfloat *x [[buffer(0)]], device uchar *w0 [[buffer(1)]],                       \
                   device uchar *m0 [[buffer(2)]], device bfloat *out0 [[buffer(3)]],                          \
                   device uchar *w1 [[buffer(4)]], device uchar *m1 [[buffer(5)]],                             \
                   device bfloat *out1 [[buffer(6)]], constant GgufQ80Params &p [[buffer(7)]],                \
                   uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],   \
                   uint lane [[thread_index_in_simdgroup]]) {                                                 \
    threadgroup half2 unused[1];                                                                             \
    const uint base = (group * 2 + sg) * (32 / (GGUF_COLUMN_SPLITS * Ways));                                  \
    const bool second = base < p.second_columns;                                                             \
    q80_columns<Rows, Ways>(x, second ? w1 : w0, second ? m1 : m0, second ? out1 : out0,                      \
                            second ? p.second_columns : p.columns, second ? base : base - p.second_columns,   \
                            p, lane, unused);                                                                \
  }

Q80_COLUMNS(q80_columns_r1, 1, 1)
Q80_COLUMNS(q80_columns_r2, 2, 1)
Q80_COLUMNS(q80_columns_r3, 3, 1)
Q80_COLUMNS(q80_columns_r4, 4, 1)
Q80_COLUMNS(q80_columns_pair_r1, 1, 2)
Q80_COLUMNS(q80_columns_pair_r2, 2, 2)
#undef Q80_COLUMNS
