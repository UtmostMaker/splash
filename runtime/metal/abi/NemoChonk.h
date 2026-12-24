#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  uint32_t rows;
  uint32_t hidden;
} NemoWideInitParams;

typedef struct {
  uint32_t rows;
  uint32_t hidden;
  float eps;
  uint32_t has_shortcut;
  uint32_t has_add;
} NemoWideReadParams;

typedef struct {
  float val;
  uint32_t idx;
} NemoArgmaxPartial;

#define NEMO_MAX_VERIFY_ROWS 8u
#define NEMO_ALLOW_ALL 1u
#define NEMO_ALLOW_END 2u
#define NEMO_ALLOW_END_THINK 4u
#define NEMO_ALLOW_CALL 8u
#define NEMO_ALLOW_ARGS 16u

#define TEXT_PROXY_BASE_ROWS 32768u
#define TEXT_PROXY_CTX_ROWS 512u
#define TEXT_PROXY_ROWS (TEXT_PROXY_BASE_ROWS + TEXT_PROXY_CTX_ROWS)
#define TEXT_PROXY_WIDTH 3072u
#define TEXT_PROXY_BLOCKS (TEXT_PROXY_WIDTH / 32u)
#define TEXT_PROXY_GPS (TEXT_PROXY_BLOCKS / 2u)
#define TEXT_PROXY_TOP 64u
#define TEXT_PROXY_LISTS (TEXT_PROXY_ROWS / 256u)
#define TEXT_PROXY_MERGED ((TEXT_PROXY_LISTS + 31u) / 32u)

typedef struct {
  uint32_t lane;
  uint32_t active;
  uint32_t allow_mask;
  uint32_t dst;
  uint32_t slot;
  float temperature;
  float uniform_draw;
} TextProxyRow;

typedef struct {
  TextProxyRow row[2];
} TextProxyParams;

typedef struct {
  uint32_t token;
  uint32_t count;
  uint32_t ids[TEXT_PROXY_TOP];
  float probs[TEXT_PROXY_TOP];
  float logits[TEXT_PROXY_TOP];
} TextProxySampleDist;

typedef struct {
  float score;
  uint32_t token;
} TextProxyCandidate;

typedef struct {
  uint16_t x[TEXT_PROXY_WIDTH];
  float bias[TEXT_PROXY_BLOCKS];
  TextProxyCandidate scores[TEXT_PROXY_ROWS];
  TextProxyCandidate lists[TEXT_PROXY_LISTS * TEXT_PROXY_TOP];
  TextProxyCandidate merged[TEXT_PROXY_MERGED * TEXT_PROXY_TOP];
  TextProxyCandidate top[TEXT_PROXY_TOP];
} TextProxyScratch;

typedef struct {
  uint32_t vocab;
  uint32_t rows;
  uint32_t allow_masks[NEMO_MAX_VERIFY_ROWS];
} NemoArgmaxParams;

typedef struct {
  uint32_t vocab;
  uint32_t row;
  uint32_t groups;
  uint32_t dst_row_offset;
} NemoArgmaxFinishParams;

typedef struct {
  uint32_t count;
  uint32_t skip;
  uint32_t width;
  uint32_t src_row_offset;
  uint32_t dst_row_offset;
} NemoMtpPackParams;

typedef struct {
  uint32_t rows;
  uint32_t hidden_size;
  uint32_t routes_per_row;
  float eps;
} NemoMoeCombineNormParams;

typedef struct {
  uint32_t rows;
  uint32_t hidden;
} NemoWideWriteParams;

typedef struct {
  uint64_t count;
  float scale;
  float inv_scale;
} NemoClampedRelu2Params;

typedef struct {
  uint32_t rows;
  uint32_t width;
  float eps;
} NemoNormParams;

typedef struct {
  uint32_t tokens;
  uint32_t heads;
  uint32_t key_dim;
  uint32_t val_dim;
  uint32_t householder;
  uint32_t conv_k;
  uint32_t conv_channels;
  uint32_t qkvg_stride;
  uint32_t ba_stride;
  float rms_eps;
  uint32_t row_offset;
} NemoGdpParams;

typedef struct {
  uint32_t rows;
  uint32_t first_pos;
  uint32_t qkv_stride;
  uint32_t head_dim;
  uint32_t idx_dim;
  float k_norm_eps;
  uint32_t row_offset;
} NemoDsaWriteParams;

typedef struct {
  uint32_t q_rows;
  uint32_t first_pos;
  uint32_t kv_len;
  uint32_t top_k;
  uint32_t idx_heads;
  uint32_t idx_dim;
  uint32_t score_stride;
  uint32_t iw_stride;
  float weight_scale;
  uint32_t min_pos;
  uint32_t row_offset;
} NemoDsaIndexerParams;

typedef struct {
  uint32_t first_pos;
  uint32_t top_k;
  uint32_t groups;
  uint32_t pass;
  uint32_t q_rows;
  uint32_t score_stride;
  uint32_t scratch_stride;
  uint32_t min_pos;
  uint32_t row_offset;
} NemoDsaTopkPassParams;

typedef struct {
  uint32_t q_rows;
  uint32_t first_pos;
  uint32_t kv_len;
  uint32_t top_k;
  uint32_t n_heads;
  uint32_t head_dim;
  uint32_t q_stride;
  uint32_t splits;
  float attn_scale;
  uint32_t min_pos;
  uint32_t row_offset;
} NemoDsaMqaParams;

#ifdef __cplusplus
}
#endif
