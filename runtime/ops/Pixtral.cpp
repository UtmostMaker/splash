#include "ops/Pixtral.hpp"

#include "metal/abi/Vision.h"
#include "ops/BufferExtent.hpp"
#include "ops/DenseAttention.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace splash::ops {

using metal::CommandGraph;
using metal::MetalBuffer;

namespace {
struct PixtralProjParams {
  uint32_t inputs;
  uint32_t outputs;
  uint32_t rows;
};

struct PixtralCopyParams {
  uint32_t start;
  uint32_t width;
  uint32_t count;
};
} // namespace

Pixtral::Pixtral(metal::MetalBackend &backend, PixtralWeights weights, uint32_t maximumPatches)
    : linear_(backend.capabilities()),
      attention_(backend.capabilities()),
      weights_(std::move(weights)),
      patches_(std::min(maximumPatches, maxSide * maxSide)) {
  if (patches_ < 4) throw std::invalid_argument("Pixtral requires a complete 2x2 grid");
  const auto buffer = [&](uint64_t values) {
    auto b = backend.allocateBuffer(values * 2, metal::BufferStorage::Shared, "Pixtral scratch");
    bytes_ += b.allocatedBytes();
    return b;
  };
  const uint64_t padded = std::max(DenseAttention::paddedKeys(patches_), attention_.paddedQueries(patches_));
  zeros_ = buffer(intermediate);
  std::fill_n(static_cast<uint16_t *>(zeros_.contents()), intermediate, 0);
  residual_ = buffer(padded * hidden);
  norm_ = buffer(padded * hidden);
  q_ = buffer(padded * hidden);
  k_ = buffer(padded * hidden);
  v_ = buffer(padded * hidden);
  gate_ = buffer(padded * intermediate);
  up_ = buffer(padded * intermediate);
}

void Pixtral::encode(CommandGraph &graph, ImageGrid grid, const MetalBuffer &pixels,
                     const MetalBuffer &embeddings) const {
  if (!grid.valid() || grid.height > maxSide || grid.width > maxSide || grid.patches() > patches_) {
    throw std::invalid_argument("image exceeds Pixtral grid");
  }
  const auto rows = static_cast<uint32_t>(grid.patches());
  const uint32_t merged = grid.mergedTokens();
  const VisionGridParams size{grid.height, grid.width};
  const auto &w = weights_;
  requireBytes(pixels, grid.pixelBytes(patch), "Pixtral pixels");
  requireBytes(embeddings, uint64_t{merged} * output * 2, "Pixtral embeddings");
  requireBytes(w.patches, uint64_t{hidden} * 588u * 2, "Pixtral convolution");

  auto norm = [&](const MetalBuffer &input, const MetalBuffer &scale, const MetalBuffer &out) {
    requireBytes(scale, uint64_t{hidden} * 2, "Pixtral RMS scale");
    graph.add("pixtral_norm", {input, scale, out}, {rows, 1, 1});
  };
  auto project = [&](const MetalBuffer &x, const MetalBuffer &weight, const MetalBuffer &out, uint32_t inputs,
                     uint32_t outputs, uint32_t count, DenseEpilogue epilogue = DenseEpilogue::None) {
    const DenseWeights matrix{weight, zeros_};
    DenseLinear::requireWeights(matrix, outputs, inputs, "Pixtral projection");
    linear_.add(graph, matrix, outputs, inputs, x, out, count, epilogue);
  };
  const uint32_t residCount = rows * hidden;
  auto add = [&] {
    graph.add("pixtral_add_inplace", {residual_, q_}, residCount, {(residCount + 255u) / 256u, 1, 1});
  };

  graph.add("pixtral_patches", {pixels, gate_}, size, {rows * 3u, 1, 1}, {196, 1, 1});
  graph.add("pixtral_patch_proj", {gate_, w.patches, norm_}, PixtralProjParams{588u, hidden, rows},
            {hidden / 8u, (rows + 7u) / 8u, 1});
  norm(norm_, w.inputNorm, residual_);

  const auto heads = [](const MetalBuffer &b) { return HeadTensor{b, 128, hidden}; };
  const DenseAttentionTensors attention{heads(q_), heads(k_), heads(v_), heads(norm_)};
  for (const auto &block : w.blocks) {
    norm(residual_, block.attentionNorm, norm_);
    project(norm_, block.q, q_, hidden, hidden, rows);
    project(norm_, block.k, k_, hidden, hidden, rows);
    project(norm_, block.v, v_, hidden, hidden, rows);
    graph.add("pixtral_rope", {q_, k_}, size, {rows * hidden / 512u, 1, 1});
    attention_.add(graph, attention, 16, 128, rows, 1.0F / std::sqrt(128.0F));
    project(norm_, block.out, q_, hidden, hidden, rows);
    add();

    norm(residual_, block.ffnNorm, norm_);
    project(norm_, block.gate, gate_, hidden, intermediate, rows);
    project(norm_, block.up, up_, hidden, intermediate, rows);
    graph.add("pixtral_swiglu", {gate_, up_}, {rows * intermediate / 256u, 1, 1});
    project(gate_, block.down, q_, intermediate, hidden, rows);
    add();
  }

  norm(residual_, w.mergerNorm, norm_);
  graph.add("pixtral_merge", {norm_, gate_}, size, {rows * hidden / 256u, 1, 1});
  project(gate_, w.merge, norm_, hidden * 4u, hidden, merged);
  project(norm_, w.adaptIn, up_, hidden, output, merged, DenseEpilogue::GeluTanh);
  project(up_, w.adaptOut, embeddings, output, output, merged);
}

void Pixtral::copyRows(CommandGraph &graph, const MetalBuffer &rows, const MetalBuffer &dst, uint32_t start,
                       uint32_t count) {
  requireBytes(rows, uint64_t{count} * output * 2, "Pixtral rows");
  requireBytes(dst, uint64_t{start + count} * output * 2, "Pixtral residual target");
  const uint32_t total = count * output;
  graph.add("pixtral_copy_rows", {rows, dst}, PixtralCopyParams{start, output, count},
            {(total + 255u) / 256u, 1, 1});
}

} // namespace splash::ops
