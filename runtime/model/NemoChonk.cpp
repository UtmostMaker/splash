#include "model/NemoChonk.hpp"

#include "StderrLine.hpp"
#include "metal/abi/DraftAttention.h"
#include "metal/abi/Gguf.h"
#include "metal/abi/MoE.h"
#include "metal/abi/NemoChonk.h"
#include "metal/abi/QuantFormat.h"
#include "model/Bfloat16.hpp"
#include "model/DraftCheckpoint.hpp"
#include "model/GgufFile.hpp"
#include "model/GgufImage.hpp"
#include "model/GgufImageLayout.hpp"
#include "model/GgufPreparation.hpp"
#include "model/Model.hpp"
#include "ops/Embedding.hpp"
#include "ops/ResidentOps.hpp"
#include "ops/RoPE.hpp"
#include "ops/RowCopy.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

namespace splash::model {
namespace {

constexpr uint64_t kAlign = 256;
constexpr uint32_t kMaxDecodeSplits = 32;
constexpr uint32_t kDsaDecodeRowCutoff = 32;
constexpr uint32_t kArgmaxGroups = 32;
constexpr uint64_t kBaseBytesGpu = (51ULL << 30) + (460ULL << 20);
constexpr uint64_t kBaseBytesAne = (54ULL << 30) + (870ULL << 20);
constexpr uint64_t kAutoContextReserve = 1ULL << 30;

bool envDisables(const char *name) noexcept {
  const char *v = std::getenv(name);
  if (!v || !*v) return false;
  const std::string_view sv(v);
  return sv == "0" || sv == "false" || sv == "off" || sv == "no";
}

uint64_t alignUp(uint64_t v, uint64_t align = kAlign) noexcept {
  return (v + align - 1) & ~(align - 1);
}

struct ProxyLayout {
  explicit ProxyLayout(uint32_t lanes)
      : rows(TEXT_PROXY_BASE_ROWS + uint64_t{lanes} * TEXT_PROXY_CTX_ROWS),
        codes(rows * TEXT_PROXY_GPS * 16), scales(rows * TEXT_PROXY_GPS * 4),
        image(alignUp(codes + scales + rows * sizeof(uint32_t), 16384)),
        pairs(uint64_t{lanes} * TEXT_PROXY_CTX_ROWS * 8), scratch(lanes * sizeof(TextProxyScratch)),
        workspace(alignUp(pairs + scratch + lanes * 3 * sizeof(TextProxySampleDist), 16384)) {}
  uint64_t rows, codes, scales, image, pairs, scratch, workspace;

  void bind(ops::resident::TextProxyBuffers &b, const metal::MetalBuffer &weights) const {
    b.codes = weights.view(0, codes);
    b.scales = weights.view(codes, scales);
    b.ids = weights.view(codes + scales, rows * sizeof(uint32_t));
  }
};

// SplitMix64 with a distinct counter for each draft rank.
float proxyDraw(uint64_t seed, uint32_t rank) {
  uint64_t z = seed + (rank + 1u) * 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return static_cast<float>((z ^ (z >> 31)) >> 40) * 0x1p-24f;
}

uint32_t requireU32(const GgufFile &file, std::string_view key) {
  if (const auto v = file.metadata().integerValue(key)) return static_cast<uint32_t>(*v);
  if (const auto arr = file.numericArray(key)) {
    uint32_t best = 0;
    for (double d : *arr) {
      if (d > 0.0) best = std::max(best, static_cast<uint32_t>(d));
    }
    if (best > 0) return best;
  }
  throw std::runtime_error("missing NemoChonk GGUF key: " + std::string(key));
}

float requireF32(const GgufMetadata &meta, std::string_view key, float fallback) {
  const auto v = meta.floatValue(key);
  return v ? static_cast<float>(*v) : fallback;
}

gguf::TensorRows makeTensorRows(const GgufFile &file, const GgufTensor &t) {
  gguf::TensorRows r;
  r.name = t.name;
  r.type = t.type;
  r.offset = t.offset;
  r.rows = t.rows();
  const GgmlTypeTraits *traits = ggmlTypeTraits(t.type);
  if (!traits) throw std::runtime_error("unsupported ggml type for " + t.name);
  r.rowBytes = (t.columns() / traits->blockElements) * traits->blockBytes;
  r.file = &file.source(t.file);
  r.first = 0;
  r.windows = 1;
  r.window = 0;
  return r;
}

// Helper to incrementally pack copies and repacks into one gguf::Image buffer.
struct ImagePacker final {
  gguf::Image plan;
  uint64_t cursor = 0;

  struct CopySlice final {
    uint64_t offset = 0;
    uint64_t bytes = 0;
  };
  struct RepackSlice final {
    uint32_t format = 0;
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint64_t p0Off = 0, p0Bytes = 0;
    uint64_t p1Off = 0, p1Bytes = 0;
    uint64_t metaOff = 0, metaBytes = 0;
  };

  CopySlice addCopy(const GgufFile &file, const GgufTensor &t, uint64_t reserveBytes = 0) {
    cursor = alignUp(cursor);
    const uint64_t dst = cursor;
    const gguf::TensorRows src = makeTensorRows(file, t);
    const uint64_t copyLen = src.rows * src.rowBytes;
    const uint64_t totalLen = std::max(copyLen, reserveBytes);
    plan.copies.push_back(gguf::Copy{dst, src, gguf::Conversion::None});
    cursor += totalLen;
    return {dst, totalLen};
  }

  RepackSlice addRepack(const GgufFile &file, std::span<const GgufTensor *const> sources, uint32_t paddedRows = 0) {
    if (sources.empty()) throw std::invalid_argument("empty repack sources");
    const uint32_t fmt = gguf_format_of(sources[0]->type);
    if (fmt >= GGUF_FMT_COUNT) throw std::runtime_error("unsupported quantized type for " + sources[0]->name);
    const uint64_t cols = sources[0]->columns();
    uint64_t totalRows = 0;
    std::vector<gguf::TensorRows> rowsVec;
    rowsVec.reserve(sources.size());
    for (const GgufTensor *t : sources) {
      if (t->type != sources[0]->type || t->columns() != cols)
        throw std::runtime_error("mismatched fused repack tensor: " + t->name);
      rowsVec.push_back(makeTensorRows(file, *t));
      totalRows += t->rows();
    }
    const uint64_t finalRows = paddedRows ? std::max<uint64_t>(paddedRows, totalRows) : totalRows;
    if (finalRows % QUANT_TILE_ROWS)
      throw std::runtime_error("repack rows not aligned to QUANT_TILE_ROWS for " + sources[0]->name);

    const GgufPlaneBytes pb = ggufPlaneBytes(kQuantFormats[fmt], finalRows, cols);
    RepackSlice s;
    s.format = fmt;
    s.rows = static_cast<uint32_t>(finalRows);
    s.cols = static_cast<uint32_t>(cols);
    s.p0Bytes = pb.plane0;
    s.p1Bytes = pb.plane1;
    s.metaBytes = pb.meta;

    cursor = alignUp(cursor);
    s.p0Off = cursor;
    cursor += pb.plane0;

    if (pb.plane1) {
      cursor = alignUp(cursor);
      s.p1Off = cursor;
      cursor += pb.plane1;
    } else {
      s.p1Off = 0;
    }

    cursor = alignUp(cursor);
    s.metaOff = cursor;
    cursor += pb.meta;

    plan.repacks.push_back(gguf::Repack{fmt, finalRows, cols, s.p0Off, s.p1Off, s.metaOff, std::move(rowsVec)});
    return s;
  }

  metal::MetalBuffer finalize(metal::MetalBackend &backend, WeightImages &storage, std::string label) {
    plan.bytes = alignUp(std::max<uint64_t>(cursor, kAlign), 4096);
    plan.residentBytes = plan.bytes;
    return storage.loadBuffer(std::move(label), plan.bytes,
                              [&backend, p = std::move(plan)](std::span<uint8_t>, const metal::MetalBuffer &buf) {
                                writeGgufImage(backend, buf, p);
                              });
  }
};

ops::QuantizedSegment segmentOf(const metal::MetalBackend &backend, const metal::MetalBuffer &img,
                                const ImagePacker::RepackSlice &s) {
  metal::MetalBuffer p0 = backend.view(img, s.p0Off, s.p0Bytes);
  metal::MetalBuffer p1 = s.p1Bytes ? backend.view(img, s.p1Off, s.p1Bytes) : metal::MetalBuffer{};
  metal::MetalBuffer meta = backend.view(img, s.metaOff, s.metaBytes);
  return ops::QuantizedSegment::planes(s.format, s.rows, s.cols, std::move(p0), std::move(p1), std::move(meta));
}

ops::Projection projectionOf(const metal::MetalBackend &backend, const metal::MetalBuffer &img,
                             const ImagePacker::RepackSlice &s,
                             ops::FloatOutput dest = ops::FloatOutput::BFloat16) {
  ops::BlockWeights bw;
  bw.segments.push_back(segmentOf(backend, img, s));
  ops::Projection p(s.rows, s.cols, std::move(bw));
  p.destination = dest;
  return p;
}

} // namespace

class NemoChonkModel::ManagedWeights final : public WeightMemory {
public:
  ManagedWeights(NemoChonkModel &owner, metal::MetalBackend &backend)
      : owner_(owner), storage_(backend, {}) {}

  WeightImages &storage() noexcept { return storage_; }
  const WeightImages &storage() const noexcept { return storage_; }

  bool released() const noexcept override { return storage_.released(); }
  bool writing() const noexcept override { return storage_.writing(); }
  void setCompletionNotifier(std::function<void()> notifier) override {
    storage_.setCompletionNotifier(std::move(notifier));
  }

  void release() override {
    owner_.releaseAne();
    storage_.release();
  }

  bool restore(const metal::AllocationAdmission &admit) override {
    if (!storage_.released()) return true;
    const bool done = storage_.restore(admit);
    if (done) owner_.restoreAne();
    return done;
  }

private:
  NemoChonkModel &owner_;
  WeightImages storage_;
};

// 32 reusable GDP composite state snapshots (~30.19 MiB each) + 1 staging slot reserved for prefix cache.
constexpr uint64_t kGdpBytes = 32ULL * (24ULL * 64ULL * 128ULL * 4ULL + 3ULL * 16896ULL * 4ULL);

uint64_t NemoChonkModel::requiredBytes(uint32_t context, bool aneEnabled, NemoKvFormat format,
                                       bool hasVision, uint32_t lanes, bool hasMtp, bool hasDFlash) noexcept {
  const uint64_t pages = pageCount(context);
  const uint64_t positions = pages * kv::kPageTokens;
  const bool useMtp = hasMtp && !hasDFlash;
  const uint64_t kvBytes = pages * (pageBytes(format) + (useMtp ? mtpPageBytes : 0));
  const uint64_t scoreBytes = uint64_t{kScoreRows} * positions * sizeof(float);
  const uint64_t visionBytes = hasVision ? (4000ULL << 20) : 0ULL;
  const uint64_t dflashWindowBytes = hasDFlash ? ops::DraftAttention::contextWindowBytes(3072u) : 0ULL;
  const bool proxy = useMtp && !envDisables("SPLASH_NEMO_PROXY");
  const ProxyLayout layout(lanes);
  const uint64_t proxyBytes = proxy ? layout.image + layout.workspace + lanes * sizeof(ProxyRing) : 0;
  const uint64_t snapshot = kGdpBytes + (useMtp ? 3072 * sizeof(uint16_t) : 0) + dflashWindowBytes;
  const uint64_t extra = lanes > 1 ? snapshot + pages * sizeof(uint32_t) + 2 * vocabulary * sizeof(float) : 0;
  const uint64_t dflashExtra = hasDFlash ? ((1280ULL << 20) + uint64_t{lanes} * (64ULL << 20)) : 0ULL;
  return (aneEnabled ? kBaseBytesAne : kBaseBytesGpu) + 33 * snapshot + extra + kvBytes + scoreBytes + visionBytes +
         dflashExtra + proxyBytes;
}

uint32_t NemoChonkModel::autoContext(uint64_t budgetBytes, bool aneEnabled, NemoKvFormat format,
                                     bool hasVision, uint32_t lanes, bool hasMtp, bool hasDFlash) noexcept {
  constexpr std::array<uint32_t, 9> kCandidates{
      1048576, 524288, 262144, 131072, 65536, 32768, 16384, 8192, 4096};
  const uint64_t targetBudget = budgetBytes > kAutoContextReserve ? budgetBytes - kAutoContextReserve : budgetBytes;
  for (uint32_t ctx : kCandidates) {
    if (requiredBytes(ctx, aneEnabled, format, hasVision, lanes, hasMtp, hasDFlash) <= targetBudget) return ctx;
  }
  return 4096;
}

NemoChonkOptions NemoChonkModel::optionsForServing(uint32_t context, bool aneEnabled, NemoKvFormat format,
                                                   uint32_t maxImagePatches, uint32_t lanes,
                                                   std::optional<std::filesystem::path> draftDirectory) noexcept {
  NemoChonkOptions opts;
  opts.lanes = lanes;
  opts.maxSeqLen = std::clamp(context, 1u, maximumContext);
  opts.maxChunkRows = defaultChunkRows;
  opts.maxImagePatches = maxImagePatches;
  opts.kvFormat = format;
  opts.aneMixer = aneEnabled && !envDisables("SPLASH_ANE_MIXER");
  opts.aneFfn = aneEnabled && !envDisables("SPLASH_ANE_NEMO_FFN");
  opts.draftDirectory = std::move(draftDirectory);
  if (envDisables("SPLASH_NEMO_EXACT")) opts.exactVerifyRows = 0;
  opts.enableMtp = !opts.draftDirectory.has_value() && !envDisables("SPLASH_NEMO_MTP");
  return opts;
}

namespace {
struct PixtralTensorSpec final {
  std::string name;
  uint64_t elems = 0;
  uint64_t offset = 0;
  std::array<uint64_t, 4> dims{};
  uint32_t ndims = 0;
  metal::MetalBuffer *target = nullptr;
};

void checkPixtralGgufMetadata(const GgufFile &file) {
  const auto &m = file.metadata();
  if (m.architecture() != "clip") throw GgufError("expected clip GGUF vision projector");
  const std::string proj = m.stringValue("clip.projector_type")
                               .value_or(m.stringValue("clip.vision.projector_type").value_or(""));
  if (proj != "pixtral" || m.unsignedValue("clip.use_silu") != 1)
    throw GgufError("unsupported Pixtral GGUF projector type");
  auto reqU = [&](std::string_view key, uint64_t want) {
    if (m.unsignedValue(key) != want) throw GgufError("unsupported Pixtral GGUF metadata " + std::string(key));
  };
  reqU("clip.vision.block_count", 30);
  reqU("clip.vision.embedding_length", ops::Pixtral::hidden);
  reqU("clip.vision.attention.head_count", 16);
  reqU("clip.vision.feed_forward_length", ops::Pixtral::intermediate);
  reqU("clip.vision.projection_dim", ops::Pixtral::output);
  reqU("clip.vision.patch_size", ops::Pixtral::patch);
  reqU("clip.vision.spatial_merge_size", 2);
  reqU("clip.vision.image_size", 1540);
  const auto theta = m.floatValue("clip.rope.freq_base");
  if (!theta || std::fabs(*theta - 10000.0) > 1e-2) throw GgufError("unsupported Pixtral GGUF rope.freq_base");
}

std::vector<PixtralTensorSpec> buildPixtralSpecs(ops::PixtralWeights *weights) {
  constexpr uint32_t w = ops::Pixtral::hidden;
  constexpr uint32_t ff = ops::Pixtral::intermediate;
  constexpr uint32_t out = ops::Pixtral::output;
  std::vector<PixtralTensorSpec> specs;
  specs.reserve(2 + 30 * 9 + 4);
  auto add1 = [&](std::string name, uint64_t d0, metal::MetalBuffer *dst) {
    specs.push_back({std::move(name), d0, 0, {d0, 0, 0, 0}, 1, dst});
  };
  auto add2 = [&](std::string name, uint64_t d0, uint64_t d1, metal::MetalBuffer *dst) {
    specs.push_back({std::move(name), d0 * d1, 0, {d0, d1, 0, 0}, 2, dst});
  };
  specs.push_back({"v.patch_embd.weight", uint64_t{w} * 3u * 14u * 14u, 0, {14, 14, 3, w}, 4,
                   weights ? &weights->patches : nullptr});
  add1("v.pre_ln.weight", w, weights ? &weights->inputNorm : nullptr);
  for (size_t i = 0; i < 30; ++i) {
    const std::string p = "v.blk." + std::to_string(i) + ".";
    ops::PixtralBlock *blk = weights ? &weights->blocks[i] : nullptr;
    add1(p + "ln1.weight", w, blk ? &blk->attentionNorm : nullptr);
    add2(p + "attn_q.weight", w, w, blk ? &blk->q : nullptr);
    add2(p + "attn_k.weight", w, w, blk ? &blk->k : nullptr);
    add2(p + "attn_v.weight", w, w, blk ? &blk->v : nullptr);
    add2(p + "attn_out.weight", w, w, blk ? &blk->out : nullptr);
    add1(p + "ln2.weight", w, blk ? &blk->ffnNorm : nullptr);
    add2(p + "ffn_gate.weight", w, ff, blk ? &blk->gate : nullptr);
    add2(p + "ffn_up.weight", w, ff, blk ? &blk->up : nullptr);
    add2(p + "ffn_down.weight", ff, w, blk ? &blk->down : nullptr);
  }
  add1("mm.input_norm.weight", w, weights ? &weights->mergerNorm : nullptr);
  add2("mm.patch_merger.weight", w * 4u, w, weights ? &weights->merge : nullptr);
  add2("mm.1.weight", w, out, weights ? &weights->adaptIn : nullptr);
  add2("mm.2.weight", out, out, weights ? &weights->adaptOut : nullptr);
  return specs;
}

std::vector<const GgufTensor *> validatePixtralTensors(const GgufFile &file,
                                                       std::vector<PixtralTensorSpec> &specs,
                                                       uint64_t *totalBytesOut) {
  checkPixtralGgufMetadata(file);
  std::vector<const GgufTensor *> tensors;
  tensors.reserve(specs.size());
  uint64_t cursor = 0;
  for (auto &spec : specs) {
    const GgufTensor &t = file.require(spec.name);
    if (t.dims.size() != spec.ndims ||
        !std::equal(t.dims.begin(), t.dims.end(), spec.dims.begin()) ||
        (t.type != ggml::kBF16 && t.type != ggml::kF32 && t.type != ggml::kF16)) {
      throw GgufError("unexpected Pixtral GGUF type or shape for " + spec.name);
    }
    cursor = alignUp(cursor);
    spec.offset = cursor;
    cursor += spec.elems * sizeof(uint16_t);
    tensors.push_back(&t);
  }
  if (totalBytesOut) *totalBytesOut = alignUp(cursor);
  return tensors;
}
} // namespace

namespace {
bool isCompanionGguf(const std::filesystem::path &p) {
  std::string name = p.filename().string();
  for (char &c : name) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return name.rfind("mtp-", 0) == 0 || name == "mtp.gguf" || name.rfind("mmproj", 0) == 0;
}

std::string shardStemPrefix(const std::filesystem::path &p) {
  const std::string stem = p.stem().string();
  const size_t pos = stem.rfind("-00001-of-");
  if (pos != std::string::npos) return stem.substr(0, pos);
  const size_t ofPos = stem.rfind("-of-");
  if (ofPos != std::string::npos && ofPos >= 6 && stem[ofPos - 6] == '-') {
    return stem.substr(0, ofPos - 6);
  }
  return stem;
}
}  // namespace

std::vector<std::filesystem::path> NemoChonkModel::findGgufsInDirectory(const std::filesystem::path &path) {
  std::error_code ec;
  if (std::filesystem::is_regular_file(path, ec)) {
    const std::string stem = path.stem().string();
    const size_t ofPos = stem.rfind("-of-");
    if (ofPos != std::string::npos && ofPos >= 6 && stem[ofPos - 6] == '-') {
      const std::string prefix = shardStemPrefix(path);
      const std::string suffix = stem.substr(ofPos);
      std::vector<std::filesystem::path> parts;
      for (const auto &entry : std::filesystem::directory_iterator(path.parent_path(), ec)) {
        if (!std::filesystem::is_regular_file(entry.path(), ec) || entry.path().extension() != ".gguf") continue;
        const std::string s = entry.path().stem().string();
        if (s.rfind(prefix + "-", 0) == 0 && s.size() > prefix.size() + suffix.size() &&
            s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0) {
          parts.push_back(entry.path());
        }
      }
      if (!parts.empty()) {
        std::sort(parts.begin(), parts.end());
        return parts;
      }
    }
    return {path};
  }
  if (!std::filesystem::is_directory(path, ec))
    throw std::runtime_error("NemoChonk model path does not exist: " + path.string());
  std::vector<std::filesystem::path> ggufs;
  for (const auto &entry : std::filesystem::directory_iterator(path, ec)) {
    if (std::filesystem::is_regular_file(entry.path(), ec) && entry.path().extension() == ".gguf" &&
        !isCompanionGguf(entry.path())) {
      ggufs.push_back(entry.path());
    }
  }
  if (ggufs.empty())
    throw std::runtime_error("no GGUF file found in " + path.string());
  std::sort(ggufs.begin(), ggufs.end());
  const std::string firstFamily = shardStemPrefix(ggufs.front());
  for (const auto &g : ggufs) {
    if (shardStemPrefix(g) != firstFamily) {
      throw std::runtime_error("multiple concurrent GGUF quantizations found in " + path.string());
    }
  }
  return ggufs;
}

std::optional<std::filesystem::path> NemoChonkModel::findMtpGgufInDirectory(const std::filesystem::path &path) {
  std::error_code ec;
  const std::filesystem::path baseDir = std::filesystem::is_regular_file(path, ec) ? path.parent_path() : path;
  for (const auto &dir : {baseDir, baseDir / "predictor", baseDir.parent_path() / "predictor"}) {
    if (!std::filesystem::is_directory(dir, ec)) continue;
    std::vector<std::filesystem::path> found;
    for (const auto &entry : std::filesystem::directory_iterator(dir, ec)) {
      if (!std::filesystem::is_regular_file(entry.path(), ec) || entry.path().extension() != ".gguf") continue;
      std::string name = entry.path().filename().string();
      for (char &c : name) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
      if (name.rfind("mtp-", 0) == 0 || name == "mtp.gguf") {
        found.push_back(entry.path());
      }
    }
    if (!found.empty()) {
      std::sort(found.begin(), found.end());
      return found.front();
    }
  }
  return std::nullopt;
}

std::optional<std::filesystem::path> NemoChonkModel::findVisionGgufInDirectory(const std::filesystem::path &path) {
  std::error_code ec;
  const std::filesystem::path baseDir = std::filesystem::is_regular_file(path, ec) ? path.parent_path() : path;
  for (const auto &dir : {baseDir, baseDir / "vision", baseDir.parent_path() / "vision"}) {
    if (!std::filesystem::is_directory(dir, ec)) continue;
    std::vector<std::filesystem::path> found;
    for (const auto &entry : std::filesystem::directory_iterator(dir, ec)) {
      if (!std::filesystem::is_regular_file(entry.path(), ec) || entry.path().extension() != ".gguf") continue;
      std::string name = entry.path().filename().string();
      for (char &c : name) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
      if (name == "mmproj.gguf") return entry.path();
      if (name.rfind("mmproj", 0) == 0) found.push_back(entry.path());
    }
    if (!found.empty()) {
      std::sort(found.begin(), found.end());
      return found.front();
    }
  }
  return std::nullopt;
}

void NemoChonkModel::inspectVisionGguf(const std::filesystem::path &visionDir, SourceContents contents) {
  const auto path = findVisionGgufInDirectory(visionDir);
  if (!path) throw std::invalid_argument("missing Pixtral GGUF vision projector in " + visionDir.string());
  OpenGguf open({*path}, contents);
  auto specs = buildPixtralSpecs(nullptr);
  uint64_t totalBytes = 0;
  static_cast<void>(validatePixtralTensors(open.file(), specs, &totalBytes));
}

bool NemoChonkModel::isNemoChonkDirectory(const std::filesystem::path &targetDir) noexcept {
  try {
    const auto ggufPaths = findGgufsInDirectory(targetDir);
    const OpenGguf open(ggufPaths, SourceContents::Headers);
    return open.file().metadata().architecture() == "nemochonk";
  } catch (...) {
    return false;
  }
}

void NemoChonkModel::inspect(const std::filesystem::path &targetDir) {
  const auto ggufPaths = findGgufsInDirectory(targetDir);
  const OpenGguf open(ggufPaths, SourceContents::Headers);
  const GgufFile &file = open.file();
  if (file.metadata().architecture() != "nemochonk")
    throw std::invalid_argument("expected nemochonk GGUF architecture, got: " + file.metadata().architecture());
  const uint32_t blocks = requireU32(file, "nemochonk.block_count");
  uint32_t vocab = 0;
  if (const auto v = file.metadata().integerValue("nemochonk.vocab_size")) {
    vocab = static_cast<uint32_t>(*v);
  } else {
    vocab = static_cast<uint32_t>(file.require("token_embd.weight").rows());
  }
  if (vocab != vocabulary)
    throw std::invalid_argument("unexpected NemoChonk vocabulary size: " + std::to_string(vocab));
  static_cast<void>(file.require("token_embd.weight"));
  static_cast<void>(file.require("output_norm.weight"));
  static_cast<void>(file.require("hc_head_read.weight"));
  static_cast<void>(file.require("output.weight"));
  for (uint32_t i = 0; i < blocks; ++i) {
    const std::string p = "blk." + std::to_string(i) + ".";
    static_cast<void>(file.require(p + "attn_norm.weight"));
    static_cast<void>(file.require(p + "attn_q.weight"));
    static_cast<void>(file.require(p + "attn_output.weight"));
  }
}

NemoChonkModel::NemoChonkModel(metal::MetalBackend &backend, const std::filesystem::path &ggufPath,
                               NemoChonkOptions options)
    : backend_(backend),
      weightMemory_(std::make_unique<ManagedWeights>(*this, backend)),
      options_(options),
      totalPages_(pageCount(options.maxSeqLen)),
      totalPositions_(totalPages_ * kv::kPageTokens),
      linearPrefill_(backend.capabilities(), options.int8Activations, ops::StepKind::Prefill),
      linearDecode_(backend.capabilities(), options.int8Activations, ops::StepKind::Decode),
      useMmaMoe_(backend.capabilities().isApple7Or8()),
      fastTarget_(backend.capabilities().appleGpuFamily == 8 && !envDisables("SPLASH_NEMO_FAST")) {
  const auto ggufPaths = findGgufsInDirectory(ggufPath);
  if (!options.lanes || options.lanes > maxLanes) throw std::invalid_argument("invalid resident lane count");
  lanes_.resize(options.lanes);
  modelSourcePath_ = ggufPath;
  loadWeights(ggufPaths);
  allocateStateAndScratch();
  if (hasMtp_ && !envDisables("SPLASH_NEMO_PROXY") && lmHead_.inputSize == TEXT_PROXY_WIDTH &&
      lmHead_.outputSize == vocabulary && lmHead_.blocks().segments.front().formatId == GGUF_FMT_Q80)
    initProxy();
  initAneMixer();
  initAneFfn();
  for (uint32_t i = 0; i < options.lanes; ++i) reset(i);
}

NemoChonkModel::~NemoChonkModel() {
  dflash_.reset();
  dflashPlans_.reset();
  lanes_.clear();
  encoder_.reset();
  aneFfn_.reset();
  aneMixer_.reset();
  weightMemory_.reset();
  visionGguf_.reset();
  openGguf_.reset();
}

WeightMemory &NemoChonkModel::weightMemory() noexcept { return *weightMemory_; }

NemoAneStats NemoChonkModel::aneStats() const {
  NemoAneStats stats;
  stats.configured = options_.aneMixer || options_.aneFfn;
  stats.released = weightMemory_->released();
  stats.minimumRows = options_.aneMinRows;
  stats.commands = savedAneCommands_;
  stats.evaluations = savedAneEvaluations_;
  stats.milliseconds = savedAneMilliseconds_;
  const bool mixerLive = aneMixer_ && !aneMixer_->retired();
  const bool ffnLive = aneFfn_ && !aneFfn_->retired();
  stats.active = mixerLive || ffnLive;
  if (aneMixer_) {
    stats.commands = std::max(stats.commands, savedAneCommands_ + aneMixer_->served().commands);
    stats.evaluations += aneMixer_->served().evaluations;
    stats.milliseconds += aneMixer_->served().milliseconds;
    stats.allocatedBytes += aneMixer_->allocatedBytes();
  }
  if (aneFfn_) {
    stats.commands = std::max(stats.commands, savedAneCommands_ + aneFfn_->served().commands);
    stats.evaluations += aneFfn_->served().evaluations;
    stats.milliseconds += aneFfn_->served().milliseconds;
    stats.allocatedBytes += aneFfn_->allocatedBytes();
  }
  if (mixerLive && ffnLive)
    stats.description = "NemoChonk FP16 mixer + FFN";
  else if (mixerLive)
    stats.description = "NemoChonk FP16 mixer";
  else if (ffnLive)
    stats.description = "NemoChonk FP16 FFN";
  else if (stats.configured && stats.released)
    stats.description = "NemoChonk FP16 mixer + FFN (released)";
  return stats;
}

void NemoChonkModel::releaseAne() {
  if (aneMixer_ || aneFfn_) {
    const uint64_t cmds = std::max(aneMixer_ ? aneMixer_->served().commands : 0,
                                   aneFfn_ ? aneFfn_->served().commands : 0);
    savedAneCommands_ += cmds;
    if (aneMixer_) {
      savedAneEvaluations_ += aneMixer_->served().evaluations;
      savedAneMilliseconds_ += aneMixer_->served().milliseconds;
    }
    if (aneFfn_) {
      savedAneEvaluations_ += aneFfn_->served().evaluations;
      savedAneMilliseconds_ += aneFfn_->served().milliseconds;
    }
  }
  aneFfn_.reset();
  aneMixer_.reset();
}

void NemoChonkModel::restoreAne() {
  try {
    initAneMixer();
  } catch (const std::exception &e) {
    logWarning("NemoChonk ANE mixer restore skipped (", e.what(), ")");
    aneMixer_.reset();
  }
  try {
    initAneFfn();
  } catch (const std::exception &e) {
    logWarning("NemoChonk ANE FFN restore skipped (", e.what(), ")");
    aneFfn_.reset();
  }
}

void NemoChonkModel::loadWeights(const std::vector<std::filesystem::path> &ggufPaths) {
  openGguf_ = std::make_unique<OpenGguf>(ggufPaths);
  const GgufFile &file = openGguf_->file();
  const GgufMetadata &meta = file.metadata();

  if (meta.architecture() != "nemochonk")
    throw std::runtime_error("expected nemochonk GGUF architecture, got: " + meta.architecture());

  config_.blocks = requireU32(file, "nemochonk.block_count");
  config_.hidden = requireU32(file, "nemochonk.embedding_length");
  if (const auto v = file.metadata().integerValue("nemochonk.vocab_size")) {
    config_.vocab = static_cast<uint32_t>(*v);
  } else {
    config_.vocab = static_cast<uint32_t>(file.require("token_embd.weight").rows());
  }
  if (config_.vocab != vocabulary) {
    throw std::runtime_error("unexpected NemoChonk vocabulary size: " + std::to_string(config_.vocab));
  }
  config_.denseFfn = requireU32(file, "nemochonk.feed_forward_length");
  config_.attnHeads = requireU32(file, "nemochonk.attention.head_count");
  config_.headDim = requireU32(file, "nemochonk.attention.key_length");
  config_.idxHeads = requireU32(file, "nemochonk.attention.indexer.head_count");
  config_.idxDim = requireU32(file, "nemochonk.attention.indexer.key_length");
  config_.idxTopK = requireU32(file, "nemochonk.attention.indexer.top_k");
  config_.ssmHeads = requireU32(file, "nemochonk.ssm.group_count");
  config_.ssmKeyDim = requireU32(file, "nemochonk.ssm.state_size");
  config_.ssmInner = requireU32(file, "nemochonk.ssm.inner_size");
  config_.ssmValDim = config_.ssmInner / config_.ssmHeads;
  config_.ssmConvK = requireU32(file, "nemochonk.ssm.conv_kernel");
  config_.householder = 3;
  config_.experts = requireU32(file, "nemochonk.expert_count");
  config_.expertsPerToken = requireU32(file, "nemochonk.expert_used_count");
  config_.moeLatent = requireU32(file, "nemochonk.moe_latent_size");
  config_.rmsEps = requireF32(meta, "nemochonk.attention.layer_norm_rms_epsilon", 1e-5f);
  config_.lnEps = requireF32(meta, "nemochonk.attention.layer_norm_epsilon", 1e-6f);
  config_.routedScale = requireF32(meta, "nemochonk.expert_weights_scale", 3.16f);
  config_.reluClamp = 16.0f;

  // Global weights: token_embd (raw Q8_0 rows), output_norm, hc_head_read, output (repacked Q8_0).
  {
    ImagePacker gp;
    const GgufTensor &tok = file.require("token_embd.weight");
    const GgufTensor &outNorm = file.require("output_norm.weight");
    const GgufTensor &headRead = file.require("hc_head_read.weight");
    const GgufTensor &lm = file.require("output.weight");

    const auto tokSlice = gp.addCopy(file, tok);
    const auto outNormSlice = gp.addCopy(file, outNorm);
    const auto headReadSlice = gp.addCopy(file, headRead);
    const std::array<const GgufTensor *, 1> lmSrc{&lm};
    const auto lmSlice = gp.addRepack(file, lmSrc);

    globalImage_ = gp.finalize(backend_, weightMemory_->storage(), "nemochonk/global");
    weightBytes_ += globalImage_.allocatedBytes();

    const uint32_t tokFmt = gguf_format_of(tok.type);
    tokenEmbd_ = ops::EmbeddingWeights{
        config_.vocab, config_.hidden,
        ops::StoredRows{backend_.view(globalImage_, tokSlice.offset, tokSlice.bytes), tokFmt}};
    outputNorm_ = backend_.view(globalImage_, outNormSlice.offset, outNormSlice.bytes);
    hcHeadRead_ = backend_.view(globalImage_, headReadSlice.offset, headReadSlice.bytes);
    lmHead_ = projectionOf(backend_, globalImage_, lmSlice, ops::FloatOutput::Float32);
  }

  // Shared MoE constants (identity slot table [0..511], scales = 1.0f).
  slotTable_ = backend_.allocateBuffer(uint64_t{config_.experts} * sizeof(uint32_t),
                                       metal::BufferStorage::Shared, "nemochonk/moe-slots");
  auto *slotsPtr = static_cast<uint32_t *>(slotTable_.contents());
  for (uint32_t e = 0; e < config_.experts; ++e) slotsPtr[e] = e;

  expertScales_ = backend_.allocateBuffer(uint64_t{3} * config_.experts * sizeof(float),
                                          metal::BufferStorage::Shared, "nemochonk/moe-scales");
  auto *scalesPtr = static_cast<float *>(expertScales_.contents());
  std::fill(scalesPtr, scalesPtr + 3 * config_.experts, 1.0f);

  layers_.resize(config_.blocks);
  uint32_t nextDsa = 0, nextGdp = 0;

  for (uint32_t i = 0; i < config_.blocks; ++i) {
    const std::string p = "blk." + std::to_string(i) + ".";
    LayerWeights &l = layers_[i];
    l.isDsa = file.find(p + "indexer.attn_k.weight") != nullptr;
    l.hasDenseFfn = file.find(p + "ffn_up.weight") != nullptr;
    l.hasMoe = file.find(p + "ffn_up_exps.weight") != nullptr;
    if (l.isDsa) l.dsaIndex = nextDsa++;
    else l.gdpIndex = nextGdp++;

    ImagePacker lp;
    const auto attnNormS = lp.addCopy(file, file.require(p + "attn_norm.weight"));
    const auto hcAttnReadS = lp.addCopy(file, file.require(p + "hc_attn_read.weight"));
    const auto hcAttnWriteS = lp.addCopy(file, file.require(p + "hc_attn_write.weight"));
    const auto hcAttnMixS = lp.addCopy(file, file.require(p + "hc_attn_mix.weight"));

    ImagePacker::RepackSlice qkvgS{}, baS{}, woS{};
    ImagePacker::CopySlice convS{}, ssmAS{}, ssmDtBS{}, ssmNormS{};

    ImagePacker::RepackSlice dsaQkvS{}, dsaWoS{}, idxQBS{}, idxKS{};
    ImagePacker::CopySlice idxProjS{}, idxQNormWS{}, idxQNormBS{}, idxKNormWS{}, idxKNormBS{};

    if (!l.isDsa) {
      const GgufTensor &wq = file.require(p + "attn_q.weight");
      const GgufTensor &wk = file.require(p + "attn_k.weight");
      const GgufTensor &wv = file.require(p + "attn_v.weight");
      const GgufTensor &wg = file.require(p + "attn_gate.weight");
      const std::array<const GgufTensor *, 4> qkvgSrc{&wq, &wk, &wv, &wg};
      qkvgS = lp.addRepack(file, qkvgSrc);

      const GgufTensor &sb = file.require(p + "ssm_beta.weight");
      const GgufTensor &sa = file.require(p + "ssm_alpha.weight");
      const std::array<const GgufTensor *, 2> baSrc{&sb, &sa};
      const uint32_t baPadded = static_cast<uint32_t>(
          ((sb.rows() + sa.rows() + QUANT_TILE_ROWS - 1) / QUANT_TILE_ROWS) * QUANT_TILE_ROWS);
      baS = lp.addRepack(file, baSrc, baPadded);

      const GgufTensor &woT = file.require(p + "attn_output.weight");
      const std::array<const GgufTensor *, 1> woSrc{&woT};
      woS = lp.addRepack(file, woSrc);

      convS = lp.addCopy(file, file.require(p + "ssm_conv1d.weight"));
      ssmAS = lp.addCopy(file, file.require(p + "ssm_a.weight"));
      ssmDtBS = lp.addCopy(file, file.require(p + "ssm_dt.bias"));
      ssmNormS = lp.addCopy(file, file.require(p + "ssm_norm.weight"));
    } else {
      const GgufTensor &wq = file.require(p + "attn_q.weight");
      const GgufTensor &wk = file.require(p + "attn_k.weight");
      const GgufTensor &wv = file.require(p + "attn_v.weight");
      const std::array<const GgufTensor *, 3> qkvSrc{&wq, &wk, &wv};
      dsaQkvS = lp.addRepack(file, qkvSrc);

      const GgufTensor &woT = file.require(p + "attn_output.weight");
      const std::array<const GgufTensor *, 1> woSrc{&woT};
      dsaWoS = lp.addRepack(file, woSrc);

      const GgufTensor &iqbT = file.require(p + "indexer.attn_q_b.weight");
      const std::array<const GgufTensor *, 1> iqbSrc{&iqbT};
      idxQBS = lp.addRepack(file, iqbSrc);

      const GgufTensor &ikT = file.require(p + "indexer.attn_k.weight");
      const std::array<const GgufTensor *, 1> ikSrc{&ikT};
      idxKS = lp.addRepack(file, ikSrc);

      // Pad indexer.proj from 4 rows to 8 rows for addGgufFloat (requires n % 8 == 0).
      const GgufTensor &ipT = file.require(p + "indexer.proj.weight");
      idxProjS = lp.addCopy(file, ipT, uint64_t{8} * config_.hidden * sizeof(float));

      idxQNormWS = lp.addCopy(file, file.require(p + "indexer.q_norm.weight"));
      idxQNormBS = lp.addCopy(file, file.require(p + "indexer.q_norm.bias"));
      idxKNormWS = lp.addCopy(file, file.require(p + "indexer.k_norm.weight"));
      idxKNormBS = lp.addCopy(file, file.require(p + "indexer.k_norm.bias"));
    }

    ImagePacker::CopySlice ffnNormS{}, hcFfnReadS{}, hcFfnWriteS{}, hcFfnMixS{};
    ImagePacker::RepackSlice ffnUpS{}, ffnDownS{};
    ImagePacker::CopySlice hcMoeReadS{}, preExpNormS{}, routedNormS{}, expProbsBS{}, routerS{};
    ImagePacker::RepackSlice latDownS{}, latUpS{}, shUpS{}, shDownS{}, upExpsS{}, downExpsS{};

    if (l.hasDenseFfn || l.hasMoe) {
      ffnNormS = lp.addCopy(file, file.require(p + "ffn_norm.weight"));
      hcFfnReadS = lp.addCopy(file, file.require(p + "hc_ffn_read.weight"));
      hcFfnWriteS = lp.addCopy(file, file.require(p + "hc_ffn_write.weight"));
      hcFfnMixS = lp.addCopy(file, file.require(p + "hc_ffn_mix.weight"));
    }

    if (l.hasDenseFfn) {
      const GgufTensor &upT = file.require(p + "ffn_up.weight");
      const GgufTensor &dnT = file.require(p + "ffn_down.weight");
      const std::array<const GgufTensor *, 1> upSrc{&upT}, dnSrc{&dnT};
      ffnUpS = lp.addRepack(file, upSrc);
      ffnDownS = lp.addRepack(file, dnSrc);
    }

    if (l.hasMoe) {
      hcMoeReadS = lp.addCopy(file, file.require(p + "hc_moe_read.weight"));
      preExpNormS = lp.addCopy(file, file.require(p + "ffn_pre_exp_norm.weight"));
      routedNormS = lp.addCopy(file, file.require(p + "ffn_routed_norm.weight"));
      expProbsBS = lp.addCopy(file, file.require(p + "exp_probs_b.bias"));
      routerS = lp.addCopy(file, file.require(p + "ffn_gate_inp.weight"));

      const GgufTensor &ldT = file.require(p + "ffn_latent_down.weight");
      const GgufTensor &luT = file.require(p + "ffn_latent_up.weight");
      const GgufTensor &suT = file.require(p + "ffn_up_shexp.weight");
      const GgufTensor &sdT = file.require(p + "ffn_down_shexp.weight");
      const GgufTensor &ueT = file.require(p + "ffn_up_exps.weight");
      const GgufTensor &deT = file.require(p + "ffn_down_exps.weight");
      if (!config_.moeExpertFfn) config_.moeExpertFfn = static_cast<uint32_t>(ueT.dims.at(1));

      const std::array<const GgufTensor *, 1> ldSrc{&ldT}, luSrc{&luT}, suSrc{&suT}, sdSrc{&sdT},
          ueSrc{&ueT}, deSrc{&deT};
      latDownS = lp.addRepack(file, ldSrc);
      latUpS = lp.addRepack(file, luSrc);
      shUpS = lp.addRepack(file, suSrc);
      shDownS = lp.addRepack(file, sdSrc);
      upExpsS = lp.addRepack(file, ueSrc);
      downExpsS = lp.addRepack(file, deSrc);
    }

    l.image = lp.finalize(backend_, weightMemory_->storage(), "nemochonk/layer-" + std::to_string(i));
    weightBytes_ += l.image.allocatedBytes();

    const auto viewC = [&](const ImagePacker::CopySlice &s) {
      return backend_.view(l.image, s.offset, s.bytes);
    };
    l.attnNorm = viewC(attnNormS);
    l.hcAttnRead = viewC(hcAttnReadS);
    l.hcAttnWrite = viewC(hcAttnWriteS);
    l.hcAttnMix = viewC(hcAttnMixS);

    if (!l.isDsa) {
      l.qkvg = projectionOf(backend_, l.image, qkvgS);
      l.ba = projectionOf(backend_, l.image, baS);
      l.wo = projectionOf(backend_, l.image, woS);
      l.ssmConv1d = viewC(convS);
      l.ssmA = viewC(ssmAS);
      l.ssmDtB = viewC(ssmDtBS);
      l.ssmNorm = viewC(ssmNormS);
    } else {
      l.dsaQkv = projectionOf(backend_, l.image, dsaQkvS);
      l.dsaWo = projectionOf(backend_, l.image, dsaWoS);
      l.indexerQB = projectionOf(backend_, l.image, idxQBS);
      l.indexerK = projectionOf(backend_, l.image, idxKS);
      l.indexerProj = ops::QuantizedSegment::floats(8, config_.hidden, viewC(idxProjS));
      l.idxQNormW = viewC(idxQNormWS);
      l.idxQNormB = viewC(idxQNormBS);
      l.idxKNormW = viewC(idxKNormWS);
      l.idxKNormB = viewC(idxKNormBS);
    }

    if (l.hasDenseFfn || l.hasMoe) {
      l.ffnNorm = viewC(ffnNormS);
      l.hcFfnRead = viewC(hcFfnReadS);
      l.hcFfnWrite = viewC(hcFfnWriteS);
      l.hcFfnMix = viewC(hcFfnMixS);
    }
    if (l.hasDenseFfn) {
      l.ffnUp = projectionOf(backend_, l.image, ffnUpS);
      l.ffnDown = projectionOf(backend_, l.image, ffnDownS);
    }
    if (l.hasMoe) {
      l.hcMoeRead = viewC(hcMoeReadS);
      l.ffnPreExpNorm = viewC(preExpNormS);
      l.ffnRoutedNorm = viewC(routedNormS);
      l.expProbsB = viewC(expProbsBS);
      l.router = ops::QuantizedSegment::floats(config_.experts, config_.hidden, viewC(routerS));
      l.latentDown = projectionOf(backend_, l.image, latDownS);
      l.latentUp = projectionOf(backend_, l.image, latUpS);
      l.sharedUp = projectionOf(backend_, l.image, shUpS);
      l.sharedDown = projectionOf(backend_, l.image, shDownS);
      l.routedUp = segmentOf(backend_, l.image, upExpsS);
      l.routedDown = segmentOf(backend_, l.image, downExpsS);

      // Build ExpertChunks pointing projection 0 & 1 to routedUp, projection 2 to routedDown.
      std::vector<metal::MetalBuffer> planes{
          l.routedUp.plane0, l.routedUp.plane1Slot(), l.routedUp.meta,
          l.routedUp.plane0, l.routedUp.plane1Slot(), l.routedUp.meta,
          l.routedDown.plane0, l.routedDown.plane1Slot(), l.routedDown.meta};
      l.expertChunks = ops::ExpertChunks::of(std::move(planes), config_.experts, config_.experts,
                                             config_.experts, l.routedUp, l.routedUp, l.routedDown);
    }
  }

  for (auto &lane : lanes_) lane.gdp.resize(nextGdp);
  gdpVerifySnaps_.resize(nextGdp);
  dsaStates_.resize(nextDsa);
  if (options_.draftDirectory) {
    options_.enableMtp = false;
    loadDFlashWeights();
  } else {
    loadMtpWeights();
  }
  loadVisionWeights();
}

void NemoChonkModel::loadDFlashWeights() {
  hasDFlash_ = false;
  if (!options_.draftDirectory) return;
  const auto &dir = *options_.draftDirectory;
  const NemoDraftConfig cfg = readDraftConfig(dir / "config.json");
  dflashLayout_ = cfg.layout;
  dflashMaskToken_ = cfg.maskToken;
  dflashBlockReadoutTaps_ = cfg.blockReadoutTaps;
  for (uint32_t slot = 0; slot < 4u; ++slot) {
    const uint32_t blk = dflashLayout_.targetLayers[slot] + 1u;
    if (blk >= config_.blocks) {
      throw std::invalid_argument("NemoChonk DFlash2 tap block out of range");
    }
    dflashTapBlocks_[slot] = blk;
  }
  DraftCheckpointLoader draftLoader(backend_, weightMemory_->storage(), dir, dflashLayout_);
  dflashWeights_ = loadDFlashDraftWeights(backend_, draftLoader, dflashLayout_);
  weightBytes_ += dflashWeights_.actualAllocatedBytes;
  dflashPlans_ = std::make_unique<ops::ExecutionPlans>(backend_.capabilities(), ops::Int8Activations::Off);
  dflash_ = std::make_unique<DFlashDraft>(dflashWeights_, backend_, *dflashPlans_, lmHead_, ops::DraftVocabulary{},
                                          ops::LogitFinishValues{0.0f, config_.vocab}, ops::StopTokens{2u});
  dflashStateTracker_ = std::make_shared<StateAllocationTracker>();
  hasDFlash_ = true;
  std::fprintf(stderr, "NemoChonk DFlash2 active: %s (%uL, %uQ/%uKV, block=%u, taps=%u, %.1f MiB)\n",
               dir.filename().c_str(), dflashLayout_.layers,
               dflashLayout_.attentionSize / dflashLayout_.attentionHeadDimension, dflashLayout_.kvHeads,
               dflashLayout_.queryRows, dflashLayout_.convTaps,
               static_cast<double>(dflashWeights_.actualAllocatedBytes) / (1024.0 * 1024.0));
}

void NemoChonkModel::loadVisionWeights() {
  encoder_.reset();
  visionImage_ = {};
  visionGguf_.reset();
  if (options_.maxImagePatches == 0u) return;

  const auto visionPath = findVisionGgufInDirectory(modelSourcePath_);
  if (!visionPath) {
    throw std::runtime_error("Pixtral vision requested (maxImagePatches=" + std::to_string(options_.maxImagePatches) +
                             ") but no mmproj GGUF found for " + modelSourcePath_.string());
  }

  visionGguf_ = std::make_unique<OpenGguf>(std::vector<std::filesystem::path>{*visionPath});
  const GgufFile &vf = visionGguf_->file();
  ops::PixtralWeights weights;
  auto specs = buildPixtralSpecs(&weights);
  uint64_t totalBytes = 0;
  auto tensors = validatePixtralTensors(vf, specs, &totalBytes);

  struct CopyItem final {
    uint32_t file = 0;
    uint32_t type = 0;
    uint64_t srcOffset = 0;
    uint64_t srcBytes = 0;
    uint64_t dstOffset = 0;
    uint64_t elems = 0;
    std::string name;
  };
  std::vector<CopyItem> items;
  items.reserve(specs.size());
  for (size_t i = 0; i < specs.size(); ++i) {
    const GgufTensor &t = *tensors[i];
    const uint64_t elemSize = (t.type == ggml::kF32) ? 4u : 2u;
    items.push_back({t.file, t.type, t.offset, specs[i].elems * elemSize, specs[i].offset, specs[i].elems,
                     specs[i].name});
  }

  const GgufFile *vfPtr = &vf;
  visionImage_ = weightMemory_->storage().loadBuffer(
      "NemoChonk Pixtral weights", totalBytes,
      [vfPtr, items = std::move(items)](std::span<uint8_t> dst, const metal::MetalBuffer &) {
        std::memset(dst.data(), 0, dst.size());
        std::vector<uint8_t> raw;
        for (const CopyItem &item : items) {
          uint16_t *dst16 = reinterpret_cast<uint16_t *>(dst.data() + item.dstOffset);
          raw.resize(item.srcBytes);
          vfPtr->source(item.file).readData(item.srcOffset, raw);
          if (item.type == ggml::kBF16) {
            std::memcpy(dst16, raw.data(), item.elems * sizeof(uint16_t));
          } else if (item.type == ggml::kF32) {
            for (uint64_t j = 0; j < item.elems; ++j) {
              uint32_t bits = 0;
              std::memcpy(&bits, raw.data() + j * 4u, sizeof(bits));
              const float v = std::bit_cast<float>(bits);
              if (!std::isfinite(v)) throw GgufError("non-finite value in Pixtral tensor " + item.name);
              dst16[j] = roundBfloat16(v);
            }
          } else if (item.type == ggml::kF16) {
            for (uint64_t j = 0; j < item.elems; ++j) {
              uint16_t bits = 0;
              std::memcpy(&bits, raw.data() + j * 2u, sizeof(bits));
              const float v = widenFloat16(bits);
              if (!std::isfinite(v)) throw GgufError("non-finite value in Pixtral tensor " + item.name);
              dst16[j] = roundBfloat16(v);
            }
          }
        }
      });

  for (const auto &spec : specs) {
    *spec.target = visionImage_.view(spec.offset, spec.elems * sizeof(uint16_t));
  }
  encoder_ = std::make_unique<ops::Pixtral>(backend_, std::move(weights), options_.maxImagePatches);
  weightBytes_ += visionImage_.allocatedBytes();
  std::fprintf(stderr, "NemoChonk Pixtral vision active: %s (%.1f MiB, arena %.1f MiB)\n",
               visionPath->filename().c_str(),
               static_cast<double>(visionImage_.allocatedBytes()) / (1024.0 * 1024.0),
               static_cast<double>(encoder_->arenaBytes()) / (1024.0 * 1024.0));
}

void NemoChonkModel::loadMtpWeights() {
  hasMtp_ = false;
  if (!options_.enableMtp) return;
  const auto mtpPath = findMtpGgufInDirectory(modelSourcePath_);
  if (!mtpPath) return;

  try {
    auto source = std::make_unique<WeightSource>(*mtpPath);
    const GgufFile mf(*source);
    const std::string p = "blk.40.";
    if (!mf.find(p + "nextn.eh_proj.weight")) {
      logWarning("NemoChonk MTP skipped (missing blk.40.nextn.eh_proj.weight in ", mtpPath->filename().string(), ")");
      return;
    }

    ImagePacker lp;
    const auto enormS = lp.addCopy(mf, mf.require(p + "nextn.enorm.weight"));
    const auto hnormS = lp.addCopy(mf, mf.require(p + "nextn.hnorm.weight"));
    const auto sharedHeadNormS = lp.addCopy(mf, mf.require(p + "nextn.shared_head_norm.weight"));
    const GgufTensor &ehT = mf.require(p + "nextn.eh_proj.weight");
    const std::array<const GgufTensor *, 1> ehSrc{&ehT};
    const auto ehProjS = lp.addRepack(mf, ehSrc);

    const auto attnNormS = lp.addCopy(mf, mf.require(p + "attn_norm.weight"));
    const GgufTensor &wq = mf.require(p + "attn_q.weight");
    const GgufTensor &wk = mf.require(p + "attn_k.weight");
    const GgufTensor &wv = mf.require(p + "attn_v.weight");
    const std::array<const GgufTensor *, 3> qkvSrc{&wq, &wk, &wv};
    const auto dsaQkvS = lp.addRepack(mf, qkvSrc);

    const GgufTensor &woT = mf.require(p + "attn_output.weight");
    const std::array<const GgufTensor *, 1> woSrc{&woT};
    const auto dsaWoS = lp.addRepack(mf, woSrc);

    const GgufTensor &iqbT = mf.require(p + "indexer.attn_q_b.weight");
    const std::array<const GgufTensor *, 1> iqbSrc{&iqbT};
    const auto idxQBS = lp.addRepack(mf, iqbSrc);

    const GgufTensor &ikT = mf.require(p + "indexer.attn_k.weight");
    const std::array<const GgufTensor *, 1> ikSrc{&ikT};
    const auto idxKS = lp.addRepack(mf, ikSrc);

    const GgufTensor &ipT = mf.require(p + "indexer.proj.weight");
    const auto idxProjS = lp.addCopy(mf, ipT, uint64_t{8} * config_.hidden * sizeof(float));
    const auto idxQNormWS = lp.addCopy(mf, mf.require(p + "indexer.q_norm.weight"));
    const auto idxQNormBS = lp.addCopy(mf, mf.require(p + "indexer.q_norm.bias"));
    const auto idxKNormWS = lp.addCopy(mf, mf.require(p + "indexer.k_norm.weight"));
    const auto idxKNormBS = lp.addCopy(mf, mf.require(p + "indexer.k_norm.bias"));

    const auto ffnNormS = lp.addCopy(mf, mf.require(p + "ffn_norm.weight"));
    const auto preExpNormS = lp.addCopy(mf, mf.require(p + "ffn_pre_exp_norm.weight"));
    const auto routedNormS = lp.addCopy(mf, mf.require(p + "ffn_routed_norm.weight"));
    const auto expProbsBS = lp.addCopy(mf, mf.require(p + "exp_probs_b.bias"));
    const auto routerS = lp.addCopy(mf, mf.require(p + "ffn_gate_inp.weight"));

    const GgufTensor &ldT = mf.require(p + "ffn_latent_down.weight");
    const GgufTensor &luT = mf.require(p + "ffn_latent_up.weight");
    const GgufTensor &suT = mf.require(p + "ffn_up_shexp.weight");
    const GgufTensor &sdT = mf.require(p + "ffn_down_shexp.weight");
    const GgufTensor &ueT = mf.require(p + "ffn_up_exps.weight");
    const GgufTensor &deT = mf.require(p + "ffn_down_exps.weight");
    const std::array<const GgufTensor *, 1> ldSrc{&ldT}, luSrc{&luT}, suSrc{&suT}, sdSrc{&sdT},
        ueSrc{&ueT}, deSrc{&deT};
    const auto latDownS = lp.addRepack(mf, ldSrc);
    const auto latUpS = lp.addRepack(mf, luSrc);
    const auto shUpS = lp.addRepack(mf, suSrc);
    const auto shDownS = lp.addRepack(mf, sdSrc);
    const auto upExpsS = lp.addRepack(mf, ueSrc);
    const auto downExpsS = lp.addRepack(mf, deSrc);

    mtp_.image = lp.finalize(backend_, weightMemory_->storage(), "nemochonk/mtp-blk40");
    // TensorRows borrows the open file for restores. The parsed header can go.
    mtpSource_ = std::move(source);
    weightBytes_ += mtp_.image.allocatedBytes();

    const auto viewC = [&](const ImagePacker::CopySlice &s) {
      return backend_.view(mtp_.image, s.offset, s.bytes);
    };
    mtp_.enorm = viewC(enormS);
    mtp_.hnorm = viewC(hnormS);
    mtp_.sharedHeadNorm = viewC(sharedHeadNormS);
    mtp_.ehProj = projectionOf(backend_, mtp_.image, ehProjS);
    mtp_.attnNorm = viewC(attnNormS);
    mtp_.dsaQkv = projectionOf(backend_, mtp_.image, dsaQkvS);
    mtp_.dsaWo = projectionOf(backend_, mtp_.image, dsaWoS);
    mtp_.indexerQB = projectionOf(backend_, mtp_.image, idxQBS);
    mtp_.indexerK = projectionOf(backend_, mtp_.image, idxKS);
    mtp_.indexerProj = ops::QuantizedSegment::floats(8, config_.hidden, viewC(idxProjS));
    mtp_.idxQNormW = viewC(idxQNormWS);
    mtp_.idxQNormB = viewC(idxQNormBS);
    mtp_.idxKNormW = viewC(idxKNormWS);
    mtp_.idxKNormB = viewC(idxKNormBS);
    mtp_.ffnNorm = viewC(ffnNormS);
    mtp_.ffnPreExpNorm = viewC(preExpNormS);
    mtp_.ffnRoutedNorm = viewC(routedNormS);
    mtp_.expProbsB = viewC(expProbsBS);
    mtp_.router = ops::QuantizedSegment::floats(config_.experts, config_.hidden, viewC(routerS));
    mtp_.latentDown = projectionOf(backend_, mtp_.image, latDownS);
    mtp_.latentUp = projectionOf(backend_, mtp_.image, latUpS);
    mtp_.sharedUp = projectionOf(backend_, mtp_.image, shUpS);
    mtp_.sharedDown = projectionOf(backend_, mtp_.image, shDownS);
    mtp_.routedUp = segmentOf(backend_, mtp_.image, upExpsS);
    mtp_.routedDown = segmentOf(backend_, mtp_.image, downExpsS);

    std::vector<metal::MetalBuffer> planes{
        mtp_.routedUp.plane0, mtp_.routedUp.plane1Slot(), mtp_.routedUp.meta,
        mtp_.routedUp.plane0, mtp_.routedUp.plane1Slot(), mtp_.routedUp.meta,
        mtp_.routedDown.plane0, mtp_.routedDown.plane1Slot(), mtp_.routedDown.meta};
    mtp_.expertChunks = ops::ExpertChunks::of(std::move(planes), config_.experts, config_.experts,
                                              config_.experts, mtp_.routedUp, mtp_.routedUp, mtp_.routedDown);
    hasMtp_ = true;
    std::fprintf(stderr, "NemoChonk MTP predictor active: %s (%.1f MiB)\n", mtpPath->filename().c_str(),
                 double(mtp_.image.allocatedBytes()) / (1024.0 * 1024.0));
    std::fflush(stderr);
  } catch (const std::exception &e) {
    logWarning("NemoChonk MTP disabled (", e.what(), ")");
    mtp_ = MtpWeights{};
    hasMtp_ = false;
  }
}

void NemoChonkModel::initProxy() {
  const ProxyLayout layout(options_.lanes);
  auto work = backend_.allocateBuffer(layout.workspace, metal::BufferStorage::Shared, "nemochonk/proxy-work");
  scratchBytes_ += work.allocatedBytes();
  proxy_.pairs = work.view(0, layout.pairs);
  proxy_.scratch = work.view(layout.pairs, layout.scratch);
  proxy_.dist = work.view(layout.pairs + layout.scratch, options_.lanes * 3 * sizeof(TextProxySampleDist));

  // WeightImages restores in load order, after the Q8 planes are resident.
  auto image = weightMemory_->storage().loadBuffer("nemochonk/proxy", layout.image,
      [this, layout](std::span<uint8_t>, const metal::MetalBuffer &buffer) {
        ops::resident::TextProxyBuffers b;
        layout.bind(b, buffer);
        b.pairs = proxy_.pairs;
        std::memset(b.ids.contents(), 0xff, b.ids.sizeBytes());
        metal::CommandGraph graph;
        ops::resident::addProxyPack(graph, lmHead_, b, TEXT_PROXY_BASE_ROWS, true);
        static_cast<void>(backend_.submitCommandAsync(graph.command()).wait());
      });
  layout.bind(proxy_, image);
  weightBytes_ += image.allocatedBytes();
  useProxy_ = true;
}

void NemoChonkModel::ProxyRing::note(std::span<const uint32_t> tokens) {
  for (uint32_t tok : tokens) {
    if (tok < TEXT_PROXY_BASE_ROWS || tok >= vocabulary) continue;
    if (std::find(ids.begin(), ids.begin() + count, tok) != ids.begin() + count) continue;
    ids[cursor] = tok;
    cursor = (cursor + 1u) % TEXT_PROXY_CTX_ROWS;
    count = std::min(count + 1u, TEXT_PROXY_CTX_ROWS);
  }
}

void NemoChonkModel::seedDraftVocabulary(std::span<const uint32_t> tokens, uint32_t lane) {
  auto &ring = lanes_.at(lane).ring;
  ring = {};
  if (useProxy_) ring.note(tokens.last(std::min<size_t>(tokens.size(), 16384u)));
}

void NemoChonkModel::stageProxy(metal::CommandGraph &graph, std::span<const NemoDecodeLane> batch,
                                TextProxyParams &params) {
  auto *pairs = static_cast<uint32_t *>(proxy_.pairs.contents());
  const auto *packed = static_cast<const uint32_t *>(proxy_.ids.contents());
  uint32_t count = 0;
  for (const auto &in : batch) {
    if (!in.mtpDepth) continue;
    // Include the anchor now, but commit it only if verification accepts it.
    auto ring = lanes_[in.lane].ring;
    ring.note(in.tokens);
    params.row[in.lane].active = TEXT_PROXY_BASE_ROWS + ring.count;
    for (uint32_t i = 0; i < ring.count; ++i) {
      const uint row = TEXT_PROXY_BASE_ROWS + in.lane * TEXT_PROXY_CTX_ROWS + i;
      if (packed[row] == ring.ids[i]) continue;
      pairs[2 * count] = row;
      pairs[2 * count + 1] = ring.ids[i];
      ++count;
    }
  }
  if (count) ops::resident::addProxyPack(graph, lmHead_, proxy_, count, false);
}

void NemoChonkModel::allocateStateAndScratch() {
  const auto allocState = [&](uint64_t bytes, const std::string &label) {
    metal::MetalBuffer b = backend_.allocateBuffer(bytes, metal::BufferStorage::Shared, label);
    stateBytes_ += b.allocatedBytes();
    return b;
  };
  const auto allocScratch = [&](uint64_t bytes, const std::string &label) {
    metal::MetalBuffer b = backend_.allocateBuffer(std::max<uint64_t>(bytes, 256),
                                                   metal::BufferStorage::Shared, label);
    scratchBytes_ += b.allocatedBytes();
    return b;
  };

  const uint32_t convChannels = config_.ssmHeads * (config_.ssmKeyDim +
                                                    config_.householder * (config_.ssmKeyDim + config_.ssmValDim));
  const uint32_t qkvgStride = convChannels + config_.ssmInner;

  for (size_t i = 0; i < gdpVerifySnaps_.size(); ++i) {
    const uint64_t convBytes = uint64_t{config_.ssmConvK - 1} * convChannels * sizeof(float);
    const uint64_t ssmBytes = uint64_t{config_.ssmHeads} * config_.ssmValDim * config_.ssmKeyDim * sizeof(float);
    for (auto &lane : lanes_) {
      lane.gdp[i].convState = allocState(convBytes, "nemochonk/gdp-conv-state-" + std::to_string(i));
      lane.gdp[i].ssmState = allocState(ssmBytes, "nemochonk/gdp-ssm-state-" + std::to_string(i));
    }
    gdpVerifySnaps_[i].convSnaps =
        allocScratch(uint64_t{NEMO_MAX_VERIFY_ROWS} * convBytes, "nemochonk/gdp-verify-conv-" + std::to_string(i));
    gdpVerifySnaps_[i].ssmSnaps =
        allocScratch(uint64_t{NEMO_MAX_VERIFY_ROWS} * ssmBytes, "nemochonk/gdp-verify-ssm-" + std::to_string(i));
  }
  // Allocate KV directly on Shared Metal storage (independent of WeightImages) so
  // idle-release never invalidates cached KV pages while GDP snapshots stay live.
  const bool kvBf16 = (options_.kvFormat == NemoKvFormat::BFloat16);
  for (size_t i = 0; i < dsaStates_.size(); ++i) {
    if (kvBf16) {
      dsaStates_[i].kCache = allocState(uint64_t{totalPositions_} * config_.headDim * sizeof(uint16_t),
                                        "nemochonk/dsa-k-cache-" + std::to_string(i));
      dsaStates_[i].vCache = allocState(uint64_t{totalPositions_} * config_.headDim * sizeof(uint16_t),
                                        "nemochonk/dsa-v-cache-" + std::to_string(i));
      dsaStates_[i].ikCache = allocState(uint64_t{totalPositions_} * config_.idxDim * sizeof(uint16_t),
                                         "nemochonk/dsa-ik-cache-" + std::to_string(i));
    } else {
      const uint64_t kvBlocks = config_.headDim / 128u;
      dsaStates_[i].kCache = allocState(uint64_t{totalPositions_} * config_.headDim,
                                        "nemochonk/dsa-k-cache-" + std::to_string(i));
      dsaStates_[i].kScales = allocState(uint64_t{totalPositions_} * kvBlocks,
                                         "nemochonk/dsa-k-scales-" + std::to_string(i));
      dsaStates_[i].vCache = allocState(uint64_t{totalPositions_} * config_.headDim,
                                        "nemochonk/dsa-v-cache-" + std::to_string(i));
      dsaStates_[i].vScales = allocState(uint64_t{totalPositions_} * kvBlocks,
                                         "nemochonk/dsa-v-scales-" + std::to_string(i));
      dsaStates_[i].ikCache = allocState(uint64_t{totalPositions_} * config_.idxDim,
                                         "nemochonk/dsa-ik-cache-" + std::to_string(i));
      dsaStates_[i].ikScales = allocState(uint64_t{totalPositions_},
                                          "nemochonk/dsa-ik-scales-" + std::to_string(i));
    }
  }

  // Allocate MTP BF16 KV cache (1 layer) when companion blk.40 is loaded.
  if (hasMtp_) {
    mtpState_.kCache = allocState(uint64_t{totalPositions_} * config_.headDim * sizeof(uint16_t),
                                  "nemochonk/mtp-k-cache");
    mtpState_.vCache = allocState(uint64_t{totalPositions_} * config_.headDim * sizeof(uint16_t),
                                  "nemochonk/mtp-v-cache");
    mtpState_.ikCache = allocState(uint64_t{totalPositions_} * config_.idxDim * sizeof(uint16_t),
                                   "nemochonk/mtp-ik-cache");
  }

  // Compute maximum storage rows and LinearScratch across all projections at decode (1) and prefill (maxChunk).
  const uint32_t maxChunk = options_.maxChunkRows;
  uint32_t maxStoreRows = maxChunk;
  ops::LinearScratchSize linSz{};
  const auto accountProj = [&](const ops::Projection &proj, bool includePrefill) {
    const ops::ProjectionShape sh = proj.shape();
    maxStoreRows = std::max(maxStoreRows, linearDecode_.storageRows(1, sh));
    auto scalar = linearDecode_.scratchSize(sh, 1);
    if (options_.lanes > 1) scalar.partials *= NEMO_MAX_VERIFY_ROWS;
    linSz.include(scalar);
    if (includePrefill) {
      maxStoreRows = std::max(maxStoreRows, linearPrefill_.storageRows(maxChunk, sh));
      linSz.include(linearPrefill_.scratchSize(sh, maxChunk));
      linSz.include(linearPrefill_.prefillSplitScratchSize(sh, maxChunk));
    }
  };
  const ops::ProjectionShape lmSh = lmHead_.shape();
  maxStoreRows = std::max(maxStoreRows, linearDecode_.storageRows(1, lmSh));
  accountProj(lmHead_, false);
  uint32_t lmRows = linearDecode_.storageRows(1, lmSh);
  for (uint32_t r = 2; r <= NEMO_MAX_VERIFY_ROWS; ++r) {
    const uint32_t sr = linearPrefill_.storageRows(r, lmSh);
    maxStoreRows = std::max(maxStoreRows, sr);
    lmRows = std::max(lmRows, sr);
    linSz.include(linearPrefill_.scratchSize(lmSh, r));
    linSz.include(linearPrefill_.prefillSplitScratchSize(lmSh, r));
  }
  for (const LayerWeights &l : layers_) {
    if (!l.isDsa) {
      accountProj(l.qkvg, true);
      accountProj(l.ba, true);
      accountProj(l.wo, true);
    } else {
      accountProj(l.dsaQkv, true);
      accountProj(l.dsaWo, true);
      accountProj(l.indexerQB, true);
      accountProj(l.indexerK, true);
    }
    if (l.hasDenseFfn) {
      accountProj(l.ffnUp, true);
      accountProj(l.ffnDown, true);
    }
    if (l.hasMoe) {
      accountProj(l.latentDown, true);
      accountProj(l.latentUp, true);
      accountProj(l.sharedUp, true);
      accountProj(l.sharedDown, true);
    }
  }
  if (hasMtp_) {
    accountProj(mtp_.ehProj, true);
    accountProj(mtp_.dsaQkv, true);
    accountProj(mtp_.dsaWo, true);
    accountProj(mtp_.indexerQB, true);
    accountProj(mtp_.indexerK, true);
    accountProj(mtp_.latentDown, true);
    accountProj(mtp_.latentUp, true);
    accountProj(mtp_.sharedUp, true);
    accountProj(mtp_.sharedDown, true);
  }

  const uint32_t numLanes = options_.lanes;
  dflashHeadStorageRows_ = lmRows;
  uint32_t dflashDecodeStorageRows = 0;
  uint32_t dflashPrefillStorageRows = 0;
  uint32_t dflashPendingStorageRows = 0;
  ops::LinearScratchSize dflashDecScratch{};
  ops::LinearScratchSize dflashPreScratch{};
  ops::DraftAttentionWorkspace dflashMaxAttnWs{};
  if (hasDFlash_) {
    const auto af4g64Shape = [](uint32_t out, uint32_t in) {
      return ops::Projection(out, in,
                             ops::BlockWeights{{ops::QuantizedSegment::planes(GGUF_FMT_AF4G64, out, in, {}, {}, {})}})
          .shape();
    };
    const auto &dl = dflashLayout_;
    const std::array<ops::ProjectionShape, 6> decodeShapes = {
        af4g64Shape(dl.dynamicSize, dl.hiddenSize),   af4g64Shape(dl.qkvSize, dl.hiddenSize),
        af4g64Shape(dl.hiddenSize, dl.attentionSize), af4g64Shape(dl.intermediateSize, dl.hiddenSize),
        af4g64Shape(dl.hiddenSize, dl.intermediateSize), af4g64Shape(dl.selectorRank, dl.hiddenSize)};
    const std::array<ops::ProjectionShape, 2> contextShapes = {
        af4g64Shape(dl.hiddenSize, dl.targetHiddenSize()), af4g64Shape(dl.contextKvSize(), dl.hiddenSize)};
    const uint32_t qRows = dl.queryRows;
    dflashDecodeStorageRows = numLanes * qRows;
    dflashHeadStorageRows_ = std::max(lmRows, numLanes * SPLASH_DRAFT_QUERY_ROWS);
    for (uint32_t l = 1; l <= numLanes; ++l) {
      const uint32_t layerRows = l * qRows;
      const uint32_t headRows = l * SPLASH_DRAFT_QUERY_ROWS;
      dflashHeadStorageRows_ =
          std::max(dflashHeadStorageRows_, dflashPlans_->decodeLinear().storageRows(headRows, lmSh));
      dflashDecodeStorageRows = std::max(dflashDecodeStorageRows, dflashHeadStorageRows_);
      for (size_t s = 0; s < decodeShapes.size(); ++s) {
        const uint32_t r = (s + 1 == decodeShapes.size()) ? headRows : layerRows;
        dflashDecodeStorageRows =
            std::max(dflashDecodeStorageRows, dflashPlans_->draftLinear().storageRows(r, decodeShapes[s]));
      }
      const auto ws = dflashPlans_->draftAttention(dl.attentionShape(), l).workspace();
      dflashMaxAttnWs.convolutionBytes = std::max(dflashMaxAttnWs.convolutionBytes, ws.convolutionBytes);
      dflashMaxAttnWs.qkvBytes = std::max(dflashMaxAttnWs.qkvBytes, ws.qkvBytes);
      dflashMaxAttnWs.groupedQueriesBytes = std::max(dflashMaxAttnWs.groupedQueriesBytes, ws.groupedQueriesBytes);
      dflashMaxAttnWs.queryKeysBytes = std::max(dflashMaxAttnWs.queryKeysBytes, ws.queryKeysBytes);
      dflashMaxAttnWs.queryValuesBytes = std::max(dflashMaxAttnWs.queryValuesBytes, ws.queryValuesBytes);
    }
    dflashDecScratch.include(dflashPlans_->decodeLinear().scratchSize(lmSh, numLanes * SPLASH_DRAFT_QUERY_ROWS));
    for (size_t s = 0; s < decodeShapes.size(); ++s) {
      const uint32_t maxR = (s + 1 == decodeShapes.size()) ? (numLanes * SPLASH_DRAFT_QUERY_ROWS) : (numLanes * qRows);
      dflashDecScratch.include(dflashPlans_->draftLinear().scratchSize(decodeShapes[s], maxR));
    }
    constexpr uint32_t kPrefillBudget = ExecutionLimits::prefillTokenBudget;
    dflashPrefillStorageRows = kPrefillBudget;
    for (const auto &sh : contextShapes) {
      dflashPreScratch.include(dflashPlans_->draftLinear().scratchSize(sh, kPrefillBudget));
      dflashPrefillStorageRows =
          std::max(dflashPrefillStorageRows, dflashPlans_->draftLinear().storageRows(kPrefillBudget, sh));
    }
    dflashPendingStorageRows = std::max<uint32_t>(numLanes * NEMO_MAX_VERIFY_ROWS, 64u);
    for (uint32_t r = 1; r <= numLanes * NEMO_MAX_VERIFY_ROWS; ++r) {
      for (const auto &sh : contextShapes) {
        dflashPendingStorageRows =
            std::max(dflashPendingStorageRows, dflashPlans_->draftLinear().storageRows(r, sh));
      }
    }
  }

  tokensBuf_ = allocScratch(uint64_t{maxChunk} * sizeof(uint32_t), "nemochonk/tokens");
  for (auto &lane : lanes_) lane.pages = allocScratch(uint64_t{totalPages_} * sizeof(uint32_t), "nemochonk/page-table");
  streams_ = allocScratch(uint64_t{maxChunk} * 3 * config_.hidden * sizeof(float), "nemochonk/streams");
  normOut_ = allocScratch(uint64_t{maxStoreRows} * config_.hidden * sizeof(uint16_t), "nemochonk/norm-out");
  shortcutOut_ = allocScratch(uint64_t{maxStoreRows} * config_.hidden * sizeof(uint16_t), "nemochonk/shortcut-out");
  subUpdate_ = allocScratch(uint64_t{maxStoreRows} * config_.hidden * sizeof(uint16_t), "nemochonk/sub-update");
  routedOut_ = allocScratch(uint64_t{maxStoreRows} * config_.hidden * sizeof(uint16_t), "nemochonk/routed-out");
  lastNormOut_ = allocScratch(uint64_t{std::max(lmRows, 8u)} * config_.hidden * sizeof(uint16_t), "nemochonk/last-norm");
  logitsF32_ = allocScratch(uint64_t{std::max(lmRows, dflashHeadStorageRows_)} * config_.vocab * sizeof(float),
                            "nemochonk/logits-f32");
  argmaxBuf_ = allocScratch(uint64_t{NEMO_MAX_VERIFY_ROWS} * kArgmaxGroups * sizeof(NemoArgmaxPartial),
                            "nemochonk/argmax");

  // GDP scratch.
  qkvg_ = allocScratch(uint64_t{maxStoreRows} * qkvgStride * sizeof(uint16_t), "nemochonk/gdp-qkvg");
  ba_ = allocScratch(uint64_t{maxStoreRows} * 128 * sizeof(uint16_t), "nemochonk/gdp-ba");
  convOut_ = allocScratch(uint64_t{maxChunk} * convChannels * sizeof(float), "nemochonk/gdp-conv-out");
  gdpBeta_ = allocScratch(uint64_t{maxChunk} * config_.householder * config_.ssmHeads * sizeof(float), "nemochonk/gdp-beta");
  gdpDecay_ = allocScratch(uint64_t{maxChunk} * config_.ssmHeads * sizeof(float), "nemochonk/gdp-decay");
  gdpOutF32_ = allocScratch(uint64_t{maxChunk} * config_.ssmInner * sizeof(float), "nemochonk/gdp-out-f32");
  gdpGated_ = allocScratch(uint64_t{maxStoreRows} * config_.ssmInner * sizeof(uint16_t), "nemochonk/gdp-gated");

  // DSA scratch.
  const uint32_t dsaQkvCols = config_.attnHeads * config_.headDim + 2 * config_.headDim;
  dsaQkv_ = allocScratch(uint64_t{maxStoreRows} * dsaQkvCols * sizeof(uint16_t), "nemochonk/dsa-qkv");
  dsaIqIn_ = allocScratch(uint64_t{maxStoreRows} * config_.hidden * sizeof(uint16_t), "nemochonk/dsa-iq-in");
  dsaIq_ = allocScratch(uint64_t{maxStoreRows} * config_.idxHeads * config_.idxDim * sizeof(uint16_t), "nemochonk/dsa-iq");
  dsaIkRaw_ = allocScratch(uint64_t{maxStoreRows} * config_.idxDim * sizeof(uint16_t), "nemochonk/dsa-ik-raw");
  dsaIw_ = allocScratch(uint64_t{maxChunk} * 8 * sizeof(float), "nemochonk/dsa-iw");
  dsaScores_ = allocScratch(uint64_t{std::min(maxChunk, kScoreRows)} * totalPositions_ * sizeof(float),
                            "nemochonk/dsa-scores");
  dsaTopkScratch_ = allocScratch(uint64_t{NEMO_MAX_VERIFY_ROWS} * 2180u * sizeof(uint32_t), "nemochonk/dsa-topk-scratch");
  std::memset(dsaTopkScratch_.contents(), 0, dsaTopkScratch_.sizeBytes());
  dsaTopk_ = allocScratch(uint64_t{maxChunk} * config_.idxTopK * sizeof(uint32_t), "nemochonk/dsa-topk");
  const uint64_t maxDecodePartialSlots = uint64_t{kDsaDecodeRowCutoff} * kMaxDecodeSplits * config_.attnHeads;
  dsaPartialM_ = allocScratch(maxDecodePartialSlots * sizeof(float), "nemochonk/dsa-partial-m");
  dsaPartialL_ = allocScratch(maxDecodePartialSlots * sizeof(float), "nemochonk/dsa-partial-l");
  dsaPartialO_ = allocScratch(maxDecodePartialSlots * config_.headDim * sizeof(float), "nemochonk/dsa-partial-o");
  dsaAttnOut_ = allocScratch(uint64_t{maxStoreRows} * config_.attnHeads * config_.headDim * sizeof(uint16_t),
                             "nemochonk/dsa-attn-out");

  // Dense FFN & MoE scratch.
  const uint32_t maxInter = std::max(config_.denseFfn, config_.moeExpertFfn);
  denseInter_ = allocScratch(uint64_t{maxStoreRows} * maxInter * sizeof(uint16_t), "nemochonk/dense-inter");
  moeLatent_ = allocScratch(uint64_t{maxStoreRows} * config_.moeLatent * sizeof(uint16_t), "nemochonk/moe-latent");
  moeRouted_ = allocScratch(uint64_t{maxStoreRows} * config_.moeLatent * sizeof(uint16_t), "nemochonk/moe-routed");
  moeNormed_ = allocScratch(uint64_t{maxStoreRows} * config_.moeLatent * sizeof(uint16_t), "nemochonk/moe-normed");
  zeroLatent_ = allocScratch(uint64_t{maxChunk} * config_.moeLatent * sizeof(uint16_t), "nemochonk/moe-zero-latent");
  std::memset(zeroLatent_.contents(), 0, zeroLatent_.sizeBytes());
  zeroHidden_ = allocScratch(uint64_t{maxStoreRows} * config_.hidden * sizeof(uint16_t), "nemochonk/zero-hidden");
  std::memset(zeroHidden_.contents(), 0, zeroHidden_.sizeBytes());

  const uint64_t maxRoutes = uint64_t{maxChunk} * config_.expertsPerToken;
  const uint32_t maxTileRows = 32;
  const uint32_t maxTiles = static_cast<uint32_t>(std::min<uint64_t>(maxRoutes / 8 + config_.experts, maxRoutes));
  const uint64_t matmulRows = maxRoutes + maxTileRows - 1;
  const uint64_t scoreBytes = uint64_t{maxChunk} * SPLASH_MOE_WIDE_EXPERT_SLOTS * sizeof(float);
  const uint64_t groupedInBytes = std::max(scoreBytes, matmulRows * config_.moeLatent * sizeof(uint16_t));

  moeScratch_.selectedExperts = allocScratch(maxRoutes * sizeof(uint32_t), "nemochonk/moe-selected");
  moeScratch_.routingWeights = allocScratch(maxRoutes * sizeof(float), "nemochonk/moe-weights");
  moeScratch_.tileDescriptors = allocScratch(uint64_t{maxTiles} * sizeof(MoeTileDescriptor), "nemochonk/moe-tiles");
  moeScratch_.tileCount = allocScratch(sizeof(MoeTileCount), "nemochonk/moe-tile-count");
  moeScratch_.groupedRoutes = allocScratch(maxRoutes * sizeof(uint32_t), "nemochonk/moe-grouped-routes");
  moeScratch_.routeRows = allocScratch(maxRoutes * sizeof(uint32_t), "nemochonk/moe-route-rows");
  moeScratch_.expertSlots = allocScratch(uint64_t{config_.experts} * sizeof(uint32_t), "nemochonk/moe-expert-slots");
  moeScratch_.groupedInput = allocScratch(groupedInBytes, "nemochonk/moe-grouped-input");
  moeScratch_.expertIntermediate = allocScratch(matmulRows * config_.moeExpertFfn * sizeof(uint16_t),
                                                "nemochonk/moe-intermediate");
  moeScratch_.expertOutput = allocScratch(maxRoutes * config_.moeLatent * sizeof(uint16_t), "nemochonk/moe-output");

  linearScratch_.input = allocScratch(linSz.input, "nemochonk/lin-input");
  linearScratch_.sums = allocScratch(linSz.sums, "nemochonk/lin-sums");
  linearScratch_.partials = allocScratch(linSz.partials, "nemochonk/lin-partials");
  linearScratch_.counters = allocScratch(linSz.counters, "nemochonk/lin-counters");
  std::memset(linearScratch_.counters.contents(), 0, linearScratch_.counters.sizeBytes());

  if (hasMtp_ || hasDFlash_) {
    prefillReadouts_ = allocScratch(uint64_t{maxStoreRows + lmRows} * config_.hidden * sizeof(uint16_t),
                                    "nemochonk/prefill-readouts");
  }
  if (hasMtp_) {
    for (auto &lane : lanes_) lane.prevReadout = allocState(uint64_t{config_.hidden} * sizeof(uint16_t), "nemochonk/prev-readout");
    mtpEmb_ = allocScratch(uint64_t{maxStoreRows} * config_.hidden * sizeof(uint16_t), "nemochonk/mtp-emb");
    mtpPair_ = allocScratch(uint64_t{maxStoreRows} * 2u * config_.hidden * sizeof(uint16_t), "nemochonk/mtp-pair");
    mtpResid_ = allocScratch(uint64_t{maxStoreRows} * config_.hidden * sizeof(uint16_t), "nemochonk/mtp-resid");
    mtpHeadOut_ = allocScratch(uint64_t{NEMO_MAX_VERIFY_ROWS} * config_.hidden * sizeof(uint16_t),
                               "nemochonk/mtp-head-out");
    mtpCacheTokens_ = allocScratch(uint64_t{maxChunk} * sizeof(uint32_t), "nemochonk/mtp-cache-tokens");
    mtpCacheHidden_ = allocScratch(uint64_t{maxChunk} * config_.hidden * sizeof(uint16_t),
                                   "nemochonk/mtp-cache-hidden");
  }
  if (hasDFlash_) {
    const auto allocLinScratch = [&](const ops::LinearScratchSize &sz, const std::string &prefix) {
      ops::LinearScratch s{};
      const auto a = [&](uint64_t bytes, const char *suffix) -> metal::MetalBuffer {
        if (!bytes) return {};
        metal::MetalBuffer b = allocScratch(bytes, prefix + "-" + suffix);
        std::memset(b.contents(), 0, bytes);
        return b;
      };
      s.input = a(sz.input, "in");
      s.sums = a(sz.sums, "sums");
      s.partials = a(sz.partials, "part");
      s.counters = a(sz.counters, "cnt");
      s.rotated = a(sz.rotated, "rot");
      s.loraDown = a(sz.loraDown, "ld");
      s.loraRows = a(sz.loraRows, "lr");
      return s;
    };
    const auto &dl = dflashLayout_;
    const uint64_t ds = dflashDecodeStorageRows;
    const uint64_t ps = dflashPrefillStorageRows;
    const uint64_t tapRowBytes = uint64_t{dl.targetHiddenSize()} * sizeof(uint16_t);
    dflashDecode_.linearScratch = allocLinScratch(dflashDecScratch, "nemochonk/dflash-dec");
    dflashDecode_.hidden[0] = allocScratch(ds * dl.hiddenSize * 2u, "nemochonk/dflash-h0");
    dflashDecode_.hidden[1] = allocScratch(ds * dl.hiddenSize * 2u, "nemochonk/dflash-h1");
    dflashDecode_.normalized = allocScratch(ds * dl.hiddenSize * 2u, "nemochonk/dflash-norm");
    dflashDecode_.dynamic = allocScratch(ds * dl.dynamicSize * 2u, "nemochonk/dflash-dyn");
    dflashDecode_.convolved =
        allocScratch(std::max(dflashMaxAttnWs.convolutionBytes, ds * dl.hiddenSize * 2u), "nemochonk/dflash-conv");
    dflashDecode_.proposalQkv =
        allocScratch(std::max(dflashMaxAttnWs.qkvBytes, ds * dl.qkvSize * 2u), "nemochonk/dflash-qkv");
    dflashDecode_.attention =
        allocScratch(std::max(dflashMaxAttnWs.groupedQueriesBytes, ds * dl.attentionSize * 2u), "nemochonk/dflash-attn");
    dflashDecode_.projected = allocScratch(ds * dl.hiddenSize * 2u, "nemochonk/dflash-proj");
    dflashDecode_.residual = allocScratch(ds * dl.hiddenSize * 2u, "nemochonk/dflash-res");
    dflashDecode_.intermediate = allocScratch(ds * dl.intermediateSize * 2u, "nemochonk/dflash-inter");
    dflashDecode_.finalHidden = allocScratch(ds * dl.hiddenSize * 2u, "nemochonk/dflash-final");
    dflashDecode_.logits = logitsF32_;
    dflashDecode_.selectorHidden = allocScratch(ds * dl.selectorRank * 2u, "nemochonk/dflash-selh");
    dflashDecode_.queryKeys = allocScratch(dflashMaxAttnWs.queryKeysBytes, "nemochonk/dflash-qk");
    dflashDecode_.queryValues = allocScratch(dflashMaxAttnWs.queryValuesBytes, "nemochonk/dflash-qv");
    const uint64_t decRopeBytes = uint64_t{numLanes} * SPLASH_TARGET_VERIFY_ROWS * SPLASH_DRAFT_ROPE_PAIRS * 4u;
    dflashDecode_.ropeCos = allocScratch(decRopeBytes, "nemochonk/dflash-dec-cos");
    dflashDecode_.ropeSin = allocScratch(decRopeBytes, "nemochonk/dflash-dec-sin");
    const ops::ProjectionShape interSh =
        ops::Projection(dl.intermediateSize, dl.hiddenSize,
                        ops::BlockWeights{{ops::QuantizedSegment::planes(GGUF_FMT_AF4G64, dl.intermediateSize,
                                                                         dl.hiddenSize, {}, {}, {})}})
            .shape();
    const uint64_t gateBytes =
        std::max(dflashPlans_->gateUpWorkspace(interSh, numLanes * dl.queryRows), ds * dl.intermediateSize * 2u);
    dflashDecode_.gateScratch = allocScratch(gateBytes, "nemochonk/dflash-gate");
    dflashDecode_.persistentKeys.resize(dl.layers);
    dflashDecode_.persistentValues.resize(dl.layers);

    constexpr uint32_t kPrefillBudget = ExecutionLimits::prefillTokenBudget;
    dflashPrefill_.linearScratch = allocLinScratch(dflashPreScratch, "nemochonk/dflash-pre");
    dflashPrefill_.projected = allocScratch(ps * dl.hiddenSize * 2u, "nemochonk/dflash-pre-proj");
    dflashPrefill_.hidden = allocScratch(ps * dl.hiddenSize * 2u, "nemochonk/dflash-pre-hid");
    dflashPrefill_.contextKv = allocScratch(ps * dl.contextKvSize() * 2u, "nemochonk/dflash-pre-kv");
    const uint64_t preRopeBytes = uint64_t{kPrefillBudget} * SPLASH_DRAFT_ROPE_PAIRS * 4u;
    dflashPrefill_.ropeCos = allocScratch(preRopeBytes, "nemochonk/dflash-pre-cos");
    dflashPrefill_.ropeSin = allocScratch(preRopeBytes, "nemochonk/dflash-pre-sin");

    const uint32_t capRows = std::max<uint32_t>(maxChunk + 128u, dflashPrefillStorageRows);
    capturedHiddenBuf_ = allocScratch(uint64_t{capRows} * tapRowBytes, "nemochonk/dflash-captured");
    dflashPendingBuf_ = allocScratch(uint64_t{dflashPendingStorageRows} * tapRowBytes, "nemochonk/dflash-pending");
    dflashInvFreq_ = allocScratch(uint64_t{SPLASH_DRAFT_ROPE_PAIRS} * 4u, "nemochonk/dflash-invfreq");
    auto *invPtr = static_cast<float *>(dflashInvFreq_.contents());
    for (uint32_t dim = 0; dim < SPLASH_DRAFT_ROPE_PAIRS; ++dim) {
      invPtr[dim] = std::pow(dl.rotaryTheta, -static_cast<float>(dim) / SPLASH_DRAFT_ROPE_PAIRS);
    }
    dflashInputTokens_ = allocScratch(uint64_t{numLanes} * dl.queryRows * 4u, "nemochonk/dflash-intok");
    dflashDraftPositions_ =
        allocScratch(uint64_t{numLanes} * SPLASH_TARGET_VERIFY_ROWS * 4u, "nemochonk/dflash-pos");
    dflashContextPositions_ = allocScratch(uint64_t{kPrefillBudget} * 4u, "nemochonk/dflash-ctxpos");
    dflashLengths_ = allocScratch(sizeof(DraftAttentionBatchParams), "nemochonk/dflash-lengths");
    dflashPackMeta_ = allocScratch(uint64_t{numLanes} * 16u, "nemochonk/dflash-packmeta");

    const ops::DraftSelectorWorkspace sw = ops::DraftSelector::workspace(numLanes * SPLASH_DRAFT_PROPOSAL_TOKENS);
    const uint64_t treeRows = uint64_t{numLanes} * SPLASH_TARGET_VERIFY_ROWS;
    dflashSelector_.logits = logitsF32_;
    dflashSelector_.partialIds = allocScratch(sw.partialIdsBytes, "nemochonk/dflash-sel-pids");
    dflashSelector_.partialValues = allocScratch(sw.partialValuesBytes, "nemochonk/dflash-sel-pvals");
    dflashSelector_.candidates = allocScratch(sw.candidatesBytes, "nemochonk/dflash-sel-cands");
    dflashSelector_.unary = allocScratch(sw.unaryBytes, "nemochonk/dflash-sel-unary");
    dflashSelector_.selectorHidden = dflashDecode_.selectorHidden;
    dflashSelector_.chainTokens =
        allocScratch(uint64_t{numLanes} * SPLASH_TREE_CHAIN_TOKENS * 4u, "nemochonk/dflash-sel-ctok");
    dflashSelector_.chainRates = allocScratch(
        uint64_t{numLanes} * SPLASH_TREE_CHAIN_TOKENS * SPLASH_TREE_AGREEMENTS * 4u, "nemochonk/dflash-sel-crate");
    dflashSelector_.treeTokens = allocScratch(treeRows * 4u, "nemochonk/dflash-sel-ttok");
    dflashSelector_.trees = allocScratch(treeRows * sizeof(SplashTreeRow), "nemochonk/dflash-sel-trees");
    dflashSelector_.treeScores = allocScratch(treeRows * 8u, "nemochonk/dflash-sel-tscores");
    dflashSelector_.treeSizes = allocScratch(uint64_t{numLanes} * 4u, "nemochonk/dflash-sel-tsizes");
    dflashSelector_.treeDraws = allocScratch(treeRows * SPLASH_TREE_CHILDREN, "nemochonk/dflash-sel-tdraws");
    dflashSelector_.treeNext = allocScratch(treeRows * SPLASH_DRAFT_CANDIDATES * 4u, "nemochonk/dflash-sel-tnext");
    dflashSelector_.treeCaps = allocScratch(treeRows * 4u, "nemochonk/dflash-sel-tcaps");

    for (uint32_t l = 0; l < numLanes; ++l) {
      lanes_[l].draftRing = std::make_unique<DFlashDraftRing>(
          backend_, dflashStateTracker_, dl.stateLayout(), "nemochonk/dflash-ring-" + std::to_string(l));
      lanes_[l].draftWindow = std::make_unique<DFlashContextWindow>(
          backend_, dflashStateTracker_, dl.stateLayout(), "nemochonk/dflash-win-" + std::to_string(l));
      lanes_[l].pendingContextHidden =
          allocScratch(uint64_t{NEMO_MAX_VERIFY_ROWS} * tapRowBytes, "nemochonk/dflash-pend-" + std::to_string(l));
    }
    stateBytes_ += dflashStateTracker_->bytes.load(std::memory_order_relaxed);
  }
}

void NemoChonkModel::initAneMixer() {
  if (!options_.aneMixer) return;
  if (const auto why = ops::AneNemoMixer::unavailable()) {
    logWarning("NemoChonk ANE mixer disabled (", *why, ")");
    return;
  }
  constexpr uint32_t kAneBlockWidth = 4608;
  const uint32_t convChannels = config_.ssmHeads * (config_.ssmKeyDim +
                                                    config_.householder * (config_.ssmKeyDim + config_.ssmValDim));
  const uint32_t qkvgStride = convChannels + config_.ssmInner;
  const uint32_t dsaQkvStride = config_.attnHeads * config_.headDim + 2 * config_.headDim;

  if (qkvgStride % kAneBlockWidth != 0 || dsaQkvStride != kAneBlockWidth) return;

  std::vector<ops::NemoAneMixerLayer> specs(layers_.size());
  uint32_t totalBlocks = 0;
  for (size_t i = 0; i < layers_.size(); ++i) {
    const LayerWeights &l = layers_[i];
    if (!l.isDsa) {
      const uint32_t blocks = std::min(l.hasMoe ? options_.aneGdpMoeBlocks : options_.aneGdpDenseBlocks,
                                       qkvgStride / kAneBlockWidth);
      if (blocks > 0) {
        specs[i] = {&l.qkvg.blocks().segments.front(), qkvgStride, blocks};
        totalBlocks += blocks;
      }
    } else if (l.hasMoe && options_.aneDsaMoe) {
      specs[i] = {&l.dsaQkv.blocks().segments.front(), dsaQkvStride, 1u};
      totalBlocks += 1u;
    }
  }
  if (!totalBlocks) return;

  aneMixer_ = std::make_unique<ops::AneNemoMixer>(backend_, specs, kAneBlockWidth, options_.aneMinRows,
                                                  options_.maxChunkRows);
}

void NemoChonkModel::initAneFfn() {
  if (!options_.aneFfn || !options_.aneFfnBlockCols) return;
  if (const auto why = ops::AneNemoMixer::unavailable()) {
    logWarning("NemoChonk ANE FFN disabled (", *why, ")");
    return;
  }
  const uint32_t blockCols = options_.aneFfnBlockCols;
  std::vector<ops::NemoAneFfnLayer> specs(layers_.size());
  uint32_t totalBlocks = 0;
  for (size_t i = 0; i < layers_.size(); ++i) {
    const LayerWeights &l = layers_[i];
    if (l.hasDenseFfn && options_.aneDenseFfnBlocks > 0) {
      const uint32_t maxBlocks = (config_.denseFfn - 64u) / blockCols;
      const uint32_t blocks = std::min(options_.aneDenseFfnBlocks, maxBlocks);
      if (blocks > 0 && (config_.denseFfn - blocks * blockCols) % 64u == 0) {
        specs[i] = {&l.ffnUp, &l.ffnDown, blocks};
        totalBlocks += blocks;
      }
    } else if (l.hasMoe && options_.aneSharedFfnBlocks > 0) {
      const uint32_t maxBlocks = (config_.moeExpertFfn - 64u) / blockCols;
      const uint32_t blocks = std::min(options_.aneSharedFfnBlocks, maxBlocks);
      if (blocks > 0 && (config_.moeExpertFfn - blocks * blockCols) % 64u == 0) {
        specs[i] = {&l.sharedUp, &l.sharedDown, blocks};
        totalBlocks += blocks;
      }
    }
  }
  if (!totalBlocks) return;

  aneFfn_ = std::make_unique<ops::AneNemoFfn>(backend_, specs, blockCols, config_.reluClamp, options_.aneMinRows,
                                              options_.maxChunkRows);
}

void NemoChonkModel::addShortcutMoe(metal::CommandGraph &graph, const LayerWeights &l, uint32_t rows, bool packed) const {
  addShortcutMoeWeights(graph, l.expProbsB, l.router, l.latentDown, l.latentUp, l.expertChunks, l.ffnRoutedNorm,
                        l.routedUp.formatId, l.routedDown.formatId, rows, packed, false);
}

void NemoChonkModel::addShortcutMoeWeights(metal::CommandGraph &graph, const metal::MetalBuffer &expProbsB,
                                           const ops::QuantizedSegment &router, const ops::Projection &latentDown,
                                           const ops::Projection &latentUp, const ops::ExpertChunks &expertChunks,
                                           const metal::MetalBuffer &ffnRoutedNorm, uint32_t upFmt, uint32_t dnFmt,
                                           uint32_t rows, bool packed, bool draft) const {
  const uint32_t H = config_.hidden;
  const ops::Linear &lin = (rows == 1) ? linearDecode_ : linearPrefill_;

  const ops::FloatTile rTile = lin.ggufFloatTile(rows, config_.experts, ops::QuantizedSegment::kFloat32);
  ops::addGgufFloat(graph, shortcutOut_, router, moeScratch_.groupedInput, rows,
                    SPLASH_MOE_WIDE_EXPERT_SLOTS, 0, ops::FloatOutput::Float32, rTile);

  const uint32_t tileRows = (rows > 32) ? 32u : 8u;
  const uint32_t upCols = config_.moeExpertFfn / GGUF_TILE_COLUMNS;
  const uint32_t dnCols = config_.moeLatent / GGUF_TILE_COLUMNS;
  const uint32_t maxTiles = static_cast<uint32_t>(std::min<uint64_t>(
      uint64_t{rows} * config_.expertsPerToken / tileRows + config_.experts,
      uint64_t{rows} * config_.expertsPerToken));

  if ((draft ? useProxy_ : fastTarget_) && rows <= 8 && config_.experts == 512 && config_.expertsPerToken == 10) {
    ops::resident::addLatentRoutesGroup(graph, moeScratch_, expProbsB, {rows, upCols, dnCols, config_.routedScale});
  } else {
    ops::resident::addBiasedRouteAndGroup(
        graph, moeScratch_, expProbsB, slotTable_,
        MoeBiasedRouteParams{{rows, H, config_.experts, config_.expertsPerToken}, config_.routedScale},
        MoeGroupParams{rows, config_.expertsPerToken, tileRows, config_.experts, upCols, dnCols, 0, 0, 0});
  }

  if (draft) addLinear(graph, shortcutOut_, latentDown, moeLatent_, rows, {}, packed);
  else addTargetLinear(graph, shortcutOut_, {latentDown, moeLatent_}, rows, packed);
  ops::resident::addLatentExperts(graph, moeLatent_, moeScratch_, slotTable_, expertScales_, expertChunks,
                                  ffnRoutedNorm, moeNormed_, rows, tileRows, maxTiles, config_.moeLatent,
                                  config_.moeExpertFfn, config_.experts, config_.expertsPerToken, upFmt,
                                  dnFmt, config_.rmsEps, useMmaMoe_, packed);
  if (draft) addLinear(graph, moeNormed_, latentUp, routedOut_, rows, {}, packed);
  else addTargetLinear(graph, moeNormed_, {latentUp, routedOut_}, rows, packed);
}

void NemoChonkModel::reset(uint32_t lane) {
  auto &state = lanes_.at(lane);
  dropImages(lane);
  for (GdpState &s : state.gdp) {
    std::memset(s.convState.contents(), 0, s.convState.sizeBytes());
    std::memset(s.ssmState.contents(), 0, s.ssmState.sizeBytes());
  }
  if (hasMtp_) {
    std::memset(state.prevReadout.contents(), 0, state.prevReadout.sizeBytes());
  }
  auto *pages = static_cast<uint32_t *>(state.pages.contents());
  for (uint32_t i = 0; i < totalPages_; ++i) pages[i] = i;
  state.ring = {};
  state.mtpDrafted = 0;
  state.position = 0;
  state.pending = 0;
  state.dflashDrafted = 0;
  state.dflashCommittedInVerify = 0;
  state.pendingContextStart = 0;
  state.pendingContextRows = 0;
  state.needsDraftRebuild = false;
}

void NemoChonkModel::encodePendingDraftContext(metal::CommandGraph &graph, std::span<const uint32_t> laneIds) const {
  if (!hasDFlash_) return;
  const bool precise = dflashPlans_->calibration().simdgroupMma;
  for (const uint32_t laneIdx : laneIds) {
    const auto &L = lanes_.at(laneIdx);
    if (!L.needsDraftRebuild) continue;
    const uint32_t rows = std::min(L.position, ExecutionLimits::draftContextTokens);
    if (rows > 0) {
      const uint32_t startPos = L.position - rows;
      ops::RoPE::addDraftRangeTables(graph, dflashInvFreq_, dflashPrefill_.ropeCos, dflashPrefill_.ropeSin, rows,
                                     startPos, ExecutionLimits::prefillTokenBudget, precise);
      dflash_->addContextRebuild(graph, dflashPrefill_, L.draftWindow->buffer(), L.draftRing->layers(), rows, startPos);
    }
    L.needsDraftRebuild = false;
  }
  uint32_t totalPending = 0;
  std::vector<DFlashPrefillSpan> spans;
  spans.reserve(laneIds.size());
  const uint64_t tapRowBytes = uint64_t{dflashLayout_.targetHiddenSize()} * sizeof(uint16_t);
  auto *dstHidden = static_cast<uint8_t *>(dflashPendingBuf_.contents());
  auto *posPtr = static_cast<uint32_t *>(dflashContextPositions_.contents());
  for (const uint32_t laneIdx : laneIds) {
    const auto &L = lanes_.at(laneIdx);
    if (!L.pendingContextRows) continue;
    const uint32_t count = L.pendingContextRows;
    std::memcpy(dstHidden + uint64_t{totalPending} * tapRowBytes, L.pendingContextHidden.contents(),
                uint64_t{count} * tapRowBytes);
    for (uint32_t r = 0; r < count; ++r) posPtr[totalPending + r] = L.pendingContextStart + r;
    spans.push_back({totalPending, count, L.pendingContextStart, L.draftRing->layers(), L.draftWindow->buffer()});
    totalPending += count;
    L.pendingContextRows = 0;
  }
  if (totalPending > 0) {
    ops::RoPE::addTables(graph, {}, dflashContextPositions_, {}, dflashInvFreq_, {}, {}, dflashPrefill_.ropeCos,
                         dflashPrefill_.ropeSin, {.target_rows = 0, .draft_rows = totalPending, .target_scale = 1.0f},
                         ExecutionLimits::prefillTokenBudget, precise);
    DFlashPrefillBuffers preBufs = dflashPrefill_;
    preBufs.capturedTargetHidden = dflashPendingBuf_;
    dflash_->addContextPrefill(graph, preBufs, totalPending, spans, {});
  }
}

void NemoChonkModel::flushPendingDraftContext(uint32_t lane) const {
  if (!hasDFlash_) return;
  const auto &L = lanes_.at(lane);
  if (!L.pendingContextRows && !L.needsDraftRebuild) return;
  metal::CommandGraph graph(64);
  encodePendingDraftContext(graph, {&lane, 1});
  static_cast<void>(backend_.submitCommandAsync(graph.command()).wait());
}

void NemoChonkModel::flushDraftTapRows(uint32_t lane, uint32_t srcRowOffset, uint32_t count,
                                       uint32_t startPosition) const {
  if (!hasDFlash_ || !count) return;
  const auto &L = lanes_.at(lane);
  const uint64_t tapRowBytes = uint64_t{dflashLayout_.targetHiddenSize()} * sizeof(uint16_t);
  metal::CommandGraph graph(64);
  encodePendingDraftContext(graph, {&lane, 1});
  std::memcpy(dflashPendingBuf_.contents(),
              static_cast<const uint8_t *>(capturedHiddenBuf_.contents()) + uint64_t{srcRowOffset} * tapRowBytes,
              uint64_t{count} * tapRowBytes);
  auto *posPtr = static_cast<uint32_t *>(dflashContextPositions_.contents());
  for (uint32_t r = 0; r < count; ++r) posPtr[r] = startPosition + r;
  ops::RoPE::addTables(graph, {}, dflashContextPositions_, {}, dflashInvFreq_, {}, {}, dflashPrefill_.ropeCos,
                       dflashPrefill_.ropeSin, {.target_rows = 0, .draft_rows = count, .target_scale = 1.0f},
                       ExecutionLimits::prefillTokenBudget, dflashPlans_->calibration().simdgroupMma);
  DFlashPrefillBuffers preBufs = dflashPrefill_;
  preBufs.capturedTargetHidden = dflashPendingBuf_;
  const DFlashPrefillSpan span{0u, count, startPosition, L.draftRing->layers(), L.draftWindow->buffer()};
  dflash_->addContextPrefill(graph, preBufs, count, {&span, 1}, {});
  static_cast<void>(backend_.submitCommandAsync(graph.command()).wait());
}

void NemoChonkModel::dropImages(uint32_t lane) { lanes_.at(lane).images.clear(); }

void NemoChonkModel::prepareImages(const ::splash::ModelRequest &request, uint32_t lane) {
  if (request.images.empty()) return;
  const uint64_t rowBytes = uint64_t{config_.hidden} * sizeof(uint16_t);
  auto pixels = request.imagePixels;
  for (const auto &image : request.images) {
    const uint64_t bytes = image.pixelBytes(imagePatchPixels);
    const uint32_t width = image.gridWidth / 2u;
    const uint32_t height = image.gridHeight / 2u;
    if (uint64_t{image.offset} + image.tokens + height <= request.restoredTokens) {
      if (!image.pixelsOmitted) {
        if (pixels.size() < bytes) throw std::invalid_argument("invalid Pixtral image span");
        pixels = pixels.subspan(bytes);
      }
      continue;
    }
    if (!encoder_ || image.pixelsOmitted || pixels.size() < bytes ||
        uint64_t{image.offset} + image.tokens + height > request.prompt.size()) {
      throw std::invalid_argument("invalid Pixtral image span");
    }
    const auto input = backend_.allocateBuffer(bytes, metal::BufferStorage::Shared, "Pixtral image");
    std::memcpy(input.contents(), pixels.data(), bytes);
    pixels = pixels.subspan(bytes);
    const auto output =
        backend_.allocateBuffer(uint64_t{image.tokens} * rowBytes, metal::BufferStorage::Shared, "image embeddings");
    metal::CommandGraph graph;
    encoder_->encode(graph, image.grid(), input, output);
    static_cast<void>(backend_.submitCommandAsync(graph.dispatches()).wait());
    for (uint32_t y = 0; y < height; ++y) {
      const uint32_t start = image.offset + y * (width + 1u);
      const auto row = request.prompt.subspan(start, width);
      if (!std::ranges::all_of(row, [](uint32_t id) { return id == 10u; }) ||
          request.prompt[start + width] != (y + 1u == height ? 13u : 12u)) {
        throw std::invalid_argument("invalid Pixtral image markers");
      }
      lanes_.at(lane).images.push_back({start, width, output.view(uint64_t{y} * width * rowBytes, uint64_t{width} * rowBytes)});
    }
  }
}

uint64_t NemoChonkModel::stateSnapshotBytes() const noexcept {
  uint64_t total = 0;
  for (const GdpState &s : lanes_.front().gdp) {
    total += s.convState.sizeBytes() + s.ssmState.sizeBytes();
  }
  if (hasMtp_) {
    total += lanes_.front().prevReadout.sizeBytes();
  }
  if (hasDFlash_) {
    total += lanes_.front().draftWindow->buffer().sizeBytes();
  }
  return total;
}

void NemoChonkModel::captureState(std::span<uint8_t> dst, uint32_t lane) const {
  auto &state = lanes_.at(lane);
  const uint64_t expected = stateSnapshotBytes();
  if (dst.size() != expected) {
    throw std::invalid_argument("invalid NemoChonk state snapshot size");
  }
  if (hasDFlash_) flushPendingDraftContext(lane);
  size_t off = 0;
  for (const GdpState &s : state.gdp) {
    const size_t convBytes = s.convState.sizeBytes();
    std::memcpy(dst.data() + off, s.convState.contents(), convBytes);
    off += convBytes;
    const size_t ssmBytes = s.ssmState.sizeBytes();
    std::memcpy(dst.data() + off, s.ssmState.contents(), ssmBytes);
    off += ssmBytes;
  }
  if (hasMtp_) {
    std::memcpy(dst.data() + off, state.prevReadout.contents(), state.prevReadout.sizeBytes());
    off += state.prevReadout.sizeBytes();
  }
  if (hasDFlash_) {
    const auto &win = state.draftWindow->buffer();
    std::memcpy(dst.data() + off, win.contents(), win.sizeBytes());
    off += win.sizeBytes();
  }
  if (off != expected) {
    throw std::logic_error("NemoChonk state capture byte count mismatch");
  }
}

void NemoChonkModel::restoreState(uint32_t boundary, std::span<const uint8_t> src, uint32_t lane) {
  auto &state = lanes_.at(lane);
  const uint64_t expected = stateSnapshotBytes();
  if (boundary > options_.maxSeqLen || src.size() != expected) {
    throw std::invalid_argument("invalid NemoChonk state restore");
  }
  size_t off = 0;
  for (GdpState &s : state.gdp) {
    const size_t convBytes = s.convState.sizeBytes();
    std::memcpy(s.convState.contents(), src.data() + off, convBytes);
    off += convBytes;
    const size_t ssmBytes = s.ssmState.sizeBytes();
    std::memcpy(s.ssmState.contents(), src.data() + off, ssmBytes);
    off += ssmBytes;
  }
  if (hasMtp_) {
    std::memcpy(state.prevReadout.contents(), src.data() + off, state.prevReadout.sizeBytes());
    off += state.prevReadout.sizeBytes();
    state.mtpDrafted = 0;
  }
  if (hasDFlash_) {
    const auto &win = state.draftWindow->buffer();
    std::memcpy(win.contents(), src.data() + off, win.sizeBytes());
    state.pendingContextRows = 0;
    state.dflashCommittedInVerify = 0;
    state.needsDraftRebuild = boundary > 0;
  }
  state.position = boundary;
  state.pending = 0;
}

void NemoChonkModel::copyPage(uint32_t from, uint32_t to) {
  if (std::max(from, to) >= totalPages_) throw std::out_of_range("NemoChonk KV page out of range");
  if (from == to) return;
  const auto copyState = [&](const DsaState &st) {
    const auto copyBuf = [&](const metal::MetalBuffer &buf) {
      if (!buf) return;
      const size_t pageBytes = buf.sizeBytes() / totalPages_;
      auto *base = static_cast<uint8_t *>(buf.contents());
      std::memmove(base + size_t{to} * pageBytes, base + size_t{from} * pageBytes, pageBytes);
    };
    copyBuf(st.kCache);
    copyBuf(st.kScales);
    copyBuf(st.vCache);
    copyBuf(st.vScales);
    copyBuf(st.ikCache);
    copyBuf(st.ikScales);
  };
  for (DsaState &st : dsaStates_) copyState(st);
  if (hasMtp_) copyState(mtpState_);
}

void NemoChonkModel::clearPage(uint32_t page) {
  if (page >= totalPages_) throw std::out_of_range("NemoChonk KV page out of range");
  const auto clearState = [&](const DsaState &st) {
    const auto zeroBuf = [&](const metal::MetalBuffer &buf) {
      if (!buf) return;
      const size_t pageBytes = buf.sizeBytes() / totalPages_;
      std::memset(static_cast<uint8_t *>(buf.contents()) + size_t{page} * pageBytes, 0, pageBytes);
    };
    zeroBuf(st.kCache);
    zeroBuf(st.kScales);
    zeroBuf(st.vCache);
    zeroBuf(st.vScales);
    zeroBuf(st.ikCache);
    zeroBuf(st.ikScales);
  };
  for (DsaState &st : dsaStates_) clearState(st);
  if (hasMtp_) clearState(mtpState_);
}

void NemoChonkModel::readPage(uint32_t page, std::span<std::byte> dst) const {
  if (page >= totalPages_) throw std::out_of_range("NemoChonk KV page out of range");
  if (dst.size() != kvPageBytes()) throw std::invalid_argument("NemoChonk KV page buffer size mismatch");
  size_t off = 0;
  const auto readState = [&](const DsaState &st) {
    const auto readBuf = [&](const metal::MetalBuffer &buf) {
      if (!buf) return;
      const size_t pageBytes = buf.sizeBytes() / totalPages_;
      const auto *base = static_cast<const std::byte *>(buf.contents());
      std::memcpy(dst.data() + off, base + size_t{page} * pageBytes, pageBytes);
      off += pageBytes;
    };
    readBuf(st.kCache);
    readBuf(st.kScales);
    readBuf(st.vCache);
    readBuf(st.vScales);
    readBuf(st.ikCache);
    readBuf(st.ikScales);
  };
  for (const DsaState &st : dsaStates_) readState(st);
  if (hasMtp_) readState(mtpState_);
  if (off != dst.size()) throw std::logic_error("NemoChonk KV page read byte mismatch");
}

void NemoChonkModel::writePage(uint32_t page, std::span<const std::byte> src) {
  if (page >= totalPages_) throw std::out_of_range("NemoChonk KV page out of range");
  if (src.size() != kvPageBytes()) throw std::invalid_argument("NemoChonk KV page buffer size mismatch");
  size_t off = 0;
  const auto writeState = [&](const DsaState &st) {
    const auto writeBuf = [&](const metal::MetalBuffer &buf) {
      if (!buf) return;
      const size_t pageBytes = buf.sizeBytes() / totalPages_;
      auto *base = static_cast<std::byte *>(buf.contents());
      std::memcpy(base + size_t{page} * pageBytes, src.data() + off, pageBytes);
      off += pageBytes;
    };
    writeBuf(st.kCache);
    writeBuf(st.kScales);
    writeBuf(st.vCache);
    writeBuf(st.vScales);
    writeBuf(st.ikCache);
    writeBuf(st.ikScales);
  };
  for (const DsaState &st : dsaStates_) writeState(st);
  if (hasMtp_) writeState(mtpState_);
  if (off != src.size()) throw std::logic_error("NemoChonk KV page write byte mismatch");
}

void NemoChonkModel::addTargetLinear(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                                     ops::resident::ProjectionOutput first, uint32_t rows, bool packed,
                                     std::optional<ops::resident::ProjectionOutput> second, float clamp) const {
  if (fastTarget_ && rows <= 4) {
    const auto &linear = rows == 1 || (packed && rows > GGUF_COLUMN_ROWS) ? linearDecode_ : linearPrefill_;
    if (ops::resident::tryAddQ80(graph, linear, linearScratch_, input, first, second, rows, packed, clamp)) return;
  }
  const auto prepared = addLinear(graph, input, first.weights, first.output, rows, {}, packed);
  if (second) addLinear(graph, input, second->weights, second->output, rows, prepared, packed);
  if (clamp)
    ops::resident::addClampedRelu2(graph, first.output, {uint64_t{rows} * first.weights.outputSize, clamp, 1.0f / clamp});
}

ops::PreparedInput NemoChonkModel::addLinear(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                                             const ops::Projection &proj, const metal::MetalBuffer &output,
                                             uint32_t rows, ops::PreparedInput prepared, bool packed) const {
  if (packed && rows > GGUF_COLUMN_ROWS) {
    ops::resident::addBatchColumns(graph, linearDecode_, input, proj, output, linearScratch_, rows);
    return {};
  }
  const ops::Linear &lin = (rows == 1) ? linearDecode_ : linearPrefill_;
  const ops::LinearPlan plan = lin.plan(proj, rows);
  ops::LinearBuffers bufs;
  bufs.input = input;
  bufs.output = output;
  bufs.scratch = linearScratch_;
  bufs.prepared = std::move(prepared);
  return lin.add(graph, std::move(bufs), proj, plan);
}

NemoPendingCommand NemoChonkModel::submitChunk(std::span<const uint32_t> tokens, bool computeLogits,
                                               std::span<const uint32_t> pages,
                                               metal::CommandCompletion completion, uint32_t argmaxAllowMask, uint32_t lane) {
  const std::array<uint32_t, 1> mask{argmaxAllowMask};
  return submitForward(tokens, computeLogits, computeLogits ? 1u : 0u, pages, std::move(completion), mask, false, lane);
}

NemoPendingCommand NemoChonkModel::submitVerify(std::span<const uint32_t> tokens,
                                                std::span<const uint32_t> pages,
                                                std::span<const uint32_t> allowMasks,
                                                metal::CommandCompletion completion) {
  if (tokens.empty() || tokens.size() > NEMO_MAX_VERIFY_ROWS || allowMasks.size() != tokens.size()) {
    throw std::invalid_argument("invalid NemoChonk verify batch");
  }
  return submitForward(tokens, true, static_cast<uint32_t>(tokens.size()), pages, std::move(completion), allowMasks,
                       true, 0);
}

void NemoChonkModel::addDsa(metal::CommandGraph &graph, std::span<const NemoRows> ranges, uint32_t rows,
                             const LayerWeights *layer, bool cacheOnly, bool packed) const {
  const auto &st = layer ? dsaStates_[layer->dsaIndex] : mtpState_;
  const bool bf16 = !layer || options_.kvFormat == NemoKvFormat::BFloat16;
  const uint32_t stride = (config_.attnHeads + 2) * config_.headDim;
  const uint32_t minPos = layer ? 0u : 1u;
  bool index = false;
  for (const auto &[lane, offset, count, pos] : ranges) {
    const auto &pages = lanes_[lane].pages;
    const auto &w = layer ? layer->idxKNormW : mtp_.idxKNormW;
    const auto &b = layer ? layer->idxKNormB : mtp_.idxKNormB;
    const NemoDsaWriteParams write{count, pos, stride, config_.headDim, config_.idxDim, config_.lnEps, offset};
    if (bf16)
      ops::resident::addDsaWriteCacheBf16(graph, dsaQkv_, dsaIkRaw_, w, b, st.kCache, st.vCache, st.ikCache, pages, write);
    else
      ops::resident::addDsaWriteCache(graph, dsaQkv_, dsaIkRaw_, w, b, st.kCache, st.kScales, st.vCache,
                                      st.vScales, st.ikCache, st.ikScales, pages, write);
    index |= pos + count > config_.idxTopK + minPos;
  }
  if (cacheOnly) return;
  if (index) {
    const auto &lin = rows == 1 ? linearDecode_ : linearPrefill_;
    ops::resident::addLayerNorm(graph, normOut_, layer ? layer->idxQNormW : mtp_.idxQNormW,
                                layer ? layer->idxQNormB : mtp_.idxQNormB, dsaIqIn_,
                                NemoNormParams{rows, config_.hidden, config_.lnEps});
    if (layer) addTargetLinear(graph, dsaIqIn_, {layer->indexerQB, dsaIq_}, rows, packed);
    else addLinear(graph, dsaIqIn_, mtp_.indexerQB, dsaIq_, rows, {}, packed);
    const auto tile = lin.ggufFloatTile(rows, 8, ops::QuantizedSegment::kFloat32);
    ops::addGgufFloat(graph, normOut_, layer ? layer->indexerProj : mtp_.indexerProj, dsaIw_, rows, 8, 0,
                      ops::FloatOutput::Float32, tile);
  }
  // Score tiles, histograms and split partials are temporary within each ordered dispatch chain.
  // Queries, top-k indices and final outputs use the packed row number.
  for (const auto &[lane, offset, count, pos] : ranges) {
    const auto &pages = lanes_[lane].pages;
    const uint32_t end = pos + count;
    if (end > config_.idxTopK + minPos) {
      const float scale = 1.0f / std::sqrt(float(config_.idxDim * config_.idxHeads));
      for (uint32_t r = 0; r < count; r += kScoreRows) {
        const NemoDsaIndexerParams idx{std::min(kScoreRows, count - r), pos + r, end, config_.idxTopK,
                                       config_.idxHeads, config_.idxDim, totalPositions_, 8, scale, minPos, offset + r};
        if (bf16)
          ops::resident::addDsaIndexerChunkBf16(graph, dsaIq_, st.ikCache, dsaIw_, dsaScores_, pages,
                                                dsaTopkScratch_, dsaTopk_, idx);
        else
          ops::resident::addDsaIndexerChunk(graph, dsaIq_, st.ikCache, st.ikScales, dsaIw_, dsaScores_, pages,
                                            dsaTopkScratch_, dsaTopk_, idx);
      }
    }
    const bool decode = count < kDsaDecodeRowCutoff;
    const uint32_t keys = std::min(end - minPos, config_.idxTopK);
    const uint32_t splits = decode ? std::clamp((keys + 15u) / 16u, 1u, kMaxDecodeSplits) : 1u;
    const NemoDsaMqaParams mqa{count, pos, end, config_.idxTopK, config_.attnHeads, config_.headDim,
                               stride, splits, 1.0f / std::sqrt(float(config_.headDim)), minPos, offset};
    if (decode && bf16)
      ops::resident::addDsaMqaDecodeBf16(graph, dsaQkv_, st.kCache, st.vCache, dsaTopk_, dsaPartialM_,
                                         dsaPartialL_, dsaPartialO_, pages, dsaAttnOut_, mqa);
    else if (decode)
      ops::resident::addDsaMqaDecode(graph, dsaQkv_, st.kCache, st.kScales, st.vCache, st.vScales, dsaTopk_,
                                     dsaPartialM_, dsaPartialL_, dsaPartialO_, pages, dsaAttnOut_, mqa);
    else if (bf16)
      ops::resident::addDsaMqaPrefillBf16(graph, dsaQkv_, st.kCache, st.vCache, dsaTopk_, dsaAttnOut_, pages, mqa);
    else
      ops::resident::addDsaMqaPrefill(graph, dsaQkv_, st.kCache, st.kScales, st.vCache, st.vScales, dsaTopk_,
                                      dsaAttnOut_, pages, mqa);
  }
}

void NemoChonkModel::addMtpPredict(metal::CommandGraph &graph, const metal::MetalBuffer &tokBuf,
                                   const metal::MetalBuffer &hidBuf, std::span<const NemoRows> ranges, uint32_t rows,
                                   bool cacheOnly) const {
  const uint32_t H = config_.hidden;
  const bool packed = ranges.size() > 1;
  ops::Embedding::add(graph, tokBuf, tokenEmbd_, mtpEmb_, rows);
  ops::resident::addMtpPairNorm(graph, mtpEmb_, hidBuf, mtp_.enorm, mtp_.hnorm, mtpPair_,
                                NemoNormParams{rows, H, config_.rmsEps});
  addLinear(graph, mtpPair_, mtp_.ehProj, mtpResid_, rows, {}, packed);
  if (!cacheOnly) {
    ops::resident::addRmsNorm(graph, mtpResid_, mtp_.ffnPreExpNorm, shortcutOut_,
                              NemoNormParams{rows, H, config_.rmsEps});
  }
  ops::resident::addRmsNorm(graph, mtpResid_, mtp_.attnNorm, normOut_, NemoNormParams{rows, H, config_.rmsEps});
  const ops::PreparedInput prep = addLinear(graph, normOut_, mtp_.dsaQkv, dsaQkv_, rows, {}, packed);
  addLinear(graph, normOut_, mtp_.indexerK, dsaIkRaw_, rows, prep, packed);
  addDsa(graph, ranges, rows, nullptr, cacheOnly, packed);
  if (cacheOnly) return;
  addLinear(graph, dsaAttnOut_, mtp_.dsaWo, subUpdate_, rows, {}, packed);

  ops::resident::addBf16AddInplace(graph, mtpResid_, subUpdate_, uint64_t{rows} * H);
  ops::resident::addRmsNorm(graph, mtpResid_, mtp_.ffnNorm, normOut_, NemoNormParams{rows, H, config_.rmsEps});
  addLinear(graph, normOut_, mtp_.sharedUp, denseInter_, rows, {}, packed);
  const uint64_t shCount = uint64_t{rows} * config_.moeExpertFfn;
  ops::resident::addClampedRelu2(graph, denseInter_,
                                 NemoClampedRelu2Params{shCount, config_.reluClamp, 1.0f / config_.reluClamp});
  addLinear(graph, denseInter_, mtp_.sharedDown, subUpdate_, rows, {}, packed);

  addShortcutMoeWeights(graph, mtp_.expProbsB, mtp_.router, mtp_.latentDown, mtp_.latentUp, mtp_.expertChunks,
                        mtp_.ffnRoutedNorm, mtp_.routedUp.formatId, mtp_.routedDown.formatId, rows, packed, true);
  ops::resident::addBf16AddInplace(graph, subUpdate_, routedOut_, uint64_t{rows} * H);
  ops::resident::addBf16AddInplace(graph, mtpResid_, subUpdate_, uint64_t{rows} * H);
  ops::resident::addRmsNorm(graph, mtpResid_, mtp_.sharedHeadNorm, mtpHeadOut_,
                            NemoNormParams{rows, H, config_.rmsEps});
}

void NemoChonkModel::addTargetForward(metal::CommandGraph &graph, uint32_t rows, bool computeLogits, uint32_t logitRows,
                                      std::span<const uint32_t> argmaxAllowMasks, bool verifyMode, bool useAneMixer,
                                      bool useAneFfn, const metal::MetalBuffer &readoutDst,
                                      std::span<const NemoRows> ranges) const {
  const uint32_t H = config_.hidden;
  const uint32_t convChannels = config_.ssmHeads * (config_.ssmKeyDim +
                                                    config_.householder * (config_.ssmKeyDim + config_.ssmValDim));
  const uint32_t qkvgStride = convChannels + config_.ssmInner;
  // The register tiles of 3 to 8 rows sum in another order than a lone token's columns. A verified
  // token must not depend on how many were drafted, so verification keeps the columns' order.
  const bool packed = ranges.size() > 1 || (verifyMode && rows <= options_.exactVerifyRows);

  // 1. Token embeddings -> optional Pixtral image patch replacement -> fused init + layer 0 pre-mixer wide residual read + RMSNorm.
  ops::Embedding::add(graph, tokensBuf_, tokenEmbd_, subUpdate_, rows);
  for (const auto &[lane, offset, count, position] : ranges) {
    const uint64_t rowBytes = uint64_t{H} * sizeof(uint16_t);
    for (const ActiveImage &img : lanes_.at(lane).images) {
      const uint32_t begin = std::max(position, img.offset);
      const uint32_t end = std::min(position + count, img.offset + img.count);
      if (begin < end) {
        ops::Pixtral::copyRows(graph, img.embeddings.view(uint64_t{begin - img.offset} * rowBytes,
                                                          uint64_t{end - begin} * rowBytes),
                               subUpdate_, offset + begin - position, end - begin);
      }
    }
  }
  {
    const LayerWeights &l0 = layers_[0];
    ops::resident::addWideInitReadRms(graph, subUpdate_, streams_, l0.hcAttnRead, l0.attnNorm, normOut_,
                                      l0.hasMoe ? l0.hcMoeRead : l0.hcAttnRead,
                                      l0.hasMoe ? l0.ffnPreExpNorm : l0.attnNorm, shortcutOut_,
                                      NemoWideReadParams{rows, H, config_.rmsEps, l0.hasMoe ? 1u : 0u, 0u});
  }

  // 2. Run all 40 layers with fused wide-residual write+read boundaries and optional ANE mixer/FFN offload.
  for (uint32_t il = 0; il < config_.blocks; ++il) {
    if (hasDFlash_) {
      for (uint32_t slot = 0; slot < 4u; ++slot) {
        if (il == dflashTapBlocks_[slot]) {
          ops::RowCopy::add(graph, normOut_, {0u, H, 0u}, capturedHiddenBuf_,
                            {0u, dflashLayout_.targetHiddenSize(), slot * H}, rows, H);
          break;
        }
      }
    }
    const LayerWeights &l = layers_[il];
    const bool aneLayer = useAneMixer && aneMixer_->offloadsLayer(il);
    bool shortcutMoeRan = false;

    if (!l.isDsa) {
      // GDP mixer.
      if (aneLayer) {
        aneMixer_->start(graph, il, normOut_, rows);
        ops::PreparedInput prep{};
        if (const auto &gp = aneMixer_->gpuProjection(il)) {
          prep = addLinear(graph, normOut_, *gp, qkvg_, rows, {}, packed);
        }
        addLinear(graph, normOut_, l.ba, ba_, rows, prep, packed);
        if (l.hasMoe) {
          addShortcutMoe(graph, l, rows, packed);
          shortcutMoeRan = true;
        }
        aneMixer_->join(graph, qkvg_);
      } else {
        addTargetLinear(graph, normOut_, {l.qkvg, qkvg_}, rows, packed,
                        ops::resident::ProjectionOutput{l.ba, ba_});
      }

      for (const auto &range : ranges) {
        const auto &st = lanes_[range.lane].gdp[l.gdpIndex];
        const NemoGdpParams gp{range.count, config_.ssmHeads, config_.ssmKeyDim, config_.ssmValDim,
                               config_.householder, config_.ssmConvK, convChannels, qkvgStride, 128, config_.rmsEps, range.offset};
        if (verifyMode) {
          const GdpVerifySnap &vs = gdpVerifySnaps_[l.gdpIndex];
          ops::resident::addGdpVerifyFused(graph, qkvg_, ba_, l.ssmConv1d, l.ssmA, l.ssmDtB, l.ssmNorm, st.convState,
                                            st.ssmState, vs.convSnaps, vs.ssmSnaps, gdpGated_, gp);
        } else if (range.count == 1) {
          ops::resident::addGdpDecodeFused(graph, qkvg_, ba_, l.ssmConv1d, l.ssmA, l.ssmDtB, l.ssmNorm, st.convState,
                                           st.ssmState, gdpGated_, gp);
        } else {
          ops::resident::addGdpPrefill(graph, qkvg_, ba_, l.ssmConv1d, l.ssmA, l.ssmDtB, l.ssmNorm, st.convState,
                                       st.ssmState, convOut_, gdpBeta_, gdpDecay_, gdpOutF32_, gdpGated_, gp);
        }
      }
      addTargetLinear(graph, gdpGated_, {l.wo, subUpdate_}, rows, packed);
    } else {
      // DSA sparse MQA mixer.
      if (aneLayer) {
        aneMixer_->start(graph, il, normOut_, rows);
        addLinear(graph, normOut_, l.indexerK, dsaIkRaw_, rows, {}, packed);
        if (l.hasMoe) {
          addShortcutMoe(graph, l, rows, packed);
          shortcutMoeRan = true;
        }
        aneMixer_->join(graph, dsaQkv_);
      } else {
        addTargetLinear(graph, normOut_, {l.dsaQkv, dsaQkv_}, rows, packed,
                        ops::resident::ProjectionOutput{l.indexerK, dsaIkRaw_});
      }

      addDsa(graph, ranges, rows, &l, false, packed);
      addTargetLinear(graph, dsaAttnOut_, {l.dsaWo, subUpdate_}, rows, packed);
    }

    if (!l.hasDenseFfn && !l.hasMoe) {
      if (il + 1 < config_.blocks) {
        const LayerWeights &nxt = layers_[il + 1];
        ops::resident::addWideWriteReadRms(graph, streams_, subUpdate_, subUpdate_, l.hcAttnMix, l.hcAttnWrite,
                                           nxt.hcAttnRead, nxt.attnNorm, normOut_,
                                           nxt.hasMoe ? nxt.hcMoeRead : nxt.hcAttnRead,
                                           nxt.hasMoe ? nxt.ffnPreExpNorm : nxt.attnNorm, shortcutOut_,
                                           NemoWideReadParams{rows, H, config_.rmsEps, nxt.hasMoe ? 1u : 0u, 0u});
      } else {
        ops::resident::addWideWrite(graph, streams_, subUpdate_, l.hcAttnMix, l.hcAttnWrite,
                                    NemoWideWriteParams{rows, H});
      }
      continue;
    }

    ops::resident::addWideWriteReadRms(graph, streams_, subUpdate_, subUpdate_, l.hcAttnMix, l.hcAttnWrite,
                                       l.hcFfnRead, l.ffnNorm, normOut_, l.hcFfnRead, l.ffnNorm, normOut_,
                                       NemoWideReadParams{rows, H, config_.rmsEps, 0u, 0u});

    bool routedFused = false;
    const bool aneFfnLayer =
        useAneFfn && aneFfn_->offloadsLayer(il) &&
        linearPrefill_.plan(aneFfn_->gpuDown(il), rows, ops::LinearEpilogue::Residual).configuration().splits == 1;

    if (l.hasDenseFfn) {
      if (aneFfnLayer) {
        aneFfn_->start(graph, il, normOut_, rows);
        const uint32_t gpuCols = aneFfn_->gpuChannels(il);
        addLinear(graph, normOut_, aneFfn_->gpuUp(il), denseInter_, rows, {}, packed);
        const uint64_t count = uint64_t{rows} * gpuCols;
        ops::resident::addClampedRelu2(graph, denseInter_,
                                       NemoClampedRelu2Params{count, config_.reluClamp, 1.0f / config_.reluClamp});
        linearPrefill_.addResidualProjection(graph, denseInter_, aneFfn_->gpuDown(il), zeroHidden_, subUpdate_,
                                             rows, linearScratch_);
        aneFfn_->join(graph, subUpdate_);
      } else {
        addTargetLinear(graph, normOut_, {l.ffnUp, denseInter_}, rows, packed, {}, config_.reluClamp);
        addTargetLinear(graph, denseInter_, {l.ffnDown, subUpdate_}, rows, packed);
      }
    } else {
      if (!shortcutMoeRan) {
        addShortcutMoe(graph, l, rows, packed);
      }
      if (aneFfnLayer) {
        aneFfn_->start(graph, il, normOut_, rows);
        const uint32_t gpuCols = aneFfn_->gpuChannels(il);
        addLinear(graph, normOut_, aneFfn_->gpuUp(il), denseInter_, rows, {}, packed);
        const uint64_t shCount = uint64_t{rows} * gpuCols;
        ops::resident::addClampedRelu2(graph, denseInter_,
                                       NemoClampedRelu2Params{shCount, config_.reluClamp, 1.0f / config_.reluClamp});
        linearPrefill_.addResidualProjection(graph, denseInter_, aneFfn_->gpuDown(il), routedOut_, subUpdate_,
                                             rows, linearScratch_);
        aneFfn_->join(graph, subUpdate_);
        routedFused = true;
      } else {
        addTargetLinear(graph, normOut_, {l.sharedUp, denseInter_}, rows, packed, {}, config_.reluClamp);
        addTargetLinear(graph, denseInter_, {l.sharedDown, subUpdate_}, rows, packed);
      }
    }

    const uint32_t hasAdd = (l.hasMoe && !routedFused) ? 1u : 0u;
    if (il + 1 < config_.blocks) {
      const LayerWeights &nxt = layers_[il + 1];
      ops::resident::addWideWriteReadRms(graph, streams_, subUpdate_, hasAdd ? routedOut_ : subUpdate_, l.hcFfnMix,
                                         l.hcFfnWrite, nxt.hcAttnRead, nxt.attnNorm, normOut_,
                                         nxt.hasMoe ? nxt.hcMoeRead : nxt.hcAttnRead,
                                         nxt.hasMoe ? nxt.ffnPreExpNorm : nxt.attnNorm, shortcutOut_,
                                         NemoWideReadParams{rows, H, config_.rmsEps, nxt.hasMoe ? 1u : 0u, hasAdd});
    } else if (computeLogits || (!verifyMode && (hasMtp_ || hasDFlash_)) || hasDFlash_) {
      if ((logitRows == rows && rows > 1) || (!verifyMode && (hasMtp_ || hasDFlash_)) || hasDFlash_) {
        ops::resident::addWideWriteReadRms(graph, streams_, subUpdate_, hasAdd ? routedOut_ : subUpdate_, l.hcFfnMix,
                                           l.hcFfnWrite, hcHeadRead_, outputNorm_, readoutDst, hcHeadRead_,
                                           outputNorm_, readoutDst,
                                           NemoWideReadParams{rows, H, config_.rmsEps, 0u, hasAdd});
        if (hasDFlash_) {
          ops::RowCopy::add(graph, readoutDst, {0u, H, 0u}, capturedHiddenBuf_,
                            {0u, dflashLayout_.targetHiddenSize(), 4u * H}, rows, H);
        }
      } else {
        const uint64_t lastOff = uint64_t{rows - 1} * 3 * H * sizeof(float);
        const uint64_t lastUpdOff = uint64_t{rows - 1} * H * sizeof(uint16_t);
        const metal::MetalBuffer lastStream = backend_.view(streams_, lastOff, uint64_t{3} * H * sizeof(float));
        const metal::MetalBuffer lastUpd = backend_.view(subUpdate_, lastUpdOff, uint64_t{H} * sizeof(uint16_t));
        const metal::MetalBuffer lastAdd =
            hasAdd ? backend_.view(routedOut_, lastUpdOff, uint64_t{H} * sizeof(uint16_t)) : lastUpd;
        ops::resident::addWideWriteReadRms(graph, lastStream, lastUpd, lastAdd, l.hcFfnMix, l.hcFfnWrite, hcHeadRead_,
                                           outputNorm_, readoutDst, hcHeadRead_, outputNorm_, readoutDst,
                                           NemoWideReadParams{1, H, config_.rmsEps, 0u, hasAdd});
      }
    }
  }

  // 3. LM head + GPU argmax (final row for normal chunk, or all rows for verify).
  if (computeLogits) {
    metal::MetalBuffer headIn = readoutDst;
    if (logitRows == 1 && !verifyMode && (hasMtp_ || hasDFlash_) && rows > 1u) {
      const uint32_t lmDecRows = std::max(1u, linearDecode_.storageRows(1, lmHead_.shape()));
      headIn = backend_.view(readoutDst, uint64_t{rows - 1u} * H * sizeof(uint16_t),
                             uint64_t{lmDecRows} * H * sizeof(uint16_t));
    }
    addLinear(graph, headIn, lmHead_, logitsF32_, logitRows, {}, packed);
    ops::resident::addArgmaxF32(graph, logitsF32_, argmaxBuf_, config_.vocab, argmaxAllowMasks, kArgmaxGroups);
  }
}

void NemoChonkModel::stagePages(uint32_t lane, uint32_t rows, std::span<const uint32_t> pages) {
  auto &state = lanes_.at(lane);
  if (std::ranges::any_of(lanes_, [](const Lane &l) { return l.pending != 0; }))
    throw std::logic_error("uncommitted resident verification");
  if (pages.empty() && lanes_.size() > 1) throw std::invalid_argument("multi-lane work requires physical pages");
  if (!pages.empty()) {
    const size_t needed = (uint64_t{state.position} + rows + kv::kPageTokens - 1) / kv::kPageTokens;
    if (pages.size() < needed) throw std::invalid_argument("NemoChonk page table too short");
    pages = pages.first(needed);
    for (uint32_t p : pages) {
      if (p >= totalPages_) throw std::invalid_argument("NemoChonk cache page out of range");
    }
    std::memcpy(state.pages.contents(), pages.data(), pages.size_bytes());
  }
}

NemoPendingCommand NemoChonkModel::submitForward(std::span<const uint32_t> tokens, bool computeLogits,
                                                 uint32_t logitRows, std::span<const uint32_t> pages,
                                                 metal::CommandCompletion completion,
                                                 std::span<const uint32_t> argmaxAllowMasks, bool verifyMode, uint32_t lane) {
  if (weightMemory_->released())
    throw std::logic_error("NemoChonk command submitted while weights are released");
  const uint32_t rows = static_cast<uint32_t>(tokens.size());
  if (!rows || rows > options_.maxChunkRows)
    throw std::invalid_argument("invalid NemoChonk chunk rows");
  if (lanes_.at(lane).position + rows > options_.maxSeqLen)
    throw std::runtime_error("NemoChonk sequence exceeds maxSeqLen");
  for (uint32_t token : tokens) {
    if (token >= config_.vocab) throw std::invalid_argument("NemoChonk token id outside vocabulary");
  }
  stagePages(lane, rows, pages);
  const NemoRows range{lane, 0, rows, position(lane)};
  std::memcpy(tokensBuf_.contents(), tokens.data(), uint64_t{rows} * sizeof(uint32_t));

  const bool useAneMixer = !verifyMode && aneMixer_ && aneMixer_->offloads(rows) && aneMixer_->begin();
  const bool useAneFfn = !verifyMode && aneFfn_ && aneFfn_->offloads(rows) && aneFfn_->begin();
  metal::CommandGraph graph((useAneMixer || useAneFfn) ? 2048 : 1024);
  const uint32_t H = config_.hidden;
  const metal::MetalBuffer &readoutDst = (!verifyMode && (hasMtp_ || hasDFlash_)) ? prefillReadouts_ : lastNormOut_;

  try {
    if (hasDFlash_) encodePendingDraftContext(graph, {&lane, 1});
    addTargetForward(graph, rows, computeLogits, logitRows, argmaxAllowMasks, verifyMode, useAneMixer, useAneFfn,
                     readoutDst, {&range, 1});
    if (hasDFlash_ && !verifyMode) {
      const uint32_t need = std::min(rows, ExecutionLimits::draftContextTokens);
      if (need > 0) {
        const uint32_t skip = rows - need;
        const uint32_t startPos = range.position + skip;
        const uint64_t tapRowBytes = uint64_t{dflashLayout_.targetHiddenSize()} * sizeof(uint16_t);
        const uint64_t srcOffset = uint64_t{skip} * tapRowBytes;
        ops::RoPE::addDraftRangeTables(graph, dflashInvFreq_, dflashPrefill_.ropeCos, dflashPrefill_.ropeSin, need,
                                       startPos, ExecutionLimits::prefillTokenBudget,
                                       dflashPlans_->calibration().simdgroupMma);
        DFlashPrefillBuffers preBufs = dflashPrefill_;
        preBufs.capturedTargetHidden =
            backend_.view(capturedHiddenBuf_, srcOffset, capturedHiddenBuf_.sizeBytes() - srcOffset);
        const DFlashPrefillSpan span{0u, need, startPos, lanes_[lane].draftRing->layers(),
                                     lanes_[lane].draftWindow->buffer()};
        dflash_->addContextPrefill(graph, preBufs, need, {&span, 1}, {});
      }
    } else if (hasMtp_ && range.position + rows > 1u) {
      const uint32_t skip = (range.position == 0u) ? 1u : 0u;
      const uint32_t syncCount = rows - skip;
      ops::resident::addPackMtpCache(graph, tokensBuf_, readoutDst, lanes_.at(lane).prevReadout, mtpCacheTokens_, mtpCacheHidden_,
                                     NemoMtpPackParams{syncCount, skip, H, 0, 0});
      const NemoRows sync{lane, 0, syncCount, range.position + skip};
      addMtpPredict(graph, mtpCacheTokens_, mtpCacheHidden_, {&sync, 1}, syncCount, true);
    }
  } catch (const std::exception &e) {
    if (useAneMixer) aneMixer_->cancelPending(e.what());
    if (useAneFfn) aneFfn_->cancelPending(e.what());
    throw;
  } catch (...) {
    if (useAneMixer) aneMixer_->cancelPending("exception while encoding NemoChonk command");
    if (useAneFfn) aneFfn_->cancelPending("exception while encoding NemoChonk command");
    throw;
  }

  if (useAneMixer && aneMixer_->hasJobs()) aneMixer_->enqueuePending();
  if (useAneFfn && aneFfn_->hasJobs()) aneFfn_->enqueuePending();
  metal::Command command = graph.command();
  command.renewResidency = useAneMixer || useAneFfn;
  metal::CommandTicket ticket = backend_.submitCommandAsync(command, std::move(completion));
  NemoPendingCommand pending{std::move(ticket), rows, useAneMixer, useAneFfn};
  pending.ranges[0] = range;
  pending.verify = verifyMode;
  return pending;
}

NemoPendingCommand NemoChonkModel::submitVerifyMtp(uint32_t anchorToken, uint32_t draftDepth,
                                                   std::span<const uint32_t> pages, uint32_t allowMask,
                                                   metal::CommandCompletion completion) {
  if (!draftDepth) throw std::invalid_argument("missing MTP depth");
  const NemoDecodeLane input{0, {&anchorToken, 1}, pages, allowMask, draftDepth};
  return submitDecode({&input, 1}, std::move(completion));
}

NemoPendingCommand NemoChonkModel::submitDecode(std::span<const NemoDecodeLane> batch,
                                                 metal::CommandCompletion completion) {
  if (weightMemory_->released()) throw std::logic_error("resident weights released");
  if (batch.empty() || batch.size() > lanes_.size() ||
      (batch.size() == 2 && batch[0].lane == batch[1].lane))
    throw std::invalid_argument("invalid resident batch");
  NemoPendingCommand cmd{};
  cmd.width = static_cast<uint32_t>(batch.size());
  std::array<uint32_t, NEMO_MAX_VERIFY_ROWS> masks{};
  auto *tokens = static_cast<uint32_t *>(tokensBuf_.contents());
  for (uint32_t i = 0; i < cmd.width; ++i) {
    const auto &in = batch[i];
    const uint32_t pos = position(in.lane);
    if (in.tokens.empty() || in.tokens.size() > NEMO_MAX_VERIFY_ROWS || in.mtpDepth > 3 ||
        in.dflashDepth > SPLASH_DRAFT_PROPOSAL_TOKENS || (in.mtpDepth && in.dflashDepth) ||
        (in.mtpDepth && (!hasMtp_ || !pos || in.tokens.size() != 1)) ||
        (in.dflashDepth && (!hasDFlash_ || !pos || in.tokens.size() != 1)))
      throw std::invalid_argument("invalid resident draft");
    const uint32_t count = static_cast<uint32_t>(in.tokens.size()) + in.mtpDepth + in.dflashDepth;
    if (cmd.rows + count > std::min(options_.maxChunkRows, NEMO_MAX_VERIFY_ROWS) ||
        pos + count > options_.maxSeqLen)
      throw std::invalid_argument("resident decode exceeds capacity");
    for (uint32_t token : in.tokens)
      if (token >= config_.vocab) throw std::invalid_argument("invalid resident token");
    stagePages(in.lane, count, in.pages);
    cmd.ranges[i] = {in.lane, cmd.rows, count, pos};
    if (in.mtpDepth && useProxy_ && (!std::isfinite(in.draftTemperature) || in.draftTemperature < 0))
      throw std::invalid_argument("invalid MTP temperature");
    lanes_[in.lane].mtpDrafted = in.mtpDepth;
    lanes_[in.lane].dflashDrafted = in.dflashDepth;
    lanes_[in.lane].dflashCommittedInVerify = 0;
    std::copy(in.tokens.begin(), in.tokens.end(), tokens + cmd.rows);
    std::fill_n(masks.begin() + cmd.rows, count, in.allowMask);
    cmd.rows += count;
  }
  if (cmd.width == 2) {
    // A cached prefix can be shared. A page written by either lane must be private.
    const auto visible = [&](uint32_t i) {
      const auto &r = cmd.ranges[i];
      return batch[i].pages.first((r.position + r.count + kv::kPageTokens - 1) / kv::kPageTokens);
    };
    for (uint32_t i = 0; i < cmd.width; ++i) {
      const auto other = visible(1 - i);
      for (uint32_t page : visible(i).subspan(cmd.ranges[i].position / kv::kPageTokens))
        if (std::ranges::find(other, page) != other.end())
          throw std::invalid_argument("resident lanes share a writable page");
    }
  }

  metal::CommandGraph graph(cmd.width == 1 ? 1024 : 1536);
  if (hasDFlash_) {
    std::array<uint32_t, maxLanes> laneIds{};
    for (uint32_t i = 0; i < cmd.width; ++i) laneIds[i] = batch[i].lane;
    encodePendingDraftContext(graph, {laneIds.data(), cmd.width});
  }

  std::array<uint32_t, maxLanes> dflashOrder{};
  uint32_t dflashP = 0;
  for (uint32_t i = 0; i < cmd.width; ++i)
    if (batch[i].dflashDepth > 0u) dflashOrder[dflashP++] = i;

  if (dflashP > 0u) {
    const uint32_t qRows = dflashLayout_.queryRows;
    auto *inTokPtr = static_cast<uint32_t *>(dflashInputTokens_.contents());
    auto *posPtr = static_cast<uint32_t *>(dflashDraftPositions_.contents());
    auto *metaPtr = static_cast<uint32_t *>(dflashPackMeta_.contents());
    std::array<uint32_t, ExecutionLimits::maximumBatchWidth> cacheLengths{};
    std::array<ops::DraftTreeLane, ExecutionLimits::maximumBatchWidth> trees{};
    for (uint32_t p = 0; p < dflashP; ++p) {
      const uint32_t bi = dflashOrder[p];
      const auto &in = batch[bi];
      const auto &r = cmd.ranges[bi];
      auto &L = lanes_[in.lane];
      L.predSlot = p;
      const uint32_t anchor = in.tokens[0];
      inTokPtr[p * qRows] = anchor;
      for (uint32_t k = 1; k < qRows; ++k) inTokPtr[p * qRows + k] = dflashMaskToken_;
      for (uint32_t k = 0; k < qRows; ++k) posPtr[p * SPLASH_TARGET_VERIFY_ROWS + k] = r.position + k;
      for (uint32_t k = qRows; k < SPLASH_TARGET_VERIFY_ROWS; ++k) posPtr[p * SPLASH_TARGET_VERIFY_ROWS + k] = r.position;
      cacheLengths[p] = r.position;
      trees[p] = {.anchor = anchor,
                  .depth = in.dflashDepth,
                  .chain = 0,
                  .children = 1,
                  .calibration = {},
                  .temperature = in.draftTemperature,
                  .noise = in.draftSeed};
      metaPtr[p * 4u + 0u] = r.offset;
      metaPtr[p * 4u + 1u] = in.dflashDepth;
      metaPtr[p * 4u + 2u] = SPLASH_TARGET_VERIFY_ROWS;
      metaPtr[p * 4u + 3u] = 0u;
      for (uint32_t layer = 0; layer < dflashLayout_.layers; ++layer) {
        dflashDecode_.persistentKeys[layer][p] = L.draftRing->layers()[layer].keys;
        dflashDecode_.persistentValues[layer][p] = L.draftRing->layers()[layer].values;
      }
    }
    for (uint32_t p = dflashP; p < ExecutionLimits::maximumBatchWidth; ++p) {
      for (uint32_t layer = 0; layer < dflashLayout_.layers; ++layer) {
        dflashDecode_.persistentKeys[layer][p] = lanes_[0].draftRing->layers()[layer].keys;
        dflashDecode_.persistentValues[layer][p] = lanes_[0].draftRing->layers()[layer].values;
      }
    }
    ops::RoPE::addTables(graph, {}, dflashDraftPositions_, {}, dflashInvFreq_, {}, {}, dflashDecode_.ropeCos,
                         dflashDecode_.ropeSin,
                         {.target_rows = 0, .draft_rows = dflashP * SPLASH_TARGET_VERIFY_ROWS, .target_scale = 1.0f},
                         options_.lanes * SPLASH_TARGET_VERIFY_ROWS, dflashPlans_->calibration().simdgroupMma);
    ops::Embedding::add(graph, dflashInputTokens_, tokenEmbd_, dflashDecode_.hidden[0], dflashP * qRows);
    dflash_->addMaskRows(graph, dflashDecode_.hidden[0], dflashP);
    ops::DraftAttention::writeLengths(dflashLengths_, {cacheLengths.data(), dflashP},
                                      dflashPlans_->draftAttention(dflashLayout_.attentionShape(), dflashP));
    dflash_->addLayers(graph, dflashDecode_, dflashP, dflashLengths_);
    const DFlashDraftStep dStep{{cacheLengths.data(), dflashP}, {trees.data(), dflashP}, ops::DraftVocabulary{}};
    dflash_->addHead(graph, dflashDecode_, dStep);
    dflash_->addSelection(graph, dflashSelector_, dStep);
    ops::resident::addPackDFlashVerifyIds(graph, dflashSelector_.treeTokens, dflashSelector_.treeSizes,
                                          dflashPackMeta_, tokensBuf_, dflashP);
  }

  // Longest draft first so surviving MTP rows remain a contiguous prefix.
  std::array<uint32_t, 2> order{0, 1};
  if (cmd.width == 2 && batch[1].mtpDepth > batch[0].mtpDepth) std::swap(order[0], order[1]);
  std::array<NemoRows, maxLanes> work{};
  TextProxyParams active{};
  if (useProxy_ && batch[order[0]].mtpDepth) stageProxy(graph, batch, active);
  for (uint32_t j = 0; j < batch[order[0]].mtpDepth; ++j) {
    TextProxyParams params{};
    std::array<uint32_t, maxLanes> draftMasks{};
    uint32_t n = 0;
    while (n < cmd.width && batch[order[n]].mtpDepth > j) {
      const auto &r = cmd.ranges[order[n]];
      work[n] = {r.lane, n, 1, r.position + j};
      const auto &in = batch[order[n]];
      draftMasks[n] = in.allowMask;
      if (useProxy_)
        params.row[n] = {r.lane, active.row[r.lane].active, in.allowMask, r.offset + j + 1u,
                         r.lane * 3u + j, in.draftTemperature, proxyDraw(in.draftSeed, j)};
      if (!j && cmd.width > 1)
        ops::resident::addPackMtpCache(graph, tokensBuf_, lastNormOut_, lanes_[r.lane].prevReadout,
                                       mtpCacheTokens_, mtpCacheHidden_, {1, 0, config_.hidden, r.offset, n});
      ++n;
    }
    const bool direct = !j && cmd.width == 1;
    const auto &hidden = direct ? lanes_[work[0].lane].prevReadout : (j ? mtpHeadOut_ : mtpCacheHidden_);
    addMtpPredict(graph, direct ? tokensBuf_ : mtpCacheTokens_, hidden, {work.data(), n}, n, false);
    if (useProxy_) {
      ops::resident::addProxyProposal(graph, lmHead_, proxy_, mtpHeadOut_, tokensBuf_, mtpCacheTokens_, params, n);
      continue;
    }
    addLinear(graph, mtpHeadOut_, lmHead_, logitsF32_, n);
    ops::resident::addArgmaxF32(graph, logitsF32_, argmaxBuf_, config_.vocab, {draftMasks.data(), n}, kArgmaxGroups);
    for (uint32_t i = 0; i < n; ++i)
      ops::resident::addArgmaxFinish(graph, argmaxBuf_, tokensBuf_, mtpCacheTokens_,
                                     {config_.vocab, i, kArgmaxGroups, cmd.ranges[order[i]].offset + j + 1});
  }

  cmd.verify = cmd.rows > cmd.width;
  cmd.isDecode = true;
  const auto &readouts = !cmd.verify && (hasMtp_ || hasDFlash_) ? prefillReadouts_ : lastNormOut_;
  addTargetForward(graph, cmd.rows, true, cmd.rows, {masks.data(), cmd.rows}, cmd.verify, false, false,
                   readouts, {cmd.ranges.data(), cmd.width});

  // MTP's first prediction already wrote the true anchor. Overwrite later slots
  // with target readouts. Rejected tails stay beyond each lane's causal limit.
  if (hasMtp_) {
    uint32_t n = 0, total = 0;
    for (uint32_t i = 0; i < cmd.width; ++i) {
      const auto &r = cmd.ranges[i];
      const uint32_t skip = batch[i].mtpDepth || !r.position ? 1u : 0u;
      if (skip == r.count) continue;
      const uint32_t count = r.count - skip;
      ops::resident::addPackMtpCache(graph, tokensBuf_, readouts, lanes_[r.lane].prevReadout,
                                     mtpCacheTokens_, mtpCacheHidden_, {count, skip, config_.hidden, r.offset, total});
      work[n++] = {r.lane, total, count, r.position + skip};
      total += count;
    }
    if (n) addMtpPredict(graph, mtpCacheTokens_, mtpCacheHidden_, {work.data(), n}, total, true);
  }
  cmd.ticket = backend_.submitCommandAsync(graph.command(), std::move(completion));
  return cmd;
}

NemoChonkStepStats NemoChonkModel::finishChunk(NemoPendingCommand &pending) {
  if (pending.verify) throw std::logic_error("incorrect resident command completion");
  const metal::CommandTiming t = pending.ticket.wait();
  const bool okMixer = !pending.useAneMixer || aneMixer_->finish(t);
  const bool okFfn = !pending.useAneFfn || aneFfn_->finish(t);
  if (!okMixer) {
    throw std::runtime_error("NemoChonk ANE mixer failed: " + aneMixer_->reason());
  }
  if (!okFfn) {
    throw std::runtime_error("NemoChonk ANE FFN failed: " + aneFfn_->reason());
  }
  for (const auto &r : std::span(pending.ranges).first(pending.width)) {
    auto &state = lanes_[r.lane];
    if (hasMtp_) {
      const size_t rowBytes = size_t{config_.hidden} * sizeof(uint16_t);
      const auto *src = static_cast<const uint8_t *>(prefillReadouts_.contents());
      std::memcpy(state.prevReadout.contents(), src + size_t{r.offset + r.count - 1u} * rowBytes, rowBytes);
    }
    if (hasDFlash_ && pending.isDecode) {
      const size_t tapRowBytes = size_t{dflashLayout_.targetHiddenSize()} * sizeof(uint16_t);
      const auto *srcTap = static_cast<const uint8_t *>(capturedHiddenBuf_.contents()) + size_t{r.offset} * tapRowBytes;
      std::memcpy(state.pendingContextHidden.contents(), srcTap, size_t{r.count} * tapRowBytes);
      state.pendingContextStart = state.position;
      state.pendingContextRows = r.count;
    }
    if (proxy_.dist)
      state.ring.note({static_cast<const uint32_t *>(tokensBuf_.contents()) + r.offset, r.count});
    state.position += r.count;
  }
  return {t.gpuSeconds, t.wallSeconds};
}

NemoChonkStepStats NemoChonkModel::finishVerify(NemoPendingCommand &pending) {
  if (!pending.verify) throw std::logic_error("incorrect resident command completion");
  const metal::CommandTiming t = pending.ticket.wait();
  for (const auto &r : std::span(pending.ranges).first(pending.width)) {
    lanes_[r.lane].pending = r.count;
    lanes_[r.lane].offset = r.offset;
  }
  return {t.gpuSeconds, t.wallSeconds};
}

void NemoChonkModel::captureVerifySlot(uint32_t rowIndex, std::span<uint8_t> dst, uint32_t lane) const {
  auto &state = lanes_.at(lane);
  if (rowIndex >= state.pending || dst.size() != stateSnapshotBytes()) {
    throw std::invalid_argument("invalid NemoChonk verify capture slot");
  }
  const uint32_t physRow = state.offset + rowIndex;
  size_t off = 0;
  for (size_t i = 0; i < state.gdp.size(); ++i) {
    const size_t convBytes = state.gdp[i].convState.sizeBytes();
    const auto *convBase = static_cast<const uint8_t *>(gdpVerifySnaps_[i].convSnaps.contents());
    std::memcpy(dst.data() + off, convBase + size_t{physRow} * convBytes, convBytes);
    off += convBytes;
    const size_t ssmBytes = state.gdp[i].ssmState.sizeBytes();
    const auto *ssmBase = static_cast<const uint8_t *>(gdpVerifySnaps_[i].ssmSnaps.contents());
    std::memcpy(dst.data() + off, ssmBase + size_t{physRow} * ssmBytes, ssmBytes);
    off += ssmBytes;
  }
  if (hasMtp_) {
    const size_t rowBytes = state.prevReadout.sizeBytes();
    const auto *src = static_cast<const uint8_t *>(lastNormOut_.contents());
    std::memcpy(dst.data() + off, src + size_t{physRow} * rowBytes, rowBytes);
    off += rowBytes;
  }
  if (hasDFlash_) {
    const uint32_t wantCommitted = rowIndex + 1u;
    if (wantCommitted > state.dflashCommittedInVerify) {
      flushDraftTapRows(lane, state.offset + state.dflashCommittedInVerify,
                        wantCommitted - state.dflashCommittedInVerify,
                        state.position + state.dflashCommittedInVerify);
      state.dflashCommittedInVerify = wantCommitted;
    }
    const auto &win = state.draftWindow->buffer();
    std::memcpy(dst.data() + off, win.contents(), win.sizeBytes());
    off += win.sizeBytes();
  }
}

void NemoChonkModel::commitVerify(uint32_t acceptedRows, uint32_t lane) {
  auto &state = lanes_.at(lane);
  if (!state.pending || acceptedRows > state.pending) {
    throw std::invalid_argument("invalid NemoChonk verify commit count");
  }
  if (acceptedRows > 0) {
    const size_t slot = state.offset + size_t{acceptedRows - 1};
    for (size_t i = 0; i < state.gdp.size(); ++i) {
      const size_t convBytes = state.gdp[i].convState.sizeBytes();
      const auto *convBase = static_cast<const uint8_t *>(gdpVerifySnaps_[i].convSnaps.contents());
      std::memcpy(state.gdp[i].convState.contents(), convBase + slot * convBytes, convBytes);
      const size_t ssmBytes = state.gdp[i].ssmState.sizeBytes();
      const auto *ssmBase = static_cast<const uint8_t *>(gdpVerifySnaps_[i].ssmSnaps.contents());
      std::memcpy(state.gdp[i].ssmState.contents(), ssmBase + slot * ssmBytes, ssmBytes);
    }
    if (hasMtp_) {
      const size_t rowBytes = state.prevReadout.sizeBytes();
      const auto *src = static_cast<const uint8_t *>(lastNormOut_.contents());
      std::memcpy(state.prevReadout.contents(), src + slot * rowBytes, rowBytes);
    }
    if (hasDFlash_) {
      if (acceptedRows > state.dflashCommittedInVerify) {
        const uint32_t rem = acceptedRows - state.dflashCommittedInVerify;
        const size_t tapRowBytes = size_t{dflashLayout_.targetHiddenSize()} * sizeof(uint16_t);
        const auto *srcTap = static_cast<const uint8_t *>(capturedHiddenBuf_.contents()) +
                             size_t{state.offset + state.dflashCommittedInVerify} * tapRowBytes;
        std::memcpy(state.pendingContextHidden.contents(), srcTap, size_t{rem} * tapRowBytes);
        state.pendingContextStart = state.position + state.dflashCommittedInVerify;
        state.pendingContextRows = rem;
      }
      state.dflashCommittedInVerify = 0;
    }
    if (proxy_.dist)
      state.ring.note({static_cast<const uint32_t *>(tokensBuf_.contents()) + state.offset, acceptedRows});
    state.position += acceptedRows;
  }
  state.pending = 0;
  state.mtpDrafted = 0;
  state.dflashDrafted = 0;
}

NemoDFlashProposalDist NemoChonkModel::mtpProposalDist(uint32_t index, uint32_t lane) const {
  const auto &state = lanes_.at(lane);
  if (!useProxy_ || !state.pending || index >= state.mtpDrafted) throw std::out_of_range("MTP proposal index");
  const auto &d = static_cast<const TextProxySampleDist *>(proxy_.dist.contents())[lane * 3u + index];
  // Without a distribution the proposal has probability zero, so verification rejects it.
  if (d.count != TEXT_PROXY_TOP || d.token != draftedToken(index, lane)) return {draftedToken(index, lane), {}, {}};
  return {d.token, {d.ids, d.count}, {d.probs, d.count}};
}

uint32_t NemoChonkModel::dflashProposalCount(uint32_t lane) const {
  const auto &state = lanes_.at(lane);
  if (!hasDFlash_ || !state.dflashDrafted || !state.pending) return 0u;
  const uint32_t size = static_cast<const uint32_t *>(dflashSelector_.treeSizes.contents())[state.predSlot];
  return size > 1u ? std::min<uint32_t>(state.dflashDrafted, size - 1u) : 0u;
}

NemoDFlashProposalDist NemoChonkModel::dflashProposalDist(uint32_t index, uint32_t lane) const {
  const auto &state = lanes_.at(lane);
  if (!hasDFlash_ || index >= state.dflashDrafted) throw std::out_of_range("dflash proposal index");
  const uint32_t token = static_cast<const uint32_t *>(dflashSelector_.treeTokens.contents())
      [uint64_t{state.predSlot} * SPLASH_TARGET_VERIFY_ROWS + index + 1u];
  const auto *cands = static_cast<const uint32_t *>(dflashSelector_.candidates.contents()) +
                      (uint64_t{state.predSlot} * SPLASH_DRAFT_PROPOSAL_TOKENS + index) * SPLASH_DRAFT_CANDIDATES;
  const auto *probs = static_cast<const float *>(dflashSelector_.treeNext.contents()) +
                      (uint64_t{state.predSlot} * SPLASH_TARGET_VERIFY_ROWS + index) * SPLASH_DRAFT_CANDIDATES;
  return {token, {cands, SPLASH_DRAFT_CANDIDATES}, {probs, SPLASH_DRAFT_CANDIDATES}};
}

uint32_t NemoChonkModel::draftedToken(uint32_t index, uint32_t lane) const {
  const auto &state = lanes_.at(lane);
  if (!state.pending || index >= state.pending - 1) throw std::out_of_range("resident draft index");
  return static_cast<const uint32_t *>(tokensBuf_.contents())[state.offset + 1u + index];
}

NemoChonkStepStats NemoChonkModel::runChunk(std::span<const uint32_t> tokens, bool computeLogits) {
  NemoPendingCommand cmd = submitChunk(tokens, computeLogits, {}, {});
  return finishChunk(cmd);
}

NemoChonkStepStats NemoChonkModel::prefill(std::span<const uint32_t> tokens) {
  if (tokens.empty()) throw std::invalid_argument("empty prefill token span");
  NemoChonkStepStats total{};
  size_t off = 0;
  while (off < tokens.size()) {
    const size_t n = std::min<size_t>(options_.maxChunkRows, tokens.size() - off);
    const bool last = (off + n == tokens.size());
    const NemoChonkStepStats st = runChunk(tokens.subspan(off, n), last);
    total.gpuSeconds += st.gpuSeconds;
    total.wallSeconds += st.wallSeconds;
    off += n;
  }
  return total;
}

NemoChonkStepStats NemoChonkModel::decode(uint32_t token) {
  return runChunk({&token, 1}, true);
}

std::span<const float> NemoChonkModel::logits() const noexcept {
  return logitsAt(0);
}

std::span<const float> NemoChonkModel::logitsAt(uint32_t row) const noexcept {
  return {static_cast<const float *>(logitsF32_.contents()) + size_t{row} * config_.vocab, config_.vocab};
}

uint32_t NemoChonkModel::argmaxToken(bool *nonfinite) const noexcept {
  return argmaxTokenAt(0, nonfinite);
}

uint32_t NemoChonkModel::argmaxTokenAt(uint32_t row, bool *nonfinite) const noexcept {
  const auto *parts = static_cast<const NemoArgmaxPartial *>(argmaxBuf_.contents()) + size_t{row} * kArgmaxGroups;
  float bestV = -std::numeric_limits<float>::infinity();
  uint32_t bestI = UINT32_MAX;
  bool bad = false;
  for (uint32_t g = 0; g < kArgmaxGroups; ++g) {
    if (std::isnan(parts[g].val) || parts[g].val == std::numeric_limits<float>::infinity()) {
      bad = true;
      break;
    }
    if (parts[g].val > bestV || (parts[g].val == bestV && parts[g].idx < bestI)) {
      bestV = parts[g].val;
      bestI = parts[g].idx;
    }
  }
  if (nonfinite) *nonfinite = bad;
  return bad ? UINT32_MAX : bestI;
}

} // namespace splash::model
