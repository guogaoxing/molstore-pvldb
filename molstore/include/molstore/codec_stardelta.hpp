#pragma once

#include "molstore/format.hpp"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace molstore {

static constexpr uint32_t kCodecBlockSize = 512; // 32 x 16-lane AVX-512 vectors (zero word-padding waste!)

enum class CoordCodecMode : uint8_t {
    SEQ_DELTA_ADAPTIVE = 0,  // Tier-0 CA/P, HetAtm, Water: sequential delta + adaptive 10^e + AVX-512 BP + exceptions
    STAR_DELTA_ADAPTIVE = 1, // Tier-1 NCO, Tier-2 Sidechain: residue-anchor star-delta + adaptive 10^e + AVX-512 BP
    ALP_FOR_ADAPTIVE = 2,    // ALP-style adaptive 10^e FOR bit-pack (no delta) - used in microbenchmarks
    RAW_F64_ZSTD = 3,        // Ablation baseline: raw float64 + Zstd-L3
};

// Summary stats returned during encoding (for build metrics & precision audit)
struct CodecEncodeStats {
    uint64_t total_values = 0;
    uint64_t blocks_e3 = 0;
    uint64_t blocks_e5 = 0;
    uint64_t blocks_e6 = 0;
    uint64_t blocks_raw = 0;
    uint64_t exception_values = 0;
    uint64_t compressed_bytes = 0;
    bool has_high_prec = false; // true if any block used e>=5 or high-prec exception
};

// ============================================================================
// Low-level 16-lane vertical-interleaved bit-packing (AVX-512 + exact scalar)
// ============================================================================
void bitpack16_encode(const uint32_t* in, uint32_t count, uint8_t bw, std::vector<uint8_t>& out);
void bitpack16_decode_scalar(const uint8_t* src, uint32_t count, uint8_t bw, uint32_t* out);
void bitpack16_decode_avx512(const uint8_t* src, uint32_t count, uint8_t bw, uint32_t* out);

// ============================================================================
// Adaptive-Exponent Residue-Anchored Star-Delta Coordinate Codec (0-ULP exact)
// ============================================================================

// Encode 1D double array with sequential delta (Tier-0 / HetAtm / Water / B-factor)
void encode_seq_delta_f64(
    const double* values,
    uint32_t count,
    const uint8_t* candidate_exps, // e.g. {3, 5, 6} for coords or {2, 3, 5} for B-factors
    uint32_t num_exps,
    std::vector<uint8_t>& out,
    CodecEncodeStats* stats = nullptr);

// Decode 1D sequential delta to bit-exact IEEE-754 float64 (0-ULP guaranteed)
void decode_seq_delta_f64(
    const uint8_t* src,
    size_t src_len,
    uint32_t count,
    double* out,
    bool use_avx512 = true);

// Fast float32 decode for ML / spatial queries
void decode_seq_delta_f32(
    const uint8_t* src,
    size_t src_len,
    uint32_t count,
    float* out,
    bool use_avx512 = true);

// Encode 1D double array as independent Star-Deltas relative to parent anchor values
void encode_star_delta_f64(
    const double* values,
    uint32_t count,
    const double* anchors,          // Tier-0 anchor coordinates [num_anchors]
    const uint32_t* parent_anchor,  // anchor index for each value (kNullUint32 -> anchor 0.0)
    const uint8_t* candidate_exps,
    uint32_t num_exps,
    std::vector<uint8_t>& out,
    CodecEncodeStats* stats = nullptr);

// Decode 1D Star-Delta to bit-exact IEEE-754 float64 (0-ULP guaranteed)
void decode_star_delta_f64(
    const uint8_t* src,
    size_t src_len,
    uint32_t count,
    const double* anchors,
    const uint32_t* parent_anchor,
    double* out,
    bool use_avx512 = true);

// Fast AVX-512 float32 Star-Delta decode (16-wide, zero cross-residue dependency)
void decode_star_delta_f32(
    const uint8_t* src,
    size_t src_len,
    uint32_t count,
    const double* anchors,
    const uint32_t* parent_anchor,
    float* out,
    bool use_avx512 = true);

// Encode/Decode 3D SoA coordinates (x, y, z)
void encode_coords_seq_3d(
    const double* x, const double* y, const double* z,
    uint32_t count,
    std::vector<uint8_t>& out,
    CodecEncodeStats* stats = nullptr);

void decode_coords_seq_3d_f64(
    const uint8_t* src, size_t src_len, uint32_t count,
    double* x, double* y, double* z, bool use_avx512 = true);

void decode_coords_seq_3d_f32(
    const uint8_t* src, size_t src_len, uint32_t count,
    float* x, float* y, float* z, bool use_avx512 = true);

void encode_coords_star_3d(
    const double* x, const double* y, const double* z, uint32_t count,
    const double* ax, const double* ay, const double* az,
    const uint32_t* parent_anchor,
    std::vector<uint8_t>& out,
    CodecEncodeStats* stats = nullptr);

void decode_coords_star_3d_f64(
    const uint8_t* src, size_t src_len, uint32_t count,
    const double* ax, const double* ay, const double* az,
    const uint32_t* parent_anchor,
    double* x, double* y, double* z, bool use_avx512 = true);

void decode_coords_star_3d_f32(
    const uint8_t* src, size_t src_len, uint32_t count,
    const double* ax, const double* ay, const double* az,
    const uint32_t* parent_anchor,
    float* x, float* y, float* z, bool use_avx512 = true);

// Raw float64 + Zstd fallback (for ablation Step 2 / Step 3 comparisons)
void encode_raw_f64_zstd(const double* data, uint32_t count, std::vector<uint8_t>& out, int level = 3);
void decode_raw_f64_zstd(const uint8_t* src, size_t src_len, uint32_t count, double* out);

// ============================================================================
// Non-Coordinate Column Codecs (0-ULP Exact)
// ============================================================================

// Exact bit-preserving RLE for occupancy (99.19% == 1.00)
void encode_rle_f64(const double* values, uint32_t count, std::vector<uint8_t>& out);
void decode_rle_f64(const uint8_t* src, size_t src_len, uint32_t count, double* out);

// Adaptive-exponent sequential delta for B_iso_or_equiv (e in {2, 3, 5})
void encode_bfactor_f64(const double* values, uint32_t count, std::vector<uint8_t>& out, CodecEncodeStats* stats = nullptr);
void decode_bfactor_f64(const uint8_t* src, size_t src_len, uint32_t count, double* out, bool use_avx512 = true);

// Bitpacked unsigned integer arrays (dict IDs, residue indices, model nums)
void encode_u32_bp(const uint32_t* values, uint32_t count, std::vector<uint8_t>& out);
void decode_u32_bp(const uint8_t* src, size_t src_len, uint32_t count, uint32_t* out, bool use_avx512 = true);

// Delta + bitpacked monotonic-ish uint32 (orig_row_idx, atom_site.id)
void encode_u32_delta_bp(const uint32_t* values, uint32_t count, std::vector<uint8_t>& out);
void decode_u32_delta_bp(const uint8_t* src, size_t src_len, uint32_t count, uint32_t* out, bool use_avx512 = true);

// Sparse uint16/int16 arrays (>99% default/null: alt_id, ins_code, formal_charge)
void encode_sparse_u16(const uint16_t* values, uint32_t count, uint16_t default_val, std::vector<uint8_t>& out);
void decode_sparse_u16(const uint8_t* src, size_t src_len, uint32_t count, uint16_t default_val, uint16_t* out);

// General Zstd buffer helpers
void zstd_compress_buf(const void* src, size_t src_len, std::vector<uint8_t>& out, int level = 3);
void zstd_decompress_buf(const uint8_t* src, size_t src_len, std::vector<uint8_t>& out);

// ============================================================================
// Standalone Codec Microbenchmark API (PVLDB Section 6.2)
// ============================================================================
struct CodecBenchEntry {
    std::string codec_name;
    uint64_t raw_bytes = 0;
    uint64_t compressed_bytes = 0;
    double compression_ratio = 0.0;
    double bytes_per_atom = 0.0;
    double encode_gb_s = 0.0;
    double decode_f64_gb_s = 0.0;
    double decode_f32_gb_s = 0.0;
    double max_abs_error = 0.0;
    uint64_t num_ulp_mismatches = 0;
    uint64_t num_gt_1e4_mismatches = 0;
};

// Runs Raw-f64, Zstd-f64, BinaryCIF-x1000, ALP-Adaptive, CA-StarDelta-Scalar, CA-StarDelta-AVX512
std::vector<CodecBenchEntry> benchmark_coord_codecs(
    const double* x, const double* y, const double* z, uint32_t count,
    const double* ax, const double* ay, const double* az,
    const uint32_t* parent_anchor,
    int decode_iters = 10);

// Runtime check for AVX-512 support on current CPU
bool cpu_has_avx512();

} // namespace molstore
