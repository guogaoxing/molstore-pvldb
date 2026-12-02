#include "molstore/codec_stardelta.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <zstd.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace molstore {

namespace {

static constexpr double kPow10[7] = {
    1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0, 1000000.0
};

static constexpr float kInvPow10F32[7] = {
    1.0f, 1e-1f, 1e-2f, 1e-3f, 1e-4f, 1e-5f, 1e-6f
};

static constexpr uint8_t kRawFallbackExp = 0xFF;

inline uint64_t f64_to_u64(double v) {
    uint64_t u;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

inline double u64_to_f64(uint64_t u) {
    double v;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

inline uint8_t bits_required_u64(uint64_t range) {
    if (range == 0) return 0;
    return static_cast<uint8_t>(64 - std::countl_zero(range));
}

inline bool try_quantize_exact(double v, uint8_t exp_code, int64_t& q_out) {
    if (!std::isfinite(v)) return false;
    if (std::fabs(v) > 1e11) return false;
    double scaled = v * kPow10[exp_code];
    int64_t q = std::llround(scaled);
    double recon = static_cast<double>(q) / kPow10[exp_code];
    if (f64_to_u64(recon) != f64_to_u64(v)) return false;
    q_out = q;
    return true;
}

inline void append_bytes(std::vector<uint8_t>& out, const void* p, size_t n) {
    const auto* b = reinterpret_cast<const uint8_t*>(p);
    out.insert(out.end(), b, b + n);
}

template <typename T>
inline void append_pod(std::vector<uint8_t>& out, const T& v) {
    append_bytes(out, &v, sizeof(T));
}

template <typename T>
inline T read_pod(const uint8_t*& p, const uint8_t* end) {
    if (static_cast<size_t>(end - p) < sizeof(T)) {
        throw std::runtime_error("MolStore codec: unexpected end of buffer");
    }
    T v;
    std::memcpy(&v, p, sizeof(T));
    p += sizeof(T);
    return v;
}

inline uint32_t bitpack16_byte_size(uint32_t count, uint8_t bw) {
    if (count == 0 || bw == 0) return 0;
    uint32_t n_groups = (count + 15u) / 16u;
    uint32_t words_per_lane = (n_groups * static_cast<uint32_t>(bw) + 31u) / 32u;
    return words_per_lane * 64u;
}

// Pick best adaptive decimal exponent for a block [0..n)
uint8_t select_best_exponent(const double* vals, uint32_t n,
                             const uint8_t* cand_exps, uint32_t num_exps,
                             uint32_t& out_exc_count) {
    uint8_t best_exp = kRawFallbackExp;
    uint32_t best_exc = n;
    for (uint32_t c = 0; c < num_exps; ++c) {
        uint8_t e = cand_exps[c];
        uint32_t exc = 0;
        for (uint32_t i = 0; i < n; ++i) {
            int64_t q;
            if (!try_quantize_exact(vals[i], e, q)) {
                ++exc;
            }
        }
        if (exc < best_exc) {
            best_exc = exc;
            best_exp = e;
        }
        // Fast accept: <= 1% exceptions at smallest decimal exponent (hits e=3 on 90.35% of PDB!)
        if (exc * 100u <= n) {
            out_exc_count = exc;
            return e;
        }
    }
    out_exc_count = best_exc;
    // If > 40% exceptions even at finest exponent, fall back to raw f64
    if (best_exc * 5u > n * 2u) {
        return kRawFallbackExp;
    }
    return best_exp;
}

// Optimize FOR bit-width + outlier delta patches for a block of int64 deltas
struct FORPlan {
    int32_t min_delta = 0;
    uint8_t bit_width = 0;
    std::vector<uint32_t> packed_u;
    std::vector<std::pair<uint16_t, int64_t>> delta_patches; // (idx, exact_int64_delta)
};

FORPlan plan_for_deltas(const int64_t* deltas, uint32_t n) {
    FORPlan plan;
    plan.packed_u.assign(n, 0);
    if (n == 0) return plan;

    // Sort a scratch copy to inspect quantiles & eliminate chain-break outliers
    std::vector<int64_t> sorted(deltas, deltas + n);
    std::sort(sorted.begin(), sorted.end());

    int64_t full_min = sorted.front();
    int64_t full_max = sorted.back();
    uint64_t full_span = static_cast<uint64_t>(full_max - full_min);
    bool fits_i32_base = (full_min >= INT32_MIN && full_min <= INT32_MAX && full_span <= 0xFFFFFFFFULL);

    // Evaluate candidate symmetric trimming percentiles to prune chain-break outliers
    static constexpr uint32_t kTrimCounts[] = {0, 1, 2, 4, 8, 16, 24};
    uint64_t best_bytes = UINT64_MAX;
    int64_t best_lo = full_min;
    int64_t best_hi = full_max;
    uint8_t best_bw = 32;

    for (uint32_t trim : kTrimCounts) {
        if (trim * 2 >= n) break;
        int64_t lo = sorted[trim];
        int64_t hi = sorted[n - 1 - trim];
        if (lo < INT32_MIN || lo > INT32_MAX) continue;
        uint64_t span = static_cast<uint64_t>(hi - lo);
        if (span > 0x7FFFFFFFULL) continue; // keep <= 31 bits for safe int32 FOR
        uint8_t bw = bits_required_u64(span);
        // Count exact number of values outside [lo, hi]
        uint32_t n_out = 0;
        for (uint32_t i = 0; i < n; ++i) {
            if (deltas[i] < lo || deltas[i] > hi) ++n_out;
        }
        uint64_t bytes = bitpack16_byte_size(n, bw) + static_cast<uint64_t>(n_out) * 10ULL;
        if (bytes < best_bytes) {
            best_bytes = bytes;
            best_lo = lo;
            best_hi = hi;
            best_bw = bw;
        }
    }

    // Fallback if all deltas span > 31 bits (e.g. pathological synthetic data): center on median
    if (best_bytes == UINT64_MAX) {
        int64_t med = sorted[n / 2];
        int64_t lo = std::clamp<int64_t>(med, INT32_MIN, INT32_MAX);
        best_lo = lo;
        best_hi = lo;
        best_bw = 0;
        (void)fits_i32_base;
    }

    plan.min_delta = static_cast<int32_t>(best_lo);
    plan.bit_width = best_bw;
    for (uint32_t i = 0; i < n; ++i) {
        if (deltas[i] >= best_lo && deltas[i] <= best_hi) {
            plan.packed_u[i] = static_cast<uint32_t>(deltas[i] - best_lo);
        } else {
            plan.packed_u[i] = 0;
            plan.delta_patches.emplace_back(static_cast<uint16_t>(i), deltas[i]);
        }
    }
    return plan;
}

#pragma pack(push, 1)
struct CoordBlockHeader {
    uint8_t exp_code;         // 0..6, or 0xFF raw f64
    uint8_t bit_width;        // 0..32
    uint8_t flags;            // bit0=use_i64_math
    uint8_t reserved;
    uint16_t num_delta_patch; // outlier delta overrides (before prefix sum or star add)
    uint16_t num_ieee_exc;    // exact IEEE-754 bit overrides (after float conversion)
    int64_t base_q;           // initial anchor for SEQ_DELTA (0 for STAR_DELTA)
    int32_t min_delta;        // FOR bias
};
#pragma pack(pop)
static_assert(sizeof(CoordBlockHeader) == 20, "CoordBlockHeader size check");

} // namespace

// ============================================================================
// Runtime CPU AVX-512 Feature Detection
// ============================================================================
bool cpu_has_avx512() {
#if defined(__AVX512F__) && (defined(__GNUC__) || defined(__clang__))
    return __builtin_cpu_supports("avx512f") != 0;
#elif defined(__AVX512F__)
    return true;
#else
    return false;
#endif
}

// ============================================================================
// 16-Lane Vertical Interleaved Bit-Packing (AVX-512 + Exact Scalar)
// ============================================================================
void bitpack16_encode(const uint32_t* in, uint32_t count, uint8_t bw, std::vector<uint8_t>& out) {
    if (count == 0 || bw == 0) return;
    uint32_t n_groups = (count + 15u) / 16u;
    if (bw == 32) {
        size_t old_sz = out.size();
        out.resize(old_sz + static_cast<size_t>(n_groups) * 64u, 0);
        std::memcpy(out.data() + old_sz, in, static_cast<size_t>(count) * sizeof(uint32_t));
        return;
    }

    uint32_t mask = (1u << bw) - 1u;
    uint32_t word[16] = {0};
    uint32_t bit_pos = 0;

    size_t out_bytes = bitpack16_byte_size(count, bw);
    size_t old_sz = out.size();
    out.resize(old_sz + out_bytes);
    uint8_t* dst = out.data() + old_sz;

    for (uint32_t g = 0; g < n_groups; ++g) {
        uint32_t base = g * 16u;
        uint32_t vals[16];
        for (uint32_t l = 0; l < 16u; ++l) {
            vals[l] = (base + l < count) ? (in[base + l] & mask) : 0u;
            word[l] |= (vals[l] << bit_pos);
        }
        if (bit_pos + bw >= 32u) {
            std::memcpy(dst, word, 64);
            dst += 64;
            uint32_t rem = 32u - bit_pos;
            uint32_t spill = bit_pos + bw - 32u;
            if (spill > 0) {
                for (uint32_t l = 0; l < 16u; ++l) {
                    word[l] = vals[l] >> rem;
                }
            } else {
                std::memset(word, 0, 64);
            }
            bit_pos = spill;
        } else {
            bit_pos += bw;
        }
    }
    if (bit_pos > 0) {
        std::memcpy(dst, word, 64);
    }
}

void bitpack16_decode_scalar(const uint8_t* src, uint32_t count, uint8_t bw, uint32_t* out) {
    if (count == 0) return;
    if (bw == 0) {
        std::memset(out, 0, static_cast<size_t>(count) * sizeof(uint32_t));
        return;
    }
    if (bw == 32) {
        std::memcpy(out, src, static_cast<size_t>(count) * sizeof(uint32_t));
        return;
    }

    uint32_t n_groups = (count + 15u) / 16u;
    uint32_t mask = (1u << bw) - 1u;
    const uint32_t* wptr = reinterpret_cast<const uint32_t*>(src);
    uint32_t cur[16];
    std::memcpy(cur, wptr, 64);
    wptr += 16;
    uint32_t bit_pos = 0;

    for (uint32_t g = 0; g < n_groups; ++g) {
        uint32_t vals[16];
        for (uint32_t l = 0; l < 16u; ++l) {
            vals[l] = cur[l] >> bit_pos;
        }
        if (bit_pos + bw >= 32u) {
            uint32_t rem = 32u - bit_pos;
            uint32_t spill = bit_pos + bw - 32u;
            if (g + 1u < n_groups || spill > 0) {
                std::memcpy(cur, wptr, 64);
                wptr += 16;
                if (spill > 0) {
                    for (uint32_t l = 0; l < 16u; ++l) {
                        vals[l] |= (cur[l] << rem);
                    }
                }
            }
            bit_pos = spill;
        } else {
            bit_pos += bw;
        }
        uint32_t base = g * 16u;
        uint32_t lanes = std::min<uint32_t>(16u, count - base);
        for (uint32_t l = 0; l < lanes; ++l) {
            out[base + l] = vals[l] & mask;
        }
    }
}

void bitpack16_decode_avx512(const uint8_t* src, uint32_t count, uint8_t bw, uint32_t* out) {
#if defined(__AVX512F__)
    if (count == 0) return;
    if (bw == 0) {
        std::memset(out, 0, static_cast<size_t>(count) * sizeof(uint32_t));
        return;
    }
    if (bw == 32) {
        std::memcpy(out, src, static_cast<size_t>(count) * sizeof(uint32_t));
        return;
    }

    uint32_t n_groups = (count + 15u) / 16u;
    const __m512i vmask = _mm512_set1_epi32(static_cast<int>((1u << bw) - 1u));
    const uint32_t* wptr = reinterpret_cast<const uint32_t*>(src);
    __m512i cur = _mm512_loadu_si512(wptr);
    wptr += 16;
    uint32_t bit_pos = 0;

    for (uint32_t g = 0; g < n_groups; ++g) {
        __m512i val = _mm512_srli_epi32(cur, bit_pos);
        if (bit_pos + bw >= 32u) {
            uint32_t rem = 32u - bit_pos;
            uint32_t spill = bit_pos + bw - 32u;
            if (g + 1u < n_groups || spill > 0) {
                cur = _mm512_loadu_si512(wptr);
                wptr += 16;
                if (spill > 0) {
                    val = _mm512_or_si512(val, _mm512_slli_epi32(cur, rem));
                }
            }
            bit_pos = spill;
        } else {
            bit_pos += bw;
        }
        val = _mm512_and_si512(val, vmask);
        uint32_t base = g * 16u;
        if (base + 16u <= count) {
            _mm512_storeu_si512(out + base, val);
        } else {
            alignas(64) uint32_t tmp[16];
            _mm512_store_si512(tmp, val);
            std::memcpy(out + base, tmp, static_cast<size_t>(count - base) * sizeof(uint32_t));
        }
    }
#else
    bitpack16_decode_scalar(src, count, bw, out);
#endif
}

// ============================================================================
// Sequential Delta Adaptive-Exponent Codec (Tier-0 CA/P, HetAtm, Water, B-factor)
// ============================================================================
void encode_seq_delta_f64(
    const double* values,
    uint32_t count,
    const uint8_t* candidate_exps,
    uint32_t num_exps,
    std::vector<uint8_t>& out,
    CodecEncodeStats* stats) {

    size_t start_sz = out.size();
    uint32_t num_blocks = (count + kCodecBlockSize - 1u) / kCodecBlockSize;
    append_pod<uint32_t>(out, count);
    append_pod<uint32_t>(out, num_blocks);

    std::vector<int64_t> deltas;
    std::vector<std::pair<uint16_t, uint64_t>> ieee_excs;

    for (uint32_t b = 0; b < num_blocks; ++b) {
        uint32_t offset = b * kCodecBlockSize;
        uint32_t n = std::min<uint32_t>(kCodecBlockSize, count - offset);
        const double* blk = values + offset;

        uint32_t exc_est = 0;
        uint8_t e = select_best_exponent(blk, n, candidate_exps, num_exps, exc_est);

        if (e == kRawFallbackExp) {
            CoordBlockHeader hdr{};
            hdr.exp_code = kRawFallbackExp;
            append_pod(out, hdr);
            append_bytes(out, blk, static_cast<size_t>(n) * sizeof(double));
            if (stats) {
                stats->blocks_raw++;
                stats->has_high_prec = true;
            }
            continue;
        }

        deltas.resize(n);
        ieee_excs.clear();
        bool need_i64 = false;

        int64_t prev_q = 0;
        int64_t base_q = 0;
        for (uint32_t i = 0; i < n; ++i) {
            int64_t q = 0;
            if (!try_quantize_exact(blk[i], e, q)) {
                ieee_excs.emplace_back(static_cast<uint16_t>(i), f64_to_u64(blk[i]));
                // Keep running quantized trajectory smooth if finite
                if (std::isfinite(blk[i]) && std::fabs(blk[i]) < 1e11) {
                    q = std::llround(blk[i] * kPow10[e]);
                } else {
                    q = prev_q;
                }
            }
            if (q > 2000000000LL || q < -2000000000LL) need_i64 = true;
            if (i == 0) {
                base_q = q;
                deltas[0] = 0;
            } else {
                deltas[i] = q - prev_q;
            }
            prev_q = q;
        }

        FORPlan plan = plan_for_deltas(deltas.data(), n);

        CoordBlockHeader hdr{};
        hdr.exp_code = e;
        hdr.bit_width = plan.bit_width;
        hdr.flags = need_i64 ? 1u : 0u;
        hdr.num_delta_patch = static_cast<uint16_t>(plan.delta_patches.size());
        hdr.num_ieee_exc = static_cast<uint16_t>(ieee_excs.size());
        hdr.base_q = base_q;
        hdr.min_delta = plan.min_delta;
        append_pod(out, hdr);

        bitpack16_encode(plan.packed_u.data(), n, plan.bit_width, out);
        for (const auto& dp : plan.delta_patches) {
            append_pod<uint16_t>(out, dp.first);
            append_pod<int64_t>(out, dp.second);
        }
        for (const auto& ex : ieee_excs) {
            append_pod<uint16_t>(out, ex.first);
            append_pod<uint64_t>(out, ex.second);
        }

        if (stats) {
            if (e <= 3) stats->blocks_e3++;
            else if (e == 5) { stats->blocks_e5++; stats->has_high_prec = true; }
            else { stats->blocks_e6++; stats->has_high_prec = true; }
            stats->exception_values += ieee_excs.size();
            if (!ieee_excs.empty()) stats->has_high_prec = true;
        }
    }

    if (stats) {
        stats->total_values += count;
        stats->compressed_bytes += (out.size() - start_sz);
    }
}

void decode_seq_delta_f64(
    const uint8_t* src,
    size_t src_len,
    uint32_t count,
    double* out,
    bool use_avx512) {

    const uint8_t* p = src;
    const uint8_t* end = src + src_len;
    uint32_t stored_count = read_pod<uint32_t>(p, end);
    uint32_t num_blocks = read_pod<uint32_t>(p, end);
    if (stored_count != count) {
        throw std::runtime_error("decode_seq_delta_f64: count mismatch");
    }

    alignas(64) uint32_t unpacked[kCodecBlockSize];
    alignas(64) int64_t deltas64[kCodecBlockSize];
    alignas(64) int32_t q32[kCodecBlockSize];

    const bool avx = use_avx512 && cpu_has_avx512();

    for (uint32_t b = 0; b < num_blocks; ++b) {
        uint32_t offset = b * kCodecBlockSize;
        uint32_t n = std::min<uint32_t>(kCodecBlockSize, count - offset);
        double* dst = out + offset;

        CoordBlockHeader hdr = read_pod<CoordBlockHeader>(p, end);
        if (hdr.exp_code == kRawFallbackExp) {
            size_t bytes = static_cast<size_t>(n) * sizeof(double);
            if (static_cast<size_t>(end - p) < bytes) throw std::runtime_error("raw block truncated");
            std::memcpy(dst, p, bytes);
            p += bytes;
            continue;
        }

        uint32_t bp_bytes = bitpack16_byte_size(n, hdr.bit_width);
        if (static_cast<size_t>(end - p) < bp_bytes) throw std::runtime_error("bp block truncated");

        if (avx) {
            bitpack16_decode_avx512(p, n, hdr.bit_width, unpacked);
        } else {
            bitpack16_decode_scalar(p, n, hdr.bit_width, unpacked);
        }
        p += bp_bytes;

        const double scale = kPow10[hdr.exp_code];
        const int64_t min_d = hdr.min_delta;
        bool use_i64 = (hdr.flags & 1u) != 0;

        if (!use_i64 && hdr.num_delta_patch == 0) {
            // Fast int32 prefix sum + AVX-512 exact f64 conversion
            int32_t acc = static_cast<int32_t>(hdr.base_q);
            q32[0] = acc;
            for (uint32_t i = 1; i < n; ++i) {
                acc += static_cast<int32_t>(unpacked[i]) + hdr.min_delta;
                q32[i] = acc;
            }
#if defined(__AVX512F__)
            if (avx) {
                const __m512d vscale = _mm512_set1_pd(scale);
                uint32_t i = 0;
                for (; i + 8u <= n; i += 8u) {
                    __m256i vi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q32 + i));
                    __m512d vd = _mm512_div_pd(_mm512_cvtepi32_pd(vi), vscale);
                    _mm512_storeu_pd(dst + i, vd);
                }
                for (; i < n; ++i) {
                    dst[i] = static_cast<double>(q32[i]) / scale;
                }
            } else
#endif
            {
                for (uint32_t i = 0; i < n; ++i) {
                    dst[i] = static_cast<double>(q32[i]) / scale;
                }
            }
        } else {
            for (uint32_t i = 0; i < n; ++i) {
                deltas64[i] = static_cast<int64_t>(unpacked[i]) + min_d;
            }
            for (uint16_t k = 0; k < hdr.num_delta_patch; ++k) {
                uint16_t idx = read_pod<uint16_t>(p, end);
                int64_t dval = read_pod<int64_t>(p, end);
                if (idx < n) deltas64[idx] = dval;
            }
            int64_t acc = hdr.base_q;
            dst[0] = static_cast<double>(acc) / scale;
            for (uint32_t i = 1; i < n; ++i) {
                acc += deltas64[i];
                dst[i] = static_cast<double>(acc) / scale;
            }
        }

        // Exact 0-ULP IEEE-754 exception patching
        for (uint16_t k = 0; k < hdr.num_ieee_exc; ++k) {
            uint16_t idx = read_pod<uint16_t>(p, end);
            uint64_t bits = read_pod<uint64_t>(p, end);
            if (idx < n) dst[idx] = u64_to_f64(bits);
        }
    }
}

void decode_seq_delta_f32(
    const uint8_t* src,
    size_t src_len,
    uint32_t count,
    float* out,
    bool use_avx512) {

    const uint8_t* p = src;
    const uint8_t* end = src + src_len;
    uint32_t stored_count = read_pod<uint32_t>(p, end);
    uint32_t num_blocks = read_pod<uint32_t>(p, end);
    if (stored_count != count) {
        throw std::runtime_error("decode_seq_delta_f32: count mismatch");
    }

    alignas(64) uint32_t unpacked[kCodecBlockSize];
    alignas(64) int64_t deltas64[kCodecBlockSize];
    alignas(64) int32_t q32[kCodecBlockSize];
    const bool avx = use_avx512 && cpu_has_avx512();

    for (uint32_t b = 0; b < num_blocks; ++b) {
        uint32_t offset = b * kCodecBlockSize;
        uint32_t n = std::min<uint32_t>(kCodecBlockSize, count - offset);
        float* dst = out + offset;

        CoordBlockHeader hdr = read_pod<CoordBlockHeader>(p, end);
        if (hdr.exp_code == kRawFallbackExp) {
            for (uint32_t i = 0; i < n; ++i) {
                dst[i] = static_cast<float>(read_pod<double>(p, end));
            }
            continue;
        }

        uint32_t bp_bytes = bitpack16_byte_size(n, hdr.bit_width);
        if (avx) bitpack16_decode_avx512(p, n, hdr.bit_width, unpacked);
        else bitpack16_decode_scalar(p, n, hdr.bit_width, unpacked);
        p += bp_bytes;

        const float inv_scale = kInvPow10F32[hdr.exp_code];
        const double scale = kPow10[hdr.exp_code];
        bool use_i64 = (hdr.flags & 1u) != 0;

        if (!use_i64 && hdr.num_delta_patch == 0) {
            int32_t acc = static_cast<int32_t>(hdr.base_q);
            q32[0] = acc;
            for (uint32_t i = 1; i < n; ++i) {
                acc += static_cast<int32_t>(unpacked[i]) + hdr.min_delta;
                q32[i] = acc;
            }
#if defined(__AVX512F__)
            if (avx) {
                const __m512 vinv = _mm512_set1_ps(inv_scale);
                uint32_t i = 0;
                for (; i + 16u <= n; i += 16u) {
                    __m512i vi = _mm512_loadu_si512(q32 + i);
                    __m512 vf = _mm512_mul_ps(_mm512_cvtepi32_ps(vi), vinv);
                    _mm512_storeu_ps(dst + i, vf);
                }
                for (; i < n; ++i) dst[i] = static_cast<float>(q32[i]) * inv_scale;
            } else
#endif
            {
                for (uint32_t i = 0; i < n; ++i) dst[i] = static_cast<float>(q32[i]) * inv_scale;
            }
        } else {
            for (uint32_t i = 0; i < n; ++i) deltas64[i] = static_cast<int64_t>(unpacked[i]) + hdr.min_delta;
            for (uint16_t k = 0; k < hdr.num_delta_patch; ++k) {
                uint16_t idx = read_pod<uint16_t>(p, end);
                int64_t dval = read_pod<int64_t>(p, end);
                if (idx < n) deltas64[idx] = dval;
            }
            int64_t acc = hdr.base_q;
            dst[0] = static_cast<float>(static_cast<double>(acc) / scale);
            for (uint32_t i = 1; i < n; ++i) {
                acc += deltas64[i];
                dst[i] = static_cast<float>(static_cast<double>(acc) / scale);
            }
        }

        for (uint16_t k = 0; k < hdr.num_ieee_exc; ++k) {
            uint16_t idx = read_pod<uint16_t>(p, end);
            uint64_t bits = read_pod<uint64_t>(p, end);
            if (idx < n) dst[idx] = static_cast<float>(u64_to_f64(bits));
        }
    }
}

inline int64_t quantize_anchor_rne(double av, double scale) {
    if (!std::isfinite(av) || std::fabs(av) >= 1e11) return 0LL;
#if defined(__x86_64__) || defined(_M_X64)
    return static_cast<int64_t>(_mm_cvtsd_si64(_mm_set_sd(av * scale)));
#else
    return static_cast<int64_t>(std::llrint(av * scale));
#endif
}

inline int32_t quantize_anchor_rne_i32(double av, double scale) {
    if (!std::isfinite(av) || std::fabs(av) >= 1e11) return 0;
#if defined(__x86_64__) || defined(_M_X64)
    return _mm_cvtsd_si32(_mm_set_sd(av * scale));
#else
    return static_cast<int32_t>(std::lrint(av * scale));
#endif
}

// ============================================================================
// Residue-Anchored Star-Delta Codec (Tier-1 NCO & Tier-2 Sidechains)
// Zero cross-residue dependency -> Full 16-lane AVX-512 vector parallelism!
// ============================================================================
void encode_star_delta_f64(
    const double* values,
    uint32_t count,
    const double* anchors,
    const uint32_t* parent_anchor,
    const uint8_t* candidate_exps,
    uint32_t num_exps,
    std::vector<uint8_t>& out,
    CodecEncodeStats* stats) {

    size_t start_sz = out.size();
    uint32_t num_blocks = (count + kCodecBlockSize - 1u) / kCodecBlockSize;
    append_pod<uint32_t>(out, count);
    append_pod<uint32_t>(out, num_blocks);

    std::vector<int64_t> deltas;
    std::vector<std::pair<uint16_t, uint64_t>> ieee_excs;

    for (uint32_t b = 0; b < num_blocks; ++b) {
        uint32_t offset = b * kCodecBlockSize;
        uint32_t n = std::min<uint32_t>(kCodecBlockSize, count - offset);
        const double* blk = values + offset;
        const uint32_t* blk_par = parent_anchor + offset;

        uint32_t exc_est = 0;
        uint8_t e = select_best_exponent(blk, n, candidate_exps, num_exps, exc_est);

        if (e == kRawFallbackExp) {
            CoordBlockHeader hdr{};
            hdr.exp_code = kRawFallbackExp;
            append_pod(out, hdr);
            append_bytes(out, blk, static_cast<size_t>(n) * sizeof(double));
            if (stats) {
                stats->blocks_raw++;
                stats->has_high_prec = true;
            }
            continue;
        }

        deltas.resize(n);
        ieee_excs.clear();
        bool need_i64 = false;
        const double scale = kPow10[e];

        for (uint32_t i = 0; i < n; ++i) {
            uint32_t anc_idx = blk_par[i];
            double anc_v = (anc_idx != kNullUint32) ? anchors[anc_idx] : 0.0;
            int64_t q_anc = quantize_anchor_rne(anc_v, scale);

            int64_t q = 0;
            if (!try_quantize_exact(blk[i], e, q)) {
                ieee_excs.emplace_back(static_cast<uint16_t>(i), f64_to_u64(blk[i]));
                deltas[i] = 0; // zero inline delta so exception never inflates bit-width!
            } else {
                int64_t d = q - q_anc;
                // Explicit bit-exact decode verification (guards against mixed anchor/child exponent or overflow)
                double check_recon = static_cast<double>(q_anc + d) / scale;
                if (f64_to_u64(check_recon) != f64_to_u64(blk[i])) {
                    ieee_excs.emplace_back(static_cast<uint16_t>(i), f64_to_u64(blk[i]));
                    deltas[i] = 0;
                } else {
                    deltas[i] = d;
                    if (q > 2000000000LL || q < -2000000000LL ||
                        q_anc > 2000000000LL || q_anc < -2000000000LL ||
                        d > 1000000000LL || d < -1000000000LL) {
                        need_i64 = true;
                    }
                }
            }
        }

        FORPlan plan = plan_for_deltas(deltas.data(), n);

        CoordBlockHeader hdr{};
        hdr.exp_code = e;
        hdr.bit_width = plan.bit_width;
        hdr.flags = need_i64 ? 1u : 0u;
        hdr.num_delta_patch = static_cast<uint16_t>(plan.delta_patches.size());
        hdr.num_ieee_exc = static_cast<uint16_t>(ieee_excs.size());
        hdr.base_q = 0;
        hdr.min_delta = plan.min_delta;
        append_pod(out, hdr);

        bitpack16_encode(plan.packed_u.data(), n, plan.bit_width, out);
        for (const auto& dp : plan.delta_patches) {
            append_pod<uint16_t>(out, dp.first);
            append_pod<int64_t>(out, dp.second);
        }
        for (const auto& ex : ieee_excs) {
            append_pod<uint16_t>(out, ex.first);
            append_pod<uint64_t>(out, ex.second);
        }

        if (stats) {
            if (e <= 3) stats->blocks_e3++;
            else if (e == 5) { stats->blocks_e5++; stats->has_high_prec = true; }
            else { stats->blocks_e6++; stats->has_high_prec = true; }
            stats->exception_values += ieee_excs.size();
            if (!ieee_excs.empty()) stats->has_high_prec = true;
        }
    }

    if (stats) {
        stats->total_values += count;
        stats->compressed_bytes += (out.size() - start_sz);
    }
}

void decode_star_delta_f64(
    const uint8_t* src,
    size_t src_len,
    uint32_t count,
    const double* anchors,
    const uint32_t* parent_anchor,
    double* out,
    bool use_avx512) {

    const uint8_t* p = src;
    const uint8_t* end = src + src_len;
    uint32_t stored_count = read_pod<uint32_t>(p, end);
    uint32_t num_blocks = read_pod<uint32_t>(p, end);
    if (stored_count != count) {
        throw std::runtime_error("decode_star_delta_f64: count mismatch");
    }

    alignas(64) uint32_t unpacked[kCodecBlockSize];
    alignas(64) int32_t anc_q32[kCodecBlockSize];
    const bool avx = use_avx512 && cpu_has_avx512();

    for (uint32_t b = 0; b < num_blocks; ++b) {
        uint32_t offset = b * kCodecBlockSize;
        uint32_t n = std::min<uint32_t>(kCodecBlockSize, count - offset);
        const uint32_t* blk_par = parent_anchor + offset;
        double* dst = out + offset;

        CoordBlockHeader hdr = read_pod<CoordBlockHeader>(p, end);
        if (hdr.exp_code == kRawFallbackExp) {
            size_t bytes = static_cast<size_t>(n) * sizeof(double);
            std::memcpy(dst, p, bytes);
            p += bytes;
            continue;
        }

        uint32_t bp_bytes = bitpack16_byte_size(n, hdr.bit_width);
        if (avx) bitpack16_decode_avx512(p, n, hdr.bit_width, unpacked);
        else bitpack16_decode_scalar(p, n, hdr.bit_width, unpacked);
        p += bp_bytes;

        const double scale = kPow10[hdr.exp_code];
        bool use_i64 = (hdr.flags & 1u) != 0;

        if (!use_i64) {
            // Fast single-instruction hardware anchor quantization with residue run caching (4-8 atoms share 1 CA!)
            uint32_t last_ai = kNullUint32 - 1u;
            int32_t last_qa = 0;
            for (uint32_t i = 0; i < n; ++i) {
                uint32_t ai = blk_par[i];
                if (ai != last_ai) {
                    last_ai = ai;
                    last_qa = (ai != kNullUint32) ? quantize_anchor_rne_i32(anchors[ai], scale) : 0;
                }
                anc_q32[i] = last_qa;
            }
#if defined(__AVX512F__)
            if (avx) {
                const __m512i vmin = _mm512_set1_epi32(hdr.min_delta);
                const __m512d vscale = _mm512_set1_pd(scale);
                uint32_t i = 0;
                for (; i + 16u <= n; i += 16u) {
                    __m512i vu = _mm512_load_si512(unpacked + i);
                    __m512i vd = _mm512_add_epi32(vu, vmin);
                    __m512i va = _mm512_load_si512(anc_q32 + i);
                    __m512i vq = _mm512_add_epi32(va, vd);
                    __m256i lo = _mm512_castsi512_si256(vq);
                    __m256i hi = _mm512_extracti32x8_epi32(vq, 1);
                    _mm512_storeu_pd(dst + i,      _mm512_div_pd(_mm512_cvtepi32_pd(lo), vscale));
                    _mm512_storeu_pd(dst + i + 8u, _mm512_div_pd(_mm512_cvtepi32_pd(hi), vscale));
                }
                for (; i < n; ++i) {
                    int64_t q = static_cast<int64_t>(anc_q32[i]) + static_cast<int64_t>(unpacked[i]) + hdr.min_delta;
                    dst[i] = static_cast<double>(q) / scale;
                }
            } else
#endif
            {
                for (uint32_t i = 0; i < n; ++i) {
                    int64_t q = static_cast<int64_t>(anc_q32[i]) + static_cast<int64_t>(unpacked[i]) + hdr.min_delta;
                    dst[i] = static_cast<double>(q) / scale;
                }
            }
            // Apply outlier delta patches
            for (uint16_t k = 0; k < hdr.num_delta_patch; ++k) {
                uint16_t idx = read_pod<uint16_t>(p, end);
                int64_t dval = read_pod<int64_t>(p, end);
                if (idx < n) {
                    uint32_t ai = blk_par[idx];
                    double av = (ai != kNullUint32) ? anchors[ai] : 0.0;
                    int64_t qa = quantize_anchor_rne(av, scale);
                    dst[idx] = static_cast<double>(qa + dval) / scale;
                }
            }
        } else {
            for (uint32_t i = 0; i < n; ++i) {
                uint32_t ai = blk_par[i];
                double av = (ai != kNullUint32) ? anchors[ai] : 0.0;
                int64_t qa = quantize_anchor_rne(av, scale);
                int64_t d = static_cast<int64_t>(unpacked[i]) + hdr.min_delta;
                dst[i] = static_cast<double>(qa + d) / scale;
            }
            for (uint16_t k = 0; k < hdr.num_delta_patch; ++k) {
                uint16_t idx = read_pod<uint16_t>(p, end);
                int64_t dval = read_pod<int64_t>(p, end);
                if (idx < n) {
                    uint32_t ai = blk_par[idx];
                    double av = (ai != kNullUint32) ? anchors[ai] : 0.0;
                    int64_t qa = quantize_anchor_rne(av, scale);
                    dst[idx] = static_cast<double>(qa + dval) / scale;
                }
            }
        }

        // Exact 0-ULP IEEE-754 exceptions
        for (uint16_t k = 0; k < hdr.num_ieee_exc; ++k) {
            uint16_t idx = read_pod<uint16_t>(p, end);
            uint64_t bits = read_pod<uint64_t>(p, end);
            if (idx < n) dst[idx] = u64_to_f64(bits);
        }
    }
}

void decode_star_delta_f32(
    const uint8_t* src,
    size_t src_len,
    uint32_t count,
    const double* anchors,
    const uint32_t* parent_anchor,
    float* out,
    bool use_avx512) {

    const uint8_t* p = src;
    const uint8_t* end = src + src_len;
    uint32_t stored_count = read_pod<uint32_t>(p, end);
    uint32_t num_blocks = read_pod<uint32_t>(p, end);
    if (stored_count != count) {
        throw std::runtime_error("decode_star_delta_f32: count mismatch");
    }

    alignas(64) uint32_t unpacked[kCodecBlockSize];
    alignas(64) int32_t anc_q32[kCodecBlockSize];
    const bool avx = use_avx512 && cpu_has_avx512();

    for (uint32_t b = 0; b < num_blocks; ++b) {
        uint32_t offset = b * kCodecBlockSize;
        uint32_t n = std::min<uint32_t>(kCodecBlockSize, count - offset);
        const uint32_t* blk_par = parent_anchor + offset;
        float* dst = out + offset;

        CoordBlockHeader hdr = read_pod<CoordBlockHeader>(p, end);
        if (hdr.exp_code == kRawFallbackExp) {
            for (uint32_t i = 0; i < n; ++i) dst[i] = static_cast<float>(read_pod<double>(p, end));
            continue;
        }

        uint32_t bp_bytes = bitpack16_byte_size(n, hdr.bit_width);
        if (avx) bitpack16_decode_avx512(p, n, hdr.bit_width, unpacked);
        else bitpack16_decode_scalar(p, n, hdr.bit_width, unpacked);
        p += bp_bytes;

        const double scale = kPow10[hdr.exp_code];
        const float inv_scale = kInvPow10F32[hdr.exp_code];
        bool use_i64 = (hdr.flags & 1u) != 0;

        if (!use_i64) {
            uint32_t last_ai = kNullUint32 - 1u;
            int32_t last_qa = 0;
            for (uint32_t i = 0; i < n; ++i) {
                uint32_t ai = blk_par[i];
                if (ai != last_ai) {
                    last_ai = ai;
                    last_qa = (ai != kNullUint32) ? quantize_anchor_rne_i32(anchors[ai], scale) : 0;
                }
                anc_q32[i] = last_qa;
            }
#if defined(__AVX512F__)
            if (avx) {
                const __m512i vmin = _mm512_set1_epi32(hdr.min_delta);
                const __m512 vinv = _mm512_set1_ps(inv_scale);
                uint32_t i = 0;
                for (; i + 16u <= n; i += 16u) {
                    __m512i vu = _mm512_load_si512(unpacked + i);
                    __m512i vd = _mm512_add_epi32(vu, vmin);
                    __m512i va = _mm512_load_si512(anc_q32 + i);
                    __m512i vq = _mm512_add_epi32(va, vd);
                    _mm512_storeu_ps(dst + i, _mm512_mul_ps(_mm512_cvtepi32_ps(vq), vinv));
                }
                for (; i < n; ++i) {
                    int64_t q = static_cast<int64_t>(anc_q32[i]) + static_cast<int64_t>(unpacked[i]) + hdr.min_delta;
                    dst[i] = static_cast<float>(q) * inv_scale;
                }
            } else
#endif
            {
                for (uint32_t i = 0; i < n; ++i) {
                    int64_t q = static_cast<int64_t>(anc_q32[i]) + static_cast<int64_t>(unpacked[i]) + hdr.min_delta;
                    dst[i] = static_cast<float>(q) * inv_scale;
                }
            }
        } else {
            for (uint32_t i = 0; i < n; ++i) {
                uint32_t ai = blk_par[i];
                double av = (ai != kNullUint32) ? anchors[ai] : 0.0;
                int64_t qa = quantize_anchor_rne(av, scale);
                int64_t d = static_cast<int64_t>(unpacked[i]) + hdr.min_delta;
                dst[i] = static_cast<float>(static_cast<double>(qa + d) / scale);
            }
        }

        for (uint16_t k = 0; k < hdr.num_delta_patch; ++k) {
            uint16_t idx = read_pod<uint16_t>(p, end);
            int64_t dval = read_pod<int64_t>(p, end);
            if (idx < n) {
                uint32_t ai = blk_par[idx];
                double av = (ai != kNullUint32) ? anchors[ai] : 0.0;
                int64_t qa = quantize_anchor_rne(av, scale);
                dst[idx] = static_cast<float>(static_cast<double>(qa + dval) / scale);
            }
        }
        for (uint16_t k = 0; k < hdr.num_ieee_exc; ++k) {
            uint16_t idx = read_pod<uint16_t>(p, end);
            uint64_t bits = read_pod<uint64_t>(p, end);
            if (idx < n) dst[idx] = static_cast<float>(u64_to_f64(bits));
        }
    }
}

// ============================================================================
// 3D Coordinate Wrappers
// ============================================================================
static constexpr uint8_t kCoordExps[3] = {3, 5, 6};
static constexpr uint8_t kBFactorExps[3] = {2, 3, 5};

void encode_coords_seq_3d(
    const double* x, const double* y, const double* z,
    uint32_t count, std::vector<uint8_t>& out, CodecEncodeStats* stats) {

    std::vector<uint8_t> bx, by, bz;
    encode_seq_delta_f64(x, count, kCoordExps, 3, bx, stats);
    encode_seq_delta_f64(y, count, kCoordExps, 3, by, stats);
    encode_seq_delta_f64(z, count, kCoordExps, 3, bz, stats);
    append_pod<uint32_t>(out, static_cast<uint32_t>(bx.size()));
    append_pod<uint32_t>(out, static_cast<uint32_t>(by.size()));
    append_pod<uint32_t>(out, static_cast<uint32_t>(bz.size()));
    append_bytes(out, bx.data(), bx.size());
    append_bytes(out, by.data(), by.size());
    append_bytes(out, bz.data(), bz.size());
}

void decode_coords_seq_3d_f64(
    const uint8_t* src, size_t src_len, uint32_t count,
    double* x, double* y, double* z, bool use_avx512) {
    const uint8_t* p = src;
    const uint8_t* end = src + src_len;
    uint32_t lx = read_pod<uint32_t>(p, end);
    uint32_t ly = read_pod<uint32_t>(p, end);
    uint32_t lz = read_pod<uint32_t>(p, end);
    decode_seq_delta_f64(p, lx, count, x, use_avx512); p += lx;
    decode_seq_delta_f64(p, ly, count, y, use_avx512); p += ly;
    decode_seq_delta_f64(p, lz, count, z, use_avx512);
}

void decode_coords_seq_3d_f32(
    const uint8_t* src, size_t src_len, uint32_t count,
    float* x, float* y, float* z, bool use_avx512) {
    const uint8_t* p = src;
    const uint8_t* end = src + src_len;
    uint32_t lx = read_pod<uint32_t>(p, end);
    uint32_t ly = read_pod<uint32_t>(p, end);
    uint32_t lz = read_pod<uint32_t>(p, end);
    decode_seq_delta_f32(p, lx, count, x, use_avx512); p += lx;
    decode_seq_delta_f32(p, ly, count, y, use_avx512); p += ly;
    decode_seq_delta_f32(p, lz, count, z, use_avx512);
}

void encode_coords_star_3d(
    const double* x, const double* y, const double* z, uint32_t count,
    const double* ax, const double* ay, const double* az,
    const uint32_t* parent_anchor,
    std::vector<uint8_t>& out, CodecEncodeStats* stats) {

    std::vector<uint8_t> bx, by, bz;
    encode_star_delta_f64(x, count, ax, parent_anchor, kCoordExps, 3, bx, stats);
    encode_star_delta_f64(y, count, ay, parent_anchor, kCoordExps, 3, by, stats);
    encode_star_delta_f64(z, count, az, parent_anchor, kCoordExps, 3, bz, stats);
    append_pod<uint32_t>(out, static_cast<uint32_t>(bx.size()));
    append_pod<uint32_t>(out, static_cast<uint32_t>(by.size()));
    append_pod<uint32_t>(out, static_cast<uint32_t>(bz.size()));
    append_bytes(out, bx.data(), bx.size());
    append_bytes(out, by.data(), by.size());
    append_bytes(out, bz.data(), bz.size());
}

void decode_coords_star_3d_f64(
    const uint8_t* src, size_t src_len, uint32_t count,
    const double* ax, const double* ay, const double* az,
    const uint32_t* parent_anchor,
    double* x, double* y, double* z, bool use_avx512) {
    const uint8_t* p = src;
    const uint8_t* end = src + src_len;
    uint32_t lx = read_pod<uint32_t>(p, end);
    uint32_t ly = read_pod<uint32_t>(p, end);
    uint32_t lz = read_pod<uint32_t>(p, end);
    decode_star_delta_f64(p, lx, count, ax, parent_anchor, x, use_avx512); p += lx;
    decode_star_delta_f64(p, ly, count, ay, parent_anchor, y, use_avx512); p += ly;
    decode_star_delta_f64(p, lz, count, az, parent_anchor, z, use_avx512);
}

void decode_coords_star_3d_f32(
    const uint8_t* src, size_t src_len, uint32_t count,
    const double* ax, const double* ay, const double* az,
    const uint32_t* parent_anchor,
    float* x, float* y, float* z, bool use_avx512) {
    const uint8_t* p = src;
    const uint8_t* end = src + src_len;
    uint32_t lx = read_pod<uint32_t>(p, end);
    uint32_t ly = read_pod<uint32_t>(p, end);
    uint32_t lz = read_pod<uint32_t>(p, end);
    decode_star_delta_f32(p, lx, count, ax, parent_anchor, x, use_avx512); p += lx;
    decode_star_delta_f32(p, ly, count, ay, parent_anchor, y, use_avx512); p += ly;
    decode_star_delta_f32(p, lz, count, az, parent_anchor, z, use_avx512);
}

// ============================================================================
// Zstd & Non-Coordinate Column Codecs
// ============================================================================
void zstd_compress_buf(const void* src, size_t src_len, std::vector<uint8_t>& out, int level) {
    size_t bound = ZSTD_compressBound(src_len);
    size_t old_sz = out.size();
    out.resize(old_sz + sizeof(uint64_t) + bound);
    uint64_t orig_len = static_cast<uint64_t>(src_len);
    std::memcpy(out.data() + old_sz, &orig_len, sizeof(orig_len));
    size_t csz = ZSTD_compress(out.data() + old_sz + sizeof(uint64_t), bound, src, src_len, level);
    if (ZSTD_isError(csz)) {
        throw std::runtime_error(std::string("ZSTD_compress failed: ") + ZSTD_getErrorName(csz));
    }
    out.resize(old_sz + sizeof(uint64_t) + csz);
}

void zstd_decompress_buf(const uint8_t* src, size_t src_len, std::vector<uint8_t>& out) {
    if (src_len < sizeof(uint64_t)) throw std::runtime_error("zstd_decompress_buf: truncated");
    uint64_t orig_len = 0;
    std::memcpy(&orig_len, src, sizeof(orig_len));
    out.resize(static_cast<size_t>(orig_len));
    if (orig_len == 0) return;
    size_t dsz = ZSTD_decompress(out.data(), out.size(), src + sizeof(uint64_t), src_len - sizeof(uint64_t));
    if (ZSTD_isError(dsz) || dsz != orig_len) {
        throw std::runtime_error(std::string("ZSTD_decompress failed: ") + ZSTD_getErrorName(dsz));
    }
}

void encode_raw_f64_zstd(const double* data, uint32_t count, std::vector<uint8_t>& out, int level) {
    zstd_compress_buf(data, static_cast<size_t>(count) * sizeof(double), out, level);
}

void decode_raw_f64_zstd(const uint8_t* src, size_t src_len, uint32_t count, double* out) {
    std::vector<uint8_t> tmp;
    zstd_decompress_buf(src, src_len, tmp);
    if (tmp.size() != static_cast<size_t>(count) * sizeof(double)) {
        throw std::runtime_error("decode_raw_f64_zstd: size mismatch");
    }
    std::memcpy(out, tmp.data(), tmp.size());
}

void encode_rle_f64(const double* values, uint32_t count, std::vector<uint8_t>& out) {
    std::vector<uint64_t> run_vals;
    std::vector<uint32_t> run_lens;
    uint32_t i = 0;
    while (i < count) {
        uint64_t bits = f64_to_u64(values[i]);
        uint32_t run = 1;
        while (i + run < count && f64_to_u64(values[i + run]) == bits) {
            ++run;
        }
        run_vals.push_back(bits);
        run_lens.push_back(run);
        i += run;
    }
    append_pod<uint32_t>(out, static_cast<uint32_t>(run_vals.size()));
    append_bytes(out, run_vals.data(), run_vals.size() * sizeof(uint64_t));
    append_bytes(out, run_lens.data(), run_lens.size() * sizeof(uint32_t));
}

void decode_rle_f64(const uint8_t* src, size_t src_len, uint32_t count, double* out) {
    const uint8_t* p = src;
    const uint8_t* end = src + src_len;
    uint32_t n_runs = read_pod<uint32_t>(p, end);
    const uint64_t* rvals = reinterpret_cast<const uint64_t*>(p);
    p += static_cast<size_t>(n_runs) * sizeof(uint64_t);
    const uint32_t* rlens = reinterpret_cast<const uint32_t*>(p);
    uint32_t pos = 0;
    for (uint32_t r = 0; r < n_runs; ++r) {
        double v = u64_to_f64(rvals[r]);
        uint32_t len = rlens[r];
        if (pos + len > count) throw std::runtime_error("decode_rle_f64: overflow");
        std::fill_n(out + pos, len, v);
        pos += len;
    }
    if (pos != count) throw std::runtime_error("decode_rle_f64: underflow");
}

void encode_bfactor_f64(const double* values, uint32_t count, std::vector<uint8_t>& out, CodecEncodeStats* stats) {
    encode_seq_delta_f64(values, count, kBFactorExps, 3, out, stats);
}

void decode_bfactor_f64(const uint8_t* src, size_t src_len, uint32_t count, double* out, bool use_avx512) {
    decode_seq_delta_f64(src, src_len, count, out, use_avx512);
}

void encode_u32_bp(const uint32_t* values, uint32_t count, std::vector<uint8_t>& out) {
    append_pod<uint32_t>(out, count);
    if (count == 0) return;
    uint32_t min_v = values[0], max_v = values[0];
    for (uint32_t i = 1; i < count; ++i) {
        if (values[i] < min_v) min_v = values[i];
        if (values[i] > max_v) max_v = values[i];
    }
    uint8_t bw = bits_required_u64(static_cast<uint64_t>(max_v - min_v));
    append_pod<uint32_t>(out, min_v);
    append_pod<uint8_t>(out, bw);
    if (bw == 0) return;
    std::vector<uint32_t> shifted(count);
    for (uint32_t i = 0; i < count; ++i) shifted[i] = values[i] - min_v;
    bitpack16_encode(shifted.data(), count, bw, out);
}

void decode_u32_bp(const uint8_t* src, size_t src_len, uint32_t count, uint32_t* out, bool use_avx512) {
    const uint8_t* p = src;
    const uint8_t* end = src + src_len;
    uint32_t stored = read_pod<uint32_t>(p, end);
    if (stored != count) throw std::runtime_error("decode_u32_bp: count mismatch");
    if (count == 0) return;
    uint32_t min_v = read_pod<uint32_t>(p, end);
    uint8_t bw = read_pod<uint8_t>(p, end);
    if (bw == 0) {
        std::fill_n(out, count, min_v);
        return;
    }
    if (use_avx512 && cpu_has_avx512()) bitpack16_decode_avx512(p, count, bw, out);
    else bitpack16_decode_scalar(p, count, bw, out);
    if (min_v != 0) {
        for (uint32_t i = 0; i < count; ++i) out[i] += min_v;
    }
}

void encode_u32_delta_bp(const uint32_t* values, uint32_t count, std::vector<uint8_t>& out) {
    append_pod<uint32_t>(out, count);
    if (count == 0) return;
    append_pod<uint32_t>(out, values[0]);
    std::vector<uint32_t> zigzag(count);
    zigzag[0] = 0;
    uint32_t max_z = 0;
    for (uint32_t i = 1; i < count; ++i) {
        // Bijective 32-bit modular delta + ZigZag over full Z / 2^32 Z:
        // 100% lossless for negative int32_t auth_seq_id, INT32_MIN null sentinels, and arbitrary uint32_t!
        uint32_t du = values[i] - values[i - 1];
        uint32_t z = (du << 1) ^ (0u - (du >> 31));
        zigzag[i] = z;
        if (z > max_z) max_z = z;
    }
    uint8_t bw = bits_required_u64(max_z);
    append_pod<uint8_t>(out, bw);
    if (bw > 0) bitpack16_encode(zigzag.data(), count, bw, out);
}

void decode_u32_delta_bp(const uint8_t* src, size_t src_len, uint32_t count, uint32_t* out, bool use_avx512) {
    const uint8_t* p = src;
    const uint8_t* end = src + src_len;
    uint32_t stored = read_pod<uint32_t>(p, end);
    if (stored != count) throw std::runtime_error("decode_u32_delta_bp: count mismatch");
    if (count == 0) return;
    uint32_t first = read_pod<uint32_t>(p, end);
    uint8_t bw = read_pod<uint8_t>(p, end);
    if (bw == 0) {
        std::fill_n(out, count, first);
        return;
    }
    if (use_avx512 && cpu_has_avx512()) bitpack16_decode_avx512(p, count, bw, out);
    else bitpack16_decode_scalar(p, count, bw, out);
    uint32_t acc = first;
    out[0] = acc;
    for (uint32_t i = 1; i < count; ++i) {
        uint32_t z = out[i];
        uint32_t du = (z >> 1) ^ (0u - (z & 1u));
        acc += du;
        out[i] = acc;
    }
}

void encode_sparse_u16(const uint16_t* values, uint32_t count, uint16_t default_val, std::vector<uint8_t>& out) {
    std::vector<uint32_t> idxs;
    std::vector<uint16_t> vals;
    for (uint32_t i = 0; i < count; ++i) {
        if (values[i] != default_val) {
            idxs.push_back(i);
            vals.push_back(values[i]);
        }
    }
    append_pod<uint32_t>(out, static_cast<uint32_t>(idxs.size()));
    if (!idxs.empty()) {
        encode_u32_delta_bp(idxs.data(), static_cast<uint32_t>(idxs.size()), out);
        append_bytes(out, vals.data(), vals.size() * sizeof(uint16_t));
    }
}

void decode_sparse_u16(const uint8_t* src, size_t src_len, uint32_t count, uint16_t default_val, uint16_t* out) {
    std::fill_n(out, count, default_val);
    const uint8_t* p = src;
    const uint8_t* end = src + src_len;
    uint32_t nnz = read_pod<uint32_t>(p, end);
    if (nnz == 0) return;
    // Decode delta-bp indices (compute its byte length from header)
    const uint8_t* idx_start = p;
    uint32_t stored = read_pod<uint32_t>(p, end);
    (void)stored;
    (void)read_pod<uint32_t>(p, end);
    uint8_t bw = read_pod<uint8_t>(p, end);
    uint32_t bp_bytes = bitpack16_byte_size(nnz, bw);
    size_t idx_total = static_cast<size_t>(p - idx_start) + bp_bytes;
    std::vector<uint32_t> idxs(nnz);
    decode_u32_delta_bp(idx_start, idx_total, nnz, idxs.data(), true);
    p = idx_start + idx_total;
    const uint16_t* vals = reinterpret_cast<const uint16_t*>(p);
    for (uint32_t k = 0; k < nnz; ++k) {
        if (idxs[k] < count) out[idxs[k]] = vals[k];
    }
}

// ============================================================================
// Standalone Codec Microbenchmark API (Raw vs Zstd vs BinaryCIF vs ALP vs CA-StarDelta)
// ============================================================================
static void compute_err_stats(const double* orig, const double* dec, uint32_t n,
                              double& max_err, uint64_t& ulp_mis, uint64_t& gt_1e4) {
    for (uint32_t i = 0; i < n; ++i) {
        if (f64_to_u64(orig[i]) != f64_to_u64(dec[i])) {
            ulp_mis++;
            double err = std::fabs(orig[i] - dec[i]);
            if (err > max_err) max_err = err;
            if (err > 1e-4) gt_1e4++;
        }
    }
}

// ALP-style adaptive decimal FOR (no delta) for fair microbenchmark comparison
static void encode_alp_for_1d(const double* values, uint32_t count, std::vector<uint8_t>& out) {
    uint32_t num_blocks = (count + kCodecBlockSize - 1u) / kCodecBlockSize;
    append_pod<uint32_t>(out, count);
    append_pod<uint32_t>(out, num_blocks);
    std::vector<int64_t> qvals;
    std::vector<std::pair<uint16_t, uint64_t>> excs;
    for (uint32_t b = 0; b < num_blocks; ++b) {
        uint32_t off = b * kCodecBlockSize;
        uint32_t n = std::min<uint32_t>(kCodecBlockSize, count - off);
        const double* blk = values + off;
        uint32_t exc_est = 0;
        uint8_t e = select_best_exponent(blk, n, kCoordExps, 3, exc_est);
        if (e == kRawFallbackExp) {
            CoordBlockHeader hdr{}; hdr.exp_code = kRawFallbackExp;
            append_pod(out, hdr);
            append_bytes(out, blk, static_cast<size_t>(n) * sizeof(double));
            continue;
        }
        qvals.resize(n);
        excs.clear();
        for (uint32_t i = 0; i < n; ++i) {
            int64_t q = 0;
            if (!try_quantize_exact(blk[i], e, q)) {
                excs.emplace_back(static_cast<uint16_t>(i), f64_to_u64(blk[i]));
                qvals[i] = 0;
            } else {
                qvals[i] = q;
            }
        }
        FORPlan plan = plan_for_deltas(qvals.data(), n);
        CoordBlockHeader hdr{};
        hdr.exp_code = e;
        hdr.bit_width = plan.bit_width;
        hdr.num_delta_patch = static_cast<uint16_t>(plan.delta_patches.size());
        hdr.num_ieee_exc = static_cast<uint16_t>(excs.size());
        hdr.min_delta = plan.min_delta;
        append_pod(out, hdr);
        bitpack16_encode(plan.packed_u.data(), n, plan.bit_width, out);
        for (auto& dp : plan.delta_patches) { append_pod(out, dp.first); append_pod(out, dp.second); }
        for (auto& ex : excs) { append_pod(out, ex.first); append_pod(out, ex.second); }
    }
}

static void decode_alp_for_1d(const uint8_t* src, size_t src_len, uint32_t count, double* out, bool avx) {
    const uint8_t* p = src;
    const uint8_t* end = src + src_len;
    (void)read_pod<uint32_t>(p, end);
    uint32_t num_blocks = read_pod<uint32_t>(p, end);
    alignas(64) uint32_t unpacked[kCodecBlockSize];
    for (uint32_t b = 0; b < num_blocks; ++b) {
        uint32_t off = b * kCodecBlockSize;
        uint32_t n = std::min<uint32_t>(kCodecBlockSize, count - off);
        double* dst = out + off;
        CoordBlockHeader hdr = read_pod<CoordBlockHeader>(p, end);
        if (hdr.exp_code == kRawFallbackExp) {
            std::memcpy(dst, p, static_cast<size_t>(n) * sizeof(double));
            p += static_cast<size_t>(n) * sizeof(double);
            continue;
        }
        uint32_t bp_bytes = bitpack16_byte_size(n, hdr.bit_width);
        if (avx) bitpack16_decode_avx512(p, n, hdr.bit_width, unpacked);
        else bitpack16_decode_scalar(p, n, hdr.bit_width, unpacked);
        p += bp_bytes;
        double scale = kPow10[hdr.exp_code];
        for (uint32_t i = 0; i < n; ++i) {
            dst[i] = static_cast<double>(static_cast<int64_t>(unpacked[i]) + hdr.min_delta) / scale;
        }
        for (uint16_t k = 0; k < hdr.num_delta_patch; ++k) {
            uint16_t idx = read_pod<uint16_t>(p, end);
            int64_t qv = read_pod<int64_t>(p, end);
            if (idx < n) dst[idx] = static_cast<double>(qv) / scale;
        }
        for (uint16_t k = 0; k < hdr.num_ieee_exc; ++k) {
            uint16_t idx = read_pod<uint16_t>(p, end);
            uint64_t bits = read_pod<uint64_t>(p, end);
            if (idx < n) dst[idx] = u64_to_f64(bits);
        }
    }
}

std::vector<CodecBenchEntry> benchmark_coord_codecs(
    const double* x, const double* y, const double* z, uint32_t count,
    const double* ax, const double* ay, const double* az,
    const uint32_t* parent_anchor,
    int decode_iters) {

    using Clock = std::chrono::steady_clock;
    const uint64_t raw_bytes = static_cast<uint64_t>(count) * 3ULL * sizeof(double);
    const double raw_gb = static_cast<double>(raw_bytes) / 1e9;
    std::vector<CodecBenchEntry> results;

    std::vector<double> dx(count), dy(count), dz(count);
    std::vector<float> fx(count), fy(count), fz(count);

    // 1. Raw float64 memcpy baseline
    {
        CodecBenchEntry e;
        e.codec_name = "Raw_float64";
        e.raw_bytes = raw_bytes;
        e.compressed_bytes = raw_bytes;
        e.compression_ratio = 1.0;
        e.bytes_per_atom = 24.0;
        auto t0 = Clock::now();
        for (int it = 0; it < decode_iters; ++it) {
            std::memcpy(dx.data(), x, count * sizeof(double));
            std::memcpy(dy.data(), y, count * sizeof(double));
            std::memcpy(dz.data(), z, count * sizeof(double));
        }
        double sec = std::chrono::duration<double>(Clock::now() - t0).count();
        e.encode_gb_s = raw_gb * decode_iters / std::max(sec, 1e-9);
        e.decode_f64_gb_s = e.encode_gb_s;
        e.decode_f32_gb_s = e.encode_gb_s;
        results.push_back(e);
    }

    // 2. Zstd-L3 on raw float64
    {
        CodecBenchEntry e;
        e.codec_name = "Zstd_L3_float64";
        e.raw_bytes = raw_bytes;
        std::vector<uint8_t> cx, cy, cz;
        auto t0 = Clock::now();
        encode_raw_f64_zstd(x, count, cx, 3);
        encode_raw_f64_zstd(y, count, cy, 3);
        encode_raw_f64_zstd(z, count, cz, 3);
        double enc_s = std::chrono::duration<double>(Clock::now() - t0).count();

        e.compressed_bytes = cx.size() + cy.size() + cz.size();
        e.compression_ratio = static_cast<double>(raw_bytes) / std::max<uint64_t>(e.compressed_bytes, 1);
        e.bytes_per_atom = static_cast<double>(e.compressed_bytes) / std::max<uint32_t>(count, 1);
        e.encode_gb_s = raw_gb / std::max(enc_s, 1e-9);

        auto t1 = Clock::now();
        for (int it = 0; it < decode_iters; ++it) {
            decode_raw_f64_zstd(cx.data(), cx.size(), count, dx.data());
            decode_raw_f64_zstd(cy.data(), cy.size(), count, dy.data());
            decode_raw_f64_zstd(cz.data(), cz.size(), count, dz.data());
        }
        double dec_s = std::chrono::duration<double>(Clock::now() - t1).count();
        e.decode_f64_gb_s = (raw_gb * decode_iters) / std::max(dec_s, 1e-9);
        e.decode_f32_gb_s = e.decode_f64_gb_s;
        compute_err_stats(x, dx.data(), count, e.max_abs_error, e.num_ulp_mismatches, e.num_gt_1e4_mismatches);
        compute_err_stats(y, dy.data(), count, e.max_abs_error, e.num_ulp_mismatches, e.num_gt_1e4_mismatches);
        compute_err_stats(z, dz.data(), count, e.max_abs_error, e.num_ulp_mismatches, e.num_gt_1e4_mismatches);
        results.push_back(e);
    }

    // 3. BinaryCIF-style (FixedPoint x1000 + Delta + IntegerPacking + Zstd — LOSSY on 5-6 dec!)
    {
        CodecBenchEntry e;
        e.codec_name = "BinaryCIF_x1000_Zstd";
        e.raw_bytes = raw_bytes;
        auto encode_bcif_axis = [&](const double* src_v, std::vector<uint8_t>& out_buf) {
            std::vector<int16_t> packed;
            packed.reserve(count * 2);
            int32_t prev = 0;
            for (uint32_t i = 0; i < count; ++i) {
                int32_t q = static_cast<int32_t>(std::llround(src_v[i] * 1000.0));
                int32_t d = (i == 0) ? q : (q - prev);
                prev = q;
                while (d >= 32767) { packed.push_back(32767); d -= 32767; }
                while (d <= -32768) { packed.push_back(-32768); d += 32768; }
                packed.push_back(static_cast<int16_t>(d));
            }
            zstd_compress_buf(packed.data(), packed.size() * sizeof(int16_t), out_buf, 3);
        };
        auto decode_bcif_axis = [&](const std::vector<uint8_t>& in_buf, double* dst_v) {
            std::vector<uint8_t> raw;
            zstd_decompress_buf(in_buf.data(), in_buf.size(), raw);
            const int16_t* ip = reinterpret_cast<const int16_t*>(raw.data());
            size_t n16 = raw.size() / sizeof(int16_t);
            size_t k = 0;
            int32_t prev = 0;
            for (uint32_t i = 0; i < count && k < n16; ++i) {
                int32_t d = 0;
                while (k < n16 && (ip[k] == 32767 || ip[k] == -32768)) {
                    d += ip[k++];
                }
                if (k < n16) d += ip[k++];
                prev = (i == 0) ? d : (prev + d);
                dst_v[i] = static_cast<double>(prev) / 1000.0;
            }
        };

        std::vector<uint8_t> cx, cy, cz;
        auto t0 = Clock::now();
        encode_bcif_axis(x, cx); encode_bcif_axis(y, cy); encode_bcif_axis(z, cz);
        double enc_s = std::chrono::duration<double>(Clock::now() - t0).count();
        e.compressed_bytes = cx.size() + cy.size() + cz.size();
        e.compression_ratio = static_cast<double>(raw_bytes) / std::max<uint64_t>(e.compressed_bytes, 1);
        e.bytes_per_atom = static_cast<double>(e.compressed_bytes) / std::max<uint32_t>(count, 1);
        e.encode_gb_s = raw_gb / std::max(enc_s, 1e-9);

        auto t1 = Clock::now();
        for (int it = 0; it < decode_iters; ++it) {
            decode_bcif_axis(cx, dx.data());
            decode_bcif_axis(cy, dy.data());
            decode_bcif_axis(cz, dz.data());
        }
        double dec_s = std::chrono::duration<double>(Clock::now() - t1).count();
        e.decode_f64_gb_s = (raw_gb * decode_iters) / std::max(dec_s, 1e-9);
        e.decode_f32_gb_s = e.decode_f64_gb_s;
        compute_err_stats(x, dx.data(), count, e.max_abs_error, e.num_ulp_mismatches, e.num_gt_1e4_mismatches);
        compute_err_stats(y, dy.data(), count, e.max_abs_error, e.num_ulp_mismatches, e.num_gt_1e4_mismatches);
        compute_err_stats(z, dz.data(), count, e.max_abs_error, e.num_ulp_mismatches, e.num_gt_1e4_mismatches);
        results.push_back(e);
    }

    // 4. ALP-style Adaptive Decimal FOR (lossless, no star-delta)
    {
        CodecBenchEntry e;
        e.codec_name = "ALP_Adaptive_FOR";
        e.raw_bytes = raw_bytes;
        std::vector<uint8_t> cx, cy, cz;
        auto t0 = Clock::now();
        encode_alp_for_1d(x, count, cx);
        encode_alp_for_1d(y, count, cy);
        encode_alp_for_1d(z, count, cz);
        double enc_s = std::chrono::duration<double>(Clock::now() - t0).count();
        e.compressed_bytes = cx.size() + cy.size() + cz.size();
        e.compression_ratio = static_cast<double>(raw_bytes) / std::max<uint64_t>(e.compressed_bytes, 1);
        e.bytes_per_atom = static_cast<double>(e.compressed_bytes) / std::max<uint32_t>(count, 1);
        e.encode_gb_s = raw_gb / std::max(enc_s, 1e-9);

        auto t1 = Clock::now();
        for (int it = 0; it < decode_iters; ++it) {
            decode_alp_for_1d(cx.data(), cx.size(), count, dx.data(), true);
            decode_alp_for_1d(cy.data(), cy.size(), count, dy.data(), true);
            decode_alp_for_1d(cz.data(), cz.size(), count, dz.data(), true);
        }
        double dec_s = std::chrono::duration<double>(Clock::now() - t1).count();
        e.decode_f64_gb_s = (raw_gb * decode_iters) / std::max(dec_s, 1e-9);
        e.decode_f32_gb_s = e.decode_f64_gb_s;
        compute_err_stats(x, dx.data(), count, e.max_abs_error, e.num_ulp_mismatches, e.num_gt_1e4_mismatches);
        compute_err_stats(y, dy.data(), count, e.max_abs_error, e.num_ulp_mismatches, e.num_gt_1e4_mismatches);
        compute_err_stats(z, dz.data(), count, e.max_abs_error, e.num_ulp_mismatches, e.num_gt_1e4_mismatches);
        results.push_back(e);
    }

    // 5 & 6. CA-StarDelta (Scalar vs AVX-512 SIMD)
    {
        std::vector<uint8_t> buf;
        auto t0 = Clock::now();
        if (parent_anchor != nullptr && ax != nullptr) {
            encode_coords_star_3d(x, y, z, count, ax, ay, az, parent_anchor, buf);
        } else {
            encode_coords_seq_3d(x, y, z, count, buf);
        }
        double enc_s = std::chrono::duration<double>(Clock::now() - t0).count();

        for (bool use_avx : {false, true}) {
            CodecBenchEntry e;
            e.codec_name = use_avx ? "CA_StarDelta_AVX512" : "CA_StarDelta_Scalar";
            e.raw_bytes = raw_bytes;
            e.compressed_bytes = buf.size();
            e.compression_ratio = static_cast<double>(raw_bytes) / std::max<uint64_t>(e.compressed_bytes, 1);
            e.bytes_per_atom = static_cast<double>(e.compressed_bytes) / std::max<uint32_t>(count, 1);
            e.encode_gb_s = raw_gb / std::max(enc_s, 1e-9);

            auto t1 = Clock::now();
            for (int it = 0; it < decode_iters; ++it) {
                if (parent_anchor != nullptr && ax != nullptr) {
                    decode_coords_star_3d_f64(buf.data(), buf.size(), count, ax, ay, az, parent_anchor,
                                              dx.data(), dy.data(), dz.data(), use_avx);
                } else {
                    decode_coords_seq_3d_f64(buf.data(), buf.size(), count,
                                             dx.data(), dy.data(), dz.data(), use_avx);
                }
            }
            double dec64_s = std::chrono::duration<double>(Clock::now() - t1).count();
            e.decode_f64_gb_s = (raw_gb * decode_iters) / std::max(dec64_s, 1e-9);

            auto t2 = Clock::now();
            for (int it = 0; it < decode_iters; ++it) {
                if (parent_anchor != nullptr && ax != nullptr) {
                    decode_coords_star_3d_f32(buf.data(), buf.size(), count, ax, ay, az, parent_anchor,
                                              fx.data(), fy.data(), fz.data(), use_avx);
                } else {
                    decode_coords_seq_3d_f32(buf.data(), buf.size(), count,
                                             fx.data(), fy.data(), fz.data(), use_avx);
                }
            }
            double dec32_s = std::chrono::duration<double>(Clock::now() - t2).count();
            e.decode_f32_gb_s = (raw_gb * decode_iters) / std::max(dec32_s, 1e-9);

            compute_err_stats(x, dx.data(), count, e.max_abs_error, e.num_ulp_mismatches, e.num_gt_1e4_mismatches);
            compute_err_stats(y, dy.data(), count, e.max_abs_error, e.num_ulp_mismatches, e.num_gt_1e4_mismatches);
            compute_err_stats(z, dz.data(), count, e.max_abs_error, e.num_ulp_mismatches, e.num_gt_1e4_mismatches);
            results.push_back(e);
        }
    }

    return results;
}

} // namespace molstore
