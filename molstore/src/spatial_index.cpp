#include "molstore/spatial_index.hpp"
#include "molstore/codec_stardelta.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <unordered_set>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace molstore {

// ============================================================================
// 63-bit 3D Morton (Z-order) Spatial Key (21 bits/axis)
// ============================================================================
namespace {

inline uint64_t split_by_3(uint32_t a) {
#if defined(__BMI2__)
    return _pdep_u64(static_cast<uint64_t>(a), 0x1249249249249249ULL);
#else
    uint64_t x = a & 0x1FFFFFULL;
    x = (x | (x << 32)) & 0x001F00000000FFFFULL;
    x = (x | (x << 16)) & 0x001F0000FF0000FFULL;
    x = (x | (x <<  8)) & 0x100F00F00F00F00FULL;
    x = (x | (x <<  4)) & 0x10C30C30C30C30C3ULL;
    x = (x | (x <<  2)) & 0x1249249249249249ULL;
    return x;
#endif
}

} // namespace

uint64_t morton3d_encode_u21(uint32_t x, uint32_t y, uint32_t z) {
    return split_by_3(x) | (split_by_3(y) << 1) | (split_by_3(z) << 2);
}

uint64_t morton3d_encode_global(double x, double y, double z) {
    // Exact canonical_schema.json formula: q(v) = clamp(floor((v + 4096.0) / 8192.0 * ((1<<21)-1)), 0, (1<<21)-1)
    constexpr double kMaxU21 = static_cast<double>((1u << 21) - 1u);
    auto q = [&](double v) -> uint32_t {
        if (!std::isfinite(v)) return 0u;
        double s = std::floor((v + 4096.0) / 8192.0 * kMaxU21);
        if (s < 0.0) return 0u;
        if (s > kMaxU21) return (1u << 21) - 1u;
        return static_cast<uint32_t>(s);
    };
    return morton3d_encode_u21(q(x), q(y), q(z));
}

uint64_t morton3d_encode_point(double x, double y, double z, const AABB3D& bounds) {
    constexpr double kMaxU21 = static_cast<double>((1u << 21) - 1u);
    auto norm = [&](double v, float lo, float hi) -> uint32_t {
        double span = static_cast<double>(hi) - static_cast<double>(lo);
        if (span <= 1e-9) return 0u;
        double t = (v - static_cast<double>(lo)) / span;
        if (t < 0.0) t = 0.0;
        if (t > 1.0) t = 1.0;
        return static_cast<uint32_t>(t * kMaxU21);
    };
    return morton3d_encode_u21(
        norm(x, bounds.min_v[0], bounds.max_v[0]),
        norm(y, bounds.min_v[1], bounds.max_v[1]),
        norm(z, bounds.min_v[2], bounds.max_v[2]));
}

std::vector<TileAssignment> partition_residues_morton_tiles(
    const std::vector<ResidueSpatialInfo>& residues,
    const AABB3D& entry_bounds,
    uint32_t target_atoms_per_tile,
    bool enable_morton_sort) {

    std::vector<TileAssignment> tiles;
    if (residues.empty()) return tiles;

    struct KeyedRes {
        uint64_t morton_key;
        uint32_t idx;
    };
    std::vector<KeyedRes> order(residues.size());
    for (size_t i = 0; i < residues.size(); ++i) {
        order[i].idx = static_cast<uint32_t>(i);
        order[i].morton_key = enable_morton_sort
            ? morton3d_encode_point(residues[i].anchor_x, residues[i].anchor_y, residues[i].anchor_z, entry_bounds)
            : static_cast<uint64_t>(i);
    }
    if (enable_morton_sort) {
        std::sort(order.begin(), order.end(), [](const KeyedRes& a, const KeyedRes& b) {
            return a.morton_key < b.morton_key;
        });
    }

    TileAssignment cur;
    cur.aabb = AABB3D::empty();
    for (const auto& kr : order) {
        const auto& r = residues[kr.idx];
        if (cur.total_atoms > 0 && cur.total_atoms + r.atom_count > target_atoms_per_tile) {
            tiles.push_back(std::move(cur));
            cur = TileAssignment{};
            cur.aabb = AABB3D::empty();
        }
        cur.residue_indices.push_back(r.orig_res_idx);
        cur.total_atoms += r.atom_count;
        cur.chain_bitmap |= (1ULL << (r.chain_local_idx & 63u));
        cur.comp_bloom64 |= bloom64_mask(r.comp_id.data(), r.comp_id.size());
        cur.aabb.expand(r.anchor_x, r.anchor_y, r.anchor_z);
    }
    if (!cur.residue_indices.empty()) {
        tiles.push_back(std::move(cur));
    }
    return tiles;
}

// ============================================================================
// Vectorized 3D Uniform Spatial Hash Grid + AVX-512 Distance Kernels
// ============================================================================
void SpatialHashGrid3D::build(const double* x, const double* y, const double* z, uint32_t n, double cell_size) {
    n_points_ = n;
    cell_size_ = std::max(cell_size, 0.5);
    inv_cell_size_ = 1.0 / cell_size_;

    ht_keys_.clear();
    ht_vals_.clear();
    bucket_offsets_.clear();
    sorted_orig_idx_.clear();
    sorted_xf_.clear(); sorted_yf_.clear(); sorted_zf_.clear();
    sorted_xd_.clear(); sorted_yd_.clear(); sorted_zd_.clear();

    if (n == 0) return;

    // 1. Compute cell key per point
    std::vector<std::pair<uint64_t, uint32_t>> keyed(n);
    for (uint32_t i = 0; i < n; ++i) {
        int32_t cx = static_cast<int32_t>(std::floor(x[i] * inv_cell_size_));
        int32_t cy = static_cast<int32_t>(std::floor(y[i] * inv_cell_size_));
        int32_t cz = static_cast<int32_t>(std::floor(z[i] * inv_cell_size_));
        keyed[i] = {pack_cell_key(cx, cy, cz), i};
    }
    std::sort(keyed.begin(), keyed.end(), [](const auto& a, const auto& b) { return a.first < b.first; });

    // 2. Build CSR buckets & SoA point arrays
    std::vector<uint64_t> unique_keys;
    unique_keys.reserve(n / 4 + 16);
    bucket_offsets_.reserve(n / 4 + 16);
    sorted_orig_idx_.resize(n);
    sorted_xf_.resize(n); sorted_yf_.resize(n); sorted_zf_.resize(n);
    sorted_xd_.resize(n); sorted_yd_.resize(n); sorted_zd_.resize(n);

    for (uint32_t i = 0; i < n; ++i) {
        if (i == 0 || keyed[i].first != keyed[i - 1].first) {
            unique_keys.push_back(keyed[i].first);
            bucket_offsets_.push_back(i);
        }
        uint32_t oi = keyed[i].second;
        sorted_orig_idx_[i] = oi;
        sorted_xd_[i] = x[oi];
        sorted_yd_[i] = y[oi];
        sorted_zd_[i] = z[oi];
        sorted_xf_[i] = static_cast<float>(x[oi]);
        sorted_yf_[i] = static_cast<float>(y[oi]);
        sorted_zf_[i] = static_cast<float>(z[oi]);
    }
    bucket_offsets_.push_back(n);

    // 3. Populate open-addressing hash table (load factor <= 0.5)
    uint32_t ht_sz = 16;
    while (ht_sz < unique_keys.size() * 2u) ht_sz <<= 1;
    ht_mask_ = ht_sz - 1u;
    ht_keys_.assign(ht_sz, UINT64_MAX);
    ht_vals_.assign(ht_sz, -1);

    for (uint32_t b = 0; b < static_cast<uint32_t>(unique_keys.size()); ++b) {
        uint64_t k = unique_keys[b];
        uint32_t slot = hash_cell(k, ht_mask_);
        while (ht_vals_[slot] != -1) {
            slot = (slot + 1u) & ht_mask_;
        }
        ht_keys_[slot] = k;
        ht_vals_[slot] = static_cast<int32_t>(b);
    }
}

int32_t SpatialHashGrid3D::find_bucket(uint64_t key) const {
    if (ht_vals_.empty()) return -1;
    uint32_t slot = hash_cell(key, ht_mask_);
    while (true) {
        int32_t v = ht_vals_[slot];
        if (v == -1) return -1;
        if (ht_keys_[slot] == key) return v;
        slot = (slot + 1u) & ht_mask_;
    }
}

void SpatialHashGrid3D::query_ball(double qx, double qy, double qz, double radius,
                                   std::vector<uint32_t>& out_indices,
                                   bool use_avx512) const {
    if (n_points_ == 0) return;
    const double r2 = radius * radius;
    const float fqx = static_cast<float>(qx);
    const float fqy = static_cast<float>(qy);
    const float fqz = static_cast<float>(qz);
    const float r2_f32_loose = static_cast<float>((radius + 1e-3) * (radius + 1e-3));
    const bool avx = use_avx512 && cpu_has_avx512();

    int32_t span = static_cast<int32_t>(std::ceil(radius * inv_cell_size_));
    int32_t cx0 = static_cast<int32_t>(std::floor(qx * inv_cell_size_));
    int32_t cy0 = static_cast<int32_t>(std::floor(qy * inv_cell_size_));
    int32_t cz0 = static_cast<int32_t>(std::floor(qz * inv_cell_size_));

#if defined(__AVX512F__)
    const __m512 vqx = _mm512_set1_ps(fqx);
    const __m512 vqy = _mm512_set1_ps(fqy);
    const __m512 vqz = _mm512_set1_ps(fqz);
    const __m512 vr2 = _mm512_set1_ps(r2_f32_loose);
#endif

    for (int32_t dx = -span; dx <= span; ++dx) {
        for (int32_t dy = -span; dy <= span; ++dy) {
            for (int32_t dz = -span; dz <= span; ++dz) {
                int32_t b = find_bucket(pack_cell_key(cx0 + dx, cy0 + dy, cz0 + dz));
                if (b < 0) continue;
                uint32_t s = bucket_offsets_[b];
                uint32_t e = bucket_offsets_[b + 1];
                uint32_t i = s;
#if defined(__AVX512F__)
                if (avx) {
                    for (; i + 16u <= e; i += 16u) {
                        __m512 ux = _mm512_sub_ps(_mm512_loadu_ps(sorted_xf_.data() + i), vqx);
                        __m512 uy = _mm512_sub_ps(_mm512_loadu_ps(sorted_yf_.data() + i), vqy);
                        __m512 uz = _mm512_sub_ps(_mm512_loadu_ps(sorted_zf_.data() + i), vqz);
                        __m512 d2 = _mm512_fmadd_ps(ux, ux, _mm512_fmadd_ps(uy, uy, _mm512_mul_ps(uz, uz)));
                        __mmask16 mask = _mm512_cmp_ps_mask(d2, vr2, _CMP_LE_OQ);
                        while (mask) {
                            uint32_t bit = static_cast<uint32_t>(std::countr_zero(mask));
                            mask &= static_cast<__mmask16>(mask - 1);
                            uint32_t p = i + bit;
                            // Exact float64 boundary check (zero precision divergence vs DuckDB/PostGIS!)
                            double ex = sorted_xd_[p] - qx;
                            double ey = sorted_yd_[p] - qy;
                            double ez = sorted_zd_[p] - qz;
                            if (ex * ex + ey * ey + ez * ez <= r2) {
                                out_indices.push_back(sorted_orig_idx_[p]);
                            }
                        }
                    }
                }
#else
                (void)avx; (void)fqx; (void)fqy; (void)fqz; (void)r2_f32_loose;
#endif
                for (; i < e; ++i) {
                    double ex = sorted_xd_[i] - qx;
                    double ey = sorted_yd_[i] - qy;
                    double ez = sorted_zd_[i] - qz;
                    if (ex * ex + ey * ey + ez * ez <= r2) {
                        out_indices.push_back(sorted_orig_idx_[i]);
                    }
                }
            }
        }
    }
}

void SpatialHashGrid3D::find_pairs_within(const double* qx, const double* qy, const double* qz, uint32_t nq,
                                          double radius, bool strict_lt,
                                          std::vector<std::pair<uint32_t, uint32_t>>& out_pairs,
                                          bool use_avx512) const {
    if (n_points_ == 0 || nq == 0) return;
    const double r2 = radius * radius;
    const float r2_f32_loose = static_cast<float>((radius + 1e-3) * (radius + 1e-3));
    const bool avx = use_avx512 && cpu_has_avx512();
    const int32_t span = static_cast<int32_t>(std::ceil(radius * inv_cell_size_));

#if defined(__AVX512F__)
    const __m512 vr2 = _mm512_set1_ps(r2_f32_loose);
#endif

    for (uint32_t q = 0; q < nq; ++q) {
        double px = qx[q], py = qy[q], pz = qz[q];
        int32_t cx0 = static_cast<int32_t>(std::floor(px * inv_cell_size_));
        int32_t cy0 = static_cast<int32_t>(std::floor(py * inv_cell_size_));
        int32_t cz0 = static_cast<int32_t>(std::floor(pz * inv_cell_size_));
#if defined(__AVX512F__)
        const __m512 vqx = _mm512_set1_ps(static_cast<float>(px));
        const __m512 vqy = _mm512_set1_ps(static_cast<float>(py));
        const __m512 vqz = _mm512_set1_ps(static_cast<float>(pz));
#endif
        for (int32_t dx = -span; dx <= span; ++dx) {
            for (int32_t dy = -span; dy <= span; ++dy) {
                for (int32_t dz = -span; dz <= span; ++dz) {
                    int32_t b = find_bucket(pack_cell_key(cx0 + dx, cy0 + dy, cz0 + dz));
                    if (b < 0) continue;
                    uint32_t s = bucket_offsets_[b];
                    uint32_t e = bucket_offsets_[b + 1];
                    uint32_t i = s;
#if defined(__AVX512F__)
                    if (avx) {
                        for (; i + 16u <= e; i += 16u) {
                            __m512 ux = _mm512_sub_ps(_mm512_loadu_ps(sorted_xf_.data() + i), vqx);
                            __m512 uy = _mm512_sub_ps(_mm512_loadu_ps(sorted_yf_.data() + i), vqy);
                            __m512 uz = _mm512_sub_ps(_mm512_loadu_ps(sorted_zf_.data() + i), vqz);
                            __m512 d2 = _mm512_fmadd_ps(ux, ux, _mm512_fmadd_ps(uy, uy, _mm512_mul_ps(uz, uz)));
                            __mmask16 mask = _mm512_cmp_ps_mask(d2, vr2, _CMP_LE_OQ);
                            while (mask) {
                                uint32_t bit = static_cast<uint32_t>(std::countr_zero(mask));
                                mask &= static_cast<__mmask16>(mask - 1);
                                uint32_t idx = i + bit;
                                double ex = sorted_xd_[idx] - px;
                                double ey = sorted_yd_[idx] - py;
                                double ez = sorted_zd_[idx] - pz;
                                double ed2 = ex * ex + ey * ey + ez * ez;
                                if (strict_lt ? (ed2 < r2) : (ed2 <= r2)) {
                                    out_pairs.emplace_back(sorted_orig_idx_[idx], q);
                                }
                            }
                        }
                    }
#else
                    (void)avx; (void)r2_f32_loose;
#endif
                    for (; i < e; ++i) {
                        double ex = sorted_xd_[i] - px;
                        double ey = sorted_yd_[i] - py;
                        double ez = sorted_zd_[i] - pz;
                        double ed2 = ex * ex + ey * ey + ez * ez;
                        if (strict_lt ? (ed2 < r2) : (ed2 <= r2)) {
                            out_pairs.emplace_back(sorted_orig_idx_[i], q);
                        }
                    }
                }
            }
        }
    }
}

uint32_t SpatialHashGrid3D::count_pairs_early_exit(const double* qx, const double* qy, const double* qz, uint32_t nq,
                                                   double radius, bool strict_lt, uint32_t stop_at_count,
                                                   bool use_avx512) const {
    if (n_points_ == 0 || nq == 0 || stop_at_count == 0) return 0;
    const double r2 = radius * radius;
    const float r2_f32_loose = static_cast<float>((radius + 1e-3) * (radius + 1e-3));
    const bool avx = use_avx512 && cpu_has_avx512();
    const int32_t span = static_cast<int32_t>(std::ceil(radius * inv_cell_size_));
    uint32_t hits = 0;

#if defined(__AVX512F__)
    const __m512 vr2 = _mm512_set1_ps(r2_f32_loose);
#endif

    for (uint32_t q = 0; q < nq; ++q) {
        double px = qx[q], py = qy[q], pz = qz[q];
        int32_t cx0 = static_cast<int32_t>(std::floor(px * inv_cell_size_));
        int32_t cy0 = static_cast<int32_t>(std::floor(py * inv_cell_size_));
        int32_t cz0 = static_cast<int32_t>(std::floor(pz * inv_cell_size_));
#if defined(__AVX512F__)
        const __m512 vqx = _mm512_set1_ps(static_cast<float>(px));
        const __m512 vqy = _mm512_set1_ps(static_cast<float>(py));
        const __m512 vqz = _mm512_set1_ps(static_cast<float>(pz));
#endif
        for (int32_t dx = -span; dx <= span; ++dx) {
            for (int32_t dy = -span; dy <= span; ++dy) {
                for (int32_t dz = -span; dz <= span; ++dz) {
                    int32_t b = find_bucket(pack_cell_key(cx0 + dx, cy0 + dy, cz0 + dz));
                    if (b < 0) continue;
                    uint32_t s = bucket_offsets_[b];
                    uint32_t e = bucket_offsets_[b + 1];
                    uint32_t i = s;
#if defined(__AVX512F__)
                    if (avx) {
                        for (; i + 16u <= e; i += 16u) {
                            __m512 ux = _mm512_sub_ps(_mm512_loadu_ps(sorted_xf_.data() + i), vqx);
                            __m512 uy = _mm512_sub_ps(_mm512_loadu_ps(sorted_yf_.data() + i), vqy);
                            __m512 uz = _mm512_sub_ps(_mm512_loadu_ps(sorted_zf_.data() + i), vqz);
                            __m512 d2 = _mm512_fmadd_ps(ux, ux, _mm512_fmadd_ps(uy, uy, _mm512_mul_ps(uz, uz)));
                            __mmask16 mask = _mm512_cmp_ps_mask(d2, vr2, _CMP_LE_OQ);
                            while (mask) {
                                uint32_t bit = static_cast<uint32_t>(std::countr_zero(mask));
                                mask &= static_cast<__mmask16>(mask - 1);
                                uint32_t idx = i + bit;
                                double ex = sorted_xd_[idx] - px;
                                double ey = sorted_yd_[idx] - py;
                                double ez = sorted_zd_[idx] - pz;
                                double ed2 = ex * ex + ey * ey + ez * ez;
                                if (strict_lt ? (ed2 < r2) : (ed2 <= r2)) {
                                    if (++hits >= stop_at_count) return hits;
                                }
                            }
                        }
                    }
#else
                    (void)avx; (void)r2_f32_loose;
#endif
                    for (; i < e; ++i) {
                        double ex = sorted_xd_[i] - px;
                        double ey = sorted_yd_[i] - py;
                        double ez = sorted_zd_[i] - pz;
                        double ed2 = ex * ex + ey * ey + ez * ez;
                        if (strict_lt ? (ed2 < r2) : (ed2 <= r2)) {
                            if (++hits >= stop_at_count) return hits;
                        }
                    }
                }
            }
        }
    }
    return hits;
}

void SpatialHashGrid3D::self_join_within(double radius, bool strict_lt,
                                         std::vector<std::pair<uint32_t, uint32_t>>& out_pairs,
                                         bool use_avx512) const {
    if (n_points_ < 2) return;
    const double r2 = radius * radius;
    const float r2_f32_loose = static_cast<float>((radius + 1e-3) * (radius + 1e-3));
    const bool avx = use_avx512 && cpu_has_avx512();
    const int32_t span = static_cast<int32_t>(std::ceil(radius * inv_cell_size_));

#if defined(__AVX512F__)
    const __m512 vr2 = _mm512_set1_ps(r2_f32_loose);
#endif

    for (uint32_t a = 0; a < n_points_; ++a) {
        uint32_t orig_a = sorted_orig_idx_[a];
        double px = sorted_xd_[a], py = sorted_yd_[a], pz = sorted_zd_[a];
        int32_t cx0 = static_cast<int32_t>(std::floor(px * inv_cell_size_));
        int32_t cy0 = static_cast<int32_t>(std::floor(py * inv_cell_size_));
        int32_t cz0 = static_cast<int32_t>(std::floor(pz * inv_cell_size_));
#if defined(__AVX512F__)
        const __m512 vqx = _mm512_set1_ps(static_cast<float>(px));
        const __m512 vqy = _mm512_set1_ps(static_cast<float>(py));
        const __m512 vqz = _mm512_set1_ps(static_cast<float>(pz));
#endif
        for (int32_t dx = -span; dx <= span; ++dx) {
            for (int32_t dy = -span; dy <= span; ++dy) {
                for (int32_t dz = -span; dz <= span; ++dz) {
                    int32_t b = find_bucket(pack_cell_key(cx0 + dx, cy0 + dy, cz0 + dz));
                    if (b < 0) continue;
                    uint32_t s = bucket_offsets_[b];
                    uint32_t e = bucket_offsets_[b + 1];
                    uint32_t i = s;
#if defined(__AVX512F__)
                    if (avx) {
                        for (; i + 16u <= e; i += 16u) {
                            __m512 ux = _mm512_sub_ps(_mm512_loadu_ps(sorted_xf_.data() + i), vqx);
                            __m512 uy = _mm512_sub_ps(_mm512_loadu_ps(sorted_yf_.data() + i), vqy);
                            __m512 uz = _mm512_sub_ps(_mm512_loadu_ps(sorted_zf_.data() + i), vqz);
                            __m512 d2 = _mm512_fmadd_ps(ux, ux, _mm512_fmadd_ps(uy, uy, _mm512_mul_ps(uz, uz)));
                            __mmask16 mask = _mm512_cmp_ps_mask(d2, vr2, _CMP_LE_OQ);
                            while (mask) {
                                uint32_t bit = static_cast<uint32_t>(std::countr_zero(mask));
                                mask &= static_cast<__mmask16>(mask - 1);
                                uint32_t idx = i + bit;
                                uint32_t orig_b = sorted_orig_idx_[idx];
                                if (orig_a >= orig_b) continue;
                                double ex = sorted_xd_[idx] - px;
                                double ey = sorted_yd_[idx] - py;
                                double ez = sorted_zd_[idx] - pz;
                                double ed2 = ex * ex + ey * ey + ez * ez;
                                if (strict_lt ? (ed2 < r2) : (ed2 <= r2)) {
                                    out_pairs.emplace_back(orig_a, orig_b);
                                }
                            }
                        }
                    }
#else
                    (void)avx; (void)r2_f32_loose;
#endif
                    for (; i < e; ++i) {
                        uint32_t orig_b = sorted_orig_idx_[i];
                        if (orig_a >= orig_b) continue;
                        double ex = sorted_xd_[i] - px;
                        double ey = sorted_yd_[i] - py;
                        double ez = sorted_zd_[i] - pz;
                        double ed2 = ex * ex + ey * ey + ez * ez;
                        if (strict_lt ? (ed2 < r2) : (ed2 <= r2)) {
                            out_pairs.emplace_back(orig_a, orig_b);
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// Canonical 120-CCD Buffer/Ion/Solvent List (matches manifests/buffer_ccds.json)
// ============================================================================
namespace {

std::unordered_set<std::string>& buffer_ccd_set() {
    static std::unordered_set<std::string> kBuffers = {
        "HOH", "DOD", "WAT", "SO4", "PO4", "SUL", "PI", "POP", "PYR", "NO3",
        "CO3", "HCO", "BCT", "BO3", "CLO", "PER", "SCN", "AZI", "CN", "CYN",
        "GOL", "EDO", "PEG", "PGE", "1PE", "2PE", "P6G", "PG4", "PG0", "1PG",
        "P33", "P4G", "PE4", "PE5", "PE8", "PEU", "7PE", "MPD", "MRD", "DMS",
        "DMSO", "EOH", "MOH", "IPA", "FMT", "ACT", "ACY", "ACE", "NH2", "NH4",
        "CIT", "FLC", "TAR", "TLA", "MLA", "SIN", "SUC", "GLC", "BGC", "GAL",
        "MAN", "FUC", "NAG", "NDG", "TRS", "EPE", "MES", "MOPS", "MPO", "BES",
        "BIS", "BTB", "CAC", "CAPS", "CHES", "HEPES", "IMD", "TAPS", "TES", "TRIS",
        "URE", "GAI", "GDM", "NA", "K", "LI", "RB", "CS", "MG", "CA",
        "SR", "BA", "ZN", "FE", "FE2", "MN", "MN3", "CU", "CU1", "NI",
        "CO", "3CO", "CD", "HG", "PB", "PT", "AU", "AG", "AL", "GA",
        "CL", "BR", "IOD", "F", "BOG", "LMT", "LDA", "SDS", "C8E", "OLC"
    };
    return kBuffers;
}

} // namespace

void load_buffer_ccds_from_json(const std::string& json_path) {
    FILE* f = std::fopen(json_path.c_str(), "rb");
    if (!f) return;
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz <= 0) { std::fclose(f); return; }
    std::string content(static_cast<size_t>(sz), '\0');
    if (std::fread(content.data(), 1, content.size(), f) != content.size()) {
        std::fclose(f);
        return;
    }
    std::fclose(f);

    size_t pos = content.find("\"buffer_ccds\"");
    if (pos == std::string::npos) return;
    size_t lb = content.find('[', pos);
    size_t rb = content.find(']', lb);
    if (lb == std::string::npos || rb == std::string::npos) return;

    std::unordered_set<std::string> loaded;
    size_t p = lb + 1;
    while (p < rb) {
        size_t q1 = content.find('"', p);
        if (q1 == std::string::npos || q1 >= rb) break;
        size_t q2 = content.find('"', q1 + 1);
        if (q2 == std::string::npos || q2 >= rb) break;
        loaded.insert(content.substr(q1 + 1, q2 - q1 - 1));
        p = q2 + 1;
    }
    if (!loaded.empty()) {
        buffer_ccd_set() = std::move(loaded);
    }
}

bool is_water_ccd(const std::string& comp_id) {
    return comp_id == "HOH" || comp_id == "DOD" || comp_id == "WAT" || comp_id == "H2O";
}

bool is_crystallization_buffer_ccd(const std::string& comp_id) {
    return buffer_ccd_set().find(comp_id) != buffer_ccd_set().end();
}

bool is_standard_aa_ccd(const std::string& comp_id) {
    static const std::unordered_set<std::string> kAA = {
        "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
        "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
        "MSE", "SEC", "PYL"
    };
    return kAA.find(comp_id) != kAA.end();
}

bool is_nucleic_ccd(const std::string& comp_id) {
    static const std::unordered_set<std::string> kNA = {
        "A", "C", "G", "U", "I", "DA", "DC", "DG", "DT", "DI", "DU",
        "PSU", "5MC", "1MA", "7MG", "M2G", "OMC", "OMG", "H2U", "5MU"
    };
    return kNA.find(comp_id) != kNA.end();
}

char ccd_to_one_letter(const std::string& comp_id) {
    if (comp_id == "ALA") return 'A';
    if (comp_id == "ARG") return 'R';
    if (comp_id == "ASN") return 'N';
    if (comp_id == "ASP") return 'D';
    if (comp_id == "CYS") return 'C';
    if (comp_id == "GLN") return 'Q';
    if (comp_id == "GLU") return 'E';
    if (comp_id == "GLY") return 'G';
    if (comp_id == "HIS") return 'H';
    if (comp_id == "ILE") return 'I';
    if (comp_id == "LEU") return 'L';
    if (comp_id == "LYS") return 'K';
    if (comp_id == "MET" || comp_id == "MSE") return 'M';
    if (comp_id == "PHE") return 'F';
    if (comp_id == "PRO") return 'P';
    if (comp_id == "SER") return 'S';
    if (comp_id == "THR") return 'T';
    if (comp_id == "TRP") return 'W';
    if (comp_id == "TYR") return 'Y';
    if (comp_id == "VAL") return 'V';
    return 'X';
}

} // namespace molstore
