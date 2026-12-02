#include "molstore/symmetry_engine.hpp"
#include "molstore/codec_stardelta.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace molstore {

// ============================================================================
// AABB3D
// ============================================================================
AABB3D AABB3D::empty() {
    AABB3D b;
    float inf = std::numeric_limits<float>::infinity();
    b.min_v[0] = b.min_v[1] = b.min_v[2] = inf;
    b.max_v[0] = b.max_v[1] = b.max_v[2] = -inf;
    return b;
}

void AABB3D::expand(double x, double y, double z) {
    float fx = static_cast<float>(x);
    float fy = static_cast<float>(y);
    float fz = static_cast<float>(z);
    if (fx < min_v[0]) min_v[0] = fx;
    if (fy < min_v[1]) min_v[1] = fy;
    if (fz < min_v[2]) min_v[2] = fz;
    if (fx > max_v[0]) max_v[0] = fx;
    if (fy > max_v[1]) max_v[1] = fy;
    if (fz > max_v[2]) max_v[2] = fz;
}

void AABB3D::expand(const AABB3D& o) {
    if (o.is_empty()) return;
    for (int i = 0; i < 3; ++i) {
        if (o.min_v[i] < min_v[i]) min_v[i] = o.min_v[i];
        if (o.max_v[i] > max_v[i]) max_v[i] = o.max_v[i];
    }
}

double AABB3D::min_dist_sq_to_point(double x, double y, double z) const {
    if (is_empty()) return std::numeric_limits<double>::infinity();
    double q[3] = {x, y, z};
    double d2 = 0.0;
    for (int i = 0; i < 3; ++i) {
        double lo = static_cast<double>(min_v[i]);
        double hi = static_cast<double>(max_v[i]);
        double d = 0.0;
        if (q[i] < lo) d = lo - q[i];
        else if (q[i] > hi) d = q[i] - hi;
        d2 += d * d;
    }
    return d2;
}

double AABB3D::min_dist_sq_to_aabb(const AABB3D& o) const {
    if (is_empty() || o.is_empty()) return std::numeric_limits<double>::infinity();
    double d2 = 0.0;
    for (int i = 0; i < 3; ++i) {
        double d = 0.0;
        if (static_cast<double>(max_v[i]) < static_cast<double>(o.min_v[i])) {
            d = static_cast<double>(o.min_v[i]) - static_cast<double>(max_v[i]);
        } else if (static_cast<double>(o.max_v[i]) < static_cast<double>(min_v[i])) {
            d = static_cast<double>(min_v[i]) - static_cast<double>(o.max_v[i]);
        }
        d2 += d * d;
    }
    return d2;
}

// ============================================================================
// RigidTransform SE(3)
// ============================================================================
RigidTransform RigidTransform::identity() {
    RigidTransform T;
    T.R[0] = 1.0; T.R[1] = 0.0; T.R[2] = 0.0;
    T.R[3] = 0.0; T.R[4] = 1.0; T.R[5] = 0.0;
    T.R[6] = 0.0; T.R[7] = 0.0; T.R[8] = 1.0;
    T.t[0] = T.t[1] = T.t[2] = 0.0;
    T.is_identity = true;
    T.is_orthogonal = true;
    return T;
}

RigidTransform RigidTransform::from_symop(const SymOp& op) {
    RigidTransform T;
    std::memcpy(T.R, op.R, sizeof(T.R));
    std::memcpy(T.t, op.t, sizeof(T.t));
    T.is_identity = (op.is_identity != 0);
    T.is_orthogonal = (op.is_orthogonal != 0);
    return T;
}

SymOp RigidTransform::to_symop(const char* oper_id) const {
    SymOp op{};
    if (oper_id) {
        std::strncpy(op.oper_id, oper_id, sizeof(op.oper_id) - 1);
    }
    std::memcpy(op.R, R, sizeof(R));
    std::memcpy(op.t, t, sizeof(t));

    // Check identity
    double id_err = 0.0;
    for (int i = 0; i < 3; ++i) {
        id_err = std::max(id_err, std::fabs(t[i]));
        for (int j = 0; j < 3; ++j) {
            id_err = std::max(id_err, std::fabs(R[i * 3 + j] - (i == j ? 1.0 : 0.0)));
        }
    }
    op.is_identity = (id_err < 1e-9) ? 1 : 0;

    // Check orthogonality ||R^T R - I||_inf < 1e-5
    double orth_err = 0.0;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            double dot = R[0 * 3 + i] * R[0 * 3 + j] +
                         R[1 * 3 + i] * R[1 * 3 + j] +
                         R[2 * 3 + i] * R[2 * 3 + j];
            orth_err = std::max(orth_err, std::fabs(dot - (i == j ? 1.0 : 0.0)));
        }
    }
    op.is_orthogonal = (orth_err < 1e-5) ? 1 : 0;

    double det = R[0] * (R[4] * R[8] - R[5] * R[7])
               - R[1] * (R[3] * R[8] - R[5] * R[6])
               + R[2] * (R[3] * R[7] - R[4] * R[6]);
    op.det_sign = (det >= 0.0) ? 1 : 0;
    return op;
}

RigidTransform RigidTransform::compose(const RigidTransform& rhs) const {
    if (is_identity) return rhs;
    if (rhs.is_identity) return *this;
    RigidTransform out;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            out.R[i * 3 + j] = R[i * 3 + 0] * rhs.R[0 * 3 + j]
                             + R[i * 3 + 1] * rhs.R[1 * 3 + j]
                             + R[i * 3 + 2] * rhs.R[2 * 3 + j];
        }
        out.t[i] = R[i * 3 + 0] * rhs.t[0]
                 + R[i * 3 + 1] * rhs.t[1]
                 + R[i * 3 + 2] * rhs.t[2]
                 + t[i];
    }
    SymOp tmp = out.to_symop("");
    out.is_identity = (tmp.is_identity != 0);
    out.is_orthogonal = (tmp.is_orthogonal != 0);
    return out;
}

RigidTransform RigidTransform::inverse() const {
    if (is_identity) return identity();
    RigidTransform inv;
    // Always compute exact 3x3 cofactor inverse (never approximate with R^T):
    // 6-decimal wwPDB matrices can have ||R^T R - I||_inf ~ 7e-6, causing >0.01 A drift at ~1,400 A!
    double det = R[0] * (R[4] * R[8] - R[5] * R[7])
               - R[1] * (R[3] * R[8] - R[5] * R[6])
               + R[2] * (R[3] * R[7] - R[4] * R[6]);
    if (std::fabs(det) < 1e-15) return identity();
    double idet = 1.0 / det;
    inv.R[0] =  (R[4] * R[8] - R[5] * R[7]) * idet;
    inv.R[1] = -(R[1] * R[8] - R[2] * R[7]) * idet;
    inv.R[2] =  (R[1] * R[5] - R[2] * R[4]) * idet;
    inv.R[3] = -(R[3] * R[8] - R[5] * R[6]) * idet;
    inv.R[4] =  (R[0] * R[8] - R[2] * R[6]) * idet;
    inv.R[5] = -(R[0] * R[5] - R[2] * R[3]) * idet;
    inv.R[6] =  (R[3] * R[7] - R[4] * R[6]) * idet;
    inv.R[7] = -(R[0] * R[7] - R[1] * R[6]) * idet;
    inv.R[8] =  (R[0] * R[4] - R[1] * R[3]) * idet;
    inv.is_orthogonal = is_orthogonal;
    inv.t[0] = -(inv.R[0] * t[0] + inv.R[1] * t[1] + inv.R[2] * t[2]);
    inv.t[1] = -(inv.R[3] * t[0] + inv.R[4] * t[1] + inv.R[5] * t[2]);
    inv.t[2] = -(inv.R[6] * t[0] + inv.R[7] * t[1] + inv.R[8] * t[2]);
    inv.is_identity = false;
    return inv;
}

void RigidTransform::apply_batch_f64(const double* ix, const double* iy, const double* iz,
                                     double* ox, double* oy, double* oz, uint32_t n,
                                     bool use_avx512) const {
    if (is_identity) {
        if (ox != ix) std::memcpy(ox, ix, n * sizeof(double));
        if (oy != iy) std::memcpy(oy, iy, n * sizeof(double));
        if (oz != iz) std::memcpy(oz, iz, n * sizeof(double));
        return;
    }
    uint32_t i = 0;
#if defined(__AVX512F__)
    if (use_avx512 && cpu_has_avx512()) {
        const __m512d r00 = _mm512_set1_pd(R[0]), r01 = _mm512_set1_pd(R[1]), r02 = _mm512_set1_pd(R[2]), t0 = _mm512_set1_pd(t[0]);
        const __m512d r10 = _mm512_set1_pd(R[3]), r11 = _mm512_set1_pd(R[4]), r12 = _mm512_set1_pd(R[5]), t1 = _mm512_set1_pd(t[1]);
        const __m512d r20 = _mm512_set1_pd(R[6]), r21 = _mm512_set1_pd(R[7]), r22 = _mm512_set1_pd(R[8]), t2 = _mm512_set1_pd(t[2]);
        for (; i + 8u <= n; i += 8u) {
            __m512d vx = _mm512_loadu_pd(ix + i);
            __m512d vy = _mm512_loadu_pd(iy + i);
            __m512d vz = _mm512_loadu_pd(iz + i);
            __m512d nx = _mm512_fmadd_pd(r00, vx, _mm512_fmadd_pd(r01, vy, _mm512_fmadd_pd(r02, vz, t0)));
            __m512d ny = _mm512_fmadd_pd(r10, vx, _mm512_fmadd_pd(r11, vy, _mm512_fmadd_pd(r12, vz, t1)));
            __m512d nz = _mm512_fmadd_pd(r20, vx, _mm512_fmadd_pd(r21, vy, _mm512_fmadd_pd(r22, vz, t2)));
            _mm512_storeu_pd(ox + i, nx);
            _mm512_storeu_pd(oy + i, ny);
            _mm512_storeu_pd(oz + i, nz);
        }
    }
#else
    (void)use_avx512;
#endif
    for (; i < n; ++i) {
        double x = ix[i], y = iy[i], z = iz[i];
        ox[i] = R[0] * x + R[1] * y + R[2] * z + t[0];
        oy[i] = R[3] * x + R[4] * y + R[5] * z + t[1];
        oz[i] = R[6] * x + R[7] * y + R[8] * z + t[2];
    }
}

void RigidTransform::apply_batch_f32(const float* ix, const float* iy, const float* iz,
                                     float* ox, float* oy, float* oz, uint32_t n,
                                     bool use_avx512) const {
    if (is_identity) {
        if (ox != ix) std::memcpy(ox, ix, n * sizeof(float));
        if (oy != iy) std::memcpy(oy, iy, n * sizeof(float));
        if (oz != iz) std::memcpy(oz, iz, n * sizeof(float));
        return;
    }
    const float fR[9] = {
        static_cast<float>(R[0]), static_cast<float>(R[1]), static_cast<float>(R[2]),
        static_cast<float>(R[3]), static_cast<float>(R[4]), static_cast<float>(R[5]),
        static_cast<float>(R[6]), static_cast<float>(R[7]), static_cast<float>(R[8])
    };
    const float ft[3] = {static_cast<float>(t[0]), static_cast<float>(t[1]), static_cast<float>(t[2])};
    uint32_t i = 0;
#if defined(__AVX512F__)
    if (use_avx512 && cpu_has_avx512()) {
        const __m512 r00 = _mm512_set1_ps(fR[0]), r01 = _mm512_set1_ps(fR[1]), r02 = _mm512_set1_ps(fR[2]), t0 = _mm512_set1_ps(ft[0]);
        const __m512 r10 = _mm512_set1_ps(fR[3]), r11 = _mm512_set1_ps(fR[4]), r12 = _mm512_set1_ps(fR[5]), t1 = _mm512_set1_ps(ft[1]);
        const __m512 r20 = _mm512_set1_ps(fR[6]), r21 = _mm512_set1_ps(fR[7]), r22 = _mm512_set1_ps(fR[8]), t2 = _mm512_set1_ps(ft[2]);
        for (; i + 16u <= n; i += 16u) {
            __m512 vx = _mm512_loadu_ps(ix + i);
            __m512 vy = _mm512_loadu_ps(iy + i);
            __m512 vz = _mm512_loadu_ps(iz + i);
            __m512 nx = _mm512_fmadd_ps(r00, vx, _mm512_fmadd_ps(r01, vy, _mm512_fmadd_ps(r02, vz, t0)));
            __m512 ny = _mm512_fmadd_ps(r10, vx, _mm512_fmadd_ps(r11, vy, _mm512_fmadd_ps(r12, vz, t1)));
            __m512 nz = _mm512_fmadd_ps(r20, vx, _mm512_fmadd_ps(r21, vy, _mm512_fmadd_ps(r22, vz, t2)));
            _mm512_storeu_ps(ox + i, nx);
            _mm512_storeu_ps(oy + i, ny);
            _mm512_storeu_ps(oz + i, nz);
        }
    }
#else
    (void)use_avx512;
#endif
    for (; i < n; ++i) {
        float x = ix[i], y = iy[i], z = iz[i];
        ox[i] = fR[0] * x + fR[1] * y + fR[2] * z + ft[0];
        oy[i] = fR[3] * x + fR[4] * y + fR[5] * z + ft[1];
        oz[i] = fR[6] * x + fR[7] * y + fR[8] * z + ft[2];
    }
}

AABB3D RigidTransform::transform_aabb(const AABB3D& box) const {
    if (box.is_empty()) return AABB3D::empty();
    if (is_identity) return box;
    AABB3D out;
    for (int i = 0; i < 3; ++i) {
        double lo = t[i], hi = t[i];
        for (int j = 0; j < 3; ++j) {
            double a = R[i * 3 + j] * static_cast<double>(box.min_v[j]);
            double b = R[i * 3 + j] * static_cast<double>(box.max_v[j]);
            lo += std::min(a, b);
            hi += std::max(a, b);
        }
        // Conservative 1e-4 A padding guarantees zero float32 rounding false negatives
        out.min_v[i] = static_cast<float>(lo - 1e-4);
        out.max_v[i] = static_cast<float>(hi + 1e-4);
    }
    return out;
}

// ============================================================================
// SE(3) Inverse-Transform Pushdown & Orbit Pruning
// ============================================================================
std::vector<SurvivingInstance> prune_instances_ball_pushdown(
    const AsmInstance* instances,
    uint32_t num_instances,
    const ChainMeta* chains,
    uint32_t num_chains,
    const SymOp* sym_ops,
    double qx, double qy, double qz,
    double radius,
    bool enable_pushdown,
    PhaseTimers* timers) {

    auto t0 = std::chrono::steady_clock::now();
    std::vector<SurvivingInstance> out;
    out.reserve(std::min<uint32_t>(num_instances, 32));
    const double r_safe = radius * 1.001 + 0.05;
    const double r2_safe = r_safe * r_safe;

    for (uint32_t k = 0; k < num_instances; ++k) {
        uint16_t cidx = instances[k].chain_local_idx;
        if (cidx >= num_chains) continue;
        RigidTransform Tk = RigidTransform::from_symop(sym_ops[instances[k].oper_local_idx]);
        RigidTransform Tk_inv = Tk.inverse();

        double pqx, pqy, pqz;
        Tk_inv.apply(qx, qy, qz, pqx, pqy, pqz);

        if (timers) timers->sym_ops_total++;

        if (enable_pushdown && Tk.is_orthogonal) {
            AABB3D cab;
            std::memcpy(cab.min_v, chains[cidx].aabb_min, 12);
            std::memcpy(cab.max_v, chains[cidx].aabb_max, 12);
            if (cab.min_dist_sq_to_point(pqx, pqy, pqz) > r2_safe) {
                if (timers) timers->sym_ops_pruned++;
                continue;
            }
        }

        SurvivingInstance si;
        si.inst_idx = k;
        si.chain_local_idx = cidx;
        si.T_k = Tk;
        si.T_k_inv = Tk_inv;
        si.pushed_q[0] = pqx;
        si.pushed_q[1] = pqy;
        si.pushed_q[2] = pqz;
        si.pushed_aabb = AABB3D::empty();
        si.pushed_aabb.expand(pqx - r_safe, pqy - r_safe, pqz - r_safe);
        si.pushed_aabb.expand(pqx + r_safe, pqy + r_safe, pqz + r_safe);
        out.push_back(si);
    }

    if (timers) {
        timers->t_sym_ns += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
    }
    return out;
}

std::vector<SurvivingInstance> prune_instances_box_pushdown(
    const AsmInstance* instances,
    uint32_t num_instances,
    const ChainMeta* chains,
    uint32_t num_chains,
    const SymOp* sym_ops,
    const AABB3D& query_box,
    double margin,
    bool enable_pushdown,
    PhaseTimers* timers) {

    auto t0 = std::chrono::steady_clock::now();
    std::vector<SurvivingInstance> out;
    const double m_safe = margin * 1.001 + 0.05;
    const double m2_safe = m_safe * m_safe;

    for (uint32_t k = 0; k < num_instances; ++k) {
        uint16_t cidx = instances[k].chain_local_idx;
        if (cidx >= num_chains) continue;
        RigidTransform Tk = RigidTransform::from_symop(sym_ops[instances[k].oper_local_idx]);
        RigidTransform Tk_inv = Tk.inverse();
        AABB3D pbox = Tk_inv.transform_aabb(query_box);

        if (timers) timers->sym_ops_total++;

        if (enable_pushdown && Tk.is_orthogonal) {
            AABB3D cab;
            std::memcpy(cab.min_v, chains[cidx].aabb_min, 12);
            std::memcpy(cab.max_v, chains[cidx].aabb_max, 12);
            if (cab.min_dist_sq_to_aabb(pbox) > m2_safe) {
                if (timers) timers->sym_ops_pruned++;
                continue;
            }
        }

        SurvivingInstance si;
        si.inst_idx = k;
        si.chain_local_idx = cidx;
        si.T_k = Tk;
        si.T_k_inv = Tk_inv;
        si.pushed_q[0] = 0.5 * (pbox.min_v[0] + pbox.max_v[0]);
        si.pushed_q[1] = 0.5 * (pbox.min_v[1] + pbox.max_v[1]);
        si.pushed_q[2] = 0.5 * (pbox.min_v[2] + pbox.max_v[2]);
        si.pushed_aabb = pbox;
        out.push_back(si);
    }

    if (timers) {
        timers->t_sym_ns += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
    }
    return out;
}

namespace {

inline uint64_t hash_rigid_orbit(uint16_t c1, uint16_t c2, const RigidTransform& T) {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](int64_t v) {
        h ^= static_cast<uint64_t>(v);
        h *= 1099511628211ULL;
    };
    mix(c1);
    mix(c2);
    // Quantize at 1e-4 for coarse hash bucketing; exact 1e-6 check resolves collisions
    for (int i = 0; i < 9; ++i) mix(std::llround(T.R[i] * 1e4));
    for (int i = 0; i < 3; ++i) mix(std::llround(T.t[i] * 1e3));
    return h;
}

inline bool rigid_exact_match(const RigidTransform& a, const RigidTransform& b) {
    for (int i = 0; i < 9; ++i) {
        if (std::fabs(a.R[i] - b.R[i]) > 1e-6) return false;
    }
    for (int i = 0; i < 3; ++i) {
        if (std::fabs(a.t[i] - b.t[i]) > 1e-5) return false;
    }
    return true;
}

inline bool rigid_lex_less(const RigidTransform& a, const RigidTransform& b) {
    for (int i = 0; i < 9; ++i) {
        if (std::fabs(a.R[i] - b.R[i]) > 1e-6) return a.R[i] < b.R[i];
    }
    for (int i = 0; i < 3; ++i) {
        if (std::fabs(a.t[i] - b.t[i]) > 1e-5) return a.t[i] < b.t[i];
    }
    return false;
}

} // namespace

std::vector<ContactPairCandidate> prune_inter_instance_pairs(
    const AsmInstance* instances,
    uint32_t num_instances,
    const ChainMeta* chains,
    uint32_t num_chains,
    const SymOp* sym_ops,
    double cutoff_radius,
    bool enable_aabb_prune,
    bool enable_orbit_prune,
    PhaseTimers* timers) {

    auto t0 = std::chrono::steady_clock::now();
    std::vector<ContactPairCandidate> result;
    if (num_instances < 2) return result;

    // Precompute per-instance transforms, inverses, and transformed 3D AABBs
    std::vector<RigidTransform> T_list(num_instances);
    std::vector<RigidTransform> T_inv_list(num_instances);
    std::vector<AABB3D> boxes(num_instances);
    for (uint32_t i = 0; i < num_instances; ++i) {
        uint16_t ci = instances[i].chain_local_idx;
        T_list[i] = RigidTransform::from_symop(sym_ops[instances[i].oper_local_idx]);
        T_inv_list[i] = T_list[i].inverse();
        if (ci < num_chains) {
            AABB3D cab;
            std::memcpy(cab.min_v, chains[ci].aabb_min, 12);
            std::memcpy(cab.max_v, chains[ci].aabb_max, 12);
            boxes[i] = T_list[i].transform_aabb(cab);
        } else {
            boxes[i] = AABB3D::empty();
        }
    }

    const double r_safe = cutoff_radius + 1e-2;
    const double r2_safe = r_safe * r_safe;

    // Hash map from orbit key -> list of indices in `result`
    std::unordered_map<uint64_t, std::vector<size_t>> orbit_buckets;
    if (enable_orbit_prune) orbit_buckets.reserve(std::min<size_t>(num_instances * 4, 4096));

    for (uint32_t i = 0; i < num_instances; ++i) {
        uint16_t ci = instances[i].chain_local_idx;
        if (ci >= num_chains) continue;
        for (uint32_t j = i + 1; j < num_instances; ++j) {
            uint16_t cj = instances[j].chain_local_idx;
            if (cj >= num_chains) continue;

            if (timers) timers->sym_ops_total++;

            // Stage 1: Exact transformed 3D AABB overlap filter
            if (enable_aabb_prune) {
                if (boxes[i].min_dist_sq_to_aabb(boxes[j]) > r2_safe) {
                    if (timers) timers->sym_ops_pruned++;
                    continue;
                }
            }

            if (timers) timers->orbits_total++;

            // Stage 2: Relative rigid motion T_ij = T_i^{-1} * T_j
            uint32_t canon_i = i, canon_j = j;
            uint16_t canon_ci = ci, canon_cj = cj;
            RigidTransform rel = T_inv_list[i].compose(T_list[j]);

            if (enable_orbit_prune) {
                // Canonicalize pair ordering so (A, B) and (B, A) match the same point-group orbit!
                if (ci > cj) {
                    std::swap(canon_i, canon_j);
                    std::swap(canon_ci, canon_cj);
                    rel = T_inv_list[j].compose(T_list[i]);
                } else if (ci == cj && rel.is_orthogonal) {
                    RigidTransform rel_inv = rel.inverse();
                    if (rigid_lex_less(rel_inv, rel)) {
                        std::swap(canon_i, canon_j);
                        rel = rel_inv;
                    }
                }

                uint64_t key = hash_rigid_orbit(canon_ci, canon_cj, rel);
                auto it = orbit_buckets.find(key);
                bool merged = false;
                if (it != orbit_buckets.end()) {
                    for (size_t cand_idx : it->second) {
                        auto& cand = result[cand_idx];
                        if (cand.chain_i == canon_ci && cand.chain_j == canon_cj &&
                            rigid_exact_match(cand.rel_T_ij, rel)) {
                            cand.orbit_multiplicity++;
                            cand.orbit_members.emplace_back(i, j);
                            merged = true;
                            break;
                        }
                    }
                }
                if (merged) continue;

                size_t new_idx = result.size();
                ContactPairCandidate cand;
                cand.inst_i = canon_i;
                cand.inst_j = canon_j;
                cand.chain_i = canon_ci;
                cand.chain_j = canon_cj;
                cand.rel_T_ij = rel;
                cand.orbit_multiplicity = 1;
                cand.orbit_members.emplace_back(i, j);
                result.push_back(std::move(cand));
                orbit_buckets[key].push_back(new_idx);
            } else {
                ContactPairCandidate cand;
                cand.inst_i = i;
                cand.inst_j = j;
                cand.chain_i = ci;
                cand.chain_j = cj;
                cand.rel_T_ij = rel;
                cand.orbit_multiplicity = 1;
                cand.orbit_members.emplace_back(i, j);
                result.push_back(std::move(cand));
            }
        }
    }

    if (timers) {
        timers->orbits_unique += result.size();
        timers->t_sym_ns += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
    }
    return result;
}

// ============================================================================
// mmCIF _pdbx_struct_assembly_gen.oper_expression Parser
// ============================================================================
namespace {

std::string trim_ws_quotes(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\'' || s[a] == '"')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\'' || s[b - 1] == '"')) --b;
    return s.substr(a, b - a);
}

std::vector<std::string> expand_single_group(const std::string& grp) {
    std::vector<std::string> ids;
    size_t pos = 0;
    while (pos < grp.size()) {
        size_t comma = grp.find(',', pos);
        if (comma == std::string::npos) comma = grp.size();
        std::string tok = trim_ws_quotes(grp.substr(pos, comma - pos));
        if (!tok.empty()) {
            size_t dash = tok.find('-');
            if (dash != std::string::npos && dash > 0 && dash + 1 < tok.size()) {
                // Check if numeric range e.g. "1-60"
                std::string s1 = tok.substr(0, dash);
                std::string s2 = tok.substr(dash + 1);
                bool all_dig = !s1.empty() && !s2.empty() &&
                    std::all_of(s1.begin(), s1.end(), [](unsigned char c) { return std::isdigit(c); }) &&
                    std::all_of(s2.begin(), s2.end(), [](unsigned char c) { return std::isdigit(c); });
                if (all_dig) {
                    int lo = std::stoi(s1);
                    int hi = std::stoi(s2);
                    if (lo <= hi && (hi - lo) <= 10000) {
                        for (int k = lo; k <= hi; ++k) ids.push_back(std::to_string(k));
                    } else {
                        ids.push_back(tok);
                    }
                } else {
                    ids.push_back(tok);
                }
            } else {
                ids.push_back(tok);
            }
        }
        pos = comma + 1;
    }
    return ids;
}

} // namespace

std::vector<std::pair<std::string, RigidTransform>> expand_oper_expression(
    const std::string& raw_expr,
    const std::vector<RawOperDef>& oper_list) {

    std::unordered_map<std::string, RigidTransform> op_map;
    op_map.reserve(oper_list.size() * 2 + 1);
    for (const auto& o : oper_list) op_map[o.id] = o.T;

    std::string expr = trim_ws_quotes(raw_expr);
    if (expr.empty()) return {};

    // Split parenthesized groups: "(X0)(1-60)" -> ["X0", "1-60"], or "1-60" -> ["1-60"]
    std::vector<std::vector<std::string>> groups;
    if (expr.find('(') != std::string::npos) {
        size_t i = 0;
        while (i < expr.size()) {
            if (expr[i] == '(') {
                size_t close = expr.find(')', i + 1);
                if (close == std::string::npos) break;
                groups.push_back(expand_single_group(expr.substr(i + 1, close - i - 1)));
                i = close + 1;
            } else {
                ++i;
            }
        }
    } else {
        groups.push_back(expand_single_group(expr));
    }

    if (groups.empty()) return {};

    // Cartesian product: mmCIF convention applies rightmost group first, then left: T_left * T_right
    std::vector<std::pair<std::string, RigidTransform>> cur;
    for (const auto& id : groups[0]) {
        auto it = op_map.find(id);
        if (it != op_map.end()) {
            cur.emplace_back(id, it->second);
        }
    }

    for (size_t g = 1; g < groups.size(); ++g) {
        std::vector<std::pair<std::string, RigidTransform>> next;
        next.reserve(cur.size() * groups[g].size());
        for (const auto& left : cur) {
            for (const auto& rid : groups[g]) {
                auto it = op_map.find(rid);
                if (it != op_map.end()) {
                    next.emplace_back(left.first + "*" + rid, left.second.compose(it->second));
                }
            }
        }
        cur = std::move(next);
    }
    return cur;
}

} // namespace molstore
