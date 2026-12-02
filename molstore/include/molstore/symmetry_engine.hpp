#pragma once

#include "molstore/format.hpp"
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace molstore {

struct AABB3D {
    float min_v[3];
    float max_v[3];

    static AABB3D empty();
    void expand(double x, double y, double z);
    void expand(const AABB3D& other);
    bool is_empty() const { return min_v[0] > max_v[0]; }
    double min_dist_sq_to_point(double x, double y, double z) const;
    double min_dist_sq_to_aabb(const AABB3D& o) const;
};

// Exact float64 SE(3) Rigid Transform T(x) = R * x + t
struct RigidTransform {
    double R[9]; // row-major 3x3
    double t[3];
    bool is_identity = true;
    bool is_orthogonal = true;

    static RigidTransform identity();
    static RigidTransform from_symop(const SymOp& op);
    SymOp to_symop(const char* oper_id) const;

    // Composition: (*this) * rhs -> x' = R1*(R2*x + t2) + t1
    RigidTransform compose(const RigidTransform& rhs) const;

    // Exact inverse T^{-1}(y) = R^{-1} (y - t); uses R^T when orthogonal, exact 3x3 inv otherwise
    RigidTransform inverse() const;

    inline void apply(double x, double y, double z, double& ox, double& oy, double& oz) const {
        if (is_identity) {
            ox = x; oy = y; oz = z;
            return;
        }
        ox = R[0] * x + R[1] * y + R[2] * z + t[0];
        oy = R[3] * x + R[4] * y + R[5] * z + t[1];
        oz = R[6] * x + R[7] * y + R[8] * z + t[2];
    }

    // Batch AVX-512 / vectorized SE(3) coordinate materialization
    void apply_batch_f64(const double* ix, const double* iy, const double* iz,
                         double* ox, double* oy, double* oz, uint32_t n,
                         bool use_avx512 = true) const;

    void apply_batch_f32(const float* ix, const float* iy, const float* iz,
                         float* ox, float* oy, float* oz, uint32_t n,
                         bool use_avx512 = true) const;

    // Exact tight transformed 3D AABB (Arvo's method, zero false negatives)
    AABB3D transform_aabb(const AABB3D& box) const;
};

// Candidate pair of assembly instances surviving AABB overlap + point-group orbit pruning
struct ContactPairCandidate {
    uint32_t inst_i;
    uint32_t inst_j;
    uint16_t chain_i;
    uint16_t chain_j;
    RigidTransform rel_T_ij;   // T_i^{-1} * T_j (transforms chain_j into chain_i's asymmetric frame!)
    uint32_t orbit_multiplicity; // number of symmetry-equivalent pairs represented by this orbit
    std::vector<std::pair<uint32_t, uint32_t>> orbit_members; // all (inst_i', inst_j') in this orbit
};

// Candidate assembly instance surviving SE(3) T_k^{-1} inverse-transform pushdown for a ball/box query
struct SurvivingInstance {
    uint32_t inst_idx;
    uint16_t chain_local_idx;
    RigidTransform T_k;
    RigidTransform T_k_inv;
    double pushed_q[3]; // T_k^{-1}(q) in asymmetric frame
    AABB3D pushed_aabb; // T_k^{-1}(query_aabb) in asymmetric frame
};

// ============================================================================
// SE(3) Spatial Predicate Pushdown & Point-Group Orbit Pruning API
// ============================================================================

// Ball query pushdown: prune assembly instances whose asym chain AABB is > radius from T_k^{-1}(q)
std::vector<SurvivingInstance> prune_instances_ball_pushdown(
    const AsmInstance* instances,
    uint32_t num_instances,
    const ChainMeta* chains,
    uint32_t num_chains,
    const SymOp* sym_ops,
    double qx, double qy, double qz,
    double radius,
    bool enable_pushdown,
    PhaseTimers* timers = nullptr);

// Box query pushdown: prune assembly instances whose asym chain AABB doesn't intersect T_k^{-1}(qbox) + margin
std::vector<SurvivingInstance> prune_instances_box_pushdown(
    const AsmInstance* instances,
    uint32_t num_instances,
    const ChainMeta* chains,
    uint32_t num_chains,
    const SymOp* sym_ops,
    const AABB3D& query_box,
    double margin,
    bool enable_pushdown,
    PhaseTimers* timers = nullptr);

// Pairwise inter-instance AABB overlap + Point-Group Orbit Deduplication (powers Q9 & Q10!)
// Checks exact relative transform equivalence T_ij = T_i^{-1} T_j within 1e-6 tol so zero false negatives!
std::vector<ContactPairCandidate> prune_inter_instance_pairs(
    const AsmInstance* instances,
    uint32_t num_instances,
    const ChainMeta* chains,
    uint32_t num_chains,
    const SymOp* sym_ops,
    double cutoff_radius,
    bool enable_aabb_prune,
    bool enable_orbit_prune,
    PhaseTimers* timers = nullptr);

// Helper: parse mmCIF _pdbx_struct_assembly_gen oper_expression (e.g. "1", "1-60", "(X0)(1-60)", "(1,2)(3-5)")
// into flat composed RigidTransforms using the entry's oper_list map.
struct RawOperDef {
    std::string id;
    RigidTransform T;
};

std::vector<std::pair<std::string, RigidTransform>> expand_oper_expression(
    const std::string& expr,
    const std::vector<RawOperDef>& oper_list);

} // namespace molstore
