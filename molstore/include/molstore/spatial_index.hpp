#pragma once

#include "molstore/format.hpp"
#include "molstore/symmetry_engine.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace molstore {

// ============================================================================
// 63-bit 3D Morton (Z-order) Spatial Key (21 bits per axis)
// ============================================================================
uint64_t morton3d_encode_u21(uint32_t x, uint32_t y, uint32_t z);
uint64_t morton3d_encode_global(double x, double y, double z); // exact canonical_schema.json formula
uint64_t morton3d_encode_point(double x, double y, double z, const AABB3D& bounds);

// Partition residue list of a Tier-B mega-complex into 3D Morton-ordered spatial tiles
struct ResidueSpatialInfo {
    uint32_t orig_res_idx;
    double anchor_x, anchor_y, anchor_z;
    uint32_t atom_count;
    uint16_t chain_local_idx;
    std::string comp_id;
};

struct TileAssignment {
    std::vector<uint32_t> residue_indices; // indices into original residue list
    AABB3D aabb;
    uint64_t chain_bitmap = 0;
    uint64_t comp_bloom64 = 0;
    uint32_t total_atoms = 0;
};

std::vector<TileAssignment> partition_residues_morton_tiles(
    const std::vector<ResidueSpatialInfo>& residues,
    const AABB3D& entry_bounds,
    uint32_t target_atoms_per_tile = kTileTargetAtoms,
    bool enable_morton_sort = true);

// ============================================================================
// Vectorized 3D Uniform Spatial Hash Grid + AVX-512 Distance Kernels
// ============================================================================
class SpatialHashGrid3D {
public:
    SpatialHashGrid3D() = default;

    // Build compact CSR SoA grid over points (x, y, z) with given cell_size (typically == query radius)
    void build(const double* x, const double* y, const double* z, uint32_t n, double cell_size);

    // Ball query: append all point indices within Euclidean distance <= radius (exact float64 boundary check)
    void query_ball(double qx, double qy, double qz, double radius,
                    std::vector<uint32_t>& out_indices,
                    bool use_avx512 = true) const;

    // Fast pair enumeration: find all (grid_idx, query_idx) pairs with dist <= radius (strict < if strict_lt)
    void find_pairs_within(const double* qx, const double* qy, const double* qz, uint32_t nq,
                           double radius, bool strict_lt,
                           std::vector<std::pair<uint32_t, uint32_t>>& out_pairs,
                           bool use_avx512 = true) const;

    // Fast early-exit contact count: returns count (capped at stop_at_count) of pairs with dist < radius
    uint32_t count_pairs_early_exit(const double* qx, const double* qy, const double* qz, uint32_t nq,
                                    double radius, bool strict_lt, uint32_t stop_at_count,
                                    bool use_avx512 = true) const;

    // Self-join within grid: find all pairs (i < j) with dist <= radius
    void self_join_within(double radius, bool strict_lt,
                          std::vector<std::pair<uint32_t, uint32_t>>& out_pairs,
                          bool use_avx512 = true) const;

    uint32_t size() const { return n_points_; }

private:
    static inline uint64_t pack_cell_key(int32_t cx, int32_t cy, int32_t cz) {
        // 21-bit biased signed coordinates packed into 63 bits
        uint64_t ux = static_cast<uint64_t>(cx + (1 << 20)) & 0x1FFFFFULL;
        uint64_t uy = static_cast<uint64_t>(cy + (1 << 20)) & 0x1FFFFFULL;
        uint64_t uz = static_cast<uint64_t>(cz + (1 << 20)) & 0x1FFFFFULL;
        return (ux << 42) | (uy << 21) | uz;
    }

    static inline uint32_t hash_cell(uint64_t key, uint32_t mask) {
        uint64_t h = key * 0x9e3779b97f4a7c15ULL;
        h ^= (h >> 30);
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= (h >> 27);
        return static_cast<uint32_t>(h) & mask;
    }

    int32_t find_bucket(uint64_t key) const;

    uint32_t n_points_ = 0;
    double cell_size_ = 6.0;
    double inv_cell_size_ = 1.0 / 6.0;

    // Open-addressing hash table mapping cell_key -> bucket index in [0, num_buckets)
    uint32_t ht_mask_ = 0;
    std::vector<uint64_t> ht_keys_;
    std::vector<int32_t> ht_vals_; // -1 if empty

    // CSR buckets of sorted points in SoA layout for contiguous AVX-512 loads
    std::vector<uint32_t> bucket_offsets_; // size = num_buckets + 1
    std::vector<uint32_t> sorted_orig_idx_;
    std::vector<float> sorted_xf_, sorted_yf_, sorted_zf_;
    std::vector<double> sorted_xd_, sorted_yd_, sorted_zd_;
};

// ============================================================================
// Typed NCI & Crystallization Buffer Chemistry Helpers (Q2 / Q6 / Q7)
// ============================================================================

enum class NCIType : uint8_t {
    SALT_BRIDGE = 0, // <= 4.0 A (ARG/LYS/HIS pos vs ASP/GLU neg)
    HBOND       = 1, // <= 3.5 A (polar N/O cross-chain)
    PI_PI       = 2, // <= 5.5 A (PHE/TYR/TRP/HIS ring centroid)
    DISULFIDE   = 3, // <= 2.40 A (CYS SG - CYS SG)
};

struct NCIHit {
    uint32_t entry_idx;
    NCIType type;
    uint16_t chain_a;
    uint16_t chain_b;
    int32_t res_a;
    int32_t res_b;
    float distance;
};

// Returns true if comp_id is in the canonical 120-CCD buffer/ion exclusion list (manifests/buffer_ccds.json)
bool is_crystallization_buffer_ccd(const std::string& comp_id);
void load_buffer_ccds_from_json(const std::string& json_path);
bool is_water_ccd(const std::string& comp_id);
bool is_standard_aa_ccd(const std::string& comp_id);
bool is_nucleic_ccd(const std::string& comp_id);
char ccd_to_one_letter(const std::string& comp_id);

} // namespace molstore
