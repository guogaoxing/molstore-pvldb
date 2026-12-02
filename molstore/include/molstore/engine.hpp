#pragma once

#include "molstore/codec_stardelta.hpp"
#include "molstore/format.hpp"
#include "molstore/spatial_index.hpp"
#include "molstore/symmetry_engine.hpp"
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace molstore {

// Per-entry / per-tile local string dictionary
struct LocalDict {
    std::vector<std::string> comp_ids;
    std::vector<std::string> atom_ids;
    std::vector<std::string> elements;
    std::vector<std::string> label_asyms;
    std::vector<std::string> auth_asyms;
    std::vector<std::string> alt_ids;    // index 0 == "" (null / '.')
    std::vector<std::string> ins_codes;  // index 0 == "" (null / '?')
    std::vector<std::string> entity_ids;
    std::vector<std::string> charge_strs; // index 0 == "" (null / '?'), exact raw mmCIF charge string!

    void serialize(std::vector<uint8_t>& out) const;
    void deserialize(const uint8_t* data, size_t len);
};

// Decoded SoA representation of an entry's atoms (supports full lossless or partial-tier decode)
struct DecodedAtoms {
    uint32_t entry_idx = 0;
    std::string pdb_id;
    uint32_t num_atoms = 0;
    uint32_t count_tier0 = 0;
    uint32_t count_tier1 = 0;
    uint32_t count_tier2 = 0;
    uint32_t count_hetatm = 0;
    uint32_t count_water = 0;
    uint32_t col_mask_loaded = 0;

    LocalDict dict;

    // Exact IEEE-754 float64 coordinates (populated when f64 decode requested)
    std::vector<double> x, y, z;
    // Fast float32 coordinates (optional fast path for ML / spatial queries)
    std::vector<float> xf, yf, zf;

    // Atom identity & structural hierarchy
    std::vector<uint8_t>  tier;            // AtomTier
    std::vector<uint8_t>  group_pdb;       // 0=ATOM, 1=HETATM
    std::vector<uint8_t>  is_primary_alt;  // 1 if alt_id in ("", "A"), 0 otherwise (zero AUX read for Q6/Q7/Q9/Q10!)
    std::vector<uint16_t> model_num;
    std::vector<uint16_t> chain_local_idx;
    std::vector<uint16_t> auth_asym_dict_id;
    std::vector<uint32_t> residue_local_idx;
    std::vector<int32_t>  label_seq_id;    // kNullDateDays if '.'
    std::vector<int32_t>  auth_seq_id;
    std::vector<uint16_t> comp_dict_id;
    std::vector<uint16_t> atom_dict_id;
    std::vector<uint16_t> elem_dict_id;
    std::vector<uint16_t> entity_dict_id;

    // Populated when COL_BFACTOR_OCC requested
    std::vector<double> b_factor;
    std::vector<double> occupancy;

    // Populated when COL_AUX_FULL requested (100% lossless round-trip)
    std::vector<uint32_t> orig_row_idx;
    std::vector<uint32_t> atom_site_id;
    std::vector<uint16_t> alt_dict_id;
    std::vector<uint16_t> ins_dict_id;
    std::vector<uint16_t> charge_dict_id; // index into dict.charge_strs (0 == null)
    std::vector<int16_t>  formal_charge;  // INT16_MIN if null
    // Sparse overrides when auth_comp_id != label_comp_id or auth_atom_id != label_atom_id
    std::vector<std::pair<uint32_t, std::string>> auth_comp_overrides;
    std::vector<std::pair<uint32_t, std::string>> auth_atom_overrides;

    // For virtual assembly materialization
    std::vector<uint32_t> asm_copy_id; // empty for asym; copy_id per atom for virtual assembly
    std::vector<uint32_t> asm_inst_idx; // empty for asym; 0..M-1 instance index for virtual assembly

    // Reorder all loaded arrays back to exact original mmCIF _atom_site row order (using orig_row_idx)
    void restore_original_row_order();
};

// Cold _atom_site_anisotrop table for an entry (0-ULP exact)
struct DecodedAnisotrop {
    uint32_t entry_idx = 0;
    uint32_t num_rows = 0;
    std::vector<uint32_t> atom_site_id;
    std::vector<double> u11, u22, u33, u12, u13, u23;
};

// Query result structures for Q1-Q10 & ML1-ML3
struct Q1Bucket {
    int32_t year;
    uint8_t method_enum;
    uint64_t entry_count;
};

struct Q2ModalityCounts {
    uint64_t counts[8] = {0}; // indexed by bit 0..7 of ModalityBits
    uint64_t total_entries = 0;
};

struct Q3ChainGapRow {
    uint32_t entry_idx;
    std::string pdb_id;
    std::string label_asym_id;
    uint32_t seqres_len;
    uint32_t resolved_bb_len;
    uint32_t modres_count;
    float missing_fraction;
};

struct Q6PocketHit {
    uint32_t entry_idx;
    std::string pdb_id;
    std::string ligand_comp_id;
    std::string ligand_chain;
    int32_t ligand_seq_id;
    uint32_t pocket_residue_count;
    uint32_t pocket_atom_count;
    uint32_t buried_ligand_atoms;
};

struct Q8SphereResult {
    uint32_t entry_idx;
    std::string pdb_id;
    uint32_t atoms_found;
    uint32_t tiles_scanned;
    uint32_t tiles_total;
    std::vector<double> x, y, z;
    std::vector<uint16_t> chain_idx;
    std::vector<int32_t> auth_seq_id;
    // Populated when include_atom_identity=true (exact per-atom multiset verification)
    std::vector<uint32_t> asm_inst_idx;
    std::vector<uint32_t> asm_copy_id;
    std::vector<uint32_t> orig_row_idx;
};

struct Q9AssemblyContactRow {
    uint32_t entry_idx;
    std::string pdb_id;
    uint32_t num_instances;
    uint32_t total_asm_res;
    uint32_t ca_contact_count;
    bool qualified; // >= min_ca_contacts CA-CA < 8A AND >= 1 heavy < 5A
};

struct Q10SymPocketRow {
    uint32_t entry_idx;
    std::string pdb_id;
    std::string ligand_chain;
    std::string ligand_comp_id;
    uint32_t sym_mate_pocket_atoms;
    uint32_t sym_mate_pocket_residues;
    uint32_t surviving_instances;
    uint32_t total_instances;
};

struct Q4BatchRow {
    std::string pdb_id;
    uint32_t n_atoms;
    double sum_x;
    double sum_y;
    double sum_z;
    double sum_b;
};

// ML1: ProteinMPNN contiguous [L, 4, 3] backbone tensor (N, CA, C, O)
struct ML1ComplexTensor {
    uint32_t entry_idx = 0;
    std::string pdb_id;
    uint32_t num_residues = 0;
    std::vector<float> coords_L43;  // size = num_residues * 4 * 3 (NaN for missing atoms)
    std::vector<uint8_t> mask_L4;   // 1 if present, 0 if missing
    std::vector<int16_t> chain_ids; // per-residue chain instance id
    std::vector<int8_t> aa_seq;     // 0..20 canonical AA index
};

// ML3: All-atom receptor binding pocket + HETATM ligand tensor
struct ML3PocketTensor {
    uint32_t entry_idx = 0;
    std::string pdb_id;
    std::string ligand_comp_id;
    uint32_t num_ligand_atoms = 0;
    uint32_t num_pocket_atoms = 0;
    std::vector<float> ligand_xyz;  // [N_lig * 3]
    std::vector<uint16_t> ligand_elem;
    std::vector<float> pocket_xyz;  // [N_pkt * 3]
    std::vector<uint16_t> pocket_elem;
    std::vector<uint16_t> pocket_comp;
};

// ============================================================================
// MolStoreEngine: Core Read & Vectorized Query Engine (Thread-Safe, Zero-Lock)
// ============================================================================
class MolStoreEngine {
public:
    MolStoreEngine() = default;
    ~MolStoreEngine();

    MolStoreEngine(const MolStoreEngine&) = delete;
    MolStoreEngine& operator=(const MolStoreEngine&) = delete;

    // Open a MolStore database directory (mmaps catalog.mstr, opens container FDs)
    void open(const std::string& db_dir);
    void close();
    bool is_open() const { return is_open_; }

    // Runtime ablation override (for 5-step waterfall & AVX-512/orbit ablations)
    void set_ablation(const AblationConfig& cfg) { ablation_ = cfg; }
    const AblationConfig& ablation() const { return ablation_; }

    // Cold-cache controller hook: calls posix_fadvise(DONTNEED) on catalog + all container FDs
    void advise_cold_cache() const;

    // Catalog accessors (zero-copy mmap pointers!)
    const CatalogHeader& header() const { return *cat_header_; }
    uint32_t num_entries() const { return cat_header_->num_entries; }
    const EntryDir* entries() const { return entry_dir_; }
    const EntryDir* lookup_entry(const std::string& pdb_id) const;
    int32_t lookup_entry_idx(const std::string& pdb_id) const;

    const ChainMeta* chains() const { return chains_; }
    const EntityMeta* entities() const { return entities_; }
    const ModResMeta* modres() const { return modres_; }
    const HetAtmSummary* hetatm_summaries() const { return hetatm_sum_; }
    const SymOp* sym_ops() const { return sym_ops_; }
    const AsmSpec* asm_specs() const { return asm_specs_; }
    const AsmInstance* asm_instances() const { return asm_instances_; }
    const AnisotropDir* anisotrop_dirs() const { return aniso_dir_; }
    const char* string_pool() const { return string_pool_; }

    // Core Point & Partial-Range Fetch (Q4a, Q4b, Q5)
    void read_entry(uint32_t entry_idx, uint32_t col_mask, DecodedAtoms& out,
                    bool exact_f64 = true, bool restore_row_order = false,
                    PhaseTimers* timers = nullptr) const;

    // Tier-B Spatial Tile Directory read (for Q8/Q10)
    void read_tier_b_tile_dirs(uint32_t entry_idx, TierBHeader& hdr,
                               std::vector<SpatialTileDir>& tiles,
                               LocalDict& shared_dict,
                               PhaseTimers* timers = nullptr) const;

    // Spatial ball query on asymmetric unit (uses Tier-B 3D AABB tile pruning!)
    void read_entry_ball(uint32_t entry_idx, double qx, double qy, double qz, double radius,
                         uint32_t col_mask, DecodedAtoms& out,
                         PhaseTimers* timers = nullptr) const;

    // Virtual Assembly Materialization (full or spatially pushed-down!)
    void read_assembly_virtual(uint32_t entry_idx, uint32_t asm_local_idx,
                               uint32_t col_mask, DecodedAtoms& out,
                               bool exact_f64 = true,
                               PhaseTimers* timers = nullptr) const;

    // On-Demand Cold _atom_site_anisotrop Read (Q5)
    bool read_anisotrop(uint32_t entry_idx, DecodedAnisotrop& out,
                        PhaseTimers* timers = nullptr) const;

    // ========================================================================
    // Native C++20 Vectorized Query Operators (Q1 - Q10, ML1 - ML3)
    // ========================================================================
    std::vector<Q1Bucket> query_q1_eligibility(
        double max_resolution = 3.5,
        int32_t max_release_date_days = 20088, // 2024-12-31
        PhaseTimers* timers = nullptr) const;

    Q2ModalityCounts query_q2_modality(PhaseTimers* timers = nullptr) const;

    std::vector<Q3ChainGapRow> query_q3_seqres_gaps(
        bool verify_backbone_tier01 = false,
        int num_threads = 1,
        PhaseTimers* timers = nullptr) const;

    std::vector<Q6PocketHit> query_q6_ligand_pockets(
        const std::vector<uint32_t>& entry_indices,
        double radius = 6.0,
        uint32_t min_ligand_heavy = 5,
        int num_threads = 1,
        PhaseTimers* timers = nullptr) const;

    std::vector<NCIHit> query_q7_typed_nci(
        const std::vector<uint32_t>& entry_indices,
        int num_threads = 1,
        PhaseTimers* timers = nullptr) const;

    Q8SphereResult query_q8_sphere_crop(
        uint32_t entry_idx,
        int32_t asm_local_idx, // -1 for asym, >=0 for biological assembly
        double qx, double qy, double qz,
        double radius = 25.0,
        PhaseTimers* timers = nullptr,
        bool include_atom_identity = false) const;

    std::vector<Q9AssemblyContactRow> query_q9_assembly_contacts(
        const std::vector<uint32_t>& entry_indices,
        uint32_t min_instances = 2,
        uint32_t max_instances = 351,
        uint32_t max_total_res = 10000,
        uint32_t min_ca_contacts = 3,
        double ca_cutoff = 8.0,
        double heavy_cutoff = 5.0,
        int num_threads = 1,
        PhaseTimers* timers = nullptr) const;

    std::vector<Q10SymPocketRow> query_q10_sym_ligand_pockets(
        const std::vector<uint32_t>& entry_indices,
        double radius = 6.0,
        uint32_t min_ligand_heavy = 5,
        int num_threads = 1,
        PhaseTimers* timers = nullptr) const;

    std::vector<Q4BatchRow> fetch_batch_q4(
        const std::vector<std::string>& pdb_ids,
        bool backbone_only,
        int num_threads = 1,
        PhaseTimers* timers = nullptr) const;

    std::vector<std::pair<int32_t, std::string>> filter_entries_q11(
        double max_resolution = 2.5,
        const std::string& method = "X-RAY",
        const std::string& modality = "ABAG",
        PhaseTimers* timers = nullptr) const;

    // ML1 / ML2 / ML3 Zero-Copy Tensor Packers
    void pack_ml1_backbone(uint32_t entry_idx, int32_t asm_local_idx,
                           ML1ComplexTensor& out, PhaseTimers* timers = nullptr) const;

    void pack_ml2_interface_crop(uint32_t entry_idx, int32_t asm_local_idx,
                                 uint32_t max_len, double iface_cutoff,
                                 uint64_t rng_seed, ML1ComplexTensor& out,
                                 PhaseTimers* timers = nullptr) const;

    void pack_ml3_pocket_all_atom(uint32_t entry_idx, double pocket_cutoff,
                                  uint32_t min_ligand_heavy,
                                  ML3PocketTensor& out, PhaseTimers* timers = nullptr) const;

private:
    void decode_frame_buffer(const uint8_t* buf, size_t buf_len,
                             uint32_t entry_idx, uint32_t col_mask,
                             const LocalDict* shared_dict,
                             bool exact_f64,
                             DecodedAtoms& out,
                             PhaseTimers* timers) const;

    void pread_exact(int fd, void* dst, size_t len, uint64_t offset, PhaseTimers* timers) const;

    bool is_open_ = false;
    std::string db_dir_;
    AblationConfig ablation_;

    // Catalog mmap
    int catalog_fd_ = -1;
    void* catalog_mmap_ = nullptr;
    size_t catalog_size_ = 0;

    const CatalogHeader* cat_header_ = nullptr;
    const EntryDir* entry_dir_ = nullptr;
    const uint32_t* hash_table_ = nullptr;
    const ChainMeta* chains_ = nullptr;
    const EntityMeta* entities_ = nullptr;
    const ModResMeta* modres_ = nullptr;
    const HetAtmSummary* hetatm_sum_ = nullptr;
    const SymOp* sym_ops_ = nullptr;
    const AsmSpec* asm_specs_ = nullptr;
    const AsmInstance* asm_instances_ = nullptr;
    const AnisotropDir* aniso_dir_ = nullptr;
    const AssemblyExceptionDir* asm_exc_dir_ = nullptr;
    const char* string_pool_ = nullptr;

    // Open read-only container FDs (safe for concurrent pread across 128 threads)
    std::vector<int> tier_a_fds_;
    std::vector<int> tier_b_fds_;
    std::vector<int> aniso_fds_;
};

} // namespace molstore
