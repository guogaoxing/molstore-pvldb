#pragma once

#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace molstore {

static constexpr char kCatalogMagic[8]   = {'M', 'S', 'T', 'R', 'C', 'A', 'T', '1'};
static constexpr char kContainerMagic[8] = {'M', 'S', 'T', 'R', 'C', 'N', 'T', '1'};
static constexpr char kAnisoMagic[8]     = {'M', 'S', 'T', 'R', 'A', 'N', 'I', '1'};
static constexpr uint32_t kFormatVersion = 1;
static constexpr uint32_t kPageAlignment = 4096;
static constexpr uint32_t kTierBAtomThreshold = 65536;
static constexpr uint32_t kTileTargetAtoms = 6144;
static constexpr uint64_t kContainerTargetBytes = 256ULL * 1024ULL * 1024ULL;
static constexpr uint32_t kNullUint32 = 0xFFFFFFFFu;
static constexpr int32_t  kNullDateDays = INT32_MIN;

// Entry tier classification
enum class TierFlag : uint8_t {
    TIER_A_MICRO = 0, // <64K atoms: 4KB-aligned single-pread micro-packed frame
    TIER_B_TILED = 1, // >=64K atoms: 3D Morton residue-granular spatial tiles
};

// Experimental method enum (matches Q1/Q11 canonical predicates & bench/engines/molstore_engine.py)
enum class MethodEnum : uint8_t {
    OTHER = 0,
    XRAY = 1,       // X-RAY DIFFRACTION
    EM = 2,         // ELECTRON MICROSCOPY
    NMR = 3,        // SOLUTION NMR / SOLID-STATE NMR
    NEUTRON = 4,    // NEUTRON DIFFRACTION
    EC = 5,         // ELECTRON CRYSTALLOGRAPHY
    HYBRID = 6,
};

// 8-bit modality bitmask (XBind Gate 6 / Q2)
enum ModalityBits : uint8_t {
    MOD_PL     = 1u << 0, // Protein-Ligand
    MOD_PP     = 1u << 1, // Protein-Protein
    MOD_ABAG   = 1u << 2, // Antibody-Antigen
    MOD_PEPP   = 1u << 3, // Peptide-Protein
    MOD_PDNA   = 1u << 4, // Protein-DNA
    MOD_PRNA   = 1u << 5, // Protein-RNA
    MOD_RNA_SM = 1u << 6, // RNA-Small Molecule
    MOD_DNA_SM = 1u << 7, // DNA-Small Molecule
};

// Entry bitflags
enum EntryFlags : uint8_t {
    EFLAG_HAS_ANISOTROP    = 1u << 0,
    EFLAG_HIGH_PREC_5_6DEC = 1u << 1,
    EFLAG_IS_MULTIMODEL    = 1u << 2,
    EFLAG_HAS_ASM_PATCH    = 1u << 3,
    EFLAG_HAS_LIGAND       = 1u << 4,
    EFLAG_HAS_NUCLEIC      = 1u << 5,
    EFLAG_HAS_PROTEIN      = 1u << 6,
    EFLAG_HAS_WATER        = 1u << 7,
};

// Polymer type for ChainMeta
enum class PolymerType : uint8_t {
    NONPOLY = 0,
    PROTEIN = 1,
    DNA = 2,
    RNA = 3,
    NA_HYBRID = 4,
    PEPTIDE = 5,
    WATER = 6,
    BRANCHED = 7,
};

// Atom role tiers within a frame / tile
enum class AtomTier : uint8_t {
    TIER0_ANCHOR    = 0, // CA (protein), P or C4' (nucleic)
    TIER1_BACKBONE  = 1, // N, C, O (protein), O5'/C5'/C4'/C3'/O3' (nucleic)
    TIER2_SIDECHAIN = 2, // Polymer heavy sidechain + H atoms
    TIER3_HETATM    = 3, // Non-water HETATM (ligands, ions, cofactors)
    TIER4_WATER     = 4, // HOH / DOD waters
};

// Column selection mask for partial-range pread & late materialization
enum ColumnMask : uint32_t {
    COL_TIER0_COORDS = 1u << 0,
    COL_TIER1_COORDS = 1u << 1,
    COL_TIER2_COORDS = 1u << 2,
    COL_HETATM       = 1u << 3,
    COL_WATER        = 1u << 4,
    COL_BFACTOR_OCC  = 1u << 5,
    COL_AUX_FULL     = 1u << 6, // alt_id, ins_code, charge, auth_* cols, orig_row_idx
    COL_ANISOTROP    = 1u << 7,

    COL_BACKBONE_ONLY = COL_TIER0_COORDS | COL_TIER1_COORDS,
    COL_ALL_HEAVY     = COL_TIER0_COORDS | COL_TIER1_COORDS | COL_TIER2_COORDS | COL_HETATM,
    COL_FULL_ATOM_SITE = COL_TIER0_COORDS | COL_TIER1_COORDS | COL_TIER2_COORDS |
                         COL_HETATM | COL_WATER | COL_BFACTOR_OCC | COL_AUX_FULL,
};

// Ablation toggles for the 5-step PVLDB waterfall ablation
struct AblationConfig {
    bool enable_virtual_sym = true;        // Step 2: store asym + sym ops vs materialized assemblies
    bool enable_stardelta_tiering = true;  // Step 3: CA-StarDelta + atom-role tiering vs flat Zstd float64
    bool enable_two_tier_skew = true;      // Step 4: 4KB micro-frames + Tier-B vs uniform flat blocks
    bool enable_morton_and_se3_pushdown = true; // Step 5: 3D Morton tiles + AABB + T_k^-1 + orbit pruning
    bool enable_avx512 = true;             // Runtime SIMD vs scalar verification toggle
    bool enable_orbit_pruning = true;      // Sub-toggle for point-group orbit dedup in Q9/Q10

    uint32_t to_flags() const {
        uint32_t f = 0;
        if (enable_virtual_sym) f |= 1u << 0;
        if (enable_stardelta_tiering) f |= 1u << 1;
        if (enable_two_tier_skew) f |= 1u << 2;
        if (enable_morton_and_se3_pushdown) f |= 1u << 3;
        if (enable_avx512) f |= 1u << 4;
        if (enable_orbit_pruning) f |= 1u << 5;
        return f;
    }
    static AblationConfig from_flags(uint32_t f) {
        AblationConfig c;
        c.enable_virtual_sym = (f & (1u << 0)) != 0;
        c.enable_stardelta_tiering = (f & (1u << 1)) != 0;
        c.enable_two_tier_skew = (f & (1u << 2)) != 0;
        c.enable_morton_and_se3_pushdown = (f & (1u << 3)) != 0;
        c.enable_avx512 = (f & (1u << 4)) != 0;
        c.enable_orbit_pruning = (f & (1u << 5)) != 0;
        return c;
    }
};

// Fine-grained per-phase instrumentation for PVLDB stacked latency breakdowns
struct PhaseTimers {
    uint64_t t_io_ns = 0;
    uint64_t t_decode_ns = 0;
    uint64_t t_filter_ns = 0;
    uint64_t t_sym_ns = 0;
    uint64_t t_pack_ns = 0;
    uint64_t bytes_read = 0;
    uint64_t atoms_decoded = 0;
    uint64_t atoms_emitted = 0;
    uint64_t tiles_total = 0;
    uint64_t tiles_pruned = 0;
    uint64_t sym_ops_total = 0;
    uint64_t sym_ops_pruned = 0;
    uint64_t orbits_total = 0;
    uint64_t orbits_unique = 0;

    void add(const PhaseTimers& o) {
        t_io_ns += o.t_io_ns;
        t_decode_ns += o.t_decode_ns;
        t_filter_ns += o.t_filter_ns;
        t_sym_ns += o.t_sym_ns;
        t_pack_ns += o.t_pack_ns;
        bytes_read += o.bytes_read;
        atoms_decoded += o.atoms_decoded;
        atoms_emitted += o.atoms_emitted;
        tiles_total += o.tiles_total;
        tiles_pruned += o.tiles_pruned;
        sym_ops_total += o.sym_ops_total;
        sym_ops_pruned += o.sym_ops_pruned;
        orbits_total += o.orbits_total;
        orbits_unique += o.orbits_unique;
    }
};

// ============================================================================
// ON-DISK FIXED-WIDTH BINARY STRUCTURES (all packed / explicit alignment)
// ============================================================================

struct alignas(8) CatalogHeader {
    char magic[8];
    uint32_t version;
    uint32_t ablation_flags;
    uint32_t num_entries;
    uint32_t hash_table_size; // power of 2 (>= 2 * num_entries)
    uint32_t num_tier_a_containers;
    uint32_t num_tier_b_containers;
    uint32_t num_anisotrop_containers;
    uint32_t num_chains;
    uint32_t num_entities;
    uint32_t num_modres;
    uint32_t num_hetatm_summary;
    uint32_t num_sym_ops;
    uint32_t num_asm_specs;
    uint32_t num_asm_instances;
    uint32_t num_anisotrop_dir;
    uint32_t num_asm_exceptions;

    uint64_t off_entry_dir;
    uint64_t off_hash_table;
    uint64_t off_chains;
    uint64_t off_entities;
    uint64_t off_modres;
    uint64_t off_hetatm_summary;
    uint64_t off_sym_ops;
    uint64_t off_asm_specs;
    uint64_t off_asm_instances;
    uint64_t off_anisotrop_dir;
    uint64_t off_asm_exceptions;
    uint64_t off_string_pool;
    uint64_t string_pool_bytes;
    uint64_t total_atoms_corpus;
    uint64_t reserved[9];
};
static_assert(sizeof(CatalogHeader) == 256, "CatalogHeader size mismatch");

// Exactly 128 bytes per PDB entry -> 253,119 entries = 32.4 MB mmap-resident!
struct alignas(8) EntryDir {
    char pdb_id[8];               // 0..7   lowercase 4-char (or extended) PDB ID, NUL-padded
    uint32_t entry_idx;           // 8..11
    uint8_t tier_flag;            // 12     low bit=TierFlag (0=TIER_A,1=TIER_B); high nibble=max_coord_decimals (0..15)
    uint8_t method_enum;          // 13     MethodEnum
    uint8_t modality_mask;        // 14     ModalityBits
    uint8_t flags;                // 15     EntryFlags
    uint16_t container_id;        // 16..17 container file index
    uint16_t num_models;          // 18..19
    uint32_t resolution_milli;    // 20..23 milli-Angstroms (kNullUint32 if absent)
    int32_t release_date_days;    // 24..27 days since 1970-01-01 (kNullDateDays if absent)
    uint32_t frame_length;        // 28..31 total bytes of entry frame (or Tier-B header+tiles)
    uint64_t frame_offset;        // 32..39 4KB-aligned offset in container
    uint32_t tier01_prefix_len;   // 40..43 bytes from frame_offset covering header+tables+Tier0+Tier1
    uint32_t num_atoms_total;     // 44..47
    uint32_t num_atoms_tier0;     // 48..51
    uint32_t num_atoms_tier1;     // 52..55
    uint32_t num_atoms_tier2;     // 56..59
    uint32_t num_atoms_hetatm;    // 60..63
    uint32_t num_atoms_water;     // 64..67
    uint32_t num_residues;        // 68..71
    uint16_t num_chains;          // 72..73
    uint16_t num_tiles;           // 74..75 0 for Tier-A, >=1 for Tier-B
    uint32_t chain_meta_offset;   // 76..79 offset into global ChainMeta[]
    uint32_t asm_spec_offset;     // 80..83 offset into global AsmSpec[]
    uint16_t asm_spec_count;      // 84..85
    uint16_t sym_op_count;        // 86..87
    uint32_t sym_op_offset;       // 88..91 offset into global SymOp[]
    uint32_t anisotrop_dir_idx;   // 92..95 kNullUint32 if none
    float aabb_min[3];            // 96..107 global asymmetric 3D AABB min
    float aabb_max[3];            // 108..119 global asymmetric 3D AABB max
    uint32_t hetatm_sum_offset;   // 120..123 offset into global HetAtmSummary[]
    uint16_t hetatm_sum_count;    // 124..125
    uint16_t entity_count;        // 126..127
};
static_assert(sizeof(EntryDir) == 128, "EntryDir must be exactly 128 bytes");

// Per-chain catalog metadata with exact 3D AABB for O(1) SE(3) pruning before disk I/O
struct alignas(8) ChainMeta {
    uint32_t entry_idx;           // 0..3
    uint16_t chain_local_idx;     // 4..5
    uint8_t polymer_type;         // 6     PolymerType
    uint8_t flags;                // 7     bit0=is_antibody_like, bit1=has_resolved_coords, bit2=has_modres
    char label_asym_id[8];        // 8..15
    char auth_asym_id[8];         // 16..23
    uint32_t entity_id;           // 24..27 numeric entity_id (or hash)
    uint32_t seqres_len;          // 28..31 canonical sequence length from _entity_poly_seq
    uint32_t resolved_res_count;  // 32..35 residues with >=1 resolved atom
    uint32_t resolved_bb_count;   // 36..39 residues with resolved backbone (N,CA,C or P/C4')
    float aabb_min[3];            // 40..51 exact chain 3D AABB min
    float aabb_max[3];            // 52..63 exact chain 3D AABB max
};
static_assert(sizeof(ChainMeta) == 64, "ChainMeta must be 64 bytes");

// Entity metadata (for Q2 modality classification & Q3 SEQRES audit)
struct alignas(8) EntityMeta {
    uint32_t entry_idx;
    uint32_t entity_id;
    uint8_t entity_type;    // 0=other, 1=polymer, 2=non-polymer, 3=water, 4=branched
    uint8_t polymer_type;   // PolymerType
    uint16_t num_chains;
    uint32_t seq_offset;    // offset into catalog string pool (canonical 1-letter seq)
    uint32_t seq_len;
    uint32_t desc_offset;   // offset into catalog string pool (_entity.pdbx_description)
    uint32_t desc_len;
    uint32_t reserved;
};
static_assert(sizeof(EntityMeta) == 32, "EntityMeta must be 32 bytes");

// Modified residue metadata (_pdbx_struct_mod_residue) for Q3
struct alignas(8) ModResMeta {
    uint32_t entry_idx;
    int32_t label_seq_id;
    int32_t auth_seq_id;
    char label_asym_id[8];
    char comp_id[8];
    char parent_comp_id[8];
    uint32_t reserved;
};
static_assert(sizeof(ModResMeta) == 40, "ModResMeta must be 40 bytes");

// Compact non-water HETATM ligand summary for Q2/Q6/Q10 pruning
struct alignas(8) HetAtmSummary {
    uint32_t entry_idx;
    int32_t auth_seq_id;
    char label_asym_id[8];
    char comp_id[8];
    uint16_t chain_local_idx;
    uint16_t heavy_atom_count;
    uint8_t is_buffer_ion;   // 1 if in standard ~120 crystallization buffer/ion list
    uint8_t is_covalent;
    uint16_t flags;
    float aabb_min[3];
    float aabb_max[3];
};
static_assert(sizeof(HetAtmSummary) == 56, "HetAtmSummary must be 56 bytes");

// Exact float64 SE(3) affine operator (pre-composed if Cartesian product in mmCIF)
struct alignas(8) SymOp {
    char oper_id[16];    // e.g. "1" or "X0*15"
    double R[9];         // row-major 3x3 rotation matrix
    double t[3];         // translation vector (Angstroms)
    uint8_t is_identity;
    uint8_t is_orthogonal; // ||R^T R - I||_inf < 1e-5
    uint8_t det_sign;      // 1 if det > 0, 0 if reflection
    uint8_t pad[5];
};
static_assert(sizeof(SymOp) == 120, "SymOp must be 120 bytes");

// Biological assembly specification
struct alignas(8) AsmSpec {
    uint32_t entry_idx;
    char asm_id[8];          // "1", "2", ...
    uint32_t instance_offset; // offset into global AsmInstance[]
    uint32_t instance_count;  // number of (chain, oper) pairs
    uint32_t oligomeric_count;
    uint32_t total_asm_atoms; // exact materialized atom count (model 1 or all models)
    uint32_t total_asm_res;   // total polymer residues in assembly
    uint8_t is_primary;       // 1 if assembly "1" (or first assembly)
    uint8_t model_policy;     // 0=model1_only (wwPDB standard for asm), 1=all_models
    uint16_t flags;
    uint32_t reserved;
};
static_assert(sizeof(AsmSpec) == 40, "AsmSpec must be 40 bytes");

// Single (chain, sym_op) instance inside a biological assembly
struct alignas(8) AsmInstance {
    uint16_t chain_local_idx;
    uint16_t oper_local_idx; // index relative to entry's sym_op_offset
    uint32_t copy_id;        // sequential copy number for chain renaming
};
static_assert(sizeof(AsmInstance) == 8, "AsmInstance must be 8 bytes");

// Cold _atom_site_anisotrop directory entry
struct alignas(8) AnisotropDir {
    uint32_t entry_idx;
    uint16_t container_id;
    uint16_t flags;
    uint64_t offset;
    uint32_t compressed_len;
    uint32_t num_rows;
};
static_assert(sizeof(AnisotropDir) == 24, "AnisotropDir must be 24 bytes");

// Assembly exception patch entry (if wwPDB assembly deviates > 1e-4 A from rigid gemmi generation)
struct alignas(8) AssemblyExceptionDir {
    uint32_t entry_idx;
    char asm_id[8];
    uint16_t container_id;
    uint16_t patch_type; // 1=coord_delta_patch, 2=full_override
    uint64_t offset;
    uint32_t compressed_len;
    uint32_t max_dev_micro_a; // max deviation before patch in 1e-6 A
};
static_assert(sizeof(AssemblyExceptionDir) == 32, "AssemblyExceptionDir must be 32 bytes");

// ============================================================================
// CONTAINER & FRAME HEADERS (Tier-A Micro-Packed & Tier-B Spatial Tiles)
// ============================================================================

struct alignas(8) ContainerHeader {
    char magic[8];
    uint32_t version;
    uint32_t container_id;
    uint8_t container_kind; // 0=TIER_A, 1=TIER_B, 2=ANISOTROP, 3=ASM_PATCH
    uint8_t ablation_flags;
    uint16_t reserved16;
    uint32_t num_frames;
    uint64_t total_bytes;
    uint64_t reserved[4];
};
static_assert(sizeof(ContainerHeader) == 64, "ContainerHeader must be 64 bytes");

// Sub-stream locator inside a Tier-A frame or Tier-B tile
struct StreamSpan {
    uint32_t offset; // relative to start of frame (or tile)
    uint32_t length; // byte length
};
static_assert(sizeof(StreamSpan) == 8, "StreamSpan must be 8 bytes");

enum FrameStreamId : uint32_t {
    STREAM_LOCAL_DICT    = 0, // per-entry compact string dictionary (comp_id, atom_id, element, asym_id, alt_id, ins_code)
    STREAM_CHAIN_TABLE   = 1,
    STREAM_RESIDUE_TABLE = 2,
    STREAM_TIER0_CA_P    = 3, // Anchor coords (CA/P/C4') + compact atom descriptors
    STREAM_TIER1_NCO     = 4, // Backbone star-delta coords + descriptors
    // ---- tier01_prefix_len ends right here! Single partial pread fetches 0..4! ----
    STREAM_TIER2_SC      = 5, // Sidechain star-delta coords + descriptors
    STREAM_HETATM        = 6, // Non-water HETATM coords + descriptors
    STREAM_WATER         = 7, // Water coords + descriptors
    STREAM_BFACTOR_OCC   = 8, // Adaptive-exponent delta B-factor + RLE occupancy (all tiers in canonical order)
    STREAM_AUX_COLS      = 9, // Sparse alt_id, ins_code, formal_charge, auth_asym/seq/comp/atom, orig_row_idx, atom_site_id, model_num
    NUM_FRAME_STREAMS    = 10,
};

// Tier-A Micro-Packed Frame Header (also reused per spatial tile in Tier-B!)
struct alignas(8) FrameHeader {
    uint32_t entry_idx;
    uint32_t tile_idx;        // 0 for Tier-A, 0..num_tiles-1 for Tier-B
    uint32_t total_frame_bytes;
    uint32_t tier01_prefix_bytes;
    uint32_t num_models;
    uint32_t num_chains;
    uint32_t num_residues;
    uint32_t num_atoms_total;
    uint32_t count_tier0;
    uint32_t count_tier1;
    uint32_t count_tier2;
    uint32_t count_hetatm;
    uint32_t count_water;
    uint8_t codec_mode;       // 0=CA_STARDELTA_SIMD, 1=RAW_F64_ZSTD (ablation)
    uint8_t flags;
    uint16_t reserved16;
    StreamSpan streams[NUM_FRAME_STREAMS]; // 80 bytes
};
static_assert(sizeof(FrameHeader) == 136, "FrameHeader size check");

// Tier-B Entry Tile Directory Header (stored at entry's frame_offset in tier_b_*.mstr)
struct alignas(8) TierBHeader {
    uint32_t entry_idx;
    uint32_t num_tiles;
    uint32_t total_atoms;
    uint32_t total_residues;
    uint32_t local_dict_offset; // shared entry dictionary relative to frame_offset
    uint32_t local_dict_length;
    uint64_t reserved;
};
static_assert(sizeof(TierBHeader) == 32, "TierBHeader must be 32 bytes");

// Exact 64-byte Spatial Tile Descriptor for Tier-B mega-complexes
struct alignas(8) SpatialTileDir {
    uint64_t tile_file_offset;   // absolute offset in tier_b container (4KB aligned or contiguous)
    uint32_t tile_length;        // total tile byte length
    uint32_t tier01_prefix_len;  // partial-pread prefix inside tile
    uint32_t num_atoms;
    uint32_t num_residues;
    uint64_t chain_bitmap;       // bit (chain_local_idx % 64) set for every chain present in tile
    uint64_t comp_bloom64;       // 64-bit 2-hash Bloom filter of comp_id strings in tile
    float aabb_min[3];           // exact 3D tile AABB min
    float aabb_max[3];           // exact 3D tile AABB max
};
static_assert(sizeof(SpatialTileDir) == 64, "SpatialTileDir must be 64 bytes");

// Compact per-residue descriptor stored in STREAM_RESIDUE_TABLE (24 bytes)
struct alignas(4) ResidueRecord {
    uint16_t chain_local_idx;
    uint16_t comp_dict_id;    // index into frame's LocalDict comp_id table
    int32_t label_seq_id;     // kNullDateDays if '.' / HETATM
    int32_t auth_seq_id;
    uint16_t model_num;
    uint8_t is_hetatm;        // 0=ATOM, 1=HETATM, 2=WATER
    uint8_t has_anchor;       // 1 if anchor_tier0_idx is a valid Tier-0 atom in this residue
    uint32_t anchor_tier0_idx; // index into Tier-0 array (or kNullUint32)
    uint16_t n_tier1;         // number of Tier-1 atoms in this residue
    uint16_t n_tier2;         // number of Tier-2 atoms in this residue
};
static_assert(sizeof(ResidueRecord) == 24, "ResidueRecord must be 24 bytes");

// Helpers
inline uint64_t align_up(uint64_t v, uint64_t align) {
    return (v + align - 1ULL) & ~(align - 1ULL);
}

inline uint64_t fnv1a_64(const char* s, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint8_t>(s[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

inline uint64_t bloom64_mask(const char* s, size_t n) {
    uint64_t h1 = fnv1a_64(s, n);
    uint64_t h2 = (h1 >> 32) ^ (h1 * 0x9e3779b97f4a7c15ULL);
    return (1ULL << (h1 & 63u)) | (1ULL << (h2 & 63u));
}

inline uint32_t pdb_id_hash(const char* pdb_id) {
    uint32_t h = 2166136261u;
    for (int i = 0; i < 8 && pdb_id[i] != '\0'; ++i) {
        char c = pdb_id[i];
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        h ^= static_cast<uint8_t>(c);
        h *= 16777619u;
    }
    return h;
}

inline std::string normalize_pdb_id(const std::string& s) {
    std::string out = s;
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

inline TierFlag entry_tier(const EntryDir& e) {
    return static_cast<TierFlag>(e.tier_flag & 0x0Fu);
}

inline uint8_t entry_max_decimals(const EntryDir& e) {
    return static_cast<uint8_t>((e.tier_flag >> 4) & 0x0Fu);
}

inline uint8_t pack_tier_and_decimals(TierFlag tf, uint8_t max_dec) {
    return static_cast<uint8_t>((static_cast<uint8_t>(tf) & 0x0Fu) | ((std::min<uint8_t>(max_dec, 15u) & 0x0Fu) << 4));
}

} // namespace molstore
