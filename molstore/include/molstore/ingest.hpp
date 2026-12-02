#pragma once

#include "molstore/codec_stardelta.hpp"
#include "molstore/engine.hpp"
#include "molstore/format.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace molstore {

struct IngestJob {
    std::string pdb_id;
    std::string asym_cif_path;
    uint64_t file_bytes = 0;
    std::string primary_asm_cif_path; // optional: for assembly parity verification
    bool has_manifest_modality = false;
    uint8_t manifest_modality_mask = 0;
    uint8_t manifest_has_protein = 0;
    uint8_t manifest_has_ligand = 0;
    uint8_t manifest_has_nucleic = 0;
};

struct IngestOptions {
    std::string output_dir;
    int num_threads = 64;
    AblationConfig ablation;
    bool verify_assemblies = false;     // compare virtual asm1 against primary_asm_cif_path
    double asm_parity_tol_angstrom = 1e-4;
    bool sort_lpt_descending = true;    // LPT scheduling eliminates 24.5s head-of-line skew stalls
    uint32_t tier_b_threshold = kTierBAtomThreshold;
    uint32_t tile_target_atoms = kTileTargetAtoms;
};

struct IngestMetrics {
    uint64_t entries_ingested = 0;
    uint64_t entries_failed = 0;
    uint64_t entries_tier_a = 0;
    uint64_t entries_tier_b = 0;
    uint64_t entries_with_anisotrop = 0;
    uint64_t entries_high_prec_5_6dec = 0;
    uint64_t entries_multimodel = 0;
    uint64_t total_atoms = 0;
    uint64_t total_tier0_atoms = 0;
    uint64_t total_tier1_atoms = 0;
    uint64_t total_tier2_atoms = 0;
    uint64_t total_hetatm_atoms = 0;
    uint64_t total_water_atoms = 0;
    uint64_t total_anisotrop_rows = 0;
    uint64_t total_coord_exceptions = 0;

    uint64_t input_asym_bytes = 0;
    uint64_t output_total_bytes = 0;
    uint64_t output_catalog_bytes = 0;
    uint64_t output_tier_a_bytes = 0;
    uint64_t output_tier_b_bytes = 0;
    uint64_t output_anisotrop_bytes = 0;

    double wall_seconds = 0.0;
    double cpu_core_hours = 0.0;
    double peak_rss_mb = 0.0;
    double throughput_mb_s = 0.0;
    double compression_ratio_vs_asym = 0.0;

    // Virtual assembly parity metrics (when verify_assemblies == true)
    uint64_t asm_verified_count = 0;
    uint64_t asm_exact_match_count = 0;
    uint64_t asm_exception_patch_count = 0;
    double asm_max_dev_before_patch = 0.0;
    double asm_max_dev_after_patch = 0.0;

    std::string to_json() const;
};

// Parse a single mmCIF file via gemmi::cif::read_file directly into in-memory structures (exposed for unit tests!)
struct ParsedEntryRaw {
    std::string pdb_id;
    uint8_t method_enum = 0;
    uint32_t resolution_milli = kNullUint32;
    int32_t release_date_days = kNullDateDays;
    uint16_t num_models = 1;
    uint8_t modality_mask = 0;
    uint8_t flags = 0;
    uint8_t max_coord_decimals = 3;

    // Raw _atom_site columns in exact original row order
    std::vector<double> x, y, z, b_factor, occupancy;
    std::vector<uint32_t> atom_site_id;
    std::vector<uint16_t> model_num;
    std::vector<int32_t> label_seq_id, auth_seq_id;
    std::vector<std::string> formal_charge_str;
    std::vector<uint8_t> group_pdb; // 0=ATOM, 1=HETATM
    std::vector<std::string> label_asym_id, auth_asym_id;
    std::vector<std::string> label_comp_id, auth_comp_id;
    std::vector<std::string> label_atom_id, auth_atom_id;
    std::vector<std::string> type_symbol, label_alt_id, ins_code, entity_id_str;

    // Metadata categories
    std::vector<ChainMeta> chains;
    std::vector<EntityMeta> entities;
    std::vector<std::string> entity_seqs;
    std::vector<std::string> entity_descs;
    std::vector<ModResMeta> modres;
    std::vector<HetAtmSummary> hetatm_summaries;

    // Symmetry & Biological Assemblies
    std::vector<SymOp> sym_ops;
    std::vector<AsmSpec> asm_specs;
    std::vector<AsmInstance> asm_instances;

    // Cold _atom_site_anisotrop
    DecodedAnisotrop anisotrop;
};

// Parse a single mmCIF file using in-process C++ gemmi
bool parse_mmcif_gemmi(const std::string& path, const std::string& pdb_id, ParsedEntryRaw& out);

// Encode a ParsedEntryRaw into a Tier-A frame buffer (exposed for unit tests & benchmark ingest)
void encode_tier_a_frame(const ParsedEntryRaw& raw, uint32_t entry_idx,
                         const AblationConfig& ablation,
                         std::vector<uint8_t>& frame_buf,
                         uint32_t& out_tier01_prefix_len,
                         EntryDir& dir_counts_out,
                         CodecEncodeStats& stats_out);

// Run full multi-threaded LPT ingestion over a job list
IngestMetrics run_lpt_ingest(const std::vector<IngestJob>& jobs, const IngestOptions& opts);

// Load job list from a simple TSV manifest: pdb_id \t asym_path \t bytes [\t asm1_path]
std::vector<IngestJob> load_jobs_from_tsv(const std::string& tsv_path);

} // namespace molstore
