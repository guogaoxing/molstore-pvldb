#include "molstore/codec_stardelta.hpp"
#include "molstore/engine.hpp"
#include "molstore/ingest.hpp"
#include "molstore/spatial_index.hpp"

#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace molstore;

static void print_usage() {
    std::cerr << "MolStore C++20 Engine CLI (MSTR v1)\n"
              << "Usage:\n"
              << "  molstore_cli ingest <manifest.tsv> <output_dir> [--threads N] [--buffer-json path]\n"
              << "                      [--no-stardelta] [--no-two-tier] [--no-morton] [--no-lpt]\n"
              << "  molstore_cli bench-codec <db_dir> [--max-entries N] [--iters K] [--out file.json]\n"
              << "  molstore_cli info <db_dir>\n";
}

int main(int argc, char** argv) {
    if (argc < 2) { print_usage(); return 1; }
    std::string cmd = argv[1];

    try {
        if (cmd == "ingest") {
            if (argc < 4) { print_usage(); return 1; }
            std::string manifest_tsv = argv[2];
            IngestOptions opts;
            opts.output_dir = argv[3];
            opts.num_threads = 64;

            for (int i = 4; i < argc; ++i) {
                std::string a = argv[i];
                if (a == "--threads" && i + 1 < argc) opts.num_threads = std::stoi(argv[++i]);
                else if (a == "--buffer-json" && i + 1 < argc) load_buffer_ccds_from_json(argv[++i]);
                else if (a == "--no-stardelta") opts.ablation.enable_stardelta_tiering = false;
                else if (a == "--no-two-tier") opts.ablation.enable_two_tier_skew = false;
                else if (a == "--no-morton") opts.ablation.enable_morton_and_se3_pushdown = false;
                else if (a == "--no-lpt") opts.sort_lpt_descending = false;
                else if (a == "--tier-b-threshold" && i + 1 < argc) opts.tier_b_threshold = static_cast<uint32_t>(std::stoul(argv[++i]));
            }

            auto jobs = load_jobs_from_tsv(manifest_tsv);
            std::cout << "[molstore_cli] Loaded " << jobs.size() << " jobs from " << manifest_tsv
                      << " (threads=" << opts.num_threads << ", avx512=" << (cpu_has_avx512() ? "ON" : "OFF") << ")\n";
            auto metrics = run_lpt_ingest(jobs, opts);
            std::cout << metrics.to_json();
            return 0;
        }
        if (cmd == "bench-codec") {
            if (argc < 3) { print_usage(); return 1; }
            std::string db_dir = argv[2];
            uint32_t max_entries = 1000;
            int iters = 10;
            std::string out_json;
            for (int i = 3; i < argc; ++i) {
                std::string a = argv[i];
                if (a == "--max-entries" && i + 1 < argc) max_entries = static_cast<uint32_t>(std::stoul(argv[++i]));
                else if (a == "--iters" && i + 1 < argc) iters = std::stoi(argv[++i]);
                else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
            }

            MolStoreEngine eng;
            eng.open(db_dir);
            uint32_t n = std::min<uint32_t>(max_entries, eng.num_entries());

            std::vector<double> ax, ay, az, sx, sy, sz;
            std::vector<uint32_t> parent_anc;
            for (uint32_t i = 0; i < n; ++i) {
                DecodedAtoms da;
                eng.read_entry(i, COL_TIER0_COORDS | COL_TIER1_COORDS | COL_TIER2_COORDS, da, true, false);
                uint32_t base_a = static_cast<uint32_t>(ax.size());
                // Map residue_local_idx -> anchor index in ax
                std::unordered_map<uint32_t, uint32_t> res_to_anc;
                for (uint32_t k = 0; k < da.count_tier0; ++k) {
                    res_to_anc.emplace(da.residue_local_idx[k], base_a + k);
                    ax.push_back(da.x[k]); ay.push_back(da.y[k]); az.push_back(da.z[k]);
                }
                for (uint32_t k = da.count_tier0; k < da.num_atoms; ++k) {
                    sx.push_back(da.x[k]); sy.push_back(da.y[k]); sz.push_back(da.z[k]);
                    auto it = res_to_anc.find(da.residue_local_idx[k]);
                    parent_anc.push_back(it != res_to_anc.end() ? it->second : kNullUint32);
                }
            }

            auto res = benchmark_coord_codecs(
                sx.data(), sy.data(), sz.data(), static_cast<uint32_t>(sx.size()),
                ax.data(), ay.data(), az.data(), parent_anc.data(), iters);

            std::ostringstream ss;
            ss << std::fixed << std::setprecision(4);
            ss << "{\n  \"entries_sampled\": " << n << ",\n"
               << "  \"atoms_benchmarked\": " << sx.size() << ",\n"
               << "  \"avx512_available\": " << (cpu_has_avx512() ? "true" : "false") << ",\n"
               << "  \"codecs\": [\n";
            for (size_t i = 0; i < res.size(); ++i) {
                const auto& r = res[i];
                ss << "    {\"codec\": \"" << r.codec_name << "\", "
                   << "\"raw_bytes\": " << r.raw_bytes << ", "
                   << "\"compressed_bytes\": " << r.compressed_bytes << ", "
                   << "\"ratio\": " << r.compression_ratio << ", "
                   << "\"bytes_per_atom\": " << r.bytes_per_atom << ", "
                   << "\"encode_gb_s\": " << r.encode_gb_s << ", "
                   << "\"decode_f64_gb_s\": " << r.decode_f64_gb_s << ", "
                   << "\"decode_f32_gb_s\": " << r.decode_f32_gb_s << ", "
                   << "\"max_abs_error\": " << std::scientific << r.max_abs_error << std::fixed << ", "
                   << "\"ulp_mismatches\": " << r.num_ulp_mismatches << ", "
                   << "\"gt_1e4_mismatches\": " << r.num_gt_1e4_mismatches << "}"
                   << (i + 1 < res.size() ? "," : "") << "\n";
            }
            ss << "  ]\n}\n";
            std::cout << ss.str();
            if (!out_json.empty()) {
                std::ofstream of(out_json);
                of << ss.str();
            }
            return 0;
        }
        if (cmd == "info") {
            if (argc < 3) { print_usage(); return 1; }
            MolStoreEngine eng;
            eng.open(argv[2]);
            const auto& h = eng.header();
            std::cout << "MolStore Catalog v" << h.version << " (" << argv[2] << ")\n"
                      << "  entries: " << h.num_entries << " | total_atoms: " << h.total_atoms_corpus << "\n"
                      << "  chains: " << h.num_chains << " | entities: " << h.num_entities
                      << " | modres: " << h.num_modres << " | hetatm_sum: " << h.num_hetatm_summary << "\n"
                      << "  sym_ops: " << h.num_sym_ops << " | asm_specs: " << h.num_asm_specs
                      << " | asm_instances: " << h.num_asm_instances << " | anisotrop_entries: " << h.num_anisotrop_dir << "\n"
                      << "  containers: tier_a=" << h.num_tier_a_containers
                      << " tier_b=" << h.num_tier_b_containers
                      << " anisotrop=" << h.num_anisotrop_containers << "\n";
            return 0;
        }
        print_usage();
        return 1;
    } catch (const std::exception& ex) {
        std::cerr << "[molstore_cli] ERROR: " << ex.what() << "\n";
        return 2;
    }
}
