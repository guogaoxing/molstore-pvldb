// Native Multi-Threaded C++20 OpenMP Gemmi Runner for PDBBench (`raw_mmcif`).
// Eliminates Python GIL and ProcessPoolExecutor spawn overhead so raw mmCIF runs
// at true C++ multi-core throughput (zero strawman!). Reports any parse failures loudly.
//
// Build on zp-nc01:
//   g++ -O3 -march=native -std=c++20 -fopenmp \
//       -I/n1_ssd3/users/gaoxing.guo/pdb_pvldb/env/include \
//       gemmi_bench.cpp /n1_ssd3/users/gaoxing.guo/pdb_pvldb/env/lib/libgemmi_cpp.a \
//       -lz -o gemmi_bench

#include <gemmi/cif.hpp>
#include <gemmi/numb.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <omp.h>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace cif = gemmi::cif;

static uint64_t read_proc_self_io_read_bytes() {
    std::ifstream in("/proc/self/io");
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("read_bytes:", 0) == 0) {
            return std::stoull(line.substr(11));
        }
    }
    return 0;
}

static cif::Document read_cif_strict(const std::string& path) {
    return cif::read_file(path);
}

static std::string clean_str(const std::string& raw) {
    std::string s = cif::as_string(raw);
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r\n");
    s = s.substr(a, b - a + 1);
    if (s == "." || s == "?") return "";
    return s;
}

static std::string normalize_method_upper(const std::string& raw_upper) {
    if (raw_upper.find("X-RAY") != std::string::npos) return "X-RAY";
    if (raw_upper.find("ELECTRON MICROSCOPY") != std::string::npos) return "EM";
    if (raw_upper.find("NMR") != std::string::npos) return "NMR";
    if (raw_upper.find("ELECTRON CRYSTALLOGRAPHY") != std::string::npos) return "ELECTRON_CRYST";
    if (raw_upper.find("NEUTRON") != std::string::npos) return "NEUTRON";
    return "OTHER";
}

static bool is_date_yyyy_mm_dd(const std::string& s) {
    if (s.size() < 10) return false;
    for (int i : {0, 1, 2, 3, 5, 6, 8, 9}) {
        if (s[i] < '0' || s[i] > '9') return false;
    }
    return s[4] == '-' && s[7] == '-';
}

struct TaskItem {
    std::string pdb_id;
    std::string path;
};

int main(int argc, char** argv) {
    std::string query_id, mode = "raw_mmcif", list_path;
    int threads = 64;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--query" && i + 1 < argc) query_id = argv[++i];
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--list" && i + 1 < argc) list_path = argv[++i];
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
    }
    if (mode != "raw_mmcif") {
        std::cerr << "gemmi_bench supports --mode raw_mmcif only (got: " << mode << ")\n";
        return 2;
    }

    std::vector<TaskItem> items;
    {
        std::ifstream in(list_path);
        std::string line;
        while (std::getline(in, line)) {
            auto tab = line.find('\t');
            if (tab != std::string::npos) {
                items.push_back({line.substr(0, tab), line.substr(tab + 1)});
            }
        }
    }

    omp_set_num_threads(std::max(1, threads));
    uint64_t io_before = read_proc_self_io_read_bytes();
    std::atomic<uint64_t> parse_errors{0};

    if (query_id == "Q1") {
        std::vector<std::map<std::pair<int, std::string>, uint64_t>> tls(std::max(1, threads));
        #pragma omp parallel for schedule(dynamic, 1)
        for (size_t i = 0; i < items.size(); ++i) {
            int tid = omp_get_thread_num();
            try {
                cif::Document doc = read_cif_strict(items[i].path);
                cif::Block& blk = doc.sole_block();

                std::string raw_m;
                for (const auto& v : blk.find_values("_exptl.method")) {
                    std::string s = clean_str(v);
                    if (!s.empty()) {
                        for (char& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
                        if (!raw_m.empty()) raw_m += "; ";
                        raw_m += s;
                    }
                }
                std::string norm_m = normalize_method_upper(raw_m);
                if (norm_m != "X-RAY" && norm_m != "EM") continue;

                double res = -1.0;
                const char* res_tags[] = {"_refine.ls_d_res_high", "_em_3d_reconstruction.resolution", "_reflns.d_resolution_high"};
                for (const char* tag : res_tags) {
                    double best = 1e30;
                    bool found = false;
                    for (const auto& v : blk.find_values(tag)) {
                        double f = cif::as_number(v);
                        if (std::isfinite(f) && f > 0.0) {
                            best = std::min(best, f);
                            found = true;
                        }
                    }
                    if (found) {
                        res = best;
                        break;
                    }
                }
                if (res <= 0.0 || res > 3.5) continue;

                std::string best_rev, best_dep;
                for (const auto& v : blk.find_values("_pdbx_audit_revision_history.revision_date")) {
                    std::string s = clean_str(v);
                    if (is_date_yyyy_mm_dd(s)) {
                        std::string d = s.substr(0, 10);
                        if (best_rev.empty() || d < best_rev) best_rev = d;
                    }
                }
                for (const auto& v : blk.find_values("_pdbx_database_status.recvd_initial_deposition_date")) {
                    std::string s = clean_str(v);
                    if (is_date_yyyy_mm_dd(s)) {
                        std::string d = s.substr(0, 10);
                        if (best_dep.empty() || d < best_dep) best_dep = d;
                    }
                }
                std::string rel = !best_rev.empty() ? best_rev : best_dep;
                if (rel.empty() || rel > "2024-12-31") continue;
                int yr = std::stoi(rel.substr(0, 4));
                tls[tid][{yr, norm_m}] += 1;
            } catch (const std::exception& e) {
                if (parse_errors.fetch_add(1) < 5) {
                    #pragma omp critical
                    std::cerr << "[gemmi_bench] parse error on " << items[i].path << ": " << e.what() << "\n";
                }
            }
        }
        if (parse_errors.load() > 0) {
            std::cerr << "[gemmi_bench] ABORT: " << parse_errors.load() << " parse errors in Q1 (" << mode << ")\n";
            return 3;
        }
        std::map<std::pair<int, std::string>, uint64_t> merged;
        for (const auto& m : tls) {
            for (const auto& kv : m) merged[kv.first] += kv.second;
        }
        uint64_t io_after = read_proc_self_io_read_bytes();
        std::cout << "{\"proc_read_bytes\":" << (io_after >= io_before ? io_after - io_before : 0)
                  << ",\"rows\":[";
        bool first = true;
        for (const auto& kv : merged) {
            if (!first) std::cout << ",";
            first = false;
            std::cout << "[" << kv.first.first << ",\"" << kv.first.second << "\"," << kv.second << "]";
        }
        std::cout << "]}\n";
        return 0;
    }

    if (query_id == "Q4a" || query_id == "Q4b") {
        bool bb_only = (query_id == "Q4b");
        struct Q4Row {
            std::string pid;
            uint64_t cnt = 0;
            double sx = 0, sy = 0, sz = 0, sb = 0;
        };
        std::vector<Q4Row> out(items.size());

        #pragma omp parallel for schedule(dynamic, 1)
        for (size_t i = 0; i < items.size(); ++i) {
            out[i].pid = items[i].pdb_id;
            try {
                cif::Document doc = read_cif_strict(items[i].path);
                cif::Block& blk = doc.sole_block();
                auto xs = blk.find_values("_atom_site.Cartn_x");
                auto ys = blk.find_values("_atom_site.Cartn_y");
                auto zs = blk.find_values("_atom_site.Cartn_z");
                size_t n = xs.length();
                if (!bb_only) {
                    // Touch all standard columns consistently with full lossless Q4a fetch
                    auto bs = blk.find_values("_atom_site.B_iso_or_equiv");
                    auto occ = blk.find_values("_atom_site.occupancy");
                    volatile double occ_sink = 0.0;
                    double sx = 0, sy = 0, sz = 0, sb = 0;
                    for (size_t k = 0; k < n; ++k) {
                        sx += cif::as_number(xs[k], 0.0);
                        sy += cif::as_number(ys[k], 0.0);
                        sz += cif::as_number(zs[k], 0.0);
                        if (bs) sb += cif::as_number(bs[k], 0.0);
                        if (occ) occ_sink += cif::as_number(occ[k], 0.0);
                    }
                    (void)occ_sink;
                    out[i].cnt = n;
                    out[i].sx = sx; out[i].sy = sy; out[i].sz = sz; out[i].sb = sb;
                } else {
                    auto gs = blk.find_values("_atom_site.group_PDB");
                    auto as = blk.find_values("_atom_site.label_atom_id");
                    auto ms = blk.find_values("_atom_site.pdbx_PDB_model_num");
                    uint64_t cnt = 0;
                    double sx = 0, sy = 0, sz = 0;
                    for (size_t k = 0; k < n; ++k) {
                        if (ms && cif::as_int(ms[k], 1) != 1) continue;
                        if (gs && clean_str(gs[k]) != "ATOM") continue;
                        std::string an = as ? clean_str(as[k]) : "";
                        if (an == "N" || an == "CA" || an == "C" || an == "O") {
                            ++cnt;
                            sx += cif::as_number(xs[k], 0.0);
                            sy += cif::as_number(ys[k], 0.0);
                            sz += cif::as_number(zs[k], 0.0);
                        }
                    }
                    out[i].cnt = cnt;
                    out[i].sx = sx; out[i].sy = sy; out[i].sz = sz;
                }
            } catch (const std::exception& e) {
                if (parse_errors.fetch_add(1) < 5) {
                    #pragma omp critical
                    std::cerr << "[gemmi_bench] parse error on " << items[i].path << ": " << e.what() << "\n";
                }
            }
        }
        if (parse_errors.load() > 0) {
            std::cerr << "[gemmi_bench] ABORT: " << parse_errors.load() << " parse errors in " << query_id << " (" << mode << ")\n";
            return 3;
        }
        std::sort(out.begin(), out.end(), [](const Q4Row& a, const Q4Row& b) { return a.pid < b.pid; });
        uint64_t io_after = read_proc_self_io_read_bytes();
        std::cout << std::fixed << std::setprecision(4);
        std::cout << "{\"proc_read_bytes\":" << (io_after >= io_before ? io_after - io_before : 0)
                  << ",\"rows\":[";
        bool first = true;
        for (size_t i = 0; i < out.size(); ++i) {
            if (bb_only && out[i].cnt == 0) continue;
            if (!first) std::cout << ",";
            first = false;
            if (bb_only) {
                std::cout << "[\"" << out[i].pid << "\"," << out[i].cnt << ","
                          << out[i].sx << "," << out[i].sy << "," << out[i].sz << "]";
            } else {
                std::cout << "[\"" << out[i].pid << "\"," << out[i].cnt << ","
                          << out[i].sx << "," << out[i].sy << "," << out[i].sz << "," << out[i].sb << "]";
            }
        }
        std::cout << "]}\n";
        return 0;
    }

    std::cerr << "Unsupported query for C++ gemmi_bench: " << query_id << "\n";
    return 2;
}
