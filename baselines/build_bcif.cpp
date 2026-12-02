// Baseline #3: Official C++ gemmi BinaryCIF (.bcif) builder + exact precision-loss audit.
// Links against libgemmi_cpp.a + gemmi v0.7.5 C++ headers (zero fork/exec overhead).
// LPT-scheduled across worker threads. Audits exact coordinate & B-factor precision drift
// on all flagged high-precision (5-6 decimal) entries vs lossless IEEE-754 double mmCIF.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <string>
#include <sys/resource.h>
#include <thread>
#include <vector>

#include <gemmi/cif.hpp>
#include <gemmi/bcif.hpp>
#include <gemmi/to_bcif.hpp>
#include <gemmi/numb.hpp>

namespace fs = std::filesystem;

struct Job {
    std::string pdb_id;
    std::string rel_path;
    std::string in_path;
    std::string out_path;
    uint64_t raw_bytes = 0;
    bool audit_prec = false;
};

struct AuditStats {
    uint64_t audited_entries = 0;
    uint64_t lossy_entries = 0;
    uint64_t total_coords_checked = 0;
    uint64_t lossy_coords = 0;
    uint64_t lossy_bfactors = 0;
    double max_coord_abs_err = 0.0;
    double sum_sq_coord_err = 0.0;
    double max_bfac_abs_err = 0.0;
    std::string worst_pdb_id;
};

static double get_peak_rss_mb() {
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    return static_cast<double>(ru.ru_maxrss) / 1024.0;
}

static double get_cpu_seconds() {
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    return (ru.ru_utime.tv_sec + ru.ru_utime.tv_usec * 1e-6) +
           (ru.ru_stime.tv_sec + ru.ru_stime.tv_usec * 1e-6);
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: build_bcif <job_list_tsv> <out_root> <num_threads> [audit_json]\n";
        return 1;
    }
    std::string list_tsv = argv[1];
    std::string out_root = argv[2];
    int n_threads = std::max(1, std::atoi(argv[3]));
    std::string audit_json = (argc >= 5) ? argv[4] : "";

    auto t0 = std::chrono::steady_clock::now();

    std::vector<Job> jobs;
    jobs.reserve(300000);
    {
        std::ifstream ifs(list_tsv);
        std::string line;
        while (std::getline(ifs, line)) {
            if (line.empty()) continue;
            // pdb_id \t rel_path \t in_path \t raw_bytes \t audit_prec
            size_t p1 = line.find('\t');
            size_t p2 = line.find('\t', p1 + 1);
            size_t p3 = line.find('\t', p2 + 1);
            size_t p4 = line.find('\t', p3 + 1);
            if (p4 == std::string::npos) continue;
            Job j;
            j.pdb_id = line.substr(0, p1);
            j.rel_path = line.substr(p1 + 1, p2 - p1 - 1);
            j.in_path = line.substr(p2 + 1, p3 - p2 - 1);
            j.raw_bytes = std::stoull(line.substr(p3 + 1, p4 - p3 - 1));
            j.audit_prec = (line.substr(p4 + 1) == "1");
            // Replace .cif with .bcif
            std::string rel_bcif = j.rel_path;
            if (rel_bcif.ends_with(".cif")) rel_bcif.replace(rel_bcif.size() - 4, 4, ".bcif");
            j.out_path = out_root + "/" + rel_bcif;
            jobs.push_back(std::move(j));
        }
    }

    // Pre-create bucket directories (avoids contention in threads)
    {
        std::vector<std::string> dirs;
        dirs.reserve(1500);
        for (const auto& j : jobs) {
            fs::path p(j.out_path);
            dirs.push_back(p.parent_path().string());
        }
        std::sort(dirs.begin(), dirs.end());
        dirs.erase(std::unique(dirs.begin(), dirs.end()), dirs.end());
        for (const auto& d : dirs) fs::create_directories(d);
    }

    // LPT order: descending raw_bytes
    std::sort(jobs.begin(), jobs.end(), [](const Job& a, const Job& b) {
        return a.raw_bytes > b.raw_bytes;
    });

    std::atomic<size_t> next_idx{0};
    std::atomic<size_t> done_cnt{0};
    std::atomic<size_t> err_cnt{0};
    std::atomic<uint64_t> total_raw{0};
    std::atomic<uint64_t> total_bcif{0};

    std::mutex audit_mtx;
    AuditStats global_audit;

    std::vector<std::thread> workers;
    workers.reserve(n_threads);
    for (int t = 0; t < n_threads; ++t) {
        workers.emplace_back([&]() {
            AuditStats la;
            while (true) {
                size_t k = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (k >= jobs.size()) break;
                const auto& j = jobs[k];
                try {
                    gemmi::cif::Document doc = gemmi::cif::read_file(j.in_path);
                    {
                        std::ofstream ofs(j.out_path, std::ios::binary | std::ios::trunc);
                        gemmi::cif::write_bcif_to_stream(ofs, doc);
                    }
                    uint64_t out_sz = fs::file_size(j.out_path);
                    total_raw.fetch_add(j.raw_bytes, std::memory_order_relaxed);
                    total_bcif.fetch_add(out_sz, std::memory_order_relaxed);

                    if (j.audit_prec && !doc.blocks.empty()) {
                        // Re-read .bcif and measure exact coordinate & B-factor precision loss
                        gemmi::cif::Document bdoc = gemmi::cif::read_bcif_file(j.out_path);
                        if (!bdoc.blocks.empty()) {
                            auto orig_tab = doc.blocks[0].find("_atom_site.",
                                {"Cartn_x", "Cartn_y", "Cartn_z", "B_iso_or_equiv"});
                            auto bcif_tab = bdoc.blocks[0].find("_atom_site.",
                                {"Cartn_x", "Cartn_y", "Cartn_z", "B_iso_or_equiv"});
                            size_t nr = std::min(orig_tab.length(), bcif_tab.length());
                            bool entry_lossy = false;
                            la.audited_entries++;
                            for (size_t r = 0; r < nr; ++r) {
                                for (int c = 0; c < 3; ++c) {
                                    double v0 = gemmi::cif::as_number(orig_tab[r][c]);
                                    double v1 = gemmi::cif::as_number(bcif_tab[r][c]);
                                    if (std::isfinite(v0) && std::isfinite(v1)) {
                                        la.total_coords_checked++;
                                        double err = std::abs(v0 - v1);
                                        if (err > 1e-12) {
                                            la.lossy_coords++;
                                            entry_lossy = true;
                                            la.sum_sq_coord_err += err * err;
                                            if (err > la.max_coord_abs_err) {
                                                la.max_coord_abs_err = err;
                                                la.worst_pdb_id = j.pdb_id;
                                            }
                                        }
                                    }
                                }
                                double b0 = gemmi::cif::as_number(orig_tab[r][3]);
                                double b1 = gemmi::cif::as_number(bcif_tab[r][3]);
                                if (std::isfinite(b0) && std::isfinite(b1)) {
                                    double berr = std::abs(b0 - b1);
                                    if (berr > 1e-12) {
                                        la.lossy_bfactors++;
                                        if (berr > la.max_bfac_abs_err) la.max_bfac_abs_err = berr;
                                    }
                                }
                            }
                            if (entry_lossy) la.lossy_entries++;
                        }
                    }
                } catch (const std::exception& e) {
                    err_cnt.fetch_add(1, std::memory_order_relaxed);
                    std::cerr << "[build_bcif] ERR " << j.pdb_id << ": " << e.what() << "\n";
                }

                size_t d = done_cnt.fetch_add(1, std::memory_order_relaxed) + 1;
                if (d % 25000 == 0 || d == jobs.size()) {
                    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    std::cerr << "[build_bcif] " << d << "/" << jobs.size() << " (" << el << "s)\n";
                }
            }

            std::lock_guard<std::mutex> lk(audit_mtx);
            global_audit.audited_entries += la.audited_entries;
            global_audit.lossy_entries += la.lossy_entries;
            global_audit.total_coords_checked += la.total_coords_checked;
            global_audit.lossy_coords += la.lossy_coords;
            global_audit.lossy_bfactors += la.lossy_bfactors;
            global_audit.sum_sq_coord_err += la.sum_sq_coord_err;
            if (la.max_coord_abs_err > global_audit.max_coord_abs_err) {
                global_audit.max_coord_abs_err = la.max_coord_abs_err;
                global_audit.worst_pdb_id = la.worst_pdb_id;
            }
            if (la.max_bfac_abs_err > global_audit.max_bfac_abs_err) {
                global_audit.max_bfac_abs_err = la.max_bfac_abs_err;
            }
        });
    }
    for (auto& th : workers) th.join();

    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double cpu_hrs = get_cpu_seconds() / 3600.0;
    double rss_mb = get_peak_rss_mb();
    double rmse = (global_audit.lossy_coords > 0)
        ? std::sqrt(global_audit.sum_sq_coord_err / global_audit.lossy_coords)
        : 0.0;

    if (!audit_json.empty()) {
        std::ofstream aofs(audit_json);
        aofs << "{\n"
             << "  \"audited_high_prec_entries\": " << global_audit.audited_entries << ",\n"
             << "  \"lossy_entries\": " << global_audit.lossy_entries << ",\n"
             << "  \"total_coords_checked\": " << global_audit.total_coords_checked << ",\n"
             << "  \"lossy_coords\": " << global_audit.lossy_coords << ",\n"
             << "  \"lossy_bfactors\": " << global_audit.lossy_bfactors << ",\n"
             << "  \"max_coord_abs_err_angstrom\": " << global_audit.max_coord_abs_err << ",\n"
             << "  \"rmse_on_lossy_coords_angstrom\": " << rmse << ",\n"
             << "  \"max_bfac_abs_err\": " << global_audit.max_bfac_abs_err << ",\n"
             << "  \"worst_pdb_id\": \"" << global_audit.worst_pdb_id << "\"\n"
             << "}\n";
    }

    std::cout << "{\"files\":" << (jobs.size() - err_cnt.load())
              << ",\"errors\":" << err_cnt.load()
              << ",\"raw_bytes\":" << total_raw.load()
              << ",\"bcif_bytes\":" << total_bcif.load()
              << ",\"ratio\":" << (total_bcif.load() ? (double)total_raw.load() / total_bcif.load() : 0.0)
              << ",\"wall_sec\":" << wall_s
              << ",\"cpu_core_hrs\":" << cpu_hrs
              << ",\"peak_rss_mb\":" << rss_mb
              << ",\"audited_high_prec_entries\":" << global_audit.audited_entries
              << ",\"lossy_entries\":" << global_audit.lossy_entries
              << ",\"max_coord_abs_err\":" << global_audit.max_coord_abs_err
              << "}\n";
    return 0;
}
