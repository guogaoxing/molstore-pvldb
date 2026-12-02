// Baseline #2: zstd_sharded (256 MB Zstd-L3 sharded .cif frames + exact byte-offset index).
// Each mmCIF file is stored as an independent Zstd-L3 frame inside ~256 MB shard files so
// random entry lookups require only a single pread(offset, comp_bytes) + ZSTD_decompress().
// Uses LPT (largest-first) scheduling across worker threads.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <string>
#include <sys/resource.h>
#include <thread>
#include <vector>
#include <zstd.h>

namespace fs = std::filesystem;

struct FileItem {
    std::string pdb_id;
    std::string item_id;   // pdb_id for asym, pdb_id-assemblyK for assembly
    std::string full_path;
    uint64_t raw_bytes = 0;
};

struct IndexEntry {
    std::string pdb_id;
    std::string item_id;
    int32_t shard_id = 0;
    uint64_t byte_offset = 0;
    uint64_t comp_bytes = 0;
    uint64_t raw_bytes = 0;
};

static double get_peak_rss_mb() {
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    return static_cast<double>(ru.ru_maxrss) / 1024.0;
}

static double get_cpu_seconds() {
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    double u = ru.ru_utime.tv_sec + ru.ru_utime.tv_usec * 1e-6;
    double s = ru.ru_stime.tv_sec + ru.ru_stime.tv_usec * 1e-6;
    return u + s;
}

int main(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "Usage: build_zstd_sharded <file_list_tsv> <out_dir> <prefix> <num_threads> [zstd_level=3] [shard_mb=256]\n";
        return 1;
    }
    std::string list_tsv = argv[1];
    std::string out_dir = argv[2];
    std::string prefix = argv[3];
    int n_threads = std::max(1, std::atoi(argv[4]));
    int zstd_level = (argc >= 6) ? std::atoi(argv[5]) : 3;
    uint64_t target_shard_bytes = ((argc >= 7) ? std::stoull(argv[6]) : 256ULL) * 1024ULL * 1024ULL;

    fs::create_directories(out_dir);
    auto t0 = std::chrono::steady_clock::now();

    std::vector<FileItem> items;
    items.reserve(400000);
    {
        std::ifstream ifs(list_tsv);
        std::string line;
        while (std::getline(ifs, line)) {
            if (line.empty()) continue;
            size_t p1 = line.find('\t');
            size_t p2 = line.find('\t', p1 + 1);
            size_t p3 = line.find('\t', p2 + 1);
            if (p1 == std::string::npos || p2 == std::string::npos || p3 == std::string::npos) continue;
            FileItem it;
            it.pdb_id = line.substr(0, p1);
            it.item_id = line.substr(p1 + 1, p2 - p1 - 1);
            it.full_path = line.substr(p2 + 1, p3 - p2 - 1);
            it.raw_bytes = std::stoull(line.substr(p3 + 1));
            items.push_back(std::move(it));
        }
    }

    // LPT order: descending raw_bytes to eliminate head-of-line skew stalls
    std::sort(items.begin(), items.end(), [](const FileItem& a, const FileItem& b) {
        return a.raw_bytes > b.raw_bytes;
    });

    std::atomic<size_t> next_idx{0};
    std::atomic<int32_t> next_shard_id{0};
    std::atomic<uint64_t> total_raw{0};
    std::atomic<uint64_t> total_comp{0};
    std::atomic<size_t> done_cnt{0};

    std::mutex idx_mtx;
    std::vector<IndexEntry> all_indices;
    all_indices.reserve(items.size());

    auto make_shard_path = [&](int32_t sid) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%s_shard_%04d.zst", prefix.c_str(), sid);
        return out_dir + "/" + std::string(buf);
    };

    std::vector<std::thread> workers;
    workers.reserve(n_threads);
    for (int t = 0; t < n_threads; ++t) {
        workers.emplace_back([&]() {
            ZSTD_CCtx* cctx = ZSTD_createCCtx();
            std::vector<char> in_buf;
            std::vector<char> out_buf;
            in_buf.reserve(4 * 1024 * 1024);
            out_buf.reserve(4 * 1024 * 1024);

            std::vector<IndexEntry> local_idx;
            local_idx.reserve(items.size() / n_threads + 64);

            int32_t cur_shard = -1;
            std::ofstream ofs;
            uint64_t cur_offset = 0;

            auto open_new_shard = [&]() {
                if (ofs.is_open()) ofs.close();
                cur_shard = next_shard_id.fetch_add(1, std::memory_order_relaxed);
                cur_offset = 0;
                ofs.open(make_shard_path(cur_shard), std::ios::binary | std::ios::trunc);
            };

            while (true) {
                size_t k = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (k >= items.size()) break;
                const auto& it = items[k];

                std::ifstream ifs(it.full_path, std::ios::binary | std::ios::ate);
                if (!ifs) continue;
                std::streamsize sz = ifs.tellg();
                if (sz <= 0) continue;
                in_buf.resize(static_cast<size_t>(sz));
                ifs.seekg(0, std::ios::beg);
                if (!ifs.read(in_buf.data(), sz)) continue;

                size_t bound = ZSTD_compressBound(static_cast<size_t>(sz));
                if (out_buf.size() < bound) out_buf.resize(bound);

                size_t csz = ZSTD_compressCCtx(cctx, out_buf.data(), out_buf.size(),
                                               in_buf.data(), static_cast<size_t>(sz), zstd_level);
                if (ZSTD_isError(csz)) {
                    std::cerr << "ZSTD error on " << it.full_path << ": " << ZSTD_getErrorName(csz) << "\n";
                    continue;
                }

                if (!ofs.is_open() || (cur_offset > 0 && cur_offset + csz > target_shard_bytes)) {
                    open_new_shard();
                }

                uint64_t off = cur_offset;
                ofs.write(out_buf.data(), static_cast<std::streamsize>(csz));
                cur_offset += csz;

                local_idx.push_back({it.pdb_id, it.item_id, cur_shard, off, static_cast<uint64_t>(csz), static_cast<uint64_t>(sz)});
                total_raw.fetch_add(static_cast<uint64_t>(sz), std::memory_order_relaxed);
                total_comp.fetch_add(static_cast<uint64_t>(csz), std::memory_order_relaxed);

                size_t d = done_cnt.fetch_add(1, std::memory_order_relaxed) + 1;
                if (d % 50000 == 0 || d == items.size()) {
                    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    std::cerr << "[zstd_sharded:" << prefix << "] " << d << "/" << items.size()
                              << " (" << el << "s)\n";
                }
            }
            if (ofs.is_open()) ofs.close();
            ZSTD_freeCCtx(cctx);

            std::lock_guard<std::mutex> lk(idx_mtx);
            all_indices.insert(all_indices.end(),
                               std::make_move_iterator(local_idx.begin()),
                               std::make_move_iterator(local_idx.end()));
        });
    }
    for (auto& th : workers) th.join();

    // Sort index deterministically by (pdb_id, item_id)
    std::sort(all_indices.begin(), all_indices.end(), [](const IndexEntry& a, const IndexEntry& b) {
        if (a.pdb_id != b.pdb_id) return a.pdb_id < b.pdb_id;
        return a.item_id < b.item_id;
    });

    std::string idx_tsv = out_dir + "/" + prefix + "_index.tsv";
    {
        std::ofstream iofs(idx_tsv, std::ios::binary);
        iofs << "pdb_id\titem_id\tshard_id\tbyte_offset\tcomp_bytes\traw_bytes\n";
        for (const auto& e : all_indices) {
            iofs << e.pdb_id << '\t' << e.item_id << '\t' << e.shard_id << '\t'
                 << e.byte_offset << '\t' << e.comp_bytes << '\t' << e.raw_bytes << '\n';
        }
    }

    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double cpu_hrs = get_cpu_seconds() / 3600.0;
    double rss_mb = get_peak_rss_mb();

    std::cout << "{\"prefix\":\"" << prefix << "\""
              << ",\"files\":" << all_indices.size()
              << ",\"shards\":" << next_shard_id.load()
              << ",\"raw_bytes\":" << total_raw.load()
              << ",\"comp_bytes\":" << total_comp.load()
              << ",\"ratio\":" << (total_comp.load() ? (double)total_raw.load() / total_comp.load() : 0.0)
              << ",\"wall_sec\":" << wall_s
              << ",\"cpu_core_hrs\":" << cpu_hrs
              << ",\"peak_rss_mb\":" << rss_mb
              << "}\n";
    return 0;
}
