#include "molstore/engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#if defined(__linux__) || defined(__APPLE__)
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace molstore {

namespace {

inline uint64_t now_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
}

template <typename T>
inline void append_pod(std::vector<uint8_t>& out, const T& v) {
    const auto* b = reinterpret_cast<const uint8_t*>(&v);
    out.insert(out.end(), b, b + sizeof(T));
}

template <typename T>
inline T read_pod(const uint8_t*& p, const uint8_t* end) {
    if (static_cast<size_t>(end - p) < sizeof(T)) {
        throw std::runtime_error("MolStore stream: unexpected EOF");
    }
    T v;
    std::memcpy(&v, p, sizeof(T));
    p += sizeof(T);
    return v;
}

void serialize_str_vec(const std::vector<std::string>& v, std::vector<uint8_t>& out) {
    append_pod<uint32_t>(out, static_cast<uint32_t>(v.size()));
    for (const auto& s : v) {
        uint16_t len = static_cast<uint16_t>(std::min<size_t>(s.size(), 65535u));
        append_pod<uint16_t>(out, len);
        out.insert(out.end(), s.begin(), s.begin() + len);
    }
}

void deserialize_str_vec(const uint8_t*& p, const uint8_t* end, std::vector<std::string>& out) {
    uint32_t n = read_pod<uint32_t>(p, end);
    out.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
        uint16_t len = read_pod<uint16_t>(p, end);
        if (static_cast<size_t>(end - p) < len) throw std::runtime_error("LocalDict truncated");
        out[i].assign(reinterpret_cast<const char*>(p), len);
        p += len;
    }
}

// Convert days since 1970-01-01 to calendar year (Howard Hinnant's civil-from-days algorithm)
inline int32_t days_to_year(int32_t z) {
    if (z == kNullDateDays) return 0;
    int64_t zz = static_cast<int64_t>(z) + 719468LL;
    int64_t era = (zz >= 0 ? zz : zz - 146096LL) / 146097LL;
    uint64_t doe = static_cast<uint64_t>(zz - era * 146097LL);
    uint64_t yoe = (doe - doe / 1460ULL + doe / 36524ULL - doe / 146096ULL) / 365ULL;
    int64_t y = static_cast<int64_t>(yoe) + era * 400LL;
    uint64_t doy = doe - (365ULL * yoe + yoe / 4ULL - yoe / 100ULL);
    uint64_t mp = (5ULL * doy + 2ULL) / 153ULL;
    uint64_t m = mp < 10ULL ? mp + 3ULL : mp - 9ULL;
    return static_cast<int32_t>(y + (m <= 2ULL ? 1LL : 0LL));
}

inline int8_t aa_char_to_idx(char c) {
    static const char* kAA = "ACDEFGHIKLMNPQRSTVWY";
    const char* p = std::strchr(kAA, c);
    return p ? static_cast<int8_t>(p - kAA) : static_cast<int8_t>(20);
}

// Decode a chunked length-prefixed sub-buffer
inline std::pair<const uint8_t*, size_t> read_subbuf(const uint8_t*& p, const uint8_t* end) {
    uint32_t len = read_pod<uint32_t>(p, end);
    if (static_cast<size_t>(end - p) < len) throw std::runtime_error("subbuf truncated");
    const uint8_t* start = p;
    p += len;
    return {start, static_cast<size_t>(len)};
}

} // namespace

// ============================================================================
// LocalDict serialization
// ============================================================================
void LocalDict::serialize(std::vector<uint8_t>& out) const {
    serialize_str_vec(comp_ids, out);
    serialize_str_vec(atom_ids, out);
    serialize_str_vec(elements, out);
    serialize_str_vec(label_asyms, out);
    serialize_str_vec(auth_asyms, out);
    serialize_str_vec(alt_ids, out);
    serialize_str_vec(ins_codes, out);
    serialize_str_vec(entity_ids, out);
    serialize_str_vec(charge_strs, out);
}

void LocalDict::deserialize(const uint8_t* data, size_t len) {
    const uint8_t* p = data;
    const uint8_t* end = data + len;
    deserialize_str_vec(p, end, comp_ids);
    deserialize_str_vec(p, end, atom_ids);
    deserialize_str_vec(p, end, elements);
    deserialize_str_vec(p, end, label_asyms);
    deserialize_str_vec(p, end, auth_asyms);
    deserialize_str_vec(p, end, alt_ids);
    deserialize_str_vec(p, end, ins_codes);
    deserialize_str_vec(p, end, entity_ids);
    if (p < end) deserialize_str_vec(p, end, charge_strs);
    else charge_strs = {""};
}

// ============================================================================
// DecodedAtoms: Restore Original Row Order (0-ULP Exact Round-Trip)
// ============================================================================
void DecodedAtoms::restore_original_row_order() {
    if (orig_row_idx.size() != num_atoms || num_atoms <= 1) return;
    std::vector<uint32_t> perm(num_atoms);
    std::iota(perm.begin(), perm.end(), 0u);
    std::sort(perm.begin(), perm.end(), [&](uint32_t a, uint32_t b) {
        return orig_row_idx[a] < orig_row_idx[b];
    });

    auto apply_perm = [&]<typename T>(std::vector<T>& v) {
        if (v.size() != num_atoms) return;
        std::vector<T> tmp(num_atoms);
        for (uint32_t i = 0; i < num_atoms; ++i) tmp[i] = v[perm[i]];
        v.swap(tmp);
    };

    apply_perm(x); apply_perm(y); apply_perm(z);
    apply_perm(xf); apply_perm(yf); apply_perm(zf);
    apply_perm(tier);
    apply_perm(group_pdb);
    apply_perm(is_primary_alt);
    apply_perm(model_num);
    apply_perm(chain_local_idx);
    apply_perm(auth_asym_dict_id);
    apply_perm(residue_local_idx);
    apply_perm(label_seq_id);
    apply_perm(auth_seq_id);
    apply_perm(comp_dict_id);
    apply_perm(atom_dict_id);
    apply_perm(elem_dict_id);
    apply_perm(entity_dict_id);
    apply_perm(b_factor);
    apply_perm(occupancy);
    apply_perm(orig_row_idx);
    apply_perm(atom_site_id);
    apply_perm(alt_dict_id);
    apply_perm(ins_dict_id);
    apply_perm(charge_dict_id);
    apply_perm(formal_charge);
    apply_perm(asm_copy_id);
    apply_perm(asm_inst_idx);

    // Remap sparse override indices using inverse permutation
    if (!auth_comp_overrides.empty() || !auth_atom_overrides.empty()) {
        std::vector<uint32_t> inv_perm(num_atoms);
        for (uint32_t i = 0; i < num_atoms; ++i) inv_perm[perm[i]] = i;
        for (auto& kv : auth_comp_overrides) {
            if (kv.first < num_atoms) kv.first = inv_perm[kv.first];
        }
        for (auto& kv : auth_atom_overrides) {
            if (kv.first < num_atoms) kv.first = inv_perm[kv.first];
        }
    }
}

// ============================================================================
// MolStoreEngine Lifecycle & I/O
// ============================================================================
MolStoreEngine::~MolStoreEngine() {
    close();
}

void MolStoreEngine::open(const std::string& db_dir) {
    close();
    db_dir_ = db_dir;
    std::filesystem::path dir(db_dir);
    std::filesystem::path cat_path = dir / "catalog.mstr";

#if defined(__linux__) || defined(__APPLE__)
    catalog_fd_ = ::open(cat_path.c_str(), O_RDONLY);
    if (catalog_fd_ < 0) {
        throw std::runtime_error("MolStoreEngine::open failed to open " + cat_path.string());
    }
    struct stat st{};
    if (::fstat(catalog_fd_, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(CatalogHeader))) {
        close();
        throw std::runtime_error("MolStoreEngine::open invalid catalog file: " + cat_path.string());
    }
    catalog_size_ = static_cast<size_t>(st.st_size);
    catalog_mmap_ = ::mmap(nullptr, catalog_size_, PROT_READ, MAP_PRIVATE, catalog_fd_, 0);
    if (catalog_mmap_ == MAP_FAILED) {
        catalog_mmap_ = nullptr;
        close();
        throw std::runtime_error("MolStoreEngine::open mmap failed for " + cat_path.string());
    }

    const auto* base = reinterpret_cast<const uint8_t*>(catalog_mmap_);
    cat_header_ = reinterpret_cast<const CatalogHeader*>(base);
    if (std::memcmp(cat_header_->magic, kCatalogMagic, 8) != 0 || cat_header_->version != kFormatVersion) {
        close();
        throw std::runtime_error("MolStoreEngine::open bad catalog magic/version");
    }

    ablation_ = AblationConfig::from_flags(cat_header_->ablation_flags);
    entry_dir_     = reinterpret_cast<const EntryDir*>(base + cat_header_->off_entry_dir);
    hash_table_    = reinterpret_cast<const uint32_t*>(base + cat_header_->off_hash_table);
    chains_        = reinterpret_cast<const ChainMeta*>(base + cat_header_->off_chains);
    entities_      = reinterpret_cast<const EntityMeta*>(base + cat_header_->off_entities);
    modres_        = reinterpret_cast<const ModResMeta*>(base + cat_header_->off_modres);
    hetatm_sum_    = reinterpret_cast<const HetAtmSummary*>(base + cat_header_->off_hetatm_summary);
    sym_ops_       = reinterpret_cast<const SymOp*>(base + cat_header_->off_sym_ops);
    asm_specs_     = reinterpret_cast<const AsmSpec*>(base + cat_header_->off_asm_specs);
    asm_instances_ = reinterpret_cast<const AsmInstance*>(base + cat_header_->off_asm_instances);
    aniso_dir_     = reinterpret_cast<const AnisotropDir*>(base + cat_header_->off_anisotrop_dir);
    asm_exc_dir_   = reinterpret_cast<const AssemblyExceptionDir*>(base + cat_header_->off_asm_exceptions);
    string_pool_   = reinterpret_cast<const char*>(base + cat_header_->off_string_pool);

    auto open_containers = [&](const char* prefix, uint32_t count, std::vector<int>& fds) {
        fds.resize(count, -1);
        for (uint32_t i = 0; i < count; ++i) {
            char fname[64];
            std::snprintf(fname, sizeof(fname), "%s_%04u.mstr", prefix, i);
            std::filesystem::path p = dir / fname;
            int fd = ::open(p.c_str(), O_RDONLY);
            if (fd < 0) {
                throw std::runtime_error("MolStoreEngine::open missing container " + p.string());
            }
            fds[i] = fd;
        }
    };

    open_containers("tier_a", cat_header_->num_tier_a_containers, tier_a_fds_);
    open_containers("tier_b", cat_header_->num_tier_b_containers, tier_b_fds_);
    open_containers("anisotrop", cat_header_->num_anisotrop_containers, aniso_fds_);

    is_open_ = true;
#else
    throw std::runtime_error("MolStoreEngine mmap/pread requires POSIX (Linux/macOS)");
#endif
}

void MolStoreEngine::close() {
#if defined(__linux__) || defined(__APPLE__)
    for (int fd : tier_a_fds_) if (fd >= 0) ::close(fd);
    for (int fd : tier_b_fds_) if (fd >= 0) ::close(fd);
    for (int fd : aniso_fds_) if (fd >= 0) ::close(fd);
    tier_a_fds_.clear();
    tier_b_fds_.clear();
    aniso_fds_.clear();

    if (catalog_mmap_) {
        ::munmap(catalog_mmap_, catalog_size_);
        catalog_mmap_ = nullptr;
    }
    if (catalog_fd_ >= 0) {
        ::close(catalog_fd_);
        catalog_fd_ = -1;
    }
#endif
    catalog_size_ = 0;
    cat_header_ = nullptr;
    entry_dir_ = nullptr;
    is_open_ = false;
}

void MolStoreEngine::advise_cold_cache() const {
#if defined(__linux__)
    if (!is_open_) return;
    if (catalog_mmap_ && catalog_size_ > 0) {
        ::madvise(catalog_mmap_, catalog_size_, MADV_DONTNEED);
    }
    if (catalog_fd_ >= 0) ::posix_fadvise(catalog_fd_, 0, 0, POSIX_FADV_DONTNEED);
    for (int fd : tier_a_fds_) if (fd >= 0) ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    for (int fd : tier_b_fds_) if (fd >= 0) ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    for (int fd : aniso_fds_)  if (fd >= 0) ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
}

void MolStoreEngine::pread_exact(int fd, void* dst, size_t len, uint64_t offset, PhaseTimers* timers) const {
#if defined(__linux__) || defined(__APPLE__)
    uint64_t t0 = timers ? now_ns() : 0;
    uint8_t* ptr = reinterpret_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < len) {
        ssize_t n = ::pread(fd, ptr + done, len - done, static_cast<off_t>(offset + done));
        if (n <= 0) {
            throw std::runtime_error("MolStore pread failed/EOF at offset " + std::to_string(offset + done));
        }
        done += static_cast<size_t>(n);
    }
    if (timers) {
        timers->t_io_ns += (now_ns() - t0);
        timers->bytes_read += len;
    }
#else
    (void)fd; (void)dst; (void)len; (void)offset; (void)timers;
#endif
}

int32_t MolStoreEngine::lookup_entry_idx(const std::string& pdb_id) const {
    if (!is_open_ || cat_header_->num_entries == 0) return -1;
    std::string norm = normalize_pdb_id(pdb_id);
    char key[8] = {0};
    std::strncpy(key, norm.c_str(), 7);
    uint32_t mask = cat_header_->hash_table_size - 1u;
    uint32_t slot = pdb_id_hash(key) & mask;
    while (true) {
        uint32_t idx = hash_table_[slot];
        if (idx == kNullUint32) return -1;
        if (std::strncmp(entry_dir_[idx].pdb_id, key, 8) == 0) {
            return static_cast<int32_t>(idx);
        }
        slot = (slot + 1u) & mask;
    }
}

const EntryDir* MolStoreEngine::lookup_entry(const std::string& pdb_id) const {
    int32_t idx = lookup_entry_idx(pdb_id);
    return (idx >= 0) ? &entry_dir_[idx] : nullptr;
}

// ============================================================================
// Core Frame & Tile Decoding (Tier-A Single/Partial pread + Tier-B Spatial Tiles)
// ============================================================================
void MolStoreEngine::decode_frame_buffer(
    const uint8_t* buf, size_t buf_len,
    uint32_t entry_idx, uint32_t col_mask,
    const LocalDict* shared_dict,
    bool exact_f64,
    DecodedAtoms& out,
    PhaseTimers* timers) const {

    uint64_t t0 = timers ? now_ns() : 0;
    if (buf_len < sizeof(FrameHeader)) throw std::runtime_error("Frame buffer smaller than FrameHeader");

    FrameHeader fh{};
    std::memcpy(&fh, buf, sizeof(FrameHeader));
    const bool avx = ablation_.enable_avx512;

    // 1. Local dictionary (either in STREAM_LOCAL_DICT or shared Tier-B dict)
    if (out.dict.comp_ids.empty()) {
        if (shared_dict) {
            out.dict = *shared_dict;
        } else if (fh.streams[STREAM_LOCAL_DICT].length > 0) {
            const auto& sp = fh.streams[STREAM_LOCAL_DICT];
            out.dict.deserialize(buf + sp.offset, sp.length);
        }
    }

    // 2. Residue table (compact column arrays)
    const uint32_t n_res = fh.num_residues;
    std::vector<uint32_t> res_chain(n_res), res_comp(n_res), res_model(n_res);
    std::vector<uint32_t> res_is_het(n_res), res_anchor(n_res), res_auth_asym(n_res);
    std::vector<int32_t> res_lseq(n_res), res_aseq(n_res);
    {
        const auto& sp = fh.streams[STREAM_RESIDUE_TABLE];
        const uint8_t* p = buf + sp.offset;
        const uint8_t* end = p + sp.length;
        auto [b1, l1] = read_subbuf(p, end); decode_u32_bp(b1, l1, n_res, res_chain.data(), avx);
        auto [b2, l2] = read_subbuf(p, end); decode_u32_bp(b2, l2, n_res, res_comp.data(), avx);
        auto [b3, l3] = read_subbuf(p, end); decode_u32_delta_bp(b3, l3, n_res, reinterpret_cast<uint32_t*>(res_lseq.data()), avx);
        auto [b4, l4] = read_subbuf(p, end); decode_u32_delta_bp(b4, l4, n_res, reinterpret_cast<uint32_t*>(res_aseq.data()), avx);
        auto [b5, l5] = read_subbuf(p, end); decode_u32_bp(b5, l5, n_res, res_model.data(), avx);
        auto [b6, l6] = read_subbuf(p, end); decode_u32_bp(b6, l6, n_res, res_is_het.data(), avx);
        auto [b7, l7] = read_subbuf(p, end); decode_u32_bp(b7, l7, n_res, res_anchor.data(), avx);
        auto [b8, l8] = read_subbuf(p, end); decode_u32_bp(b8, l8, n_res, res_auth_asym.data(), avx);
    }

    const bool want_t0  = (col_mask & COL_TIER0_COORDS) != 0;
    const bool want_t1  = (col_mask & COL_TIER1_COORDS) != 0;
    const bool want_t2  = (col_mask & COL_TIER2_COORDS) != 0;
    const bool want_het = (col_mask & COL_HETATM) != 0;
    const bool want_wat = (col_mask & COL_WATER) != 0;
    // Star-delta tiers (Tier-1, Tier-2) require Tier-0 anchor coordinates
    const bool need_t0_coords = want_t0 || ((want_t1 || want_t2) && fh.codec_mode == 0);

    // Decode Tier-0 anchor coordinates first if needed
    std::vector<double> t0_x, t0_y, t0_z;
    std::vector<uint32_t> t0_res, t0_atom, t0_elem, t0_ent;
    std::vector<uint8_t> t0_prim;
    if (need_t0_coords && fh.count_tier0 > 0) {
        const auto& sp = fh.streams[STREAM_TIER0_CA_P];
        const uint8_t* p = buf + sp.offset;
        const uint8_t* end = p + sp.length;
        auto [bc, lc] = read_subbuf(p, end);
        t0_x.resize(fh.count_tier0); t0_y.resize(fh.count_tier0); t0_z.resize(fh.count_tier0);
        if (fh.codec_mode == 0) {
            decode_coords_seq_3d_f64(bc, lc, fh.count_tier0, t0_x.data(), t0_y.data(), t0_z.data(), avx);
        } else {
            const uint8_t* cp = bc; const uint8_t* cend = bc + lc;
            auto [bx, lx] = read_subbuf(cp, cend); decode_raw_f64_zstd(bx, lx, fh.count_tier0, t0_x.data());
            auto [by, ly] = read_subbuf(cp, cend); decode_raw_f64_zstd(by, ly, fh.count_tier0, t0_y.data());
            auto [bz, lz] = read_subbuf(cp, cend); decode_raw_f64_zstd(bz, lz, fh.count_tier0, t0_z.data());
        }
        if (want_t0) {
            t0_res.resize(fh.count_tier0); t0_atom.resize(fh.count_tier0);
            t0_elem.resize(fh.count_tier0); t0_ent.resize(fh.count_tier0);
            t0_prim.assign(fh.count_tier0, 1u);
            auto [b1, l1] = read_subbuf(p, end); decode_u32_delta_bp(b1, l1, fh.count_tier0, t0_res.data(), avx);
            auto [b2, l2] = read_subbuf(p, end); decode_u32_bp(b2, l2, fh.count_tier0, t0_atom.data(), avx);
            auto [b3, l3] = read_subbuf(p, end); decode_u32_bp(b3, l3, fh.count_tier0, t0_elem.data(), avx);
            auto [b4, l4] = read_subbuf(p, end); decode_u32_bp(b4, l4, fh.count_tier0, t0_ent.data(), avx);
            if (p < end) {
                auto [b5, l5] = read_subbuf(p, end);
                const uint8_t* np = b5; const uint8_t* nend = b5 + l5;
                uint32_t nn = read_pod<uint32_t>(np, nend);
                if (nn > 0) {
                    std::vector<uint32_t> nidx(nn);
                    decode_u32_delta_bp(np, static_cast<size_t>(nend - np), nn, nidx.data(), avx);
                    for (uint32_t idx_np : nidx) if (idx_np < fh.count_tier0) t0_prim[idx_np] = 0u;
                }
            }
        }
    }

    uint32_t base_out = out.num_atoms;
    uint32_t add_count =
        (want_t0 ? fh.count_tier0 : 0) +
        (want_t1 ? fh.count_tier1 : 0) +
        (want_t2 ? fh.count_tier2 : 0) +
        (want_het ? fh.count_hetatm : 0) +
        (want_wat ? fh.count_water : 0);

    out.entry_idx = entry_idx;
    if (out.pdb_id.empty()) out.pdb_id = entry_dir_[entry_idx].pdb_id;
    out.col_mask_loaded |= col_mask;

    if (exact_f64) {
        out.x.resize(base_out + add_count);
        out.y.resize(base_out + add_count);
        out.z.resize(base_out + add_count);
    } else {
        out.xf.resize(base_out + add_count);
        out.yf.resize(base_out + add_count);
        out.zf.resize(base_out + add_count);
    }
    out.tier.resize(base_out + add_count);
    out.group_pdb.resize(base_out + add_count);
    out.is_primary_alt.resize(base_out + add_count, 1u);
    out.model_num.resize(base_out + add_count);
    out.chain_local_idx.resize(base_out + add_count);
    out.auth_asym_dict_id.resize(base_out + add_count);
    out.residue_local_idx.resize(base_out + add_count);
    out.label_seq_id.resize(base_out + add_count);
    out.auth_seq_id.resize(base_out + add_count);
    out.comp_dict_id.resize(base_out + add_count);
    out.atom_dict_id.resize(base_out + add_count);
    out.elem_dict_id.resize(base_out + add_count);
    out.entity_dict_id.resize(base_out + add_count);

    uint32_t cursor = base_out;
    uint32_t res_offset = out.num_atoms; // unique per-tile residue IDs if multi-tile

    auto fill_meta = [&](uint32_t n, AtomTier atier, const uint32_t* ridx,
                         const uint32_t* aid, const uint32_t* eid, const uint32_t* entid,
                         const uint8_t* prim_alt) {
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t pos = cursor + i;
            uint32_t r = ridx[i];
            out.tier[pos] = static_cast<uint8_t>(atier);
            out.group_pdb[pos] = (res_is_het[r] != 0) ? 1u : 0u;
            out.is_primary_alt[pos] = prim_alt ? prim_alt[i] : 1u;
            out.model_num[pos] = static_cast<uint16_t>(res_model[r]);
            out.chain_local_idx[pos] = static_cast<uint16_t>(res_chain[r]);
            out.auth_asym_dict_id[pos] = static_cast<uint16_t>(res_auth_asym[r]);
            out.residue_local_idx[pos] = res_offset + r;
            out.label_seq_id[pos] = res_lseq[r];
            out.auth_seq_id[pos] = res_aseq[r];
            out.comp_dict_id[pos] = static_cast<uint16_t>(res_comp[r]);
            out.atom_dict_id[pos] = static_cast<uint16_t>(aid[i]);
            out.elem_dict_id[pos] = static_cast<uint16_t>(eid[i]);
            out.entity_dict_id[pos] = static_cast<uint16_t>(entid[i]);
        }
    };

    // Emit Tier-0
    if (want_t0 && fh.count_tier0 > 0) {
        if (exact_f64) {
            std::memcpy(out.x.data() + cursor, t0_x.data(), fh.count_tier0 * sizeof(double));
            std::memcpy(out.y.data() + cursor, t0_y.data(), fh.count_tier0 * sizeof(double));
            std::memcpy(out.z.data() + cursor, t0_z.data(), fh.count_tier0 * sizeof(double));
        } else {
            for (uint32_t i = 0; i < fh.count_tier0; ++i) {
                out.xf[cursor + i] = static_cast<float>(t0_x[i]);
                out.yf[cursor + i] = static_cast<float>(t0_y[i]);
                out.zf[cursor + i] = static_cast<float>(t0_z[i]);
            }
        }
        fill_meta(fh.count_tier0, AtomTier::TIER0_ANCHOR, t0_res.data(), t0_atom.data(), t0_elem.data(), t0_ent.data(), t0_prim.data());
        cursor += fh.count_tier0;
        out.count_tier0 += fh.count_tier0;
    }

    // Helper for Tier-1, Tier-2 (Star-Delta) and Tier-3/4 (Seq-Delta)
    auto decode_tier_stream = [&](FrameStreamId sid, uint32_t n, AtomTier atier, bool is_star) {
        if (n == 0) return;
        const auto& sp = fh.streams[sid];
        const uint8_t* p = buf + sp.offset;
        const uint8_t* end = p + sp.length;
        auto [bc, lc] = read_subbuf(p, end);
        std::vector<uint32_t> ridx(n), aid(n), eid(n), entid(n);
        std::vector<uint8_t> prim(n, 1u);
        auto [b1, l1] = read_subbuf(p, end); decode_u32_delta_bp(b1, l1, n, ridx.data(), avx);
        auto [b2, l2] = read_subbuf(p, end); decode_u32_bp(b2, l2, n, aid.data(), avx);
        auto [b3, l3] = read_subbuf(p, end); decode_u32_bp(b3, l3, n, eid.data(), avx);
        auto [b4, l4] = read_subbuf(p, end); decode_u32_bp(b4, l4, n, entid.data(), avx);
        if (p < end) {
            auto [b5, l5] = read_subbuf(p, end);
            const uint8_t* np = b5; const uint8_t* nend = b5 + l5;
            uint32_t nn = read_pod<uint32_t>(np, nend);
            if (nn > 0) {
                std::vector<uint32_t> nidx(nn);
                decode_u32_delta_bp(np, static_cast<size_t>(nend - np), nn, nidx.data(), avx);
                for (uint32_t idx_np : nidx) if (idx_np < n) prim[idx_np] = 0u;
            }
        }

        if (fh.codec_mode == 0) {
            if (is_star) {
                std::vector<uint32_t> par(n);
                for (uint32_t i = 0; i < n; ++i) par[i] = res_anchor[ridx[i]];
                if (exact_f64) {
                    decode_coords_star_3d_f64(bc, lc, n, t0_x.data(), t0_y.data(), t0_z.data(), par.data(),
                                              out.x.data() + cursor, out.y.data() + cursor, out.z.data() + cursor, avx);
                } else {
                    decode_coords_star_3d_f32(bc, lc, n, t0_x.data(), t0_y.data(), t0_z.data(), par.data(),
                                              out.xf.data() + cursor, out.yf.data() + cursor, out.zf.data() + cursor, avx);
                }
            } else {
                if (exact_f64) {
                    decode_coords_seq_3d_f64(bc, lc, n, out.x.data() + cursor, out.y.data() + cursor, out.z.data() + cursor, avx);
                } else {
                    decode_coords_seq_3d_f32(bc, lc, n, out.xf.data() + cursor, out.yf.data() + cursor, out.zf.data() + cursor, avx);
                }
            }
        } else {
            const uint8_t* cp = bc; const uint8_t* cend = bc + lc;
            std::vector<double> tx(n), ty(n), tz(n);
            auto [bx, lx] = read_subbuf(cp, cend); decode_raw_f64_zstd(bx, lx, n, tx.data());
            auto [by, ly] = read_subbuf(cp, cend); decode_raw_f64_zstd(by, ly, n, ty.data());
            auto [bz, lz] = read_subbuf(cp, cend); decode_raw_f64_zstd(bz, lz, n, tz.data());
            if (exact_f64) {
                std::memcpy(out.x.data() + cursor, tx.data(), n * sizeof(double));
                std::memcpy(out.y.data() + cursor, ty.data(), n * sizeof(double));
                std::memcpy(out.z.data() + cursor, tz.data(), n * sizeof(double));
            } else {
                for (uint32_t i = 0; i < n; ++i) {
                    out.xf[cursor + i] = static_cast<float>(tx[i]);
                    out.yf[cursor + i] = static_cast<float>(ty[i]);
                    out.zf[cursor + i] = static_cast<float>(tz[i]);
                }
            }
        }
        fill_meta(n, atier, ridx.data(), aid.data(), eid.data(), entid.data(), prim.data());
        cursor += n;
    };

    if (want_t1) { decode_tier_stream(STREAM_TIER1_NCO, fh.count_tier1, AtomTier::TIER1_BACKBONE, true);  out.count_tier1 += fh.count_tier1; }
    if (want_t2) { decode_tier_stream(STREAM_TIER2_SC,  fh.count_tier2, AtomTier::TIER2_SIDECHAIN, true); out.count_tier2 += fh.count_tier2; }
    if (want_het){ decode_tier_stream(STREAM_HETATM,    fh.count_hetatm, AtomTier::TIER3_HETATM, false);  out.count_hetatm += fh.count_hetatm; }
    if (want_wat){ decode_tier_stream(STREAM_WATER,     fh.count_water,  AtomTier::TIER4_WATER, false);   out.count_water += fh.count_water; }

    // 3. Optional B-factor & Occupancy (only if full stream present in buffer)
    const uint32_t N_all = fh.num_atoms_total;
    auto slice_selected = [&]<typename T>(const std::vector<T>& full, std::vector<T>& dst) {
        dst.resize(base_out + add_count);
        uint32_t c = base_out;
        uint32_t off = 0;
        if (want_t0) { std::memcpy(dst.data() + c, full.data() + off, fh.count_tier0 * sizeof(T)); c += fh.count_tier0; }
        off += fh.count_tier0;
        if (want_t1) { std::memcpy(dst.data() + c, full.data() + off, fh.count_tier1 * sizeof(T)); c += fh.count_tier1; }
        off += fh.count_tier1;
        if (want_t2) { std::memcpy(dst.data() + c, full.data() + off, fh.count_tier2 * sizeof(T)); c += fh.count_tier2; }
        off += fh.count_tier2;
        if (want_het){ std::memcpy(dst.data() + c, full.data() + off, fh.count_hetatm * sizeof(T)); c += fh.count_hetatm; }
        off += fh.count_hetatm;
        if (want_wat){ std::memcpy(dst.data() + c, full.data() + off, fh.count_water * sizeof(T)); c += fh.count_water; }
    };

    if ((col_mask & COL_BFACTOR_OCC) && fh.streams[STREAM_BFACTOR_OCC].length > 0 &&
        fh.streams[STREAM_BFACTOR_OCC].offset + fh.streams[STREAM_BFACTOR_OCC].length <= buf_len) {
        const auto& sp = fh.streams[STREAM_BFACTOR_OCC];
        const uint8_t* p = buf + sp.offset;
        const uint8_t* end = p + sp.length;
        std::vector<double> bf(N_all), oc(N_all);
        auto [b1, l1] = read_subbuf(p, end); decode_bfactor_f64(b1, l1, N_all, bf.data(), avx);
        auto [b2, l2] = read_subbuf(p, end); decode_rle_f64(b2, l2, N_all, oc.data());
        slice_selected(bf, out.b_factor);
        slice_selected(oc, out.occupancy);
    }

    // 4. Optional AuxCols (100% lossless full _atom_site round-trip)
    if ((col_mask & COL_AUX_FULL) && fh.streams[STREAM_AUX_COLS].length > 0 &&
        fh.streams[STREAM_AUX_COLS].offset + fh.streams[STREAM_AUX_COLS].length <= buf_len) {
        const auto& sp = fh.streams[STREAM_AUX_COLS];
        const uint8_t* p = buf + sp.offset;
        const uint8_t* end = p + sp.length;
        std::vector<uint32_t> orig_r(N_all), asid(N_all);
        std::vector<uint16_t> alt(N_all), ins(N_all), chg_u16(N_all);
        auto [b1, l1] = read_subbuf(p, end); decode_u32_delta_bp(b1, l1, N_all, orig_r.data(), avx);
        auto [b2, l2] = read_subbuf(p, end); decode_u32_delta_bp(b2, l2, N_all, asid.data(), avx);
        auto [b3, l3] = read_subbuf(p, end); decode_sparse_u16(b3, l3, N_all, 0, alt.data());
        auto [b4, l4] = read_subbuf(p, end); decode_sparse_u16(b4, l4, N_all, 0, ins.data());
        auto [b5, l5] = read_subbuf(p, end); decode_sparse_u16(b5, l5, N_all, 0, chg_u16.data());
        std::vector<int16_t> chg(N_all, INT16_MIN);
        for (uint32_t i = 0; i < N_all; ++i) {
            if (chg_u16[i] > 0 && chg_u16[i] < out.dict.charge_strs.size()) {
                const std::string& cs = out.dict.charge_strs[chg_u16[i]];
                try {
                    // Handle "1", "-1", "+2", "2+", "1-"
                    std::string norm = cs;
                    if (!norm.empty() && (norm.back() == '+' || norm.back() == '-')) {
                        char sign = norm.back();
                        norm.pop_back();
                        norm.insert(norm.begin(), sign);
                    }
                    chg[i] = static_cast<int16_t>(std::stoi(norm));
                } catch (...) {}
            }
        }

        slice_selected(orig_r, out.orig_row_idx);
        slice_selected(asid, out.atom_site_id);
        slice_selected(alt, out.alt_dict_id);
        slice_selected(ins, out.ins_dict_id);
        slice_selected(chg_u16, out.charge_dict_id);
        slice_selected(chg, out.formal_charge);

        // Sparse auth_comp_id & auth_atom_id overrides (indexed by canonical position in full frame)
        if (p < end) {
            uint32_t n_ac = read_pod<uint32_t>(p, end);
            for (uint32_t k = 0; k < n_ac; ++k) {
                uint32_t idx = read_pod<uint32_t>(p, end);
                uint16_t slen = read_pod<uint16_t>(p, end);
                std::string s(reinterpret_cast<const char*>(p), slen);
                p += slen;
                if (add_count == N_all) out.auth_comp_overrides.emplace_back(base_out + idx, std::move(s));
            }
            uint32_t n_aa = read_pod<uint32_t>(p, end);
            for (uint32_t k = 0; k < n_aa; ++k) {
                uint32_t idx = read_pod<uint32_t>(p, end);
                uint16_t slen = read_pod<uint16_t>(p, end);
                std::string s(reinterpret_cast<const char*>(p), slen);
                p += slen;
                if (add_count == N_all) out.auth_atom_overrides.emplace_back(base_out + idx, std::move(s));
            }
        }
    }

    out.num_atoms = base_out + add_count;
    if (timers) {
        timers->t_decode_ns += (now_ns() - t0);
        timers->atoms_decoded += add_count;
    }
}

void MolStoreEngine::read_tier_b_tile_dirs(
    uint32_t entry_idx, TierBHeader& hdr,
    std::vector<SpatialTileDir>& tiles,
    LocalDict& shared_dict,
    PhaseTimers* timers) const {

    const EntryDir& ed = entry_dir_[entry_idx];
    int fd = tier_b_fds_[ed.container_id];
    std::vector<uint8_t> hbuf(ed.frame_length);
    pread_exact(fd, hbuf.data(), ed.frame_length, ed.frame_offset, timers);

    std::memcpy(&hdr, hbuf.data(), sizeof(TierBHeader));
    tiles.resize(hdr.num_tiles);
    std::memcpy(tiles.data(), hbuf.data() + sizeof(TierBHeader), hdr.num_tiles * sizeof(SpatialTileDir));
    if (hdr.local_dict_length > 0) {
        shared_dict.deserialize(hbuf.data() + hdr.local_dict_offset, hdr.local_dict_length);
    }
}

void MolStoreEngine::read_entry(
    uint32_t entry_idx, uint32_t col_mask, DecodedAtoms& out,
    bool exact_f64, bool restore_row_order,
    PhaseTimers* timers) const {

    out = DecodedAtoms{};
    const EntryDir& ed = entry_dir_[entry_idx];
    out.entry_idx = entry_idx;
    out.pdb_id = ed.pdb_id;
    if (ed.num_atoms_total == 0) return;

    const bool prefix_only = (col_mask & ~(COL_TIER0_COORDS | COL_TIER1_COORDS)) == 0;

    if (entry_tier(ed) == TierFlag::TIER_A_MICRO) {
        int fd = tier_a_fds_[ed.container_id];
        uint32_t read_len = (prefix_only && ablation_.enable_stardelta_tiering && ed.tier01_prefix_len > 0)
                            ? ed.tier01_prefix_len
                            : ed.frame_length;
        std::vector<uint8_t> buf(read_len);
        pread_exact(fd, buf.data(), read_len, ed.frame_offset, timers);
        decode_frame_buffer(buf.data(), buf.size(), entry_idx, col_mask, nullptr, exact_f64, out, timers);
    } else {
        TierBHeader thdr{};
        std::vector<SpatialTileDir> tiles;
        LocalDict shared_dict;
        read_tier_b_tile_dirs(entry_idx, thdr, tiles, shared_dict, timers);
        int fd = tier_b_fds_[ed.container_id];
        for (const auto& t : tiles) {
            if (timers) timers->tiles_total++;
            uint32_t read_len = (prefix_only && ablation_.enable_stardelta_tiering && t.tier01_prefix_len > 0)
                                ? t.tier01_prefix_len
                                : t.tile_length;
            std::vector<uint8_t> tbuf(read_len);
            pread_exact(fd, tbuf.data(), read_len, t.tile_file_offset, timers);
            decode_frame_buffer(tbuf.data(), tbuf.size(), entry_idx, col_mask, &shared_dict, exact_f64, out, timers);
        }
    }

    if (restore_row_order && (col_mask & COL_AUX_FULL)) {
        out.restore_original_row_order();
    }
    if (timers) timers->atoms_emitted += out.num_atoms;
}

void MolStoreEngine::read_entry_ball(
    uint32_t entry_idx, double qx, double qy, double qz, double radius,
    uint32_t col_mask, DecodedAtoms& out,
    PhaseTimers* timers) const {

    out = DecodedAtoms{};
    const EntryDir& ed = entry_dir_[entry_idx];
    out.entry_idx = entry_idx;
    out.pdb_id = ed.pdb_id;
    const double r_safe = radius + 1e-3;
    const double r2 = radius * radius;
    const double r2_safe = r_safe * r_safe;

    // Global entry AABB reject before ANY disk I/O!
    if (ablation_.enable_morton_and_se3_pushdown) {
        AABB3D ebox;
        std::memcpy(ebox.min_v, ed.aabb_min, 12);
        std::memcpy(ebox.max_v, ed.aabb_max, 12);
        if (ebox.min_dist_sq_to_point(qx, qy, qz) > r2_safe) return;
    }

    DecodedAtoms cand;
    if (entry_tier(ed) == TierFlag::TIER_A_MICRO) {
        read_entry(entry_idx, col_mask, cand, true, false, timers);
    } else {
        TierBHeader thdr{};
        std::vector<SpatialTileDir> tiles;
        LocalDict shared_dict;
        read_tier_b_tile_dirs(entry_idx, thdr, tiles, shared_dict, timers);
        int fd = tier_b_fds_[ed.container_id];
        const bool prefix_only = (col_mask & ~(COL_TIER0_COORDS | COL_TIER1_COORDS)) == 0;
        for (const auto& t : tiles) {
            if (timers) timers->tiles_total++;
            if (ablation_.enable_morton_and_se3_pushdown) {
                AABB3D tbox;
                std::memcpy(tbox.min_v, t.aabb_min, 12);
                std::memcpy(tbox.max_v, t.aabb_max, 12);
                if (tbox.min_dist_sq_to_point(qx, qy, qz) > r2_safe) {
                    if (timers) timers->tiles_pruned++;
                    continue;
                }
            }
            uint32_t read_len = (prefix_only && ablation_.enable_stardelta_tiering && t.tier01_prefix_len > 0)
                                ? t.tier01_prefix_len : t.tile_length;
            std::vector<uint8_t> tbuf(read_len);
            pread_exact(fd, tbuf.data(), read_len, t.tile_file_offset, timers);
            decode_frame_buffer(tbuf.data(), tbuf.size(), entry_idx, col_mask, &shared_dict, true, cand, timers);
        }
    }

    // Exact Euclidean distance filter
    uint64_t tf0 = timers ? now_ns() : 0;
    out.dict = cand.dict;
    out.col_mask_loaded = cand.col_mask_loaded;
    for (uint32_t i = 0; i < cand.num_atoms; ++i) {
        double dx = cand.x[i] - qx;
        double dy = cand.y[i] - qy;
        double dz = cand.z[i] - qz;
        if (dx * dx + dy * dy + dz * dz <= r2) {
            out.x.push_back(cand.x[i]);
            out.y.push_back(cand.y[i]);
            out.z.push_back(cand.z[i]);
            out.tier.push_back(cand.tier[i]);
            out.group_pdb.push_back(cand.group_pdb[i]);
            if (!cand.is_primary_alt.empty()) out.is_primary_alt.push_back(cand.is_primary_alt[i]);
            out.model_num.push_back(cand.model_num[i]);
            out.chain_local_idx.push_back(cand.chain_local_idx[i]);
            if (!cand.auth_asym_dict_id.empty()) out.auth_asym_dict_id.push_back(cand.auth_asym_dict_id[i]);
            out.residue_local_idx.push_back(cand.residue_local_idx[i]);
            out.label_seq_id.push_back(cand.label_seq_id[i]);
            out.auth_seq_id.push_back(cand.auth_seq_id[i]);
            out.comp_dict_id.push_back(cand.comp_dict_id[i]);
            out.atom_dict_id.push_back(cand.atom_dict_id[i]);
            out.elem_dict_id.push_back(cand.elem_dict_id[i]);
            out.entity_dict_id.push_back(cand.entity_dict_id[i]);
            if (!cand.b_factor.empty()) {
                out.b_factor.push_back(cand.b_factor[i]);
                out.occupancy.push_back(cand.occupancy[i]);
            }
            if (!cand.atom_site_id.empty()) {
                out.atom_site_id.push_back(cand.atom_site_id[i]);
                out.orig_row_idx.push_back(cand.orig_row_idx[i]);
                out.alt_dict_id.push_back(cand.alt_dict_id[i]);
                out.ins_dict_id.push_back(cand.ins_dict_id[i]);
                if (!cand.charge_dict_id.empty()) out.charge_dict_id.push_back(cand.charge_dict_id[i]);
                out.formal_charge.push_back(cand.formal_charge[i]);
            }
        }
    }
    out.num_atoms = static_cast<uint32_t>(out.x.size());
    if (timers) {
        timers->t_filter_ns += (now_ns() - tf0);
        timers->atoms_emitted += out.num_atoms;
    }
}

void MolStoreEngine::read_assembly_virtual(
    uint32_t entry_idx, uint32_t asm_local_idx,
    uint32_t col_mask, DecodedAtoms& out,
    bool exact_f64,
    PhaseTimers* timers) const {

    const EntryDir& ed = entry_dir_[entry_idx];
    DecodedAtoms asym;
    read_entry(entry_idx, col_mask, asym, exact_f64, (col_mask & COL_AUX_FULL) != 0, timers);

    if (ed.asm_spec_count == 0 || asm_local_idx >= ed.asm_spec_count) {
        out = std::move(asym);
        return;
    }

    uint64_t ts0 = timers ? now_ns() : 0;
    const AsmSpec& spec = asm_specs_[ed.asm_spec_offset + asm_local_idx];
    const AsmInstance* insts = asm_instances_ + spec.instance_offset;
    const SymOp* ops = sym_ops_ + ed.sym_op_offset;

    // Group asym atom indices by chain_local_idx (respecting model_policy: 0=model 1 only if multimodel!)
    uint16_t first_model = asym.num_atoms > 0 ? asym.model_num[0] : 1;
    std::vector<std::vector<uint32_t>> chain_atoms(ed.num_chains);
    for (uint32_t i = 0; i < asym.num_atoms; ++i) {
        if (spec.model_policy == 0 && asym.model_num[i] != first_model) continue;
        uint16_t ci = asym.chain_local_idx[i];
        if (ci < ed.num_chains) chain_atoms[ci].push_back(i);
    }

    out = DecodedAtoms{};
    out.entry_idx = entry_idx;
    out.pdb_id = ed.pdb_id;
    out.dict = asym.dict;
    out.col_mask_loaded = asym.col_mask_loaded;

    uint32_t est = 0;
    for (uint32_t k = 0; k < spec.instance_count; ++k) {
        if (insts[k].chain_local_idx < ed.num_chains) {
            est += static_cast<uint32_t>(chain_atoms[insts[k].chain_local_idx].size());
        }
    }
    if (exact_f64) { out.x.reserve(est); out.y.reserve(est); out.z.reserve(est); }
    else { out.xf.reserve(est); out.yf.reserve(est); out.zf.reserve(est); }
    out.tier.reserve(est); out.group_pdb.reserve(est); out.model_num.reserve(est);
    out.chain_local_idx.reserve(est); out.residue_local_idx.reserve(est);
    out.label_seq_id.reserve(est); out.auth_seq_id.reserve(est);
    out.comp_dict_id.reserve(est); out.atom_dict_id.reserve(est);
    out.elem_dict_id.reserve(est); out.entity_dict_id.reserve(est);
    out.asm_copy_id.reserve(est);
    out.asm_inst_idx.reserve(est);
    if (!asym.b_factor.empty()) { out.b_factor.reserve(est); out.occupancy.reserve(est); }
    if (!asym.atom_site_id.empty()) {
        out.atom_site_id.reserve(est); out.orig_row_idx.reserve(est);
        out.alt_dict_id.reserve(est); out.ins_dict_id.reserve(est); out.formal_charge.reserve(est);
    }

    std::vector<double> sx, sy, sz, tx, ty, tz;
    std::vector<float> sxf, syf, szf, txf, tyf, tzf;

    for (uint32_t k = 0; k < spec.instance_count; ++k) {
        uint16_t ci = insts[k].chain_local_idx;
        if (ci >= ed.num_chains) continue;
        const auto& idxs = chain_atoms[ci];
        if (idxs.empty()) continue;
        const uint32_t m = static_cast<uint32_t>(idxs.size());
        RigidTransform T = RigidTransform::from_symop(ops[insts[k].oper_local_idx]);
        if (timers) timers->sym_ops_total++;

        if (exact_f64) {
            sx.resize(m); sy.resize(m); sz.resize(m);
            tx.resize(m); ty.resize(m); tz.resize(m);
            for (uint32_t i = 0; i < m; ++i) {
                uint32_t a = idxs[i];
                sx[i] = asym.x[a]; sy[i] = asym.y[a]; sz[i] = asym.z[a];
            }
            T.apply_batch_f64(sx.data(), sy.data(), sz.data(), tx.data(), ty.data(), tz.data(), m, ablation_.enable_avx512);
            out.x.insert(out.x.end(), tx.begin(), tx.end());
            out.y.insert(out.y.end(), ty.begin(), ty.end());
            out.z.insert(out.z.end(), tz.begin(), tz.end());
        } else {
            sxf.resize(m); syf.resize(m); szf.resize(m);
            txf.resize(m); tyf.resize(m); tzf.resize(m);
            for (uint32_t i = 0; i < m; ++i) {
                uint32_t a = idxs[i];
                sxf[i] = asym.xf[a]; syf[i] = asym.yf[a]; szf[i] = asym.zf[a];
            }
            T.apply_batch_f32(sxf.data(), syf.data(), szf.data(), txf.data(), tyf.data(), tzf.data(), m, ablation_.enable_avx512);
            out.xf.insert(out.xf.end(), txf.begin(), txf.end());
            out.yf.insert(out.yf.end(), tyf.begin(), tyf.end());
            out.zf.insert(out.zf.end(), tzf.begin(), tzf.end());
        }

        for (uint32_t i = 0; i < m; ++i) {
            uint32_t a = idxs[i];
            out.tier.push_back(asym.tier[a]);
            out.group_pdb.push_back(asym.group_pdb[a]);
            if (!asym.is_primary_alt.empty()) out.is_primary_alt.push_back(asym.is_primary_alt[a]);
            out.model_num.push_back(asym.model_num[a]);
            out.chain_local_idx.push_back(ci);
            if (!asym.auth_asym_dict_id.empty()) out.auth_asym_dict_id.push_back(asym.auth_asym_dict_id[a]);
            out.residue_local_idx.push_back(asym.residue_local_idx[a]);
            out.label_seq_id.push_back(asym.label_seq_id[a]);
            out.auth_seq_id.push_back(asym.auth_seq_id[a]);
            out.comp_dict_id.push_back(asym.comp_dict_id[a]);
            out.atom_dict_id.push_back(asym.atom_dict_id[a]);
            out.elem_dict_id.push_back(asym.elem_dict_id[a]);
            out.entity_dict_id.push_back(asym.entity_dict_id[a]);
            out.asm_copy_id.push_back(insts[k].copy_id);
            out.asm_inst_idx.push_back(k);
            if (!asym.b_factor.empty()) {
                out.b_factor.push_back(asym.b_factor[a]);
                out.occupancy.push_back(asym.occupancy[a]);
            }
            if (!asym.atom_site_id.empty()) {
                out.atom_site_id.push_back(static_cast<uint32_t>(out.atom_site_id.size() + 1));
                out.orig_row_idx.push_back(asym.orig_row_idx[a]);
                out.alt_dict_id.push_back(asym.alt_dict_id[a]);
                out.ins_dict_id.push_back(asym.ins_dict_id[a]);
                if (!asym.charge_dict_id.empty()) out.charge_dict_id.push_back(asym.charge_dict_id[a]);
                out.formal_charge.push_back(asym.formal_charge[a]);
            }
        }
    }
    out.num_atoms = static_cast<uint32_t>(exact_f64 ? out.x.size() : out.xf.size());
    if (timers) {
        timers->t_sym_ns += (now_ns() - ts0);
        timers->atoms_emitted += out.num_atoms;
    }
}

bool MolStoreEngine::read_anisotrop(uint32_t entry_idx, DecodedAnisotrop& out, PhaseTimers* timers) const {
    out = DecodedAnisotrop{};
    const EntryDir& ed = entry_dir_[entry_idx];
    if (ed.anisotrop_dir_idx == kNullUint32 || ed.anisotrop_dir_idx >= cat_header_->num_anisotrop_dir) {
        return false;
    }
    const AnisotropDir& ad = aniso_dir_[ed.anisotrop_dir_idx];
    if (ad.num_rows == 0) return false;

    std::vector<uint8_t> comp(ad.compressed_len);
    pread_exact(aniso_fds_[ad.container_id], comp.data(), ad.compressed_len, ad.offset, timers);

    uint64_t t0 = timers ? now_ns() : 0;
    std::vector<uint8_t> raw;
    zstd_decompress_buf(comp.data(), comp.size(), raw);

    const uint8_t* p = raw.data();
    const uint8_t* end = raw.data() + raw.size();
    const uint32_t n = ad.num_rows;
    out.entry_idx = entry_idx;
    out.num_rows = n;
    out.atom_site_id.resize(n);
    out.u11.resize(n); out.u22.resize(n); out.u33.resize(n);
    out.u12.resize(n); out.u13.resize(n); out.u23.resize(n);

    bool avx = ablation_.enable_avx512;
    auto [b0, l0] = read_subbuf(p, end); decode_u32_delta_bp(b0, l0, n, out.atom_site_id.data(), avx);
    auto [b1, l1] = read_subbuf(p, end); decode_seq_delta_f64(b1, l1, n, out.u11.data(), avx);
    auto [b2, l2] = read_subbuf(p, end); decode_seq_delta_f64(b2, l2, n, out.u22.data(), avx);
    auto [b3, l3] = read_subbuf(p, end); decode_seq_delta_f64(b3, l3, n, out.u33.data(), avx);
    auto [b4, l4] = read_subbuf(p, end); decode_seq_delta_f64(b4, l4, n, out.u12.data(), avx);
    auto [b5, l5] = read_subbuf(p, end); decode_seq_delta_f64(b5, l5, n, out.u13.data(), avx);
    auto [b6, l6] = read_subbuf(p, end); decode_seq_delta_f64(b6, l6, n, out.u23.data(), avx);

    if (timers) {
        timers->t_decode_ns += (now_ns() - t0);
        timers->atoms_decoded += n;
        timers->atoms_emitted += n;
    }
    return true;
}

// ============================================================================
// Native C++20 Vectorized Query Kernels (Q1 - Q10, ML1 - ML3)
// ============================================================================
std::vector<Q1Bucket> MolStoreEngine::query_q1_eligibility(
    double max_resolution, int32_t max_release_date_days, PhaseTimers* timers) const {

    uint64_t t0 = timers ? now_ns() : 0;
    const uint32_t max_res_milli = static_cast<uint32_t>(std::llround(max_resolution * 1000.0));
    std::unordered_map<uint64_t, uint64_t> counts;
    const uint32_t n = cat_header_->num_entries;

    for (uint32_t i = 0; i < n; ++i) {
        const EntryDir& e = entry_dir_[i];
        if (e.method_enum != static_cast<uint8_t>(MethodEnum::XRAY) &&
            e.method_enum != static_cast<uint8_t>(MethodEnum::EM)) continue;
        if (e.resolution_milli == kNullUint32 || e.resolution_milli > max_res_milli) continue;
        if (e.release_date_days == kNullDateDays || e.release_date_days > max_release_date_days) continue;
        int32_t yr = days_to_year(e.release_date_days);
        uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(yr)) << 8) | e.method_enum;
        counts[key]++;
    }

    std::vector<Q1Bucket> out;
    out.reserve(counts.size());
    for (const auto& kv : counts) {
        out.push_back({static_cast<int32_t>(kv.first >> 8), static_cast<uint8_t>(kv.first & 0xFF), kv.second});
    }
    std::sort(out.begin(), out.end(), [](const Q1Bucket& a, const Q1Bucket& b) {
        return (a.year != b.year) ? (a.year < b.year) : (a.method_enum < b.method_enum);
    });
    if (timers) timers->t_filter_ns += (now_ns() - t0);
    return out;
}

Q2ModalityCounts MolStoreEngine::query_q2_modality(PhaseTimers* timers) const {
    uint64_t t0 = timers ? now_ns() : 0;
    Q2ModalityCounts out{};
    const uint32_t n = cat_header_->num_entries;
    out.total_entries = n;
    for (uint32_t i = 0; i < n; ++i) {
        uint8_t m = entry_dir_[i].modality_mask;
        for (int b = 0; b < 8; ++b) {
            if (m & (1u << b)) out.counts[b]++;
        }
    }
    if (timers) timers->t_filter_ns += (now_ns() - t0);
    return out;
}

std::vector<Q3ChainGapRow> MolStoreEngine::query_q3_seqres_gaps(
    bool verify_backbone_tier01, int num_threads, PhaseTimers* timers) const {

    uint64_t t0 = timers ? now_ns() : 0;
    // Count modres per (entry_idx, label_asym_id)
    std::unordered_map<uint64_t, uint32_t> mod_counts;
    mod_counts.reserve(cat_header_->num_modres + 16);
    for (uint32_t i = 0; i < cat_header_->num_modres; ++i) {
        const auto& m = modres_[i];
        // Canonical Q3 spec: count selenomethionine (MSE -> MET) modified residues only!
        if (std::strcmp(m.comp_id, "MSE") != 0 || std::strcmp(m.parent_comp_id, "MET") != 0) continue;
        uint64_t h = (static_cast<uint64_t>(m.entry_idx) << 32) ^
                     (fnv1a_64(m.label_asym_id, strnlen(m.label_asym_id, 8)) & 0xFFFFFFFFULL);
        mod_counts[h]++;
    }

    std::vector<Q3ChainGapRow> rows;
    rows.reserve(cat_header_->num_chains);
    for (uint32_t i = 0; i < cat_header_->num_chains; ++i) {
        const ChainMeta& c = chains_[i];
        if (c.seqres_len == 0) continue;
        uint64_t h = (static_cast<uint64_t>(c.entry_idx) << 32) ^
                     (fnv1a_64(c.label_asym_id, strnlen(c.label_asym_id, 8)) & 0xFFFFFFFFULL);
        auto it = mod_counts.find(h);
        uint32_t mc = (it != mod_counts.end()) ? it->second : 0;
        float miss = 1.0f - static_cast<float>(std::min(c.resolved_bb_count, c.seqres_len)) /
                            static_cast<float>(c.seqres_len);
        rows.push_back({c.entry_idx, entry_dir_[c.entry_idx].pdb_id, c.label_asym_id,
                        c.seqres_len, c.resolved_bb_count, mc, miss});
    }
    (void)verify_backbone_tier01; (void)num_threads;
    if (timers) timers->t_filter_ns += (now_ns() - t0);
    return rows;
}

std::vector<Q6PocketHit> MolStoreEngine::query_q6_ligand_pockets(
    const std::vector<uint32_t>& entry_indices,
    double radius, uint32_t min_ligand_heavy,
    int num_threads, PhaseTimers* timers) const {

    int nt = std::max(1, std::min<int>(num_threads, static_cast<int>(entry_indices.size())));
    std::vector<std::vector<Q6PocketHit>> thread_hits(nt);
    std::vector<PhaseTimers> thread_timers(nt);

    auto worker = [&](int tid) {
        PhaseTimers& lt = thread_timers[tid];
        auto& out = thread_hits[tid];
        const bool avx = ablation_.enable_avx512;

        for (size_t idx = static_cast<size_t>(tid); idx < entry_indices.size(); idx += static_cast<size_t>(nt)) {
            uint32_t eidx = entry_indices[idx];
            if (eidx >= cat_header_->num_entries) continue;
            const EntryDir& ed = entry_dir_[eidx];
            if (ed.hetatm_sum_count == 0) continue;

            // Catalog-level filter: check if entry has any non-buffer drug-like ligand >= min_ligand_heavy
            bool has_qual_lig = false;
            for (uint16_t h = 0; h < ed.hetatm_sum_count; ++h) {
                const auto& hs = hetatm_sum_[ed.hetatm_sum_offset + h];
                if (!hs.is_buffer_ion && hs.heavy_atom_count >= min_ligand_heavy) {
                    has_qual_lig = true;
                    break;
                }
            }
            if (!has_qual_lig) continue;

            // Read receptor heavy + HETATM (skip waters, B-factor, AuxCols, Anisotrop!)
            DecodedAtoms atoms;
            read_entry(eidx, COL_ALL_HEAVY, atoms, true, false, &lt);

            uint64_t tf0 = now_ns();

            // Collect receptor heavy atoms (model 1, primary altloc, group_PDB == ATOM, element != H/D)
            std::vector<double> rx, ry, rz;
            std::vector<uint64_t> r_res_key;
            rx.reserve(atoms.num_atoms); ry.reserve(atoms.num_atoms); rz.reserve(atoms.num_atoms);
            r_res_key.reserve(atoms.num_atoms);

            // Group non-buffer ligand heavy atoms by (chain_local_idx, comp_dict_id) — exact Q6 spec parity!
            struct LigGroup {
                uint16_t chain_idx;
                int32_t seq_id;
                uint16_t comp_id;
                std::vector<double> lx, ly, lz;
            };
            std::unordered_map<uint32_t, LigGroup> ligands;

            for (uint32_t i = 0; i < atoms.num_atoms; ++i) {
                if (atoms.model_num[i] != 1) continue;
                if (!atoms.is_primary_alt.empty() && atoms.is_primary_alt[i] == 0) continue;
                const std::string& elem = atoms.dict.elements[atoms.elem_dict_id[i]];
                if (elem == "H" || elem == "D") continue;

                if (atoms.group_pdb[i] == 0) {
                    rx.push_back(atoms.x[i]);
                    ry.push_back(atoms.y[i]);
                    rz.push_back(atoms.z[i]);
                    int32_t seqv = (atoms.label_seq_id[i] != kNullDateDays && atoms.label_seq_id[i] >= 0)
                                   ? atoms.label_seq_id[i] : atoms.auth_seq_id[i];
                    uint64_t rk = (static_cast<uint64_t>(atoms.chain_local_idx[i]) << 32) | static_cast<uint32_t>(seqv);
                    r_res_key.push_back(rk);
                } else {
                    const std::string& comp = atoms.dict.comp_ids[atoms.comp_dict_id[i]];
                    if (is_crystallization_buffer_ccd(comp)) continue;
                    uint32_t lkey = (static_cast<uint32_t>(atoms.chain_local_idx[i]) << 16) |
                                    static_cast<uint32_t>(atoms.comp_dict_id[i]);
                    auto& lg = ligands[lkey];
                    if (lg.lx.empty()) {
                        lg.chain_idx = atoms.chain_local_idx[i];
                        lg.seq_id = atoms.auth_seq_id[i];
                        lg.comp_id = atoms.comp_dict_id[i];
                    }
                    lg.lx.push_back(atoms.x[i]);
                    lg.ly.push_back(atoms.y[i]);
                    lg.lz.push_back(atoms.z[i]);
                }
            }
            if (rx.empty() || ligands.empty()) { lt.t_filter_ns += (now_ns() - tf0); continue; }

            SpatialHashGrid3D grid;
            grid.build(rx.data(), ry.data(), rz.data(), static_cast<uint32_t>(rx.size()), radius);

            std::vector<std::pair<uint32_t, uint32_t>> pairs;
            for (const auto& kv : ligands) {
                const auto& lg = kv.second;
                if (lg.lx.size() < min_ligand_heavy) continue;
                pairs.clear();
                grid.find_pairs_within(lg.lx.data(), lg.ly.data(), lg.lz.data(),
                                       static_cast<uint32_t>(lg.lx.size()), radius, true, pairs, avx);
                if (pairs.empty()) continue;

                std::unordered_set<uint64_t> pkt_res;
                std::unordered_set<uint32_t> pkt_atoms, buried_lig;
                for (const auto& pr : pairs) {
                    pkt_atoms.insert(pr.first);
                    pkt_res.insert(r_res_key[pr.first]);
                    buried_lig.insert(pr.second);
                }
                Q6PocketHit hit;
                hit.entry_idx = eidx;
                hit.pdb_id = ed.pdb_id;
                hit.ligand_comp_id = atoms.dict.comp_ids[lg.comp_id];
                hit.ligand_chain = (lg.chain_idx < atoms.dict.label_asyms.size())
                                   ? atoms.dict.label_asyms[lg.chain_idx] : "";
                hit.ligand_seq_id = lg.seq_id;
                hit.pocket_residue_count = static_cast<uint32_t>(pkt_res.size());
                hit.pocket_atom_count = static_cast<uint32_t>(pkt_atoms.size());
                hit.buried_ligand_atoms = static_cast<uint32_t>(buried_lig.size());
                out.push_back(std::move(hit));
            }
            lt.t_filter_ns += (now_ns() - tf0);
        }
    };

    if (nt <= 1) {
        worker(0);
    } else {
        std::vector<std::thread> ths;
        for (int t = 0; t < nt; ++t) ths.emplace_back(worker, t);
        for (auto& th : ths) th.join();
    }

    std::vector<Q6PocketHit> merged;
    for (int t = 0; t < nt; ++t) {
        merged.insert(merged.end(), std::make_move_iterator(thread_hits[t].begin()),
                      std::make_move_iterator(thread_hits[t].end()));
        if (timers) timers->add(thread_timers[t]);
    }
    return merged;
}

std::vector<NCIHit> MolStoreEngine::query_q7_typed_nci(
    const std::vector<uint32_t>& entry_indices, int num_threads, PhaseTimers* timers) const {

    int nt = std::max(1, std::min<int>(num_threads, static_cast<int>(entry_indices.size())));
    std::vector<std::vector<NCIHit>> thread_hits(nt);
    std::vector<PhaseTimers> thread_timers(nt);

    auto worker = [&](int tid) {
        PhaseTimers& lt = thread_timers[tid];
        auto& out = thread_hits[tid];
        const bool avx = ablation_.enable_avx512;

        for (size_t idx = static_cast<size_t>(tid); idx < entry_indices.size(); idx += static_cast<size_t>(nt)) {
            uint32_t eidx = entry_indices[idx];
            if (eidx >= cat_header_->num_entries) continue;
            if (entry_dir_[eidx].num_chains < 2) continue;

            DecodedAtoms atoms;
            read_entry(eidx, COL_TIER0_COORDS | COL_TIER1_COORDS | COL_TIER2_COORDS, atoms, true, false, &lt);
            uint64_t tf0 = now_ns();

            // Exact Q7 NCI definitions matching bench/config.py & bench/queries_spec.py 100%!
            struct AtomSubset {
                std::vector<double> x, y, z;
                std::vector<uint16_t> chain;
                std::vector<int32_t> seq;
                std::vector<uint32_t> orig_idx;
            };
            AtomSubset donor, acceptor, pos_chg, neg_chg, cys_sg;

            struct RingAcc {
                uint16_t chain; int32_t seq;
                double sx = 0, sy = 0, sz = 0; int cnt = 0;
            };
            std::unordered_map<uint64_t, RingAcc> rings;
            std::unordered_set<uint16_t> chains_seen;

            auto is_hbond_donor = [](const std::string& comp, const std::string& an) -> bool {
                if (an == "N") return true;
                if (comp == "ARG") return an == "NE" || an == "NH1" || an == "NH2";
                if (comp == "ASN") return an == "ND2";
                if (comp == "GLN") return an == "NE2";
                if (comp == "HIS") return an == "ND1" || an == "NE2";
                if (comp == "LYS") return an == "NZ";
                if (comp == "SER") return an == "OG";
                if (comp == "THR") return an == "OG1";
                if (comp == "TRP") return an == "NE1";
                if (comp == "TYR") return an == "OH";
                return false;
            };
            auto is_hbond_acceptor = [](const std::string& comp, const std::string& an) -> bool {
                if (an == "O" || an == "OXT") return true;
                if (comp == "ASN") return an == "OD1";
                if (comp == "ASP") return an == "OD1" || an == "OD2";
                if (comp == "GLN") return an == "OE1";
                if (comp == "GLU") return an == "OE1" || an == "OE2";
                if (comp == "HIS") return an == "ND1" || an == "NE2";
                if (comp == "SER") return an == "OG";
                if (comp == "THR") return an == "OG1";
                if (comp == "TYR") return an == "OH";
                return false;
            };

            for (uint32_t i = 0; i < atoms.num_atoms; ++i) {
                if (atoms.model_num[i] != 1 || atoms.group_pdb[i] != 0) continue;
                if (!atoms.is_primary_alt.empty() && atoms.is_primary_alt[i] == 0) continue;
                const std::string& elem = atoms.dict.elements[atoms.elem_dict_id[i]];
                if (elem == "H" || elem == "D") continue;

                const std::string& aname = atoms.dict.atom_ids[atoms.atom_dict_id[i]];
                const std::string& comp = atoms.dict.comp_ids[atoms.comp_dict_id[i]];
                uint16_t ch = atoms.chain_local_idx[i];
                int32_t sq = (atoms.label_seq_id[i] != kNullDateDays && atoms.label_seq_id[i] >= 0)
                             ? atoms.label_seq_id[i] : atoms.auth_seq_id[i];
                chains_seen.insert(ch);

                if (is_hbond_donor(comp, aname)) {
                    donor.x.push_back(atoms.x[i]); donor.y.push_back(atoms.y[i]); donor.z.push_back(atoms.z[i]);
                    donor.chain.push_back(ch); donor.seq.push_back(sq); donor.orig_idx.push_back(i);
                }
                if (is_hbond_acceptor(comp, aname)) {
                    acceptor.x.push_back(atoms.x[i]); acceptor.y.push_back(atoms.y[i]); acceptor.z.push_back(atoms.z[i]);
                    acceptor.chain.push_back(ch); acceptor.seq.push_back(sq); acceptor.orig_idx.push_back(i);
                }
                if ((comp == "ARG" && (aname == "NH1" || aname == "NH2" || aname == "NE")) ||
                    (comp == "LYS" && aname == "NZ") ||
                    (comp == "HIS" && (aname == "ND1" || aname == "NE2"))) {
                    pos_chg.x.push_back(atoms.x[i]); pos_chg.y.push_back(atoms.y[i]); pos_chg.z.push_back(atoms.z[i]);
                    pos_chg.chain.push_back(ch); pos_chg.seq.push_back(sq);
                }
                if ((comp == "ASP" && (aname == "OD1" || aname == "OD2")) ||
                    (comp == "GLU" && (aname == "OE1" || aname == "OE2"))) {
                    neg_chg.x.push_back(atoms.x[i]); neg_chg.y.push_back(atoms.y[i]); neg_chg.z.push_back(atoms.z[i]);
                    neg_chg.chain.push_back(ch); neg_chg.seq.push_back(sq);
                }
                if (comp == "CYS" && aname == "SG") {
                    cys_sg.x.push_back(atoms.x[i]); cys_sg.y.push_back(atoms.y[i]); cys_sg.z.push_back(atoms.z[i]);
                    cys_sg.chain.push_back(ch); cys_sg.seq.push_back(sq);
                }

                uint64_t rbase = (static_cast<uint64_t>(ch) << 34) | (static_cast<uint64_t>(static_cast<uint32_t>(sq)) << 2);
                if ((comp == "PHE" || comp == "TYR") &&
                    (aname == "CG" || aname == "CD1" || aname == "CD2" || aname == "CE1" || aname == "CE2" || aname == "CZ")) {
                    auto& r = rings[rbase];
                    r.chain = ch; r.seq = sq; r.sx += atoms.x[i]; r.sy += atoms.y[i]; r.sz += atoms.z[i]; r.cnt++;
                } else if (comp == "HIS" &&
                    (aname == "CG" || aname == "ND1" || aname == "CD2" || aname == "CE1" || aname == "NE2")) {
                    auto& r = rings[rbase];
                    r.chain = ch; r.seq = sq; r.sx += atoms.x[i]; r.sy += atoms.y[i]; r.sz += atoms.z[i]; r.cnt++;
                } else if (comp == "TRP") {
                    // TRP has 2 distinct aromatic rings (exact match to bench/config.py AROMATIC_RING_ATOMS!)
                    if (aname == "CG" || aname == "CD1" || aname == "NE1" || aname == "CE2" || aname == "CD2") {
                        auto& r = rings[rbase | 0u];
                        r.chain = ch; r.seq = sq; r.sx += atoms.x[i]; r.sy += atoms.y[i]; r.sz += atoms.z[i]; r.cnt++;
                    }
                    if (aname == "CD2" || aname == "CE2" || aname == "CE3" || aname == "CZ2" || aname == "CZ3" || aname == "CH2") {
                        auto& r = rings[rbase | 1u];
                        r.chain = ch; r.seq = sq; r.sx += atoms.x[i]; r.sy += atoms.y[i]; r.sz += atoms.z[i]; r.cnt++;
                    }
                }
            }
            if (chains_seen.size() < 2) { lt.t_filter_ns += (now_ns() - tf0); continue; }

            std::vector<std::pair<uint32_t, uint32_t>> pairs;
            // 1. Salt bridges (<= 4.0 A, deduped per unordered residue pair!)
            if (!pos_chg.x.empty() && !neg_chg.x.empty()) {
                SpatialHashGrid3D g;
                g.build(pos_chg.x.data(), pos_chg.y.data(), pos_chg.z.data(), static_cast<uint32_t>(pos_chg.x.size()), 4.0);
                pairs.clear();
                g.find_pairs_within(neg_chg.x.data(), neg_chg.y.data(), neg_chg.z.data(),
                                    static_cast<uint32_t>(neg_chg.x.size()), 4.0, false, pairs, avx);
                std::unordered_set<uint64_t> sb_seen;
                for (auto [a, b] : pairs) {
                    if (pos_chg.chain[a] == neg_chg.chain[b]) continue;
                    uint64_t k1 = (static_cast<uint64_t>(pos_chg.chain[a]) << 32) | static_cast<uint32_t>(pos_chg.seq[a]);
                    uint64_t k2 = (static_cast<uint64_t>(neg_chg.chain[b]) << 32) | static_cast<uint32_t>(neg_chg.seq[b]);
                    if (k1 > k2) std::swap(k1, k2);
                    uint64_t pk = k1 ^ (k2 * 0x9e3779b97f4a7c15ULL);
                    if (sb_seen.insert(pk).second) {
                        double d = std::hypot(pos_chg.x[a] - neg_chg.x[b], pos_chg.y[a] - neg_chg.y[b], pos_chg.z[a] - neg_chg.z[b]);
                        out.push_back({eidx, NCIType::SALT_BRIDGE, pos_chg.chain[a], neg_chg.chain[b],
                                       pos_chg.seq[a], neg_chg.seq[b], static_cast<float>(d)});
                    }
                }
            }
            // 2. Cross-chain H-bonds (donor-acceptor <= 3.5 A, deduped per unordered atom-index pair!)
            if (!donor.x.empty() && !acceptor.x.empty()) {
                SpatialHashGrid3D g;
                g.build(acceptor.x.data(), acceptor.y.data(), acceptor.z.data(), static_cast<uint32_t>(acceptor.x.size()), 3.5);
                pairs.clear();
                g.find_pairs_within(donor.x.data(), donor.y.data(), donor.z.data(),
                                    static_cast<uint32_t>(donor.x.size()), 3.5, false, pairs, avx);
                std::unordered_set<uint64_t> hb_seen;
                for (auto [acc_i, don_i] : pairs) {
                    if (donor.chain[don_i] == acceptor.chain[acc_i]) continue;
                    uint32_t u = donor.orig_idx[don_i], v = acceptor.orig_idx[acc_i];
                    if (u > v) std::swap(u, v);
                    uint64_t pk = (static_cast<uint64_t>(u) << 32) | v;
                    if (hb_seen.insert(pk).second) {
                        double d = std::hypot(donor.x[don_i] - acceptor.x[acc_i], donor.y[don_i] - acceptor.y[acc_i], donor.z[don_i] - acceptor.z[acc_i]);
                        out.push_back({eidx, NCIType::HBOND, donor.chain[don_i], acceptor.chain[acc_i],
                                       donor.seq[don_i], acceptor.seq[acc_i], static_cast<float>(d)});
                    }
                }
            }
            // 3. Disulfide bonds (<= 2.40 A)
            if (cys_sg.x.size() >= 2) {
                SpatialHashGrid3D g;
                g.build(cys_sg.x.data(), cys_sg.y.data(), cys_sg.z.data(), static_cast<uint32_t>(cys_sg.x.size()), 2.40);
                pairs.clear();
                g.self_join_within(2.40, false, pairs, avx);
                for (auto [a, b] : pairs) {
                    if (cys_sg.chain[a] == cys_sg.chain[b]) continue;
                    double d = std::hypot(cys_sg.x[a] - cys_sg.x[b], cys_sg.y[a] - cys_sg.y[b], cys_sg.z[a] - cys_sg.z[b]);
                    out.push_back({eidx, NCIType::DISULFIDE, cys_sg.chain[a], cys_sg.chain[b],
                                   cys_sg.seq[a], cys_sg.seq[b], static_cast<float>(d)});
                }
            }
            // 4. Pi-pi stacking (<= 5.5 A, >= 4 resolved ring atoms!)
            if (rings.size() >= 2) {
                AtomSubset rc;
                for (const auto& kv : rings) {
                    if (kv.second.cnt < 4) continue;
                    double inv = 1.0 / kv.second.cnt;
                    rc.x.push_back(kv.second.sx * inv);
                    rc.y.push_back(kv.second.sy * inv);
                    rc.z.push_back(kv.second.sz * inv);
                    rc.chain.push_back(kv.second.chain);
                    rc.seq.push_back(kv.second.seq);
                }
                if (rc.x.size() >= 2) {
                    SpatialHashGrid3D g;
                    g.build(rc.x.data(), rc.y.data(), rc.z.data(), static_cast<uint32_t>(rc.x.size()), 5.5);
                    pairs.clear();
                    g.self_join_within(5.5, false, pairs, avx);
                    for (auto [a, b] : pairs) {
                        if (rc.chain[a] == rc.chain[b]) continue;
                        double d = std::hypot(rc.x[a] - rc.x[b], rc.y[a] - rc.y[b], rc.z[a] - rc.z[b]);
                        out.push_back({eidx, NCIType::PI_PI, rc.chain[a], rc.chain[b],
                                       rc.seq[a], rc.seq[b], static_cast<float>(d)});
                    }
                }
            }
            lt.t_filter_ns += (now_ns() - tf0);
        }
    };

    if (nt <= 1) worker(0);
    else {
        std::vector<std::thread> ths;
        for (int t = 0; t < nt; ++t) ths.emplace_back(worker, t);
        for (auto& th : ths) th.join();
    }

    std::vector<NCIHit> merged;
    for (int t = 0; t < nt; ++t) {
        merged.insert(merged.end(), thread_hits[t].begin(), thread_hits[t].end());
        if (timers) timers->add(thread_timers[t]);
    }
    return merged;
}

// Q8: Mega-Complex 25 A Spherical Sub-Volume Crop (with Tier-B 3D Morton tile pruning + SE(3) T_k^-1 pushdown!)
Q8SphereResult MolStoreEngine::query_q8_sphere_crop(
    uint32_t entry_idx, int32_t asm_local_idx,
    double qx, double qy, double qz, double radius,
    PhaseTimers* timers,
    bool include_atom_identity) const {

    Q8SphereResult res;
    const EntryDir& ed = entry_dir_[entry_idx];
    res.entry_idx = entry_idx;
    res.pdb_id = ed.pdb_id;
    res.tiles_total = ed.num_tiles;
    res.tiles_scanned = 0;
    const uint32_t qmask = COL_ALL_HEAVY | COL_WATER | (include_atom_identity ? COL_AUX_FULL : 0u);

    // Asymmetric unit query (model 1 only, matching canonical Q8 spec & all baselines)
    if (asm_local_idx < 0 || ed.asm_spec_count == 0) {
        PhaseTimers local_t;
        DecodedAtoms hit;
        read_entry_ball(entry_idx, qx, qy, qz, radius, qmask, hit, &local_t);
        res.tiles_scanned = static_cast<uint32_t>(local_t.tiles_total - local_t.tiles_pruned);
        if (ed.num_models <= 1 && (hit.num_atoms == 0 || hit.model_num[0] == 1)) {
            res.atoms_found = hit.num_atoms;
            res.x = std::move(hit.x); res.y = std::move(hit.y); res.z = std::move(hit.z);
            res.chain_idx = std::move(hit.chain_local_idx);
            res.auth_seq_id = std::move(hit.auth_seq_id);
            if (include_atom_identity) {
                res.asm_inst_idx.assign(res.atoms_found, 0u);
                res.asm_copy_id.assign(res.atoms_found, 0u);
                res.orig_row_idx = std::move(hit.orig_row_idx);
            }
        } else {
            uint64_t tf0 = timers ? now_ns() : 0;
            res.x.reserve(hit.num_atoms); res.y.reserve(hit.num_atoms); res.z.reserve(hit.num_atoms);
            res.chain_idx.reserve(hit.num_atoms); res.auth_seq_id.reserve(hit.num_atoms);
            if (include_atom_identity) {
                res.asm_inst_idx.reserve(hit.num_atoms);
                res.asm_copy_id.reserve(hit.num_atoms);
                res.orig_row_idx.reserve(hit.num_atoms);
            }
            for (uint32_t i = 0; i < hit.num_atoms; ++i) {
                if (hit.model_num[i] != 1) continue;
                res.x.push_back(hit.x[i]); res.y.push_back(hit.y[i]); res.z.push_back(hit.z[i]);
                res.chain_idx.push_back(hit.chain_local_idx[i]);
                res.auth_seq_id.push_back(hit.auth_seq_id[i]);
                if (include_atom_identity) {
                    res.asm_inst_idx.push_back(0u);
                    res.asm_copy_id.push_back(0u);
                    res.orig_row_idx.push_back(i < hit.orig_row_idx.size() ? hit.orig_row_idx[i] : i);
                }
            }
            res.atoms_found = static_cast<uint32_t>(res.x.size());
            local_t.atoms_emitted = res.atoms_found;
            if (timers) local_t.t_filter_ns += (now_ns() - tf0);
        }
        if (timers) timers->add(local_t);
        return res;
    }

    // Biological assembly query using SE(3) T_k^{-1} Inverse-Transform Pushdown!
    const AsmSpec& spec = asm_specs_[ed.asm_spec_offset + static_cast<uint32_t>(asm_local_idx)];
    const AsmInstance* insts = asm_instances_ + spec.instance_offset;
    const ChainMeta* cmeta = chains_ + ed.chain_meta_offset;
    const SymOp* ops = sym_ops_ + ed.sym_op_offset;

    auto survivors = prune_instances_ball_pushdown(
        insts, spec.instance_count, cmeta, ed.num_chains, ops,
        qx, qy, qz, radius, ablation_.enable_morton_and_se3_pushdown, timers);

    if (survivors.empty()) {
        res.atoms_found = 0;
        return res;
    }

    const double r2 = radius * radius;
    const double r_safe = radius * 1.001 + 0.05;
    const double r2_safe = r_safe * r_safe;

    // Group surviving instances by chain (or evaluate tiles selectively for Tier-B!)
    if (entry_tier(ed) == TierFlag::TIER_A_MICRO) {
        DecodedAtoms asym;
        read_entry(entry_idx, qmask, asym, true, false, timers);
        uint16_t m1 = asym.num_atoms > 0 ? asym.model_num[0] : 1;
        uint64_t tf0 = timers ? now_ns() : 0;

        // Index asym atoms by chain
        std::vector<std::vector<uint32_t>> by_chain(ed.num_chains);
        for (uint32_t i = 0; i < asym.num_atoms; ++i) {
            if (spec.model_policy == 0 && asym.model_num[i] != m1) continue;
            by_chain[asym.chain_local_idx[i]].push_back(i);
        }

        for (const auto& si : survivors) {
            double pqx = si.pushed_q[0], pqy = si.pushed_q[1], pqz = si.pushed_q[2];
            const bool can_prefilter = si.T_k.is_orthogonal;
            const uint32_t cpy_id = insts[si.inst_idx].copy_id;
            for (uint32_t a : by_chain[si.chain_local_idx]) {
                if (can_prefilter) {
                    double dx = asym.x[a] - pqx, dy = asym.y[a] - pqy, dz = asym.z[a] - pqz;
                    if (dx * dx + dy * dy + dz * dz > r2_safe) continue;
                }
                double ox, oy, oz;
                si.T_k.apply(asym.x[a], asym.y[a], asym.z[a], ox, oy, oz);
                double adx = ox - qx, ady = oy - qy, adz = oz - qz;
                if (adx * adx + ady * ady + adz * adz <= r2) {
                    res.x.push_back(ox); res.y.push_back(oy); res.z.push_back(oz);
                    res.chain_idx.push_back(si.chain_local_idx);
                    res.auth_seq_id.push_back(asym.auth_seq_id[a]);
                    if (include_atom_identity) {
                        res.asm_inst_idx.push_back(si.inst_idx);
                        res.asm_copy_id.push_back(cpy_id);
                        res.orig_row_idx.push_back(a < asym.orig_row_idx.size() ? asym.orig_row_idx[a] : a);
                    }
                }
            }
        }
        if (timers) timers->t_filter_ns += (now_ns() - tf0);
    } else {
        // Tier-B mega-complex + SE(3) pushdown: ONLY read tiles whose AABB intersects ANY pushed query q_k!
        TierBHeader thdr{};
        std::vector<SpatialTileDir> tiles;
        LocalDict shared_dict;
        read_tier_b_tile_dirs(entry_idx, thdr, tiles, shared_dict, timers);
        int fd = tier_b_fds_[ed.container_id];
        uint16_t first_model = 1;
        bool have_first_model = (ed.num_models <= 1);

        for (size_t ti = 0; ti < tiles.size(); ++ti) {
            const auto& t = tiles[ti];
            if (timers) timers->tiles_total++;

            // Find which surviving instances hit this tile
            std::vector<const SurvivingInstance*> tile_insts;
            AABB3D tbox;
            std::memcpy(tbox.min_v, t.aabb_min, 12);
            std::memcpy(tbox.max_v, t.aabb_max, 12);

            for (const auto& si : survivors) {
                if (ablation_.enable_morton_and_se3_pushdown) {
                    if ((t.chain_bitmap & (1ULL << (si.chain_local_idx & 63u))) == 0) continue;
                    if (si.T_k.is_orthogonal &&
                        tbox.min_dist_sq_to_point(si.pushed_q[0], si.pushed_q[1], si.pushed_q[2]) > r2_safe) continue;
                }
                tile_insts.push_back(&si);
            }
            if (tile_insts.empty()) {
                if (timers) timers->tiles_pruned++;
                continue;
            }
            res.tiles_scanned++;

            std::vector<uint8_t> tbuf(t.tile_length);
            pread_exact(fd, tbuf.data(), t.tile_length, t.tile_file_offset, timers);
            DecodedAtoms td;
            decode_frame_buffer(tbuf.data(), tbuf.size(), entry_idx, qmask, &shared_dict, true, td, timers);
            if (!have_first_model && td.num_atoms > 0) {
                first_model = *std::min_element(td.model_num.begin(), td.model_num.end());
                have_first_model = true;
            }

            uint64_t tf0 = timers ? now_ns() : 0;
            for (const auto* sip : tile_insts) {
                double pqx = sip->pushed_q[0], pqy = sip->pushed_q[1], pqz = sip->pushed_q[2];
                const bool can_prefilter = sip->T_k.is_orthogonal;
                const uint32_t cpy_id = insts[sip->inst_idx].copy_id;
                for (uint32_t a = 0; a < td.num_atoms; ++a) {
                    if (td.chain_local_idx[a] != sip->chain_local_idx) continue;
                    if (spec.model_policy == 0 && ed.num_models > 1 && td.model_num[a] != first_model) continue;
                    if (can_prefilter) {
                        double dx = td.x[a] - pqx, dy = td.y[a] - pqy, dz = td.z[a] - pqz;
                        if (dx * dx + dy * dy + dz * dz > r2_safe) continue;
                    }
                    double ox, oy, oz;
                    sip->T_k.apply(td.x[a], td.y[a], td.z[a], ox, oy, oz);
                    double adx = ox - qx, ady = oy - qy, adz = oz - qz;
                    if (adx * adx + ady * ady + adz * adz <= r2) {
                        res.x.push_back(ox); res.y.push_back(oy); res.z.push_back(oz);
                        res.chain_idx.push_back(sip->chain_local_idx);
                        res.auth_seq_id.push_back(td.auth_seq_id[a]);
                        if (include_atom_identity) {
                            res.asm_inst_idx.push_back(sip->inst_idx);
                            res.asm_copy_id.push_back(cpy_id);
                            res.orig_row_idx.push_back(a < td.orig_row_idx.size() ? td.orig_row_idx[a] : a);
                        }
                    }
                }
            }
            if (timers) timers->t_filter_ns += (now_ns() - tf0);
        }
    }

    res.atoms_found = static_cast<uint32_t>(res.x.size());
    if (timers) timers->atoms_emitted += res.atoms_found;
    return res;
}

// Q9: Assembly Contact Qualification (Coarse-to-Fine Tier-0 CA -> Heavy + SE(3) AABB + Orbit Pruning!)
std::vector<Q9AssemblyContactRow> MolStoreEngine::query_q9_assembly_contacts(
    const std::vector<uint32_t>& entry_indices,
    uint32_t min_instances, uint32_t max_instances, uint32_t max_total_res,
    uint32_t min_ca_contacts, double ca_cutoff, double heavy_cutoff,
    int num_threads, PhaseTimers* timers) const {

    int nt = std::max(1, std::min<int>(num_threads, static_cast<int>(entry_indices.size())));
    std::vector<std::vector<Q9AssemblyContactRow>> thread_rows(nt);
    std::vector<PhaseTimers> thread_timers(nt);

    auto worker = [&](int tid) {
        PhaseTimers& lt = thread_timers[tid];
        auto& out = thread_rows[tid];
        const bool avx = ablation_.enable_avx512;

        for (size_t idx = static_cast<size_t>(tid); idx < entry_indices.size(); idx += static_cast<size_t>(nt)) {
            uint32_t eidx = entry_indices[idx];
            if (eidx >= cat_header_->num_entries) continue;
            const EntryDir& ed = entry_dir_[eidx];
            if (ed.asm_spec_count == 0) continue;

            const AsmSpec& spec = asm_specs_[ed.asm_spec_offset]; // primary assembly 1
            const AsmInstance* all_insts = asm_instances_ + spec.instance_offset;
            const ChainMeta* cmeta = chains_ + ed.chain_meta_offset;
            const SymOp* ops = sym_ops_ + ed.sym_op_offset;

            // Restrict Q9 instances to polymer chains (resolved_res_count > 0) for 100% cross-engine parity!
            std::vector<AsmInstance> poly_insts;
            poly_insts.reserve(spec.instance_count);
            uint32_t poly_total_res = 0;
            for (uint32_t k = 0; k < spec.instance_count; ++k) {
                uint16_t ci = all_insts[k].chain_local_idx;
                if (ci < ed.num_chains && cmeta[ci].resolved_res_count > 0) {
                    poly_insts.push_back(all_insts[k]);
                    poly_total_res += cmeta[ci].resolved_res_count;
                }
            }
            const uint32_t n_poly_inst = static_cast<uint32_t>(poly_insts.size());
            if (n_poly_inst < min_instances || n_poly_inst > max_instances) continue;
            if (poly_total_res > max_total_res) continue;

            // Step 1: In-RAM SE(3) AABB overlap + Point-Group Orbit Pruning BEFORE any disk I/O!
            auto cands = prune_inter_instance_pairs(
                poly_insts.data(), n_poly_inst, cmeta, ed.num_chains, ops,
                ca_cutoff,
                ablation_.enable_morton_and_se3_pushdown,
                ablation_.enable_morton_and_se3_pushdown && ablation_.enable_orbit_pruning,
                &lt);

            if (cands.empty()) {
                out.push_back({eidx, ed.pdb_id, n_poly_inst, poly_total_res, 0, false});
                continue;
            }

            // Step 2: Coarse Stage — partial pread of Tier-0 CA atoms ONLY!
            DecodedAtoms t0;
            read_entry(eidx, COL_TIER0_COORDS, t0, true, false, &lt);

            uint64_t tf0 = now_ns();
            struct ChainCoords { std::vector<double> x, y, z; };
            std::vector<ChainCoords> ca_by_chain(ed.num_chains);
            for (uint32_t i = 0; i < t0.num_atoms; ++i) {
                if (t0.model_num[i] != 1) continue;
                if (!t0.is_primary_alt.empty() && t0.is_primary_alt[i] == 0) continue;
                if (t0.dict.atom_ids[t0.atom_dict_id[i]] != "CA") continue;
                uint16_t ci = t0.chain_local_idx[i];
                if (ci < ed.num_chains) {
                    ca_by_chain[ci].x.push_back(t0.x[i]);
                    ca_by_chain[ci].y.push_back(t0.y[i]);
                    ca_by_chain[ci].z.push_back(t0.z[i]);
                }
            }

            // Check >= min_ca_contacts PER INDIVIDUAL ORBIT PAIR (exact parse_cifs_gemmi semantics!)
            std::vector<std::unique_ptr<SpatialHashGrid3D>> ca_grids(ed.num_chains);
            uint32_t max_pair_ca = 0;
            std::vector<size_t> ca_passing_cands;
            std::vector<double> tx, ty, tz;

            for (size_t ci_idx = 0; ci_idx < cands.size(); ++ci_idx) {
                const auto& cand = cands[ci_idx];
                const auto& A = ca_by_chain[cand.chain_i];
                const auto& B = ca_by_chain[cand.chain_j];
                if (A.x.empty() || B.x.empty()) continue;

                if (!ca_grids[cand.chain_i]) {
                    ca_grids[cand.chain_i] = std::make_unique<SpatialHashGrid3D>();
                    ca_grids[cand.chain_i]->build(A.x.data(), A.y.data(), A.z.data(),
                                                  static_cast<uint32_t>(A.x.size()), ca_cutoff);
                }

                uint32_t nb = static_cast<uint32_t>(B.x.size());
                tx.resize(nb); ty.resize(nb); tz.resize(nb);
                cand.rel_T_ij.apply_batch_f64(B.x.data(), B.y.data(), B.z.data(),
                                              tx.data(), ty.data(), tz.data(), nb, avx);

                uint32_t cnt = ca_grids[cand.chain_i]->count_pairs_early_exit(
                    tx.data(), ty.data(), tz.data(), nb, ca_cutoff, true, min_ca_contacts, avx);
                if (cnt > max_pair_ca) max_pair_ca = cnt;
                if (cnt >= min_ca_contacts) {
                    ca_passing_cands.push_back(ci_idx);
                }
            }
            lt.t_filter_ns += (now_ns() - tf0);

            if (ca_passing_cands.empty()) {
                out.push_back({eidx, ed.pdb_id, n_poly_inst, poly_total_res, max_pair_ca, false});
                continue;
            }

            // Step 3: Fine Stage — ONLY decode Tier-1/2 heavy atoms for entries passing coarse CA filter!
            DecodedAtoms heavy;
            read_entry(eidx, COL_TIER0_COORDS | COL_TIER1_COORDS | COL_TIER2_COORDS, heavy, true, false, &lt);

            uint64_t tf1 = now_ns();
            std::vector<ChainCoords> h_by_chain(ed.num_chains);
            for (uint32_t i = 0; i < heavy.num_atoms; ++i) {
                if (heavy.model_num[i] != 1 || heavy.group_pdb[i] != 0) continue;
                if (!heavy.is_primary_alt.empty() && heavy.is_primary_alt[i] == 0) continue;
                const std::string& el = heavy.dict.elements[heavy.elem_dict_id[i]];
                if (el == "H" || el == "D") continue;
                uint16_t ci = heavy.chain_local_idx[i];
                if (ci < ed.num_chains) {
                    h_by_chain[ci].x.push_back(heavy.x[i]);
                    h_by_chain[ci].y.push_back(heavy.y[i]);
                    h_by_chain[ci].z.push_back(heavy.z[i]);
                }
            }

            bool has_heavy = false;
            std::vector<std::unique_ptr<SpatialHashGrid3D>> h_grids(ed.num_chains);
            for (size_t ci_idx : ca_passing_cands) {
                const auto& cand = cands[ci_idx];
                const auto& A = h_by_chain[cand.chain_i];
                const auto& B = h_by_chain[cand.chain_j];
                if (A.x.empty() || B.x.empty()) continue;
                if (!h_grids[cand.chain_i]) {
                    h_grids[cand.chain_i] = std::make_unique<SpatialHashGrid3D>();
                    h_grids[cand.chain_i]->build(A.x.data(), A.y.data(), A.z.data(),
                                                 static_cast<uint32_t>(A.x.size()), heavy_cutoff);
                }
                uint32_t nb = static_cast<uint32_t>(B.x.size());
                tx.resize(nb); ty.resize(nb); tz.resize(nb);
                cand.rel_T_ij.apply_batch_f64(B.x.data(), B.y.data(), B.z.data(),
                                              tx.data(), ty.data(), tz.data(), nb, avx);
                if (h_grids[cand.chain_i]->count_pairs_early_exit(
                        tx.data(), ty.data(), tz.data(), nb, heavy_cutoff, true, 1, avx) >= 1) {
                    has_heavy = true;
                    break;
                }
            }
            lt.t_filter_ns += (now_ns() - tf1);
            out.push_back({eidx, ed.pdb_id, n_poly_inst, poly_total_res, max_pair_ca, has_heavy});
        }
    };

    if (nt <= 1) worker(0);
    else {
        std::vector<std::thread> ths;
        for (int t = 0; t < nt; ++t) ths.emplace_back(worker, t);
        for (auto& th : ths) th.join();
    }

    std::vector<Q9AssemblyContactRow> merged;
    for (int t = 0; t < nt; ++t) {
        merged.insert(merged.end(), std::make_move_iterator(thread_rows[t].begin()),
                      std::make_move_iterator(thread_rows[t].end()));
        if (timers) timers->add(thread_timers[t]);
    }
    return merged;
}

// Q10: Symmetry-Mate Ligand Binding Pocket Query (isolates T_k^-1 inverse-transform pushdown!)
std::vector<Q10SymPocketRow> MolStoreEngine::query_q10_sym_ligand_pockets(
    const std::vector<uint32_t>& entry_indices,
    double radius, uint32_t min_ligand_heavy,
    int num_threads, PhaseTimers* timers) const {

    int nt = std::max(1, std::min<int>(num_threads, static_cast<int>(entry_indices.size())));
    std::vector<std::vector<Q10SymPocketRow>> thread_rows(nt);
    std::vector<PhaseTimers> thread_timers(nt);

    auto worker = [&](int tid) {
        PhaseTimers& lt = thread_timers[tid];
        auto& out = thread_rows[tid];
        const bool avx = ablation_.enable_avx512;

        for (size_t idx = static_cast<size_t>(tid); idx < entry_indices.size(); idx += static_cast<size_t>(nt)) {
            uint32_t eidx = entry_indices[idx];
            if (eidx >= cat_header_->num_entries) continue;
            const EntryDir& ed = entry_dir_[eidx];
            if (ed.asm_spec_count == 0 || ed.hetatm_sum_count == 0) continue;

            const AsmSpec& spec = asm_specs_[ed.asm_spec_offset];
            if (spec.instance_count < 2) continue;

            const AsmInstance* insts = asm_instances_ + spec.instance_offset;
            const ChainMeta* cmeta = chains_ + ed.chain_meta_offset;
            const SymOp* ops = sym_ops_ + ed.sym_op_offset;

            // Identify chains present as an identity instance in assembly 1 (B6 parity!)
            std::vector<uint8_t> in_asm1_id(ed.num_chains, 0);
            bool has_non_id_op = false;
            for (uint32_t k = 0; k < spec.instance_count; ++k) {
                const auto& op = ops[insts[k].oper_local_idx];
                if (op.is_identity) {
                    if (insts[k].chain_local_idx < ed.num_chains) in_asm1_id[insts[k].chain_local_idx] = 1;
                } else {
                    has_non_id_op = true;
                }
            }
            if (!has_non_id_op) continue;

            // Check qualifying non-buffer ligands on assembly1 identity chains BEFORE touching disk!
            std::vector<const HetAtmSummary*> qual_ligs;
            for (uint16_t h = 0; h < ed.hetatm_sum_count; ++h) {
                const auto& hs = hetatm_sum_[ed.hetatm_sum_offset + h];
                if (!hs.is_buffer_ion && hs.heavy_atom_count >= min_ligand_heavy &&
                    hs.chain_local_idx < ed.num_chains && in_asm1_id[hs.chain_local_idx]) {
                    qual_ligs.push_back(&hs);
                }
            }
            if (qual_ligs.empty()) continue;

            // Push ligand AABB through T_k^{-1} for all non-identity symmetry mates
            bool any_sym_mate_possible = false;
            std::vector<std::vector<SurvivingInstance>> lig_surv(qual_ligs.size());
            for (size_t li = 0; li < qual_ligs.size(); ++li) {
                AABB3D lbox;
                std::memcpy(lbox.min_v, qual_ligs[li]->aabb_min, 12);
                std::memcpy(lbox.max_v, qual_ligs[li]->aabb_max, 12);
                lig_surv[li] = prune_instances_box_pushdown(
                    insts, spec.instance_count, cmeta, ed.num_chains, ops,
                    lbox, radius, ablation_.enable_morton_and_se3_pushdown, &lt);
                for (const auto& si : lig_surv[li]) {
                    if (!si.T_k.is_identity) { any_sym_mate_possible = true; break; }
                }
            }
            if (!any_sym_mate_possible) continue;

            // Only now read asymmetric heavy atoms
            DecodedAtoms atoms;
            read_entry(eidx, COL_ALL_HEAVY, atoms, true, false, &lt);

            uint64_t tf0 = now_ns();

            // Index receptor heavy atoms by chain_local_idx (model 1, primary altloc, group_PDB == ATOM)
            struct ChainHeavy { std::vector<double> x, y, z; std::vector<int32_t> seq; };
            std::vector<ChainHeavy> rec_by_chain(ed.num_chains);
            // Group qualifying ligands by (chain_local_idx, comp_dict_id) matching compute_q10_sym_pocket_virtual!
            struct LigGrp { uint16_t ci; uint16_t comp_id; std::vector<double> x, y, z; };
            std::unordered_map<uint32_t, LigGrp> lig_grps;

            for (uint32_t i = 0; i < atoms.num_atoms; ++i) {
                if (atoms.model_num[i] != 1) continue;
                if (!atoms.is_primary_alt.empty() && atoms.is_primary_alt[i] == 0) continue;
                const std::string& el = atoms.dict.elements[atoms.elem_dict_id[i]];
                if (el == "H" || el == "D") continue;
                uint16_t ci = atoms.chain_local_idx[i];
                if (ci >= ed.num_chains) continue;

                if (atoms.group_pdb[i] == 0) {
                    int32_t seqv = (atoms.label_seq_id[i] != kNullDateDays && atoms.label_seq_id[i] >= 0)
                                   ? atoms.label_seq_id[i] : atoms.auth_seq_id[i];
                    rec_by_chain[ci].x.push_back(atoms.x[i]);
                    rec_by_chain[ci].y.push_back(atoms.y[i]);
                    rec_by_chain[ci].z.push_back(atoms.z[i]);
                    rec_by_chain[ci].seq.push_back(seqv);
                } else if (in_asm1_id[ci]) {
                    const std::string& comp = atoms.dict.comp_ids[atoms.comp_dict_id[i]];
                    if (is_crystallization_buffer_ccd(comp)) continue;
                    uint32_t key = (static_cast<uint32_t>(ci) << 16) | atoms.comp_dict_id[i];
                    auto& lg = lig_grps[key];
                    if (lg.x.empty()) { lg.ci = ci; lg.comp_id = atoms.comp_dict_id[i]; }
                    lg.x.push_back(atoms.x[i]); lg.y.push_back(atoms.y[i]); lg.z.push_back(atoms.z[i]);
                }
            }
            std::vector<std::unique_ptr<SpatialHashGrid3D>> grids(ed.num_chains);

            for (const auto& kv : lig_grps) {
                const auto& lg = kv.second;
                if (lg.x.size() < min_ligand_heavy) continue;

                AABB3D lbox = AABB3D::empty();
                for (size_t i = 0; i < lg.x.size(); ++i) lbox.expand(lg.x[i], lg.y[i], lg.z[i]);
                auto surv = prune_instances_box_pushdown(
                    insts, spec.instance_count, cmeta, ed.num_chains, ops,
                    lbox, radius, ablation_.enable_morton_and_se3_pushdown, &lt);

                uint32_t sym_atoms = 0, surv_cnt = 0;
                std::unordered_set<uint64_t> sym_res_set;
                std::vector<double> plx(lg.x.size()), ply(lg.y.size()), plz(lg.z.size());
                std::vector<std::pair<uint32_t, uint32_t>> pairs;

                for (const auto& si : surv) {
                    if (si.T_k.is_identity) continue; // strictly symmetry-generated mates!
                    const auto& ch = rec_by_chain[si.chain_local_idx];
                    if (ch.x.empty()) continue;
                    surv_cnt++;
                    if (!grids[si.chain_local_idx]) {
                        grids[si.chain_local_idx] = std::make_unique<SpatialHashGrid3D>();
                        grids[si.chain_local_idx]->build(ch.x.data(), ch.y.data(), ch.z.data(),
                                                         static_cast<uint32_t>(ch.x.size()), radius);
                    }
                    // Push ligand coords into asymmetric chain frame via T_k^{-1}!
                    si.T_k_inv.apply_batch_f64(lg.x.data(), lg.y.data(), lg.z.data(),
                                               plx.data(), ply.data(), plz.data(),
                                               static_cast<uint32_t>(lg.x.size()), avx);
                    pairs.clear();
                    grids[si.chain_local_idx]->find_pairs_within(
                        plx.data(), ply.data(), plz.data(), static_cast<uint32_t>(plx.size()),
                        radius, true, pairs, avx);
                    if (!pairs.empty()) {
                        std::unordered_set<uint32_t> pa;
                        for (auto [ra, la] : pairs) {
                            pa.insert(ra);
                            uint64_t rkey = ((static_cast<uint64_t>(si.inst_idx) << 40) |
                                             (static_cast<uint64_t>(si.chain_local_idx) << 24)) ^
                                            static_cast<uint32_t>(ch.seq[ra]);
                            sym_res_set.insert(rkey);
                        }
                        sym_atoms += static_cast<uint32_t>(pa.size());
                    }
                }
                if (sym_atoms > 0) {
                    std::string lchain = (lg.ci < atoms.dict.label_asyms.size()) ? atoms.dict.label_asyms[lg.ci] : "";
                    out.push_back({eidx, ed.pdb_id, lchain, atoms.dict.comp_ids[lg.comp_id],
                                   sym_atoms, static_cast<uint32_t>(sym_res_set.size()),
                                   surv_cnt, spec.instance_count});
                }
            }
            lt.t_filter_ns += (now_ns() - tf0);
        }
    };

    if (nt <= 1) worker(0);
    else {
        std::vector<std::thread> ths;
        for (int t = 0; t < nt; ++t) ths.emplace_back(worker, t);
        for (auto& th : ths) th.join();
    }

    std::vector<Q10SymPocketRow> merged;
    for (int t = 0; t < nt; ++t) {
        merged.insert(merged.end(), std::make_move_iterator(thread_rows[t].begin()),
                      std::make_move_iterator(thread_rows[t].end()));
        if (timers) timers->add(thread_timers[t]);
    }
    return merged;
}

std::vector<Q4BatchRow> MolStoreEngine::fetch_batch_q4(
    const std::vector<std::string>& pdb_ids,
    bool backbone_only, int num_threads, PhaseTimers* timers) const {

    int nt = std::max(1, std::min<int>(num_threads, static_cast<int>(std::max<size_t>(1, pdb_ids.size()))));
    std::vector<Q4BatchRow> rows(pdb_ids.size());
    std::vector<uint8_t> valid(pdb_ids.size(), 0);
    std::vector<PhaseTimers> thread_timers(nt);

    auto worker = [&](int tid) {
        PhaseTimers& lt = thread_timers[tid];
        uint32_t mask = backbone_only ? COL_BACKBONE_ONLY : COL_FULL_ATOM_SITE;
        for (size_t i = static_cast<size_t>(tid); i < pdb_ids.size(); i += static_cast<size_t>(nt)) {
            int32_t eidx = lookup_entry_idx(pdb_ids[i]);
            if (eidx < 0) continue;
            DecodedAtoms da;
            read_entry(static_cast<uint32_t>(eidx), mask, da, true, false, &lt);
            uint64_t tp0 = now_ns();
            double sx = 0.0, sy = 0.0, sz = 0.0, sb = 0.0;
            uint32_t cnt = 0;
            if (backbone_only) {
                // Exact Q4b backbone filter: model_num == 1 AND group_PDB == 'ATOM' AND label_atom_id IN ('N','CA','C','O')
                for (uint32_t k = 0; k < da.num_atoms; ++k) {
                    if (da.model_num[k] != 1) continue;
                    if (da.group_pdb[k] != 0) continue;
                    const std::string& an = da.dict.atom_ids[da.atom_dict_id[k]];
                    if (an == "N" || an == "CA" || an == "C" || an == "O") {
                        sx += da.x[k]; sy += da.y[k]; sz += da.z[k];
                        cnt++;
                    }
                }
            } else {
                cnt = da.num_atoms;
                for (uint32_t k = 0; k < da.num_atoms; ++k) {
                    sx += da.x[k]; sy += da.y[k]; sz += da.z[k];
                    if (!da.b_factor.empty()) sb += da.b_factor[k];
                }
            }
            rows[i] = {entry_dir_[eidx].pdb_id, cnt, sx, sy, sz, sb};
            valid[i] = 1;
            lt.t_pack_ns += (now_ns() - tp0);
        }
    };

    if (nt <= 1) worker(0);
    else {
        std::vector<std::thread> ths;
        for (int t = 0; t < nt; ++t) ths.emplace_back(worker, t);
        for (auto& th : ths) th.join();
    }

    std::vector<Q4BatchRow> out;
    out.reserve(pdb_ids.size());
    for (size_t i = 0; i < pdb_ids.size(); ++i) {
        if (valid[i]) out.push_back(std::move(rows[i]));
    }
    for (int t = 0; t < nt; ++t) if (timers) timers->add(thread_timers[t]);
    return out;
}

std::vector<std::pair<int32_t, std::string>> MolStoreEngine::filter_entries_q11(
    double max_resolution, const std::string& method, const std::string& modality, PhaseTimers* timers) const {

    uint64_t t0 = timers ? now_ns() : 0;
    uint32_t max_rm = static_cast<uint32_t>(std::llround(max_resolution * 1000.0));
    uint8_t want_m = 0;
    if (method == "X-RAY") want_m = static_cast<uint8_t>(MethodEnum::XRAY);
    else if (method == "EM") want_m = static_cast<uint8_t>(MethodEnum::EM);
    else if (method == "NMR") want_m = static_cast<uint8_t>(MethodEnum::NMR);

    uint8_t want_mod_bit = 0;
    if (modality == "PL") want_mod_bit = MOD_PL;
    else if (modality == "PP") want_mod_bit = MOD_PP;
    else if (modality == "ABAG") want_mod_bit = MOD_ABAG;
    else if (modality == "PEPP") want_mod_bit = MOD_PEPP;
    else if (modality == "PDNA") want_mod_bit = MOD_PDNA;
    else if (modality == "PRNA") want_mod_bit = MOD_PRNA;
    else if (modality == "RNA_SM") want_mod_bit = MOD_RNA_SM;
    else if (modality == "DNA_SM") want_mod_bit = MOD_DNA_SM;

    std::vector<std::pair<int32_t, std::string>> out;
    const uint32_t n = cat_header_->num_entries;
    for (uint32_t i = 0; i < n; ++i) {
        const EntryDir& e = entry_dir_[i];
        if (want_m != 0 && e.method_enum != want_m) continue;
        if (e.resolution_milli == kNullUint32 || e.resolution_milli == 0 || e.resolution_milli > max_rm) continue;
        if (want_mod_bit != 0 && (e.modality_mask & want_mod_bit) == 0) continue;
        out.emplace_back(static_cast<int32_t>(e.entry_idx), std::string(e.pdb_id));
    }
    if (timers) timers->t_filter_ns += (now_ns() - t0);
    return out;
}

// ============================================================================
// ML1 / ML2 / ML3 Zero-Copy Structural-AI Tensor Packers
// ============================================================================
void MolStoreEngine::pack_ml1_backbone(
    uint32_t entry_idx, int32_t asm_local_idx,
    ML1ComplexTensor& out, PhaseTimers* timers) const {

    out = ML1ComplexTensor{};
    const EntryDir& ed = entry_dir_[entry_idx];
    out.entry_idx = entry_idx;
    out.pdb_id = ed.pdb_id;

    // Single partial-range pread: ONLY Tier0 + Tier1 (backbone N, CA, C, O)!
    DecodedAtoms bb;
    read_entry(entry_idx, COL_BACKBONE_ONLY, bb, false, false, timers);
    if (bb.num_atoms == 0) return;

    uint64_t tp0 = timers ? now_ns() : 0;
    uint16_t m1 = bb.model_num[0];

    // Group backbone atoms into per-chain residue slots [N=0, CA=1, C=2, O=3]
    struct ResBB {
        float c[4][3];
        uint8_t m[4] = {0, 0, 0, 0};
        int8_t aa = 20;
        int32_t seq = 0;
    };
    std::vector<std::unordered_map<uint32_t, ResBB>> chain_res(ed.num_chains);
    std::vector<std::vector<uint32_t>> chain_res_order(ed.num_chains);

    for (uint32_t i = 0; i < bb.num_atoms; ++i) {
        if (bb.model_num[i] != m1 || bb.group_pdb[i] != 0) continue;
        const std::string& an = bb.dict.atom_ids[bb.atom_dict_id[i]];
        int slot = -1;
        if (an == "N") slot = 0;
        else if (an == "CA") slot = 1;
        else if (an == "C") slot = 2;
        else if (an == "O") slot = 3;
        else continue;

        uint16_t ci = bb.chain_local_idx[i];
        if (ci >= ed.num_chains) continue;
        uint32_t rid = bb.residue_local_idx[i];
        auto [it, ins] = chain_res[ci].try_emplace(rid);
        if (ins) {
            chain_res_order[ci].push_back(rid);
            for (int a = 0; a < 4; ++a)
                it->second.c[a][0] = it->second.c[a][1] = it->second.c[a][2] = std::numeric_limits<float>::quiet_NaN();
            it->second.aa = aa_char_to_idx(ccd_to_one_letter(bb.dict.comp_ids[bb.comp_dict_id[i]]));
            it->second.seq = bb.auth_seq_id[i];
        }
        if (it->second.m[slot] == 0) {
            it->second.c[slot][0] = bb.xf[i];
            it->second.c[slot][1] = bb.yf[i];
            it->second.c[slot][2] = bb.zf[i];
            it->second.m[slot] = 1;
        }
    }

    // Build instance list (either biological assembly or identity asym)
    std::vector<std::pair<uint16_t, RigidTransform>> inst_list;
    if (asm_local_idx >= 0 && static_cast<uint32_t>(asm_local_idx) < ed.asm_spec_count) {
        const AsmSpec& spec = asm_specs_[ed.asm_spec_offset + static_cast<uint32_t>(asm_local_idx)];
        const AsmInstance* insts = asm_instances_ + spec.instance_offset;
        const SymOp* ops = sym_ops_ + ed.sym_op_offset;
        inst_list.reserve(spec.instance_count);
        for (uint32_t k = 0; k < spec.instance_count; ++k) {
            inst_list.emplace_back(insts[k].chain_local_idx, RigidTransform::from_symop(ops[insts[k].oper_local_idx]));
        }
    } else {
        for (uint16_t c = 0; c < ed.num_chains; ++c) {
            if (!chain_res_order[c].empty()) inst_list.emplace_back(c, RigidTransform::identity());
        }
    }

    uint32_t total_L = 0;
    for (const auto& [ci, T] : inst_list) {
        if (ci < ed.num_chains) total_L += static_cast<uint32_t>(chain_res_order[ci].size());
    }

    out.num_residues = total_L;
    out.coords_L43.resize(static_cast<size_t>(total_L) * 12u);
    out.mask_L4.resize(static_cast<size_t>(total_L) * 4u);
    out.chain_ids.resize(total_L);
    out.aa_seq.resize(total_L);

    uint32_t pos = 0;
    for (size_t k = 0; k < inst_list.size(); ++k) {
        uint16_t ci = inst_list[k].first;
        const RigidTransform& T = inst_list[k].second;
        if (ci >= ed.num_chains) continue;
        for (uint32_t rid : chain_res_order[ci]) {
            const ResBB& r = chain_res[ci][rid];
            out.chain_ids[pos] = static_cast<int16_t>(k);
            out.aa_seq[pos] = r.aa;
            for (int a = 0; a < 4; ++a) {
                out.mask_L4[pos * 4 + a] = r.m[a];
                if (r.m[a]) {
                    double ox, oy, oz;
                    T.apply(r.c[a][0], r.c[a][1], r.c[a][2], ox, oy, oz);
                    out.coords_L43[pos * 12 + a * 3 + 0] = static_cast<float>(ox);
                    out.coords_L43[pos * 12 + a * 3 + 1] = static_cast<float>(oy);
                    out.coords_L43[pos * 12 + a * 3 + 2] = static_cast<float>(oz);
                } else {
                    float nan = std::numeric_limits<float>::quiet_NaN();
                    out.coords_L43[pos * 12 + a * 3 + 0] = nan;
                    out.coords_L43[pos * 12 + a * 3 + 1] = nan;
                    out.coords_L43[pos * 12 + a * 3 + 2] = nan;
                }
            }
            pos++;
        }
    }
    if (timers) {
        timers->t_pack_ns += (now_ns() - tp0);
        timers->atoms_emitted += total_L * 4u;
    }
}

void MolStoreEngine::pack_ml2_interface_crop(
    uint32_t entry_idx, int32_t asm_local_idx,
    uint32_t max_len, double iface_cutoff,
    uint64_t rng_seed, ML1ComplexTensor& out, PhaseTimers* timers) const {

    ML1ComplexTensor full;
    pack_ml1_backbone(entry_idx, asm_local_idx, full, timers);
    if (full.num_residues <= max_len || full.num_residues == 0) {
        out = std::move(full);
        return;
    }

    uint64_t t0 = timers ? now_ns() : 0;
    const uint32_t L = full.num_residues;
    // Extract valid CA coordinates for interface detection
    std::vector<double> cax, cay, caz;
    std::vector<uint32_t> valid_res;
    cax.reserve(L); cay.reserve(L); caz.reserve(L); valid_res.reserve(L);
    for (uint32_t i = 0; i < L; ++i) {
        if (full.mask_L4[i * 4 + 1]) {
            cax.push_back(full.coords_L43[i * 12 + 3]);
            cay.push_back(full.coords_L43[i * 12 + 4]);
            caz.push_back(full.coords_L43[i * 12 + 5]);
            valid_res.push_back(i);
        }
    }

    uint32_t anchor_res = valid_res.empty() ? 0 : valid_res[rng_seed % valid_res.size()];
    if (valid_res.size() >= 2) {
        SpatialHashGrid3D grid;
        grid.build(cax.data(), cay.data(), caz.data(), static_cast<uint32_t>(cax.size()), iface_cutoff);
        std::vector<std::pair<uint32_t, uint32_t>> pairs;
        grid.self_join_within(iface_cutoff, true, pairs, ablation_.enable_avx512);
        std::vector<uint32_t> iface_res;
        for (auto [a, b] : pairs) {
            if (full.chain_ids[valid_res[a]] != full.chain_ids[valid_res[b]]) {
                iface_res.push_back(valid_res[a]);
                iface_res.push_back(valid_res[b]);
            }
        }
        if (!iface_res.empty()) {
            anchor_res = iface_res[rng_seed % iface_res.size()];
        }
    }

    // Select max_len nearest residues to anchor_res CA
    double ax = full.coords_L43[anchor_res * 12 + 3];
    double ay = full.coords_L43[anchor_res * 12 + 4];
    double az = full.coords_L43[anchor_res * 12 + 5];
    if (!std::isfinite(ax)) { ax = ay = az = 0.0; }

    std::vector<std::pair<double, uint32_t>> dists(L);
    for (uint32_t i = 0; i < L; ++i) {
        double d2 = 1e18;
        if (full.mask_L4[i * 4 + 1]) {
            double dx = full.coords_L43[i * 12 + 3] - ax;
            double dy = full.coords_L43[i * 12 + 4] - ay;
            double dz = full.coords_L43[i * 12 + 5] - az;
            d2 = dx * dx + dy * dy + dz * dz;
        }
        dists[i] = {d2, i};
    }
    std::nth_element(dists.begin(), dists.begin() + max_len, dists.end());
    std::vector<uint32_t> keep(max_len);
    for (uint32_t k = 0; k < max_len; ++k) keep[k] = dists[k].second;
    std::sort(keep.begin(), keep.end());

    out = ML1ComplexTensor{};
    out.entry_idx = full.entry_idx;
    out.pdb_id = full.pdb_id;
    out.num_residues = max_len;
    out.coords_L43.resize(static_cast<size_t>(max_len) * 12u);
    out.mask_L4.resize(static_cast<size_t>(max_len) * 4u);
    out.chain_ids.resize(max_len);
    out.aa_seq.resize(max_len);

    for (uint32_t k = 0; k < max_len; ++k) {
        uint32_t s = keep[k];
        std::memcpy(&out.coords_L43[k * 12], &full.coords_L43[s * 12], 12 * sizeof(float));
        std::memcpy(&out.mask_L4[k * 4], &full.mask_L4[s * 4], 4);
        out.chain_ids[k] = full.chain_ids[s];
        out.aa_seq[k] = full.aa_seq[s];
    }
    if (timers) timers->t_pack_ns += (now_ns() - t0);
}

void MolStoreEngine::pack_ml3_pocket_all_atom(
    uint32_t entry_idx, double pocket_cutoff, uint32_t min_ligand_heavy,
    ML3PocketTensor& out, PhaseTimers* timers) const {

    out = ML3PocketTensor{};
    const EntryDir& ed = entry_dir_[entry_idx];
    out.entry_idx = entry_idx;
    out.pdb_id = ed.pdb_id;
    if (ed.hetatm_sum_count == 0) return;

    // Pick first qualifying non-buffer ligand from catalog
    const HetAtmSummary* best = nullptr;
    for (uint16_t h = 0; h < ed.hetatm_sum_count; ++h) {
        const auto& hs = hetatm_sum_[ed.hetatm_sum_offset + h];
        if (!hs.is_buffer_ion && hs.heavy_atom_count >= min_ligand_heavy) {
            if (!best || hs.heavy_atom_count > best->heavy_atom_count) best = &hs;
        }
    }
    if (!best) return;

    DecodedAtoms atoms;
    read_entry(entry_idx, COL_ALL_HEAVY, atoms, true, false, timers);
    uint64_t t0 = timers ? now_ns() : 0;
    uint16_t m1 = atoms.num_atoms > 0 ? atoms.model_num[0] : 1;

    std::vector<double> rx, ry, rz, lx, ly, lz;
    std::vector<uint32_t> r_idx;
    out.ligand_comp_id = best->comp_id;

    for (uint32_t i = 0; i < atoms.num_atoms; ++i) {
        if (atoms.model_num[i] != m1) continue;
        const std::string& el = atoms.dict.elements[atoms.elem_dict_id[i]];
        if (el == "H" || el == "D") continue;
        if (atoms.group_pdb[i] == 0) {
            rx.push_back(atoms.x[i]); ry.push_back(atoms.y[i]); rz.push_back(atoms.z[i]);
            r_idx.push_back(i);
        } else if (atoms.chain_local_idx[i] == best->chain_local_idx &&
                   atoms.auth_seq_id[i] == best->auth_seq_id) {
            lx.push_back(atoms.x[i]); ly.push_back(atoms.y[i]); lz.push_back(atoms.z[i]);
            out.ligand_xyz.push_back(static_cast<float>(atoms.x[i]));
            out.ligand_xyz.push_back(static_cast<float>(atoms.y[i]));
            out.ligand_xyz.push_back(static_cast<float>(atoms.z[i]));
            out.ligand_elem.push_back(atoms.elem_dict_id[i]);
        }
    }
    out.num_ligand_atoms = static_cast<uint32_t>(lx.size());
    if (lx.empty() || rx.empty()) return;

    SpatialHashGrid3D grid;
    grid.build(rx.data(), ry.data(), rz.data(), static_cast<uint32_t>(rx.size()), pocket_cutoff);
    std::vector<std::pair<uint32_t, uint32_t>> pairs;
    grid.find_pairs_within(lx.data(), ly.data(), lz.data(), static_cast<uint32_t>(lx.size()),
                           pocket_cutoff, true, pairs, ablation_.enable_avx512);

    std::vector<uint8_t> picked(rx.size(), 0);
    for (auto [ri, li] : pairs) {
        if (!picked[ri]) {
            picked[ri] = 1;
            uint32_t orig = r_idx[ri];
            out.pocket_xyz.push_back(static_cast<float>(rx[ri]));
            out.pocket_xyz.push_back(static_cast<float>(ry[ri]));
            out.pocket_xyz.push_back(static_cast<float>(rz[ri]));
            out.pocket_elem.push_back(atoms.elem_dict_id[orig]);
            out.pocket_comp.push_back(atoms.comp_dict_id[orig]);
        }
    }
    out.num_pocket_atoms = static_cast<uint32_t>(out.pocket_elem.size());
    if (timers) timers->t_pack_ns += (now_ns() - t0);
}

} // namespace molstore
