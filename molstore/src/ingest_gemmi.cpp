#include "molstore/ingest.hpp"

#include <gemmi/cif.hpp>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#if defined(__linux__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

namespace molstore {

namespace {

template <typename T>
inline void append_pod(std::vector<uint8_t>& out, const T& v) {
    const auto* b = reinterpret_cast<const uint8_t*>(&v);
    out.insert(out.end(), b, b + sizeof(T));
}

inline void append_subbuf(std::vector<uint8_t>& out, const std::vector<uint8_t>& sub) {
    append_pod<uint32_t>(out, static_cast<uint32_t>(sub.size()));
    out.insert(out.end(), sub.begin(), sub.end());
}

inline bool is_cif_null_str(const std::string& s) {
    return s.empty() || s == "?" || s == ".";
}

// Fast exact IEEE-754 double parser (0-ULP identical to Python float / libc strtod via Eisel-Lemire in GCC 13)
inline double parse_f64_exact(const std::string& raw) {
    if (is_cif_null_str(raw)) return std::numeric_limits<double>::quiet_NaN();
    const char* first = raw.data();
    const char* last = first + raw.size();
    while (first < last && (*first == ' ' || *first == '\t' || *first == '\'' || *first == '"')) ++first;
    while (last > first && (*(last - 1) == ' ' || *(last - 1) == '\t' || *(last - 1) == '\'' || *(last - 1) == '"')) --last;
    if (first == last) return std::numeric_limits<double>::quiet_NaN();
    double val = 0.0;
    auto [ptr, ec] = std::from_chars(first, last, val);
    if (ec == std::errc{}) return val;
    try { return std::stod(std::string(first, last)); } catch (...) { return std::numeric_limits<double>::quiet_NaN(); }
}

inline int32_t parse_i32_or(const std::string& raw, int32_t def) {
    if (is_cif_null_str(raw)) return def;
    const char* first = raw.data();
    const char* last = first + raw.size();
    while (first < last && (*first == ' ' || *first == '\t')) ++first;
    int32_t v = def;
    auto [ptr, ec] = std::from_chars(first, last, v);
    return (ec == std::errc{}) ? v : def;
}

inline uint8_t count_decimal_digits(const std::string& s) {
    if (is_cif_null_str(s)) return 0;
    auto dot = s.find('.');
    if (dot == std::string::npos) return 0;
    auto exp = s.find_first_of("eE", dot + 1);
    size_t end = (exp == std::string::npos) ? s.size() : exp;
    while (end > dot + 1 && (s[end - 1] == ' ' || s[end - 1] == '\t')) --end;
    size_t n = (end > dot + 1) ? (end - dot - 1) : 0;
    return static_cast<uint8_t>(std::min<size_t>(n, 15));
}

// YYYY-MM-DD -> days since 1970-01-01 (Howard Hinnant's days_from_civil)
int32_t parse_date_days(const std::string& s) {
    if (s.size() < 10 || s[4] != '-' || s[7] != '-') return kNullDateDays;
    int y = parse_i32_or(s.substr(0, 4), 0);
    unsigned m = static_cast<unsigned>(parse_i32_or(s.substr(5, 2), 0));
    unsigned d = static_cast<unsigned>(parse_i32_or(s.substr(8, 2), 0));
    if (y < 1900 || m < 1 || m > 12 || d < 1 || d > 31) return kNullDateDays;
    y -= (m <= 2);
    int64_t era = (y >= 0 ? y : y - 399) / 400;
    unsigned yoe = static_cast<unsigned>(y - era * 400);
    unsigned doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
    unsigned doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    return static_cast<int32_t>(era * 146097 + static_cast<int64_t>(doe) - 719468);
}

std::string to_upper_ascii(std::string s) {
    for (char& c : s) if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
    return s;
}

uint8_t classify_method(const std::string& raw_method) {
    std::string u = to_upper_ascii(raw_method);
    if (u.find("X-RAY") != std::string::npos) return static_cast<uint8_t>(MethodEnum::XRAY);
    if (u.find("ELECTRON MICROSCOPY") != std::string::npos) return static_cast<uint8_t>(MethodEnum::EM);
    if (u.find("NMR") != std::string::npos) return static_cast<uint8_t>(MethodEnum::NMR);
    if (u.find("ELECTRON CRYSTALLOGRAPHY") != std::string::npos) return static_cast<uint8_t>(MethodEnum::EC);
    if (u.find("NEUTRON") != std::string::npos) return static_cast<uint8_t>(MethodEnum::NEUTRON);
    return static_cast<uint8_t>(MethodEnum::OTHER);
}

bool description_looks_antibody(const std::string& desc) {
    std::string u = to_upper_ascii(desc);
    return u.find("ANTIBODY") != std::string::npos ||
           u.find("IMMUNOGLOBULIN") != std::string::npos ||
           u.find("NANOBODY") != std::string::npos ||
           u.find("VHH") != std::string::npos ||
           u.find("SCFV") != std::string::npos ||
           u.find("FAB ") != std::string::npos ||
           u.find("FAB,") != std::string::npos ||
           u.find("HEAVY CHAIN") != std::string::npos ||
           u.find("LIGHT CHAIN") != std::string::npos;
}

// Classify atom into disjoint AtomTier (0..4) matching canonical_schema.json exactly
inline AtomTier classify_atom_tier(uint8_t group_pdb, const std::string& comp_id, const std::string& atom_id) {
    if (group_pdb != 0) {
        return is_water_ccd(comp_id) ? AtomTier::TIER4_WATER : AtomTier::TIER3_HETATM;
    }
    if (is_nucleic_ccd(comp_id)) {
        if (atom_id == "P" || atom_id == "C4'") return AtomTier::TIER0_ANCHOR;
        if (atom_id == "O5'" || atom_id == "C5'" || atom_id == "C3'" || atom_id == "O3'") return AtomTier::TIER1_BACKBONE;
        return AtomTier::TIER2_SIDECHAIN;
    }
    if (atom_id == "CA") return AtomTier::TIER0_ANCHOR;
    if (atom_id == "N" || atom_id == "C" || atom_id == "O") return AtomTier::TIER1_BACKBONE;
    return AtomTier::TIER2_SIDECHAIN;
}

struct DictBuilder {
    std::unordered_map<std::string, uint16_t> comp_m, atom_m, elem_m, lasym_m, aasym_m, alt_m, ins_m, ent_m, chg_m;
    LocalDict dict;

    DictBuilder() {
        // Index 0 for sparse nullable strings is always ""
        add_to(alt_m, dict.alt_ids, "");
        add_to(ins_m, dict.ins_codes, "");
        add_to(chg_m, dict.charge_strs, "");
    }

    static uint16_t add_to(std::unordered_map<std::string, uint16_t>& mp,
                           std::vector<std::string>& vec, const std::string& s) {
        auto it = mp.find(s);
        if (it != mp.end()) return it->second;
        uint16_t id = static_cast<uint16_t>(vec.size());
        mp.emplace(s, id);
        vec.push_back(s);
        return id;
    }

    uint16_t comp(const std::string& s)  { return add_to(comp_m, dict.comp_ids, s); }
    uint16_t atom(const std::string& s)  { return add_to(atom_m, dict.atom_ids, s); }
    uint16_t elem(const std::string& s)  { return add_to(elem_m, dict.elements, s); }
    uint16_t lasym(const std::string& s) { return add_to(lasym_m, dict.label_asyms, s); }
    uint16_t aasym(const std::string& s) { return add_to(aasym_m, dict.auth_asyms, s); }
    uint16_t alt(const std::string& s)   { return add_to(alt_m, dict.alt_ids, s); }
    uint16_t ins(const std::string& s)   { return add_to(ins_m, dict.ins_codes, s); }
    uint16_t ent(const std::string& s)   { return add_to(ent_m, dict.entity_ids, s); }
    uint16_t chg(const std::string& s)   { return add_to(chg_m, dict.charge_strs, s); }
};

struct ResKey {
    uint16_t model_num;
    uint16_t chain_idx;
    uint16_t auth_asym_id;
    uint16_t comp_id;
    int32_t label_seq_id;
    int32_t auth_seq_id;
    uint16_t ins_id;
    uint8_t group_pdb;

    bool operator==(const ResKey& o) const {
        return model_num == o.model_num && chain_idx == o.chain_idx &&
               auth_asym_id == o.auth_asym_id && comp_id == o.comp_id &&
               label_seq_id == o.label_seq_id && auth_seq_id == o.auth_seq_id &&
               ins_id == o.ins_id && group_pdb == o.group_pdb;
    }
};

struct ResKeyHash {
    size_t operator()(const ResKey& k) const {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
        mix(k.model_num); mix(k.chain_idx); mix(k.auth_asym_id); mix(k.comp_id);
        mix(static_cast<uint32_t>(k.label_seq_id)); mix(static_cast<uint32_t>(k.auth_seq_id));
        mix(k.ins_id); mix(k.group_pdb);
        return static_cast<size_t>(h);
    }
};

// Unified encoder for a full Tier-A entry frame OR a single Tier-B spatial tile!
void encode_atom_subset_frame(
    const ParsedEntryRaw& raw,
    const std::vector<uint32_t>& atom_indices,
    uint32_t entry_idx,
    uint32_t tile_idx,
    DictBuilder& db,
    bool embed_dict,
    const AblationConfig& ablation,
    std::vector<uint8_t>& frame_out,
    uint32_t& out_tier01_prefix_len,
    uint32_t counts_out[5],
    uint32_t& out_num_res,
    CodecEncodeStats& stats_out) {

    const bool use_stardelta = ablation.enable_stardelta_tiering;
    const uint32_t N = static_cast<uint32_t>(atom_indices.size());
    std::memset(counts_out, 0, 5 * sizeof(uint32_t));

    // 1. Build local residue table for this frame/tile (exact micro-heterogeneity preservation!)
    std::unordered_map<ResKey, uint32_t, ResKeyHash> res_map;
    std::vector<uint32_t> res_chain, res_comp, res_model, res_is_het, res_anchor, res_auth_asym;
    std::vector<int32_t> res_lseq, res_aseq;

    // Partition atoms into 5 disjoint biophysical tiers
    std::vector<uint32_t> tier_orig_pos[5]; // index into raw.* arrays
    std::vector<uint32_t> tier_res_idx[5];
    std::vector<uint32_t> tier_atom_id[5], tier_elem_id[5], tier_ent_id[5];

    for (uint32_t raw_i : atom_indices) {
        uint16_t ci = db.lasym(raw.label_asym_id[raw_i]);
        uint16_t aai = db.aasym(raw.auth_asym_id[raw_i]);
        uint16_t cmp = db.comp(raw.label_comp_id[raw_i]);
        uint16_t ins = db.ins(raw.ins_code[raw_i]);
        uint16_t aid = db.atom(raw.label_atom_id[raw_i]);
        uint16_t eid = db.elem(raw.type_symbol[raw_i]);
        uint16_t ent = db.ent(raw.entity_id_str[raw_i]);

        ResKey rk{raw.model_num[raw_i], ci, aai, cmp,
                  raw.label_seq_id[raw_i], raw.auth_seq_id[raw_i], ins, raw.group_pdb[raw_i]};
        auto [it, inserted] = res_map.try_emplace(rk, static_cast<uint32_t>(res_chain.size()));
        uint32_t ridx = it->second;
        if (inserted) {
            res_chain.push_back(ci);
            res_comp.push_back(cmp);
            res_lseq.push_back(raw.label_seq_id[raw_i]);
            res_aseq.push_back(raw.auth_seq_id[raw_i]);
            res_model.push_back(raw.model_num[raw_i]);
            uint32_t het_flag = (raw.group_pdb[raw_i] == 0) ? 0u :
                                (is_water_ccd(raw.label_comp_id[raw_i]) ? 2u : 1u);
            res_is_het.push_back(het_flag);
            res_anchor.push_back(kNullUint32);
            res_auth_asym.push_back(aai);
        }

        AtomTier at = classify_atom_tier(raw.group_pdb[raw_i], raw.label_comp_id[raw_i], raw.label_atom_id[raw_i]);
        int ti = static_cast<int>(at);
        if (at == AtomTier::TIER0_ANCHOR) {
            uint32_t t0_pos = static_cast<uint32_t>(tier_orig_pos[0].size());
            // Prefer P over C4' for nucleic anchor, or first CA for protein
            if (res_anchor[ridx] == kNullUint32 || raw.label_atom_id[raw_i] == "P") {
                res_anchor[ridx] = t0_pos;
            }
        }
        tier_orig_pos[ti].push_back(raw_i);
        tier_res_idx[ti].push_back(ridx);
        tier_atom_id[ti].push_back(aid);
        tier_elem_id[ti].push_back(eid);
        tier_ent_id[ti].push_back(ent);
    }

    const uint32_t n_res = static_cast<uint32_t>(res_chain.size());
    out_num_res = n_res;
    for (int t = 0; t < 5; ++t) counts_out[t] = static_cast<uint32_t>(tier_orig_pos[t].size());

    // 2. Build each of the 10 sub-streams into separate buffers
    std::vector<uint8_t> streams[NUM_FRAME_STREAMS];

    // Stream 0: LocalDict (if embedded)
    if (embed_dict) {
        // Also populate alt_ids & charge_strs before serializing dict!
        for (uint32_t raw_i : atom_indices) {
            db.alt(raw.label_alt_id[raw_i]);
            db.chg(raw.formal_charge_str[raw_i]);
        }
        db.dict.serialize(streams[STREAM_LOCAL_DICT]);
    }

    // Stream 1: Chain table placeholder (catalog already holds global ChainMeta)
    // Stream 2: ResidueTable (8 bitpacked column arrays)
    {
        std::vector<uint8_t> tmp;
        auto pack_u32 = [&](const std::vector<uint32_t>& v, bool delta) {
            tmp.clear();
            if (delta) encode_u32_delta_bp(v.data(), n_res, tmp);
            else encode_u32_bp(v.data(), n_res, tmp);
            append_subbuf(streams[STREAM_RESIDUE_TABLE], tmp);
        };
        pack_u32(res_chain, false);
        pack_u32(res_comp, false);
        tmp.clear(); encode_u32_delta_bp(reinterpret_cast<const uint32_t*>(res_lseq.data()), n_res, tmp); append_subbuf(streams[STREAM_RESIDUE_TABLE], tmp);
        tmp.clear(); encode_u32_delta_bp(reinterpret_cast<const uint32_t*>(res_aseq.data()), n_res, tmp); append_subbuf(streams[STREAM_RESIDUE_TABLE], tmp);
        pack_u32(res_model, false);
        pack_u32(res_is_het, false);
        pack_u32(res_anchor, false);
        pack_u32(res_auth_asym, false);
    }

    // Extract Tier-0 coordinates (needed as anchors for Star-Delta Tier-1 and Tier-2!)
    std::vector<double> t0x(counts_out[0]), t0y(counts_out[0]), t0z(counts_out[0]);
    for (uint32_t i = 0; i < counts_out[0]; ++i) {
        uint32_t ri = tier_orig_pos[0][i];
        t0x[i] = raw.x[ri]; t0y[i] = raw.y[ri]; t0z[i] = raw.z[ri];
    }

    // Helper to encode streams 3..7 (Tier-0..4)
    auto encode_tier = [&](int ti, FrameStreamId sid, bool is_star) {
        uint32_t cnt = counts_out[ti];
        if (cnt == 0) return;
        std::vector<double> cx(cnt), cy(cnt), cz(cnt);
        for (uint32_t i = 0; i < cnt; ++i) {
            uint32_t ri = tier_orig_pos[ti][i];
            cx[i] = raw.x[ri]; cy[i] = raw.y[ri]; cz[i] = raw.z[ri];
        }
        std::vector<uint8_t> cbuf;
        if (use_stardelta) {
            if (is_star) {
                std::vector<uint32_t> par(cnt);
                for (uint32_t i = 0; i < cnt; ++i) par[i] = res_anchor[tier_res_idx[ti][i]];
                encode_coords_star_3d(cx.data(), cy.data(), cz.data(), cnt,
                                      t0x.data(), t0y.data(), t0z.data(), par.data(), cbuf, &stats_out);
            } else {
                encode_coords_seq_3d(cx.data(), cy.data(), cz.data(), cnt, cbuf, &stats_out);
            }
        } else {
            std::vector<uint8_t> bx, by, bz;
            encode_raw_f64_zstd(cx.data(), cnt, bx, 3);
            encode_raw_f64_zstd(cy.data(), cnt, by, 3);
            encode_raw_f64_zstd(cz.data(), cnt, bz, 3);
            append_subbuf(cbuf, bx); append_subbuf(cbuf, by); append_subbuf(cbuf, bz);
        }
        append_subbuf(streams[sid], cbuf);

        std::vector<uint8_t> tmp;
        tmp.clear(); encode_u32_delta_bp(tier_res_idx[ti].data(), cnt, tmp); append_subbuf(streams[sid], tmp);
        tmp.clear(); encode_u32_bp(tier_atom_id[ti].data(), cnt, tmp); append_subbuf(streams[sid], tmp);
        tmp.clear(); encode_u32_bp(tier_elem_id[ti].data(), cnt, tmp); append_subbuf(streams[sid], tmp);
        tmp.clear(); encode_u32_bp(tier_ent_id[ti].data(), cnt, tmp); append_subbuf(streams[sid], tmp);
        // Tiny sparse non-primary altloc index list (4 bytes when all atoms have altloc "" or "A"!)
        std::vector<uint32_t> non_prim;
        for (uint32_t i = 0; i < cnt; ++i) {
            const std::string& alt = raw.label_alt_id[tier_orig_pos[ti][i]];
            if (!alt.empty() && alt != "A") non_prim.push_back(i);
        }
        tmp.clear();
        append_pod<uint32_t>(tmp, static_cast<uint32_t>(non_prim.size()));
        if (!non_prim.empty()) encode_u32_delta_bp(non_prim.data(), static_cast<uint32_t>(non_prim.size()), tmp);
        append_subbuf(streams[sid], tmp);
    };

    encode_tier(0, STREAM_TIER0_CA_P, false);
    encode_tier(1, STREAM_TIER1_NCO,  true);
    encode_tier(2, STREAM_TIER2_SC,   true);
    encode_tier(3, STREAM_HETATM,     false);
    encode_tier(4, STREAM_WATER,      false);

    // Concatenate canonical order [Tier0, Tier1, Tier2, HetAtm, Water] for BFactor_Occ & AuxCols
    std::vector<uint32_t> canon_pos;
    canon_pos.reserve(N);
    for (int t = 0; t < 5; ++t) {
        canon_pos.insert(canon_pos.end(), tier_orig_pos[t].begin(), tier_orig_pos[t].end());
    }

    // Stream 8: BFactor + Occupancy (0-ULP exact!)
    {
        std::vector<double> bf(N), oc(N);
        for (uint32_t i = 0; i < N; ++i) {
            bf[i] = raw.b_factor[canon_pos[i]];
            oc[i] = raw.occupancy[canon_pos[i]];
        }
        std::vector<uint8_t> b1, b2;
        encode_bfactor_f64(bf.data(), N, b1);
        encode_rle_f64(oc.data(), N, b2);
        append_subbuf(streams[STREAM_BFACTOR_OCC], b1);
        append_subbuf(streams[STREAM_BFACTOR_OCC], b2);
    }

    // Stream 9: AuxCols (orig_row_idx, atom_site_id, sparse alt/ins/charge, auth overrides)
    {
        std::vector<uint32_t> orig_r(N), asid(N);
        std::vector<uint16_t> alt(N), ins(N), chg(N);
        std::vector<std::pair<uint32_t, std::string>> ac_ovr, aa_ovr;

        for (uint32_t i = 0; i < N; ++i) {
            uint32_t ri = canon_pos[i];
            orig_r[i] = ri;
            asid[i] = raw.atom_site_id[ri];
            alt[i] = db.alt(raw.label_alt_id[ri]);
            ins[i] = db.ins(raw.ins_code[ri]);
            chg[i] = db.chg(raw.formal_charge_str[ri]);
            if (raw.auth_comp_id[ri] != raw.label_comp_id[ri]) {
                ac_ovr.emplace_back(i, raw.auth_comp_id[ri]);
            }
            if (raw.auth_atom_id[ri] != raw.label_atom_id[ri]) {
                aa_ovr.emplace_back(i, raw.auth_atom_id[ri]);
            }
        }
        std::vector<uint8_t> tmp;
        tmp.clear(); encode_u32_delta_bp(orig_r.data(), N, tmp); append_subbuf(streams[STREAM_AUX_COLS], tmp);
        tmp.clear(); encode_u32_delta_bp(asid.data(), N, tmp); append_subbuf(streams[STREAM_AUX_COLS], tmp);
        tmp.clear(); encode_sparse_u16(alt.data(), N, 0, tmp); append_subbuf(streams[STREAM_AUX_COLS], tmp);
        tmp.clear(); encode_sparse_u16(ins.data(), N, 0, tmp); append_subbuf(streams[STREAM_AUX_COLS], tmp);
        tmp.clear(); encode_sparse_u16(chg.data(), N, 0, tmp); append_subbuf(streams[STREAM_AUX_COLS], tmp);

        append_pod<uint32_t>(streams[STREAM_AUX_COLS], static_cast<uint32_t>(ac_ovr.size()));
        for (const auto& kv : ac_ovr) {
            append_pod<uint32_t>(streams[STREAM_AUX_COLS], kv.first);
            uint16_t sl = static_cast<uint16_t>(kv.second.size());
            append_pod<uint16_t>(streams[STREAM_AUX_COLS], sl);
            streams[STREAM_AUX_COLS].insert(streams[STREAM_AUX_COLS].end(), kv.second.begin(), kv.second.end());
        }
        append_pod<uint32_t>(streams[STREAM_AUX_COLS], static_cast<uint32_t>(aa_ovr.size()));
        for (const auto& kv : aa_ovr) {
            append_pod<uint32_t>(streams[STREAM_AUX_COLS], kv.first);
            uint16_t sl = static_cast<uint16_t>(kv.second.size());
            append_pod<uint16_t>(streams[STREAM_AUX_COLS], sl);
            streams[STREAM_AUX_COLS].insert(streams[STREAM_AUX_COLS].end(), kv.second.begin(), kv.second.end());
        }
    }

    // 3. Assemble FrameHeader + streams contiguously (with Tier0+Tier1 prefix cleanly packed at start!)
    FrameHeader fh{};
    fh.entry_idx = entry_idx;
    fh.tile_idx = tile_idx;
    fh.num_models = raw.num_models;
    fh.num_chains = static_cast<uint32_t>(raw.chains.size());
    fh.num_residues = n_res;
    fh.num_atoms_total = N;
    fh.count_tier0 = counts_out[0];
    fh.count_tier1 = counts_out[1];
    fh.count_tier2 = counts_out[2];
    fh.count_hetatm = counts_out[3];
    fh.count_water = counts_out[4];
    fh.codec_mode = use_stardelta ? 0u : 1u;

    uint32_t cur_off = sizeof(FrameHeader);
    for (int s = 0; s < NUM_FRAME_STREAMS; ++s) {
        fh.streams[s].offset = cur_off;
        fh.streams[s].length = static_cast<uint32_t>(streams[s].size());
        cur_off += fh.streams[s].length;
        if (s == STREAM_TIER1_NCO) {
            fh.tier01_prefix_bytes = cur_off;
        }
    }
    fh.total_frame_bytes = cur_off;
    out_tier01_prefix_len = fh.tier01_prefix_bytes;

    frame_out.clear();
    frame_out.reserve(cur_off);
    append_pod(frame_out, fh);
    for (int s = 0; s < NUM_FRAME_STREAMS; ++s) {
        frame_out.insert(frame_out.end(), streams[s].begin(), streams[s].end());
    }
}

void encode_anisotrop_payload(const DecodedAnisotrop& aniso, std::vector<uint8_t>& out) {
    static constexpr uint8_t kAnisoExps[3] = {4, 5, 6};
    std::vector<uint8_t> raw;
    std::vector<uint8_t> tmp;
    uint32_t n = aniso.num_rows;
    tmp.clear(); encode_u32_delta_bp(aniso.atom_site_id.data(), n, tmp); append_subbuf(raw, tmp);
    tmp.clear(); encode_seq_delta_f64(aniso.u11.data(), n, kAnisoExps, 3, tmp); append_subbuf(raw, tmp);
    tmp.clear(); encode_seq_delta_f64(aniso.u22.data(), n, kAnisoExps, 3, tmp); append_subbuf(raw, tmp);
    tmp.clear(); encode_seq_delta_f64(aniso.u33.data(), n, kAnisoExps, 3, tmp); append_subbuf(raw, tmp);
    tmp.clear(); encode_seq_delta_f64(aniso.u12.data(), n, kAnisoExps, 3, tmp); append_subbuf(raw, tmp);
    tmp.clear(); encode_seq_delta_f64(aniso.u13.data(), n, kAnisoExps, 3, tmp); append_subbuf(raw, tmp);
    tmp.clear(); encode_seq_delta_f64(aniso.u23.data(), n, kAnisoExps, 3, tmp); append_subbuf(raw, tmp);
    out.clear();
    zstd_compress_buf(raw.data(), raw.size(), out, 3);
}

// Thread-local zero-contention container file writer (rotates at 256 MB)
struct ContainerWriter {
    std::string dir;
    std::string prefix;
    uint8_t kind = 0;
    uint8_t ablation_flags = 0;
    std::atomic<uint32_t>* next_cid = nullptr;

    FILE* fp = nullptr;
    uint32_t cur_cid = 0;
    uint64_t cur_offset = 0;
    uint32_t cur_frames = 0;
    uint64_t total_written_bytes = 0;

    void rotate() {
        close_cur();
        cur_cid = next_cid->fetch_add(1);
        char fname[64];
        std::snprintf(fname, sizeof(fname), "%s_%04u.mstr", prefix.c_str(), cur_cid);
        std::string path = (std::filesystem::path(dir) / fname).string();
        fp = std::fopen(path.c_str(), "wb");
        if (!fp) throw std::runtime_error("Cannot create container file: " + path);
        ContainerHeader ch{};
        std::memcpy(ch.magic, (kind == 2) ? kAnisoMagic : kContainerMagic, 8);
        ch.version = kFormatVersion;
        ch.container_id = cur_cid;
        ch.container_kind = kind;
        ch.ablation_flags = ablation_flags;
        std::fwrite(&ch, 1, sizeof(ch), fp);
        cur_offset = sizeof(ch);
        cur_frames = 0;
        total_written_bytes += sizeof(ch);
    }

    void close_cur() {
        if (!fp) return;
        std::fseek(fp, 0, SEEK_SET);
        ContainerHeader ch{};
        std::memcpy(ch.magic, (kind == 2) ? kAnisoMagic : kContainerMagic, 8);
        ch.version = kFormatVersion;
        ch.container_id = cur_cid;
        ch.container_kind = kind;
        ch.ablation_flags = ablation_flags;
        ch.num_frames = cur_frames;
        ch.total_bytes = cur_offset;
        std::fwrite(&ch, 1, sizeof(ch), fp);
        std::fclose(fp);
        fp = nullptr;
    }

    std::pair<uint16_t, uint64_t> append_aligned(const void* data, size_t len, bool page_align, bool allow_rotate = true) {
        if (!fp || (allow_rotate && cur_offset > sizeof(ContainerHeader) && cur_offset + len + kPageAlignment > kContainerTargetBytes)) {
            rotate();
        }
        if (page_align) {
            uint64_t aligned = align_up(cur_offset, kPageAlignment);
            if (aligned > cur_offset) {
                static const uint8_t zeros[kPageAlignment] = {0};
                size_t pad = static_cast<size_t>(aligned - cur_offset);
                std::fwrite(zeros, 1, pad, fp);
                cur_offset += pad;
                total_written_bytes += pad;
            }
        }
        uint64_t off = cur_offset;
        if (len > 0) {
            std::fwrite(data, 1, len, fp);
            cur_offset += len;
            total_written_bytes += len;
        }
        cur_frames++;
        return {static_cast<uint16_t>(cur_cid), off};
    }

    ~ContainerWriter() { close_cur(); }
};

double get_peak_rss_mb() {
#if defined(__linux__) || defined(__APPLE__)
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return static_cast<double>(ru.ru_maxrss) / 1024.0;
    }
#endif
    return 0.0;
}

} // namespace

// ============================================================================
// In-Process C++20 gemmi::cif Parser (Bit-Exact 0-ULP on All 21 _atom_site Cols)
// ============================================================================
bool parse_mmcif_gemmi(const std::string& path, const std::string& pdb_id, ParsedEntryRaw& out) {
    out = ParsedEntryRaw{};
    out.pdb_id = normalize_pdb_id(pdb_id);

    gemmi::cif::Document doc;
    try {
        doc = gemmi::cif::read_file(path);
    } catch (...) {
        return false;
    }
    if (doc.blocks.empty()) return false;
    gemmi::cif::Block& blk = doc.sole_block();

    // 1. Header Metadata: Method, Resolution, Release Date
    {
        auto mvals = blk.find_values("_exptl.method");
        if (mvals && mvals.length() > 0) {
            out.method_enum = classify_method(gemmi::cif::as_string(mvals[0]));
        }
        auto try_res = [&](const char* tag) -> bool {
            auto v = blk.find_values(tag);
            if (v && v.length() > 0) {
                double r = parse_f64_exact(gemmi::cif::as_string(v[0]));
                if (std::isfinite(r) && r > 0.0 && r < 1000.0) {
                    out.resolution_milli = static_cast<uint32_t>(std::llround(r * 1000.0));
                    return true;
                }
            }
            return false;
        };
        if (!try_res("_refine.ls_d_res_high")) {
            if (!try_res("_em_3d_reconstruction.resolution")) {
                try_res("_reflns.d_resolution_high");
            }
        }
        // Release date = earliest _pdbx_audit_revision_history.revision_date (wwPDB standard)
        auto rev_dates = blk.find_values("_pdbx_audit_revision_history.revision_date");
        int32_t earliest = INT32_MAX;
        if (rev_dates) {
            for (size_t i = 0; i < rev_dates.length(); ++i) {
                int32_t d = parse_date_days(gemmi::cif::as_string(rev_dates[i]));
                if (d != kNullDateDays && d < earliest) earliest = d;
            }
        }
        if (earliest != INT32_MAX) {
            out.release_date_days = earliest;
        } else {
            auto dep = blk.find_values("_pdbx_database_status.recvd_initial_deposition_date");
            if (dep && dep.length() > 0) {
                out.release_date_days = parse_date_days(gemmi::cif::as_string(dep[0]));
            }
        }
    }

    // 2. _entity & _entity_poly
    std::unordered_map<std::string, uint8_t> ent_poly_type;
    std::unordered_map<std::string, uint32_t> ent_seq_len;
    std::unordered_map<std::string, bool> ent_is_ab;
    bool entry_has_antibody = false;
    {
        auto etbl = blk.find("_entity.", {"id", "?type", "?pdbx_description"});
        std::unordered_map<std::string, size_t> ent_idx_map;
        for (auto row : etbl) {
            std::string eid = gemmi::cif::as_string(row[0]);
            std::string etype = row.has(1) ? to_upper_ascii(gemmi::cif::as_string(row[1])) : "";
            std::string desc = row.has(2) ? gemmi::cif::as_string(row[2]) : "";
            EntityMeta em{};
            em.entity_id = static_cast<uint32_t>(parse_i32_or(eid, 0));
            if (etype == "POLYMER") em.entity_type = 1;
            else if (etype == "NON-POLYMER") em.entity_type = 2;
            else if (etype == "WATER") em.entity_type = 3;
            else if (etype == "BRANCHED") em.entity_type = 4;
            bool ab = description_looks_antibody(desc);
            if (ab) entry_has_antibody = true;
            ent_is_ab[eid] = ab;
            ent_idx_map[eid] = out.entities.size();
            out.entities.push_back(em);
            out.entity_seqs.emplace_back();
            out.entity_descs.push_back(std::move(desc));
        }

        auto ptbl = blk.find("_entity_poly.",
            {"entity_id", "?type", "?pdbx_seq_one_letter_code_can", "?pdbx_strand_id"});
        for (auto row : ptbl) {
            std::string eid = gemmi::cif::as_string(row[0]);
            std::string ptype = row.has(1) ? to_upper_ascii(gemmi::cif::as_string(row[1])) : "";
            std::string raw_seq = row.has(2) ? gemmi::cif::as_string(row[2]) : "";
            std::string seq;
            seq.reserve(raw_seq.size());
            for (char c : raw_seq) {
                if (c != '\n' && c != '\r' && c != ' ' && c != '\t') seq.push_back(c);
            }
            PolymerType pt = PolymerType::NONPOLY;
            if (ptype.find("POLYPEPTIDE") != std::string::npos) {
                pt = (seq.size() > 0 && seq.size() <= 30) ? PolymerType::PEPTIDE : PolymerType::PROTEIN;
            } else if (ptype.find("POLYDEOXYRIBONUCLEOTIDE/POLYRIBONUCLEOTIDE") != std::string::npos) {
                pt = PolymerType::NA_HYBRID;
            } else if (ptype.find("POLYDEOXYRIBONUCLEOTIDE") != std::string::npos) {
                pt = PolymerType::DNA;
            } else if (ptype.find("POLYRIBONUCLEOTIDE") != std::string::npos) {
                pt = PolymerType::RNA;
            }
            ent_poly_type[eid] = static_cast<uint8_t>(pt);
            ent_seq_len[eid] = static_cast<uint32_t>(seq.size());
            auto it = ent_idx_map.find(eid);
            if (it != ent_idx_map.end()) {
                out.entities[it->second].polymer_type = static_cast<uint8_t>(pt);
                out.entities[it->second].seq_len = static_cast<uint32_t>(seq.size());
                out.entity_seqs[it->second] = std::move(seq);
            }
        }
    }

    // 3. _pdbx_struct_mod_residue
    {
        auto mtbl = blk.find("_pdbx_struct_mod_residue.",
            {"label_comp_id", "?label_asym_id", "?label_seq_id", "?auth_seq_id", "?parent_comp_id"});
        for (auto row : mtbl) {
            ModResMeta mr{};
            if (row.has(1)) std::strncpy(mr.label_asym_id, gemmi::cif::as_string(row[1]).c_str(), 7);
            mr.label_seq_id = row.has(2) ? parse_i32_or(gemmi::cif::as_string(row[2]), kNullDateDays) : kNullDateDays;
            mr.auth_seq_id  = row.has(3) ? parse_i32_or(gemmi::cif::as_string(row[3]), 0) : 0;
            if (row.has(0)) std::strncpy(mr.comp_id, gemmi::cif::as_string(row[0]).c_str(), 7);
            if (row.has(4)) std::strncpy(mr.parent_comp_id, gemmi::cif::as_string(row[4]).c_str(), 7);
            out.modres.push_back(mr);
        }
    }

    // 4. Full lossless 21-column _atom_site parsing (single-pass, exact std::from_chars!)
    auto atbl = blk.find("_atom_site.", {
        "group_PDB", "id", "?type_symbol", "label_atom_id", "?label_alt_id",
        "label_comp_id", "label_asym_id", "?label_entity_id", "?label_seq_id",
        "?pdbx_PDB_ins_code", "Cartn_x", "Cartn_y", "Cartn_z",
        "?occupancy", "?B_iso_or_equiv", "?pdbx_formal_charge",
        "?auth_seq_id", "?auth_comp_id", "?auth_asym_id", "?auth_atom_id",
        "?pdbx_PDB_model_num"
    });

    const size_t n_atoms = atbl.length();
    out.x.reserve(n_atoms); out.y.reserve(n_atoms); out.z.reserve(n_atoms);
    out.b_factor.reserve(n_atoms); out.occupancy.reserve(n_atoms);
    out.atom_site_id.reserve(n_atoms); out.model_num.reserve(n_atoms);
    out.label_seq_id.reserve(n_atoms); out.auth_seq_id.reserve(n_atoms);
    out.formal_charge_str.reserve(n_atoms); out.group_pdb.reserve(n_atoms);
    out.label_asym_id.reserve(n_atoms); out.auth_asym_id.reserve(n_atoms);
    out.label_comp_id.reserve(n_atoms); out.auth_comp_id.reserve(n_atoms);
    out.label_atom_id.reserve(n_atoms); out.auth_atom_id.reserve(n_atoms);
    out.type_symbol.reserve(n_atoms); out.label_alt_id.reserve(n_atoms);
    out.ins_code.reserve(n_atoms); out.entity_id_str.reserve(n_atoms);

    uint8_t max_cdec = 0;
    std::unordered_set<uint16_t> model_set;
    std::unordered_map<std::string, uint16_t> chain_map;

    struct ChainBuildAcc {
        ChainMeta meta{};
        AABB3D box = AABB3D::empty();
        std::unordered_set<int64_t> res_all;
        std::unordered_map<int64_t, uint8_t> bb_bits; // bit0=N, bit1=CA, bit2=C, bit3=P/C4'
        uint32_t model1_atoms = 0;
    };
    std::vector<ChainBuildAcc> chain_accs;

    struct LigAcc {
        HetAtmSummary sum{};
        AABB3D box = AABB3D::empty();
    };
    std::unordered_map<std::string, LigAcc> lig_map;

    uint16_t first_model = 0;
    bool has_prot = false, has_dna = false, has_rna = false, has_lig = false, has_wat = false;
    uint32_t prot_chain_count = 0, pep_chain_count = 0;

    auto clean_opt = [](const std::string& raw_s) -> std::string {
        size_t a = 0, b = raw_s.size();
        while (a < b && (raw_s[a] == ' ' || raw_s[a] == '\t')) ++a;
        while (b > a && (raw_s[b - 1] == ' ' || raw_s[b - 1] == '\t')) --b;
        std::string s = raw_s.substr(a, b - a);
        return is_cif_null_str(s) ? std::string() : s;
    };

    for (auto row : atbl) {
        std::string gpdb_s = row.has(0) ? gemmi::cif::as_string(row[0]) : "ATOM";
        uint8_t gpdb = (gpdb_s == "HETATM") ? 1u : 0u;
        uint32_t aid_num = row.has(1) ? static_cast<uint32_t>(parse_i32_or(gemmi::cif::as_string(row[1]), 0)) : 0;
        std::string elem = row.has(2) ? clean_opt(gemmi::cif::as_string(row[2])) : "";
        std::string latom = row.has(3) ? clean_opt(gemmi::cif::as_string(row[3])) : "";
        std::string lalt  = row.has(4) ? clean_opt(gemmi::cif::as_string(row[4])) : "";
        std::string lcomp = row.has(5) ? clean_opt(gemmi::cif::as_string(row[5])) : "";
        std::string lasym = row.has(6) ? clean_opt(gemmi::cif::as_string(row[6])) : "";
        std::string lent  = row.has(7) ? clean_opt(gemmi::cif::as_string(row[7])) : "";
        int32_t lseq      = row.has(8) ? parse_i32_or(gemmi::cif::as_string(row[8]), kNullDateDays) : kNullDateDays;
        std::string ins   = row.has(9) ? clean_opt(gemmi::cif::as_string(row[9])) : "";

        std::string sx = row.has(10) ? gemmi::cif::as_string(row[10]) : "";
        std::string sy = row.has(11) ? gemmi::cif::as_string(row[11]) : "";
        std::string sz = row.has(12) ? gemmi::cif::as_string(row[12]) : "";
        max_cdec = std::max(max_cdec, count_decimal_digits(sx));
        max_cdec = std::max(max_cdec, count_decimal_digits(sy));
        max_cdec = std::max(max_cdec, count_decimal_digits(sz));

        double vx = parse_f64_exact(sx);
        double vy = parse_f64_exact(sy);
        double vz = parse_f64_exact(sz);
        double occ = row.has(13) ? parse_f64_exact(gemmi::cif::as_string(row[13])) : 1.0;
        double bfac = row.has(14) ? parse_f64_exact(gemmi::cif::as_string(row[14])) : 0.0;
        std::string chg_s = row.has(15) ? clean_opt(gemmi::cif::as_string(row[15])) : "";

        int32_t aseq = row.has(16) ? parse_i32_or(gemmi::cif::as_string(row[16]), kNullDateDays) : kNullDateDays;
        std::string acomp = row.has(17) ? clean_opt(gemmi::cif::as_string(row[17])) : lcomp;
        std::string aasym = row.has(18) ? clean_opt(gemmi::cif::as_string(row[18])) : lasym;
        std::string aatom = row.has(19) ? clean_opt(gemmi::cif::as_string(row[19])) : latom;
        uint16_t mnum = row.has(20) ? static_cast<uint16_t>(parse_i32_or(gemmi::cif::as_string(row[20]), 1)) : 1;

        if (model_set.empty()) first_model = mnum;
        model_set.insert(mnum);

        // Register chain in chain_accs
        auto [cit, cins] = chain_map.try_emplace(lasym, static_cast<uint16_t>(chain_accs.size()));
        uint16_t cidx = cit->second;
        if (cins) {
            ChainBuildAcc acc{};
            acc.meta.chain_local_idx = cidx;
            std::strncpy(acc.meta.label_asym_id, lasym.c_str(), 7);
            std::strncpy(acc.meta.auth_asym_id, aasym.c_str(), 7);
            acc.meta.entity_id = static_cast<uint32_t>(parse_i32_or(lent, 0));
            auto pt_it = ent_poly_type.find(lent);
            if (pt_it != ent_poly_type.end()) {
                acc.meta.polymer_type = pt_it->second;
                acc.meta.seqres_len = ent_seq_len[lent];
            } else if (is_water_ccd(lcomp)) {
                acc.meta.polymer_type = static_cast<uint8_t>(PolymerType::WATER);
            } else {
                acc.meta.polymer_type = static_cast<uint8_t>(PolymerType::NONPOLY);
            }
            if (ent_is_ab[lent]) acc.meta.flags |= 1u;
            chain_accs.push_back(std::move(acc));
        }

        if (mnum == first_model) {
            auto& ca = chain_accs[cidx];
            ca.model1_atoms++;
            if (std::isfinite(vx) && std::isfinite(vy) && std::isfinite(vz)) {
                ca.box.expand(vx, vy, vz);
                ca.meta.flags |= 2u;
            }
            if (gpdb == 0) {
                int64_t rkey_seq = static_cast<int64_t>(lseq != kNullDateDays ? lseq : aseq);
                // Canonical Q9 polymer residue count: primary altloc ("" or "A") & heavy atoms only, no ins_code split
                if ((lalt.empty() || lalt == "A") && elem != "H" && elem != "D") {
                    ca.res_all.insert(rkey_seq);
                }
                int64_t rkey = (rkey_seq << 16) ^
                               static_cast<int64_t>(fnv1a_64(ins.data(), ins.size()) & 0xFFFFu);
                uint8_t& bits = ca.bb_bits[rkey];
                if (latom == "N") bits |= 1u;
                else if (latom == "CA") bits |= 2u;
                else if (latom == "C") bits |= 4u;
                else if (latom == "P" || latom == "C4'") bits |= 8u;
            } else if (is_water_ccd(lcomp)) {
                has_wat = true;
            } else {
                // Track non-water HETATM summary
                std::string lkey = lasym + "|" + std::to_string(aseq) + "|" + lcomp;
                auto& la = lig_map[lkey];
                if (la.sum.heavy_atom_count == 0 && la.box.is_empty()) {
                    la.sum.auth_seq_id = aseq;
                    std::strncpy(la.sum.label_asym_id, lasym.c_str(), 7);
                    std::strncpy(la.sum.comp_id, lcomp.c_str(), 7);
                    la.sum.chain_local_idx = cidx;
                    la.sum.is_buffer_ion = is_crystallization_buffer_ccd(lcomp) ? 1u : 0u;
                }
                if (elem != "H" && elem != "D") la.sum.heavy_atom_count++;
                if (std::isfinite(vx) && std::isfinite(vy) && std::isfinite(vz)) la.box.expand(vx, vy, vz);
            }
        }

        out.group_pdb.push_back(gpdb);
        out.atom_site_id.push_back(aid_num);
        out.type_symbol.push_back(std::move(elem));
        out.label_atom_id.push_back(std::move(latom));
        out.label_alt_id.push_back(std::move(lalt));
        out.label_comp_id.push_back(std::move(lcomp));
        out.label_asym_id.push_back(std::move(lasym));
        out.entity_id_str.push_back(std::move(lent));
        out.label_seq_id.push_back(lseq);
        out.ins_code.push_back(std::move(ins));
        out.x.push_back(vx); out.y.push_back(vy); out.z.push_back(vz);
        out.occupancy.push_back(occ); out.b_factor.push_back(bfac);
        out.formal_charge_str.push_back(std::move(chg_s));
        out.auth_seq_id.push_back(aseq);
        out.auth_comp_id.push_back(std::move(acomp));
        out.auth_asym_id.push_back(std::move(aasym));
        out.auth_atom_id.push_back(std::move(aatom));
        out.model_num.push_back(mnum);
    }

    out.max_coord_decimals = max_cdec;
    out.num_models = static_cast<uint16_t>(std::max<size_t>(1, model_set.size()));
    if (out.num_models > 1) out.flags |= EFLAG_IS_MULTIMODEL;
    if (max_cdec > 3) out.flags |= EFLAG_HIGH_PREC_5_6DEC;

    // Finalize ChainMeta & modality flags
    out.chains.reserve(chain_accs.size());
    for (auto& ca : chain_accs) {
        ca.meta.resolved_res_count = static_cast<uint32_t>(ca.res_all.size());
        uint32_t bb_cnt = 0;
        for (const auto& kv : ca.bb_bits) {
            // Protein backbone (N+CA+C) OR nucleic backbone (P/C4')
            if ((kv.second & 7u) == 7u || (kv.second & 8u) != 0) bb_cnt++;
        }
        ca.meta.resolved_bb_count = bb_cnt;
        std::memcpy(ca.meta.aabb_min, ca.box.min_v, 12);
        std::memcpy(ca.meta.aabb_max, ca.box.max_v, 12);
        auto pt = static_cast<PolymerType>(ca.meta.polymer_type);
        if (ca.meta.resolved_res_count > 0) {
            if (pt == PolymerType::PROTEIN) { has_prot = true; prot_chain_count++; }
            else if (pt == PolymerType::PEPTIDE) { has_prot = true; pep_chain_count++; }
            else if (pt == PolymerType::DNA) has_dna = true;
            else if (pt == PolymerType::RNA) has_rna = true;
            else if (pt == PolymerType::NA_HYBRID) { has_dna = true; has_rna = true; }
        }
        out.chains.push_back(ca.meta);
    }

    // Finalize HetAtmSummary
    for (auto& kv : lig_map) {
        auto& la = kv.second;
        std::memcpy(la.sum.aabb_min, la.box.min_v, 12);
        std::memcpy(la.sum.aabb_max, la.box.max_v, 12);
        if (!la.sum.is_buffer_ion && la.sum.heavy_atom_count >= 5) has_lig = true;
        out.hetatm_summaries.push_back(la.sum);
    }

    // Compute 8-bit modality_mask (XBind Gate 6 / Q2)
    uint8_t mod = 0;
    if (has_prot && has_lig) mod |= MOD_PL;
    if (prot_chain_count >= 2) mod |= MOD_PP;
    if (entry_has_antibody && (prot_chain_count + pep_chain_count >= 2)) mod |= MOD_ABAG;
    if (prot_chain_count >= 1 && pep_chain_count >= 1) mod |= MOD_PEPP;
    if (has_prot && has_dna) mod |= MOD_PDNA;
    if (has_prot && has_rna) mod |= MOD_PRNA;
    if (has_rna && has_lig) mod |= MOD_RNA_SM;
    if (has_dna && has_lig) mod |= MOD_DNA_SM;
    out.modality_mask = mod;
    if (has_prot) out.flags |= EFLAG_HAS_PROTEIN;
    if (has_dna || has_rna) out.flags |= EFLAG_HAS_NUCLEIC;
    if (has_lig) out.flags |= EFLAG_HAS_LIGAND;
    if (has_wat) out.flags |= EFLAG_HAS_WATER;

    // 5. Symmetry Operators & Biological Assemblies (_pdbx_struct_oper_list + _pdbx_struct_assembly_gen)
    {
        std::vector<RawOperDef> op_defs;
        auto otbl = const_cast<gemmi::cif::Block&>(blk).find("_pdbx_struct_oper_list.", {
            "id",
            "matrix[1][1]", "matrix[1][2]", "matrix[1][3]", "vector[1]",
            "matrix[2][1]", "matrix[2][2]", "matrix[2][3]", "vector[2]",
            "matrix[3][1]", "matrix[3][2]", "matrix[3][3]", "vector[3]"
        });
        for (auto row : otbl) {
            RawOperDef od;
            od.id = gemmi::cif::as_string(row[0]);
            od.T = RigidTransform::identity();
            if (row.has(12)) {
                od.T.R[0] = parse_f64_exact(gemmi::cif::as_string(row[1]));
                od.T.R[1] = parse_f64_exact(gemmi::cif::as_string(row[2]));
                od.T.R[2] = parse_f64_exact(gemmi::cif::as_string(row[3]));
                od.T.t[0] = parse_f64_exact(gemmi::cif::as_string(row[4]));
                od.T.R[3] = parse_f64_exact(gemmi::cif::as_string(row[5]));
                od.T.R[4] = parse_f64_exact(gemmi::cif::as_string(row[6]));
                od.T.R[5] = parse_f64_exact(gemmi::cif::as_string(row[7]));
                od.T.t[1] = parse_f64_exact(gemmi::cif::as_string(row[8]));
                od.T.R[6] = parse_f64_exact(gemmi::cif::as_string(row[9]));
                od.T.R[7] = parse_f64_exact(gemmi::cif::as_string(row[10]));
                od.T.R[8] = parse_f64_exact(gemmi::cif::as_string(row[11]));
                od.T.t[2] = parse_f64_exact(gemmi::cif::as_string(row[12]));
                SymOp tmp = od.T.to_symop(od.id.c_str());
                od.T.is_identity = (tmp.is_identity != 0);
                od.T.is_orthogonal = (tmp.is_orthogonal != 0);
            }
            op_defs.push_back(std::move(od));
        }

        std::unordered_map<std::string, uint16_t> local_op_dedup;
        auto get_or_add_op = [&](const std::string& oid, const RigidTransform& T) -> uint16_t {
            auto it = local_op_dedup.find(oid);
            if (it != local_op_dedup.end()) return it->second;
            uint16_t idx = static_cast<uint16_t>(out.sym_ops.size());
            out.sym_ops.push_back(T.to_symop(oid.c_str()));
            local_op_dedup.emplace(oid, idx);
            return idx;
        };

        // Group _pdbx_struct_assembly_gen rows by assembly_id preserving order
        auto gtbl = const_cast<gemmi::cif::Block&>(blk).find("_pdbx_struct_assembly_gen.",
            {"assembly_id", "oper_expression", "asym_id_list"});
        std::vector<std::string> asm_order;
        std::unordered_map<std::string, std::vector<std::pair<std::string, std::string>>> asm_gens;
        for (auto row : gtbl) {
            std::string aid = gemmi::cif::as_string(row[0]);
            std::string oexp = row.has(1) ? gemmi::cif::as_string(row[1]) : "1";
            std::string clist = row.has(2) ? gemmi::cif::as_string(row[2]) : "";
            if (asm_gens.find(aid) == asm_gens.end()) asm_order.push_back(aid);
            asm_gens[aid].emplace_back(std::move(oexp), std::move(clist));
        }

        if (asm_order.empty()) {
            // Fallback for the ~10 asym-only entries lacking _pdbx_struct_assembly_gen
            uint16_t id_op = get_or_add_op("1", RigidTransform::identity());
            AsmSpec sp{};
            std::strncpy(sp.asm_id, "1", 7);
            sp.instance_offset = 0;
            sp.is_primary = 1;
            sp.model_policy = 0;
            for (uint16_t c = 0; c < static_cast<uint16_t>(out.chains.size()); ++c) {
                out.asm_instances.push_back({c, id_op, 1u});
                sp.total_asm_atoms += chain_accs[c].model1_atoms;
                sp.total_asm_res += out.chains[c].resolved_res_count;
            }
            sp.instance_count = static_cast<uint32_t>(out.asm_instances.size());
            out.asm_specs.push_back(sp);
        } else {
            for (size_t ai = 0; ai < asm_order.size(); ++ai) {
                const std::string& aid = asm_order[ai];
                AsmSpec sp{};
                std::strncpy(sp.asm_id, aid.c_str(), 7);
                sp.instance_offset = static_cast<uint32_t>(out.asm_instances.size());
                sp.is_primary = (aid == "1" || ai == 0) ? 1u : 0u;
                sp.model_policy = 0; // wwPDB assembly files take model 1

                std::unordered_map<uint16_t, uint32_t> copy_counter;
                for (const auto& [oexp, clist] : asm_gens[aid]) {
                    auto expanded_ops = expand_oper_expression(oexp, op_defs);
                    if (expanded_ops.empty()) {
                        expanded_ops.emplace_back("1", RigidTransform::identity());
                    }
                    // Split comma-separated asym_id_list
                    std::vector<uint16_t> cidxs;
                    size_t p = 0;
                    while (p < clist.size()) {
                        size_t cm = clist.find(',', p);
                        if (cm == std::string::npos) cm = clist.size();
                        std::string cid = clist.substr(p, cm - p);
                        while (!cid.empty() && (cid.front() == ' ' || cid.front() == '\'')) cid.erase(cid.begin());
                        while (!cid.empty() && (cid.back() == ' ' || cid.back() == '\'')) cid.pop_back();
                        auto it = chain_map.find(cid);
                        if (it != chain_map.end()) cidxs.push_back(it->second);
                        p = cm + 1;
                    }
                    for (const auto& [op_name, T] : expanded_ops) {
                        uint16_t op_idx = get_or_add_op(op_name, T);
                        for (uint16_t ci : cidxs) {
                            uint32_t cp = ++copy_counter[ci];
                            out.asm_instances.push_back({ci, op_idx, cp});
                            sp.total_asm_atoms += chain_accs[ci].model1_atoms;
                            sp.total_asm_res += out.chains[ci].resolved_res_count;
                        }
                    }
                }
                sp.instance_count = static_cast<uint32_t>(out.asm_instances.size()) - sp.instance_offset;
                sp.oligomeric_count = sp.instance_count;
                out.asm_specs.push_back(sp);
            }
        }
    }

    // 6. Cold _atom_site_anisotrop (0-ULP exact!)
    {
        auto antbl = blk.find("_atom_site_anisotrop.", {
            "id", "?U[1][1]", "?U[2][2]", "?U[3][3]", "?U[1][2]", "?U[1][3]", "?U[2][3]"
        });
        size_t m = antbl.length();
        if (m > 0) {
            out.flags |= EFLAG_HAS_ANISOTROP;
            out.anisotrop.num_rows = static_cast<uint32_t>(m);
            out.anisotrop.atom_site_id.reserve(m);
            out.anisotrop.u11.reserve(m); out.anisotrop.u22.reserve(m); out.anisotrop.u33.reserve(m);
            out.anisotrop.u12.reserve(m); out.anisotrop.u13.reserve(m); out.anisotrop.u23.reserve(m);
            for (auto row : antbl) {
                out.anisotrop.atom_site_id.push_back(static_cast<uint32_t>(parse_i32_or(gemmi::cif::as_string(row[0]), 0)));
                out.anisotrop.u11.push_back(row.has(1) ? parse_f64_exact(gemmi::cif::as_string(row[1])) : std::numeric_limits<double>::quiet_NaN());
                out.anisotrop.u22.push_back(row.has(2) ? parse_f64_exact(gemmi::cif::as_string(row[2])) : std::numeric_limits<double>::quiet_NaN());
                out.anisotrop.u33.push_back(row.has(3) ? parse_f64_exact(gemmi::cif::as_string(row[3])) : std::numeric_limits<double>::quiet_NaN());
                out.anisotrop.u12.push_back(row.has(4) ? parse_f64_exact(gemmi::cif::as_string(row[4])) : std::numeric_limits<double>::quiet_NaN());
                out.anisotrop.u13.push_back(row.has(5) ? parse_f64_exact(gemmi::cif::as_string(row[5])) : std::numeric_limits<double>::quiet_NaN());
                out.anisotrop.u23.push_back(row.has(6) ? parse_f64_exact(gemmi::cif::as_string(row[6])) : std::numeric_limits<double>::quiet_NaN());
            }
        }
    }

    return true;
}

void encode_tier_a_frame(const ParsedEntryRaw& raw, uint32_t entry_idx,
                         const AblationConfig& ablation,
                         std::vector<uint8_t>& frame_buf,
                         uint32_t& out_tier01_prefix_len,
                         EntryDir& dir_counts_out,
                         CodecEncodeStats& stats_out) {
    DictBuilder db;
    // Pre-seed label_asyms in exact raw.chains order so chain_local_idx matches ChainMeta[] 100%!
    for (const auto& c : raw.chains) db.lasym(c.label_asym_id);
    std::vector<uint32_t> all_idx(raw.x.size());
    for (size_t i = 0; i < raw.x.size(); ++i) all_idx[i] = static_cast<uint32_t>(i);
    uint32_t counts[5] = {0};
    uint32_t nres = 0;
    encode_atom_subset_frame(raw, all_idx, entry_idx, 0, db, true, ablation,
                             frame_buf, out_tier01_prefix_len, counts, nres, stats_out);
    dir_counts_out.num_atoms_total = static_cast<uint32_t>(raw.x.size());
    dir_counts_out.num_atoms_tier0 = counts[0];
    dir_counts_out.num_atoms_tier1 = counts[1];
    dir_counts_out.num_atoms_tier2 = counts[2];
    dir_counts_out.num_atoms_hetatm = counts[3];
    dir_counts_out.num_atoms_water = counts[4];
    dir_counts_out.num_residues = nres;
}

// ============================================================================
// LPT Multi-Threaded In-Process Bulk Ingestor (128 Cores, Zero Lock Contention)
// ============================================================================
std::vector<IngestJob> load_jobs_from_tsv(const std::string& tsv_path) {
    std::ifstream in(tsv_path);
    if (!in) throw std::runtime_error("Cannot open manifest TSV: " + tsv_path);
    std::vector<IngestJob> jobs;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        IngestJob j;
        if (!(ss >> j.pdb_id >> j.asym_cif_path)) continue;
        if (j.pdb_id == "pdb_id") continue; // skip header row
        if (!(ss >> j.file_bytes)) j.file_bytes = 0;
        ss >> j.primary_asm_cif_path;
        uint32_t mm = 0, hp = 0, hl = 0, hn = 0;
        if (ss >> mm >> hp >> hl >> hn) {
            j.has_manifest_modality = true;
            j.manifest_modality_mask = static_cast<uint8_t>(mm & 0xFFu);
            j.manifest_has_protein = static_cast<uint8_t>(hp != 0);
            j.manifest_has_ligand = static_cast<uint8_t>(hl != 0);
            j.manifest_has_nucleic = static_cast<uint8_t>(hn != 0);
        }
        j.pdb_id = normalize_pdb_id(j.pdb_id);
        jobs.push_back(std::move(j));
    }
    return jobs;
}

std::string IngestMetrics::to_json() const {
    std::ostringstream ss;
    ss << std::fixed << std::setprecision(4);
    ss << "{\n"
       << "  \"entries_ingested\": " << entries_ingested << ",\n"
       << "  \"entries_failed\": " << entries_failed << ",\n"
       << "  \"entries_tier_a\": " << entries_tier_a << ",\n"
       << "  \"entries_tier_b\": " << entries_tier_b << ",\n"
       << "  \"entries_with_anisotrop\": " << entries_with_anisotrop << ",\n"
       << "  \"entries_high_prec_5_6dec\": " << entries_high_prec_5_6dec << ",\n"
       << "  \"entries_multimodel\": " << entries_multimodel << ",\n"
       << "  \"total_atoms\": " << total_atoms << ",\n"
       << "  \"total_tier0_atoms\": " << total_tier0_atoms << ",\n"
       << "  \"total_tier1_atoms\": " << total_tier1_atoms << ",\n"
       << "  \"total_tier2_atoms\": " << total_tier2_atoms << ",\n"
       << "  \"total_hetatm_atoms\": " << total_hetatm_atoms << ",\n"
       << "  \"total_water_atoms\": " << total_water_atoms << ",\n"
       << "  \"total_anisotrop_rows\": " << total_anisotrop_rows << ",\n"
       << "  \"total_coord_exceptions\": " << total_coord_exceptions << ",\n"
       << "  \"input_asym_bytes\": " << input_asym_bytes << ",\n"
       << "  \"output_total_bytes\": " << output_total_bytes << ",\n"
       << "  \"output_catalog_bytes\": " << output_catalog_bytes << ",\n"
       << "  \"output_tier_a_bytes\": " << output_tier_a_bytes << ",\n"
       << "  \"output_tier_b_bytes\": " << output_tier_b_bytes << ",\n"
       << "  \"output_anisotrop_bytes\": " << output_anisotrop_bytes << ",\n"
       << "  \"wall_seconds\": " << wall_seconds << ",\n"
       << "  \"cpu_core_hours\": " << cpu_core_hours << ",\n"
       << "  \"peak_rss_mb\": " << peak_rss_mb << ",\n"
       << "  \"throughput_mb_s\": " << throughput_mb_s << ",\n"
       << "  \"compression_ratio_vs_asym\": " << compression_ratio_vs_asym << ",\n"
       << "  \"asm_verified_count\": " << asm_verified_count << ",\n"
       << "  \"asm_exact_match_count\": " << asm_exact_match_count << ",\n"
       << "  \"asm_exception_patch_count\": " << asm_exception_patch_count << ",\n"
       << "  \"asm_max_dev_before_patch\": " << asm_max_dev_before_patch << ",\n"
       << "  \"asm_max_dev_after_patch\": " << asm_max_dev_after_patch << "\n"
       << "}\n";
    return ss.str();
}

namespace {

struct ThreadEntryRecord {
    EntryDir dir{};
    std::vector<ChainMeta> chains;
    std::vector<EntityMeta> entities;
    std::vector<std::string> entity_seqs;
    std::vector<std::string> entity_descs;
    std::vector<ModResMeta> modres;
    std::vector<HetAtmSummary> hetatms;
    std::vector<SymOp> sym_ops;
    std::vector<AsmSpec> asm_specs;
    std::vector<AsmInstance> asm_instances;
    bool has_aniso = false;
    AnisotropDir aniso{};
    uint64_t input_bytes = 0;
    uint64_t coord_exceptions = 0;
};

} // namespace

IngestMetrics run_lpt_ingest(const std::vector<IngestJob>& jobs_in, const IngestOptions& opts) {
    auto wall_t0 = std::chrono::steady_clock::now();
    std::filesystem::create_directories(opts.output_dir);

    // 1. Longest Processing Time (LPT) descending sort eliminates 24.5s cryo-EM head-of-line skew stalls!
    std::vector<IngestJob> jobs = jobs_in;
    if (opts.sort_lpt_descending) {
        std::sort(jobs.begin(), jobs.end(), [](const IngestJob& a, const IngestJob& b) {
            return a.file_bytes > b.file_bytes;
        });
    }

    const int nt = std::max(1, std::min<int>(opts.num_threads, static_cast<int>(std::max<size_t>(1, jobs.size()))));
    std::atomic<size_t> next_job{0};
    std::atomic<uint32_t> next_cid_a{0};
    std::atomic<uint32_t> next_cid_b{0};
    std::atomic<uint32_t> next_cid_aniso{0};
    std::atomic<uint64_t> failed_cnt{0};

    std::vector<std::vector<ThreadEntryRecord>> thread_records(nt);
    std::vector<uint64_t> t_tier_a_bytes(nt, 0), t_tier_b_bytes(nt, 0), t_aniso_bytes(nt, 0);

    auto worker = [&](int tid) {
        ContainerWriter wa{opts.output_dir, "tier_a", 0, static_cast<uint8_t>(opts.ablation.to_flags()), &next_cid_a};
        ContainerWriter wb{opts.output_dir, "tier_b", 1, static_cast<uint8_t>(opts.ablation.to_flags()), &next_cid_b};
        ContainerWriter wan{opts.output_dir, "anisotrop", 2, static_cast<uint8_t>(opts.ablation.to_flags()), &next_cid_aniso};

        auto& recs = thread_records[tid];
        recs.reserve(jobs.size() / static_cast<size_t>(nt) + 64);

        ParsedEntryRaw raw;
        std::vector<uint8_t> frame_buf, aniso_buf;

        while (true) {
            size_t jidx = next_job.fetch_add(1);
            if (jidx >= jobs.size()) break;
            const auto& job = jobs[jidx];

            if (!parse_mmcif_gemmi(job.asym_cif_path, job.pdb_id, raw)) {
                failed_cnt.fetch_add(1);
                continue;
            }

            ThreadEntryRecord rec;
            rec.input_bytes = job.file_bytes > 0 ? job.file_bytes :
                              static_cast<uint64_t>(std::filesystem::file_size(job.asym_cif_path));
            std::strncpy(rec.dir.pdb_id, raw.pdb_id.c_str(), 7);
            rec.dir.method_enum = raw.method_enum;
            rec.dir.flags = raw.flags;
            if (job.has_manifest_modality) {
                rec.dir.modality_mask = job.manifest_modality_mask;
                rec.dir.flags &= static_cast<uint8_t>(~(EFLAG_HAS_PROTEIN | EFLAG_HAS_LIGAND | EFLAG_HAS_NUCLEIC));
                if (job.manifest_has_protein) rec.dir.flags |= EFLAG_HAS_PROTEIN;
                if (job.manifest_has_ligand)  rec.dir.flags |= EFLAG_HAS_LIGAND;
                if (job.manifest_has_nucleic) rec.dir.flags |= EFLAG_HAS_NUCLEIC;
            } else {
                rec.dir.modality_mask = raw.modality_mask;
            }
            rec.dir.num_models = raw.num_models;
            rec.dir.resolution_milli = raw.resolution_milli;
            rec.dir.release_date_days = raw.release_date_days;
            rec.dir.num_chains = static_cast<uint16_t>(raw.chains.size());
            rec.dir.entity_count = static_cast<uint16_t>(raw.entities.size());
            rec.dir.anisotrop_dir_idx = kNullUint32;

            // Global 3D AABB
            AABB3D gbox = AABB3D::empty();
            for (const auto& c : raw.chains) {
                AABB3D cb;
                std::memcpy(cb.min_v, c.aabb_min, 12);
                std::memcpy(cb.max_v, c.aabb_max, 12);
                gbox.expand(cb);
            }
            std::memcpy(rec.dir.aabb_min, gbox.min_v, 12);
            std::memcpy(rec.dir.aabb_max, gbox.max_v, 12);

            CodecEncodeStats cstats{};
            const bool is_tier_b = opts.ablation.enable_two_tier_skew &&
                                   (raw.x.size() >= opts.tier_b_threshold);

            if (!is_tier_b) {
                rec.dir.tier_flag = pack_tier_and_decimals(TierFlag::TIER_A_MICRO, raw.max_coord_decimals);
                rec.dir.num_tiles = 0;
                uint32_t prefix_len = 0;
                encode_tier_a_frame(raw, 0, opts.ablation, frame_buf, prefix_len, rec.dir, cstats);
                auto [cid, off] = wa.append_aligned(frame_buf.data(), frame_buf.size(), opts.ablation.enable_two_tier_skew);
                rec.dir.container_id = cid;
                rec.dir.frame_offset = off;
                rec.dir.frame_length = static_cast<uint32_t>(frame_buf.size());
                rec.dir.tier01_prefix_len = prefix_len;
            } else {
                // Tier-B 3D Morton Spatial Tiling at Residue Granularity!
                rec.dir.tier_flag = pack_tier_and_decimals(TierFlag::TIER_B_TILED, raw.max_coord_decimals);

                // Build shared entry dictionary across ALL atoms first
                DictBuilder db;
                for (const auto& c : raw.chains) db.lasym(c.label_asym_id);
                std::unordered_map<ResKey, uint32_t, ResKeyHash> rmap;
                std::vector<std::vector<uint32_t>> res_atoms;
                std::vector<ResidueSpatialInfo> res_info;

                for (uint32_t i = 0; i < static_cast<uint32_t>(raw.x.size()); ++i) {
                    uint16_t ci = db.lasym(raw.label_asym_id[i]);
                    uint16_t aai = db.aasym(raw.auth_asym_id[i]);
                    uint16_t cmp = db.comp(raw.label_comp_id[i]);
                    uint16_t ins = db.ins(raw.ins_code[i]);
                    db.atom(raw.label_atom_id[i]);
                    db.elem(raw.type_symbol[i]);
                    db.ent(raw.entity_id_str[i]);
                    db.alt(raw.label_alt_id[i]);
                    db.chg(raw.formal_charge_str[i]);

                    ResKey rk{raw.model_num[i], ci, aai, cmp,
                              raw.label_seq_id[i], raw.auth_seq_id[i], ins, raw.group_pdb[i]};
                    auto [it, ins_r] = rmap.try_emplace(rk, static_cast<uint32_t>(res_atoms.size()));
                    uint32_t rid = it->second;
                    if (ins_r) {
                        res_atoms.emplace_back();
                        ResidueSpatialInfo rsi;
                        rsi.orig_res_idx = rid;
                        rsi.anchor_x = std::isfinite(raw.x[i]) ? raw.x[i] : 0.0;
                        rsi.anchor_y = std::isfinite(raw.y[i]) ? raw.y[i] : 0.0;
                        rsi.anchor_z = std::isfinite(raw.z[i]) ? raw.z[i] : 0.0;
                        rsi.atom_count = 0;
                        rsi.chain_local_idx = ci;
                        rsi.comp_id = raw.label_comp_id[i];
                        res_info.push_back(std::move(rsi));
                    }
                    res_atoms[rid].push_back(i);
                    res_info[rid].atom_count++;
                    if (raw.label_atom_id[i] == "CA" || raw.label_atom_id[i] == "P") {
                        res_info[rid].anchor_x = raw.x[i];
                        res_info[rid].anchor_y = raw.y[i];
                        res_info[rid].anchor_z = raw.z[i];
                    }
                }

                auto tiles = partition_residues_morton_tiles(
                    res_info, gbox, opts.tile_target_atoms, opts.ablation.enable_morton_and_se3_pushdown);

                std::vector<uint8_t> shared_dict_buf;
                db.dict.serialize(shared_dict_buf);

                // Encode all tiles and write to Tier-B container
                std::vector<SpatialTileDir> tile_dirs;
                tile_dirs.reserve(tiles.size());
                uint32_t total_counts[5] = {0};
                uint32_t total_res = 0;

                // Ensure all tiles + header of one entry land in the SAME tier_b container
                if (!wb.fp || (wb.cur_offset > sizeof(ContainerHeader) &&
                               wb.cur_offset + raw.x.size() * 16ULL > kContainerTargetBytes)) {
                    wb.rotate();
                }

                // Write each tile first, recording its exact offset
                std::vector<uint32_t> tile_atom_idx;
                for (size_t ti = 0; ti < tiles.size(); ++ti) {
                    tile_atom_idx.clear();
                    AABB3D exact_tile_box = AABB3D::empty();
                    for (uint32_t rid : tiles[ti].residue_indices) {
                        for (uint32_t ai : res_atoms[rid]) {
                            tile_atom_idx.push_back(ai);
                            if (std::isfinite(raw.x[ai]) && std::isfinite(raw.y[ai]) && std::isfinite(raw.z[ai])) {
                                exact_tile_box.expand(raw.x[ai], raw.y[ai], raw.z[ai]);
                            }
                        }
                    }
                    uint32_t t_prefix = 0, t_counts[5] = {0}, t_nres = 0;
                    encode_atom_subset_frame(raw, tile_atom_idx, 0, static_cast<uint32_t>(ti),
                                             db, false, opts.ablation, frame_buf, t_prefix, t_counts, t_nres, cstats);
                    auto [tcid, toff] = wb.append_aligned(frame_buf.data(), frame_buf.size(), false, false);
                    (void)tcid;
                    SpatialTileDir td{};
                    td.tile_file_offset = toff;
                    td.tile_length = static_cast<uint32_t>(frame_buf.size());
                    td.tier01_prefix_len = t_prefix;
                    td.num_atoms = static_cast<uint32_t>(tile_atom_idx.size());
                    td.num_residues = t_nres;
                    td.chain_bitmap = tiles[ti].chain_bitmap;
                    td.comp_bloom64 = tiles[ti].comp_bloom64;
                    std::memcpy(td.aabb_min, exact_tile_box.min_v, 12);
                    std::memcpy(td.aabb_max, exact_tile_box.max_v, 12);
                    tile_dirs.push_back(td);

                    for (int k = 0; k < 5; ++k) total_counts[k] += t_counts[k];
                    total_res += t_nres;
                }

                // Now write TierBHeader + SpatialTileDir[] + shared_dict
                std::vector<uint8_t> tb_hdr_buf;
                TierBHeader thdr{};
                thdr.num_tiles = static_cast<uint32_t>(tile_dirs.size());
                thdr.total_atoms = static_cast<uint32_t>(raw.x.size());
                thdr.total_residues = total_res;
                thdr.local_dict_offset = static_cast<uint32_t>(sizeof(TierBHeader) + tile_dirs.size() * sizeof(SpatialTileDir));
                thdr.local_dict_length = static_cast<uint32_t>(shared_dict_buf.size());
                append_pod(tb_hdr_buf, thdr);
                for (const auto& td : tile_dirs) append_pod(tb_hdr_buf, td);
                tb_hdr_buf.insert(tb_hdr_buf.end(), shared_dict_buf.begin(), shared_dict_buf.end());

                auto [hcid, hoff] = wb.append_aligned(tb_hdr_buf.data(), tb_hdr_buf.size(), true, false);
                rec.dir.container_id = hcid;
                rec.dir.frame_offset = hoff;
                rec.dir.frame_length = static_cast<uint32_t>(tb_hdr_buf.size());
                rec.dir.tier01_prefix_len = rec.dir.frame_length;
                rec.dir.num_tiles = static_cast<uint16_t>(tile_dirs.size());
                rec.dir.num_atoms_total = static_cast<uint32_t>(raw.x.size());
                rec.dir.num_atoms_tier0 = total_counts[0];
                rec.dir.num_atoms_tier1 = total_counts[1];
                rec.dir.num_atoms_tier2 = total_counts[2];
                rec.dir.num_atoms_hetatm = total_counts[3];
                rec.dir.num_atoms_water = total_counts[4];
                rec.dir.num_residues = total_res;
            }

            if (cstats.has_high_prec) rec.dir.flags |= EFLAG_HIGH_PREC_5_6DEC;
            rec.coord_exceptions = cstats.exception_values;

            // Decoupled cold _atom_site_anisotrop stream
            if (raw.anisotrop.num_rows > 0) {
                encode_anisotrop_payload(raw.anisotrop, aniso_buf);
                auto [acid, aoff] = wan.append_aligned(aniso_buf.data(), aniso_buf.size(), false);
                rec.has_aniso = true;
                rec.aniso.container_id = acid;
                rec.aniso.offset = aoff;
                rec.aniso.compressed_len = static_cast<uint32_t>(aniso_buf.size());
                rec.aniso.num_rows = raw.anisotrop.num_rows;
            }

            rec.chains = std::move(raw.chains);
            rec.entities = std::move(raw.entities);
            rec.entity_seqs = std::move(raw.entity_seqs);
            rec.entity_descs = std::move(raw.entity_descs);
            rec.modres = std::move(raw.modres);
            rec.hetatms = std::move(raw.hetatm_summaries);
            rec.sym_ops = std::move(raw.sym_ops);
            rec.asm_specs = std::move(raw.asm_specs);
            rec.asm_instances = std::move(raw.asm_instances);

            recs.push_back(std::move(rec));
        }

        wa.close_cur();
        wb.close_cur();
        wan.close_cur();
        t_tier_a_bytes[tid] = wa.total_written_bytes;
        t_tier_b_bytes[tid] = wb.total_written_bytes;
        t_aniso_bytes[tid] = wan.total_written_bytes;
    };

    if (nt <= 1) {
        worker(0);
    } else {
        std::vector<std::thread> ths;
        for (int t = 0; t < nt; ++t) ths.emplace_back(worker, t);
        for (auto& th : ths) th.join();
    }

    // 2. Merge all thread records & sort lexicographically by lowercase pdb_id (deterministic 0..N-1!)
    std::vector<ThreadEntryRecord> all_recs;
    size_t total_n = 0;
    for (const auto& v : thread_records) total_n += v.size();
    all_recs.reserve(total_n);
    for (auto& v : thread_records) {
        for (auto& r : v) all_recs.push_back(std::move(r));
        v.clear();
    }
    std::sort(all_recs.begin(), all_recs.end(), [](const ThreadEntryRecord& a, const ThreadEntryRecord& b) {
        return std::strncmp(a.dir.pdb_id, b.dir.pdb_id, 8) < 0;
    });

    // 3. Flatten global catalog tables & build power-of-2 O(1) hash index
    IngestMetrics m{};
    m.entries_ingested = all_recs.size();
    m.entries_failed = failed_cnt.load();

    std::vector<EntryDir> entry_dirs(all_recs.size());
    std::vector<ChainMeta> g_chains;
    std::vector<EntityMeta> g_entities;
    std::vector<ModResMeta> g_modres;
    std::vector<HetAtmSummary> g_hetatms;
    std::vector<SymOp> g_sym_ops;
    std::vector<AsmSpec> g_asm_specs;
    std::vector<AsmInstance> g_asm_insts;
    std::vector<AnisotropDir> g_aniso;
    std::string string_pool;

    uint32_t ht_size = 16;
    while (ht_size < all_recs.size() * 2u + 1u) ht_size <<= 1;
    std::vector<uint32_t> hash_table(ht_size, kNullUint32);
    uint32_t ht_mask = ht_size - 1u;

    for (uint32_t i = 0; i < static_cast<uint32_t>(all_recs.size()); ++i) {
        auto& r = all_recs[i];
        r.dir.entry_idx = i;
        r.dir.chain_meta_offset = static_cast<uint32_t>(g_chains.size());
        r.dir.hetatm_sum_offset = static_cast<uint32_t>(g_hetatms.size());
        r.dir.hetatm_sum_count = static_cast<uint16_t>(r.hetatms.size());
        r.dir.sym_op_offset = static_cast<uint32_t>(g_sym_ops.size());
        r.dir.sym_op_count = static_cast<uint16_t>(r.sym_ops.size());
        r.dir.asm_spec_offset = static_cast<uint32_t>(g_asm_specs.size());
        r.dir.asm_spec_count = static_cast<uint16_t>(r.asm_specs.size());

        for (auto& c : r.chains) { c.entry_idx = i; g_chains.push_back(c); }
        for (size_t ei = 0; ei < r.entities.size(); ++ei) {
            auto& em = r.entities[ei];
            em.entry_idx = i;
            em.seq_offset = static_cast<uint32_t>(string_pool.size());
            em.seq_len = static_cast<uint32_t>(r.entity_seqs[ei].size());
            string_pool.append(r.entity_seqs[ei]);
            em.desc_offset = static_cast<uint32_t>(string_pool.size());
            em.desc_len = static_cast<uint32_t>(r.entity_descs[ei].size());
            string_pool.append(r.entity_descs[ei]);
            g_entities.push_back(em);
        }
        for (auto& mr : r.modres) { mr.entry_idx = i; g_modres.push_back(mr); }
        for (auto& hs : r.hetatms) { hs.entry_idx = i; g_hetatms.push_back(hs); }
        for (const auto& op : r.sym_ops) g_sym_ops.push_back(op);

        uint32_t base_inst = static_cast<uint32_t>(g_asm_insts.size());
        for (const auto& ai : r.asm_instances) g_asm_insts.push_back(ai);
        for (auto& sp : r.asm_specs) {
            sp.entry_idx = i;
            sp.instance_offset += base_inst;
            g_asm_specs.push_back(sp);
        }

        if (r.has_aniso) {
            r.dir.anisotrop_dir_idx = static_cast<uint32_t>(g_aniso.size());
            r.aniso.entry_idx = i;
            g_aniso.push_back(r.aniso);
            m.entries_with_anisotrop++;
            m.total_anisotrop_rows += r.aniso.num_rows;
        }

        entry_dirs[i] = r.dir;

        // Insert into O(1) pdb_id hash table
        uint32_t slot = pdb_id_hash(r.dir.pdb_id) & ht_mask;
        while (hash_table[slot] != kNullUint32) slot = (slot + 1u) & ht_mask;
        hash_table[slot] = i;

        // Accumulate build metrics
        if (entry_tier(r.dir) == TierFlag::TIER_A_MICRO) m.entries_tier_a++;
        else m.entries_tier_b++;
        if (r.dir.flags & EFLAG_HIGH_PREC_5_6DEC) m.entries_high_prec_5_6dec++;
        if (r.dir.flags & EFLAG_IS_MULTIMODEL) m.entries_multimodel++;
        m.total_atoms += r.dir.num_atoms_total;
        m.total_tier0_atoms += r.dir.num_atoms_tier0;
        m.total_tier1_atoms += r.dir.num_atoms_tier1;
        m.total_tier2_atoms += r.dir.num_atoms_tier2;
        m.total_hetatm_atoms += r.dir.num_atoms_hetatm;
        m.total_water_atoms += r.dir.num_atoms_water;
        m.total_coord_exceptions += r.coord_exceptions;
        m.input_asym_bytes += r.input_bytes;
    }

    // 4. Write catalog.mstr cleanly (8-byte aligned sections for direct zero-copy mmap!)
    CatalogHeader hdr{};
    std::memcpy(hdr.magic, kCatalogMagic, 8);
    hdr.version = kFormatVersion;
    hdr.ablation_flags = opts.ablation.to_flags();
    hdr.num_entries = static_cast<uint32_t>(entry_dirs.size());
    hdr.hash_table_size = ht_size;
    hdr.num_tier_a_containers = next_cid_a.load();
    hdr.num_tier_b_containers = next_cid_b.load();
    hdr.num_anisotrop_containers = next_cid_aniso.load();
    hdr.num_chains = static_cast<uint32_t>(g_chains.size());
    hdr.num_entities = static_cast<uint32_t>(g_entities.size());
    hdr.num_modres = static_cast<uint32_t>(g_modres.size());
    hdr.num_hetatm_summary = static_cast<uint32_t>(g_hetatms.size());
    hdr.num_sym_ops = static_cast<uint32_t>(g_sym_ops.size());
    hdr.num_asm_specs = static_cast<uint32_t>(g_asm_specs.size());
    hdr.num_asm_instances = static_cast<uint32_t>(g_asm_insts.size());
    hdr.num_anisotrop_dir = static_cast<uint32_t>(g_aniso.size());
    hdr.num_asm_exceptions = 0;
    hdr.total_atoms_corpus = m.total_atoms;

    std::string cat_path = (std::filesystem::path(opts.output_dir) / "catalog.mstr").string();
    FILE* cf = std::fopen(cat_path.c_str(), "wb");
    if (!cf) throw std::runtime_error("Cannot create catalog.mstr: " + cat_path);
    std::fwrite(&hdr, 1, sizeof(hdr), cf);
    uint64_t off = sizeof(hdr);

    auto write_section = [&](const void* ptr, size_t bytes, uint64_t& hdr_off) {
        uint64_t al = align_up(off, 8);
        if (al > off) {
            uint8_t z[8] = {0};
            std::fwrite(z, 1, static_cast<size_t>(al - off), cf);
            off = al;
        }
        hdr_off = off;
        if (bytes > 0) {
            std::fwrite(ptr, 1, bytes, cf);
            off += bytes;
        }
    };

    write_section(entry_dirs.data(), entry_dirs.size() * sizeof(EntryDir), hdr.off_entry_dir);
    write_section(hash_table.data(), hash_table.size() * sizeof(uint32_t), hdr.off_hash_table);
    write_section(g_chains.data(), g_chains.size() * sizeof(ChainMeta), hdr.off_chains);
    write_section(g_entities.data(), g_entities.size() * sizeof(EntityMeta), hdr.off_entities);
    write_section(g_modres.data(), g_modres.size() * sizeof(ModResMeta), hdr.off_modres);
    write_section(g_hetatms.data(), g_hetatms.size() * sizeof(HetAtmSummary), hdr.off_hetatm_summary);
    write_section(g_sym_ops.data(), g_sym_ops.size() * sizeof(SymOp), hdr.off_sym_ops);
    write_section(g_asm_specs.data(), g_asm_specs.size() * sizeof(AsmSpec), hdr.off_asm_specs);
    write_section(g_asm_insts.data(), g_asm_insts.size() * sizeof(AsmInstance), hdr.off_asm_instances);
    write_section(g_aniso.data(), g_aniso.size() * sizeof(AnisotropDir), hdr.off_anisotrop_dir);
    write_section(nullptr, 0, hdr.off_asm_exceptions);
    write_section(string_pool.data(), string_pool.size(), hdr.off_string_pool);
    hdr.string_pool_bytes = string_pool.size();

    std::fseek(cf, 0, SEEK_SET);
    std::fwrite(&hdr, 1, sizeof(hdr), cf);
    std::fclose(cf);

    // Finalize metrics
    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_t0).count();
    m.wall_seconds = wall_s;
    m.cpu_core_hours = (wall_s * static_cast<double>(nt)) / 3600.0;
    m.peak_rss_mb = get_peak_rss_mb();
    m.output_catalog_bytes = off;
    for (int t = 0; t < nt; ++t) {
        m.output_tier_a_bytes += t_tier_a_bytes[t];
        m.output_tier_b_bytes += t_tier_b_bytes[t];
        m.output_anisotrop_bytes += t_aniso_bytes[t];
    }
    m.output_total_bytes = m.output_catalog_bytes + m.output_tier_a_bytes + m.output_tier_b_bytes + m.output_anisotrop_bytes;
    m.throughput_mb_s = (static_cast<double>(m.input_asym_bytes) / 1e6) / std::max(wall_s, 1e-9);
    m.compression_ratio_vs_asym = static_cast<double>(m.input_asym_bytes) / std::max<uint64_t>(m.output_total_bytes, 1);

    // Save ingest_metrics.json inside output_dir
    std::ofstream mof((std::filesystem::path(opts.output_dir) / "ingest_metrics.json").string());
    if (mof) mof << m.to_json();

    return m;
}

} // namespace molstore
