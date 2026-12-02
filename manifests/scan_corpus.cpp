// Fast C++20 LPT-scheduled Corpus Manifest & Feature Scanner for the full 924.54 GB PDB corpus.
// Strictly read-only on /n1_ssd2/share/data/pdb/cif_all_260510.
// Outputs tab-separated corpus_scan_raw.tsv sorted by pdb_id (entry_id = 0..N-1).

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;

static const std::unordered_set<std::string_view> kBufferCCDs = {
    "HOH","DOD","WAT","SO4","PO4","SUL","PI","POP","PYR","NO3",
    "CO3","HCO","BCT","BO3","CLO","PER","SCN","AZI","CN","CYN",
    "GOL","EDO","PEG","PGE","1PE","2PE","P6G","PG4","PG0","1PG",
    "P33","P4G","PE4","PE5","PE8","PEU","7PE","MPD","MRD","DMS",
    "DMSO","EOH","MOH","IPA","FMT","ACT","ACY","ACE","NH2","NH4",
    "CIT","FLC","TAR","TLA","MLA","SIN","SUC","GLC","BGC","GAL",
    "MAN","FUC","NAG","NDG","TRS","EPE","MES","MOPS","MPO","BES",
    "BIS","BTB","CAC","CAPS","CHES","HEPES","IMD","TAPS","TES","TRIS",
    "URE","GAI","GDM","NA","K","LI","RB","CS","MG","CA",
    "SR","BA","ZN","FE","FE2","MN","MN3","CU","CU1","NI",
    "CO","3CO","CD","HG","PB","PT","AU","AG","AL","GA",
    "CL","BR","IOD","F","BOG","LMT","LDA","SDS","C8E","OLC"
};

static const std::unordered_map<std::string_view, int> kAAIndex = {
    {"ALA",0},{"ARG",1},{"ASN",2},{"ASP",3},{"CYS",4},
    {"GLN",5},{"GLU",6},{"GLY",7},{"HIS",8},{"ILE",9},
    {"LEU",10},{"LYS",11},{"MET",12},{"PHE",13},{"PRO",14},
    {"SER",15},{"THR",16},{"TRP",17},{"TYR",18},{"VAL",19},
    {"MSE",12}
};

static const std::unordered_map<std::string_view, int> kNAIndex = {
    {"DA",0},{"DT",1},{"DG",2},{"DC",3},
    {"A",4},{"U",5},{"G",6},{"C",7}
};

static const std::unordered_map<std::string_view, int> kElemIndex = {
    {"C",0},{"N",1},{"O",2},{"S",3},{"P",4},{"H",5},
    {"MG",6},{"ZN",7},{"CA",8},{"FE",9},{"SE",10}
};

struct AsmFile {
    int asm_num = 0;
    std::string rel_path;
    uint64_t bytes = 0;
};

struct EntryRecord {
    std::string pdb_id;
    std::string asym_rel_path;
    uint64_t asym_bytes = 0;
    std::vector<AsmFile> assemblies;
    uint64_t assembly_total_bytes = 0;
    uint64_t asm1_bytes = 0;

    // Parsed content features
    std::string raw_method = "UNKNOWN";
    std::string method = "OTHER";
    double resolution = -1.0; // -1 means NULL
    std::string release_date = "";
    std::string deposition_date = "";
    int32_t n_models = 1;
    int32_t n_atoms = 0;
    int32_t n_hetatms = 0;
    int32_t n_waters = 0;
    int32_t n_nonbuf_hetatms = 0;
    int32_t n_anisotrop = 0;
    int32_t n_chains = 0;
    int32_t n_residues = 0;
    int8_t max_raw_decimals = 0;
    int8_t max_sig_decimals = 0;
    bool has_protein = false;
    bool has_dna = false;
    bool has_rna = false;
    bool has_antibody = false;
    bool has_nonbuf_ligand = false; // >= 5 heavy atoms in a non-buffer HETATM comp
    float xmin = 0, ymin = 0, zmin = 0, xmax = 0, ymax = 0, zmax = 0;
    float b_mean = 0, b_std = 0, rg = 0;
    std::array<uint32_t, 20> aa_counts{};
    std::array<uint32_t, 8> na_counts{};
    std::array<uint32_t, 12> elem_counts{};
};

static inline bool is_ws(char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

// mmCIF-aware line tokenizer (handles 'quoted' and "quoted" values).
static inline void tokenize_cif_line(std::string_view line, std::vector<std::string_view>& out) {
    out.clear();
    size_t n = line.size();
    size_t i = 0;
    while (i < n) {
        while (i < n && is_ws(line[i])) ++i;
        if (i >= n) break;
        if (line[i] == '#') break;
        if (line[i] == '\'' || line[i] == '"') {
            char q = line[i++];
            size_t start = i;
            while (i < n) {
                if (line[i] == q && (i + 1 == n || is_ws(line[i + 1]))) {
                    break;
                }
                ++i;
            }
            out.emplace_back(line.substr(start, i - start));
            if (i < n && line[i] == q) ++i;
        } else {
            size_t start = i;
            while (i < n && !is_ws(line[i])) ++i;
            out.emplace_back(line.substr(start, i - start));
        }
    }
}

static inline std::pair<int8_t, int8_t> count_decimals(std::string_view tok) {
    size_t dot = tok.find('.');
    if (dot == std::string_view::npos) return {0, 0};
    size_t end = tok.size();
    // stop at scientific notation e/E
    for (size_t i = dot + 1; i < tok.size(); ++i) {
        if (tok[i] == 'e' || tok[i] == 'E') { end = i; break; }
    }
    int raw = 0;
    for (size_t i = dot + 1; i < end; ++i) {
        if (tok[i] >= '0' && tok[i] <= '9') ++raw;
    }
    int sig = raw;
    size_t j = end;
    while (j > dot + 1 && tok[j - 1] == '0') {
        --j;
        --sig;
    }
    return {static_cast<int8_t>(std::min(raw, 15)), static_cast<int8_t>(std::min(sig, 15))};
}

static inline double fast_atod(std::string_view sv) {
    if (sv.empty() || sv == "?" || sv == ".") return std::numeric_limits<double>::quiet_NaN();
    char buf[64];
    size_t len = std::min(sv.size(), sizeof(buf) - 1);
    std::memcpy(buf, sv.data(), len);
    buf[len] = '\0';
    char* endp = nullptr;
    double v = std::strtod(buf, &endp);
    if (endp == buf) return std::numeric_limits<double>::quiet_NaN();
    return v;
}

static inline int32_t fast_atoi(std::string_view sv) {
    if (sv.empty() || sv == "?" || sv == ".") return 0;
    int sign = 1;
    size_t i = 0;
    if (sv[0] == '-') { sign = -1; i = 1; }
    else if (sv[0] == '+') { i = 1; }
    int32_t val = 0;
    for (; i < sv.size(); ++i) {
        char c = sv[i];
        if (c < '0' || c > '9') break;
        val = val * 10 + (c - '0');
    }
    return sign * val;
}

static std::string normalize_method(const std::string& raw) {
    std::string up = raw;
    for (char& c : up) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    if (up.find("X-RAY") != std::string::npos) return "X-RAY";
    if (up.find("ELECTRON MICROSCOPY") != std::string::npos) return "EM";
    if (up.find("NMR") != std::string::npos) return "NMR";
    if (up.find("ELECTRON CRYSTALLOGRAPHY") != std::string::npos) return "ELECTRON_CRYST";
    if (up.find("NEUTRON") != std::string::npos) return "NEUTRON";
    return "OTHER";
}

static bool contains_antibody_kw(std::string_view sv) {
    std::string low;
    low.reserve(sv.size());
    for (char c : sv) low.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    return low.find("antibod") != std::string::npos ||
           low.find("immunoglobulin") != std::string::npos ||
           low.find("nanobody") != std::string::npos ||
           low.find("vhh") != std::string::npos ||
           low.find("scfv") != std::string::npos ||
           low.find("fab ") != std::string::npos ||
           low.find(" fab") != std::string::npos ||
           low.find("heavy chain") != std::string::npos ||
           low.find("light chain") != std::string::npos ||
           low.find("igg") != std::string::npos;
}

static bool is_valid_iso_date(std::string_view sv) {
    return sv.size() == 10 && sv[4] == '-' && sv[7] == '-' &&
           sv[0] >= '1' && sv[0] <= '2';
}

static void scan_one_file(const std::string& full_path, EntryRecord& rec, std::string& buf) {
    std::ifstream ifs(full_path, std::ios::binary | std::ios::ate);
    if (!ifs) return;
    std::streamsize sz = ifs.tellg();
    if (sz <= 0) return;
    buf.resize(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(buf.data(), sz)) return;

    const char* data = buf.data();
    const size_t N = buf.size();

    std::vector<std::string_view> toks;
    toks.reserve(32);

    enum LoopKind {
        LOOP_NONE,
        LOOP_EXPTL,
        LOOP_REFINE,
        LOOP_EM_RES,
        LOOP_REFLNS,
        LOOP_REV_HIST,
        LOOP_ENTITY,
        LOOP_ENTITY_POLY,
        LOOP_ATOM_SITE,
        LOOP_ANISOTROP,
        LOOP_OTHER
    };

    bool in_loop_header = false;
    bool in_loop_body = false;
    LoopKind loop_kind = LOOP_NONE;
    int col_idx = 0;

    // Column indices for active loop
    int idx_method = -1, idx_res = -1, idx_rev_date = -1;
    int idx_ent_desc = -1, idx_poly_type = -1;
    int idx_group = -1, idx_elem = -1, idx_atom = -1, idx_comp = -1;
    int idx_asym = -1, idx_seq = -1, idx_x = -1, idx_y = -1, idx_z = -1;
    int idx_b = -1, idx_model = -1;

    double res_refine = -1.0, res_em = -1.0, res_reflns = -1.0;

    double xmin = 1e30, ymin = 1e30, zmin = 1e30;
    double xmax = -1e30, ymax = -1e30, zmax = -1e30;
    double sx = 0, sy = 0, sz_acc = 0, sx2 = 0, sy2 = 0, sz2 = 0;
    double sb = 0, sb2 = 0;
    int64_t b_cnt = 0;

    std::unordered_set<std::string> seen_chains;
    std::unordered_map<std::string, int> nonbuf_het_heavy;
    std::string prev_res_key;
    int32_t res_count = 0;
    bool in_multiline = false;

    auto process_atom_row = [&](std::string_view atom_line) {
        tokenize_cif_line(atom_line, toks);
        int nt = static_cast<int>(toks.size());
        if (nt < 10) return;
        rec.n_atoms++;

        std::string_view grp = (idx_group >= 0 && idx_group < nt) ? toks[idx_group] : "ATOM";
        std::string_view elem = (idx_elem >= 0 && idx_elem < nt) ? toks[idx_elem] : "";
        std::string_view atom_id = (idx_atom >= 0 && idx_atom < nt) ? toks[idx_atom] : "";
        std::string_view comp = (idx_comp >= 0 && idx_comp < nt) ? toks[idx_comp] : "";
        std::string_view asym = (idx_asym >= 0 && idx_asym < nt) ? toks[idx_asym] : "";
        std::string_view seq = (idx_seq >= 0 && idx_seq < nt) ? toks[idx_seq] : "";

        int32_t cur_model = (idx_model >= 0 && idx_model < nt) ? fast_atoi(toks[idx_model]) : 1;
        if (cur_model > rec.n_models) rec.n_models = cur_model;

        auto it_el = kElemIndex.find(elem);
        rec.elem_counts[(it_el != kElemIndex.end()) ? it_el->second : 11]++;

        if (grp == "HETATM") {
            rec.n_hetatms++;
            if (comp == "HOH" || comp == "DOD" || comp == "WAT") {
                rec.n_waters++;
            } else if (kBufferCCDs.find(comp) == kBufferCCDs.end()) {
                rec.n_nonbuf_hetatms++;
                if (cur_model <= 1 && elem != "H" && elem != "D") {
                    std::string lkey;
                    lkey.reserve(asym.size() + comp.size() + 2);
                    lkey.append(asym).push_back(':');
                    lkey.append(comp);
                    int c = ++nonbuf_het_heavy[lkey];
                    if (c >= 5) rec.has_nonbuf_ligand = true;
                }
            }
        } else if (cur_model <= 1) {
            if (atom_id == "CA") {
                auto it_aa = kAAIndex.find(comp);
                if (it_aa != kAAIndex.end()) {
                    rec.aa_counts[it_aa->second]++;
                    rec.has_protein = true;
                }
            } else if (atom_id == "P" || atom_id == "C4'") {
                auto it_na = kNAIndex.find(comp);
                if (it_na != kNAIndex.end()) {
                    if (atom_id == "C4'") rec.na_counts[it_na->second]++;
                    if (it_na->second < 4) rec.has_dna = true;
                    else rec.has_rna = true;
                }
            }
        }

        if (cur_model <= 1 && !asym.empty()) {
            if (seen_chains.size() < 4096) seen_chains.emplace(asym);
            if (grp == "ATOM") {
                std::string rk;
                rk.reserve(asym.size() + seq.size() + 1);
                rk.append(asym).push_back(':');
                rk.append(seq);
                if (rk != prev_res_key) {
                    prev_res_key = std::move(rk);
                    res_count++;
                }
            }
        }

        if (idx_x >= 0 && idx_z < nt) {
            auto [rx, sx_d] = count_decimals(toks[idx_x]);
            auto [ry, sy_d] = count_decimals(toks[idx_y]);
            auto [rz, sz_d] = count_decimals(toks[idx_z]);
            int8_t mr = std::max({rx, ry, rz});
            int8_t ms = std::max({sx_d, sy_d, sz_d});
            if (mr > rec.max_raw_decimals) rec.max_raw_decimals = mr;
            if (ms > rec.max_sig_decimals) rec.max_sig_decimals = ms;

            if (cur_model <= 1) {
                double x = fast_atod(toks[idx_x]);
                double y = fast_atod(toks[idx_y]);
                double z = fast_atod(toks[idx_z]);
                if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) {
                    if (x < xmin) xmin = x;
                    if (x > xmax) xmax = x;
                    if (y < ymin) ymin = y;
                    if (y > ymax) ymax = y;
                    if (z < zmin) zmin = z;
                    if (z > zmax) zmax = z;
                    sx += x; sy += y; sz_acc += z;
                    sx2 += x * x; sy2 += y * y; sz2 += z * z;
                }
            }
        }
        if (idx_b >= 0 && idx_b < nt && cur_model <= 1) {
            double b = fast_atod(toks[idx_b]);
            if (std::isfinite(b)) {
                sb += b;
                sb2 += b * b;
                b_cnt++;
            }
        }
    };

    size_t pos = 0;
    while (pos < N) {
        size_t nl = pos;
        while (nl < N && data[nl] != '\n') ++nl;
        size_t len = nl - pos;
        if (len > 0 && data[pos + len - 1] == '\r') --len;
        std::string_view line(data + pos, len);
        pos = (nl < N) ? (nl + 1) : N;

        if (line.empty()) continue;

        if (line[0] == ';') {
            in_multiline = !in_multiline;
            continue;
        }
        if (in_multiline) {
            if (loop_kind == LOOP_ENTITY && !rec.has_antibody && contains_antibody_kw(line)) {
                rec.has_antibody = true;
            }
            continue;
        }

        if (line[0] == '#') {
            in_loop_header = false;
            in_loop_body = false;
            loop_kind = LOOP_NONE;
            continue;
        }

        // Fast path inside _atom_site loop body
        if (in_loop_body && loop_kind == LOOP_ATOM_SITE) {
            if (line[0] == '_' || line.starts_with("loop_") || line.starts_with("data_")) {
                in_loop_body = false;
                loop_kind = LOOP_NONE;
            } else {
                process_atom_row(line);
                continue;
            }
        }

        // Fast path inside _atom_site_anisotrop loop body
        if (in_loop_body && loop_kind == LOOP_ANISOTROP) {
            if (line[0] == '_' || line.starts_with("loop_") || line.starts_with("data_")) {
                in_loop_body = false;
                loop_kind = LOOP_NONE;
            } else {
                rec.n_anisotrop++;
                continue;
            }
        }

        if (line.starts_with("loop_")) {
            in_loop_header = true;
            in_loop_body = false;
            loop_kind = LOOP_NONE;
            col_idx = 0;
            idx_method = idx_res = idx_rev_date = idx_ent_desc = idx_poly_type = -1;
            idx_group = idx_elem = idx_atom = idx_comp = idx_asym = idx_seq = -1;
            idx_x = idx_y = idx_z = idx_b = idx_model = -1;
            continue;
        }

        if (in_loop_header) {
            if (line[0] == '_') {
                // strip trailing spaces from header tag
                size_t tag_end = 0;
                while (tag_end < line.size() && !is_ws(line[tag_end])) ++tag_end;
                std::string_view tag = line.substr(0, tag_end);

                if (tag.starts_with("_atom_site.")) {
                    loop_kind = LOOP_ATOM_SITE;
                    std::string_view col = tag.substr(11);
                    if (col == "group_PDB") idx_group = col_idx;
                    else if (col == "type_symbol") idx_elem = col_idx;
                    else if (col == "label_atom_id") idx_atom = col_idx;
                    else if (col == "label_comp_id") idx_comp = col_idx;
                    else if (col == "label_asym_id") idx_asym = col_idx;
                    else if (col == "label_seq_id") idx_seq = col_idx;
                    else if (col == "Cartn_x") idx_x = col_idx;
                    else if (col == "Cartn_y") idx_y = col_idx;
                    else if (col == "Cartn_z") idx_z = col_idx;
                    else if (col == "B_iso_or_equiv") idx_b = col_idx;
                    else if (col == "pdbx_PDB_model_num") idx_model = col_idx;
                } else if (tag.starts_with("_atom_site_anisotrop.")) {
                    loop_kind = LOOP_ANISOTROP;
                } else if (tag.starts_with("_exptl.")) {
                    loop_kind = LOOP_EXPTL;
                    if (tag == "_exptl.method") idx_method = col_idx;
                } else if (tag.starts_with("_refine.")) {
                    loop_kind = LOOP_REFINE;
                    if (tag == "_refine.ls_d_res_high") idx_res = col_idx;
                } else if (tag.starts_with("_em_3d_reconstruction.")) {
                    loop_kind = LOOP_EM_RES;
                    if (tag == "_em_3d_reconstruction.resolution") idx_res = col_idx;
                } else if (tag.starts_with("_reflns.")) {
                    loop_kind = LOOP_REFLNS;
                    if (tag == "_reflns.d_resolution_high") idx_res = col_idx;
                } else if (tag.starts_with("_pdbx_audit_revision_history.")) {
                    loop_kind = LOOP_REV_HIST;
                    if (tag == "_pdbx_audit_revision_history.revision_date") idx_rev_date = col_idx;
                } else if (tag.starts_with("_entity.")) {
                    loop_kind = LOOP_ENTITY;
                    if (tag == "_entity.pdbx_description") idx_ent_desc = col_idx;
                } else if (tag.starts_with("_entity_poly.")) {
                    loop_kind = LOOP_ENTITY_POLY;
                    if (tag == "_entity_poly.type") idx_poly_type = col_idx;
                } else if (loop_kind == LOOP_NONE) {
                    loop_kind = LOOP_OTHER;
                }
                col_idx++;
                continue;
            } else {
                in_loop_header = false;
                in_loop_body = true;
                // fall through to handle first data row of loop
            }
        }

        if (in_loop_body) {
            if (line[0] == '_' || line.starts_with("data_")) {
                in_loop_body = false;
                loop_kind = LOOP_NONE;
            } else {
                if (loop_kind == LOOP_OTHER) continue;
                if (loop_kind == LOOP_ATOM_SITE) {
                    process_atom_row(line);
                    continue;
                }
                if (loop_kind == LOOP_ANISOTROP) {
                    rec.n_anisotrop++;
                    continue;
                }
                tokenize_cif_line(line, toks);
                int nt = static_cast<int>(toks.size());
                if (loop_kind == LOOP_EXPTL && idx_method >= 0 && idx_method < nt && rec.raw_method == "UNKNOWN") {
                    rec.raw_method = std::string(toks[idx_method]);
                } else if (loop_kind == LOOP_REFINE && idx_res >= 0 && idx_res < nt && res_refine < 0) {
                    double v = fast_atod(toks[idx_res]);
                    if (std::isfinite(v) && v > 0) res_refine = v;
                } else if (loop_kind == LOOP_EM_RES && idx_res >= 0 && idx_res < nt && res_em < 0) {
                    double v = fast_atod(toks[idx_res]);
                    if (std::isfinite(v) && v > 0) res_em = v;
                } else if (loop_kind == LOOP_REFLNS && idx_res >= 0 && idx_res < nt && res_reflns < 0) {
                    double v = fast_atod(toks[idx_res]);
                    if (std::isfinite(v) && v > 0) res_reflns = v;
                } else if (loop_kind == LOOP_REV_HIST && idx_rev_date >= 0 && idx_rev_date < nt) {
                    std::string_view dt = toks[idx_rev_date];
                    if (is_valid_iso_date(dt)) {
                        if (rec.release_date.empty() || dt < rec.release_date) {
                            rec.release_date = std::string(dt);
                        }
                    }
                } else if (loop_kind == LOOP_ENTITY && idx_ent_desc >= 0 && idx_ent_desc < nt) {
                    if (!rec.has_antibody && contains_antibody_kw(toks[idx_ent_desc])) {
                        rec.has_antibody = true;
                    }
                } else if (loop_kind == LOOP_ENTITY_POLY && idx_poly_type >= 0 && idx_poly_type < nt) {
                    std::string_view pt = toks[idx_poly_type];
                    if (pt.find("polypeptide") != std::string_view::npos) rec.has_protein = true;
                    if (pt.find("deoxyribo") != std::string_view::npos) rec.has_dna = true;
                    if (pt.find("polyribo") != std::string_view::npos) rec.has_rna = true;
                }
                continue;
            }
        }

        // Single key-value pairs
        if (line[0] == '_') {
            if (line.starts_with("_exptl.method")) {
                tokenize_cif_line(line, toks);
                if (toks.size() >= 2 && rec.raw_method == "UNKNOWN") {
                    rec.raw_method = std::string(toks[1]);
                }
            } else if (line.starts_with("_refine.ls_d_res_high")) {
                tokenize_cif_line(line, toks);
                if (toks.size() >= 2 && res_refine < 0) {
                    double v = fast_atod(toks[1]);
                    if (std::isfinite(v) && v > 0) res_refine = v;
                }
            } else if (line.starts_with("_em_3d_reconstruction.resolution")) {
                tokenize_cif_line(line, toks);
                if (toks.size() >= 2 && res_em < 0) {
                    double v = fast_atod(toks[1]);
                    if (std::isfinite(v) && v > 0) res_em = v;
                }
            } else if (line.starts_with("_reflns.d_resolution_high")) {
                tokenize_cif_line(line, toks);
                if (toks.size() >= 2 && res_reflns < 0) {
                    double v = fast_atod(toks[1]);
                    if (std::isfinite(v) && v > 0) res_reflns = v;
                }
            } else if (line.starts_with("_pdbx_audit_revision_history.revision_date")) {
                tokenize_cif_line(line, toks);
                if (toks.size() >= 2 && is_valid_iso_date(toks[1])) {
                    if (rec.release_date.empty() || toks[1] < rec.release_date) {
                        rec.release_date = std::string(toks[1]);
                    }
                }
            } else if (line.starts_with("_pdbx_database_status.recvd_initial_deposition_date")) {
                tokenize_cif_line(line, toks);
                if (toks.size() >= 2 && is_valid_iso_date(toks[1])) {
                    rec.deposition_date = std::string(toks[1]);
                }
            } else if (line.starts_with("_entity.pdbx_description")) {
                if (!rec.has_antibody && contains_antibody_kw(line)) rec.has_antibody = true;
            } else if (line.starts_with("_entity_poly.type")) {
                if (line.find("polypeptide") != std::string_view::npos) rec.has_protein = true;
                if (line.find("deoxyribo") != std::string_view::npos) rec.has_dna = true;
                if (line.find("polyribo") != std::string_view::npos) rec.has_rna = true;
            } else if (line.starts_with("_atom_site_anisotrop.")) {
                if (rec.n_anisotrop == 0) rec.n_anisotrop = 1;
            }
        }
    }

    rec.method = normalize_method(rec.raw_method);
    if (res_refine > 0) rec.resolution = res_refine;
    else if (res_em > 0) rec.resolution = res_em;
    else if (res_reflns > 0) rec.resolution = res_reflns;
    else rec.resolution = -1.0;

    if (rec.release_date.empty()) {
        rec.release_date = rec.deposition_date.empty() ? "1970-01-01" : rec.deposition_date;
    }

    rec.n_chains = static_cast<int32_t>(seen_chains.size());
    rec.n_residues = res_count;
    if (xmin <= xmax) {
        rec.xmin = static_cast<float>(xmin);
        rec.ymin = static_cast<float>(ymin);
        rec.zmin = static_cast<float>(zmin);
        rec.xmax = static_cast<float>(xmax);
        rec.ymax = static_cast<float>(ymax);
        rec.zmax = static_cast<float>(zmax);
    }
    if (b_cnt > 0) {
        double m = sb / b_cnt;
        double v = std::max(0.0, sb2 / b_cnt - m * m);
        rec.b_mean = static_cast<float>(m);
        rec.b_std = static_cast<float>(std::sqrt(v));
        double mx = sx / b_cnt, my = sy / b_cnt, mz = sz_acc / b_cnt;
        double rg2 = std::max(0.0, (sx2 / b_cnt - mx * mx) + (sy2 / b_cnt - my * my) + (sz2 / b_cnt - mz * mz));
        rec.rg = static_cast<float>(std::sqrt(rg2));
    }
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: scan_corpus <pdb_root> <out_tsv> [num_threads]\n";
        return 1;
    }
    std::string root = argv[1];
    std::string out_tsv = argv[2];
    int n_threads = (argc >= 4) ? std::atoi(argv[3]) : 96;
    if (n_threads < 1) n_threads = 1;

    auto t0 = std::chrono::steady_clock::now();

    std::string asym_dir = root + "/unfiltered_asym_mmcifs";
    std::string asm_dir = root + "/unfiltered_assembly_mmcifs";

    // 1. Discover all asym files
    std::vector<EntryRecord> entries;
    entries.reserve(260000);
    std::unordered_map<std::string, size_t> id_to_idx;
    id_to_idx.reserve(300000);

    for (const auto& bucket : fs::directory_iterator(asym_dir)) {
        if (!bucket.is_directory()) continue;
        std::string bname = bucket.path().filename().string();
        for (const auto& f : fs::directory_iterator(bucket.path())) {
            if (!f.is_regular_file()) continue;
            std::string fname = f.path().filename().string();
            if (fname.size() < 5 || !fname.ends_with(".cif")) continue;
            std::string pid = fname.substr(0, fname.size() - 4);
            for (char& c : pid) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            EntryRecord rec;
            rec.pdb_id = pid;
            rec.asym_rel_path = bname + "/" + fname;
            rec.asym_bytes = f.file_size();
            id_to_idx[pid] = entries.size();
            entries.push_back(std::move(rec));
        }
    }

    // 2. Discover all assembly files and pair with asym
    size_t asm_file_count = 0;
    for (const auto& bucket : fs::directory_iterator(asm_dir)) {
        if (!bucket.is_directory()) continue;
        std::string bname = bucket.path().filename().string();
        for (const auto& f : fs::directory_iterator(bucket.path())) {
            if (!f.is_regular_file()) continue;
            std::string fname = f.path().filename().string();
            if (!fname.ends_with(".cif")) continue;
            size_t dash = fname.find("-assembly");
            if (dash == std::string::npos) continue;
            std::string pid = fname.substr(0, dash);
            for (char& c : pid) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            auto it = id_to_idx.find(pid);
            if (it == id_to_idx.end()) continue;
            std::string num_str = fname.substr(dash + 9, fname.size() - (dash + 9) - 4);
            int anum = std::atoi(num_str.c_str());
            uint64_t fsz = f.file_size();
            auto& rec = entries[it->second];
            rec.assemblies.push_back({anum, bname + "/" + fname, fsz});
            rec.assembly_total_bytes += fsz;
            if (anum == 1) rec.asm1_bytes = fsz;
            asm_file_count++;
        }
    }

    // Sort lexicographically by pdb_id so entry_id is canonical & deterministic
    std::sort(entries.begin(), entries.end(), [](const EntryRecord& a, const EntryRecord& b) {
        return a.pdb_id < b.pdb_id;
    });
    for (auto& rec : entries) {
        std::sort(rec.assemblies.begin(), rec.assemblies.end(), [](const AsmFile& a, const AsmFile& b) {
            return a.asm_num < b.asm_num;
        });
    }

    auto t1 = std::chrono::steady_clock::now();
    double disc_s = std::chrono::duration<double>(t1 - t0).count();
    std::cerr << "[scan_corpus] Discovered " << entries.size() << " asym + " << asm_file_count
              << " assembly files in " << disc_s << "s\n";

    // 3. LPT scheduling order (descending asym_bytes) to eliminate head-of-line skew stalls
    std::vector<size_t> order(entries.size());
    for (size_t i = 0; i < entries.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return entries[a].asym_bytes > entries[b].asym_bytes;
    });

    std::atomic<size_t> next_idx{0};
    std::atomic<size_t> done_cnt{0};

    std::vector<std::thread> workers;
    workers.reserve(n_threads);
    for (int t = 0; t < n_threads; ++t) {
        workers.emplace_back([&]() {
            std::string buf;
            buf.reserve(4 * 1024 * 1024);
            while (true) {
                size_t k = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (k >= order.size()) break;
                size_t ei = order[k];
                std::string full_path = asym_dir + "/" + entries[ei].asym_rel_path;
                scan_one_file(full_path, entries[ei], buf);
                size_t d = done_cnt.fetch_add(1, std::memory_order_relaxed) + 1;
                if (d % 50000 == 0 || d == order.size()) {
                    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
                    std::cerr << "[scan_corpus] Progress: " << d << "/" << order.size()
                              << " (" << el << "s)\n";
                }
            }
        });
    }
    for (auto& th : workers) th.join();

    auto t2 = std::chrono::steady_clock::now();
    std::cerr << "[scan_corpus] Parsed all " << entries.size() << " entries in "
              << std::chrono::duration<double>(t2 - t1).count() << "s\n";

    // 4. Write TSV output
    std::ofstream ofs(out_tsv, std::ios::binary);
    ofs << "entry_id\tpdb_id\tasym_rel_path\tasym_bytes\tn_assemblies\tassembly_total_bytes\tasm1_bytes\tassembly_rel_paths\t"
        << "method\traw_method\tresolution\trelease_date\tdeposition_date\t"
        << "n_models\tn_atoms\tn_hetatms\tn_waters\tn_nonbuf_hetatms\tn_anisotrop\tn_chains\tn_residues\t"
        << "max_raw_decimals\tmax_sig_decimals\thas_protein\thas_dna\thas_rna\thas_antibody\thas_nonbuf_ligand\t"
        << "xmin\tymin\tzmin\txmax\tymax\tzmax\tb_mean\tb_std\trg\t"
        << "aa_counts\tna_counts\telem_counts\n";

    std::string line_out;
    line_out.reserve(1024);
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto& r = entries[i];
        std::string asm_paths;
        for (size_t j = 0; j < r.assemblies.size(); ++j) {
            if (j > 0) asm_paths.push_back(';');
            asm_paths.append(r.assemblies[j].rel_path);
        }
        std::string clean_raw_m = r.raw_method;
        for (char& c : clean_raw_m) if (c == '\t' || c == '\n' || c == '\r') c = ' ';

        ofs << i << '\t' << r.pdb_id << '\t' << r.asym_rel_path << '\t' << r.asym_bytes << '\t'
            << r.assemblies.size() << '\t' << r.assembly_total_bytes << '\t' << r.asm1_bytes << '\t'
            << asm_paths << '\t' << r.method << '\t' << clean_raw_m << '\t'
            << r.resolution << '\t' << r.release_date << '\t' << r.deposition_date << '\t'
            << r.n_models << '\t' << r.n_atoms << '\t' << r.n_hetatms << '\t' << r.n_waters << '\t'
            << r.n_nonbuf_hetatms << '\t' << r.n_anisotrop << '\t' << r.n_chains << '\t' << r.n_residues << '\t'
            << static_cast<int>(r.max_raw_decimals) << '\t' << static_cast<int>(r.max_sig_decimals) << '\t'
            << (r.has_protein ? 1 : 0) << '\t' << (r.has_dna ? 1 : 0) << '\t' << (r.has_rna ? 1 : 0) << '\t'
            << (r.has_antibody ? 1 : 0) << '\t' << (r.has_nonbuf_ligand ? 1 : 0) << '\t'
            << r.xmin << '\t' << r.ymin << '\t' << r.zmin << '\t'
            << r.xmax << '\t' << r.ymax << '\t' << r.zmax << '\t'
            << r.b_mean << '\t' << r.b_std << '\t' << r.rg << '\t';

        for (int j = 0; j < 20; ++j) { if (j) ofs << ','; ofs << r.aa_counts[j]; }
        ofs << '\t';
        for (int j = 0; j < 8; ++j) { if (j) ofs << ','; ofs << r.na_counts[j]; }
        ofs << '\t';
        for (int j = 0; j < 12; ++j) { if (j) ofs << ','; ofs << r.elem_counts[j]; }
        ofs << '\n';
    }
    ofs.close();

    auto t3 = std::chrono::steady_clock::now();
    std::cerr << "[scan_corpus] Done! Total wall="
              << std::chrono::duration<double>(t3 - t0).count() << "s -> " << out_tsv << "\n";
    return 0;
}
