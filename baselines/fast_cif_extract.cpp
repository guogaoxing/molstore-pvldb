// Ultra-fast C++20 PyBind11 mmCIF -> Zero-Copy Arrow Buffer Extractor.
// Extracts ALL 7 canonical tables (entries, entities, chains, mod_residues, symmetry_ops,
// atoms, anisotrop) plus assembly_atoms in a single streaming pass with ZERO Python per-row
// overhead, outputting NumPy arrays + Arrow UTF-8 offset/data buffers for pa.Array.from_buffers().
// Guarantees 100% bit-exact IEEE-754 float64 coordinates, occupancy, B-factor, and U_ij.

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace py = pybind11;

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

static inline bool is_ws(char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

static inline void tokenize_cif_line(std::string_view line, std::vector<std::string_view>& out) {
    out.clear();
    size_t n = line.size(), i = 0;
    while (i < n) {
        while (i < n && is_ws(line[i])) ++i;
        if (i >= n || line[i] == '#') break;
        if (line[i] == '\'' || line[i] == '"') {
            char q = line[i++];
            size_t s = i;
            while (i < n) {
                if (line[i] == q && (i + 1 == n || is_ws(line[i + 1]))) break;
                ++i;
            }
            out.emplace_back(line.substr(s, i - s));
            if (i < n && line[i] == q) ++i;
        } else {
            size_t s = i;
            while (i < n && !is_ws(line[i])) ++i;
            out.emplace_back(line.substr(s, i - s));
        }
    }
}

static inline bool is_cif_null(std::string_view sv) {
    return sv.empty() || sv == "?" || sv == ".";
}

static inline double fast_atod(std::string_view sv) {
    if (is_cif_null(sv)) return std::numeric_limits<double>::quiet_NaN();
    char buf[64];
    size_t len = std::min(sv.size(), sizeof(buf) - 1);
    std::memcpy(buf, sv.data(), len);
    buf[len] = '\0';
    char* endp = nullptr;
    double v = std::strtod(buf, &endp);
    return (endp == buf) ? std::numeric_limits<double>::quiet_NaN() : v;
}

static inline int32_t fast_atoi(std::string_view sv, bool& valid) {
    if (is_cif_null(sv)) { valid = false; return 0; }
    int sign = 1;
    size_t i = 0;
    if (sv[0] == '-') { sign = -1; i = 1; }
    else if (sv[0] == '+') { i = 1; }
    if (i >= sv.size() || sv[i] < '0' || sv[i] > '9') { valid = false; return 0; }
    int32_t val = 0;
    for (; i < sv.size(); ++i) {
        char c = sv[i];
        if (c < '0' || c > '9') break;
        val = val * 10 + (c - '0');
    }
    valid = true;
    return sign * val;
}

// Canonical 63-bit 3D Morton code matching canonical_schema.json:
// q(v) = clamp(floor((v + 4096.0) / 8192.0 * ((1 << 21) - 1)), 0, (1 << 21) - 1)
static inline uint64_t split_by_3(uint32_t a) {
    uint64_t x = a & 0x1fffffULL;
    x = (x | (x << 32)) & 0x001f00000000ffffULL;
    x = (x | (x << 16)) & 0x001f0000ff0000ffULL;
    x = (x | (x << 8))  & 0x100f00f00f00f00fULL;
    x = (x | (x << 4))  & 0x10c30c30c30c30c3ULL;
    x = (x | (x << 2))  & 0x1249249249249249ULL;
    return x;
}

static inline uint64_t morton3d(double x, double y, double z) {
    constexpr double scale = static_cast<double>((1u << 21) - 1u) / 8192.0;
    auto q = [&](double v) -> uint32_t {
        if (!std::isfinite(v)) return 0;
        double s = std::floor((v + 4096.0) * scale);
        if (s <= 0.0) return 0u;
        if (s >= static_cast<double>((1u << 21) - 1u)) return (1u << 21) - 1u;
        return static_cast<uint32_t>(s);
    };
    return split_by_3(q(x)) | (split_by_3(q(y)) << 1) | (split_by_3(q(z)) << 2);
}

static inline uint8_t classify_atom_role(std::string_view grp, std::string_view atom_id, std::string_view comp) {
    if (grp == "HETATM") {
        if (comp == "HOH" || comp == "DOD" || comp == "WAT") return 4;
        return 3;
    }
    if (atom_id == "CA" || atom_id == "P" || atom_id == "C4'") return 0;
    if (atom_id == "N" || atom_id == "C" || atom_id == "O" ||
        atom_id == "O5'" || atom_id == "C5'" || atom_id == "C3'" || atom_id == "O3'") return 1;
    return 2;
}

// Helper to wrap a C++ std::vector<T> into a zero-copy NumPy 1D array
template <typename T>
py::array_t<T> vec_to_numpy(std::vector<T>&& vec) {
    auto* ptr = new std::vector<T>(std::move(vec));
    auto capsule = py::capsule(ptr, [](void* p) { delete reinterpret_cast<std::vector<T>*>(p); });
    return py::array_t<T>({static_cast<py::ssize_t>(ptr->size())}, {static_cast<py::ssize_t>(sizeof(T))}, ptr->data(), capsule);
}

// Arrow UTF-8 String column builder (uses int64 offsets so >2 GB string batches never overflow!)
struct StringCol {
    std::vector<int64_t> offsets;
    std::vector<uint8_t> data;
    std::vector<uint8_t> valid; // 1 byte per row if nullable
    bool nullable = false;

    explicit StringCol(bool is_nullable = false) : nullable(is_nullable) {
        offsets.push_back(0);
    }

    void reserve(size_t n_rows, size_t avg_len) {
        offsets.reserve(n_rows + 1);
        data.reserve(n_rows * avg_len);
        if (nullable) valid.reserve(n_rows);
    }

    inline void push(std::string_view sv) {
        if (nullable) {
            if (is_cif_null(sv)) {
                valid.push_back(0);
                offsets.push_back(static_cast<int64_t>(data.size()));
                return;
            }
            valid.push_back(1);
        }
        if (!sv.empty()) {
            size_t old_sz = data.size();
            data.resize(old_sz + sv.size());
            std::memcpy(data.data() + old_sz, sv.data(), sv.size());
        }
        offsets.push_back(static_cast<int64_t>(data.size()));
    }

    inline void push_null() {
        if (nullable) valid.push_back(0);
        offsets.push_back(static_cast<int64_t>(data.size()));
    }

    py::tuple to_py() {
        if (nullable) {
            return py::make_tuple(vec_to_numpy(std::move(offsets)),
                                  vec_to_numpy(std::move(data)),
                                  vec_to_numpy(std::move(valid)));
        }
        return py::make_tuple(vec_to_numpy(std::move(offsets)),
                              vec_to_numpy(std::move(data)),
                              py::none());
    }
};

// Rigid 3D transform (3x3 R + 3x1 t)
struct SymMat {
    double r[9] = {1,0,0, 0,1,0, 0,0,1};
    double t[3] = {0,0,0};
};

static SymMat compose_sym(const SymMat& A, const SymMat& B) {
    SymMat C;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            C.r[i*3+j] = A.r[i*3+0]*B.r[0*3+j] + A.r[i*3+1]*B.r[1*3+j] + A.r[i*3+2]*B.r[2*3+j];
        }
        C.t[i] = A.r[i*3+0]*B.t[0] + A.r[i*3+1]*B.t[1] + A.r[i*3+2]*B.t[2] + A.t[i];
    }
    return C;
}

static bool is_identity_mat(const SymMat& M) {
    const double id[9] = {1,0,0, 0,1,0, 0,0,1};
    for (int i = 0; i < 9; ++i) if (std::abs(M.r[i] - id[i]) > 1e-6) return false;
    for (int i = 0; i < 3; ++i) if (std::abs(M.t[i]) > 1e-6) return false;
    return true;
}

// Parse wwPDB _pdbx_struct_assembly_gen.oper_expression such as "1", "1,2", "1-60", "(1-60)(61-88)", "(X0)(1-60)"
static std::vector<std::vector<std::string>> expand_oper_expression(std::string_view expr) {
    // Split into parenthesized factor groups; if no parens, single factor group.
    std::vector<std::vector<std::string>> groups;
    auto parse_list = [](std::string_view s) -> std::vector<std::string> {
        std::vector<std::string> out;
        size_t i = 0, n = s.size();
        while (i < n) {
            size_t c = s.find(',', i);
            if (c == std::string_view::npos) c = n;
            std::string_view item = s.substr(i, c - i);
            // Check integer range a-b
            size_t dash = item.find('-');
            if (dash != std::string_view::npos && dash > 0 && dash + 1 < item.size()) {
                bool ok1 = false, ok2 = false;
                int a = fast_atoi(item.substr(0, dash), ok1);
                int b = fast_atoi(item.substr(dash + 1), ok2);
                // Ensure purely numeric on both sides
                bool all_dig = ok1 && ok2;
                for (char ch : item.substr(0, dash)) if (ch < '0' || ch > '9') all_dig = false;
                for (char ch : item.substr(dash + 1)) if (ch < '0' || ch > '9') all_dig = false;
                if (all_dig && a <= b && (b - a) <= 10000) {
                    for (int k = a; k <= b; ++k) out.push_back(std::to_string(k));
                } else {
                    out.emplace_back(item);
                }
            } else if (!item.empty()) {
                out.emplace_back(item);
            }
            i = c + 1;
        }
        return out;
    };

    if (expr.find('(') == std::string_view::npos) {
        groups.push_back(parse_list(expr));
    } else {
        size_t i = 0, n = expr.size();
        while (i < n) {
            size_t lp = expr.find('(', i);
            if (lp == std::string_view::npos) break;
            size_t rp = expr.find(')', lp + 1);
            if (rp == std::string_view::npos) break;
            groups.push_back(parse_list(expr.substr(lp + 1, rp - lp - 1)));
            i = rp + 1;
        }
    }

    // Cartesian product of groups
    std::vector<std::vector<std::string>> res;
    res.push_back({});
    for (const auto& g : groups) {
        if (g.empty()) continue;
        std::vector<std::vector<std::string>> next;
        next.reserve(res.size() * g.size());
        for (const auto& prefix : res) {
            for (const auto& op : g) {
                auto comb = prefix;
                comb.push_back(op);
                next.push_back(std::move(comb));
            }
        }
        res = std::move(next);
    }
    return res;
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

static bool is_valid_iso_date(std::string_view sv) {
    return sv.size() == 10 && sv[4] == '-' && sv[7] == '-' && (sv[0] == '1' || sv[0] == '2');
}

// Extract a batch of ASYM mmCIF files into all 7 canonical tables.
// inputs: list of tuples (entry_id: int, pdb_id: str, full_path: str, n_assemblies: int, modality: str, modality_mask: int, has_protein: bool, has_dna: bool, has_rna: bool, has_ligand: bool, has_antibody: bool)
py::dict extract_asym_batch(const std::vector<py::tuple>& items, bool include_atoms = true, bool include_anisotrop = true) {
    // --- Table 1: entries ---
    std::vector<int32_t> e_entry_id; StringCol e_pdb_id; StringCol e_method; StringCol e_raw_method;
    std::vector<float> e_resolution; std::vector<uint8_t> e_res_valid;
    StringCol e_rel_date; std::vector<int16_t> e_rel_year; StringCol e_dep_date(true);
    std::vector<int32_t> e_n_models, e_n_entities, e_n_chains, e_n_residues, e_n_atoms, e_n_hetatms, e_n_waters, e_n_aniso;
    std::vector<int16_t> e_n_asm; std::vector<int8_t> e_max_dec;
    StringCol e_modality; std::vector<uint16_t> e_mod_mask;
    std::vector<uint8_t> e_has_prot, e_has_dna, e_has_rna, e_has_lig, e_has_ab;
    std::vector<float> e_xmin, e_ymin, e_zmin, e_xmax, e_ymax, e_zmax;
    std::vector<uint8_t> e_bbox_valid;

    // --- Table 2: entities ---
    std::vector<int32_t> ent_entry_id; StringCol ent_pdb_id, ent_id, ent_type;
    StringCol ent_poly_type(true), ent_seq(true), ent_desc(true);
    std::vector<int32_t> ent_seq_len;

    // --- Table 3: chains ---
    std::vector<int32_t> ch_entry_id; StringCol ch_pdb_id, ch_label_asym, ch_auth_asym, ch_ent_id;
    StringCol ch_poly_type(true);
    std::vector<int32_t> ch_seqres_len, ch_res_cnt, ch_bb_cnt, ch_atom_cnt;
    std::vector<float> ch_xmin, ch_ymin, ch_zmin, ch_xmax, ch_ymax, ch_zmax;
    std::vector<uint8_t> ch_bbox_valid;

    // --- Table 4: mod_residues ---
    std::vector<int32_t> mr_entry_id; StringCol mr_pdb_id, mr_mod_id;
    StringCol mr_label_asym(true), mr_auth_asym(true);
    std::vector<int32_t> mr_label_seq; std::vector<uint8_t> mr_label_seq_v;
    std::vector<int32_t> mr_auth_seq; std::vector<uint8_t> mr_auth_seq_v;
    StringCol mr_ins(true), mr_comp, mr_parent(true), mr_details(true);

    // --- Table 5: symmetry_ops ---
    std::vector<int32_t> sy_entry_id; StringCol sy_pdb_id, sy_asm_id;
    std::vector<int16_t> sy_asm_idx; std::vector<int32_t> sy_inst_idx;
    StringCol sy_asym_id, sy_oper_id; std::vector<uint8_t> sy_is_id;
    std::vector<double> sy_r00, sy_r01, sy_r02, sy_r10, sy_r11, sy_r12, sy_r20, sy_r21, sy_r22, sy_t0, sy_t1, sy_t2;

    // --- Table 6: atoms ---
    std::vector<int32_t> a_entry_id; StringCol a_pdb_id;
    std::vector<int32_t> a_atom_id;
    StringCol a_grp, a_elem, a_latom, a_lalt(true), a_lcomp, a_lasym, a_lent;
    std::vector<int32_t> a_lseq; std::vector<uint8_t> a_lseq_v;
    StringCol a_ins(true);
    std::vector<double> a_x, a_y, a_z, a_occ, a_bfac;
    std::vector<int16_t> a_chg; std::vector<uint8_t> a_chg_v;
    std::vector<int32_t> a_aseq;
    StringCol a_acomp, a_aasym, a_aatom;
    std::vector<int16_t> a_model;
    std::vector<uint8_t> a_role;
    std::vector<uint64_t> a_morton;

    // --- Table 7: anisotrop ---
    std::vector<int32_t> an_entry_id; StringCol an_pdb_id;
    std::vector<int32_t> an_atom_id;
    std::vector<double> an_u11, an_u22, an_u33, an_u12, an_u13, an_u23;

    // Pre-reserve roughly for batch
    size_t est_atoms = include_atoms ? items.size() * 12000 : 16;
    if (include_atoms) {
        a_entry_id.reserve(est_atoms); a_pdb_id.reserve(est_atoms, 4);
        a_atom_id.reserve(est_atoms); a_grp.reserve(est_atoms, 4);
        a_elem.reserve(est_atoms, 2); a_latom.reserve(est_atoms, 3);
        a_lalt.reserve(est_atoms, 1); a_lcomp.reserve(est_atoms, 3);
        a_lasym.reserve(est_atoms, 2); a_lent.reserve(est_atoms, 2);
        a_lseq.reserve(est_atoms); a_lseq_v.reserve(est_atoms);
        a_ins.reserve(est_atoms, 1);
        a_x.reserve(est_atoms); a_y.reserve(est_atoms); a_z.reserve(est_atoms);
        a_occ.reserve(est_atoms); a_bfac.reserve(est_atoms);
        a_chg.reserve(est_atoms); a_chg_v.reserve(est_atoms);
        a_aseq.reserve(est_atoms);
        a_acomp.reserve(est_atoms, 3); a_aasym.reserve(est_atoms, 2); a_aatom.reserve(est_atoms, 3);
        a_model.reserve(est_atoms); a_role.reserve(est_atoms); a_morton.reserve(est_atoms);
    }

    std::string buf;
    buf.reserve(4 * 1024 * 1024);
    std::vector<std::string_view> toks;
    toks.reserve(40);

    for (const auto& item : items) {
        int32_t entry_id = item[0].cast<int32_t>();
        std::string pdb_id = item[1].cast<std::string>();
        std::string full_path = item[2].cast<std::string>();
        int16_t n_asm = item[3].cast<int16_t>();
        std::string modality = item[4].cast<std::string>();
        uint16_t mod_mask = item[5].cast<uint16_t>();
        uint8_t has_prot = item[6].cast<bool>() ? 1 : 0;
        uint8_t has_dna = item[7].cast<bool>() ? 1 : 0;
        uint8_t has_rna = item[8].cast<bool>() ? 1 : 0;
        uint8_t has_lig = item[9].cast<bool>() ? 1 : 0;
        uint8_t has_ab = item[10].cast<bool>() ? 1 : 0;

        std::ifstream ifs(full_path, std::ios::binary | std::ios::ate);
        if (!ifs) continue;
        std::streamsize fsz = ifs.tellg();
        if (fsz <= 0) continue;
        buf.resize(static_cast<size_t>(fsz));
        ifs.seekg(0, std::ios::beg);
        if (!ifs.read(buf.data(), fsz)) continue;

        const char* data = buf.data();
        const size_t N = buf.size();

        // Per-file accumulators
        std::string raw_method = "UNKNOWN", release_date, deposition_date;
        double res_refine = -1.0, res_em = -1.0, res_reflns = -1.0;

        struct EntInfo {
            std::string type;
            std::string desc;
            std::string poly_type;
            std::string seq_can;
        };
        std::unordered_map<std::string, EntInfo> ent_map;
        std::vector<std::string> ent_order;

        std::unordered_map<std::string, SymMat> op_map;
        struct AsmGenRow {
            std::string asm_id;
            std::string oper_expr;
            std::string asym_list;
        };
        std::vector<AsmGenRow> asm_gens;

        struct ChainAcc {
            std::string auth_asym;
            std::string ent_id;
            int32_t atom_cnt = 0;
            std::unordered_map<int32_t, uint8_t> res_bb_mask; // bit0=N, bit1=CA, bit2=C, bit3=P, bit4=C4'
            double xmin = 1e30, ymin = 1e30, zmin = 1e30;
            double xmax = -1e30, ymax = -1e30, zmax = -1e30;
        };
        std::unordered_map<std::string, ChainAcc> chain_map;
        std::vector<std::string> chain_order;

        int32_t n_models = 1, n_atoms = 0, n_het = 0, n_wat = 0, n_aniso = 0;
        int8_t max_dec = 0;
        double exmin = 1e30, eymin = 1e30, ezmin = 1e30;
        double exmax = -1e30, eymax = -1e30, ezmax = -1e30;

        enum LoopKind {
            LP_NONE, LP_EXPTL, LP_REFINE, LP_EM, LP_REFLNS, LP_REV,
            LP_ENT, LP_EPOLY, LP_MODRES, LP_OPER, LP_ASMGEN, LP_ATOM, LP_ANISO, LP_OTHER
        };
        bool in_hdr = false, in_body = false;
        LoopKind lkind = LP_NONE;
        std::unordered_map<std::string_view, int> colmap;
        int col_n = 0;

        // Fast cached indices for _atom_site and _atom_site_anisotrop
        int c_id=-1, c_grp=-1, c_el=-1, c_lat=-1, c_lalt=-1, c_lcmp=-1, c_las=-1, c_lent=-1;
        int c_lseq=-1, c_ins=-1, c_x=-1, c_y=-1, c_z=-1, c_occ=-1, c_b=-1, c_chg=-1;
        int c_aseq=-1, c_acmp=-1, c_aas=-1, c_aat=-1, c_mod=-1;
        int an_id=-1, an_11=-1, an_22=-1, an_33=-1, an_12=-1, an_13=-1, an_23=-1;

        // Multiline semicolon value support for _entity / _entity_poly
        bool in_semi = false;
        std::string semi_acc;
        std::vector<std::string> pending_row_tokens;
        std::string kv_pending_tag;

        auto strip_ws = [](std::string& s) {
            s.erase(std::remove_if(s.begin(), s.end(), [](char c){ return is_ws(c); }), s.end());
        };

        auto flush_loop_row = [&](LoopKind kind, const std::vector<std::string>& row) {
            auto get = [&](std::string_view k) -> std::string_view {
                auto it = colmap.find(k);
                if (it == colmap.end() || it->second >= static_cast<int>(row.size())) return "";
                return row[it->second];
            };
            if (kind == LP_EXPTL) {
                auto m = get("method");
                if (!m.empty() && raw_method == "UNKNOWN") raw_method = std::string(m);
            } else if (kind == LP_REFINE) {
                if (res_refine < 0) { double v = fast_atod(get("ls_d_res_high")); if (std::isfinite(v) && v > 0) res_refine = v; }
            } else if (kind == LP_EM) {
                if (res_em < 0) { double v = fast_atod(get("resolution")); if (std::isfinite(v) && v > 0) res_em = v; }
            } else if (kind == LP_REFLNS) {
                if (res_reflns < 0) { double v = fast_atod(get("d_resolution_high")); if (std::isfinite(v) && v > 0) res_reflns = v; }
            } else if (kind == LP_REV) {
                auto dt = get("revision_date");
                if (is_valid_iso_date(dt) && (release_date.empty() || dt < release_date)) release_date = std::string(dt);
            } else if (kind == LP_ENT) {
                std::string eid(get("id"));
                if (!eid.empty()) {
                    if (ent_map.find(eid) == ent_map.end()) ent_order.push_back(eid);
                    auto& ei = ent_map[eid];
                    ei.type = std::string(get("type"));
                    auto d = get("pdbx_description");
                    if (!is_cif_null(d)) ei.desc = std::string(d);
                }
            } else if (kind == LP_EPOLY) {
                std::string eid(get("entity_id"));
                if (!eid.empty()) {
                    if (ent_map.find(eid) == ent_map.end()) ent_order.push_back(eid);
                    auto& ei = ent_map[eid];
                    auto pt = get("type");
                    if (!is_cif_null(pt)) ei.poly_type = std::string(pt);
                    auto sq = get("pdbx_seq_one_letter_code_can");
                    if (!is_cif_null(sq)) {
                        ei.seq_can = std::string(sq);
                        strip_ws(ei.seq_can);
                    }
                }
            } else if (kind == LP_MODRES) {
                mr_entry_id.push_back(entry_id);
                mr_pdb_id.push(pdb_id);
                mr_mod_id.push(get("id"));
                mr_label_asym.push(get("label_asym_id"));
                mr_auth_asym.push(get("auth_asym_id"));
                bool ok1 = false, ok2 = false;
                int32_t ls = fast_atoi(get("label_seq_id"), ok1);
                int32_t as = fast_atoi(get("auth_seq_id"), ok2);
                mr_label_seq.push_back(ls); mr_label_seq_v.push_back(ok1 ? 1 : 0);
                mr_auth_seq.push_back(as); mr_auth_seq_v.push_back(ok2 ? 1 : 0);
                mr_ins.push(get("PDB_ins_code"));
                mr_comp.push(get("label_comp_id"));
                mr_parent.push(get("parent_comp_id"));
                mr_details.push(get("details"));
            } else if (kind == LP_OPER) {
                std::string oid(get("id"));
                if (!oid.empty()) {
                    SymMat sm;
                    sm.r[0] = fast_atod(get("matrix[1][1]")); sm.r[1] = fast_atod(get("matrix[1][2]")); sm.r[2] = fast_atod(get("matrix[1][3]"));
                    sm.r[3] = fast_atod(get("matrix[2][1]")); sm.r[4] = fast_atod(get("matrix[2][2]")); sm.r[5] = fast_atod(get("matrix[2][3]"));
                    sm.r[6] = fast_atod(get("matrix[3][1]")); sm.r[7] = fast_atod(get("matrix[3][2]")); sm.r[8] = fast_atod(get("matrix[3][3]"));
                    sm.t[0] = fast_atod(get("vector[1]"));    sm.t[1] = fast_atod(get("vector[2]"));    sm.t[2] = fast_atod(get("vector[3]"));
                    bool valid = true;
                    for (int k = 0; k < 9; ++k) if (!std::isfinite(sm.r[k])) valid = false;
                    for (int k = 0; k < 3; ++k) if (!std::isfinite(sm.t[k])) valid = false;
                    if (valid) op_map[oid] = sm;
                }
            } else if (kind == LP_ASMGEN) {
                AsmGenRow agr;
                agr.asm_id = std::string(get("assembly_id"));
                agr.oper_expr = std::string(get("oper_expression"));
                agr.asym_list = std::string(get("asym_id_list"));
                if (!agr.asm_id.empty()) asm_gens.push_back(std::move(agr));
            }
        };

        auto process_atom_line = [&](std::string_view line) {
            tokenize_cif_line(line, toks);
            int nt = static_cast<int>(toks.size());
            if (nt < 10) return;

            bool ok = false;
            int32_t aid = (c_id >= 0 && c_id < nt) ? fast_atoi(toks[c_id], ok) : (n_atoms + 1);
            std::string_view grp = (c_grp >= 0 && c_grp < nt) ? toks[c_grp] : "ATOM";
            std::string_view elem = (c_el >= 0 && c_el < nt) ? toks[c_el] : "";
            std::string_view lat = (c_lat >= 0 && c_lat < nt) ? toks[c_lat] : "";
            std::string_view lalt = (c_lalt >= 0 && c_lalt < nt) ? toks[c_lalt] : ".";
            std::string_view lcmp = (c_lcmp >= 0 && c_lcmp < nt) ? toks[c_lcmp] : "";
            std::string_view las = (c_las >= 0 && c_las < nt) ? toks[c_las] : "";
            std::string_view lent = (c_lent >= 0 && c_lent < nt) ? toks[c_lent] : "";
            bool lseq_ok = false;
            int32_t lseq = (c_lseq >= 0 && c_lseq < nt) ? fast_atoi(toks[c_lseq], lseq_ok) : 0;
            std::string_view ins = (c_ins >= 0 && c_ins < nt) ? toks[c_ins] : "?";

            std::string_view sx = (c_x >= 0 && c_x < nt) ? toks[c_x] : "0";
            std::string_view sy = (c_y >= 0 && c_y < nt) ? toks[c_y] : "0";
            std::string_view sz = (c_z >= 0 && c_z < nt) ? toks[c_z] : "0";
            double x = fast_atod(sx), y = fast_atod(sy), z = fast_atod(sz);
            if (!std::isfinite(x)) x = 0.0;
            if (!std::isfinite(y)) y = 0.0;
            if (!std::isfinite(z)) z = 0.0;

            double occ = (c_occ >= 0 && c_occ < nt) ? fast_atod(toks[c_occ]) : 1.0;
            double bfac = (c_b >= 0 && c_b < nt) ? fast_atod(toks[c_b]) : 0.0;
            if (!std::isfinite(occ)) occ = 1.0;
            if (!std::isfinite(bfac)) bfac = 0.0;

            bool chg_ok = false;
            int16_t chg = (c_chg >= 0 && c_chg < nt) ? static_cast<int16_t>(fast_atoi(toks[c_chg], chg_ok)) : 0;
            bool aseq_ok = false;
            int32_t aseq = (c_aseq >= 0 && c_aseq < nt) ? fast_atoi(toks[c_aseq], aseq_ok) : lseq;
            std::string_view acmp = (c_acmp >= 0 && c_acmp < nt) ? toks[c_acmp] : lcmp;
            std::string_view aas = (c_aas >= 0 && c_aas < nt) ? toks[c_aas] : las;
            std::string_view aat = (c_aat >= 0 && c_aat < nt) ? toks[c_aat] : lat;
            bool mod_ok = false;
            int16_t mod = (c_mod >= 0 && c_mod < nt) ? static_cast<int16_t>(fast_atoi(toks[c_mod], mod_ok)) : 1;
            if (!mod_ok) mod = 1;

            uint8_t role = classify_atom_role(grp, lat, lcmp);
            uint64_t mcode = morton3d(x, y, z);

            n_atoms++;
            if (mod > n_models) n_models = mod;
            if (grp == "HETATM") {
                n_het++;
                if (role == 4) n_wat++;
            }

            // Decimal count check
            auto chk_dec = [&](std::string_view t) {
                size_t dp = t.find('.');
                if (dp == std::string_view::npos) return;
                int d = 0;
                for (size_t i = dp + 1; i < t.size(); ++i) {
                    if (t[i] >= '0' && t[i] <= '9') ++d;
                    else break;
                }
                while (d > 0 && t[dp + d] == '0') --d;
                if (d > max_dec) max_dec = static_cast<int8_t>(std::min(d, 15));
            };
            chk_dec(sx); chk_dec(sy); chk_dec(sz);

            if (mod <= 1) {
                if (x < exmin) exmin = x; if (x > exmax) exmax = x;
                if (y < eymin) eymin = y; if (y > eymax) eymax = y;
                if (z < ezmin) ezmin = z; if (z > ezmax) ezmax = z;

                std::string ck(las);
                auto it_ch = chain_map.find(ck);
                if (it_ch == chain_map.end()) {
                    chain_order.push_back(ck);
                    it_ch = chain_map.emplace(ck, ChainAcc{}).first;
                    it_ch->second.auth_asym = std::string(aas);
                    it_ch->second.ent_id = std::string(lent);
                }
                auto& ca = it_ch->second;
                ca.atom_cnt++;
                if (x < ca.xmin) ca.xmin = x; if (x > ca.xmax) ca.xmax = x;
                if (y < ca.ymin) ca.ymin = y; if (y > ca.ymax) ca.ymax = y;
                if (z < ca.zmin) ca.zmin = z; if (z > ca.zmax) ca.zmax = z;
                if (grp == "ATOM" && lseq_ok) {
                    uint8_t& bm = ca.res_bb_mask[lseq];
                    if (lat == "N") bm |= 1;
                    else if (lat == "CA") bm |= 2;
                    else if (lat == "C") bm |= 4;
                    else if (lat == "P") bm |= 8;
                    else if (lat == "C4'") bm |= 16;
                }
            }

            if (include_atoms) {
                a_entry_id.push_back(entry_id);
                a_pdb_id.push(pdb_id);
                a_atom_id.push_back(aid);
                a_grp.push(grp);
                a_elem.push(elem);
                a_latom.push(lat);
                a_lalt.push(lalt);
                a_lcomp.push(lcmp);
                a_lasym.push(las);
                a_lent.push(lent);
                a_lseq.push_back(lseq); a_lseq_v.push_back(lseq_ok ? 1 : 0);
                a_ins.push(ins);
                a_x.push_back(x); a_y.push_back(y); a_z.push_back(z);
                a_occ.push_back(occ); a_bfac.push_back(bfac);
                a_chg.push_back(chg); a_chg_v.push_back(chg_ok ? 1 : 0);
                a_aseq.push_back(aseq);
                a_acomp.push(acmp); a_aasym.push(aas); a_aatom.push(aat);
                a_model.push_back(mod);
                a_role.push_back(role);
                a_morton.push_back(mcode);
            }
        };

        auto process_aniso_line = [&](std::string_view line) {
            tokenize_cif_line(line, toks);
            int nt = static_cast<int>(toks.size());
            if (nt < 7) return;
            n_aniso++;
            if (!include_anisotrop) return;
            bool ok = false;
            int32_t aid = (an_id >= 0 && an_id < nt) ? fast_atoi(toks[an_id], ok) : n_aniso;
            double u11 = (an_11 >= 0 && an_11 < nt) ? fast_atod(toks[an_11]) : 0.0;
            double u22 = (an_22 >= 0 && an_22 < nt) ? fast_atod(toks[an_22]) : 0.0;
            double u33 = (an_33 >= 0 && an_33 < nt) ? fast_atod(toks[an_33]) : 0.0;
            double u12 = (an_12 >= 0 && an_12 < nt) ? fast_atod(toks[an_12]) : 0.0;
            double u13 = (an_13 >= 0 && an_13 < nt) ? fast_atod(toks[an_13]) : 0.0;
            double u23 = (an_23 >= 0 && an_23 < nt) ? fast_atod(toks[an_23]) : 0.0;
            an_entry_id.push_back(entry_id);
            an_pdb_id.push(pdb_id);
            an_atom_id.push_back(aid);
            an_u11.push_back(std::isfinite(u11) ? u11 : 0.0);
            an_u22.push_back(std::isfinite(u22) ? u22 : 0.0);
            an_u33.push_back(std::isfinite(u33) ? u33 : 0.0);
            an_u12.push_back(std::isfinite(u12) ? u12 : 0.0);
            an_u13.push_back(std::isfinite(u13) ? u13 : 0.0);
            an_u23.push_back(std::isfinite(u23) ? u23 : 0.0);
        };

        // Single-value metadata accumulators for non-loop key-value blocks
        std::unordered_map<std::string, std::string> kv_oper, kv_asmgen, kv_ent, kv_epoly, kv_modres;

        auto flush_kv_single = [&]() {
            if (!kv_ent.empty()) {
                std::string eid = kv_ent["id"];
                if (!eid.empty()) {
                    if (ent_map.find(eid) == ent_map.end()) ent_order.push_back(eid);
                    auto& ei = ent_map[eid];
                    if (kv_ent.count("type")) ei.type = kv_ent["type"];
                    if (kv_ent.count("pdbx_description") && !is_cif_null(kv_ent["pdbx_description"])) ei.desc = kv_ent["pdbx_description"];
                }
                kv_ent.clear();
            }
            if (!kv_epoly.empty()) {
                std::string eid = kv_epoly["entity_id"];
                if (!eid.empty()) {
                    if (ent_map.find(eid) == ent_map.end()) ent_order.push_back(eid);
                    auto& ei = ent_map[eid];
                    if (kv_epoly.count("type") && !is_cif_null(kv_epoly["type"])) ei.poly_type = kv_epoly["type"];
                    if (kv_epoly.count("pdbx_seq_one_letter_code_can") && !is_cif_null(kv_epoly["pdbx_seq_one_letter_code_can"])) {
                        ei.seq_can = kv_epoly["pdbx_seq_one_letter_code_can"];
                        strip_ws(ei.seq_can);
                    }
                }
                kv_epoly.clear();
            }
            if (!kv_oper.empty()) {
                std::string oid = kv_oper["id"];
                if (!oid.empty()) {
                    SymMat sm;
                    sm.r[0] = fast_atod(kv_oper["matrix[1][1]"]); sm.r[1] = fast_atod(kv_oper["matrix[1][2]"]); sm.r[2] = fast_atod(kv_oper["matrix[1][3]"]);
                    sm.r[3] = fast_atod(kv_oper["matrix[2][1]"]); sm.r[4] = fast_atod(kv_oper["matrix[2][2]"]); sm.r[5] = fast_atod(kv_oper["matrix[2][3]"]);
                    sm.r[6] = fast_atod(kv_oper["matrix[3][1]"]); sm.r[7] = fast_atod(kv_oper["matrix[3][2]"]); sm.r[8] = fast_atod(kv_oper["matrix[3][3]"]);
                    sm.t[0] = fast_atod(kv_oper["vector[1]"]);    sm.t[1] = fast_atod(kv_oper["vector[2]"]);    sm.t[2] = fast_atod(kv_oper["vector[3]"]);
                    bool ok = true;
                    for (int k = 0; k < 9; ++k) if (!std::isfinite(sm.r[k])) ok = false;
                    for (int k = 0; k < 3; ++k) if (!std::isfinite(sm.t[k])) ok = false;
                    if (ok) op_map[oid] = sm;
                }
                kv_oper.clear();
            }
            if (!kv_asmgen.empty()) {
                if (!kv_asmgen["assembly_id"].empty()) {
                    asm_gens.push_back({kv_asmgen["assembly_id"], kv_asmgen["oper_expression"], kv_asmgen["asym_id_list"]});
                }
                kv_asmgen.clear();
            }
            if (!kv_modres.empty()) {
                mr_entry_id.push_back(entry_id);
                mr_pdb_id.push(pdb_id);
                mr_mod_id.push(kv_modres["id"]);
                mr_label_asym.push(kv_modres["label_asym_id"]);
                mr_auth_asym.push(kv_modres["auth_asym_id"]);
                bool ok1=false, ok2=false;
                int32_t ls = fast_atoi(kv_modres["label_seq_id"], ok1);
                int32_t as = fast_atoi(kv_modres["auth_seq_id"], ok2);
                mr_label_seq.push_back(ls); mr_label_seq_v.push_back(ok1 ? 1 : 0);
                mr_auth_seq.push_back(as); mr_auth_seq_v.push_back(ok2 ? 1 : 0);
                mr_ins.push(kv_modres["PDB_ins_code"]);
                mr_comp.push(kv_modres["label_comp_id"]);
                mr_parent.push(kv_modres["parent_comp_id"]);
                mr_details.push(kv_modres["details"]);
                kv_modres.clear();
            }
        };

        auto assign_kv = [&](std::string_view full_tag, std::string_view val) {
            if (full_tag == "_exptl.method" && raw_method == "UNKNOWN") raw_method = std::string(val);
            else if (full_tag == "_refine.ls_d_res_high" && res_refine < 0) { double v = fast_atod(val); if (std::isfinite(v) && v > 0) res_refine = v; }
            else if (full_tag == "_em_3d_reconstruction.resolution" && res_em < 0) { double v = fast_atod(val); if (std::isfinite(v) && v > 0) res_em = v; }
            else if (full_tag == "_reflns.d_resolution_high" && res_reflns < 0) { double v = fast_atod(val); if (std::isfinite(v) && v > 0) res_reflns = v; }
            else if (full_tag == "_pdbx_audit_revision_history.revision_date") {
                if (is_valid_iso_date(val) && (release_date.empty() || val < release_date)) release_date = std::string(val);
            } else if (full_tag == "_pdbx_database_status.recvd_initial_deposition_date") {
                if (is_valid_iso_date(val)) deposition_date = std::string(val);
            } else if (full_tag.starts_with("_entity.")) kv_ent[std::string(full_tag.substr(8))] = std::string(val);
            else if (full_tag.starts_with("_entity_poly.")) kv_epoly[std::string(full_tag.substr(13))] = std::string(val);
            else if (full_tag.starts_with("_pdbx_struct_oper_list.")) kv_oper[std::string(full_tag.substr(23))] = std::string(val);
            else if (full_tag.starts_with("_pdbx_struct_assembly_gen.")) kv_asmgen[std::string(full_tag.substr(26))] = std::string(val);
            else if (full_tag.starts_with("_pdbx_struct_mod_residue.")) kv_modres[std::string(full_tag.substr(25))] = std::string(val);
        };

        size_t pos = 0;
        while (pos < N) {
            size_t nl = pos;
            while (nl < N && data[nl] != '\n') ++nl;
            size_t len = nl - pos;
            if (len > 0 && data[pos + len - 1] == '\r') --len;
            std::string_view line(data + pos, len);
            pos = (nl < N) ? (nl + 1) : N;

            if (in_semi) {
                if (!line.empty() && line[0] == ';') {
                    in_semi = false;
                    if (!kv_pending_tag.empty()) {
                        assign_kv(kv_pending_tag, semi_acc);
                        kv_pending_tag.clear();
                    } else if (in_body && lkind != LP_OTHER && lkind != LP_NONE) {
                        pending_row_tokens.push_back(semi_acc);
                        if (static_cast<int>(pending_row_tokens.size()) >= col_n) {
                            flush_loop_row(lkind, pending_row_tokens);
                            pending_row_tokens.clear();
                        }
                    }
                    semi_acc.clear();
                } else {
                    if (!semi_acc.empty()) semi_acc.push_back('\n');
                    semi_acc.append(line);
                }
                continue;
            }

            if (line.empty()) continue;

            if (line[0] == ';') {
                in_semi = true;
                semi_acc.assign(line.substr(1));
                continue;
            }

            if (line[0] == '#') {
                in_hdr = false; in_body = false; lkind = LP_NONE;
                pending_row_tokens.clear();
                kv_pending_tag.clear();
                flush_kv_single();
                continue;
            }

            // Ultra-fast paths for _atom_site and _atom_site_anisotrop
            if (in_body && lkind == LP_ATOM) {
                if (line[0] == '_' || line.starts_with("loop_") || line.starts_with("data_")) {
                    in_body = false; lkind = LP_NONE;
                } else {
                    process_atom_line(line);
                    continue;
                }
            }
            if (in_body && lkind == LP_ANISO) {
                if (line[0] == '_' || line.starts_with("loop_") || line.starts_with("data_")) {
                    in_body = false; lkind = LP_NONE;
                } else {
                    process_aniso_line(line);
                    continue;
                }
            }

            if (line.starts_with("loop_")) {
                flush_kv_single();
                kv_pending_tag.clear();
                in_hdr = true; in_body = false; lkind = LP_NONE;
                colmap.clear(); col_n = 0; pending_row_tokens.clear();
                c_id=c_grp=c_el=c_lat=c_lalt=c_lcmp=c_las=c_lent=-1;
                c_lseq=c_ins=c_x=c_y=c_z=c_occ=c_b=c_chg=-1;
                c_aseq=c_acmp=c_aas=c_aat=c_mod=-1;
                an_id=an_11=an_22=an_33=an_12=an_13=an_23=-1;
                continue;
            }

            if (in_hdr) {
                if (line[0] == '_') {
                    size_t te = 0;
                    while (te < line.size() && !is_ws(line[te])) ++te;
                    std::string_view tag = line.substr(0, te);
                    size_t dot = tag.find('.');
                    std::string_view col = (dot != std::string_view::npos) ? tag.substr(dot + 1) : tag;

                    if (tag.starts_with("_atom_site.")) {
                        lkind = LP_ATOM;
                        if (col == "id") c_id = col_n;
                        else if (col == "group_PDB") c_grp = col_n;
                        else if (col == "type_symbol") c_el = col_n;
                        else if (col == "label_atom_id") c_lat = col_n;
                        else if (col == "label_alt_id") c_lalt = col_n;
                        else if (col == "label_comp_id") c_lcmp = col_n;
                        else if (col == "label_asym_id") c_las = col_n;
                        else if (col == "label_entity_id") c_lent = col_n;
                        else if (col == "label_seq_id") c_lseq = col_n;
                        else if (col == "pdbx_PDB_ins_code") c_ins = col_n;
                        else if (col == "Cartn_x") c_x = col_n;
                        else if (col == "Cartn_y") c_y = col_n;
                        else if (col == "Cartn_z") c_z = col_n;
                        else if (col == "occupancy") c_occ = col_n;
                        else if (col == "B_iso_or_equiv") c_b = col_n;
                        else if (col == "pdbx_formal_charge") c_chg = col_n;
                        else if (col == "auth_seq_id") c_aseq = col_n;
                        else if (col == "auth_comp_id") c_acmp = col_n;
                        else if (col == "auth_asym_id") c_aas = col_n;
                        else if (col == "auth_atom_id") c_aat = col_n;
                        else if (col == "pdbx_PDB_model_num") c_mod = col_n;
                    } else if (tag.starts_with("_atom_site_anisotrop.")) {
                        lkind = LP_ANISO;
                        if (col == "id") an_id = col_n;
                        else if (col == "U[1][1]") an_11 = col_n;
                        else if (col == "U[2][2]") an_22 = col_n;
                        else if (col == "U[3][3]") an_33 = col_n;
                        else if (col == "U[1][2]") an_12 = col_n;
                        else if (col == "U[1][3]") an_13 = col_n;
                        else if (col == "U[2][3]") an_23 = col_n;
                    } else {
                        if (tag.starts_with("_exptl.")) lkind = LP_EXPTL;
                        else if (tag.starts_with("_refine.")) lkind = LP_REFINE;
                        else if (tag.starts_with("_em_3d_reconstruction.")) lkind = LP_EM;
                        else if (tag.starts_with("_reflns.")) lkind = LP_REFLNS;
                        else if (tag.starts_with("_pdbx_audit_revision_history.")) lkind = LP_REV;
                        else if (tag.starts_with("_entity.")) lkind = LP_ENT;
                        else if (tag.starts_with("_entity_poly.")) lkind = LP_EPOLY;
                        else if (tag.starts_with("_pdbx_struct_mod_residue.")) lkind = LP_MODRES;
                        else if (tag.starts_with("_pdbx_struct_oper_list.")) lkind = LP_OPER;
                        else if (tag.starts_with("_pdbx_struct_assembly_gen.")) lkind = LP_ASMGEN;
                        else if (lkind == LP_NONE) lkind = LP_OTHER;
                        if (lkind != LP_OTHER) colmap[col] = col_n;
                    }
                    col_n++;
                    continue;
                } else {
                    in_hdr = false; in_body = true;
                }
            }

            if (in_body) {
                if (line[0] == '_' || line.starts_with("data_")) {
                    in_body = false; lkind = LP_NONE; pending_row_tokens.clear();
                } else {
                    if (lkind == LP_OTHER) continue;
                    if (lkind == LP_ATOM) { process_atom_line(line); continue; }
                    if (lkind == LP_ANISO) { process_aniso_line(line); continue; }
                    tokenize_cif_line(line, toks);
                    for (auto t : toks) {
                        pending_row_tokens.emplace_back(t);
                        if (static_cast<int>(pending_row_tokens.size()) == col_n) {
                            flush_loop_row(lkind, pending_row_tokens);
                            pending_row_tokens.clear();
                        }
                    }
                    continue;
                }
            }

            // Key-value pair handling
            if (!kv_pending_tag.empty()) {
                tokenize_cif_line(line, toks);
                if (!toks.empty()) assign_kv(kv_pending_tag, toks[0]);
                kv_pending_tag.clear();
                continue;
            }
            if (line[0] == '_') {
                tokenize_cif_line(line, toks);
                if (toks.size() >= 2) {
                    assign_kv(toks[0], toks[1]);
                } else if (toks.size() == 1) {
                    kv_pending_tag = std::string(toks[0]);
                }
            }
        }
        flush_kv_single();

        // Emit entities
        for (const auto& eid : ent_order) {
            const auto& ei = ent_map[eid];
            ent_entry_id.push_back(entry_id);
            ent_pdb_id.push(pdb_id);
            ent_id.push(eid);
            ent_type.push(ei.type.empty() ? "unknown" : ei.type);
            if (ei.poly_type.empty()) ent_poly_type.push_null(); else ent_poly_type.push(ei.poly_type);
            if (ei.seq_can.empty()) ent_seq.push_null(); else ent_seq.push(ei.seq_can);
            ent_seq_len.push_back(static_cast<int32_t>(ei.seq_can.size()));
            if (ei.desc.empty()) ent_desc.push_null(); else ent_desc.push(ei.desc);
        }

        // Emit chains + total residue count
        int32_t total_res = 0;
        for (const auto& ck : chain_order) {
            const auto& ca = chain_map[ck];
            int32_t res_cnt = static_cast<int32_t>(ca.res_bb_mask.size());
            int32_t bb_cnt = 0;
            for (const auto& kv : ca.res_bb_mask) {
                if ((kv.second & 7) == 7 || (kv.second & 24) == 24) bb_cnt++;
            }
            total_res += res_cnt;
            auto it_e = ent_map.find(ca.ent_id);
            std::string_view pt = (it_e != ent_map.end()) ? std::string_view(it_e->second.poly_type) : "";
            int32_t seqlen = (it_e != ent_map.end()) ? static_cast<int32_t>(it_e->second.seq_can.size()) : 0;

            ch_entry_id.push_back(entry_id);
            ch_pdb_id.push(pdb_id);
            ch_label_asym.push(ck);
            ch_auth_asym.push(ca.auth_asym);
            ch_ent_id.push(ca.ent_id);
            if (pt.empty()) ch_poly_type.push_null(); else ch_poly_type.push(pt);
            ch_seqres_len.push_back(seqlen);
            ch_res_cnt.push_back(res_cnt);
            ch_bb_cnt.push_back(bb_cnt);
            ch_atom_cnt.push_back(ca.atom_cnt);
            bool bv = (ca.xmin <= ca.xmax);
            ch_bbox_valid.push_back(bv ? 1 : 0);
            ch_xmin.push_back(bv ? static_cast<float>(ca.xmin) : 0.f);
            ch_ymin.push_back(bv ? static_cast<float>(ca.ymin) : 0.f);
            ch_zmin.push_back(bv ? static_cast<float>(ca.zmin) : 0.f);
            ch_xmax.push_back(bv ? static_cast<float>(ca.xmax) : 0.f);
            ch_ymax.push_back(bv ? static_cast<float>(ca.ymax) : 0.f);
            ch_zmax.push_back(bv ? static_cast<float>(ca.zmax) : 0.f);
        }

        // Emit expanded symmetry_ops
        std::unordered_map<std::string, int16_t> asm_ord_map;
        std::unordered_map<std::string, int32_t> asm_inst_counter;
        int16_t next_asm_ord = 1;
        for (const auto& agr : asm_gens) {
            if (asm_ord_map.find(agr.asm_id) == asm_ord_map.end()) {
                asm_ord_map[agr.asm_id] = next_asm_ord++;
            }
            int16_t aidx = asm_ord_map[agr.asm_id];
            auto op_combos = expand_oper_expression(agr.oper_expr);
            // Parse asym_id_list comma-separated
            std::vector<std::string> asyms;
            size_t i = 0, sl = agr.asym_list.size();
            while (i < sl) {
                size_t c = agr.asym_list.find(',', i);
                if (c == std::string::npos) c = sl;
                std::string as = agr.asym_list.substr(i, c - i);
                strip_ws(as);
                if (!as.empty()) asyms.push_back(std::move(as));
                i = c + 1;
            }
            int32_t& inst_cnt = asm_inst_counter[agr.asm_id];
            for (const auto& combo : op_combos) {
                SymMat M;
                std::string op_label;
                bool ok = true;
                for (size_t ci = 0; ci < combo.size(); ++ci) {
                    auto it_op = op_map.find(combo[ci]);
                    if (it_op == op_map.end()) { ok = false; break; }
                    M = (ci == 0) ? it_op->second : compose_sym(M, it_op->second);
                    if (ci > 0) op_label.push_back('x');
                    op_label.append(combo[ci]);
                }
                if (!ok) continue;
                bool is_id = is_identity_mat(M);
                int32_t cur_inst = inst_cnt++;
                for (const auto& asym_id : asyms) {
                    sy_entry_id.push_back(entry_id);
                    sy_pdb_id.push(pdb_id);
                    sy_asm_id.push(agr.asm_id);
                    sy_asm_idx.push_back(aidx);
                    sy_inst_idx.push_back(cur_inst);
                    sy_asym_id.push(asym_id);
                    sy_oper_id.push(op_label);
                    sy_is_id.push_back(is_id ? 1 : 0);
                    sy_r00.push_back(M.r[0]); sy_r01.push_back(M.r[1]); sy_r02.push_back(M.r[2]);
                    sy_r10.push_back(M.r[3]); sy_r11.push_back(M.r[4]); sy_r12.push_back(M.r[5]);
                    sy_r20.push_back(M.r[6]); sy_r21.push_back(M.r[7]); sy_r22.push_back(M.r[8]);
                    sy_t0.push_back(M.t[0]);  sy_t1.push_back(M.t[1]);  sy_t2.push_back(M.t[2]);
                }
            }
        }

        // Emit entry row
        double res_final = (res_refine > 0) ? res_refine : ((res_em > 0) ? res_em : res_reflns);
        if (release_date.empty()) release_date = deposition_date.empty() ? "1970-01-01" : deposition_date;
        int16_t rel_yr = static_cast<int16_t>(std::atoi(release_date.substr(0, 4).c_str()));

        e_entry_id.push_back(entry_id);
        e_pdb_id.push(pdb_id);
        e_method.push(normalize_method(raw_method));
        e_raw_method.push(raw_method);
        e_res_valid.push_back(res_final > 0 ? 1 : 0);
        e_resolution.push_back(res_final > 0 ? static_cast<float>(res_final) : 0.f);
        e_rel_date.push(release_date);
        e_rel_year.push_back(rel_yr);
        if (deposition_date.empty()) e_dep_date.push_null(); else e_dep_date.push(deposition_date);
        e_n_models.push_back(n_models);
        e_n_entities.push_back(static_cast<int32_t>(ent_order.size()));
        e_n_chains.push_back(static_cast<int32_t>(chain_order.size()));
        e_n_residues.push_back(total_res);
        e_n_atoms.push_back(n_atoms);
        e_n_hetatms.push_back(n_het);
        e_n_waters.push_back(n_wat);
        e_n_aniso.push_back(n_aniso);
        e_n_asm.push_back(n_asm);
        e_max_dec.push_back(max_dec);
        e_modality.push(modality);
        e_mod_mask.push_back(mod_mask);
        e_has_prot.push_back(has_prot);
        e_has_dna.push_back(has_dna);
        e_has_rna.push_back(has_rna);
        e_has_lig.push_back(has_lig);
        e_has_ab.push_back(has_ab);
        bool ebv = (exmin <= exmax);
        e_bbox_valid.push_back(ebv ? 1 : 0);
        e_xmin.push_back(ebv ? static_cast<float>(exmin) : 0.f);
        e_ymin.push_back(ebv ? static_cast<float>(eymin) : 0.f);
        e_zmin.push_back(ebv ? static_cast<float>(ezmin) : 0.f);
        e_xmax.push_back(ebv ? static_cast<float>(exmax) : 0.f);
        e_ymax.push_back(ebv ? static_cast<float>(eymax) : 0.f);
        e_zmax.push_back(ebv ? static_cast<float>(ezmax) : 0.f);
    }

    py::dict out;

    py::dict d_entries;
    d_entries["entry_id"] = vec_to_numpy(std::move(e_entry_id));
    d_entries["pdb_id"] = e_pdb_id.to_py();
    d_entries["method"] = e_method.to_py();
    d_entries["raw_method"] = e_raw_method.to_py();
    d_entries["resolution"] = py::make_tuple(vec_to_numpy(std::move(e_resolution)), vec_to_numpy(std::move(e_res_valid)));
    d_entries["release_date"] = e_rel_date.to_py();
    d_entries["release_year"] = vec_to_numpy(std::move(e_rel_year));
    d_entries["deposition_date"] = e_dep_date.to_py();
    d_entries["n_models"] = vec_to_numpy(std::move(e_n_models));
    d_entries["n_entities"] = vec_to_numpy(std::move(e_n_entities));
    d_entries["n_chains"] = vec_to_numpy(std::move(e_n_chains));
    d_entries["n_residues"] = vec_to_numpy(std::move(e_n_residues));
    d_entries["n_atoms"] = vec_to_numpy(std::move(e_n_atoms));
    d_entries["n_hetatms"] = vec_to_numpy(std::move(e_n_hetatms));
    d_entries["n_waters"] = vec_to_numpy(std::move(e_n_waters));
    d_entries["n_anisotrop"] = vec_to_numpy(std::move(e_n_aniso));
    d_entries["n_assemblies"] = vec_to_numpy(std::move(e_n_asm));
    d_entries["max_coord_decimals"] = vec_to_numpy(std::move(e_max_dec));
    d_entries["modality"] = e_modality.to_py();
    d_entries["modality_mask"] = vec_to_numpy(std::move(e_mod_mask));
    d_entries["has_protein"] = vec_to_numpy(std::move(e_has_prot));
    d_entries["has_dna"] = vec_to_numpy(std::move(e_has_dna));
    d_entries["has_rna"] = vec_to_numpy(std::move(e_has_rna));
    d_entries["has_ligand"] = vec_to_numpy(std::move(e_has_lig));
    d_entries["has_antibody"] = vec_to_numpy(std::move(e_has_ab));
    d_entries["bbox_valid"] = vec_to_numpy(std::move(e_bbox_valid));
    d_entries["xmin"] = vec_to_numpy(std::move(e_xmin));
    d_entries["ymin"] = vec_to_numpy(std::move(e_ymin));
    d_entries["zmin"] = vec_to_numpy(std::move(e_zmin));
    d_entries["xmax"] = vec_to_numpy(std::move(e_xmax));
    d_entries["ymax"] = vec_to_numpy(std::move(e_ymax));
    d_entries["zmax"] = vec_to_numpy(std::move(e_zmax));
    out["entries"] = d_entries;

    py::dict d_ent;
    d_ent["entry_id"] = vec_to_numpy(std::move(ent_entry_id));
    d_ent["pdb_id"] = ent_pdb_id.to_py();
    d_ent["entity_id"] = ent_id.to_py();
    d_ent["entity_type"] = ent_type.to_py();
    d_ent["poly_type"] = ent_poly_type.to_py();
    d_ent["pdbx_seq_one_letter_code_can"] = ent_seq.to_py();
    d_ent["seq_len"] = vec_to_numpy(std::move(ent_seq_len));
    d_ent["description"] = ent_desc.to_py();
    out["entities"] = d_ent;

    py::dict d_ch;
    d_ch["entry_id"] = vec_to_numpy(std::move(ch_entry_id));
    d_ch["pdb_id"] = ch_pdb_id.to_py();
    d_ch["label_asym_id"] = ch_label_asym.to_py();
    d_ch["auth_asym_id"] = ch_auth_asym.to_py();
    d_ch["entity_id"] = ch_ent_id.to_py();
    d_ch["poly_type"] = ch_poly_type.to_py();
    d_ch["seqres_len"] = vec_to_numpy(std::move(ch_seqres_len));
    d_ch["resolved_res_count"] = vec_to_numpy(std::move(ch_res_cnt));
    d_ch["resolved_backbone_res_count"] = vec_to_numpy(std::move(ch_bb_cnt));
    d_ch["atom_count"] = vec_to_numpy(std::move(ch_atom_cnt));
    d_ch["bbox_valid"] = vec_to_numpy(std::move(ch_bbox_valid));
    d_ch["xmin"] = vec_to_numpy(std::move(ch_xmin));
    d_ch["ymin"] = vec_to_numpy(std::move(ch_ymin));
    d_ch["zmin"] = vec_to_numpy(std::move(ch_zmin));
    d_ch["xmax"] = vec_to_numpy(std::move(ch_xmax));
    d_ch["ymax"] = vec_to_numpy(std::move(ch_ymax));
    d_ch["zmax"] = vec_to_numpy(std::move(ch_zmax));
    out["chains"] = d_ch;

    py::dict d_mr;
    d_mr["entry_id"] = vec_to_numpy(std::move(mr_entry_id));
    d_mr["pdb_id"] = mr_pdb_id.to_py();
    d_mr["mod_id"] = mr_mod_id.to_py();
    d_mr["label_asym_id"] = mr_label_asym.to_py();
    d_mr["auth_asym_id"] = mr_auth_asym.to_py();
    d_mr["label_seq_id"] = py::make_tuple(vec_to_numpy(std::move(mr_label_seq)), vec_to_numpy(std::move(mr_label_seq_v)));
    d_mr["auth_seq_id"] = py::make_tuple(vec_to_numpy(std::move(mr_auth_seq)), vec_to_numpy(std::move(mr_auth_seq_v)));
    d_mr["pdbx_PDB_ins_code"] = mr_ins.to_py();
    d_mr["label_comp_id"] = mr_comp.to_py();
    d_mr["parent_comp_id"] = mr_parent.to_py();
    d_mr["details"] = mr_details.to_py();
    out["mod_residues"] = d_mr;

    py::dict d_sy;
    d_sy["entry_id"] = vec_to_numpy(std::move(sy_entry_id));
    d_sy["pdb_id"] = sy_pdb_id.to_py();
    d_sy["assembly_id"] = sy_asm_id.to_py();
    d_sy["assembly_idx"] = vec_to_numpy(std::move(sy_asm_idx));
    d_sy["instance_idx"] = vec_to_numpy(std::move(sy_inst_idx));
    d_sy["label_asym_id"] = sy_asym_id.to_py();
    d_sy["oper_id"] = sy_oper_id.to_py();
    d_sy["is_identity"] = vec_to_numpy(std::move(sy_is_id));
    d_sy["r00"] = vec_to_numpy(std::move(sy_r00)); d_sy["r01"] = vec_to_numpy(std::move(sy_r01)); d_sy["r02"] = vec_to_numpy(std::move(sy_r02));
    d_sy["r10"] = vec_to_numpy(std::move(sy_r10)); d_sy["r11"] = vec_to_numpy(std::move(sy_r11)); d_sy["r12"] = vec_to_numpy(std::move(sy_r12));
    d_sy["r20"] = vec_to_numpy(std::move(sy_r20)); d_sy["r21"] = vec_to_numpy(std::move(sy_r21)); d_sy["r22"] = vec_to_numpy(std::move(sy_r22));
    d_sy["t0"] = vec_to_numpy(std::move(sy_t0));   d_sy["t1"] = vec_to_numpy(std::move(sy_t1));   d_sy["t2"] = vec_to_numpy(std::move(sy_t2));
    out["symmetry_ops"] = d_sy;

    py::dict d_at;
    d_at["entry_id"] = vec_to_numpy(std::move(a_entry_id));
    d_at["pdb_id"] = a_pdb_id.to_py();
    d_at["atom_id"] = vec_to_numpy(std::move(a_atom_id));
    d_at["group_PDB"] = a_grp.to_py();
    d_at["type_symbol"] = a_elem.to_py();
    d_at["label_atom_id"] = a_latom.to_py();
    d_at["label_alt_id"] = a_lalt.to_py();
    d_at["label_comp_id"] = a_lcomp.to_py();
    d_at["label_asym_id"] = a_lasym.to_py();
    d_at["label_entity_id"] = a_lent.to_py();
    d_at["label_seq_id"] = py::make_tuple(vec_to_numpy(std::move(a_lseq)), vec_to_numpy(std::move(a_lseq_v)));
    d_at["pdbx_PDB_ins_code"] = a_ins.to_py();
    d_at["Cartn_x"] = vec_to_numpy(std::move(a_x));
    d_at["Cartn_y"] = vec_to_numpy(std::move(a_y));
    d_at["Cartn_z"] = vec_to_numpy(std::move(a_z));
    d_at["occupancy"] = vec_to_numpy(std::move(a_occ));
    d_at["B_iso_or_equiv"] = vec_to_numpy(std::move(a_bfac));
    d_at["pdbx_formal_charge"] = py::make_tuple(vec_to_numpy(std::move(a_chg)), vec_to_numpy(std::move(a_chg_v)));
    d_at["auth_seq_id"] = vec_to_numpy(std::move(a_aseq));
    d_at["auth_comp_id"] = a_acomp.to_py();
    d_at["auth_asym_id"] = a_aasym.to_py();
    d_at["auth_atom_id"] = a_aatom.to_py();
    d_at["pdbx_PDB_model_num"] = vec_to_numpy(std::move(a_model));
    d_at["atom_role"] = vec_to_numpy(std::move(a_role));
    d_at["morton3d"] = vec_to_numpy(std::move(a_morton));
    out["atoms"] = d_at;

    py::dict d_an;
    d_an["entry_id"] = vec_to_numpy(std::move(an_entry_id));
    d_an["pdb_id"] = an_pdb_id.to_py();
    d_an["atom_id"] = vec_to_numpy(std::move(an_atom_id));
    d_an["u11"] = vec_to_numpy(std::move(an_u11));
    d_an["u22"] = vec_to_numpy(std::move(an_u22));
    d_an["u33"] = vec_to_numpy(std::move(an_u33));
    d_an["u12"] = vec_to_numpy(std::move(an_u12));
    d_an["u13"] = vec_to_numpy(std::move(an_u13));
    d_an["u23"] = vec_to_numpy(std::move(an_u23));
    out["anisotrop"] = d_an;

    return out;
}

// Fast extractor for materialized assembly mmCIF files -> assembly_atoms table.
// items: list of tuples (entry_id: int, pdb_id: str, assembly_id: str, full_path: str)
py::dict extract_assembly_atoms_batch(const std::vector<py::tuple>& items) {
    std::vector<int32_t> a_entry_id; StringCol a_pdb_id, a_asm_id;
    std::vector<int32_t> a_atom_id;
    StringCol a_grp, a_elem, a_latom, a_lalt(true), a_lcomp, a_lasym, a_lent;
    std::vector<int32_t> a_lseq; std::vector<uint8_t> a_lseq_v;
    StringCol a_ins(true);
    std::vector<double> a_x, a_y, a_z, a_occ, a_bfac;
    std::vector<int16_t> a_chg; std::vector<uint8_t> a_chg_v;
    std::vector<int32_t> a_aseq;
    StringCol a_acomp, a_aasym, a_aatom;
    std::vector<int16_t> a_model;
    std::vector<uint8_t> a_role;
    std::vector<uint64_t> a_morton;

    std::string buf;
    buf.reserve(4 * 1024 * 1024);
    std::vector<std::string_view> toks;
    toks.reserve(40);

    for (const auto& item : items) {
        int32_t entry_id = item[0].cast<int32_t>();
        std::string pdb_id = item[1].cast<std::string>();
        std::string asm_id = item[2].cast<std::string>();
        std::string full_path = item[3].cast<std::string>();

        std::ifstream ifs(full_path, std::ios::binary | std::ios::ate);
        if (!ifs) continue;
        std::streamsize fsz = ifs.tellg();
        if (fsz <= 0) continue;
        buf.resize(static_cast<size_t>(fsz));
        ifs.seekg(0, std::ios::beg);
        if (!ifs.read(buf.data(), fsz)) continue;

        const char* data = buf.data();
        const size_t N = buf.size();
        bool in_hdr = false, in_atom_body = false, saw_atom_hdr = false;
        int col_n = 0;
        int c_id=-1, c_grp=-1, c_el=-1, c_lat=-1, c_lalt=-1, c_lcmp=-1, c_las=-1, c_lent=-1;
        int c_lseq=-1, c_ins=-1, c_x=-1, c_y=-1, c_z=-1, c_occ=-1, c_b=-1, c_chg=-1;
        int c_aseq=-1, c_acmp=-1, c_aas=-1, c_aat=-1, c_mod=-1;
        int32_t row_seq = 0;

        auto emit_row = [&](std::string_view line) {
            tokenize_cif_line(line, toks);
            int nt = static_cast<int>(toks.size());
            if (nt < 10) return;
            row_seq++;
            bool ok = false;
            int32_t aid = (c_id >= 0 && c_id < nt) ? fast_atoi(toks[c_id], ok) : row_seq;
            std::string_view grp = (c_grp >= 0 && c_grp < nt) ? toks[c_grp] : "ATOM";
            std::string_view elem = (c_el >= 0 && c_el < nt) ? toks[c_el] : "";
            std::string_view lat = (c_lat >= 0 && c_lat < nt) ? toks[c_lat] : "";
            std::string_view lalt = (c_lalt >= 0 && c_lalt < nt) ? toks[c_lalt] : ".";
            std::string_view lcmp = (c_lcmp >= 0 && c_lcmp < nt) ? toks[c_lcmp] : "";
            std::string_view las = (c_las >= 0 && c_las < nt) ? toks[c_las] : "";
            std::string_view lent = (c_lent >= 0 && c_lent < nt) ? toks[c_lent] : "";
            bool lseq_ok = false;
            int32_t lseq = (c_lseq >= 0 && c_lseq < nt) ? fast_atoi(toks[c_lseq], lseq_ok) : 0;
            std::string_view ins = (c_ins >= 0 && c_ins < nt) ? toks[c_ins] : "?";
            double x = (c_x >= 0 && c_x < nt) ? fast_atod(toks[c_x]) : 0.0;
            double y = (c_y >= 0 && c_y < nt) ? fast_atod(toks[c_y]) : 0.0;
            double z = (c_z >= 0 && c_z < nt) ? fast_atod(toks[c_z]) : 0.0;
            if (!std::isfinite(x)) x = 0.0;
            if (!std::isfinite(y)) y = 0.0;
            if (!std::isfinite(z)) z = 0.0;
            double occ = (c_occ >= 0 && c_occ < nt) ? fast_atod(toks[c_occ]) : 1.0;
            double bfac = (c_b >= 0 && c_b < nt) ? fast_atod(toks[c_b]) : 0.0;
            if (!std::isfinite(occ)) occ = 1.0;
            if (!std::isfinite(bfac)) bfac = 0.0;
            bool chg_ok = false;
            int16_t chg = (c_chg >= 0 && c_chg < nt) ? static_cast<int16_t>(fast_atoi(toks[c_chg], chg_ok)) : 0;
            bool aseq_ok = false;
            int32_t aseq = (c_aseq >= 0 && c_aseq < nt) ? fast_atoi(toks[c_aseq], aseq_ok) : lseq;
            std::string_view acmp = (c_acmp >= 0 && c_acmp < nt) ? toks[c_acmp] : lcmp;
            std::string_view aas = (c_aas >= 0 && c_aas < nt) ? toks[c_aas] : las;
            std::string_view aat = (c_aat >= 0 && c_aat < nt) ? toks[c_aat] : lat;
            bool mod_ok = false;
            int16_t mod = (c_mod >= 0 && c_mod < nt) ? static_cast<int16_t>(fast_atoi(toks[c_mod], mod_ok)) : 1;
            if (!mod_ok) mod = 1;

            a_entry_id.push_back(entry_id);
            a_pdb_id.push(pdb_id);
            a_asm_id.push(asm_id);
            a_atom_id.push_back(aid);
            a_grp.push(grp);
            a_elem.push(elem);
            a_latom.push(lat);
            a_lalt.push(lalt);
            a_lcomp.push(lcmp);
            a_lasym.push(las);
            a_lent.push(lent);
            a_lseq.push_back(lseq); a_lseq_v.push_back(lseq_ok ? 1 : 0);
            a_ins.push(ins);
            a_x.push_back(x); a_y.push_back(y); a_z.push_back(z);
            a_occ.push_back(occ); a_bfac.push_back(bfac);
            a_chg.push_back(chg); a_chg_v.push_back(chg_ok ? 1 : 0);
            a_aseq.push_back(aseq);
            a_acomp.push(acmp); a_aasym.push(aas); a_aatom.push(aat);
            a_model.push_back(mod);
            a_role.push_back(classify_atom_role(grp, lat, lcmp));
            a_morton.push_back(morton3d(x, y, z));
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

            if (in_atom_body) {
                if (line[0] == '#' || line[0] == '_' || line.starts_with("loop_") || line.starts_with("data_")) {
                    break; // assembly _atom_site done!
                }
                emit_row(line);
                continue;
            }
            if (line.starts_with("loop_")) {
                in_hdr = true; saw_atom_hdr = false; col_n = 0;
                c_id=c_grp=c_el=c_lat=c_lalt=c_lcmp=c_las=c_lent=-1;
                c_lseq=c_ins=c_x=c_y=c_z=c_occ=c_b=c_chg=-1;
                c_aseq=c_acmp=c_aas=c_aat=c_mod=-1;
                continue;
            }
            if (in_hdr) {
                if (line[0] == '_') {
                    size_t te = 0;
                    while (te < line.size() && !is_ws(line[te])) ++te;
                    std::string_view tag = line.substr(0, te);
                    if (tag.starts_with("_atom_site.")) {
                        saw_atom_hdr = true;
                        std::string_view col = tag.substr(11);
                        if (col == "id") c_id = col_n;
                        else if (col == "group_PDB") c_grp = col_n;
                        else if (col == "type_symbol") c_el = col_n;
                        else if (col == "label_atom_id") c_lat = col_n;
                        else if (col == "label_alt_id") c_lalt = col_n;
                        else if (col == "label_comp_id") c_lcmp = col_n;
                        else if (col == "label_asym_id") c_las = col_n;
                        else if (col == "label_entity_id") c_lent = col_n;
                        else if (col == "label_seq_id") c_lseq = col_n;
                        else if (col == "pdbx_PDB_ins_code") c_ins = col_n;
                        else if (col == "Cartn_x") c_x = col_n;
                        else if (col == "Cartn_y") c_y = col_n;
                        else if (col == "Cartn_z") c_z = col_n;
                        else if (col == "occupancy") c_occ = col_n;
                        else if (col == "B_iso_or_equiv") c_b = col_n;
                        else if (col == "pdbx_formal_charge") c_chg = col_n;
                        else if (col == "auth_seq_id") c_aseq = col_n;
                        else if (col == "auth_comp_id") c_acmp = col_n;
                        else if (col == "auth_asym_id") c_aas = col_n;
                        else if (col == "auth_atom_id") c_aat = col_n;
                        else if (col == "pdbx_PDB_model_num") c_mod = col_n;
                    }
                    col_n++;
                } else {
                    in_hdr = false;
                    if (saw_atom_hdr) {
                        in_atom_body = true;
                        emit_row(line);
                    }
                }
            }
        }
    }

    py::dict d_at;
    d_at["entry_id"] = vec_to_numpy(std::move(a_entry_id));
    d_at["pdb_id"] = a_pdb_id.to_py();
    d_at["assembly_id"] = a_asm_id.to_py();
    d_at["atom_id"] = vec_to_numpy(std::move(a_atom_id));
    d_at["group_PDB"] = a_grp.to_py();
    d_at["type_symbol"] = a_elem.to_py();
    d_at["label_atom_id"] = a_latom.to_py();
    d_at["label_alt_id"] = a_lalt.to_py();
    d_at["label_comp_id"] = a_lcomp.to_py();
    d_at["label_asym_id"] = a_lasym.to_py();
    d_at["label_entity_id"] = a_lent.to_py();
    d_at["label_seq_id"] = py::make_tuple(vec_to_numpy(std::move(a_lseq)), vec_to_numpy(std::move(a_lseq_v)));
    d_at["pdbx_PDB_ins_code"] = a_ins.to_py();
    d_at["Cartn_x"] = vec_to_numpy(std::move(a_x));
    d_at["Cartn_y"] = vec_to_numpy(std::move(a_y));
    d_at["Cartn_z"] = vec_to_numpy(std::move(a_z));
    d_at["occupancy"] = vec_to_numpy(std::move(a_occ));
    d_at["B_iso_or_equiv"] = vec_to_numpy(std::move(a_bfac));
    d_at["pdbx_formal_charge"] = py::make_tuple(vec_to_numpy(std::move(a_chg)), vec_to_numpy(std::move(a_chg_v)));
    d_at["auth_seq_id"] = vec_to_numpy(std::move(a_aseq));
    d_at["auth_comp_id"] = a_acomp.to_py();
    d_at["auth_asym_id"] = a_aasym.to_py();
    d_at["auth_atom_id"] = a_aatom.to_py();
    d_at["pdbx_PDB_model_num"] = vec_to_numpy(std::move(a_model));
    d_at["atom_role"] = vec_to_numpy(std::move(a_role));
    d_at["morton3d"] = vec_to_numpy(std::move(a_morton));
    return d_at;
}

PYBIND11_MODULE(_fast_cif_extract, m) {
    m.doc() = "Zero-copy C++20 mmCIF -> Arrow buffer extractor for PDBBench baselines";
    m.def("extract_asym_batch", &extract_asym_batch,
          py::arg("items"), py::arg("include_atoms") = true, py::arg("include_anisotrop") = true);
    m.def("extract_assembly_atoms_batch", &extract_assembly_atoms_batch, py::arg("items"));
}
