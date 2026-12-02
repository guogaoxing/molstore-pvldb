#include "molstore/arrow_bridge.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace molstore {

namespace {

// Self-owning Arrow column builder for zero-copy export to DuckDB & PyArrow
struct OwnedColumn {
    std::string name;
    std::string format;
    bool nullable = false;
    int64_t length = 0;
    int64_t null_count = 0;
    std::vector<uint8_t> validity_bitmap; // optional bitmask when nullable && null_count > 0
    std::vector<uint8_t> data_buf;        // fixed-width data OR int32 offsets for utf8 ("u")
    std::vector<uint8_t> str_buf;         // utf8 payload when format == "u"
    bool is_utf8 = false;

    void set_null_bit(int64_t idx, bool valid) {
        if (validity_bitmap.empty()) {
            validity_bitmap.assign((static_cast<size_t>(length) + 7u) / 8u, 0xFFu);
        }
        if (!valid) {
            validity_bitmap[static_cast<size_t>(idx) >> 3] &= static_cast<uint8_t>(~(1u << (idx & 7)));
            null_count++;
        }
    }
};

struct OwnedBatch {
    std::vector<OwnedColumn> cols;
    int64_t num_rows = 0;
};

struct ArrayPriv {
    std::shared_ptr<OwnedBatch> batch;
    std::vector<const void*> buffers;
    std::vector<ArrowArray*> children_ptrs;
    std::vector<ArrowArray> children_storage;
    std::vector<std::unique_ptr<ArrayPriv>> child_privs;
};

struct SchemaPriv {
    std::string name;
    std::string format;
    std::vector<ArrowSchema*> children_ptrs;
    std::vector<ArrowSchema> children_storage;
    std::vector<std::unique_ptr<SchemaPriv>> child_privs;
};

void release_schema(ArrowSchema* s) {
    if (!s || !s->release) return;
    if (s->children) {
        for (int64_t i = 0; i < s->n_children; ++i) {
            if (s->children[i] && s->children[i]->release) s->children[i]->release(s->children[i]);
        }
    }
    delete reinterpret_cast<SchemaPriv*>(s->private_data);
    s->private_data = nullptr;
    s->release = nullptr;
}

void release_array(ArrowArray* a) {
    if (!a || !a->release) return;
    if (a->children) {
        for (int64_t i = 0; i < a->n_children; ++i) {
            if (a->children[i] && a->children[i]->release) a->children[i]->release(a->children[i]);
        }
    }
    delete reinterpret_cast<ArrayPriv*>(a->private_data);
    a->private_data = nullptr;
    a->release = nullptr;
}

void build_arrow_schema(const std::vector<std::tuple<std::string, std::string, bool>>& spec, ArrowSchema* out) {
    auto* priv = new SchemaPriv();
    priv->format = "+s";
    priv->name = "";
    priv->children_storage.resize(spec.size());
    priv->children_ptrs.resize(spec.size());
    priv->child_privs.reserve(spec.size());

    for (size_t i = 0; i < spec.size(); ++i) {
        auto cp = std::make_unique<SchemaPriv>();
        cp->name = std::get<0>(spec[i]);
        cp->format = std::get<1>(spec[i]);
        ArrowSchema& cs = priv->children_storage[i];
        std::memset(&cs, 0, sizeof(cs));
        cs.format = cp->format.c_str();
        cs.name = cp->name.c_str();
        cs.flags = std::get<2>(spec[i]) ? ARROW_FLAG_NULLABLE : 0;
        cs.release = [](ArrowSchema* x) { x->release = nullptr; };
        priv->children_ptrs[i] = &cs;
        priv->child_privs.push_back(std::move(cp));
    }

    std::memset(out, 0, sizeof(*out));
    out->format = priv->format.c_str();
    out->name = priv->name.c_str();
    out->flags = 0;
    out->n_children = static_cast<int64_t>(spec.size());
    out->children = priv->children_ptrs.data();
    out->private_data = priv;
    out->release = release_schema;
}

void build_arrow_array(std::shared_ptr<OwnedBatch> batch, ArrowArray* out) {
    auto* priv = new ArrayPriv();
    priv->batch = batch;
    priv->buffers = {nullptr}; // top-level struct has 1 null validity buffer
    priv->children_storage.resize(batch->cols.size());
    priv->children_ptrs.resize(batch->cols.size());
    priv->child_privs.reserve(batch->cols.size());

    for (size_t i = 0; i < batch->cols.size(); ++i) {
        const auto& c = batch->cols[i];
        auto cp = std::make_unique<ArrayPriv>();
        cp->batch = batch;
        const void* valid_ptr = c.validity_bitmap.empty() ? nullptr : c.validity_bitmap.data();
        if (c.is_utf8) {
            cp->buffers = {valid_ptr, c.data_buf.data(), c.str_buf.empty() ? reinterpret_cast<const void*>("") : c.str_buf.data()};
        } else {
            cp->buffers = {valid_ptr, c.data_buf.empty() ? nullptr : c.data_buf.data()};
        }
        ArrowArray& ca = priv->children_storage[i];
        std::memset(&ca, 0, sizeof(ca));
        ca.length = c.length;
        ca.null_count = c.null_count;
        ca.offset = 0;
        ca.n_buffers = static_cast<int64_t>(cp->buffers.size());
        ca.buffers = cp->buffers.data();
        ca.release = [](ArrowArray* x) { x->release = nullptr; };
        priv->children_ptrs[i] = &ca;
        priv->child_privs.push_back(std::move(cp));
    }

    std::memset(out, 0, sizeof(*out));
    out->length = batch->num_rows;
    out->null_count = 0;
    out->offset = 0;
    out->n_buffers = 1;
    out->buffers = priv->buffers.data();
    out->n_children = static_cast<int64_t>(batch->cols.size());
    out->children = priv->children_ptrs.data();
    out->private_data = priv;
    out->release = release_array;
}

// Single/multi-batch ArrowArrayStream wrapper
struct VectorStreamPriv {
    std::vector<std::tuple<std::string, std::string, bool>> schema_spec;
    std::vector<std::shared_ptr<OwnedBatch>> batches;
    size_t cursor = 0;
    std::string last_err;
};

ArrowArrayStream* make_vector_stream(
    std::vector<std::tuple<std::string, std::string, bool>> spec,
    std::vector<std::shared_ptr<OwnedBatch>> batches) {

    auto* priv = new VectorStreamPriv{std::move(spec), std::move(batches), 0, ""};
    auto* stream = new ArrowArrayStream{};
    stream->private_data = priv;
    stream->get_schema = [](ArrowArrayStream* s, ArrowSchema* out) -> int {
        auto* p = reinterpret_cast<VectorStreamPriv*>(s->private_data);
        build_arrow_schema(p->schema_spec, out);
        return 0;
    };
    stream->get_next = [](ArrowArrayStream* s, ArrowArray* out) -> int {
        auto* p = reinterpret_cast<VectorStreamPriv*>(s->private_data);
        if (p->cursor >= p->batches.size()) {
            std::memset(out, 0, sizeof(*out));
            out->release = nullptr; // signals end-of-stream per Arrow C Stream spec
            return 0;
        }
        build_arrow_array(p->batches[p->cursor++], out);
        return 0;
    };
    stream->get_last_error = [](ArrowArrayStream* s) -> const char* {
        auto* p = reinterpret_cast<VectorStreamPriv*>(s->private_data);
        return p->last_err.empty() ? nullptr : p->last_err.c_str();
    };
    stream->release = [](ArrowArrayStream* s) {
        if (!s || !s->release) return;
        delete reinterpret_cast<VectorStreamPriv*>(s->private_data);
        s->private_data = nullptr;
        s->release = nullptr;
    };
    return stream;
}

// Typed column builders
template <typename T>
OwnedColumn make_fixed_col(const std::string& name, const std::string& fmt,
                           const std::vector<T>& vals, bool nullable = false) {
    OwnedColumn c;
    c.name = name; c.format = fmt; c.nullable = nullable;
    c.length = static_cast<int64_t>(vals.size());
    c.data_buf.resize(vals.size() * sizeof(T));
    if (!vals.empty()) std::memcpy(c.data_buf.data(), vals.data(), c.data_buf.size());
    return c;
}

OwnedColumn make_bool_col(const std::string& name, const std::vector<uint8_t>& vals) {
    OwnedColumn c;
    c.name = name; c.format = "b"; c.nullable = false;
    c.length = static_cast<int64_t>(vals.size());
    c.data_buf.assign((vals.size() + 7u) / 8u, 0);
    for (size_t i = 0; i < vals.size(); ++i) {
        if (vals[i]) c.data_buf[i >> 3] |= static_cast<uint8_t>(1u << (i & 7));
    }
    return c;
}

OwnedColumn make_utf8_col(const std::string& name, const std::vector<std::string>& vals,
                          bool nullable = false, bool empty_is_null = false) {
    OwnedColumn c;
    c.name = name; c.format = "u"; c.nullable = nullable; c.is_utf8 = true;
    c.length = static_cast<int64_t>(vals.size());
    std::vector<int32_t> offsets(vals.size() + 1, 0);
    size_t total = 0;
    for (size_t i = 0; i < vals.size(); ++i) {
        if (nullable && empty_is_null && vals[i].empty()) {
            c.set_null_bit(static_cast<int64_t>(i), false);
        } else {
            total += vals[i].size();
        }
        offsets[i + 1] = static_cast<int32_t>(total);
    }
    c.data_buf.resize(offsets.size() * sizeof(int32_t));
    std::memcpy(c.data_buf.data(), offsets.data(), c.data_buf.size());
    c.str_buf.resize(total);
    size_t pos = 0;
    for (size_t i = 0; i < vals.size(); ++i) {
        if (nullable && empty_is_null && vals[i].empty()) continue;
        if (!vals[i].empty()) {
            std::memcpy(c.str_buf.data() + pos, vals[i].data(), vals[i].size());
            pos += vals[i].size();
        }
    }
    return c;
}

std::string days_to_iso(int32_t z, int16_t& out_year) {
    if (z == kNullDateDays) { out_year = 0; return ""; }
    int64_t zz = static_cast<int64_t>(z) + 719468LL;
    int64_t era = (zz >= 0 ? zz : zz - 146096LL) / 146097LL;
    uint64_t doe = static_cast<uint64_t>(zz - era * 146097LL);
    uint64_t yoe = (doe - doe / 1460ULL + doe / 36524ULL - doe / 146096ULL) / 365ULL;
    int64_t y = static_cast<int64_t>(yoe) + era * 400LL;
    uint64_t doy = doe - (365ULL * yoe + yoe / 4ULL - yoe / 100ULL);
    uint64_t mp = (5ULL * doy + 2ULL) / 153ULL;
    uint64_t d = doy - (153ULL * mp + 2ULL) / 5ULL + 1ULL;
    uint64_t m = mp < 10ULL ? mp + 3ULL : mp - 9ULL;
    y += (m <= 2ULL ? 1LL : 0LL);
    out_year = static_cast<int16_t>(y);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%04lld-%02llu-%02llu",
                  static_cast<long long>(y), static_cast<unsigned long long>(m), static_cast<unsigned long long>(d));
    return std::string(buf);
}

std::string method_enum_to_str(uint8_t m) {
    switch (static_cast<MethodEnum>(m)) {
        case MethodEnum::XRAY: return "X-RAY";
        case MethodEnum::EM: return "EM";
        case MethodEnum::NMR: return "NMR";
        case MethodEnum::EC: return "ELECTRON_CRYST";
        case MethodEnum::NEUTRON: return "NEUTRON";
        default: return "OTHER";
    }
}

std::string modality_primary_str(uint8_t mask) {
    if (mask & MOD_ABAG) return "ABAG";
    if (mask & MOD_PL) return "PL";
    if (mask & MOD_PEPP) return "PEPP";
    if (mask & MOD_PDNA) return "PDNA";
    if (mask & MOD_PRNA) return "PRNA";
    if (mask & MOD_RNA_SM) return "RNA_SM";
    if (mask & MOD_DNA_SM) return "DNA_SM";
    if (mask & MOD_PP) return "PP";
    return "MONOMER";
}

std::string poly_type_to_str(uint8_t pt) {
    switch (static_cast<PolymerType>(pt)) {
        case PolymerType::PROTEIN: return "polypeptide(L)";
        case PolymerType::PEPTIDE: return "peptide";
        case PolymerType::DNA: return "polydeoxyribonucleotide";
        case PolymerType::RNA: return "polyribonucleotide";
        case PolymerType::NA_HYBRID: return "polydeoxyribonucleotide/polyribonucleotide hybrid";
        case PolymerType::WATER: return "water";
        default: return "";
    }
}

} // namespace

// ============================================================================
// Export Catalog Relational Tables via Zero-Copy Arrow C Stream Interface
// ============================================================================
ArrowArrayStream* export_entries_stream(const MolStoreEngine& engine) {
    const uint32_t n = engine.num_entries();
    const EntryDir* ed = engine.entries();
    const AnisotropDir* ad = engine.anisotrop_dirs();
    const uint32_t n_aniso = engine.header().num_anisotrop_dir;

    std::vector<int32_t> entry_id(n), n_models(n), n_entities(n), n_chains(n), n_res(n), n_atoms(n), n_het(n), n_wat(n), n_ani(n);
    std::vector<int16_t> rel_year(n), n_asm(n);
    std::vector<uint16_t> mod_mask(n);
    std::vector<int8_t> max_dec(n);
    std::vector<float> res_f32(n), xmin(n), ymin(n), zmin(n), xmax(n), ymax(n), zmax(n);
    std::vector<uint8_t> has_prot(n), has_dna(n), has_rna(n), has_lig(n), has_ab(n);
    std::vector<std::string> pdb_id(n), method(n), rel_date(n), modality(n);

    for (uint32_t i = 0; i < n; ++i) {
        entry_id[i] = static_cast<int32_t>(ed[i].entry_idx);
        pdb_id[i] = ed[i].pdb_id;
        method[i] = method_enum_to_str(ed[i].method_enum);
        res_f32[i] = (ed[i].resolution_milli == kNullUint32) ? 0.0f : static_cast<float>(ed[i].resolution_milli) / 1000.0f;
        rel_date[i] = days_to_iso(ed[i].release_date_days, rel_year[i]);
        n_models[i] = ed[i].num_models;
        n_entities[i] = ed[i].entity_count;
        n_chains[i] = ed[i].num_chains;
        n_res[i] = static_cast<int32_t>(ed[i].num_residues);
        n_atoms[i] = static_cast<int32_t>(ed[i].num_atoms_total);
        n_het[i] = static_cast<int32_t>(ed[i].num_atoms_hetatm);
        n_wat[i] = static_cast<int32_t>(ed[i].num_atoms_water);
        n_ani[i] = (ed[i].anisotrop_dir_idx < n_aniso) ? static_cast<int32_t>(ad[ed[i].anisotrop_dir_idx].num_rows) : 0;
        n_asm[i] = static_cast<int16_t>(ed[i].asm_spec_count);
        max_dec[i] = static_cast<int8_t>(entry_max_decimals(ed[i]));
        mod_mask[i] = ed[i].modality_mask;
        modality[i] = modality_primary_str(ed[i].modality_mask);
        has_prot[i] = (ed[i].flags & EFLAG_HAS_PROTEIN) ? 1 : 0;
        has_dna[i]  = ((ed[i].modality_mask & (MOD_PDNA | MOD_DNA_SM)) != 0) ? 1 : 0;
        has_rna[i]  = ((ed[i].modality_mask & (MOD_PRNA | MOD_RNA_SM)) != 0) ? 1 : 0;
        has_lig[i]  = (ed[i].flags & EFLAG_HAS_LIGAND) ? 1 : 0;
        has_ab[i]   = (ed[i].modality_mask & MOD_ABAG) ? 1 : 0;
        xmin[i] = ed[i].aabb_min[0]; ymin[i] = ed[i].aabb_min[1]; zmin[i] = ed[i].aabb_min[2];
        xmax[i] = ed[i].aabb_max[0]; ymax[i] = ed[i].aabb_max[1]; zmax[i] = ed[i].aabb_max[2];
    }

    auto batch = std::make_shared<OwnedBatch>();
    batch->num_rows = n;
    auto col_res = make_fixed_col("resolution", "f", res_f32, true);
    for (uint32_t i = 0; i < n; ++i) {
        if (ed[i].resolution_milli == kNullUint32) col_res.set_null_bit(i, false);
    }

    batch->cols = {
        make_fixed_col("entry_id", "i", entry_id),
        make_utf8_col("pdb_id", pdb_id),
        make_utf8_col("method", method),
        std::move(col_res),
        make_utf8_col("release_date", rel_date),
        make_fixed_col("release_year", "s", rel_year),
        make_fixed_col("n_models", "i", n_models),
        make_fixed_col("n_entities", "i", n_entities),
        make_fixed_col("n_chains", "i", n_chains),
        make_fixed_col("n_residues", "i", n_res),
        make_fixed_col("n_atoms", "i", n_atoms),
        make_fixed_col("n_hetatms", "i", n_het),
        make_fixed_col("n_waters", "i", n_wat),
        make_fixed_col("n_anisotrop", "i", n_ani),
        make_fixed_col("n_assemblies", "s", n_asm),
        make_fixed_col("max_coord_decimals", "c", max_dec),
        make_utf8_col("modality", modality),
        make_fixed_col("modality_mask", "S", mod_mask),
        make_bool_col("has_protein", has_prot),
        make_bool_col("has_dna", has_dna),
        make_bool_col("has_rna", has_rna),
        make_bool_col("has_ligand", has_lig),
        make_bool_col("has_antibody", has_ab),
        make_fixed_col("xmin", "f", xmin),
        make_fixed_col("ymin", "f", ymin),
        make_fixed_col("zmin", "f", zmin),
        make_fixed_col("xmax", "f", xmax),
        make_fixed_col("ymax", "f", ymax),
        make_fixed_col("zmax", "f", zmax),
    };

    std::vector<std::tuple<std::string, std::string, bool>> spec;
    for (const auto& c : batch->cols) spec.emplace_back(c.name, c.format, c.nullable);
    return make_vector_stream(std::move(spec), {batch});
}

ArrowArrayStream* export_chains_stream(const MolStoreEngine& engine) {
    const uint32_t n = engine.header().num_chains;
    const ChainMeta* cm = engine.chains();
    const EntryDir* ed = engine.entries();

    std::vector<int32_t> entry_id(n), seqres(n), res_cnt(n), bb_cnt(n);
    std::vector<std::string> pdb_id(n), lasym(n), aasym(n), eid(n), ptype(n);
    std::vector<float> xmin(n), ymin(n), zmin(n), xmax(n), ymax(n), zmax(n);

    for (uint32_t i = 0; i < n; ++i) {
        entry_id[i] = static_cast<int32_t>(cm[i].entry_idx);
        pdb_id[i] = ed[cm[i].entry_idx].pdb_id;
        lasym[i] = cm[i].label_asym_id;
        aasym[i] = cm[i].auth_asym_id;
        eid[i] = std::to_string(cm[i].entity_id);
        ptype[i] = poly_type_to_str(cm[i].polymer_type);
        seqres[i] = static_cast<int32_t>(cm[i].seqres_len);
        res_cnt[i] = static_cast<int32_t>(cm[i].resolved_res_count);
        bb_cnt[i] = static_cast<int32_t>(cm[i].resolved_bb_count);
        xmin[i] = cm[i].aabb_min[0]; ymin[i] = cm[i].aabb_min[1]; zmin[i] = cm[i].aabb_min[2];
        xmax[i] = cm[i].aabb_max[0]; ymax[i] = cm[i].aabb_max[1]; zmax[i] = cm[i].aabb_max[2];
    }

    auto batch = std::make_shared<OwnedBatch>();
    batch->num_rows = n;
    batch->cols = {
        make_fixed_col("entry_id", "i", entry_id),
        make_utf8_col("pdb_id", pdb_id),
        make_utf8_col("label_asym_id", lasym),
        make_utf8_col("auth_asym_id", aasym),
        make_utf8_col("entity_id", eid),
        make_utf8_col("poly_type", ptype, true, true),
        make_fixed_col("seqres_len", "i", seqres),
        make_fixed_col("resolved_res_count", "i", res_cnt),
        make_fixed_col("resolved_backbone_res_count", "i", bb_cnt),
        make_fixed_col("xmin", "f", xmin),
        make_fixed_col("ymin", "f", ymin),
        make_fixed_col("zmin", "f", zmin),
        make_fixed_col("xmax", "f", xmax),
        make_fixed_col("ymax", "f", ymax),
        make_fixed_col("zmax", "f", zmax),
    };
    std::vector<std::tuple<std::string, std::string, bool>> spec;
    for (const auto& c : batch->cols) spec.emplace_back(c.name, c.format, c.nullable);
    return make_vector_stream(std::move(spec), {batch});
}

ArrowArrayStream* export_entities_stream(const MolStoreEngine& engine) {
    const uint32_t n = engine.header().num_entities;
    const EntityMeta* em = engine.entities();
    const EntryDir* ed = engine.entries();
    const char* pool = engine.string_pool();

    std::vector<int32_t> entry_id(n), seq_len(n);
    std::vector<std::string> pdb_id(n), eid(n), etype(n), ptype(n), seq(n), desc(n);
    for (uint32_t i = 0; i < n; ++i) {
        entry_id[i] = static_cast<int32_t>(em[i].entry_idx);
        pdb_id[i] = ed[em[i].entry_idx].pdb_id;
        eid[i] = std::to_string(em[i].entity_id);
        static const char* kET[] = {"other", "polymer", "non-polymer", "water", "branched"};
        etype[i] = (em[i].entity_type < 5) ? kET[em[i].entity_type] : "other";
        ptype[i] = poly_type_to_str(em[i].polymer_type);
        seq[i].assign(pool + em[i].seq_offset, em[i].seq_len);
        seq_len[i] = static_cast<int32_t>(em[i].seq_len);
        desc[i].assign(pool + em[i].desc_offset, em[i].desc_len);
    }

    auto batch = std::make_shared<OwnedBatch>();
    batch->num_rows = n;
    batch->cols = {
        make_fixed_col("entry_id", "i", entry_id),
        make_utf8_col("pdb_id", pdb_id),
        make_utf8_col("entity_id", eid),
        make_utf8_col("entity_type", etype),
        make_utf8_col("poly_type", ptype, true, true),
        make_utf8_col("pdbx_seq_one_letter_code_can", seq, true, true),
        make_fixed_col("seq_len", "i", seq_len),
        make_utf8_col("description", desc, true, true),
    };
    std::vector<std::tuple<std::string, std::string, bool>> spec;
    for (const auto& c : batch->cols) spec.emplace_back(c.name, c.format, c.nullable);
    return make_vector_stream(std::move(spec), {batch});
}

ArrowArrayStream* export_modres_stream(const MolStoreEngine& engine) {
    const uint32_t n = engine.header().num_modres;
    const ModResMeta* mr = engine.modres();
    const EntryDir* ed = engine.entries();

    std::vector<int32_t> entry_id(n), lseq(n), aseq(n);
    std::vector<std::string> pdb_id(n), lasym(n), comp(n), pcomp(n);
    for (uint32_t i = 0; i < n; ++i) {
        entry_id[i] = static_cast<int32_t>(mr[i].entry_idx);
        pdb_id[i] = ed[mr[i].entry_idx].pdb_id;
        lasym[i] = mr[i].label_asym_id;
        lseq[i] = mr[i].label_seq_id;
        aseq[i] = mr[i].auth_seq_id;
        comp[i] = mr[i].comp_id;
        pcomp[i] = mr[i].parent_comp_id;
    }

    auto batch = std::make_shared<OwnedBatch>();
    batch->num_rows = n;
    auto c_lseq = make_fixed_col("label_seq_id", "i", lseq, true);
    for (uint32_t i = 0; i < n; ++i) if (lseq[i] == kNullDateDays) c_lseq.set_null_bit(i, false);
    batch->cols = {
        make_fixed_col("entry_id", "i", entry_id),
        make_utf8_col("pdb_id", pdb_id),
        make_utf8_col("label_asym_id", lasym, true, true),
        std::move(c_lseq),
        make_fixed_col("auth_seq_id", "i", aseq),
        make_utf8_col("label_comp_id", comp),
        make_utf8_col("parent_comp_id", pcomp, true, true),
    };
    std::vector<std::tuple<std::string, std::string, bool>> spec;
    for (const auto& c : batch->cols) spec.emplace_back(c.name, c.format, c.nullable);
    return make_vector_stream(std::move(spec), {batch});
}

ArrowArrayStream* export_symops_stream(const MolStoreEngine& engine) {
    const uint32_t ns = engine.header().num_asm_specs;
    const AsmSpec* specs = engine.asm_specs();
    const AsmInstance* insts = engine.asm_instances();
    const SymOp* ops = engine.sym_ops();
    const ChainMeta* chains = engine.chains();
    const EntryDir* ed = engine.entries();

    const uint32_t total = engine.header().num_asm_instances;
    std::vector<int32_t> entry_id(total), inst_idx(total);
    std::vector<int16_t> asm_idx(total);
    std::vector<uint8_t> is_id(total);
    std::vector<std::string> pdb_id(total), asm_id(total), lasym(total), op_id(total);
    std::vector<double> r[9], t[3];
    for (int k = 0; k < 9; ++k) r[k].resize(total);
    for (int k = 0; k < 3; ++k) t[k].resize(total);

    uint32_t row = 0;
    for (uint32_t s = 0; s < ns; ++s) {
        const auto& sp = specs[s];
        const auto& e = ed[sp.entry_idx];
        int16_t local_ai = static_cast<int16_t>(s - e.asm_spec_offset);
        for (uint32_t k = 0; k < sp.instance_count && row < total; ++k) {
            const auto& ai = insts[sp.instance_offset + k];
            const auto& op = ops[e.sym_op_offset + ai.oper_local_idx];
            entry_id[row] = static_cast<int32_t>(sp.entry_idx);
            pdb_id[row] = e.pdb_id;
            asm_id[row] = sp.asm_id;
            asm_idx[row] = local_ai;
            inst_idx[row] = static_cast<int32_t>(k);
            lasym[row] = (ai.chain_local_idx < e.num_chains)
                         ? chains[e.chain_meta_offset + ai.chain_local_idx].label_asym_id : "";
            op_id[row] = op.oper_id;
            is_id[row] = op.is_identity;
            for (int j = 0; j < 9; ++j) r[j][row] = op.R[j];
            for (int j = 0; j < 3; ++j) t[j][row] = op.t[j];
            row++;
        }
    }

    auto batch = std::make_shared<OwnedBatch>();
    batch->num_rows = row;
    batch->cols = {
        make_fixed_col("entry_id", "i", entry_id),
        make_utf8_col("pdb_id", pdb_id),
        make_utf8_col("assembly_id", asm_id),
        make_fixed_col("assembly_idx", "s", asm_idx),
        make_fixed_col("instance_idx", "i", inst_idx),
        make_utf8_col("label_asym_id", lasym),
        make_utf8_col("oper_id", op_id),
        make_bool_col("is_identity", is_id),
        make_fixed_col("r00", "g", r[0]), make_fixed_col("r01", "g", r[1]), make_fixed_col("r02", "g", r[2]),
        make_fixed_col("r10", "g", r[3]), make_fixed_col("r11", "g", r[4]), make_fixed_col("r12", "g", r[5]),
        make_fixed_col("r20", "g", r[6]), make_fixed_col("r21", "g", r[7]), make_fixed_col("r22", "g", r[8]),
        make_fixed_col("t0", "g", t[0]),  make_fixed_col("t1", "g", t[1]),  make_fixed_col("t2", "g", t[2]),
    };
    std::vector<std::tuple<std::string, std::string, bool>> spec;
    for (const auto& c : batch->cols) spec.emplace_back(c.name, c.format, c.nullable);
    return make_vector_stream(std::move(spec), {batch});
}

ArrowArrayStream* export_atoms_stream(
    const MolStoreEngine& engine,
    const std::vector<uint32_t>& entry_indices,
    uint32_t col_mask,
    bool restore_row_order,
    int32_t asm_local_idx) {

    std::vector<std::shared_ptr<OwnedBatch>> batches;
    batches.reserve(entry_indices.size());

    for (uint32_t eidx : entry_indices) {
        DecodedAtoms da;
        if (asm_local_idx >= 0) {
            engine.read_assembly_virtual(eidx, static_cast<uint32_t>(asm_local_idx), col_mask, da, true);
        } else {
            engine.read_entry(eidx, col_mask, da, true, restore_row_order);
        }
        const uint32_t n = da.num_atoms;
        auto batch = std::make_shared<OwnedBatch>();
        batch->num_rows = n;

        std::vector<int32_t> eid_col(n, static_cast<int32_t>(eidx));
        std::vector<std::string> pid_col(n, da.pdb_id);
        std::vector<int32_t> aid_col(n);
        std::vector<std::string> gpdb_col(n), elem_col(n), latom_col(n), lalt_col(n);
        std::vector<std::string> lcomp_col(n), lasym_col(n), lent_col(n), ins_col(n);
        std::vector<std::string> acomp_col(n), aasym_col(n), aatom_col(n), chg_str_col(n);
        std::vector<int32_t> lseq_col(n), aseq_col(n);
        std::vector<int16_t> mnum_col(n);
        std::vector<uint8_t> role_col(n);
        std::vector<uint64_t> morton_col(n);
        std::vector<double> occ_col(n, 1.0), bf_col(n, 0.0);

        for (uint32_t i = 0; i < n; ++i) {
            aid_col[i] = !da.atom_site_id.empty() ? static_cast<int32_t>(da.atom_site_id[i]) : static_cast<int32_t>(i + 1);
            gpdb_col[i] = da.group_pdb[i] ? "HETATM" : "ATOM";
            elem_col[i] = da.dict.elements[da.elem_dict_id[i]];
            latom_col[i] = da.dict.atom_ids[da.atom_dict_id[i]];
            lalt_col[i] = (!da.alt_dict_id.empty() && da.alt_dict_id[i] < da.dict.alt_ids.size())
                          ? da.dict.alt_ids[da.alt_dict_id[i]] : "";
            lcomp_col[i] = da.dict.comp_ids[da.comp_dict_id[i]];
            lasym_col[i] = (da.chain_local_idx[i] < da.dict.label_asyms.size())
                           ? da.dict.label_asyms[da.chain_local_idx[i]] : "";
            lent_col[i]  = (da.entity_dict_id[i] < da.dict.entity_ids.size())
                           ? da.dict.entity_ids[da.entity_dict_id[i]] : "";
            lseq_col[i]  = da.label_seq_id[i];
            ins_col[i]   = (!da.ins_dict_id.empty() && da.ins_dict_id[i] < da.dict.ins_codes.size())
                           ? da.dict.ins_codes[da.ins_dict_id[i]] : "";
            aseq_col[i]  = da.auth_seq_id[i];
            acomp_col[i] = lcomp_col[i];
            aasym_col[i] = (!da.auth_asym_dict_id.empty() && da.auth_asym_dict_id[i] < da.dict.auth_asyms.size())
                           ? da.dict.auth_asyms[da.auth_asym_dict_id[i]] : lasym_col[i];
            aatom_col[i] = latom_col[i];
            chg_str_col[i] = (!da.charge_dict_id.empty() && da.charge_dict_id[i] < da.dict.charge_strs.size())
                             ? da.dict.charge_strs[da.charge_dict_id[i]] : "";
            mnum_col[i]  = static_cast<int16_t>(da.model_num[i]);
            role_col[i]  = da.tier[i];
            morton_col[i] = morton3d_encode_global(da.x[i], da.y[i], da.z[i]);
            if (!da.occupancy.empty()) occ_col[i] = da.occupancy[i];
            if (!da.b_factor.empty()) bf_col[i] = da.b_factor[i];
        }
        for (const auto& kv : da.auth_comp_overrides) {
            if (kv.first < n) acomp_col[kv.first] = kv.second;
        }
        for (const auto& kv : da.auth_atom_overrides) {
            if (kv.first < n) aatom_col[kv.first] = kv.second;
        }

        auto c_lseq = make_fixed_col("label_seq_id", "i", lseq_col, true);
        auto c_aseq = make_fixed_col("auth_seq_id", "i", aseq_col, true);
        for (uint32_t i = 0; i < n; ++i) {
            if (lseq_col[i] == kNullDateDays) c_lseq.set_null_bit(i, false);
            if (aseq_col[i] == kNullDateDays) c_aseq.set_null_bit(i, false);
        }

        batch->cols = {
            make_fixed_col("entry_id", "i", eid_col),
            make_utf8_col("pdb_id", pid_col),
            make_fixed_col("atom_id", "i", aid_col),
            make_utf8_col("group_PDB", gpdb_col),
            make_utf8_col("type_symbol", elem_col),
            make_utf8_col("label_atom_id", latom_col),
            make_utf8_col("label_alt_id", lalt_col, true, true),
            make_utf8_col("label_comp_id", lcomp_col),
            make_utf8_col("label_asym_id", lasym_col),
            make_utf8_col("label_entity_id", lent_col),
            std::move(c_lseq),
            make_utf8_col("pdbx_PDB_ins_code", ins_col, true, true),
            make_fixed_col("Cartn_x", "g", da.x),
            make_fixed_col("Cartn_y", "g", da.y),
            make_fixed_col("Cartn_z", "g", da.z),
            make_fixed_col("occupancy", "g", occ_col),
            make_fixed_col("B_iso_or_equiv", "g", bf_col),
            make_utf8_col("pdbx_formal_charge", chg_str_col, true, true),
            std::move(c_aseq),
            make_utf8_col("auth_comp_id", acomp_col),
            make_utf8_col("auth_asym_id", aasym_col),
            make_utf8_col("auth_atom_id", aatom_col),
            make_fixed_col("pdbx_PDB_model_num", "s", mnum_col),
            make_fixed_col("atom_role", "C", role_col),
            make_fixed_col("morton3d", "L", morton_col),
        };
        batches.push_back(std::move(batch));
    }

    std::vector<std::tuple<std::string, std::string, bool>> spec = {
        {"entry_id", "i", false}, {"pdb_id", "u", false}, {"atom_id", "i", false},
        {"group_PDB", "u", false}, {"type_symbol", "u", false}, {"label_atom_id", "u", false},
        {"label_alt_id", "u", true}, {"label_comp_id", "u", false}, {"label_asym_id", "u", false},
        {"label_entity_id", "u", false}, {"label_seq_id", "i", true}, {"pdbx_PDB_ins_code", "u", true},
        {"Cartn_x", "g", false}, {"Cartn_y", "g", false}, {"Cartn_z", "g", false},
        {"occupancy", "g", false}, {"B_iso_or_equiv", "g", false}, {"pdbx_formal_charge", "u", true},
        {"auth_seq_id", "i", true}, {"auth_comp_id", "u", false}, {"auth_asym_id", "u", false},
        {"auth_atom_id", "u", false}, {"pdbx_PDB_model_num", "s", false}, {"atom_role", "C", false},
        {"morton3d", "L", false}
    };
    return make_vector_stream(std::move(spec), std::move(batches));
}

ArrowArrayStream* export_anisotrop_stream(
    const MolStoreEngine& engine,
    const std::vector<uint32_t>& entry_indices) {

    std::vector<std::shared_ptr<OwnedBatch>> batches;
    const EntryDir* ed = engine.entries();

    for (uint32_t eidx : entry_indices) {
        DecodedAnisotrop an;
        if (!engine.read_anisotrop(eidx, an)) continue;
        const uint32_t n = an.num_rows;
        auto batch = std::make_shared<OwnedBatch>();
        batch->num_rows = n;
        std::vector<int32_t> eid_col(n, static_cast<int32_t>(eidx));
        std::vector<std::string> pid_col(n, ed[eidx].pdb_id);
        std::vector<int32_t> aid_col(n);
        for (uint32_t i = 0; i < n; ++i) aid_col[i] = static_cast<int32_t>(an.atom_site_id[i]);
        batch->cols = {
            make_fixed_col("entry_id", "i", eid_col),
            make_utf8_col("pdb_id", pid_col),
            make_fixed_col("atom_id", "i", aid_col),
            make_fixed_col("u11", "g", an.u11),
            make_fixed_col("u22", "g", an.u22),
            make_fixed_col("u33", "g", an.u33),
            make_fixed_col("u12", "g", an.u12),
            make_fixed_col("u13", "g", an.u13),
            make_fixed_col("u23", "g", an.u23),
        };
        batches.push_back(std::move(batch));
    }

    std::vector<std::tuple<std::string, std::string, bool>> spec = {
        {"entry_id", "i", false}, {"pdb_id", "u", false}, {"atom_id", "i", false},
        {"u11", "g", false}, {"u22", "g", false}, {"u33", "g", false},
        {"u12", "g", false}, {"u13", "g", false}, {"u23", "g", false}
    };
    return make_vector_stream(std::move(spec), std::move(batches));
}

} // namespace molstore
