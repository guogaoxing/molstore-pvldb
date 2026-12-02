#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "molstore/arrow_bridge.hpp"
#include "molstore/codec_stardelta.hpp"
#include "molstore/engine.hpp"
#include "molstore/ingest.hpp"
#include "molstore/spatial_index.hpp"

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace py = pybind11;
using namespace molstore;

namespace {

void release_arrow_stream_capsule(PyObject* cap) {
    auto* stream = reinterpret_cast<ArrowArrayStream*>(PyCapsule_GetPointer(cap, "arrow_array_stream"));
    if (stream) {
        if (stream->release) stream->release(stream);
        delete stream;
    }
}

py::capsule wrap_arrow_stream(ArrowArrayStream* stream) {
    return py::capsule(stream, "arrow_array_stream", release_arrow_stream_capsule);
}

struct ArrowStreamHolder {
    ArrowArrayStream* stream = nullptr;
    explicit ArrowStreamHolder(ArrowArrayStream* s) : stream(s) {}
    ~ArrowStreamHolder() {
        if (stream) {
            if (stream->release) stream->release(stream);
            delete stream;
        }
    }
    ArrowStreamHolder(const ArrowStreamHolder&) = delete;
    ArrowStreamHolder& operator=(const ArrowStreamHolder&) = delete;

    py::capsule arrow_c_stream(py::object /*requested_schema*/) {
        if (!stream) throw std::runtime_error("ArrowStreamHolder already consumed");
        ArrowArrayStream* s = stream;
        stream = nullptr;
        return wrap_arrow_stream(s);
    }
};

template <typename T>
py::array_t<T> vec_to_numpy(std::vector<T>&& v) {
    auto* heap_v = new std::vector<T>(std::move(v));
    py::capsule free_when_done(heap_v, [](void* p) { delete reinterpret_cast<std::vector<T>*>(p); });
    return py::array_t<T>(
        {static_cast<py::ssize_t>(heap_v->size())},
        {static_cast<py::ssize_t>(sizeof(T))},
        heap_v->data(),
        free_when_done);
}

template <typename T>
py::array_t<T> vec_to_numpy_shaped(std::vector<T>&& v, std::vector<py::ssize_t> shape) {
    auto* heap_v = new std::vector<T>(std::move(v));
    py::capsule free_when_done(heap_v, [](void* p) { delete reinterpret_cast<std::vector<T>*>(p); });
    std::vector<py::ssize_t> strides(shape.size());
    py::ssize_t s = static_cast<py::ssize_t>(sizeof(T));
    for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
        strides[i] = s;
        s *= shape[i];
    }
    return py::array_t<T>(shape, strides, heap_v->data(), free_when_done);
}

py::dict timers_to_pydict(const PhaseTimers& t) {
    py::dict d;
    // Exact seconds keys expected by bench/engines/molstore_engine.py
    d["t_io"] = t.t_io_ns * 1e-9;
    d["t_decode"] = t.t_decode_ns * 1e-9;
    d["t_filter"] = t.t_filter_ns * 1e-9;
    d["t_sym"] = t.t_sym_ns * 1e-9;
    d["t_pack"] = t.t_pack_ns * 1e-9;
    // Also expose ms & counters
    d["t_io_ms"] = t.t_io_ns * 1e-6;
    d["t_decode_ms"] = t.t_decode_ns * 1e-6;
    d["t_filter_ms"] = t.t_filter_ns * 1e-6;
    d["t_sym_ms"] = t.t_sym_ns * 1e-6;
    d["t_pack_ms"] = t.t_pack_ns * 1e-6;
    d["bytes_read"] = t.bytes_read;
    d["atoms_decoded"] = t.atoms_decoded;
    d["atoms_emitted"] = t.atoms_emitted;
    d["tiles_total"] = t.tiles_total;
    d["tiles_pruned"] = t.tiles_pruned;
    d["sym_ops_total"] = t.sym_ops_total;
    d["sym_ops_pruned"] = t.sym_ops_pruned;
    d["orbits_total"] = t.orbits_total;
    d["orbits_unique"] = t.orbits_unique;
    return d;
}

py::dict decoded_atoms_to_pydict(DecodedAtoms&& da) {
    const uint32_t n = da.num_atoms;
    py::dict d;
    d["pdb_id"] = da.pdb_id;
    d["num_atoms"] = n;

    if (!da.x.empty()) {
        d["Cartn_x"] = vec_to_numpy(std::move(da.x));
        d["Cartn_y"] = vec_to_numpy(std::move(da.y));
        d["Cartn_z"] = vec_to_numpy(std::move(da.z));
    } else if (!da.xf.empty()) {
        d["Cartn_x"] = vec_to_numpy(std::move(da.xf));
        d["Cartn_y"] = vec_to_numpy(std::move(da.yf));
        d["Cartn_z"] = vec_to_numpy(std::move(da.zf));
    }

    if (!da.b_factor.empty()) d["B_iso_or_equiv"] = vec_to_numpy(std::move(da.b_factor));
    if (!da.occupancy.empty()) d["occupancy"] = vec_to_numpy(std::move(da.occupancy));
    {
        std::vector<int64_t> ids(n);
        if (!da.atom_site_id.empty()) {
            for (uint32_t i = 0; i < n; ++i) ids[i] = static_cast<int64_t>(da.atom_site_id[i]);
        } else {
            for (uint32_t i = 0; i < n; ++i) ids[i] = static_cast<int64_t>(i + 1);
        }
        auto id_arr = vec_to_numpy(std::move(ids));
        d["id"] = id_arr;
        d["atom_id"] = id_arr; // zero-copy alias for canonical_schema.json & bench/engines/molstore_engine.py
    }
    {
        std::vector<int32_t> mnums(n), lseq(n), aseq(n);
        for (uint32_t i = 0; i < n; ++i) {
            mnums[i] = static_cast<int32_t>(da.model_num[i]);
            lseq[i] = (da.label_seq_id[i] == kNullDateDays) ? -1 : da.label_seq_id[i];
            aseq[i] = (da.auth_seq_id[i] == kNullDateDays) ? -1 : da.auth_seq_id[i];
        }
        d["pdbx_PDB_model_num"] = vec_to_numpy(std::move(mnums));
        d["label_seq_id"] = vec_to_numpy(std::move(lseq));
        d["auth_seq_id"] = vec_to_numpy(std::move(aseq));
    }
    d["atom_role"] = vec_to_numpy(std::move(da.tier));

    py::list gpdb(n), elem(n), latom(n), lalt(n), lcomp(n), lasym(n), lent(n), ins(n), chg(n), acomp(n), aasym(n), aatom(n);
    std::vector<std::string> ac_vec(n), aa_vec(n);
    for (uint32_t i = 0; i < n; ++i) {
        ac_vec[i] = da.dict.comp_ids[da.comp_dict_id[i]];
        aa_vec[i] = da.dict.atom_ids[da.atom_dict_id[i]];
    }
    for (const auto& kv : da.auth_comp_overrides) if (kv.first < n) ac_vec[kv.first] = kv.second;
    for (const auto& kv : da.auth_atom_overrides) if (kv.first < n) aa_vec[kv.first] = kv.second;

    for (uint32_t i = 0; i < n; ++i) {
        gpdb[i]  = da.group_pdb[i] ? "HETATM" : "ATOM";
        elem[i]  = da.dict.elements[da.elem_dict_id[i]];
        latom[i] = da.dict.atom_ids[da.atom_dict_id[i]];
        lalt[i]  = (!da.alt_dict_id.empty() && da.alt_dict_id[i] < da.dict.alt_ids.size())
                   ? da.dict.alt_ids[da.alt_dict_id[i]] : "";
        lcomp[i] = da.dict.comp_ids[da.comp_dict_id[i]];
        const std::string& la = (da.chain_local_idx[i] < da.dict.label_asyms.size())
                                ? da.dict.label_asyms[da.chain_local_idx[i]] : "";
        lasym[i] = la;
        lent[i]  = (da.entity_dict_id[i] < da.dict.entity_ids.size())
                   ? da.dict.entity_ids[da.entity_dict_id[i]] : "";
        ins[i]   = (!da.ins_dict_id.empty() && da.ins_dict_id[i] < da.dict.ins_codes.size())
                   ? da.dict.ins_codes[da.ins_dict_id[i]] : "";
        chg[i]   = (!da.charge_dict_id.empty() && da.charge_dict_id[i] < da.dict.charge_strs.size())
                   ? da.dict.charge_strs[da.charge_dict_id[i]] : "";
        acomp[i] = ac_vec[i];
        aasym[i] = (!da.auth_asym_dict_id.empty() && da.auth_asym_dict_id[i] < da.dict.auth_asyms.size())
                   ? da.dict.auth_asyms[da.auth_asym_dict_id[i]] : la;
        aatom[i] = aa_vec[i];
    }

    d["group_PDB"] = std::move(gpdb);
    d["type_symbol"] = std::move(elem);
    d["label_atom_id"] = std::move(latom);
    d["label_alt_id"] = std::move(lalt);
    d["label_comp_id"] = std::move(lcomp);
    d["label_asym_id"] = std::move(lasym);
    d["label_entity_id"] = std::move(lent);
    d["pdbx_PDB_ins_code"] = std::move(ins);
    d["pdbx_formal_charge"] = std::move(chg);
    d["auth_comp_id"] = std::move(acomp);
    d["auth_asym_id"] = std::move(aasym);
    d["auth_atom_id"] = std::move(aatom);
    if (!da.asm_copy_id.empty()) d["asm_copy_id"] = vec_to_numpy(std::move(da.asm_copy_id));
    if (!da.asm_inst_idx.empty()) d["asm_inst_idx"] = vec_to_numpy(std::move(da.asm_inst_idx));
    if (!da.orig_row_idx.empty()) d["orig_row_idx"] = vec_to_numpy(std::move(da.orig_row_idx));
    return d;
}

py::dict anisotrop_to_pydict(DecodedAnisotrop&& an) {
    py::dict ad;
    if (an.num_rows == 0) return ad;
    std::vector<int64_t> ids(an.num_rows);
    for (uint32_t i = 0; i < an.num_rows; ++i) ids[i] = static_cast<int64_t>(an.atom_site_id[i]);
    auto id_arr = vec_to_numpy(std::move(ids));
    auto u11 = vec_to_numpy(std::move(an.u11));
    auto u22 = vec_to_numpy(std::move(an.u22));
    auto u33 = vec_to_numpy(std::move(an.u33));
    auto u12 = vec_to_numpy(std::move(an.u12));
    auto u13 = vec_to_numpy(std::move(an.u13));
    auto u23 = vec_to_numpy(std::move(an.u23));
    // Provide both mmCIF tags (audit_common.py) and canonical_schema.json lowercase keys (zero-copy refs!)
    ad["id"] = id_arr;      ad["atom_id"] = id_arr;
    ad["U[1][1]"] = u11;    ad["u11"] = u11;
    ad["U[2][2]"] = u22;    ad["u22"] = u22;
    ad["U[3][3]"] = u33;    ad["u33"] = u33;
    ad["U[1][2]"] = u12;    ad["u12"] = u12;
    ad["U[1][3]"] = u13;    ad["u13"] = u13;
    ad["U[2][3]"] = u23;    ad["u23"] = u23;
    return ad;
}

} // namespace

PYBIND11_MODULE(_molstore_cpp, m) {
    m.doc() = "MolStore C++20/AVX-512 Macromolecular Storage & Query Engine";

    m.def("cpu_has_avx512", &cpu_has_avx512);
    m.def("load_buffer_ccds_from_json", &load_buffer_ccds_from_json);
    m.def("morton3d_encode_global", &morton3d_encode_global);

    // Expose both enable_* and use_* aliases so bench/engines/molstore_engine.py binds 1:1!
    py::class_<AblationConfig>(m, "AblationConfig")
        .def(py::init<>())
        .def_readwrite("enable_virtual_sym", &AblationConfig::enable_virtual_sym)
        .def_readwrite("enable_stardelta_tiering", &AblationConfig::enable_stardelta_tiering)
        .def_readwrite("enable_two_tier_skew", &AblationConfig::enable_two_tier_skew)
        .def_readwrite("enable_morton_and_se3_pushdown", &AblationConfig::enable_morton_and_se3_pushdown)
        .def_readwrite("enable_avx512", &AblationConfig::enable_avx512)
        .def_readwrite("enable_orbit_pruning", &AblationConfig::enable_orbit_pruning)
        .def_readwrite("use_virtual_symmetry", &AblationConfig::enable_virtual_sym)
        .def_readwrite("use_stardelta", &AblationConfig::enable_stardelta_tiering)
        .def_readwrite("use_atom_tiering", &AblationConfig::enable_stardelta_tiering)
        .def_readwrite("use_two_tier_skew", &AblationConfig::enable_two_tier_skew)
        .def_readwrite("use_morton_aabb_tiles", &AblationConfig::enable_morton_and_se3_pushdown)
        .def_readwrite("use_tk_inv_pushdown", &AblationConfig::enable_morton_and_se3_pushdown)
        .def_readwrite("use_orbit_pruning", &AblationConfig::enable_orbit_pruning)
        .def_readwrite("use_avx512", &AblationConfig::enable_avx512);

    py::class_<PhaseTimers>(m, "PhaseTimers")
        .def(py::init<>())
        .def_readonly("t_io_ns", &PhaseTimers::t_io_ns)
        .def_readonly("t_decode_ns", &PhaseTimers::t_decode_ns)
        .def_readonly("t_filter_ns", &PhaseTimers::t_filter_ns)
        .def_readonly("t_sym_ns", &PhaseTimers::t_sym_ns)
        .def_readonly("t_pack_ns", &PhaseTimers::t_pack_ns)
        .def_property_readonly("t_io", [](const PhaseTimers& t) { return t.t_io_ns * 1e-9; })
        .def_property_readonly("t_decode", [](const PhaseTimers& t) { return t.t_decode_ns * 1e-9; })
        .def_property_readonly("t_filter", [](const PhaseTimers& t) { return t.t_filter_ns * 1e-9; })
        .def_property_readonly("t_sym", [](const PhaseTimers& t) { return t.t_sym_ns * 1e-9; })
        .def_property_readonly("t_pack", [](const PhaseTimers& t) { return t.t_pack_ns * 1e-9; })
        .def_readonly("bytes_read", &PhaseTimers::bytes_read)
        .def_readonly("atoms_decoded", &PhaseTimers::atoms_decoded)
        .def_readonly("atoms_emitted", &PhaseTimers::atoms_emitted)
        .def_readonly("tiles_total", &PhaseTimers::tiles_total)
        .def_readonly("tiles_pruned", &PhaseTimers::tiles_pruned)
        .def_readonly("sym_ops_total", &PhaseTimers::sym_ops_total)
        .def_readonly("sym_ops_pruned", &PhaseTimers::sym_ops_pruned)
        .def_readonly("orbits_total", &PhaseTimers::orbits_total)
        .def_readonly("orbits_unique", &PhaseTimers::orbits_unique)
        .def("to_dict", &timers_to_pydict);

    py::class_<ArrowStreamHolder>(m, "ArrowStream")
        .def("__arrow_c_stream__", &ArrowStreamHolder::arrow_c_stream, py::arg("requested_schema") = py::none());

    py::class_<CodecBenchEntry>(m, "CodecBenchEntry")
        .def_readonly("codec_name", &CodecBenchEntry::codec_name)
        .def_readonly("raw_bytes", &CodecBenchEntry::raw_bytes)
        .def_readonly("compressed_bytes", &CodecBenchEntry::compressed_bytes)
        .def_readonly("compression_ratio", &CodecBenchEntry::compression_ratio)
        .def_readonly("bytes_per_atom", &CodecBenchEntry::bytes_per_atom)
        .def_readonly("encode_gb_s", &CodecBenchEntry::encode_gb_s)
        .def_readonly("decode_f64_gb_s", &CodecBenchEntry::decode_f64_gb_s)
        .def_readonly("decode_f32_gb_s", &CodecBenchEntry::decode_f32_gb_s)
        .def_readonly("max_abs_error", &CodecBenchEntry::max_abs_error)
        .def_readonly("num_ulp_mismatches", &CodecBenchEntry::num_ulp_mismatches)
        .def_readonly("num_gt_1e4_mismatches", &CodecBenchEntry::num_gt_1e4_mismatches);

    py::class_<MolStoreEngine>(m, "MolStoreEngine")
        .def(py::init<>())
        .def("open", &MolStoreEngine::open)
        .def("close", &MolStoreEngine::close)
        .def("is_open", &MolStoreEngine::is_open)
        .def("num_entries", &MolStoreEngine::num_entries)
        .def("set_ablation", &MolStoreEngine::set_ablation)
        .def("ablation", &MolStoreEngine::ablation)
        .def("advise_cold_cache", &MolStoreEngine::advise_cold_cache)
        .def("lookup_entry_idx", &MolStoreEngine::lookup_entry_idx)
        .def("entry_aabb", [](const MolStoreEngine& eng, uint32_t eidx) {
            if (eidx >= eng.num_entries()) throw std::out_of_range("entry_idx out of range");
            const EntryDir& e = eng.entries()[eidx];
            return py::make_tuple(e.aabb_min[0], e.aabb_min[1], e.aabb_min[2],
                                  e.aabb_max[0], e.aabb_max[1], e.aabb_max[2]);
        })
        .def("all_pdb_ids", [](const MolStoreEngine& eng) {
            uint32_t n = eng.num_entries();
            const EntryDir* ed = eng.entries();
            std::vector<std::string> ids(n);
            for (uint32_t i = 0; i < n; ++i) ids[i] = ed[i].pdb_id;
            return ids;
        })
        .def("entry_info", [](const MolStoreEngine& eng, const std::string& pdb_id) {
            const EntryDir* e = eng.lookup_entry(pdb_id);
            if (!e) throw std::out_of_range("PDB ID not found: " + pdb_id);
            py::dict d;
            d["entry_idx"] = e->entry_idx;
            d["pdb_id"] = std::string(e->pdb_id);
            d["tier"] = static_cast<int>(entry_tier(*e));
            d["max_coord_decimals"] = static_cast<int>(entry_max_decimals(*e));
            d["method_enum"] = e->method_enum;
            d["modality_mask"] = e->modality_mask;
            d["flags"] = e->flags;
            d["num_models"] = e->num_models;
            d["num_chains"] = e->num_chains;
            d["num_residues"] = e->num_residues;
            d["num_atoms_total"] = e->num_atoms_total;
            d["num_atoms_tier0"] = e->num_atoms_tier0;
            d["num_atoms_tier1"] = e->num_atoms_tier1;
            d["num_atoms_tier2"] = e->num_atoms_tier2;
            d["num_atoms_hetatm"] = e->num_atoms_hetatm;
            d["num_atoms_water"] = e->num_atoms_water;
            d["num_tiles"] = e->num_tiles;
            d["asm_spec_count"] = e->asm_spec_count;
            d["frame_length"] = e->frame_length;
            d["tier01_prefix_len"] = e->tier01_prefix_len;
            d["aabb_min"] = std::vector<float>{e->aabb_min[0], e->aabb_min[1], e->aabb_min[2]};
            d["aabb_max"] = std::vector<float>{e->aabb_max[0], e->aabb_max[1], e->aabb_max[2]};
            return d;
        })
        .def("stats", [](const MolStoreEngine& eng) {
            const auto& h = eng.header();
            py::dict d;
            d["num_entries"] = h.num_entries;
            d["total_atoms"] = h.total_atoms_corpus;
            d["num_chains"] = h.num_chains;
            d["num_entities"] = h.num_entities;
            d["num_modres"] = h.num_modres;
            d["num_sym_ops"] = h.num_sym_ops;
            d["num_asm_specs"] = h.num_asm_specs;
            d["num_asm_instances"] = h.num_asm_instances;
            d["num_anisotrop_entries"] = h.num_anisotrop_dir;
            d["num_asm_exceptions"] = h.num_asm_exceptions;
            d["num_tier_a_containers"] = h.num_tier_a_containers;
            d["num_tier_b_containers"] = h.num_tier_b_containers;
            d["num_anisotrop_containers"] = h.num_anisotrop_containers;
            return d;
        })
        .def("fetch_entry", [](const MolStoreEngine& eng, const std::string& pdb_id,
                               bool backbone_only, bool exact_f64, bool restore_row_order,
                               bool include_anisotrop, PhaseTimers* timers) {
            int32_t idx = eng.lookup_entry_idx(pdb_id);
            if (idx < 0) throw std::out_of_range("PDB ID not found: " + pdb_id);
            uint32_t mask = backbone_only ? COL_BACKBONE_ONLY : COL_FULL_ATOM_SITE;
            DecodedAtoms da;
            {
                py::gil_scoped_release rel;
                eng.read_entry(static_cast<uint32_t>(idx), mask, da, exact_f64, restore_row_order, timers);
            }
            py::dict out = decoded_atoms_to_pydict(std::move(da));
            if (include_anisotrop) {
                DecodedAnisotrop an;
                bool has = false;
                { py::gil_scoped_release rel; has = eng.read_anisotrop(static_cast<uint32_t>(idx), an, timers); }
                if (has) out["anisotrop"] = anisotrop_to_pydict(std::move(an));
            }
            return out;
        }, py::arg("pdb_id"), py::arg("backbone_only") = false, py::arg("exact_f64") = true,
           py::arg("restore_row_order") = true, py::arg("include_anisotrop") = false,
           py::arg("timers") = nullptr)
        .def("fetch_anisotrop", [](const MolStoreEngine& eng, const std::string& pdb_id, PhaseTimers* timers) {
            int32_t idx = eng.lookup_entry_idx(pdb_id);
            if (idx < 0) throw std::out_of_range("PDB ID not found: " + pdb_id);
            DecodedAnisotrop an;
            bool has = false;
            { py::gil_scoped_release rel; has = eng.read_anisotrop(static_cast<uint32_t>(idx), an, timers); }
            return has ? anisotrop_to_pydict(std::move(an)) : py::dict();
        }, py::arg("pdb_id"), py::arg("timers") = nullptr)
        .def("materialize_assembly", [](const MolStoreEngine& eng, const std::string& pdb_id,
                                        const std::string& assembly_id, bool backbone_only, PhaseTimers* timers) {
            int32_t idx = eng.lookup_entry_idx(pdb_id);
            if (idx < 0) throw std::out_of_range("PDB ID not found: " + pdb_id);
            const EntryDir& ed = eng.entries()[idx];
            uint32_t asm_local = 0;
            for (uint16_t a = 0; a < ed.asm_spec_count; ++a) {
                if (assembly_id == eng.asm_specs()[ed.asm_spec_offset + a].asm_id) {
                    asm_local = a; break;
                }
            }
            uint32_t mask = backbone_only ? COL_BACKBONE_ONLY : COL_FULL_ATOM_SITE;
            DecodedAtoms da;
            { py::gil_scoped_release rel; eng.read_assembly_virtual(static_cast<uint32_t>(idx), asm_local, mask, da, true, timers); }
            return decoded_atoms_to_pydict(std::move(da));
        }, py::arg("pdb_id"), py::arg("assembly_id") = "1", py::arg("backbone_only") = false,
           py::arg("timers") = nullptr)
        .def("query_assembly_sphere", [](const MolStoreEngine& eng, const std::string& pdb_id,
                                         const std::string& assembly_id,
                                         std::array<double, 3> center, double radius,
                                         PhaseTimers* timers, bool include_identity) {
            int32_t idx = eng.lookup_entry_idx(pdb_id);
            if (idx < 0) throw std::out_of_range("PDB ID not found: " + pdb_id);
            const EntryDir& ed = eng.entries()[idx];
            int32_t asm_local = -1;
            if (!assembly_id.empty() && assembly_id != "asym") {
                asm_local = 0;
                for (uint16_t a = 0; a < ed.asm_spec_count; ++a) {
                    if (assembly_id == eng.asm_specs()[ed.asm_spec_offset + a].asm_id) {
                        asm_local = static_cast<int32_t>(a); break;
                    }
                }
            }
            Q8SphereResult res;
            {
                py::gil_scoped_release rel;
                res = eng.query_q8_sphere_crop(static_cast<uint32_t>(idx), asm_local,
                                               center[0], center[1], center[2], radius, timers,
                                               include_identity);
            }
            py::dict d;
            d["pdb_id"] = res.pdb_id;
            d["atoms_found"] = res.atoms_found;
            d["tiles_scanned"] = res.tiles_scanned;
            d["tiles_total"] = res.tiles_total;
            auto xa = vec_to_numpy(std::move(res.x));
            auto ya = vec_to_numpy(std::move(res.y));
            auto za = vec_to_numpy(std::move(res.z));
            d["Cartn_x"] = xa; d["x"] = xa;
            d["Cartn_y"] = ya; d["y"] = ya;
            d["Cartn_z"] = za; d["z"] = za;
            d["chain_idx"] = vec_to_numpy(std::move(res.chain_idx));
            d["auth_seq_id"] = vec_to_numpy(std::move(res.auth_seq_id));
            if (!res.asm_inst_idx.empty()) d["asm_inst_idx"] = vec_to_numpy(std::move(res.asm_inst_idx));
            if (!res.asm_copy_id.empty()) d["asm_copy_id"] = vec_to_numpy(std::move(res.asm_copy_id));
            if (!res.orig_row_idx.empty()) d["orig_row_idx"] = vec_to_numpy(std::move(res.orig_row_idx));
            return d;
        }, py::arg("pdb_id"), py::arg("assembly_id"), py::arg("center"), py::arg("radius"),
           py::arg("timers") = nullptr, py::arg("include_identity") = false)
        // Arrow C Stream Exports
        .def("entries_arrow", [](const MolStoreEngine& eng) { return std::make_unique<ArrowStreamHolder>(export_entries_stream(eng)); })
        .def("chains_arrow", [](const MolStoreEngine& eng) { return std::make_unique<ArrowStreamHolder>(export_chains_stream(eng)); })
        .def("entities_arrow", [](const MolStoreEngine& eng) { return std::make_unique<ArrowStreamHolder>(export_entities_stream(eng)); })
        .def("mod_residues_arrow", [](const MolStoreEngine& eng) { return std::make_unique<ArrowStreamHolder>(export_modres_stream(eng)); })
        .def("symmetry_ops_arrow", [](const MolStoreEngine& eng) { return std::make_unique<ArrowStreamHolder>(export_symops_stream(eng)); })
        .def("atoms_arrow", [](const MolStoreEngine& eng, const std::vector<std::string>& pdb_ids,
                               bool backbone_only, bool restore_row_order, int32_t asm_local_idx) {
            std::vector<uint32_t> idxs;
            idxs.reserve(pdb_ids.size());
            for (const auto& pid : pdb_ids) {
                int32_t id = eng.lookup_entry_idx(pid);
                if (id >= 0) idxs.push_back(static_cast<uint32_t>(id));
            }
            uint32_t mask = backbone_only ? COL_BACKBONE_ONLY : COL_FULL_ATOM_SITE;
            return std::make_unique<ArrowStreamHolder>(
                export_atoms_stream(eng, idxs, mask, restore_row_order, asm_local_idx));
        }, py::arg("pdb_ids"), py::arg("backbone_only") = false,
           py::arg("restore_row_order") = true, py::arg("asm_local_idx") = -1)
        .def("anisotrop_arrow", [](const MolStoreEngine& eng, const std::vector<std::string>& pdb_ids) {
            std::vector<uint32_t> idxs;
            for (const auto& pid : pdb_ids) {
                int32_t id = eng.lookup_entry_idx(pid);
                if (id >= 0) idxs.push_back(static_cast<uint32_t>(id));
            }
            return std::make_unique<ArrowStreamHolder>(export_anisotrop_stream(eng, idxs));
        })
        // Native C++20 Vectorized Queries (tuple + PhaseTimers* API matching bench/engines/molstore_engine.py 1:1!)
        .def("query_q1", [](const MolStoreEngine& eng, double max_res, int32_t max_date_days, PhaseTimers* timers) {
            std::vector<Q1Bucket> rows;
            { py::gil_scoped_release rel; rows = eng.query_q1_eligibility(max_res, max_date_days, timers); }
            py::list out;
            for (const auto& r : rows) {
                std::string ms = (r.method_enum == 1) ? "X-RAY" : "EM";
                out.append(py::make_tuple(r.year, ms, r.entry_count));
            }
            return out;
        }, py::arg("max_resolution") = 3.5, py::arg("max_release_date_days") = 20088, py::arg("timers") = nullptr)
        .def("query_q2", [](const MolStoreEngine& eng, PhaseTimers* timers) {
            Q2ModalityCounts c;
            { py::gil_scoped_release rel; c = eng.query_q2_modality(timers); }
            static const char* kNames[8] = {"PL", "PP", "ABAG", "PEPP", "PDNA", "PRNA", "RNA_SM", "DNA_SM"};
            py::dict d;
            for (int b = 0; b < 8; ++b) d[kNames[b]] = c.counts[b];
            d["total_entries"] = c.total_entries;
            return d;
        }, py::arg("timers") = nullptr)
        .def("query_q3", [](const MolStoreEngine& eng, bool verify_bb, int num_threads, PhaseTimers* timers) {
            std::vector<Q3ChainGapRow> rows;
            { py::gil_scoped_release rel; rows = eng.query_q3_seqres_gaps(verify_bb, num_threads, timers); }
            py::list out;
            for (const auto& r : rows) {
                out.append(py::make_tuple(r.pdb_id, r.label_asym_id, r.seqres_len, r.resolved_bb_len, r.modres_count, r.missing_fraction));
            }
            return out;
        }, py::arg("verify_backbone") = false, py::arg("num_threads") = 1, py::arg("timers") = nullptr)
        .def("query_q6", [](const MolStoreEngine& eng, const std::vector<uint32_t>& idxs,
                            double radius, uint32_t min_lig, int num_threads, PhaseTimers* timers) {
            std::vector<Q6PocketHit> hits;
            { py::gil_scoped_release rel; hits = eng.query_q6_ligand_pockets(idxs, radius, min_lig, num_threads, timers); }
            py::list out;
            for (const auto& h : hits) {
                out.append(py::make_tuple(h.pdb_id, h.ligand_comp_id, h.ligand_chain, h.ligand_seq_id,
                                          h.pocket_residue_count, h.pocket_atom_count, h.buried_ligand_atoms));
            }
            return out;
        }, py::arg("entry_indices"), py::arg("radius") = 6.0, py::arg("min_ligand_heavy") = 5,
           py::arg("num_threads") = 16, py::arg("timers") = nullptr)
        .def("query_q7", [](const MolStoreEngine& eng, const std::vector<uint32_t>& idxs,
                            int num_threads, PhaseTimers* timers) {
            std::vector<NCIHit> hits;
            { py::gil_scoped_release rel; hits = eng.query_q7_typed_nci(idxs, num_threads, timers); }
            py::list out;
            for (const auto& h : hits) {
                out.append(py::make_tuple(h.entry_idx, static_cast<int>(h.type), h.chain_a, h.chain_b,
                                          h.res_a, h.res_b, h.distance));
            }
            return out;
        }, py::arg("entry_indices"), py::arg("num_threads") = 16, py::arg("timers") = nullptr)
        .def("query_q9", [](const MolStoreEngine& eng, const std::vector<uint32_t>& idxs,
                            uint32_t min_inst, uint32_t max_inst, uint32_t max_res,
                            uint32_t min_ca, double ca_cut, double heavy_cut,
                            int num_threads, PhaseTimers* timers) {
            std::vector<Q9AssemblyContactRow> rows;
            {
                py::gil_scoped_release rel;
                rows = eng.query_q9_assembly_contacts(idxs, min_inst, max_inst, max_res,
                                                      min_ca, ca_cut, heavy_cut, num_threads, timers);
            }
            py::list out;
            for (const auto& r : rows) {
                out.append(py::make_tuple(r.pdb_id, r.num_instances, r.total_asm_res, r.ca_contact_count, r.qualified));
            }
            return out;
        }, py::arg("entry_indices"), py::arg("min_instances") = 2, py::arg("max_instances") = 351,
           py::arg("max_total_res") = 10000, py::arg("min_ca_contacts") = 3,
           py::arg("ca_cutoff") = 8.0, py::arg("heavy_cutoff") = 5.0,
           py::arg("num_threads") = 16, py::arg("timers") = nullptr)
        .def("query_q10", [](const MolStoreEngine& eng, const std::vector<uint32_t>& idxs,
                             double radius, uint32_t min_lig, int num_threads, PhaseTimers* timers) {
            std::vector<Q10SymPocketRow> rows;
            { py::gil_scoped_release rel; rows = eng.query_q10_sym_ligand_pockets(idxs, radius, min_lig, num_threads, timers); }
            py::list out;
            for (const auto& r : rows) {
                // 7-tuple matching molstore_engine.py:412 (pdb_id, lig_chain, lig_comp, atoms, res, surv, tot)
                out.append(py::make_tuple(r.pdb_id, r.ligand_chain, r.ligand_comp_id,
                                          r.sym_mate_pocket_atoms, r.sym_mate_pocket_residues,
                                          r.surviving_instances, r.total_instances));
            }
            return out;
        }, py::arg("entry_indices"), py::arg("radius") = 6.0, py::arg("min_ligand_heavy") = 5,
           py::arg("num_threads") = 16, py::arg("timers") = nullptr)
        // Dict + timers_dict convenience API
        .def("query_q1_eligibility", [](const MolStoreEngine& eng, double max_res, int32_t max_date_days) {
            PhaseTimers t{};
            std::vector<Q1Bucket> rows;
            { py::gil_scoped_release rel; rows = eng.query_q1_eligibility(max_res, max_date_days, &t); }
            py::list out;
            for (const auto& r : rows) {
                py::dict d;
                d["year"] = r.year;
                d["method_enum"] = r.method_enum;
                d["method"] = (r.method_enum == 1) ? "X-RAY" : "EM";
                d["entry_count"] = r.entry_count;
                out.append(std::move(d));
            }
            return py::make_tuple(std::move(out), timers_to_pydict(t));
        }, py::arg("max_resolution") = 3.5, py::arg("max_release_date_days") = 20088)
        .def("query_q2_modality", [](const MolStoreEngine& eng) {
            PhaseTimers t{};
            Q2ModalityCounts c;
            { py::gil_scoped_release rel; c = eng.query_q2_modality(&t); }
            static const char* kNames[8] = {"PL", "PP", "ABAG", "PEPP", "PDNA", "PRNA", "RNA_SM", "DNA_SM"};
            py::dict d;
            py::list arr;
            for (int b = 0; b < 8; ++b) { d[kNames[b]] = c.counts[b]; arr.append(c.counts[b]); }
            d["counts"] = std::move(arr);
            d["total_entries"] = c.total_entries;
            return py::make_tuple(std::move(d), timers_to_pydict(t));
        })
        .def("query_q3_seqres_gaps", [](const MolStoreEngine& eng, bool verify_bb, int num_threads) {
            PhaseTimers t{};
            std::vector<Q3ChainGapRow> rows;
            { py::gil_scoped_release rel; rows = eng.query_q3_seqres_gaps(verify_bb, num_threads, &t); }
            py::list out;
            for (const auto& r : rows) {
                py::dict d;
                d["pdb_id"] = r.pdb_id;
                d["label_asym_id"] = r.label_asym_id;
                d["seqres_len"] = r.seqres_len;
                d["resolved_bb_len"] = r.resolved_bb_len;
                d["modres_count"] = r.modres_count;
                d["missing_fraction"] = r.missing_fraction;
                out.append(std::move(d));
            }
            return py::make_tuple(std::move(out), timers_to_pydict(t));
        }, py::arg("verify_backbone") = false, py::arg("num_threads") = 1)
        .def("fetch_batch_q4", [](const MolStoreEngine& eng, const std::vector<std::string>& pdb_ids,
                                  bool backbone_only, int num_threads) {
            PhaseTimers t{};
            std::vector<Q4BatchRow> rows;
            { py::gil_scoped_release rel; rows = eng.fetch_batch_q4(pdb_ids, backbone_only, num_threads, &t); }
            py::list out;
            for (const auto& r : rows) {
                if (backbone_only) {
                    out.append(py::make_tuple(r.pdb_id, r.n_atoms,
                                              std::round(r.sum_x * 1e4) / 1e4,
                                              std::round(r.sum_y * 1e4) / 1e4,
                                              std::round(r.sum_z * 1e4) / 1e4));
                } else {
                    out.append(py::make_tuple(r.pdb_id, r.n_atoms,
                                              std::round(r.sum_x * 1e4) / 1e4,
                                              std::round(r.sum_y * 1e4) / 1e4,
                                              std::round(r.sum_z * 1e4) / 1e4,
                                              std::round(r.sum_b * 1e4) / 1e4));
                }
            }
            return py::make_tuple(std::move(out), timers_to_pydict(t));
        }, py::arg("pdb_ids"), py::arg("backbone_only") = false, py::arg("num_threads") = 16)
        .def("query_q6_ligand_pockets", [](const MolStoreEngine& eng, const std::vector<uint32_t>& idxs,
                                           double radius, uint32_t min_lig, int num_threads) {
            PhaseTimers t{};
            std::vector<Q6PocketHit> hits;
            { py::gil_scoped_release rel; hits = eng.query_q6_ligand_pockets(idxs, radius, min_lig, num_threads, &t); }
            py::list out;
            for (const auto& h : hits) {
                py::dict d;
                d["pdb_id"] = h.pdb_id;
                d["ligand_chain"] = h.ligand_chain;
                d["ligand_comp_id"] = h.ligand_comp_id;
                d["ligand_seq_id"] = h.ligand_seq_id;
                d["pocket_residue_count"] = h.pocket_residue_count;
                d["pocket_atom_count"] = h.pocket_atom_count;
                d["buried_ligand_atoms"] = h.buried_ligand_atoms;
                out.append(std::move(d));
            }
            return py::make_tuple(std::move(out), timers_to_pydict(t));
        }, py::arg("entry_indices"), py::arg("radius") = 6.0, py::arg("min_ligand_heavy") = 5,
           py::arg("num_threads") = 16)
        .def("query_q7_typed_nci", [](const MolStoreEngine& eng, const std::vector<uint32_t>& idxs, int num_threads) {
            PhaseTimers t{};
            std::vector<NCIHit> hits;
            { py::gil_scoped_release rel; hits = eng.query_q7_typed_nci(idxs, num_threads, &t); }
            static const char* kTypes[4] = {"salt_bridge", "hbond", "pi_pi", "disulfide"};
            const EntryDir* ed = eng.entries();
            py::list out;
            for (const auto& h : hits) {
                py::dict d;
                d["pdb_id"] = std::string(ed[h.entry_idx].pdb_id);
                d["type"] = kTypes[static_cast<int>(h.type) & 3];
                d["chain_a"] = h.chain_a;
                d["chain_b"] = h.chain_b;
                d["res_a"] = h.res_a;
                d["res_b"] = h.res_b;
                d["distance"] = h.distance;
                out.append(std::move(d));
            }
            return py::make_tuple(std::move(out), timers_to_pydict(t));
        }, py::arg("entry_indices"), py::arg("num_threads") = 16)
        .def("query_q8_sphere_crop", [](const MolStoreEngine& eng, uint32_t entry_idx, int32_t asm_local_idx,
                                        double cx, double cy, double cz, double radius) {
            PhaseTimers t{};
            Q8SphereResult res;
            { py::gil_scoped_release rel; res = eng.query_q8_sphere_crop(entry_idx, asm_local_idx, cx, cy, cz, radius, &t); }
            py::dict d;
            d["pdb_id"] = res.pdb_id;
            d["atoms_found"] = res.atoms_found;
            d["tiles_scanned"] = res.tiles_scanned;
            d["tiles_total"] = res.tiles_total;
            auto xa = vec_to_numpy(std::move(res.x));
            auto ya = vec_to_numpy(std::move(res.y));
            auto za = vec_to_numpy(std::move(res.z));
            d["x"] = xa; d["Cartn_x"] = xa;
            d["y"] = ya; d["Cartn_y"] = ya;
            d["z"] = za; d["Cartn_z"] = za;
            d["chain_idx"] = vec_to_numpy(std::move(res.chain_idx));
            d["auth_seq_id"] = vec_to_numpy(std::move(res.auth_seq_id));
            return py::make_tuple(std::move(d), timers_to_pydict(t));
        }, py::arg("entry_idx"), py::arg("asm_local_idx") = -1, py::arg("cx") = 0.0,
           py::arg("cy") = 0.0, py::arg("cz") = 0.0, py::arg("radius") = 25.0)
        .def("query_q9_assembly_contacts", [](const MolStoreEngine& eng, const std::vector<uint32_t>& idxs,
                                              uint32_t min_inst, uint32_t max_inst, uint32_t max_res,
                                              uint32_t min_ca, double ca_cut, double heavy_cut, int num_threads) {
            PhaseTimers t{};
            std::vector<Q9AssemblyContactRow> rows;
            {
                py::gil_scoped_release rel;
                rows = eng.query_q9_assembly_contacts(idxs, min_inst, max_inst, max_res,
                                                      min_ca, ca_cut, heavy_cut, num_threads, &t);
            }
            py::list out;
            for (const auto& r : rows) {
                py::dict d;
                d["pdb_id"] = r.pdb_id;
                d["num_instances"] = r.num_instances;
                d["total_asm_res"] = r.total_asm_res;
                d["ca_contact_count"] = r.ca_contact_count;
                d["qualified"] = r.qualified;
                out.append(std::move(d));
            }
            return py::make_tuple(std::move(out), timers_to_pydict(t));
        }, py::arg("entry_indices"), py::arg("min_instances") = 2, py::arg("max_instances") = 351,
           py::arg("max_total_res") = 10000, py::arg("min_ca_contacts") = 3,
           py::arg("ca_cutoff") = 8.0, py::arg("heavy_cutoff") = 5.0, py::arg("num_threads") = 16)
        .def("query_q10_sym_ligand_pockets", [](const MolStoreEngine& eng, const std::vector<uint32_t>& idxs,
                                                double radius, uint32_t min_lig, int num_threads) {
            PhaseTimers t{};
            std::vector<Q10SymPocketRow> rows;
            { py::gil_scoped_release rel; rows = eng.query_q10_sym_ligand_pockets(idxs, radius, min_lig, num_threads, &t); }
            py::list out;
            for (const auto& r : rows) {
                py::dict d;
                d["pdb_id"] = r.pdb_id;
                d["ligand_chain"] = r.ligand_chain;
                d["ligand_comp_id"] = r.ligand_comp_id;
                d["sym_mate_pocket_atoms"] = r.sym_mate_pocket_atoms;
                d["sym_mate_pocket_residues"] = r.sym_mate_pocket_residues;
                d["surviving_instances"] = r.surviving_instances;
                d["total_instances"] = r.total_instances;
                out.append(std::move(d));
            }
            return py::make_tuple(std::move(out), timers_to_pydict(t));
        }, py::arg("entry_indices"), py::arg("radius") = 6.0, py::arg("min_ligand_heavy") = 5,
           py::arg("num_threads") = 16)
        .def("filter_entries_q11", [](const MolStoreEngine& eng, double max_res, const std::string& method, const std::string& modality) {
            return eng.filter_entries_q11(max_res, method, modality);
        }, py::arg("max_resolution") = 2.5, py::arg("method") = "X-RAY", py::arg("modality") = "ABAG")
        // ML1 / ML2 / ML3 Zero-Copy Tensor Packers
        .def("pack_ml1_backbone", [](const MolStoreEngine& eng, uint32_t entry_idx, int32_t asm_local_idx, PhaseTimers* timers) {
            ML1ComplexTensor t;
            { py::gil_scoped_release rel; eng.pack_ml1_backbone(entry_idx, asm_local_idx, t, timers); }
            py::dict d;
            d["pdb_id"] = t.pdb_id;
            d["num_residues"] = t.num_residues;
            d["coords"] = vec_to_numpy_shaped(std::move(t.coords_L43), {static_cast<py::ssize_t>(t.num_residues), 4, 3});
            d["mask"] = vec_to_numpy_shaped(std::move(t.mask_L4), {static_cast<py::ssize_t>(t.num_residues), 4});
            d["chain_ids"] = vec_to_numpy(std::move(t.chain_ids));
            d["aa_seq"] = vec_to_numpy(std::move(t.aa_seq));
            return d;
        }, py::arg("entry_idx"), py::arg("asm_local_idx") = 0, py::arg("timers") = nullptr)
        .def("pack_ml2_interface_crop", [](const MolStoreEngine& eng, uint32_t entry_idx, int32_t asm_local_idx,
                                           uint32_t max_len, double iface_cutoff, uint64_t seed, PhaseTimers* timers) {
            ML1ComplexTensor t;
            { py::gil_scoped_release rel; eng.pack_ml2_interface_crop(entry_idx, asm_local_idx, max_len, iface_cutoff, seed, t, timers); }
            py::dict d;
            d["pdb_id"] = t.pdb_id;
            d["num_residues"] = t.num_residues;
            d["coords"] = vec_to_numpy_shaped(std::move(t.coords_L43), {static_cast<py::ssize_t>(t.num_residues), 4, 3});
            d["mask"] = vec_to_numpy_shaped(std::move(t.mask_L4), {static_cast<py::ssize_t>(t.num_residues), 4});
            d["chain_ids"] = vec_to_numpy(std::move(t.chain_ids));
            d["aa_seq"] = vec_to_numpy(std::move(t.aa_seq));
            return d;
        }, py::arg("entry_idx"), py::arg("asm_local_idx") = 0, py::arg("max_len") = 512,
           py::arg("iface_cutoff") = 10.0, py::arg("seed") = 42, py::arg("timers") = nullptr)
        .def("pack_ml3_pocket", [](const MolStoreEngine& eng, uint32_t entry_idx,
                                   double pocket_cutoff, uint32_t min_lig, PhaseTimers* timers) {
            ML3PocketTensor t;
            { py::gil_scoped_release rel; eng.pack_ml3_pocket_all_atom(entry_idx, pocket_cutoff, min_lig, t, timers); }
            py::dict d;
            d["pdb_id"] = t.pdb_id;
            d["ligand_comp_id"] = t.ligand_comp_id;
            d["num_ligand_atoms"] = t.num_ligand_atoms;
            d["num_pocket_atoms"] = t.num_pocket_atoms;
            d["ligand_xyz"] = vec_to_numpy_shaped(std::move(t.ligand_xyz), {static_cast<py::ssize_t>(t.num_ligand_atoms), 3});
            d["ligand_elem"] = vec_to_numpy(std::move(t.ligand_elem));
            d["pocket_xyz"] = vec_to_numpy_shaped(std::move(t.pocket_xyz), {static_cast<py::ssize_t>(t.num_pocket_atoms), 3});
            d["pocket_elem"] = vec_to_numpy(std::move(t.pocket_elem));
            d["pocket_comp"] = vec_to_numpy(std::move(t.pocket_comp));
            return d;
        }, py::arg("entry_idx"), py::arg("pocket_cutoff") = 8.0, py::arg("min_ligand_heavy") = 5,
           py::arg("timers") = nullptr);

    // Direct Codec Microbenchmark on a MolStore DB + sample_pids (called by bench/ablations.py!)
    m.def("benchmark_codecs", [](const std::string& db_dir, const std::vector<std::string>& sample_pids, int iters) {
        MolStoreEngine eng;
        eng.open(db_dir);
        std::vector<double> ax, ay, az, sx, sy, sz;
        std::vector<uint32_t> parent_anc;
        {
            py::gil_scoped_release rel;
            for (const auto& pid : sample_pids) {
                int32_t eidx = eng.lookup_entry_idx(pid);
                if (eidx < 0) continue;
                DecodedAtoms da;
                eng.read_entry(static_cast<uint32_t>(eidx), COL_TIER0_COORDS | COL_TIER1_COORDS | COL_TIER2_COORDS, da, true, false);
                uint32_t base_a = static_cast<uint32_t>(ax.size());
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
        }
        std::vector<CodecBenchEntry> res;
        {
            py::gil_scoped_release rel;
            res = benchmark_coord_codecs(
                sx.data(), sy.data(), sz.data(), static_cast<uint32_t>(sx.size()),
                ax.data(), ay.data(), az.data(), parent_anc.data(), iters);
        }
        py::list out;
        for (const auto& r : res) {
            py::dict d;
            d["codec"] = r.codec_name;
            d["raw_bytes"] = r.raw_bytes;
            d["compressed_bytes"] = r.compressed_bytes;
            d["compression_ratio"] = r.compression_ratio;
            d["bytes_per_atom_xyz"] = r.bytes_per_atom;
            d["encode_gbps"] = r.encode_gb_s;
            d["decode_f64_gbps"] = r.decode_f64_gb_s;
            d["decode_f32_gbps"] = r.decode_f32_gb_s;
            d["max_abs_err"] = r.max_abs_error;
            d["ulp_mismatches"] = r.num_ulp_mismatches;
            d["gt_1e4_mismatches"] = r.num_gt_1e4_mismatches;
            d["bit_exact_lossless"] = (r.num_ulp_mismatches == 0);
            out.append(std::move(d));
        }
        return out;
    }, py::arg("db_dir"), py::arg("sample_pids"), py::arg("iters") = 5);

    m.def("benchmark_coord_codecs", [](py::array_t<double> x, py::array_t<double> y, py::array_t<double> z,
                                       py::object ax_obj, py::object ay_obj, py::object az_obj,
                                       py::object par_obj, int iters) {
        auto bx = x.request(), by = y.request(), bz = z.request();
        uint32_t n = static_cast<uint32_t>(bx.size);
        const double* axp = nullptr; const double* ayp = nullptr; const double* azp = nullptr;
        const uint32_t* parp = nullptr;
        py::array_t<double> ax_arr, ay_arr, az_arr;
        py::array_t<uint32_t> par_arr;
        if (!ax_obj.is_none() && !par_obj.is_none()) {
            ax_arr = ax_obj.cast<py::array_t<double>>();
            ay_arr = ay_obj.cast<py::array_t<double>>();
            az_arr = az_obj.cast<py::array_t<double>>();
            par_arr = par_obj.cast<py::array_t<uint32_t>>();
            axp = static_cast<const double*>(ax_arr.request().ptr);
            ayp = static_cast<const double*>(ay_arr.request().ptr);
            azp = static_cast<const double*>(az_arr.request().ptr);
            parp = static_cast<const uint32_t*>(par_arr.request().ptr);
        }
        std::vector<CodecBenchEntry> res;
        {
            py::gil_scoped_release rel;
            res = benchmark_coord_codecs(
                static_cast<const double*>(bx.ptr),
                static_cast<const double*>(by.ptr),
                static_cast<const double*>(bz.ptr),
                n, axp, ayp, azp, parp, iters);
        }
        return res;
    }, py::arg("x"), py::arg("y"), py::arg("z"),
       py::arg("ax") = py::none(), py::arg("ay") = py::none(), py::arg("az") = py::none(),
       py::arg("parent_anchor") = py::none(), py::arg("iters") = 10);
}
