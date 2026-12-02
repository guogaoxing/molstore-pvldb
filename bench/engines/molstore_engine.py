"""MolStore (`MSTR` v1) C++20 Native Engine Adapter for PDBBench.

100% aligned 1:1 with `molstore/include/molstore/format.hpp` and `molstore/src/py_bindings.cpp`:
  - Module: `_molstore_cpp` (plus `molstore`/`pymolstore` wrappers)
  - Exact `AblationConfig` fields (`enable_virtual_sym`, `enable_stardelta_tiering`,
    `enable_two_tier_skew`, `enable_morton_and_se3_pushdown`, `enable_avx512`, `enable_orbit_pruning`)
  - Exact `PhaseTimers` passed into every native call (`t_*_ns * 1e-9`)
  - Exact `METHOD_ENUM_TO_STR` (`4=NEUTRON`, `5=ELECTRON_CRYST`)
  - Loads canonical 120-CCD exclusion list via `load_buffer_ccds_from_json`
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..cold_cache import ColdCacheController
from ..config import (
    ENGINES_DIR,
    MANIFESTS_DIR,
    Q1_MAX_RESOLUTION,
    Q6_MIN_LIGAND_HEAVY_ATOMS,
    Q6_POCKET_RADIUS,
    Q8_SPHERE_RADIUS,
    Q9_CA_CUTOFF,
    Q9_HEAVY_CUTOFF,
    Q9_MAX_INSTANCES_EXCL,
    Q9_MAX_TOTAL_RES,
    Q9_MIN_CA_PAIRS,
    Q9_MIN_INSTANCES,
    Q10_POCKET_RADIUS,
    Q11_MAX_RESOLUTION,
    Q11_METHOD,
    Q11_MODALITY,
    Q11_TOP_K,
    REMOTE_BASE,
)
from ..metrics import PhaseTimer
from ..parity import ParitySummary, build_parity_summary, exact_float64_bytes_sha256
from ..queries_spec import (
    MODALITY_ORDER,
    BenchmarkContext,
    compute_exact_q11_topk,
    compute_q11_interface_counts,
)
from .base import EngineAdapter

# Matches molstore/include/molstore/format.hpp:31-39 verbatim
METHOD_ENUM_TO_STR = {
    0: "OTHER",
    1: "X-RAY",
    2: "EM",
    3: "NMR",
    4: "NEUTRON",
    5: "ELECTRON_CRYST",
    6: "HYBRID",
}


class MolStoreEngineAdapter(EngineAdapter):
    """Native C++20 MolStore engine adapter with full ablation & PhaseTimers instrumentation."""

    name = "molstore"

    def __init__(
        self,
        ctx: BenchmarkContext,
        threads: int = 64,
        engines_dir: Path = ENGINES_DIR,
        options: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(ctx=ctx, threads=threads, engines_dir=engines_dir, options=options)
        if "ablation_name" in self.options:
            self.name = str(self.options["ablation_name"])
        self.db_root = self._resolve_dir()
        self.mod = None
        self.db = None
        self._id_by_idx: List[str] = []

    def _resolve_dir(self) -> Path:
        if "db_dir" in self.options:
            return Path(self.options["db_dir"])
        base = self.engines_dir / "molstore"
        variant = self.options.get("variant")
        cands = []
        if variant:
            cands.append(base / f"slice_{self.ctx.slice_name}_{variant}")
            cands.append(base / f"{self.ctx.slice_name}_{variant}")
            cands.append(base / str(variant) / f"slice_{self.ctx.slice_name}")
        cands.extend([
            base / f"slice_{self.ctx.slice_name}",
            base / self.ctx.slice_name,
            base,
        ])
        for c in cands:
            if (c / "catalog.mstr").is_file():
                return c
        return base / f"slice_{self.ctx.slice_name}"

    def _import_module(self):
        build_dirs = [
            REMOTE_BASE / "molstore_build",
            REMOTE_BASE / "molstore_build" / "build",
            REMOTE_BASE / "molstore_build" / "python",
            REMOTE_BASE / "env" / "molstore",
            self.engines_dir / "molstore",
        ]
        for bd in build_dirs:
            if bd.is_dir() and str(bd) not in sys.path:
                sys.path.insert(0, str(bd))
        for mname in ("_molstore_cpp", "molstore", "pymolstore", "_molstore"):
            try:
                return importlib.import_module(mname)
            except ImportError:
                continue
        raise ImportError(
            f"Could not import MolStore C++20 extension (tried _molstore_cpp/molstore/pymolstore; searched {build_dirs})"
        )

    def prepare(self) -> None:
        super().prepare()
        if self.mod is None:
            self.mod = self._import_module()
            # Load canonical 120-CCD buffer list into C++ module once
            buf_json = self.ctx.manifests_dir / "buffer_ccds.json"
            if not buf_json.is_file():
                buf_json = MANIFESTS_DIR / "buffer_ccds.json"
            if buf_json.is_file() and hasattr(self.mod, "load_buffer_ccds_from_json"):
                self.mod.load_buffer_ccds_from_json(str(buf_json))

        self._open_db()

        if not self._id_by_idx and hasattr(self.db, "all_pdb_ids"):
            self._id_by_idx = [str(p).lower() for p in self.db.all_pdb_ids()]

    def _open_db(self) -> None:
        if hasattr(self.mod, "MolStoreEngine"):
            self.db = self.mod.MolStoreEngine()
            self.db.open(str(self.db_root))
        elif hasattr(self.mod, "MolStore"):
            self.db = self.mod.MolStore(str(self.db_root))
        else:
            raise AttributeError("MolStore module exposes no MolStoreEngine/MolStore entrypoint")

        # Exact AblationConfig field names matching format.hpp:104-110 & py_bindings.cpp:163-170
        if hasattr(self.mod, "AblationConfig") and hasattr(self.db, "set_ablation"):
            cfg = self.mod.AblationConfig()
            cfg.enable_virtual_sym = bool(self.options.get("virtual_sym", True))
            cfg.enable_stardelta_tiering = bool(self.options.get("stardelta_tiering", True))
            cfg.enable_two_tier_skew = bool(self.options.get("two_tier_skew", True))
            cfg.enable_morton_and_se3_pushdown = bool(self.options.get("morton_aabb_pushdown", True))
            cfg.enable_orbit_pruning = bool(self.options.get("tk_inv_orbit_pushdown", True))
            cfg.enable_avx512 = bool(self.options.get("use_avx512", True))
            self.db.set_ablation(cfg)

    def close(self) -> None:
        if self.db is not None and hasattr(self.db, "close"):
            self.db.close()
        self.db = None

    def target_paths_for_query(self, query_id: str) -> List[Path]:
        if query_id == "Q11":
            return [self.db_root, self.ctx.q11_embeddings_path]
        return [self.db_root]

    def evict_cache(self, cold_controller: ColdCacheController, query_id: str) -> None:
        # Must unmap catalog.mstr (MAP_PRIVATE) & q11_embeddings mmap BEFORE posix_fadvise so Linux
        # actually drops their pages from the page cache (0.00% mincore, genuine cold Q1/Q2/Q11 I/O!).
        self.ctx.release_q11_mmap()
        if self.db is not None and hasattr(self.db, "advise_cold_cache"):
            self.db.advise_cold_cache()
        self.close()
        cold_controller.evict_files(self.target_paths_for_query(query_id), verify_mincore=True)

    def _new_native_timers(self):
        return self.mod.PhaseTimers() if (self.mod is not None and hasattr(self.mod, "PhaseTimers")) else None

    @staticmethod
    def _apply_native_timers(timer: PhaseTimer, pt: Any, extra: Dict[str, Any]) -> None:
        """Read nanosecond fields from C++ PhaseTimers (format.hpp:135-149) -> seconds."""
        if pt is None:
            return
        timer.set_from_dict({
            "t_io": float(getattr(pt, "t_io_ns", 0)) * 1e-9,
            "t_decode": float(getattr(pt, "t_decode_ns", 0)) * 1e-9,
            "t_filter": float(getattr(pt, "t_filter_ns", 0)) * 1e-9,
            "t_sym": float(getattr(pt, "t_sym_ns", 0)) * 1e-9,
            "t_pack": float(getattr(pt, "t_pack_ns", 0)) * 1e-9,
        })
        if getattr(pt, "tiles_total", 0) > 0:
            extra["tiles_total"] = int(pt.tiles_total)
            extra["tiles_pruned"] = int(pt.tiles_pruned)
        if getattr(pt, "sym_ops_total", 0) > 0:
            extra["sym_ops_total"] = int(pt.sym_ops_total)
            extra["sym_ops_pruned"] = int(pt.sym_ops_pruned)
        if getattr(pt, "orbits_total", 0) > 0:
            extra["orbits_total"] = int(pt.orbits_total)
            extra["orbits_unique"] = int(pt.orbits_unique)

    def _entry_indices_for_pdbs(self, pids: Sequence[str]) -> List[int]:
        out: List[int] = []
        for p in pids:
            idx = self.db.lookup_entry_idx(p.lower())
            if idx >= 0:
                out.append(int(idx))
        return out

    def run_query(
        self, query_id: str, timer: PhaseTimer
    ) -> Tuple[ParitySummary, Dict[str, Any]]:
        if self.db is None:
            if self.mod is None:
                self.prepare()
            else:
                with timer.phase("t_io"):
                    self._open_db()
        assert self.db is not None
        extra: Dict[str, Any] = {}
        pt = self._new_native_timers()

        if query_id == "Q1":
            raw = self.db.query_q1(Q1_MAX_RESOLUTION, 20088, pt)
            self._apply_native_timers(timer, pt, extra)
            rows = sorted((int(yr), str(m), int(cnt)) for yr, m, cnt in raw)
            return build_parity_summary("Q1", self.name, self.ctx.slice_name, rows, {"total_eligible": sum(x[2] for x in rows)}, len(self.ctx.pdb_ids) * 24, pre_sorted=True), extra

        if query_id == "Q2":
            mc = self.db.query_q2(pt)
            self._apply_native_timers(timer, pt, extra)
            rows = [(m, int(mc.get(m, 0))) for m, _ in MODALITY_ORDER]
            return build_parity_summary("Q2", self.name, self.ctx.slice_name, rows, {"counts": dict(rows)}, len(self.ctx.pdb_ids) * 64), extra

        if query_id == "Q3":
            raw = self.db.query_q3(True, self.threads, pt)
            self._apply_native_timers(timer, pt, extra)
            rows = sorted(
                (
                    str(r[0]).lower(), str(r[1]), int(r[2]), int(r[3]), int(r[4]),
                    round(max(0, int(r[2]) - int(r[3])) / max(1, int(r[2])), 4),
                )
                for r in raw
            )
            return build_parity_summary("Q3", self.name, self.ctx.slice_name, rows, {"n_chains": len(rows), "total_mse": sum(x[4] for x in rows)}, len(rows) * 48, pre_sorted=True), extra

        if query_id in ("Q4a", "Q4b"):
            bb_only = (query_id == "Q4b")
            if hasattr(self.db, "fetch_batch_q4"):
                # Native multi-threaded C++20 batch Q4a/Q4b fetch (zero Python per-entry loop overhead!)
                raw_rows, tdict = self.db.fetch_batch_q4(sorted(self.ctx.q4_ids), bb_only, self.threads)
                timer.set_from_dict({
                    "t_io": float(tdict.get("t_io", 0.0)),
                    "t_decode": float(tdict.get("t_decode", 0.0)),
                    "t_filter": float(tdict.get("t_filter", 0.0)),
                    "t_sym": float(tdict.get("t_sym", 0.0)),
                    "t_pack": float(tdict.get("t_pack", 0.0)),
                })
                if bb_only:
                    rows = sorted(
                        (
                            (str(r[0]), int(r[1]), round(float(r[2]) / int(r[1]), 2), round(float(r[3]) / int(r[1]), 2), round(float(r[4]) / int(r[1]), 2))
                            for r in raw_rows if int(r[1]) > 0
                        ),
                        key=lambda x: x[0],
                    )
                else:
                    rows = sorted(
                        (
                            (str(r[0]), int(r[1]), round(float(r[2]) / int(r[1]), 2), round(float(r[3]) / int(r[1]), 2), round(float(r[4]) / int(r[1]), 2), round(float(r[5]) / int(r[1]), 2))
                            for r in raw_rows if int(r[1]) > 0
                        ),
                        key=lambda x: x[0],
                    )
            else:
                rows = []
                for pid in sorted(self.ctx.q4_ids):
                    d = self.db.fetch_entry(
                        pid,
                        backbone_only=bb_only,
                        exact_f64=True,
                        restore_row_order=(not bb_only),
                        include_anisotrop=False,
                        timers=pt,
                    )
                    x = np.asarray(d["Cartn_x"], dtype=np.float64)
                    y = np.asarray(d["Cartn_y"], dtype=np.float64)
                    z = np.asarray(d["Cartn_z"], dtype=np.float64)
                    if bb_only:
                        mod = np.asarray(d["pdbx_PDB_model_num"], dtype=np.int32)
                        gpdb = d["group_PDB"]
                        an = d["label_atom_id"]
                        sel = (mod == 1) & np.fromiter(
                            (g == "ATOM" and a in ("N", "CA", "C", "O") for g, a in zip(gpdb, an)),
                            dtype=bool,
                            count=len(x),
                        )
                        cnt = int(np.sum(sel))
                        if cnt > 0:
                            rows.append((
                                pid, cnt,
                                round(float(x[sel].sum()) / cnt, 2),
                                round(float(y[sel].sum()) / cnt, 2),
                                round(float(z[sel].sum()) / cnt, 2),
                            ))
                    else:
                        b = np.asarray(d["B_iso_or_equiv"], dtype=np.float64)
                        cnt = len(x)
                        if cnt > 0:
                            rows.append((
                                pid, cnt,
                                round(float(x.sum()) / cnt, 2),
                                round(float(y.sum()) / cnt, 2),
                                round(float(z.sum()) / cnt, 2),
                                round(float(b.sum()) / cnt, 2),
                            ))
                self._apply_native_timers(timer, pt, extra)
            tot = sum(int(r[1]) for r in rows)
            agg_k = "total_backbone_atoms" if bb_only else "total_atoms"
            bpa = 32 if bb_only else 96
            return build_parity_summary(query_id, self.name, self.ctx.slice_name, rows, {agg_k: tot, "n_entries": len(rows)}, tot * bpa, pre_sorted=True), extra

        if query_id == "Q5":
            rows = []
            tot_a = 0
            tot_an = 0
            for pid in sorted(self.ctx.q5_ids):
                d = self.db.fetch_entry(
                    pid, backbone_only=False, exact_f64=True, restore_row_order=True,
                    include_anisotrop=True, timers=pt,
                )
                aid = np.asarray(d.get("id", d.get("atom_id", [])), dtype=np.int64)
                n = len(aid)
                tot_a += n
                if n > 0:
                    ord_ = np.argsort(aid, kind="mergesort")
                    c_mat = np.column_stack([
                        np.asarray(d["Cartn_x"], dtype=np.float64)[ord_],
                        np.asarray(d["Cartn_y"], dtype=np.float64)[ord_],
                        np.asarray(d["Cartn_z"], dtype=np.float64)[ord_],
                        np.asarray(d["occupancy"], dtype=np.float64)[ord_],
                        np.asarray(d["B_iso_or_equiv"], dtype=np.float64)[ord_],
                    ])
                    n_mod = int(len(np.unique(np.asarray(d["pdbx_PDB_model_num"]))))
                    c_hash = exact_float64_bytes_sha256(c_mat)
                else:
                    n_mod, c_hash = 0, "EMPTY"

                an = d.get("anisotrop")
                if an and len(an.get("id", [])) > 0:
                    uaid = np.asarray(an["id"], dtype=np.int64)
                    uord = np.argsort(uaid, kind="mergesort")
                    umat = np.column_stack([
                        np.asarray(an[k], dtype=np.float64)[uord]
                        for k in ("U[1][1]", "U[2][2]", "U[3][3]", "U[1][2]", "U[1][3]", "U[2][3]")
                    ])
                    a_cnt = len(uaid)
                    tot_an += a_cnt
                    a_hash = exact_float64_bytes_sha256(umat)
                else:
                    a_cnt, a_hash = 0, "EMPTY"
                rows.append((pid, n, n_mod, c_hash, a_cnt, a_hash))
            self._apply_native_timers(timer, pt, extra)
            return build_parity_summary("Q5", self.name, self.ctx.slice_name, rows, {"total_atoms": tot_a, "total_anisotrop": tot_an, "n_entries": len(rows)}, tot_a * 96 + tot_an * 56, pre_sorted=True), extra

        if query_id == "Q6":
            import pyarrow as pa
            etbl = pa.RecordBatchReader.from_stream(self.db.entries_arrow()).read_all()
            ed = etbl.to_pydict()
            pl_pids = [
                str(p).lower()
                for p, hp, hl in zip(ed["pdb_id"], ed["has_protein"], ed["has_ligand"])
                if hp and hl and str(p).lower() in self.ctx.pdb_id_set
            ]
            eids = self._entry_indices_for_pdbs(pl_pids)
            raw = self.db.query_q6(eids, Q6_POCKET_RADIUS, Q6_MIN_LIGAND_HEAVY_ATOMS, self.threads, pt)
            self._apply_native_timers(timer, pt, extra)
            # py_bindings returns (pdb_id, ligand_comp_id, ligand_chain, ligand_seq_id, pocket_res_cnt, pocket_atom_cnt, buried_lig_atoms)
            # Canonical Q6 parity tuple: (pdb_id, lig_asym_id, lig_comp_id, n_pocket_res, n_burial_heavy)
            agg_lig: Dict[Tuple[str, str, str], List[int]] = {}
            for r in raw:
                key = (str(r[0]).lower(), str(r[2]), str(r[1]))
                if key not in agg_lig:
                    agg_lig[key] = [int(r[4]), int(r[5])]
                else:
                    agg_lig[key][0] += int(r[4])
                    agg_lig[key][1] += int(r[5])
            rows = [(k[0], k[1], k[2], v[0], v[1]) for k, v in sorted(agg_lig.items())]
            tot_r = sum(x[3] for x in rows)
            tot_b = sum(x[4] for x in rows)
            return build_parity_summary("Q6", self.name, self.ctx.slice_name, rows, {"n_ligands": len(rows), "total_pocket_res": tot_r, "total_burial_atoms": tot_b}, max(4096, tot_b * 32), pre_sorted=True), extra

        if query_id == "Q7":
            eids = self._entry_indices_for_pdbs(self.ctx.pdb_ids)
            raw = self.db.query_q7(eids, self.threads, pt)
            self._apply_native_timers(timer, pt, extra)
            # py_bindings returns (entry_idx, nci_type_int [0=SB,1=HB,2=PI,3=DS], chain_a, chain_b, res_a, res_b, dist)
            counts_by_p: Dict[str, List[int]] = {}
            for r in raw:
                eidx = int(r[0])
                tcode = int(r[1])
                pid = self._id_by_idx[eidx] if (0 <= eidx < len(self._id_by_idx)) else str(eidx)
                arr = counts_by_p.setdefault(pid, [0, 0, 0, 0])
                if 0 <= tcode <= 3:
                    arr[tcode] += 1
            rows = [(p, v[0], v[1], v[2], v[3]) for p, v in sorted(counts_by_p.items()) if sum(v) > 0]
            agg = {"salt_bridge": sum(r[1] for r in rows), "hbond": sum(r[2] for r in rows), "pi_pi": sum(r[3] for r in rows), "disulfide": sum(r[4] for r in rows)}
            return build_parity_summary("Q7", self.name, self.ctx.slice_name, rows, agg, max(4096, sum(agg.values()) * 32), pre_sorted=True), extra

        if query_id == "Q8":
            rows = []
            tiles_scanned = 0
            tiles_total = 0
            for pid in sorted(self.ctx.q8_ids):
                if self.db.lookup_entry_idx(pid) < 0:
                    continue
                info = self.db.entry_info(pid)
                amin = info["aabb_min"]
                amax = info["aabb_max"]
                aabb = (float(amin[0]), float(amin[1]), float(amin[2]), float(amax[0]), float(amax[1]), float(amax[2]))
                cx, cy, cz = self.ctx.get_q8_center(pid, aabb)
                sr = self.db.query_assembly_sphere(pid, "asym", [cx, cy, cz], Q8_SPHERE_RADIUS, pt)
                x = np.asarray(sr["Cartn_x"], dtype=np.float64)
                y = np.asarray(sr["Cartn_y"], dtype=np.float64)
                z = np.asarray(sr["Cartn_z"], dtype=np.float64)
                tiles_scanned += int(sr["tiles_scanned"])
                tiles_total += int(sr["tiles_total"])
                cnt = len(x)
                if cnt > 0:
                    rows.append((
                        pid, cnt,
                        round(float(x.sum()) / cnt, 2),
                        round(float(y.sum()) / cnt, 2),
                        round(float(z.sum()) / cnt, 2),
                    ))
            self._apply_native_timers(timer, pt, extra)
            tot = sum(int(r[1]) for r in rows)
            extra["tiles_scanned"] = tiles_scanned
            extra["tiles_total"] = tiles_total
            extra["tile_pruning_ratio"] = round(1.0 - (tiles_scanned / max(1, tiles_total)), 4)
            return build_parity_summary("Q8", self.name, self.ctx.slice_name, rows, {"n_mega": len(rows), "total_cropped_atoms": tot}, max(4096, tot * 40), pre_sorted=True), extra

        if query_id == "Q9":
            eids = self._entry_indices_for_pdbs(self.ctx.pdb_ids)
            raw = self.db.query_q9(
                eids, Q9_MIN_INSTANCES, Q9_MAX_INSTANCES_EXCL - 1, Q9_MAX_TOTAL_RES,
                Q9_MIN_CA_PAIRS, Q9_CA_CUTOFF, Q9_HEAVY_CUTOFF, self.threads, pt,
            )
            self._apply_native_timers(timer, pt, extra)
            # py_bindings returns (pdb_id, num_instances, total_asm_res, ca_contact_count, qualified)
            rows = sorted((str(r[0]).lower(), int(bool(r[4])), int(r[1]), int(r[2])) for r in raw)
            return build_parity_summary("Q9", self.name, self.ctx.slice_name, rows, {"n_evaluated": len(rows), "n_qualified": sum(x[1] for x in rows)}, max(4096, len(rows) * 32), pre_sorted=True), extra

        if query_id == "Q10":
            eids = self._entry_indices_for_pdbs(self.ctx.pdb_ids)
            raw = self.db.query_q10(eids, Q10_POCKET_RADIUS, Q6_MIN_LIGAND_HEAVY_ATOMS, self.threads, pt)
            self._apply_native_timers(timer, pt, extra)
            rows = []
            surv = 0
            tot_inst = 0
            for r in raw:
                if len(r) == 7:
                    # Updated binding with ligand_chain: (pdb_id, lig_chain, lig_comp, atoms, res, surv, tot)
                    rows.append((str(r[0]).lower(), str(r[1]), str(r[2]), int(r[4]), int(r[3])))
                    surv += int(r[5])
                    tot_inst += int(r[6])
                else:
                    # Current 6-tuple binding: (pdb_id, lig_comp, atoms, res, surv, tot)
                    rows.append((str(r[0]).lower(), "", str(r[1]), int(r[3]), int(r[2])))
                    surv += int(r[4])
                    tot_inst += int(r[5])
            rows.sort()
            extra["surviving_instances"] = surv
            extra["total_instances"] = tot_inst
            extra["se3_instance_pruning_ratio"] = round(1.0 - (surv / max(1, tot_inst)), 4)
            tot_r = sum(x[3] for x in rows)
            tot_a = sum(x[4] for x in rows)
            return build_parity_summary("Q10", self.name, self.ctx.slice_name, rows, {"n_sym_ligands": len(rows), "total_sym_pocket_res": tot_r, "total_sym_pocket_atoms": tot_a}, max(4096, tot_a * 32), pre_sorted=True), extra

        if query_id == "Q11":
            import pyarrow as pa
            with timer.phase("t_filter"):
                etbl = pa.RecordBatchReader.from_stream(self.db.entries_arrow()).read_all()
                ed = etbl.to_pydict()
                canon_cands = []
                for eid, p, meth, res, mod_s in zip(
                    ed["entry_id"], ed["pdb_id"], ed["method"], ed["resolution"], ed["modality"]
                ):
                    if (
                        meth == Q11_METHOD
                        and res is not None and float(res) > 0.0 and float(res) <= Q11_MAX_RESOLUTION
                        and mod_s == Q11_MODALITY
                    ):
                        pl = str(p).lower()
                        canon_cands.append((self.ctx.entry_id_by_pdb.get(pl, int(eid)), pl))
                canon_cands.sort(key=lambda x: x[0])
                topk = compute_exact_q11_topk(canon_cands, self.ctx.q11_embeddings, self.ctx.q11_query_vec, top_k=Q11_TOP_K)

            rows = []
            for rank, (pid, sim) in enumerate(topk, start=1):
                with timer.phase("t_decode"):
                    d = self.db.fetch_entry(pid, backbone_only=False, exact_f64=True, restore_row_order=False, include_anisotrop=False, timers=pt)
                with timer.phase("t_pack"):
                    xyz = np.column_stack([
                        np.asarray(d["Cartn_x"], dtype=np.float64),
                        np.asarray(d["Cartn_y"], dtype=np.float64),
                        np.asarray(d["Cartn_z"], dtype=np.float64),
                    ])
                    n_ir, n_ia = compute_q11_interface_counts(
                        d["label_asym_id"], d["label_atom_id"],
                        np.asarray(d["label_seq_id"], dtype=np.int32),
                        np.asarray(d["auth_seq_id"], dtype=np.int32),
                        d["group_PDB"], np.asarray(d["pdbx_PDB_model_num"], dtype=np.int32), xyz,
                    )
                    rows.append((rank, pid, round(sim, 5), n_ir, n_ia))
            tot_ia = sum(x[4] for x in rows)
            extra["recall_at_50"] = 1.0
            return build_parity_summary("Q11", self.name, self.ctx.slice_name, rows, {"top_k": len(rows), "total_iface_atoms": tot_ia, "recall_at_50": 1.0}, max(4096, len(canon_cands) * 1024 + tot_ia * 48), pre_sorted=True), extra

        raise ValueError(f"Unknown query_id: {query_id}")
