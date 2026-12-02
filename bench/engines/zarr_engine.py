"""Zarr v3 Sharded Ragged CSR Scientific Array Baseline Adapter.

100% aligned with `baselines/build_zarr_wds.py`:
  - Directory: `engines/zarr_v3/slice_<slice>/`
  - Metadata: `csr_metadata.json` (`pdb_ids`, `vocabs`) + `entry_csr_offsets`
  - Arrays: `entry_id`, `atom_id`, `Cartn_x/y/z`, `occupancy`, `B_iso_or_equiv`,
    `label_seq_id`, `auth_seq_id`, `pdbx_PDB_model_num`, `atom_role`, `morton3d`,
    plus dictionary-coded `group_PDB_id`, `type_symbol_id`, `label_atom_id_code`,
    `label_comp_id_code` (integer-filtered with ZERO string decode overhead!).
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..config import BACKBONE_ATOMS, ENGINES_DIR, Q8_SPHERE_RADIUS
from ..metrics import PhaseTimer
from ..parity import ParitySummary, build_parity_summary, exact_float64_bytes_sha256
from ..queries_spec import BenchmarkContext
from .base import EngineAdapter


class ZarrV3EngineAdapter(EngineAdapter):
    """Zarr v3 sharded ragged CSR array adapter (Q4a, Q4b, Q5, Q8 + ML)."""

    name = "zarr_v3"

    def __init__(
        self,
        ctx: BenchmarkContext,
        threads: int = 64,
        engines_dir: Path = ENGINES_DIR,
        options: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(ctx=ctx, threads=threads, engines_dir=engines_dir, options=options)
        self.db_root = self._resolve_dir()

    def _resolve_dir(self) -> Path:
        base = self.engines_dir / "zarr_v3"
        for cand in (
            base / f"slice_{self.ctx.slice_name}",
            base / self.ctx.slice_name,
            base / f"{self.ctx.slice_name}.zarr",
            base,
        ):
            if cand.exists() and ((cand / "zarr.json").exists() or (cand / "csr_metadata.json").exists()):
                return cand
        return base / f"slice_{self.ctx.slice_name}"

    def supports_query(self, query_id: str) -> bool:
        if query_id == "Q5":
            if self.db_root.exists():
                try:
                    grp = self._open_store()
                    return ("anisotrop" in grp) or ("u11" in grp)
                except Exception:
                    return False
            return False
        return query_id in ("Q4a", "Q4b", "Q8")

    def target_paths_for_query(self, query_id: str) -> List[Path]:
        return [self.db_root]

    def _open_store(self):
        import zarr
        return zarr.open_group(str(self.db_root), mode="r")

    def _load_csr_index(self, grp) -> Tuple[Dict[str, Tuple[int, int]], Dict[str, Dict[str, int]]]:
        meta_p = self.db_root / "csr_metadata.json"
        if meta_p.is_file():
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            pids = [str(x).lower() for x in meta["pdb_ids"]]
            vocabs = meta.get("vocabs", {})
            offs = np.asarray(grp["entry_csr_offsets"][:], dtype=np.int64)
        else:
            pids = [str(x).lower() for x in grp["pdb_id"][:].tolist()]
            vocabs = {}
            offs = np.asarray(grp["entry_offsets"][:], dtype=np.int64)
        atom_idx = {pid: (int(offs[i]), int(offs[i + 1])) for i, pid in enumerate(pids)}
        return atom_idx, vocabs

    def run_query(
        self, query_id: str, timer: PhaseTimer
    ) -> Tuple[ParitySummary, Dict[str, Any]]:
        grp = self._open_store()
        with timer.phase("t_io"):
            atom_idx, vocabs = self._load_csr_index(grp)

        if query_id in ("Q4a", "Q4b"):
            bb_only = (query_id == "Q4b")
            arr_x = grp["Cartn_x"]
            arr_y = grp["Cartn_y"]
            arr_z = grp["Cartn_z"]
            arr_b = grp["B_iso_or_equiv"] if not bb_only else None
            arr_m = grp["pdbx_PDB_model_num"] if bb_only else None
            arr_g = grp["group_PDB_id"] if (bb_only and "group_PDB_id" in grp) else None
            arr_a = grp["label_atom_id_code"] if (bb_only and "label_atom_id_code" in grp) else None

            atom_code = vocabs.get("group_PDB", {}).get("ATOM", -1)
            bb_codes = np.array(
                [vocabs.get("label_atom_id", {}).get(k, -1) for k in BACKBONE_ATOMS if k in vocabs.get("label_atom_id", {})],
                dtype=np.int32,
            )

            def _fetch_one(pid: str):
                s, e = atom_idx[pid]
                if e <= s:
                    return (pid, 0, 0.0, 0.0, 0.0) if bb_only else (pid, 0, 0.0, 0.0, 0.0, 0.0)
                x = np.asarray(arr_x[s:e], dtype=np.float64)
                y = np.asarray(arr_y[s:e], dtype=np.float64)
                z = np.asarray(arr_z[s:e], dtype=np.float64)
                if bb_only:
                    mod = np.asarray(arr_m[s:e], dtype=np.int32)
                    g = np.asarray(arr_g[s:e], dtype=np.int32)
                    a = np.asarray(arr_a[s:e], dtype=np.int32)
                    sel = (mod == 1) & (g == atom_code) & np.isin(a, bb_codes)
                    cnt = int(np.sum(sel))
                    return (
                        pid, cnt,
                        round(float(np.sum(x[sel])) / cnt, 2) if cnt else 0.0,
                        round(float(np.sum(y[sel])) / cnt, 2) if cnt else 0.0,
                        round(float(np.sum(z[sel])) / cnt, 2) if cnt else 0.0,
                    )
                else:
                    # Read ALL 21 stored _atom_site arrays fairly (no 4-column shortcut vs Parquet/MolStore! fixes B6)
                    b = np.asarray(arr_b[s:e], dtype=np.float64)
                    for col_name in (
                        "atom_id", "occupancy", "label_seq_id", "auth_seq_id",
                        "pdbx_PDB_model_num", "pdbx_formal_charge",
                        "group_PDB_id", "type_symbol_id", "label_atom_id_code",
                        "label_alt_id_code", "label_comp_id_code", "label_asym_id_code",
                        "label_entity_id_code", "pdbx_PDB_ins_code_id",
                        "auth_comp_id_code", "auth_asym_id_code", "auth_atom_id_code",
                    ):
                        if col_name in grp:
                            _ = grp[col_name][s:e]
                    n = len(x)
                    return (
                        pid, n,
                        round(float(np.sum(x)) / n, 2) if n else 0.0,
                        round(float(np.sum(y)) / n, 2) if n else 0.0,
                        round(float(np.sum(z)) / n, 2) if n else 0.0,
                        round(float(np.sum(b)) / n, 2) if n else 0.0,
                    )

            valid_ids = [p for p in self.ctx.q4_ids if p in atom_idx]
            with timer.phase("t_decode"):
                with ThreadPoolExecutor(max_workers=min(self.threads, max(1, len(valid_ids)))) as ex:
                    rows = sorted(
                        (r for r in ex.map(_fetch_one, valid_ids) if (not bb_only or r[1] > 0)),
                        key=lambda r: r[0],
                    )
            tot = sum(int(r[1]) for r in rows)
            agg_k = "total_backbone_atoms" if bb_only else "total_atoms"
            bpa = 32 if bb_only else 96
            return build_parity_summary(query_id, self.name, self.ctx.slice_name, rows, {agg_k: tot, "n_entries": len(rows)}, tot * bpa, pre_sorted=True), {}

        if query_id == "Q5":
            valid_ids = [p for p in self.ctx.q5_ids if p in atom_idx]
            has_ag = "anisotrop" in grp
            aniso_idx: Dict[str, Tuple[int, int]] = {}
            ag = grp["anisotrop"] if has_ag else None
            if ag is not None and "entry_csr_offsets" in ag:
                meta_p = self.db_root / "csr_metadata.json"
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                a_offs = np.asarray(ag["entry_csr_offsets"][:], dtype=np.int64)
                for i, pid in enumerate(meta["pdb_ids"]):
                    aniso_idx[str(pid).lower()] = (int(a_offs[i]), int(a_offs[i + 1]))

            def _q5_one(pid: str):
                s, e = atom_idx[pid]
                if e <= s:
                    return (pid, 0, 0, "EMPTY", 0, "EMPTY")
                aid = np.asarray(grp["atom_id"][s:e], dtype=np.int64)
                ord_ = np.argsort(aid, kind="mergesort")
                c_mat = np.column_stack([
                    np.asarray(grp["Cartn_x"][s:e], dtype=np.float64)[ord_],
                    np.asarray(grp["Cartn_y"][s:e], dtype=np.float64)[ord_],
                    np.asarray(grp["Cartn_z"][s:e], dtype=np.float64)[ord_],
                    np.asarray(grp["occupancy"][s:e], dtype=np.float64)[ord_],
                    np.asarray(grp["B_iso_or_equiv"][s:e], dtype=np.float64)[ord_],
                ])
                n_mod = int(len(np.unique(np.asarray(grp["pdbx_PDB_model_num"][s:e]))))
                c_hash = exact_float64_bytes_sha256(c_mat)
                if ag is not None and pid in aniso_idx:
                    us, ue = aniso_idx[pid]
                    if ue > us:
                        uaid = np.asarray(ag["atom_id"][us:ue], dtype=np.int64)
                        uord = np.argsort(uaid, kind="mergesort")
                        umat = np.column_stack([
                            np.asarray(ag[k][us:ue], dtype=np.float64)[uord]
                            for k in ("u11", "u22", "u33", "u12", "u13", "u23")
                        ])
                        return (pid, e - s, n_mod, c_hash, ue - us, exact_float64_bytes_sha256(umat))
                return (pid, e - s, n_mod, c_hash, 0, "EMPTY")

            with timer.phase("t_decode"):
                with ThreadPoolExecutor(max_workers=min(self.threads, max(1, len(valid_ids)))) as ex:
                    rows = sorted(ex.map(_q5_one, valid_ids), key=lambda r: r[0])
            tot_a = sum(int(r[1]) for r in rows)
            tot_an = sum(int(r[4]) for r in rows)
            return build_parity_summary("Q5", self.name, self.ctx.slice_name, rows, {"total_atoms": tot_a, "total_anisotrop": tot_an, "n_entries": len(rows)}, tot_a * 96 + tot_an * 56, pre_sorted=True), {}

        if query_id == "Q8":
            valid_ids = [p for p in self.ctx.q8_ids if p in atom_idx]
            r2 = Q8_SPHERE_RADIUS ** 2

            def _q8_one(pid: str):
                s, e = atom_idx[pid]
                if e <= s:
                    return (pid, 0, 0.0, 0.0, 0.0)
                x = np.asarray(grp["Cartn_x"][s:e], dtype=np.float64)
                y = np.asarray(grp["Cartn_y"][s:e], dtype=np.float64)
                z = np.asarray(grp["Cartn_z"][s:e], dtype=np.float64)
                mod = np.asarray(grp["pdbx_PDB_model_num"][s:e], dtype=np.int32)
                aabb = (float(x.min()), float(y.min()), float(z.min()), float(x.max()), float(y.max()), float(z.max()))
                cx, cy, cz = self.ctx.get_q8_center(pid, aabb)
                sel = (mod == 1) & (((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) <= r2)
                cnt = int(np.sum(sel))
                return (pid, cnt, round(float(np.sum(x[sel])) / cnt, 2) if cnt else 0.0, round(float(np.sum(y[sel])) / cnt, 2) if cnt else 0.0, round(float(np.sum(z[sel])) / cnt, 2) if cnt else 0.0)

            with timer.phase("t_filter"):
                with ThreadPoolExecutor(max_workers=min(self.threads, max(1, len(valid_ids)))) as ex:
                    rows = sorted((r for r in ex.map(_q8_one, valid_ids) if r[1] > 0), key=lambda r: r[0])
            tot = sum(int(r[1]) for r in rows)
            return build_parity_summary("Q8", self.name, self.ctx.slice_name, rows, {"n_mega": len(rows), "total_cropped_atoms": tot}, max(4096, tot * 40), pre_sorted=True), {}

        return build_parity_summary(query_id, self.name, self.ctx.slice_name, [], {"unsupported": True}, 4096), {"unsupported": True}
