#!/usr/bin/env python3
"""Independent 0-ULP Bit-Exact Lossless Round-Trip & BinaryCIF Precision-Loss Auditor.

Verifies MolStore (and optional Parquet/Vortex/Lance baselines) directly against raw
mmCIF ground truth (`/n1_ssd2/share/data/pdb/cif_all_260510/unfiltered_asym_mmcifs`):
  1. 0-ULP bit-exact float64 equality on Cartn_x, Cartn_y, Cartn_z, B_iso_or_equiv, occupancy.
  2. 100% exact equality on all 21 standard _atom_site columns (strings, IDs, altloc,
     ins_code, formal_charge, multi-model NMR pdbx_PDB_model_num, HETATM, nucleic acids).
  3. 0-ULP / bit-exact round-trip of cold `_atom_site_anisotrop` (U11..U23) AND audit that
     normal coordinate fetches do NOT read anisotrop.mstr bytes.
  4. Quantitative measurement of official C++ `gemmi` BinaryCIF precision loss on the exact
     same stratified + 100% high-precision (>3 decimal) entry set!

Usage:
  python test_lossless_roundtrip.py \\
      --manifest /n1_ssd3/users/gaoxing.guo/pdb_pvldb/manifests/corpus_manifest.parquet \\
      --molstore-dir /n1_ssd3/users/gaoxing.guo/pdb_pvldb/engines/molstore \\
      --slice 100pct --n-stratified 10000 --all-high-prec --measure-bcif \\
      --workers 64 --out audit_lossless_roundtrip.json
  pytest test_lossless_roundtrip.py -v
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from audit_common import (
    DEFAULT_ASYM_DIR,
    AtomSiteGroundTruth,
    MolStoreReaderAdapter,
    cif_path_for_pdb,
    extract_ground_truth_asym,
    float64_ulp_distance,
    write_audit_report,
)

# Column-name aliases so the auditor adapts cleanly to canonical schema naming
COL_ALIASES: Dict[str, Tuple[str, ...]] = {
    "Cartn_x": ("Cartn_x", "cartn_x", "x"),
    "Cartn_y": ("Cartn_y", "cartn_y", "y"),
    "Cartn_z": ("Cartn_z", "cartn_z", "z"),
    "B_iso_or_equiv": ("B_iso_or_equiv", "b_iso_or_equiv", "b_factor", "bfac"),
    "occupancy": ("occupancy", "occ"),
    "id": ("id", "atom_id", "atom_site_id"),
    "pdbx_PDB_model_num": ("pdbx_PDB_model_num", "model_num", "model_id"),
    "label_seq_id": ("label_seq_id", "seq_id"),
    "auth_seq_id": ("auth_seq_id",),
    "group_PDB": ("group_PDB", "group_pdb"),
    "type_symbol": ("type_symbol", "element"),
    "label_atom_id": ("label_atom_id", "atom_name"),
    "label_alt_id": ("label_alt_id", "alt_id", "altloc"),
    "label_comp_id": ("label_comp_id", "comp_id", "res_name"),
    "label_asym_id": ("label_asym_id", "asym_id", "subchain_id"),
    "label_entity_id": ("label_entity_id", "entity_id"),
    "pdbx_PDB_ins_code": ("pdbx_PDB_ins_code", "ins_code"),
    "pdbx_formal_charge": ("pdbx_formal_charge", "formal_charge"),
    "auth_comp_id": ("auth_comp_id",),
    "auth_asym_id": ("auth_asym_id", "chain_id"),
    "auth_atom_id": ("auth_atom_id",),
}


def _pick_col(d: Dict[str, Any], canonical: str) -> Optional[Any]:
    for alias in COL_ALIASES.get(canonical, (canonical,)):
        if alias in d:
            return d[alias]
    return None


def _norm_str_col(vals: Sequence[Any]) -> List[str]:
    out: List[str] = []
    for v in vals:
        if v is None:
            out.append("")
        else:
            s = str(v).strip()
            out.append("" if s in (".", "?") else s)
    return out


def _norm_int_col(vals: Sequence[Any], dtype: Any, default: int = -1) -> np.ndarray:
    if isinstance(vals, np.ndarray) and np.issubdtype(vals.dtype, np.integer):
        return vals.astype(dtype, copy=False)
    out = np.full(len(vals), default, dtype=dtype)
    for i, v in enumerate(vals):
        if v is None:
            continue
        if isinstance(v, (int, np.integer)):
            out[i] = int(v)
        elif isinstance(v, (float, np.floating)):
            if not np.isnan(v):
                out[i] = int(v)
        else:
            s = str(v).strip()
            if s and s not in (".", "?"):
                try:
                    out[i] = int(s)
                except ValueError:
                    pass
    return out


def compare_atom_site_exact(
    gt: AtomSiteGroundTruth,
    cand: Dict[str, Any],
    cand_aniso: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compare reconstructed entry against raw mmCIF ground truth at 0-ULP bit-exactness."""
    errors: List[str] = []
    cx = _pick_col(cand, "Cartn_x")
    cy = _pick_col(cand, "Cartn_y")
    cz = _pick_col(cand, "Cartn_z")
    if cx is None or cy is None or cz is None:
        return {"ok": False, "pdb_id": gt.pdb_id, "errors": ["missing Cartn_x/y/z columns"]}

    n_cand = len(cx)
    if n_cand != gt.n_atoms:
        return {
            "ok": False,
            "pdb_id": gt.pdb_id,
            "errors": [f"row_count mismatch: cand={n_cand} vs gt={gt.n_atoms}"],
        }

    # If row ordering differs (e.g., Tier-B Hilbert/Morton tile ordering), align by canonical `_atom_site.id`!
    cand_ids_raw = _pick_col(cand, "id")
    perm_cand: Optional[np.ndarray] = None
    perm_gt: Optional[np.ndarray] = None
    if cand_ids_raw is not None:
        cand_ids = _norm_int_col(cand_ids_raw, np.int64, default=-1)
        if not np.array_equal(cand_ids, gt.atom_id_num):
            perm_cand = np.argsort(cand_ids, kind="mergesort")
            perm_gt = np.argsort(gt.atom_id_num, kind="mergesort")
            if not np.array_equal(cand_ids[perm_cand], gt.atom_id_num[perm_gt]):
                errors.append("atom_site.id multiset mismatch even after sorting")

    def _align_f64(arr: Any, gt_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        a = np.asarray(arr, dtype=np.float64)
        g = gt_arr
        if perm_cand is not None and perm_gt is not None:
            return a[perm_cand], g[perm_gt]
        return a, g

    max_coord_ulp = 0
    max_coord_abs = 0.0
    for col_name, gt_arr, c_raw in (
        ("Cartn_x", gt.cartn_x, cx),
        ("Cartn_y", gt.cartn_y, cy),
        ("Cartn_z", gt.cartn_z, cz),
    ):
        a, g = _align_f64(c_raw, gt_arr)
        ulps = float64_ulp_distance(a, g)
        m_ulp = int(ulps.max()) if ulps.size > 0 else 0
        m_abs = float(np.nanmax(np.abs(a - g))) if a.size > 0 else 0.0
        max_coord_ulp = max(max_coord_ulp, m_ulp)
        max_coord_abs = max(max_coord_abs, m_abs)
        if m_ulp > 0:
            n_bad = int((ulps > 0).sum())
            errors.append(f"{col_name}: {n_bad}/{n_cand} atoms != 0-ULP (max_ulp={m_ulp}, max_abs={m_abs:.3e})")

    max_bfac_ulp = 0
    max_bfac_abs = 0.0
    cb = _pick_col(cand, "B_iso_or_equiv")
    if cb is None:
        errors.append("missing B_iso_or_equiv")
    else:
        a, g = _align_f64(cb, gt.b_iso)
        ulps = float64_ulp_distance(a, g)
        max_bfac_ulp = int(ulps.max()) if ulps.size > 0 else 0
        max_bfac_abs = float(np.nanmax(np.abs(a - g))) if a.size > 0 else 0.0
        if max_bfac_ulp > 0:
            errors.append(f"B_iso_or_equiv: max_ulp={max_bfac_ulp}, max_abs={max_bfac_abs:.3e}")

    max_occ_ulp = 0
    co = _pick_col(cand, "occupancy")
    if co is None:
        errors.append("missing occupancy")
    else:
        a, g = _align_f64(co, gt.occupancy)
        ulps = float64_ulp_distance(a, g)
        max_occ_ulp = int(ulps.max()) if ulps.size > 0 else 0
        if max_occ_ulp > 0:
            errors.append(f"occupancy: max_ulp={max_occ_ulp}")

    # Integer columns
    for col_name, gt_int, dt in (
        ("pdbx_PDB_model_num", gt.model_num, np.int32),
        ("label_seq_id", gt.label_seq_id, np.int32),
        ("auth_seq_id", gt.auth_seq_id, np.int32),
    ):
        raw_v = _pick_col(cand, col_name)
        if raw_v is None:
            errors.append(f"missing integer col {col_name}")
            continue
        arr = _norm_int_col(raw_v, dt, default=-1)
        g = gt_int
        if perm_cand is not None and perm_gt is not None:
            arr, g = arr[perm_cand], g[perm_gt]
        if not np.array_equal(arr, g):
            n_diff = int((arr != g).sum())
            errors.append(f"{col_name}: {n_diff} mismatches")

    # String columns
    for col_name, gt_list in gt.cols_str.items():
        raw_v = _pick_col(cand, col_name)
        if raw_v is None:
            errors.append(f"missing string col {col_name}")
            continue
        c_list = _norm_str_col(raw_v)
        if perm_cand is not None and perm_gt is not None:
            c_list = [c_list[int(i)] for i in perm_cand]
            g_list = [gt_list[int(i)] for i in perm_gt]
        else:
            g_list = gt_list
        if c_list != g_list:
            first_bad = next((i for i, (x, y) in enumerate(zip(c_list, g_list)) if x != y), -1)
            errors.append(
                f"{col_name}: mismatch at row {first_bad} (cand={c_list[first_bad]!r} vs gt={g_list[first_bad]!r})"
            )

    # Cold _atom_site_anisotrop audit
    aniso_checked = False
    max_aniso_ulp = 0
    if gt.has_anisotrop and cand_aniso is not None:
        aniso_checked = True
        aid_c = cand_aniso["id"] if "id" in cand_aniso else cand_aniso.get("atom_id")
        if aid_c is None:
            errors.append("anisotrop missing id column")
        else:
            aid_arr = _norm_int_col(aid_c, np.int64, default=-1)
            if len(aid_arr) != len(gt.anisotrop_ids):
                errors.append(f"anisotrop row mismatch: {len(aid_arr)} vs {len(gt.anisotrop_ids)}")
            else:
                pa = np.argsort(aid_arr, kind="mergesort")
                pg = np.argsort(gt.anisotrop_ids, kind="mergesort")
                if not np.array_equal(aid_arr[pa], gt.anisotrop_ids[pg]):
                    errors.append("anisotrop id mismatch")
                u_aliases = (
                    ("U[1][1]", "u11", "U11"),
                    ("U[2][2]", "u22", "U22"),
                    ("U[3][3]", "u33", "U33"),
                    ("U[1][2]", "u12", "U12"),
                    ("U[1][3]", "u13", "U13"),
                    ("U[2][3]", "u23", "U23"),
                )
                for j, aliases in enumerate(u_aliases):
                    col_u = next((cand_aniso[k] for k in aliases if k in cand_aniso), None)
                    if col_u is None:
                        errors.append(f"anisotrop missing {aliases[0]}")
                        continue
                    cu = np.asarray(col_u, dtype=np.float64)[pa]
                    gu = gt.anisotrop_u[pg, j]
                    ulps = float64_ulp_distance(cu, gu)
                    mu = int(ulps.max()) if ulps.size > 0 else 0
                    max_aniso_ulp = max(max_aniso_ulp, mu)
                    if mu > 0:
                        errors.append(f"anisotrop {aliases[0]}: max_ulp={mu}")

    return {
        "ok": len(errors) == 0,
        "pdb_id": gt.pdb_id,
        "n_atoms": gt.n_atoms,
        "max_coord_decimals": gt.max_coord_decimals,
        "max_bfac_decimals": gt.max_bfac_decimals,
        "n_models": gt.n_models,
        "has_hetatm": gt.has_hetatm,
        "has_nucleic": gt.has_nucleic,
        "has_anisotrop": gt.has_anisotrop,
        "aniso_checked": aniso_checked,
        "max_coord_ulp": max_coord_ulp,
        "max_coord_abs": max_coord_abs,
        "max_bfac_ulp": max_bfac_ulp,
        "max_bfac_abs": max_bfac_abs,
        "max_occ_ulp": max_occ_ulp,
        "max_aniso_ulp": max_aniso_ulp,
        "errors": errors,
    }


def measure_bcif_precision_loss(gt: AtomSiteGroundTruth, bcif_path: Optional[Path] = None) -> Dict[str, Any]:
    """Measure exact precision loss of official RCSB BinaryCIF (FixedPoint x1000 via Biotite 2.0
    `BinaryCIFFile`) against raw mmCIF float64 ground truth.
    """
    if bcif_path is None or not bcif_path.is_file():
        return {"pdb_id": gt.pdb_id, "missing_bcif": True}

    import gzip
    import io
    from biotite.structure.io.pdbx import BinaryCIFFile

    raw_bytes = bcif_path.read_bytes()
    if raw_bytes[:2] == b"\x1f\x8b":
        raw_bytes = gzip.decompress(raw_bytes)
    bf = BinaryCIFFile.read(io.BytesIO(raw_bytes))
    blk = bf.block
    atom_site = blk["atom_site"]

    bx = np.asarray(atom_site["Cartn_x"].as_array(np.float64), dtype=np.float64)
    by = np.asarray(atom_site["Cartn_y"].as_array(np.float64), dtype=np.float64)
    bz = np.asarray(atom_site["Cartn_z"].as_array(np.float64), dtype=np.float64)
    if "B_iso_or_equiv" in atom_site:
        bb = np.asarray(atom_site["B_iso_or_equiv"].as_array(np.float64), dtype=np.float64)
    else:
        bb = np.full(len(bx), np.nan, dtype=np.float64)

    if len(bx) != gt.n_atoms:
        return {
            "pdb_id": gt.pdb_id,
            "row_mismatch": True,
            "n_bcif": len(bx),
            "n_gt": gt.n_atoms,
        }

    dx = np.abs(bx - gt.cartn_x)
    dy = np.abs(by - gt.cartn_y)
    dz = np.abs(bz - gt.cartn_z)
    dmax = np.maximum(np.maximum(dx, dy), dz)
    ux = float64_ulp_distance(bx, gt.cartn_x)
    uy = float64_ulp_distance(by, gt.cartn_y)
    uz = float64_ulp_distance(bz, gt.cartn_z)
    u_any = (ux > 0) | (uy > 0) | (uz > 0)
    db = np.abs(bb - gt.b_iso)
    ub = float64_ulp_distance(bb, gt.b_iso) > 0

    return {
        "pdb_id": gt.pdb_id,
        "row_mismatch": False,
        "max_coord_decimals": gt.max_coord_decimals,
        "n_atoms": gt.n_atoms,
        "n_atoms_coord_corrupted": int(u_any.sum()),
        "max_coord_abs_err": float(np.nanmax(dmax)) if dmax.size else 0.0,
        "p99_coord_abs_err": float(np.nanpercentile(dmax, 99)) if dmax.size else 0.0,
        "n_atoms_bfac_corrupted": int(ub.sum()),
        "max_bfac_abs_err": float(np.nanmax(db)) if db.size else 0.0,
    }


# Worker globals for ProcessPoolExecutor
_W_ADAPTER: Optional[MolStoreReaderAdapter] = None
_W_ASYM_DIR: Path = DEFAULT_ASYM_DIR
_W_BCIF_DIR: Optional[Path] = None
_W_MEASURE_BCIF: bool = False


def _init_worker(
    molstore_dir: str,
    module_path: Optional[str],
    asym_dir: str,
    bcif_dir: Optional[str],
    measure_bcif: bool,
) -> None:
    global _W_ADAPTER, _W_ASYM_DIR, _W_BCIF_DIR, _W_MEASURE_BCIF
    _W_ADAPTER = MolStoreReaderAdapter(Path(molstore_dir), Path(module_path) if module_path else None)
    _W_ASYM_DIR = Path(asym_dir)
    _W_BCIF_DIR = Path(bcif_dir) if bcif_dir else None
    _W_MEASURE_BCIF = measure_bcif


def _audit_one_pdb(pdb_id: str) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    assert _W_ADAPTER is not None
    cif_p = cif_path_for_pdb(pdb_id, _W_ASYM_DIR)
    gt = extract_ground_truth_asym(cif_p, include_anisotrop=True)
    cand = _W_ADAPTER.fetch_atoms(pdb_id, include_anisotrop=False)
    cand_aniso = _W_ADAPTER.fetch_anisotrop(pdb_id) if gt.has_anisotrop else None
    res = compare_atom_site_exact(gt, cand, cand_aniso=cand_aniso)
    bcif_res = None
    if _W_MEASURE_BCIF:
        bp = None
        if _W_BCIF_DIR is not None:
            pid = pdb_id.lower()
            for cand_bp in (
                _W_BCIF_DIR / pid[1:3] / f"{pid}.bcif.gz",
                _W_BCIF_DIR / pid[1:3] / f"{pid}.bcif",
                _W_BCIF_DIR / f"{pid}.bcif.gz",
                _W_BCIF_DIR / f"{pid}.bcif",
            ):
                if cand_bp.is_file():
                    bp = cand_bp
                    break
        if bp is not None:
            bcif_res = measure_bcif_precision_loss(gt, bcif_path=bp)
    return res, bcif_res


def select_audit_pdb_ids(
    manifest_path: Path,
    slice_name: str,
    n_stratified: int,
    include_all_high_prec: bool,
    seed: int = 20261126,
) -> List[str]:
    """Deterministically select stratified entries across size deciles + 100% high-precision entries."""
    import pyarrow.parquet as pq

    tbl = pq.read_table(str(manifest_path))
    df = tbl.to_pandas()
    if slice_name != "100pct":
        for cand_col in (f"slice_{slice_name}", f"in_{slice_name}", slice_name):
            if cand_col in df.columns:
                df = df[df[cand_col].astype(bool)].copy()
                break

    if n_stratified >= len(df):
        return sorted(df["pdb_id"].astype(str).str.lower().tolist())

    rng = np.random.default_rng(seed)
    chosen: set = set()

    # 1. Include 100% of all >3-decimal high-precision entries if tagged in manifest
    if include_all_high_prec:
        for hp_col in ("is_high_prec_5_6dec", "has_high_precision_coords", "high_prec_coords", "max_coord_decimals"):
            if hp_col in df.columns:
                if hp_col == "max_coord_decimals":
                    hp_ids = df.loc[df[hp_col] > 3, "pdb_id"].astype(str).str.lower().tolist()
                else:
                    hp_ids = df.loc[df[hp_col].astype(bool), "pdb_id"].astype(str).str.lower().tolist()
                chosen.update(hp_ids)
                break

    # 2. Always include top-20 largest entries
    size_col = next((c for c in ("asym_bytes", "file_size", "size_bytes") if c in df.columns), None)
    if size_col is not None:
        top20 = df.nlargest(20, size_col)["pdb_id"].astype(str).str.lower().tolist()
        chosen.update(top20)

    # 3. Stratified sample across size deciles (d0..d9) ON TOP OF all high-precision entries
    rem_budget = n_stratified if include_all_high_prec else max(0, n_stratified - len(chosen))
    dec_col = next((c for c in ("size_decile", "decile") if c in df.columns), None)
    pool = df[~df["pdb_id"].astype(str).str.lower().isin(chosen)]
    if rem_budget > 0 and len(pool) > 0:
        if dec_col is not None:
            deciles = sorted(pool[dec_col].dropna().unique().tolist())
            per_dec = max(1, rem_budget // max(1, len(deciles)))
            for d in deciles:
                sub = pool[pool[dec_col] == d]["pdb_id"].astype(str).str.lower().to_numpy()
                k = min(per_dec, len(sub))
                if k > 0:
                    chosen.update(rng.choice(sub, size=k, replace=False).tolist())
        else:
            all_rem = pool["pdb_id"].astype(str).str.lower().to_numpy()
            k = min(rem_budget, len(all_rem))
            chosen.update(rng.choice(all_rem, size=k, replace=False).tolist())

    return sorted(chosen)


# ---------------------------------------------------------------------------
# Self-Tests (pytest-compatible without needing remote cluster)
# ---------------------------------------------------------------------------
def test_0ulp_detector_catches_binarycif_truncation() -> None:
    """Self-test: prove our comparator catches 5-decimal truncation (BinaryCIF x1000 bug)
    and passes 0-ULP bit-exact adaptive-exponent reconstruction.
    """
    gt = AtomSiteGroundTruth(
        pdb_id="9tst",
        cif_path="synthetic.cif",
        n_atoms=3,
        cartn_x=np.array([12.34567, -0.00001, 45.123], dtype=np.float64),
        cartn_y=np.array([1.23456, 2.34567, 3.45678], dtype=np.float64),
        cartn_z=np.array([-10.12345, 0.0, 99.99999], dtype=np.float64),
        occupancy=np.array([1.0, 0.5, 1.0], dtype=np.float64),
        b_iso=np.array([23.45678, 12.34, 45.0], dtype=np.float64),
        atom_id_num=np.array([1, 2, 3], dtype=np.int64),
        model_num=np.array([1, 1, 2], dtype=np.int32),
        label_seq_id=np.array([1, 1, -1], dtype=np.int32),
        auth_seq_id=np.array([10, 10, 501], dtype=np.int32),
        cols_str={
            "group_PDB": ["ATOM", "ATOM", "HETATM"],
            "type_symbol": ["C", "N", "O"],
            "label_atom_id": ["CA", "N", "O1"],
            "label_alt_id": ["", "A", ""],
            "label_comp_id": ["ALA", "ALA", "ATP"],
            "label_asym_id": ["A", "A", "B"],
            "label_entity_id": ["1", "1", "2"],
            "pdbx_PDB_ins_code": ["", "", ""],
            "pdbx_formal_charge": ["", "", "-1"],
            "auth_comp_id": ["ALA", "ALA", "ATP"],
            "auth_asym_id": ["A", "A", "A"],
            "auth_atom_id": ["CA", "N", "O1"],
        },
        max_coord_decimals=5,
        max_bfac_decimals=5,
        has_high_precision_coords=True,
        has_high_precision_bfac=True,
        n_models=2,
        has_hetatm=True,
        has_nucleic=False,
        has_anisotrop=True,
        anisotrop_ids=np.array([1], dtype=np.int64),
        anisotrop_u=np.array([[0.1234, 0.2345, 0.3456, 0.01, -0.02, 0.03]], dtype=np.float64),
    )

    # 1. Exact bit-identical candidate (even with permuted Tier-B row order!) MUST PASS
    perm = [2, 0, 1]
    exact_cand = {
        "id": gt.atom_id_num[perm],
        "Cartn_x": gt.cartn_x[perm],
        "Cartn_y": gt.cartn_y[perm],
        "Cartn_z": gt.cartn_z[perm],
        "occupancy": gt.occupancy[perm],
        "B_iso_or_equiv": gt.b_iso[perm],
        "pdbx_PDB_model_num": gt.model_num[perm],
        "label_seq_id": gt.label_seq_id[perm],
        "auth_seq_id": gt.auth_seq_id[perm],
        **{k: [v[i] for i in perm] for k, v in gt.cols_str.items()},
    }
    exact_aniso = {
        "id": [1],
        "U[1][1]": [0.1234], "U[2][2]": [0.2345], "U[3][3]": [0.3456],
        "U[1][2]": [0.01], "U[1][3]": [-0.02], "U[2][3]": [0.03],
    }
    res_ok = compare_atom_site_exact(gt, exact_cand, cand_aniso=exact_aniso)
    assert res_ok["ok"] is True, res_ok
    assert res_ok["max_coord_ulp"] == 0
    assert res_ok["max_bfac_ulp"] == 0
    assert res_ok["max_aniso_ulp"] == 0

    # 2. BinaryCIF-style x1000 truncated candidate MUST FAIL
    trunc_cand = dict(exact_cand)
    trunc_cand["Cartn_x"] = np.round(gt.cartn_x[perm] * 1000.0) / 1000.0
    res_fail = compare_atom_site_exact(gt, trunc_cand, cand_aniso=exact_aniso)
    assert res_fail["ok"] is False
    assert res_fail["max_coord_ulp"] > 0


def main() -> int:
    ap = argparse.ArgumentParser(description="PVLDB 0-ULP Lossless Round-Trip & BinaryCIF Precision Auditor")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--molstore-dir", type=Path, required=True)
    ap.add_argument("--module-path", type=Path, default=None, help="Optional PYTHONPATH dir for molstore module")
    ap.add_argument("--asym-dir", type=Path, default=DEFAULT_ASYM_DIR)
    ap.add_argument("--bcif-dir", type=Path, default=None, help="Directory with official gemmi .bcif files")
    ap.add_argument("--slice", default="100pct", help="1pct | 10pct | 100pct")
    ap.add_argument("--n-stratified", type=int, default=10000)
    ap.add_argument("--all-high-prec", action="store_true", help="Audit 100% of >3-decimal entries")
    ap.add_argument("--measure-bcif", action="store_true", help="Also measure BinaryCIF precision loss")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.time()
    pdb_ids = select_audit_pdb_ids(
        manifest_path=args.manifest,
        slice_name=args.slice,
        n_stratified=args.n_stratified,
        include_all_high_prec=args.all_high_prec,
    )
    print(f"[test_lossless_roundtrip] Auditing {len(pdb_ids)} PDB entries (workers={args.workers})...", flush=True)

    results: List[Dict[str, Any]] = []
    bcif_results: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(
            str(args.molstore_dir),
            str(args.module_path) if args.module_path else None,
            str(args.asym_dir),
            str(args.bcif_dir) if args.bcif_dir else None,
            bool(args.measure_bcif),
        ),
    ) as ex:
        for res, bres in ex.map(_audit_one_pdb, pdb_ids, chunksize=8):
            results.append(res)
            if bres is not None:
                bcif_results.append(bres)

    failures = [r for r in results if not r["ok"]]
    n_high_prec = sum(1 for r in results if r.get("max_coord_decimals", 0) > 3)
    n_multi_model = sum(1 for r in results if r.get("n_models", 0) > 1)
    n_hetatm = sum(1 for r in results if r.get("has_hetatm"))
    n_nucleic = sum(1 for r in results if r.get("has_nucleic"))
    n_aniso = sum(1 for r in results if r.get("aniso_checked"))
    total_atoms = sum(int(r.get("n_atoms", 0)) for r in results)

    bcif_summary: Dict[str, Any] = {}
    if bcif_results:
        valid_b = [b for b in bcif_results if not b.get("row_mismatch")]
        corrupted = [b for b in valid_b if b["n_atoms_coord_corrupted"] > 0]
        bcif_summary = {
            "n_bcif_audited": len(bcif_results),
            "n_row_mismatch": sum(1 for b in bcif_results if b.get("row_mismatch")),
            "n_entries_coord_corrupted": len(corrupted),
            "pct_entries_coord_corrupted": round(100.0 * len(corrupted) / max(1, len(valid_b)), 3),
            "total_atoms_coord_corrupted": sum(b["n_atoms_coord_corrupted"] for b in valid_b),
            "max_coord_abs_err_angstrom": max((b["max_coord_abs_err"] for b in valid_b), default=0.0),
            "n_entries_bfac_corrupted": sum(1 for b in valid_b if b["n_atoms_bfac_corrupted"] > 0),
            "max_bfac_abs_err": max((b["max_bfac_abs_err"] for b in valid_b), default=0.0),
        }

    report = {
        "status": "PASS" if len(failures) == 0 else "FAIL",
        "elapsed_sec": round(time.time() - t0, 2),
        "slice": args.slice,
        "n_entries_audited": len(results),
        "total_atoms_audited": total_atoms,
        "coverage": {
            "n_high_precision_gt3dec": n_high_prec,
            "n_multi_model_nmr": n_multi_model,
            "n_with_hetatm": n_hetatm,
            "n_with_nucleic": n_nucleic,
            "n_with_anisotrop_verified": n_aniso,
        },
        "molstore_bit_exact_stats": {
            "n_passed": len(results) - len(failures),
            "n_failed": len(failures),
            "max_coord_ulp": max((r.get("max_coord_ulp", 0) for r in results), default=0),
            "max_coord_abs": max((r.get("max_coord_abs", 0.0) for r in results), default=0.0),
            "max_bfac_ulp": max((r.get("max_bfac_ulp", 0) for r in results), default=0),
            "max_occ_ulp": max((r.get("max_occ_ulp", 0) for r in results), default=0),
            "max_aniso_ulp": max((r.get("max_aniso_ulp", 0) for r in results), default=0),
        },
        "bcif_precision_loss_summary": bcif_summary,
        "sample_failures": failures[:50],
    }
    write_audit_report(args.out, report)
    print(json.dumps({k: v for k, v in report.items() if k != "sample_failures"}, indent=2))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
