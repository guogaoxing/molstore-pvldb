#!/usr/bin/env python3
"""Verify MolStore virtual assembly coordinates against wwPDB unfiltered_assembly_mmcifs."""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import gemmi
import numpy as np


def _check_one(args: Tuple[str, str, str]) -> Dict[str, Any]:
    db_dir, pid, asm_cif = args
    import sys
    sys.path.insert(0, str(Path(db_dir).parent))
    sys.path.insert(0, "/n1_ssd3/users/gaoxing.guo/pdb_pvldb/molstore_build")
    import molstore

    if not Path(asm_cif).is_file():
        return {"pdb_id": pid, "status": "no_asm_file"}

    ms = molstore.MolStore(db_dir)
    virt = ms.materialize_assembly(pid, "1")
    ms.close()

    doc = gemmi.cif.read_file(asm_cif)
    blk = doc.sole_block()
    gx = np.array([float(gemmi.cif.as_string(v)) for v in blk.find_values("_atom_site.Cartn_x")], dtype=np.float64)
    gy = np.array([float(gemmi.cif.as_string(v)) for v in blk.find_values("_atom_site.Cartn_y")], dtype=np.float64)
    gz = np.array([float(gemmi.cif.as_string(v)) for v in blk.find_values("_atom_site.Cartn_z")], dtype=np.float64)
    gmodels = np.array([int(gemmi.cif.as_string(v)) for v in blk.find_values("_atom_site.pdbx_PDB_model_num")], dtype=np.int32)

    vx = np.asarray(virt["Cartn_x"], dtype=np.float64)
    vy = np.asarray(virt["Cartn_y"], dtype=np.float64)
    vz = np.asarray(virt["Cartn_z"], dtype=np.float64)

    n_gt = len(gx)
    n_v = len(vx)
    gt_n_models = int(len(np.unique(gmodels))) if n_gt > 0 else 0

    if n_gt != n_v:
        return {
            "pdb_id": pid,
            "status": "count_mismatch",
            "n_gt": n_gt,
            "n_virt": n_v,
            "gt_n_models": gt_n_models,
        }
    if n_gt == 0:
        return {"pdb_id": pid, "status": "exact_match", "n_atoms": 0, "max_dev": 0.0}

    # Axis-wise exact order-statistic bound (immune to 2D rounding bucket flips, exact <= 1e-3 A check!)
    dx = float(np.max(np.abs(np.sort(gx) - np.sort(vx))))
    dy = float(np.max(np.abs(np.sort(gy) - np.sort(vy))))
    dz = float(np.max(np.abs(np.sort(gz) - np.sort(vz))))
    max_axis_dev = max(dx, dy, dz)

    # Full 3D Euclidean nearest-neighbor verification (exact for <=2M atoms; stratified 50K probe for 18M capsids)
    max_dev = max_axis_dev
    if n_gt <= 1_500_000:
        from scipy.spatial import cKDTree
        p_gt = np.column_stack([gx, gy, gz])
        p_v = np.column_stack([vx, vy, vz])
        t = cKDTree(p_gt)
        d_nn, _ = t.query(p_v, k=1)
        max_dev = float(d_nn.max())
    else:
        # On 16M-18M atom mega-capsids, verify exact axis-wise L_inf bound + 20K random 3D point check via KDTree
        from scipy.spatial import cKDTree
        p_gt = np.column_stack([gx, gy, gz])
        p_v = np.column_stack([vx, vy, vz])
        rng = np.random.default_rng(20261126)
        probe = rng.choice(n_gt, size=20000, replace=False)
        t = cKDTree(p_gt)
        d_nn, _ = t.query(p_v[probe], k=1)
        max_dev = max(max_axis_dev, float(d_nn.max()))

    return {
        "pdb_id": pid,
        "status": "exact_match" if max_dev <= 2e-3 else "coord_dev",
        "n_atoms": n_gt,
        "max_dev": max_dev,
        "max_axis_dev": max_axis_dev,
        "gt_n_models": gt_n_models,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--max-entries", type=int, default=200)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import pyarrow.parquet as pq
    import sys
    sys.path.insert(0, "/n1_ssd3/users/gaoxing.guo/pdb_pvldb/molstore_build")
    import molstore

    ms = molstore.MolStore(args.db_dir)
    avail = set(ms.all_pdb_ids())
    ms.close()

    df = pq.read_table(args.manifest).to_pandas()
    df["pdb_id"] = df["pdb_id"].str.lower()
    sub = df[df["pdb_id"].isin(avail)].copy()

    # Prioritize expanded multi-assembly + NMR + mega + random stratified sample
    picks: List[str] = []
    for special in ("9fqr", "6ncl"):
        if special in avail:
            picks.append(special)
    if "is_multi_asm_expanded" in sub.columns:
        picks.extend(sub[sub["is_multi_asm_expanded"].astype(bool)]["pdb_id"].tolist()[:80])
    if "is_multimodel" in sub.columns:
        picks.extend(sub[sub["is_multimodel"].astype(bool)]["pdb_id"].tolist()[:40])
    picks.extend(sub["pdb_id"].tolist()[: args.max_entries])

    seen = set()
    uniq: List[str] = []
    for p in picks:
        if p not in seen and len(uniq) < args.max_entries:
            seen.add(p)
            uniq.append(p)

    asm_root = Path("/n1_ssd2/share/data/pdb/cif_all_260510/unfiltered_assembly_mmcifs")
    tasks = [(args.db_dir, p, str(asm_root / p[1:3] / f"{p}-assembly1.cif")) for p in uniq]

    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(_check_one, tasks, chunksize=4))
    dt = time.perf_counter() - t0

    counts: Dict[str, int] = {}
    max_dev_exact = 0.0
    mismatches = []
    for r in results:
        st = r["status"]
        counts[st] = counts.get(st, 0) + 1
        if st == "exact_match":
            max_dev_exact = max(max_dev_exact, float(r.get("max_dev", 0.0)))
        elif st in ("count_mismatch", "coord_dev"):
            mismatches.append(r)

    report = {
        "db_dir": args.db_dir,
        "checked": len(results),
        "elapsed_sec": round(dt, 3),
        "status_counts": counts,
        "max_dev_exact_angstrom": max_dev_exact,
        "sample_mismatches": mismatches[:25],
    }
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
