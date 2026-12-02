#!/usr/bin/env python3
"""Comprehensive Milestone 1 verification script for MolStore on slice_1pct."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, "/n1_ssd3/users/gaoxing.guo/pdb_pvldb/molstore_build")

import duckdb
import gemmi
import numpy as np
import pyarrow.parquet as pq
import molstore


def main() -> None:
    db_dir = "/n1_ssd3/users/gaoxing.guo/pdb_pvldb/engines/molstore/slice_1pct"
    man_path = "/n1_ssd3/users/gaoxing.guo/pdb_pvldb/manifests/corpus_manifest.parquet"
    ms = molstore.MolStore(db_dir)
    con = duckdb.connect(":memory:")
    ms.register_duckdb(con)

    # 1. Diagnose Q1 DuckDB Arrow vs Native
    null_dates = con.execute(
        "SELECT COUNT(*) FROM entries WHERE method IN ('X-RAY','EM') AND resolution <= 3.5 AND (release_date = '' OR release_date IS NULL)"
    ).fetchone()[0]
    q1_duck = con.execute(
        "SELECT release_year, method, COUNT(*) FROM entries WHERE method IN ('X-RAY','EM') AND resolution IS NOT NULL AND resolution <= 3.5 AND release_date != '' AND release_date <= '2024-12-31' GROUP BY 1,2 ORDER BY 1,2"
    ).fetchall()
    q1_nat, t_q1 = ms.query_q1_eligibility()
    q1_nat_t = sorted([(r["year"], r["method"], r["entry_count"]) for r in q1_nat])
    print(f"Q1: null_dates={null_dates}, duck_total={sum(x[2] for x in q1_duck)}, nat_total={sum(x[2] for x in q1_nat_t)}")
    if q1_duck != q1_nat_t:
        s1 = {(a, b): c for a, b, c in q1_duck}
        s2 = {(a, b): c for a, b, c in q1_nat_t}
        for k in sorted(set(s1) | set(s2)):
            if s1.get(k) != s2.get(k):
                print(f"  Q1 DIFF bucket {k}: duck={s1.get(k)} nat={s2.get(k)}")
        # Show sample rows near boundary
        samp = con.execute(
            "SELECT pdb_id, method, resolution, release_date, release_year FROM entries WHERE method IN ('X-RAY','EM') AND resolution <= 3.5 AND release_date >= '2024-12-20' AND release_date <= '2025-01-15' LIMIT 15"
        ).fetchall()
        print("  Boundary dates sample:", samp[:10])

    # 2. Q2, Q3, Q4a/b partial pread ratio
    q2, t_q2 = ms.query_q2_modality()
    print("Q2:", q2)
    q3, t_q3 = ms.query_q3_seqres_gaps(False, 1)
    print(f"Q3 chains={len(q3)}")

    pids = ms.all_pdb_ids()
    q4a, t_q4a = ms.fetch_batch_q4(pids[:100], False, 16)
    q4b, t_q4b = ms.fetch_batch_q4(pids[:100], True, 16)
    print(
        f"Q4a(100): bytes_read={t_q4a['bytes_read']:,}, io={t_q4a['t_io_ms']:.2f}ms, dec={t_q4a['t_decode_ms']:.2f}ms"
    )
    print(
        f"Q4b(100): bytes_read={t_q4b['bytes_read']:,}, io={t_q4b['t_io_ms']:.2f}ms, dec={t_q4b['t_decode_ms']:.2f}ms "
        f"(partial-pread ratio={t_q4b['bytes_read']/max(1,t_q4a['bytes_read']):.3f}x)"
    )

    # 3. 0-ULP Bit-Exact Audit across 75 diverse entries (incl. 9fqr, 6ncl, 30 5-6dec, 15 NMR, 15 aniso)
    man = pq.read_table(man_path).to_pandas()
    sub = man[man["slice_1pct"].astype(bool)]
    check_ids = []
    for sp in ("9fqr", "6ncl"):
        if ms.lookup_entry_idx(sp) >= 0:
            check_ids.append(sp)
    for p in (
        sub[sub["is_high_prec_5_6dec"].astype(bool)]["pdb_id"].str.lower().tolist()[:30]
        + sub[sub["is_multimodel"].astype(bool)]["pdb_id"].str.lower().tolist()[:15]
        + sub[sub["has_anisotrop"].astype(bool)]["pdb_id"].str.lower().tolist()[:15]
        + pids[:15]
    ):
        if p not in check_ids and ms.lookup_entry_idx(p) >= 0:
            check_ids.append(p)

    ulp_fails = 0
    aniso_checked = 0
    str_fails = 0
    for pid in check_ids:
        cif_path = f"/n1_ssd2/share/data/pdb/cif_all_260510/unfiltered_asym_mmcifs/{pid[1:3]}/{pid}.cif"
        doc = gemmi.cif.read_file(cif_path)
        blk = doc.sole_block()

        def fcol(tag: str) -> np.ndarray:
            vals = blk.find_values(tag)
            out = np.empty(len(vals), dtype=np.float64)
            for i, v in enumerate(vals):
                s = gemmi.cif.as_string(v).strip()
                out[i] = np.nan if (not s or s in (".", "?")) else float(s)
            return out

        gx, gy, gz = fcol("_atom_site.Cartn_x"), fcol("_atom_site.Cartn_y"), fcol("_atom_site.Cartn_z")
        gb, go = fcol("_atom_site.B_iso_or_equiv"), fcol("_atom_site.occupancy")
        d = ms.fetch_entry(pid, backbone_only=False, exact_f64=True, restore_row_order=True)
        for nm, a, b in (
            ("x", d["Cartn_x"], gx),
            ("y", d["Cartn_y"], gy),
            ("z", d["Cartn_z"], gz),
            ("B", d["B_iso_or_equiv"], gb),
            ("occ", d["occupancy"], go),
        ):
            au = np.asarray(a, dtype=np.float64)
            if len(au) != len(b):
                ulp_fails += 1
                print(f"  LEN FAIL {pid} {nm}: {len(au)} vs {len(b)}")
                continue
            both_nan = np.isnan(au) & np.isnan(b)
            both_zero = (au == 0.0) & (b == 0.0)
            eq = (au.view(np.uint64) == b.view(np.uint64)) | both_nan | both_zero
            if not np.all(eq):
                ulp_fails += 1
                bad = np.where(~eq)[0][:3]
                print(f"  ULP FAIL {pid} {nm}: {int((~eq).sum())} bad, e.g. {au[bad]} vs {b[bad]}")

        # Check key string columns
        for stag in ("group_PDB", "type_symbol", "label_atom_id", "label_comp_id", "label_asym_id", "auth_asym_id", "auth_comp_id", "auth_atom_id", "label_alt_id", "pdbx_PDB_ins_code", "pdbx_formal_charge"):
            raw_s = blk.find_values(f"_atom_site.{stag}")
            gt_s = [("" if (gemmi.cif.as_string(v).strip() in ("", ".", "?")) else gemmi.cif.as_string(v).strip()) for v in raw_s]
            if d[stag] != gt_s:
                str_fails += 1
                first_b = next(i for i, (x, y) in enumerate(zip(d[stag], gt_s)) if x != y)
                print(f"  STR FAIL {pid} {stag} at row {first_b}: cand={d[stag][first_b]!r} vs gt={gt_s[first_b]!r}")

        aid_raw = blk.find_values("_atom_site_anisotrop.id")
        if aid_raw:
            aniso_checked += 1
            an = ms.fetch_anisotrop(pid)
            for ut, uk in (("U[1][1]", "u11"), ("U[2][2]", "u22"), ("U[3][3]", "u33"), ("U[1][2]", "u12"), ("U[1][3]", "u13"), ("U[2][3]", "u23")):
                gu = fcol(f"_atom_site_anisotrop.{ut}")
                au = np.asarray(an[uk], dtype=np.float64)
                both_nan = np.isnan(au) & np.isnan(gu)
                both_zero = (au == 0.0) & (gu == 0.0)
                if len(au) != len(gu) or not np.all((au.view(np.uint64) == gu.view(np.uint64)) | both_nan | both_zero):
                    ulp_fails += 1
                    print(f"  ANISO ULP FAIL {pid} {ut}")

    print(
        f"0-ULP + String Audit: checked={len(check_ids)} entries (incl 9fqr/6ncl/30 high-prec/15 NMR/{aniso_checked} aniso) -> ulp_fails={ulp_fails}, str_fails={str_fails}"
    )

    # 4. AVX-512 Codec Microbenchmark
    cbench = molstore.benchmark_codecs(db_dir, check_ids[:30] + pids[:70], 5)
    print("=== AVX-512 Codec Microbenchmark (100 real PDB entries incl. 30 5-6 decimal!) ===")
    for row in cbench:
        print(
            f"  {row['codec']:24s} ratio={row['compression_ratio']:6.2f}x  B/atom={row['bytes_per_atom_xyz']:6.2f}  "
            f"enc={row['encode_gbps']:5.2f}  dec64={row['decode_f64_gbps']:6.2f} GB/s  dec32={row['decode_f32_gbps']:6.2f} GB/s  "
            f"max_err={row['max_abs_err']:.2e}  ulp_mis={row['ulp_mismatches']}"
        )

    # 5. Q8 on 9fqr (4.53M atoms, Tier-B spatial tile pruning!)
    e9 = ms.lookup_entry_idx("9fqr")
    aabb = ms.entry_aabb(e9)
    cx, cy, cz = 0.5 * (aabb[0] + aabb[3]), 0.5 * (aabb[1] + aabb[4]), 0.5 * (aabb[2] + aabb[5])
    q8r, t_q8 = ms.query_q8_sphere_crop(e9, -1, cx, cy, cz, 25.0)
    print(
        f"Q8 9fqr (4.53M atoms): found={q8r['atoms_found']} tiles={q8r['tiles_scanned']}/{q8r['tiles_total']} "
        f"({100*(1-q8r['tiles_scanned']/max(1,q8r['tiles_total'])):.1f}% pruned) "
        f"io={t_q8['t_io_ms']:.2f}ms dec={t_q8['t_decode_ms']:.2f}ms flt={t_q8['t_filter_ms']:.2f}ms"
    )

    # 6. Q6, Q7, Q9, Q10 on full slice_1pct (2,531 entries, 32 threads)
    all_idx = list(range(len(pids)))
    q6r, t_q6 = ms.query_q6_ligand_pockets(all_idx, 6.0, 5, 32)
    print(f"Q6 (slice_1pct, 32t): ligands={len(q6r)} io={t_q6['t_io_ms']:.1f}ms dec={t_q6['t_decode_ms']:.1f}ms flt={t_q6['t_filter_ms']:.1f}ms")

    q7r, t_q7 = ms.query_q7_typed_nci(all_idx, 32)
    print(f"Q7 (slice_1pct, 32t): nci_hits={len(q7r)} io={t_q7['t_io_ms']:.1f}ms dec={t_q7['t_decode_ms']:.1f}ms flt={t_q7['t_filter_ms']:.1f}ms")

    q9r, t_q9 = ms.query_q9_assembly_contacts(all_idx, 2, 351, 10000, 3, 8.0, 5.0, 32)
    print(
        f"Q9 (slice_1pct, 32t): evaluated={len(q9r)} qualified={sum(r['qualified'] for r in q9r)} "
        f"sym_pruned={t_q9['sym_ops_pruned']}/{t_q9['sym_ops_total']} orbits={t_q9['orbits_unique']}/{t_q9['orbits_total']} "
        f"io={t_q9['t_io_ms']:.1f}ms dec={t_q9['t_decode_ms']:.1f}ms flt={t_q9['t_filter_ms']:.1f}ms"
    )

    q10r, t_q10 = ms.query_q10_sym_ligand_pockets(all_idx, 6.0, 5, 32)
    print(
        f"Q10 (slice_1pct, 32t): sym_ligands={len(q10r)} sym_pruned={t_q10['sym_ops_pruned']}/{t_q10['sym_ops_total']} "
        f"io={t_q10['t_io_ms']:.1f}ms dec={t_q10['t_decode_ms']:.1f}ms"
    )

    # 7. ML1 / ML2 / ML3
    ml1 = ms.pack_ml1_backbone(0, 0)
    ml2 = ms.pack_ml2_interface_crop(0, 0, 512, 10.0, 42)
    print(f"ML1 shape={ml1['coords'].shape}, ML2 shape={ml2['coords'].shape}")
    ms.close()


if __name__ == "__main__":
    main()
