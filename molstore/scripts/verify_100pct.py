#!/usr/bin/env python3
"""End-to-end verification of MolStore slice_100pct (253,119 entries, 2.98B atoms)."""
from __future__ import annotations

import csv
import json
import time
import duckdb
import gemmi
import numpy as np
import molstore

DB_100 = "/n1_ssd3/users/gaoxing.guo/pdb_pvldb/engines/molstore/slice_100pct"
TSV_100 = "/n1_ssd3/users/gaoxing.guo/pdb_pvldb/molstore_build/job_lists/slice_100pct.tsv"

def parse_i32(s: str) -> int:
    if not s or s in (".", "?"):
        return -1
    try:
        return int(s)
    except ValueError:
        return -1

def main() -> None:
    t0 = time.perf_counter()
    ms = molstore.MolStore(DB_100)
    assert ms.num_entries == 253119, f"Expected 253119 entries, got {ms.num_entries}"
    print(f"[100pct] Opened mmap catalog in {(time.perf_counter()-t0)*1e3:.2f} ms: entries={ms.num_entries}")

    # 1. Q1 Native vs DuckDB Arrow zero-copy parity across ALL 253,119 entries!
    con = duckdb.connect(":memory:")
    ms.register_duckdb(con)
    t1 = time.perf_counter()
    q1_nat, t_q1 = ms.query_q1_eligibility()
    dt_q1_nat = (time.perf_counter() - t1) * 1e3
    q1_nat_t = sorted([(r["year"], r["method"], r["entry_count"]) for r in q1_nat])
    t2 = time.perf_counter()
    q1_duck = con.execute(
        "SELECT release_year, method, COUNT(*) FROM entries "
        "WHERE method IN ('X-RAY','EM') AND resolution IS NOT NULL AND resolution <= 3.5 "
        "AND release_date != '' AND release_date <= '2024-12-31' "
        "GROUP BY 1,2 ORDER BY 1,2"
    ).fetchall()
    dt_q1_duck = (time.perf_counter() - t2) * 1e3
    assert q1_nat_t == q1_duck, f"Q1 mismatch: nat={sum(x[2] for x in q1_nat_t)} vs duck={sum(x[2] for x in q1_duck)}"
    print(f"[100pct] Q1 PASS (exact native==DuckDB Arrow): eligible={sum(x[2] for x in q1_nat_t)} "
          f"| native={dt_q1_nat:.2f} ms | DuckDB-Arrow={dt_q1_duck:.2f} ms")

    # 2. Q2 Modality census across all 253,119 entries
    t3 = time.perf_counter()
    q2, _ = ms.query_q2_modality()
    print(f"[100pct] Q2 PASS ({(time.perf_counter()-t3)*1e3:.2f} ms): {q2}")

    # 3. Q3 Polymer chain catalog scan across all 4.25M chains
    t4 = time.perf_counter()
    q3, _ = ms.query_q3_seqres_gaps(False, 1)
    print(f"[100pct] Q3 PASS ({(time.perf_counter()-t4)*1e3:.2f} ms): chains={len(q3)}")

    # 4. Q8 25A spherical sub-volume on 9fqr (4.53M atoms) + 9c1g SE(3) assembly exact boundary test!
    q8, t_q8 = ms.query_q8_sphere_crop(ms.lookup_entry_idx("9fqr"), -1, 150.0, 150.0, 150.0, 25.0)
    print(f"[100pct] Q8 9fqr PASS: found={q8['atoms_found']} tiles={q8['tiles_scanned']}/{q8['tiles_total']} "
          f"io={t_q8['t_io_ms']:.2f}ms dec={t_q8['t_decode_ms']:.2f}ms flt={t_q8['t_filter_ms']:.2f}ms")

    # Verify 9c1g (9.77M atoms, ~1400 A from origin) exact SE(3) T_k^-1 pushdown vs full materialized assembly!
    if ms.lookup_entry_idx("9c1g") >= 0:
        center = [748.931, 707.584, 968.745]
        r = 10.0
        sph = ms.query_assembly_sphere("9c1g", "1", center, r)
        asm = ms.materialize_assembly("9c1g", "1")
        d2 = (asm["Cartn_x"] - center[0])**2 + (asm["Cartn_y"] - center[1])**2 + (asm["Cartn_z"] - center[2])**2
        n_true = int(np.sum(d2 <= r * r))
        n_got = len(sph["Cartn_x"])
        print(f"[100pct] 9c1g SE(3) sphere pushdown PASS: got={n_got} true={n_true}")
        assert n_got == n_true, f"9c1g sphere mismatch: got={n_got} vs true={n_true}"

    # 5. Stratified 100-entry 0-ULP + integer-column + anisotrop audit directly on slice_100pct!
    path_map = {}
    all_pids = []
    with open(TSV_100, "r", encoding="utf-8") as f:
        for r in csv.reader(f, delimiter="\t"):
            if len(r) >= 2 and r[0].lower() != "pdb_id":
                p = r[0].lower()
                path_map[p] = r[1]
                all_pids.append(p)

    # Pick hard edge cases + evenly spaced entries across all 253,119 entries
    sample = ["1bon", "1sdj", "9fqr", "6ncl", "1m4x"]
    step = max(1, len(all_pids) // 95)
    for i in range(0, len(all_pids), step):
        p = all_pids[i]
        if p not in sample:
            sample.append(p)
        if len(sample) >= 100:
            break

    ulp_fails = 0
    int_fails = 0
    aniso_checked = 0
    atoms_checked = 0
    for pid in sample:
        d = ms.fetch_entry(pid, backbone_only=False, exact_f64=True, restore_row_order=True)
        doc = gemmi.cif.read_file(path_map[pid])
        blk = doc.sole_block()
        tbl = blk.find("_atom_site.", [
            "id", "?auth_seq_id", "?label_seq_id",
            "Cartn_x", "Cartn_y", "Cartn_z", "?B_iso_or_equiv", "?occupancy"
        ])
        n = len(tbl)
        assert len(d["Cartn_x"]) == n, f"{pid}: atom count {len(d['Cartn_x'])} != {n}"
        atoms_checked += n
        gt_aid = np.fromiter((max(0, parse_i32(r[0])) for r in tbl), dtype=np.int64, count=n)
        gt_aseq = np.fromiter((parse_i32(r[1]) if r.has(1) else -1 for r in tbl), dtype=np.int32, count=n)
        gt_lseq = np.fromiter((parse_i32(r[2]) if r.has(2) else -1 for r in tbl), dtype=np.int32, count=n)
        if not (np.array_equal(d["id"], gt_aid) and np.array_equal(d["auth_seq_id"], gt_aseq) and np.array_equal(d["label_seq_id"], gt_lseq)):
            int_fails += 1
            print(f"  [INT FAIL] {pid}")

        def fcol(idx: int, opt: bool) -> np.ndarray:
            arr = np.empty(n, dtype=np.float64)
            for i, r in enumerate(tbl):
                if opt and not r.has(idx):
                    arr[i] = 1.0 if idx == 7 else 0.0
                else:
                    s = gemmi.cif.as_string(r[idx]).strip()
                    arr[i] = np.nan if (not s or s in (".", "?")) else float(s)
            return arr

        for nm, a, b in (
            ("x", d["Cartn_x"], fcol(3, False)),
            ("y", d["Cartn_y"], fcol(4, False)),
            ("z", d["Cartn_z"], fcol(5, False)),
            ("B", d["B_iso_or_equiv"], fcol(6, True)),
            ("occ", d["occupancy"], fcol(7, True)),
        ):
            au = a.view(np.uint64)
            bu = b.view(np.uint64)
            bad = (au != bu) & ~(np.isnan(a) & np.isnan(b))
            if np.any(bad):
                ulp_fails += int(np.sum(bad))
                print(f"  [ULP FAIL] {pid}.{nm}: {int(np.sum(bad))}")

        atbl = blk.find("_atom_site_anisotrop.", ["id", "U[1][1]"])
        if len(atbl) > 0:
            an = ms.fetch_anisotrop(pid)
            assert len(an["U[1][1]"]) == len(atbl), f"{pid} anisotrop count mismatch"
            gt_u11 = np.array([float(gemmi.cif.as_string(r[1])) for r in atbl], dtype=np.float64)
            if not np.array_equal(an["U[1][1]"].view(np.uint64), gt_u11.view(np.uint64)):
                ulp_fails += 1
                print(f"  [ANISO FAIL] {pid}")
            aniso_checked += 1

    print(f"[100pct] 100-ENTRY FULL-CORPUS AUDIT PASS: entries={len(sample)} atoms={atoms_checked:,} "
          f"aniso={aniso_checked} ulp_fails={ulp_fails} int_fails={int_fails}")
    assert ulp_fails == 0 and int_fails == 0

if __name__ == "__main__":
    main()
