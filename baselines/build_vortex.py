#!/usr/bin/env python3
"""
Baseline #6: LF AI Vortex columnar format (100% asym + 100% assembly + metadata).
Converts canonical lossless Parquet shards into Vortex (.vortex) files in parallel,
recording exact wall time, CPU-core-hrs, peak RSS, and total disk bytes, and verifies
DuckDB Vortex extension scan parity.
"""
import argparse
import concurrent.futures as cf
import json
import os
import resource
import time
from pathlib import Path

import duckdb
import pyarrow.parquet as pq
import vortex
import vortex.io as vio


def _convert_one(args):
    src_pq, dst_vx = args
    os.makedirs(os.path.dirname(dst_vx), exist_ok=True)
    tbl = pq.read_table(src_pq)
    if tbl.num_rows == 0:
        return 0, 0
    arr = vortex.array(tbl)
    vio.write(arr, dst_vx)
    return tbl.num_rows, os.path.getsize(dst_vx)


def dir_size_bytes(path: str) -> int:
    tot = 0
    for r, _, fs in os.walk(path):
        for fn in fs:
            fp = os.path.join(r, fn)
            if not os.path.islink(fp):
                tot += os.path.getsize(fp)
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet-in", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--skip-assembly", action="store_true")
    ap.add_argument("--metrics-json", required=True)
    args = ap.parse_args()

    t0 = time.time()
    ru0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    os.makedirs(args.out_dir, exist_ok=True)

    tasks = []
    # Single metadata tables
    for name in ["entries", "entities", "chains", "mod_residues", "symmetry_ops"]:
        src = os.path.join(args.parquet_in, f"{name}.parquet")
        if os.path.exists(src):
            tasks.append((src, os.path.join(args.out_dir, f"{name}.vortex")))

    # Sharded tables
    shard_dirs = ["atoms", "anisotrop"]
    if not args.skip_assembly:
        shard_dirs.append("assembly_atoms")
    for sub in shard_dirs:
        pdir = Path(args.parquet_in, sub)
        if not pdir.exists():
            continue
        for p in sorted(pdir.glob("part_*.parquet")):
            dst = os.path.join(args.out_dir, sub, p.stem + ".vortex")
            tasks.append((str(p), dst))

    # LPT order by input Parquet size
    tasks.sort(key=lambda x: -os.path.getsize(x[0]))
    print(f"[build_vortex] Converting {len(tasks)} Parquet files -> Vortex ({args.workers} workers)...")

    total_rows = 0
    with cf.ProcessPoolExecutor(max_workers=min(args.workers, max(1, len(tasks)))) as ex:
        for nr, _ in ex.map(_convert_one, tasks):
            total_rows += nr

    # Verify Vortex read + DuckDB Vortex scan
    verify_ok = False
    duckdb_scan_ok = False
    entries_vx = os.path.join(args.out_dir, "entries.vortex")
    if os.path.exists(entries_vx):
        vf = vortex.open(entries_vx)
        v_cnt = len(vf)
        pq_cnt = pq.read_metadata(os.path.join(args.parquet_in, "entries.parquet")).num_rows
        assert v_cnt == pq_cnt, f"Vortex entries count mismatch: {v_cnt} vs {pq_cnt}"
        verify_ok = True

        try:
            con = duckdb.connect()
            ext_dir = os.environ.get("DUCKDB_EXTENSION_DIR")
            if ext_dir:
                con.execute(f"SET extension_directory='{ext_dir}'")
            con.execute("LOAD vortex;")
            d_cnt = con.execute(f"SELECT count(*) FROM read_vortex('{entries_vx}')").fetchone()[0]
            assert d_cnt == pq_cnt, f"DuckDB read_vortex mismatch: {d_cnt} vs {pq_cnt}"
            duckdb_scan_ok = True
        except Exception as e:
            print(f"[build_vortex] DuckDB read_vortex note: {e}")

    ru1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    wall = time.time() - t0
    cpu_hrs = ((ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)) / 3600.0
    disk_b = dir_size_bytes(args.out_dir)
    peak_rss = max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, ru1.ru_maxrss) / 1024.0

    metrics = {
        "engine": "vortex",
        "files_converted": len(tasks),
        "total_rows": total_rows,
        "wall_sec_from_parquet": round(wall, 3),
        "cpu_core_hrs_from_parquet": round(cpu_hrs, 4),
        "disk_bytes": disk_b,
        "peak_rss_mb": round(peak_rss, 1),
        "verify_python_ok": verify_ok,
        "verify_duckdb_scan_ok": duckdb_scan_ok,
    }
    os.makedirs(os.path.dirname(args.metrics_json), exist_ok=True)
    with open(args.metrics_json, "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
