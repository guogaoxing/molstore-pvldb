#!/usr/bin/env python3
"""
Gzip-6 compress existing uncompressed .bcif files in-place (preserving .bcif path with standard
gzip magic 0x1f 0x8b, matching official RCSB BinaryCIF distribution per PC audit #34) and update
build_metrics.json with exact raw_bcif_bytes + bcif_gz_bytes + gzip wall time.
"""
import concurrent.futures as cf
import gzip
import json
import os
import sys
import time
from pathlib import Path


def _gz_one(path_str: str):
    p = Path(path_str)
    raw = p.read_bytes()
    if len(raw) >= 2 and raw[:2] == b"\x1f\x8b":
        # Already gzipped
        return (len(raw), len(raw), False)
    gz = gzip.compress(raw, compresslevel=6)
    tmp = path_str + ".tmp.gz"
    with open(tmp, "wb") as f:
        f.write(gz)
    os.replace(tmp, path_str)
    return (len(raw), len(gz), True)


def compress_slice(slice_name: str, workers: int = 64):
    root = Path(f"/n1_ssd3/users/gaoxing.guo/pdb_pvldb/engines/bcif/{slice_name}")
    if not root.exists():
        return
    t0 = time.time()
    stats = {}
    for sub in ("asym", "assembly"):
        d = root / sub
        if not d.exists():
            continue
        files = [str(p) for p in d.rglob("*.bcif")]
        files.sort(key=lambda x: -os.path.getsize(x))
        raw_tot = 0
        gz_tot = 0
        n_conv = 0
        with cf.ProcessPoolExecutor(max_workers=workers) as ex:
            for rb, gb, conv in ex.map(_gz_one, files, chunksize=4):
                raw_tot += rb
                gz_tot += gb
                if conv:
                    n_conv += 1
        stats[sub] = {"files": len(files), "converted": n_conv, "raw_bcif_bytes": raw_tot, "bcif_gz_bytes": gz_tot}
    dt = time.time() - t0
    print(f"[gzip_bcif:{slice_name}] Done in {dt:.2f}s:", json.dumps(stats))

    # Update slice build_metrics.json and master build_metrics.json
    sm_path = root / "build_metrics.json"
    master_path = Path("/n1_ssd3/users/gaoxing.guo/pdb_pvldb/engines/build_metrics.json")
    for mp, is_master in [(sm_path, False), (master_path, True)]:
        if not mp.exists():
            continue
        m = json.loads(mp.read_text())
        entry = m["slices"][slice_name]["bcif"] if is_master else m
        tot_gz = 0
        tot_raw_bcif = 0
        for sub, st in stats.items():
            if entry.get(sub):
                if "raw_bcif_bytes" not in entry[sub]:
                    entry[sub]["raw_bcif_bytes"] = st["raw_bcif_bytes"]
                entry[sub]["bcif_gz_bytes"] = st["bcif_gz_bytes"]
                entry[sub]["bcif_bytes"] = st["bcif_gz_bytes"]
                entry[sub]["gzip_level"] = 6
                raw_cif = entry[sub].get("raw_bytes", 0)
                if raw_cif > 0:
                    entry[sub]["ratio"] = round(raw_cif / max(st["bcif_gz_bytes"], 1), 3)
                    entry[sub]["ratio_uncompressed"] = round(raw_cif / max(entry[sub]["raw_bcif_bytes"], 1), 3)
                tot_gz += st["bcif_gz_bytes"]
                tot_raw_bcif += entry[sub]["raw_bcif_bytes"]
        entry["raw_bcif_disk_bytes"] = tot_raw_bcif
        entry["disk_bytes"] = tot_gz
        entry["gzip_level"] = 6
        entry["gzip_in_place_sec"] = round(dt, 3)
        mp.write_text(json.dumps(m, indent=2))


if __name__ == "__main__":
    for s in sys.argv[1:]:
        compress_slice(s, workers=64)
