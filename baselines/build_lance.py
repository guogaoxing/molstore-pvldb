#!/usr/bin/env python3
"""
Baseline #7: Lance v2 (100% asym + metadata + scalar B-tree/bitmap indexes on
pdb_id, method, resolution, modality + IVF-PQ cosine ANN index on q11_embeddings_253k.npy).
"""
import argparse
import json
import math
import os
import resource
import shutil
import time
from pathlib import Path

import lance
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def dir_size_bytes(path: str) -> int:
    tot = 0
    for r, _, fs in os.walk(path):
        for fn in fs:
            fp = os.path.join(r, fn)
            if not os.path.islink(fp):
                tot += os.path.getsize(fp)
    return tot


def write_lance_from_parquet_parts(parts, dst_uri, max_rows_per_file=5_000_000, max_rows_per_group=65536):
    if os.path.exists(dst_uri):
        shutil.rmtree(dst_uri)
    first_tbl = pq.read_table(str(parts[0]))
    schema = first_tbl.schema

    def batch_gen():
        for p in parts:
            pf = pq.ParquetFile(str(p))
            for rb in pf.iter_batches(batch_size=131072):
                yield rb

    reader = pa.RecordBatchReader.from_batches(schema, batch_gen())
    return lance.write_dataset(
        reader,
        dst_uri,
        mode="overwrite",
        data_storage_version="stable",
        max_rows_per_file=max_rows_per_file,
        max_rows_per_group=max_rows_per_group,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet-in", required=True)
    ap.add_argument("--embeddings-npy", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--metrics-json", required=True)
    args = ap.parse_args()

    t0 = time.time()
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    os.makedirs(args.out_dir, exist_ok=True)

    # 1. Build entries.lance WITH aligned 256-dim float32 embedding column
    entries_tbl = pq.read_table(os.path.join(args.parquet_in, "entries.parquet"))
    emb_all = np.load(args.embeddings_npy, mmap_mode="r")
    eids = entries_tbl["entry_id"].to_numpy()
    emb_sub = np.ascontiguousarray(emb_all[eids], dtype=np.float32)
    emb_arr = pa.FixedSizeListArray.from_arrays(pa.array(emb_sub.reshape(-1), type=pa.float32()), 256)
    entries_with_vec = entries_tbl.append_column("embedding", emb_arr)

    entries_uri = os.path.join(args.out_dir, "entries.lance")
    if os.path.exists(entries_uri):
        shutil.rmtree(entries_uri)
    ds_entries = lance.write_dataset(
        entries_with_vec,
        entries_uri,
        mode="overwrite",
        data_storage_version="stable",
    )

    t_idx0 = time.time()
    # Scalar indexes on entries: pdb_id (BTREE), resolution (BTREE), method (BITMAP), modality (BITMAP)
    ds_entries.create_scalar_index("pdb_id", index_type="BTREE", replace=True)
    ds_entries.create_scalar_index("resolution", index_type="BTREE", replace=True)
    ds_entries.create_scalar_index("method", index_type="BITMAP", replace=True)
    ds_entries.create_scalar_index("modality", index_type="BITMAP", replace=True)

    # IVF-PQ cosine ANN index on embedding
    n_ent = entries_with_vec.num_rows
    n_part = max(16, min(256, int(math.sqrt(n_ent))))
    ds_entries.create_index(
        "embedding",
        index_type="IVF_PQ",
        metric="cosine",
        num_partitions=n_part,
        num_sub_vectors=16,
        replace=True,
    )
    t_entries_idx = time.time() - t_idx0
    print(f"[build_lance] entries.lance ({n_ent:,} rows) + scalar + IVF_PQ({n_part} parts) built in {t_entries_idx:.2f}s")

    # 2. Metadata tables
    for name in ["entities", "chains", "mod_residues", "symmetry_ops"]:
        src = os.path.join(args.parquet_in, f"{name}.parquet")
        if not os.path.exists(src):
            continue
        dst = os.path.join(args.out_dir, f"{name}.lance")
        if os.path.exists(dst):
            shutil.rmtree(dst)
        ds = lance.write_dataset(pq.read_table(src), dst, mode="overwrite", data_storage_version="stable")
        if name in ("entities", "chains", "symmetry_ops"):
            ds.create_scalar_index("pdb_id", index_type="BTREE", replace=True)

    # 3. Atoms table (streaming from Parquet shards -> Lance v2 + BTREE scalar index on pdb_id)
    atom_parts = sorted(Path(args.parquet_in, "atoms").glob("part_*.parquet"))
    t_at0 = time.time()
    atoms_uri = os.path.join(args.out_dir, "atoms.lance")
    ds_atoms = write_lance_from_parquet_parts(atom_parts, atoms_uri, max_rows_per_file=5_000_000, max_rows_per_group=65536)
    t_at_write = time.time() - t_at0

    t_at_idx0 = time.time()
    ds_atoms.create_scalar_index("pdb_id", index_type="BTREE", replace=True)
    t_at_idx = time.time() - t_at_idx0
    print(f"[build_lance] atoms.lance ({ds_atoms.count_rows():,} rows) write={t_at_write:.2f}s, pdb_id BTREE={t_at_idx:.2f}s")

    # 4. Anisotrop table
    aniso_parts = sorted(Path(args.parquet_in, "anisotrop").glob("part_*.parquet"))
    aniso_rows = 0
    if aniso_parts:
        aniso_uri = os.path.join(args.out_dir, "anisotrop.lance")
        ds_aniso = write_lance_from_parquet_parts(aniso_parts, aniso_uri, max_rows_per_file=5_000_000, max_rows_per_group=65536)
        ds_aniso.create_scalar_index("pdb_id", index_type="BTREE", replace=True)
        aniso_rows = ds_aniso.count_rows()

    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    wall = time.time() - t0
    cpu_hrs = ((ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)) / 3600.0
    disk_b = dir_size_bytes(args.out_dir)
    peak_rss = ru1.ru_maxrss / 1024.0

    metrics = {
        "engine": "lance",
        "entries_rows": n_ent,
        "atoms_rows": ds_atoms.count_rows(),
        "anisotrop_rows": aniso_rows,
        "ivf_pq_partitions": n_part,
        "entries_index_sec": round(t_entries_idx, 3),
        "atoms_write_sec": round(t_at_write, 3),
        "atoms_btree_sec": round(t_at_idx, 3),
        "wall_sec_from_parquet": round(wall, 3),
        "cpu_core_hrs_from_parquet": round(cpu_hrs, 4),
        "disk_bytes": disk_b,
        "peak_rss_mb": round(peak_rss, 1),
    }
    os.makedirs(os.path.dirname(args.metrics_json), exist_ok=True)
    with open(args.metrics_json, "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
