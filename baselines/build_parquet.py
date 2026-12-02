#!/usr/bin/env python3
"""
Builds Baseline #4 (parquet_naive) and Baseline #5 (parquet_expert) cleanly at
slice_1pct, slice_10pct, or slice_100pct scale using our C++20 zero-copy
_fast_cif_extract PyBind11 module + multi-process shard workers.

Guarantees:
- 100% lossless IEEE-754 float64 precision for coordinates, occupancy, B-factor, U_ij.
- Exact canonical schema matching manifests/canonical_schema.json.
- parquet_naive: 100% asym + 100% materialized assembly_atoms + metadata + anisotrop,
  sorted by (pdb_id, atom_id), standard 122,880 row groups, Zstd.
- parquet_expert: 100% asym ONLY + symmetry_ops + DuckDB virtual-symmetry SQL macro,
  sorted by (pdb_id, morton3d), 65,536 row groups, BYTE_STREAM_SPLIT + Zstd + dict,
  explicit 3D AABB row-group statistics on (Cartn_x, Cartn_y, Cartn_z).
"""
import argparse
import concurrent.futures as cf
import json
import os
import resource
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

# Ensure _fast_cif_extract.so directory is importable
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _fast_cif_extract as fce


def _np_to_pa_nullable(arr_tuple, pa_type):
    vals, valid = arr_tuple
    mask = ~valid.astype(bool)
    return pa.array(vals, type=pa_type, mask=mask)


def _strcol_to_pa(str_tuple):
    offsets, data, valid = str_tuple
    n_rows = len(offsets) - 1
    if n_rows == 0:
        return pa.array([], type=pa.string())
    # Use large_string during zero-copy buffer wrap, then cast to standard string if < 2GB
    if valid is None:
        null_buf = None
        null_count = 0
    else:
        # Pack uint8 0/1 validity into Arrow LSB-first bitmask
        bits = np.packbits(valid.astype(np.uint8), bitorder="little")
        null_buf = pa.py_buffer(bits)
        null_count = int((valid == 0).sum())
    arr = pa.Array.from_buffers(
        pa.large_string(),
        n_rows,
        [null_buf, pa.py_buffer(offsets), pa.py_buffer(data)],
        null_count=null_count,
    )
    if len(data) < (1 << 31) - 1024:
        return arr.cast(pa.string())
    return arr


def _dict_to_entries_table(d):
    bv = ~d["bbox_valid"].astype(bool)
    return pa.table({
        "entry_id": pa.array(d["entry_id"], type=pa.int32()),
        "pdb_id": _strcol_to_pa(d["pdb_id"]),
        "method": _strcol_to_pa(d["method"]),
        "raw_method": _strcol_to_pa(d["raw_method"]),
        "resolution": _np_to_pa_nullable(d["resolution"], pa.float32()),
        "release_date": _strcol_to_pa(d["release_date"]),
        "release_year": pa.array(d["release_year"], type=pa.int16()),
        "deposition_date": _strcol_to_pa(d["deposition_date"]),
        "n_models": pa.array(d["n_models"], type=pa.int32()),
        "n_entities": pa.array(d["n_entities"], type=pa.int32()),
        "n_chains": pa.array(d["n_chains"], type=pa.int32()),
        "n_residues": pa.array(d["n_residues"], type=pa.int32()),
        "n_atoms": pa.array(d["n_atoms"], type=pa.int32()),
        "n_hetatms": pa.array(d["n_hetatms"], type=pa.int32()),
        "n_waters": pa.array(d["n_waters"], type=pa.int32()),
        "n_anisotrop": pa.array(d["n_anisotrop"], type=pa.int32()),
        "n_assemblies": pa.array(d["n_assemblies"], type=pa.int16()),
        "max_coord_decimals": pa.array(d["max_coord_decimals"], type=pa.int8()),
        "modality": _strcol_to_pa(d["modality"]),
        "modality_mask": pa.array(d["modality_mask"], type=pa.uint16()),
        "has_protein": pa.array(d["has_protein"].astype(bool), type=pa.bool_()),
        "has_dna": pa.array(d["has_dna"].astype(bool), type=pa.bool_()),
        "has_rna": pa.array(d["has_rna"].astype(bool), type=pa.bool_()),
        "has_ligand": pa.array(d["has_ligand"].astype(bool), type=pa.bool_()),
        "has_antibody": pa.array(d["has_antibody"].astype(bool), type=pa.bool_()),
        "xmin": pa.array(d["xmin"], type=pa.float32(), mask=bv),
        "ymin": pa.array(d["ymin"], type=pa.float32(), mask=bv),
        "zmin": pa.array(d["zmin"], type=pa.float32(), mask=bv),
        "xmax": pa.array(d["xmax"], type=pa.float32(), mask=bv),
        "ymax": pa.array(d["ymax"], type=pa.float32(), mask=bv),
        "zmax": pa.array(d["zmax"], type=pa.float32(), mask=bv),
    })


def _dict_to_entities_table(d):
    return pa.table({
        "entry_id": pa.array(d["entry_id"], type=pa.int32()),
        "pdb_id": _strcol_to_pa(d["pdb_id"]),
        "entity_id": _strcol_to_pa(d["entity_id"]),
        "entity_type": _strcol_to_pa(d["entity_type"]),
        "poly_type": _strcol_to_pa(d["poly_type"]),
        "pdbx_seq_one_letter_code_can": _strcol_to_pa(d["pdbx_seq_one_letter_code_can"]),
        "seq_len": pa.array(d["seq_len"], type=pa.int32()),
        "description": _strcol_to_pa(d["description"]),
    })


def _dict_to_chains_table(d):
    bv = ~d["bbox_valid"].astype(bool)
    return pa.table({
        "entry_id": pa.array(d["entry_id"], type=pa.int32()),
        "pdb_id": _strcol_to_pa(d["pdb_id"]),
        "label_asym_id": _strcol_to_pa(d["label_asym_id"]),
        "auth_asym_id": _strcol_to_pa(d["auth_asym_id"]),
        "entity_id": _strcol_to_pa(d["entity_id"]),
        "poly_type": _strcol_to_pa(d["poly_type"]),
        "seqres_len": pa.array(d["seqres_len"], type=pa.int32()),
        "resolved_res_count": pa.array(d["resolved_res_count"], type=pa.int32()),
        "resolved_backbone_res_count": pa.array(d["resolved_backbone_res_count"], type=pa.int32()),
        "atom_count": pa.array(d["atom_count"], type=pa.int32()),
        "xmin": pa.array(d["xmin"], type=pa.float32(), mask=bv),
        "ymin": pa.array(d["ymin"], type=pa.float32(), mask=bv),
        "zmin": pa.array(d["zmin"], type=pa.float32(), mask=bv),
        "xmax": pa.array(d["xmax"], type=pa.float32(), mask=bv),
        "ymax": pa.array(d["ymax"], type=pa.float32(), mask=bv),
        "zmax": pa.array(d["zmax"], type=pa.float32(), mask=bv),
    })


def _dict_to_modres_table(d):
    return pa.table({
        "entry_id": pa.array(d["entry_id"], type=pa.int32()),
        "pdb_id": _strcol_to_pa(d["pdb_id"]),
        "mod_id": _strcol_to_pa(d["mod_id"]),
        "label_asym_id": _strcol_to_pa(d["label_asym_id"]),
        "auth_asym_id": _strcol_to_pa(d["auth_asym_id"]),
        "label_seq_id": _np_to_pa_nullable(d["label_seq_id"], pa.int32()),
        "auth_seq_id": _np_to_pa_nullable(d["auth_seq_id"], pa.int32()),
        "pdbx_PDB_ins_code": _strcol_to_pa(d["pdbx_PDB_ins_code"]),
        "label_comp_id": _strcol_to_pa(d["label_comp_id"]),
        "parent_comp_id": _strcol_to_pa(d["parent_comp_id"]),
        "details": _strcol_to_pa(d["details"]),
    })


def _dict_to_sym_table(d):
    return pa.table({
        "entry_id": pa.array(d["entry_id"], type=pa.int32()),
        "pdb_id": _strcol_to_pa(d["pdb_id"]),
        "assembly_id": _strcol_to_pa(d["assembly_id"]),
        "assembly_idx": pa.array(d["assembly_idx"], type=pa.int16()),
        "instance_idx": pa.array(d["instance_idx"], type=pa.int32()),
        "label_asym_id": _strcol_to_pa(d["label_asym_id"]),
        "oper_id": _strcol_to_pa(d["oper_id"]),
        "is_identity": pa.array(d["is_identity"].astype(bool), type=pa.bool_()),
        "r00": pa.array(d["r00"], type=pa.float64()),
        "r01": pa.array(d["r01"], type=pa.float64()),
        "r02": pa.array(d["r02"], type=pa.float64()),
        "r10": pa.array(d["r10"], type=pa.float64()),
        "r11": pa.array(d["r11"], type=pa.float64()),
        "r12": pa.array(d["r12"], type=pa.float64()),
        "r20": pa.array(d["r20"], type=pa.float64()),
        "r21": pa.array(d["r21"], type=pa.float64()),
        "r22": pa.array(d["r22"], type=pa.float64()),
        "t0": pa.array(d["t0"], type=pa.float64()),
        "t1": pa.array(d["t1"], type=pa.float64()),
        "t2": pa.array(d["t2"], type=pa.float64()),
    })


def _dict_to_atoms_table(d, with_assembly_id=False):
    cols = {
        "entry_id": pa.array(d["entry_id"], type=pa.int32()),
        "pdb_id": _strcol_to_pa(d["pdb_id"]),
    }
    if with_assembly_id:
        cols["assembly_id"] = _strcol_to_pa(d["assembly_id"])
    cols.update({
        "atom_id": pa.array(d["atom_id"], type=pa.int32()),
        "group_PDB": _strcol_to_pa(d["group_PDB"]),
        "type_symbol": _strcol_to_pa(d["type_symbol"]),
        "label_atom_id": _strcol_to_pa(d["label_atom_id"]),
        "label_alt_id": _strcol_to_pa(d["label_alt_id"]),
        "label_comp_id": _strcol_to_pa(d["label_comp_id"]),
        "label_asym_id": _strcol_to_pa(d["label_asym_id"]),
        "label_entity_id": _strcol_to_pa(d["label_entity_id"]),
        "label_seq_id": _np_to_pa_nullable(d["label_seq_id"], pa.int32()),
        "pdbx_PDB_ins_code": _strcol_to_pa(d["pdbx_PDB_ins_code"]),
        "Cartn_x": pa.array(d["Cartn_x"], type=pa.float64()),
        "Cartn_y": pa.array(d["Cartn_y"], type=pa.float64()),
        "Cartn_z": pa.array(d["Cartn_z"], type=pa.float64()),
        "occupancy": pa.array(d["occupancy"], type=pa.float64()),
        "B_iso_or_equiv": pa.array(d["B_iso_or_equiv"], type=pa.float64()),
        "pdbx_formal_charge": _np_to_pa_nullable(d["pdbx_formal_charge"], pa.int16()),
        "auth_seq_id": pa.array(d["auth_seq_id"], type=pa.int32()),
        "auth_comp_id": _strcol_to_pa(d["auth_comp_id"]),
        "auth_asym_id": _strcol_to_pa(d["auth_asym_id"]),
        "auth_atom_id": _strcol_to_pa(d["auth_atom_id"]),
        "pdbx_PDB_model_num": pa.array(d["pdbx_PDB_model_num"], type=pa.int16()),
        "atom_role": pa.array(d["atom_role"], type=pa.uint8()),
        "morton3d": pa.array(d["morton3d"], type=pa.uint64()),
    })
    return pa.table(cols)


def _dict_to_aniso_table(d):
    return pa.table({
        "entry_id": pa.array(d["entry_id"], type=pa.int32()),
        "pdb_id": _strcol_to_pa(d["pdb_id"]),
        "atom_id": pa.array(d["atom_id"], type=pa.int32()),
        "u11": pa.array(d["u11"], type=pa.float64()),
        "u22": pa.array(d["u22"], type=pa.float64()),
        "u33": pa.array(d["u33"], type=pa.float64()),
        "u12": pa.array(d["u12"], type=pa.float64()),
        "u13": pa.array(d["u13"], type=pa.float64()),
        "u23": pa.array(d["u23"], type=pa.float64()),
    })


def _worker_asym_shard(args):
    shard_idx, items, out_dir = args
    raw = fce.extract_asym_batch(items, True, True)

    # Write atoms shard (already sorted by entry_id/pdb_id, atom_id)
    atoms_tbl = _dict_to_atoms_table(raw["atoms"], with_assembly_id=False)
    n_atoms = atoms_tbl.num_rows
    if n_atoms > 0:
        pq.write_table(
            atoms_tbl,
            os.path.join(out_dir, "atoms", f"part_{shard_idx:04d}.parquet"),
            compression="zstd",
            compression_level=3,
            row_group_size=122880,
            use_dictionary=True,
            write_statistics=True,
        )

    aniso_tbl = _dict_to_aniso_table(raw["anisotrop"])
    n_aniso = aniso_tbl.num_rows
    if n_aniso > 0:
        pq.write_table(
            aniso_tbl,
            os.path.join(out_dir, "anisotrop", f"part_{shard_idx:04d}.parquet"),
            compression="zstd",
            compression_level=3,
            row_group_size=122880,
        )

    # Write small metadata shard parts (merged cleanly at end into single files)
    meta_dir = os.path.join(out_dir, "_meta_parts")
    pq.write_table(_dict_to_entries_table(raw["entries"]), os.path.join(meta_dir, f"entries_{shard_idx:04d}.parquet"), compression="zstd")
    pq.write_table(_dict_to_entities_table(raw["entities"]), os.path.join(meta_dir, f"entities_{shard_idx:04d}.parquet"), compression="zstd")
    pq.write_table(_dict_to_chains_table(raw["chains"]), os.path.join(meta_dir, f"chains_{shard_idx:04d}.parquet"), compression="zstd")
    mr_tbl = _dict_to_modres_table(raw["mod_residues"])
    if mr_tbl.num_rows > 0:
        pq.write_table(mr_tbl, os.path.join(meta_dir, f"mod_residues_{shard_idx:04d}.parquet"), compression="zstd")
    sy_tbl = _dict_to_sym_table(raw["symmetry_ops"])
    if sy_tbl.num_rows > 0:
        pq.write_table(sy_tbl, os.path.join(meta_dir, f"symmetry_ops_{shard_idx:04d}.parquet"), compression="zstd")

    return shard_idx, n_atoms, n_aniso, sy_tbl.num_rows


def _worker_asm_shard(args):
    shard_idx, items, out_dir = args
    raw = fce.extract_assembly_atoms_batch(items)
    tbl = _dict_to_atoms_table(raw, with_assembly_id=True)
    n_rows = tbl.num_rows
    if n_rows > 0:
        pq.write_table(
            tbl,
            os.path.join(out_dir, "assembly_atoms", f"part_{shard_idx:04d}.parquet"),
            compression="zstd",
            compression_level=3,
            row_group_size=122880,
            use_dictionary=True,
            write_statistics=True,
        )
    return shard_idx, n_rows


def _worker_expert_shard(args):
    in_pq, out_pq = args
    tbl = pq.read_table(in_pq)
    if tbl.num_rows == 0:
        return 0
    # Expert sort: (pdb_id, morton3d) -> co-locates each structure's atoms in 3D space!
    # Preserves pdb_id range pruning AND enables tight 3D AABB stats per 65,536-row group!
    tbl_sorted = tbl.sort_by([("pdb_id", "ascending"), ("morton3d", "ascending")])
    pq.write_table(
        tbl_sorted,
        out_pq,
        compression="zstd",
        compression_level=3,
        row_group_size=65536,
        use_dictionary=True,
        use_byte_stream_split=["Cartn_x", "Cartn_y", "Cartn_z", "B_iso_or_equiv"],
        write_statistics=True,
    )
    return tbl_sorted.num_rows


def dir_size_bytes(path: str) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            fp = os.path.join(root, fn)
            if not os.path.islink(fp):
                total += os.path.getsize(fp)
    return total


def merge_meta_tables(meta_dir: str, out_dir: str):
    for name in ["entries", "entities", "chains", "mod_residues", "symmetry_ops"]:
        parts = sorted(Path(meta_dir).glob(f"{name}_*.parquet"))
        if not parts:
            continue
        tables = [pq.read_table(str(p)) for p in parts]
        merged = pa.concat_tables(tables)
        pq.write_table(merged, os.path.join(out_dir, f"{name}.parquet"), compression="zstd", compression_level=3, row_group_size=122880)
        for p in parts:
            p.unlink()
    try:
        os.rmdir(meta_dir)
    except OSError:
        pass


VIRTUAL_SYM_SQL_MACRO = """-- Expert-Tuned Parquet + DuckDB Virtual Symmetry SQL Macro (Baseline #5: parquet_expert)
-- Avoids materializing 551 GB (4.11B rows) of biological assemblies by applying exact rigid
-- SE(3) transforms from symmetry_ops on-the-fly with 3D AABB / predicate pushdown.

CREATE OR REPLACE MACRO virtual_assembly_atoms(target_pdb_id, target_asm_id) AS TABLE
SELECT
    a.entry_id,
    a.pdb_id,
    s.assembly_id,
    s.instance_idx,
    a.atom_id,
    a.group_PDB,
    a.type_symbol,
    a.label_atom_id,
    a.label_alt_id,
    a.label_comp_id,
    a.label_asym_id,
    a.label_entity_id,
    a.label_seq_id,
    a.pdbx_PDB_ins_code,
    (s.r00 * a.Cartn_x + s.r01 * a.Cartn_y + s.r02 * a.Cartn_z + s.t0) AS Cartn_x,
    (s.r10 * a.Cartn_x + s.r11 * a.Cartn_y + s.r12 * a.Cartn_z + s.t1) AS Cartn_y,
    (s.r20 * a.Cartn_x + s.r21 * a.Cartn_y + s.r22 * a.Cartn_z + s.t2) AS Cartn_z,
    a.occupancy,
    a.B_iso_or_equiv,
    a.pdbx_formal_charge,
    a.auth_seq_id,
    a.auth_comp_id,
    a.auth_asym_id,
    a.auth_atom_id,
    a.pdbx_PDB_model_num,
    a.atom_role
FROM atoms a
JOIN symmetry_ops s
  ON a.pdb_id = s.pdb_id
 AND a.label_asym_id = s.label_asym_id
WHERE a.pdb_id = target_pdb_id
  AND s.assembly_id = target_asm_id
  AND a.pdbx_PDB_model_num = 1;

-- Inverse SE(3) spherical pushdown macro (Q10):
-- Since ||R*x + t - q|| == ||x - R^T*(q - t)|| for orthogonal R, pushes 3D ball filter
-- directly onto raw asymmetric coordinates so Parquet 3D AABB row-group stats prune before xform!
CREATE OR REPLACE MACRO virtual_assembly_ball(target_pdb_id, target_asm_id, qx, qy, qz, radius) AS TABLE
WITH inv_ops AS (
    SELECT
        assembly_id, instance_idx, label_asym_id,
        r00, r01, r02, r10, r11, r12, r20, r21, r22, t0, t1, t2,
        (r00 * (qx - t0) + r10 * (qy - t1) + r20 * (qz - t2)) AS iqx,
        (r01 * (qx - t0) + r11 * (qy - t1) + r21 * (qz - t2)) AS iqy,
        (r02 * (qx - t0) + r12 * (qy - t1) + r22 * (qz - t2)) AS iqz
    FROM symmetry_ops
    WHERE pdb_id = target_pdb_id AND assembly_id = target_asm_id
)
SELECT
    a.pdb_id, s.assembly_id, s.instance_idx, a.atom_id, a.label_asym_id, a.label_comp_id,
    a.label_seq_id, a.label_atom_id,
    (s.r00 * a.Cartn_x + s.r01 * a.Cartn_y + s.r02 * a.Cartn_z + s.t0) AS Cartn_x,
    (s.r10 * a.Cartn_x + s.r11 * a.Cartn_y + s.r12 * a.Cartn_z + s.t1) AS Cartn_y,
    (s.r20 * a.Cartn_x + s.r21 * a.Cartn_y + s.r22 * a.Cartn_z + s.t2) AS Cartn_z
FROM atoms a
JOIN inv_ops s
  ON a.pdb_id = target_pdb_id AND a.label_asym_id = s.label_asym_id
WHERE a.pdb_id = target_pdb_id
  AND a.pdbx_PDB_model_num = 1
  AND a.Cartn_x BETWEEN s.iqx - radius AND s.iqx + radius
  AND a.Cartn_y BETWEEN s.iqy - radius AND s.iqy + radius
  AND a.Cartn_z BETWEEN s.iqz - radius AND s.iqz + radius
  AND ((a.Cartn_x - s.iqx)*(a.Cartn_x - s.iqx)
     + (a.Cartn_y - s.iqy)*(a.Cartn_y - s.iqy)
     + (a.Cartn_z - s.iqz)*(a.Cartn_z - s.iqz)) <= radius * radius;
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--corpus-root", required=True)
    ap.add_argument("--slice", required=True, choices=["slice_1pct", "slice_5pct", "slice_10pct", "slice_25pct", "slice_50pct", "slice_100pct"])
    ap.add_argument("--naive-out", required=True)
    ap.add_argument("--expert-out", required=True)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--skip-assembly", action="store_true")
    ap.add_argument("--skip-expert", action="store_true")
    ap.add_argument("--metrics-json", required=True)
    args = ap.parse_args()

    t_start = time.time()
    ru0 = resource.getrusage(resource.RUSAGE_CHILDREN)

    df = pq.read_table(args.manifest).to_pandas()
    sub = df[df[args.slice]].sort_values("entry_id").reset_index(drop=True)
    n_entries = len(sub)

    # Shard sizing: preserve lexicographic pdb_id partitioning across shards (contiguity for point lookup!)
    # Use balanced byte-weight contiguous slicing so mega-structures don't overload a single shard!
    target_shards = {"slice_1pct": 16, "slice_5pct": 32, "slice_10pct": 64, "slice_25pct": 128, "slice_50pct": 192, "slice_100pct": 256}[args.slice]
    asym_root = os.path.join(args.corpus_root, "unfiltered_asym_mmcifs")
    asm_root = os.path.join(args.corpus_root, "unfiltered_assembly_mmcifs")

    os.makedirs(os.path.join(args.naive_out, "atoms"), exist_ok=True)
    os.makedirs(os.path.join(args.naive_out, "anisotrop"), exist_ok=True)
    os.makedirs(os.path.join(args.naive_out, "_meta_parts"), exist_ok=True)

    # Partition contiguous entry_id ranges balanced by asym_bytes
    cum_bytes = np.cumsum(sub["asym_bytes"].values)
    total_b = cum_bytes[-1]
    cuts = [0]
    for s in range(1, target_shards):
        thr = total_b * s / target_shards
        idx = int(np.searchsorted(cum_bytes, thr))
        if idx > cuts[-1] and idx < n_entries:
            cuts.append(idx)
    cuts.append(n_entries)

    asym_tasks = []
    for si in range(len(cuts) - 1):
        sl = sub.iloc[cuts[si]:cuts[si + 1]]
        items = [
            (
                int(r.entry_id),
                str(r.pdb_id),
                os.path.join(asym_root, str(r.asym_rel_path)),
                int(r.n_assemblies),
                str(r.modality),
                int(r.modality_mask),
                bool(r.has_protein),
                bool(r.has_dna),
                bool(r.has_rna),
                bool(r.has_nonbuf_ligand),
                bool(r.has_antibody),
            )
            for r in sl.itertuples(index=False)
        ]
        asym_tasks.append((si, items, args.naive_out))

    # Schedule heaviest shards first (LPT) while keeping shard_idx contiguous by pdb_id!
    shard_weights = [int(sub.iloc[cuts[si]:cuts[si + 1]]["asym_bytes"].sum()) for si in range(len(cuts) - 1)]
    task_order = sorted(range(len(asym_tasks)), key=lambda i: -shard_weights[i])

    print(f"[build_parquet:{args.slice}] Extracting {n_entries:,} asym entries into {len(asym_tasks)} shards ({args.workers} workers)...")
    t_asym0 = time.time()
    total_asym_atoms = 0
    total_aniso = 0
    total_sym = 0
    with cf.ProcessPoolExecutor(max_workers=min(args.workers, len(asym_tasks))) as ex:
        futs = [ex.submit(_worker_asym_shard, asym_tasks[i]) for i in task_order]
        for fut in cf.as_completed(futs):
            _, na, nan, nsy = fut.result()
            total_asym_atoms += na
            total_aniso += nan
            total_sym += nsy
    merge_meta_tables(os.path.join(args.naive_out, "_meta_parts"), args.naive_out)
    t_asym = time.time() - t_asym0
    print(f"[build_parquet:{args.slice}] Asym done in {t_asym:.2f}s: atoms={total_asym_atoms:,}, anisotrop={total_aniso:,}, sym_ops={total_sym:,}")

    # Materialize assembly_atoms for parquet_naive
    t_asm = 0.0
    total_asm_atoms = 0
    if not args.skip_assembly:
        os.makedirs(os.path.join(args.naive_out, "assembly_atoms"), exist_ok=True)
        # Flatten assembly jobs preserving pdb_id contiguity, balanced by file bytes
        asm_items_all = []
        asm_bytes_all = []
        for r in sub.itertuples(index=False):
            rel_list = r.assembly_rel_paths
            if rel_list is None or len(rel_list) == 0:
                continue
            avg_b = max(1, int(r.assembly_total_bytes) // len(rel_list))
            for rel in rel_list:
                # extract assembly id from <pdb>-assembly<k>.cif
                base = os.path.basename(rel)
                asm_id = base.split("-assembly")[-1].replace(".cif", "")
                fp = os.path.join(asm_root, rel)
                asm_items_all.append((int(r.entry_id), str(r.pdb_id), asm_id, fp))
                asm_bytes_all.append(avg_b)

        if asm_items_all:
            cum_ab = np.cumsum(asm_bytes_all)
            tot_ab = cum_ab[-1]
            asm_target_shards = min(max(target_shards, 32), 256)
            acuts = [0]
            for s in range(1, asm_target_shards):
                thr = tot_ab * s / asm_target_shards
                idx = int(np.searchsorted(cum_ab, thr))
                if idx > acuts[-1] and idx < len(asm_items_all):
                    acuts.append(idx)
            acuts.append(len(asm_items_all))
            asm_tasks = [(si, asm_items_all[acuts[si]:acuts[si + 1]], args.naive_out) for si in range(len(acuts) - 1)]
            asm_weights = [int(sum(asm_bytes_all[acuts[si]:acuts[si + 1]])) for si in range(len(acuts) - 1)]
            asm_order = sorted(range(len(asm_tasks)), key=lambda i: -asm_weights[i])

            print(f"[build_parquet:{args.slice}] Extracting {len(asm_items_all):,} assembly files into {len(asm_tasks)} shards...")
            t_asm0 = time.time()
            with cf.ProcessPoolExecutor(max_workers=min(args.workers, len(asm_tasks))) as ex:
                futs = [ex.submit(_worker_asm_shard, asm_tasks[i]) for i in asm_order]
                for fut in cf.as_completed(futs):
                    _, nr = fut.result()
                    total_asm_atoms += nr
            t_asm = time.time() - t_asm0
            print(f"[build_parquet:{args.slice}] Assembly done in {t_asm:.2f}s: assembly_atoms={total_asm_atoms:,}")

    ru1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    naive_cpu_hrs = ((ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)) / 3600.0
    naive_wall = time.time() - t_start
    naive_bytes = dir_size_bytes(args.naive_out)

    # --- Build parquet_expert (sorted by (pdb_id, morton3d), 65536 RG, BYTE_STREAM_SPLIT, asym + virtual symmetry macro) ---
    expert_wall = 0.0
    expert_cpu_hrs = 0.0
    expert_bytes = 0
    if not args.skip_expert:
        t_exp0 = time.time()
        ru_e0 = resource.getrusage(resource.RUSAGE_CHILDREN)
        os.makedirs(os.path.join(args.expert_out, "atoms"), exist_ok=True)
        in_parts = sorted(Path(args.naive_out, "atoms").glob("part_*.parquet"))
        exp_tasks = [(str(p), os.path.join(args.expert_out, "atoms", p.name)) for p in in_parts]
        # LPT by input parquet size
        exp_tasks.sort(key=lambda x: -os.path.getsize(x[0]))
        print(f"[build_parquet_expert:{args.slice}] Sorting & re-encoding {len(exp_tasks)} shards by (pdb_id, morton3d)...")
        with cf.ProcessPoolExecutor(max_workers=min(args.workers, len(exp_tasks))) as ex:
            list(ex.map(_worker_expert_shard, exp_tasks))

        # Copy metadata tables (small) + symlink anisotrop so expert is completely self-contained
        import shutil
        for mfile in ["entries.parquet", "entities.parquet", "chains.parquet", "mod_residues.parquet", "symmetry_ops.parquet"]:
            src = os.path.join(args.naive_out, mfile)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(args.expert_out, mfile))
        aniso_dst = os.path.join(args.expert_out, "anisotrop")
        if os.path.islink(aniso_dst) or os.path.exists(aniso_dst):
            if os.path.islink(aniso_dst):
                os.unlink(aniso_dst)
            else:
                shutil.rmtree(aniso_dst)
        os.symlink(os.path.abspath(os.path.join(args.naive_out, "anisotrop")), aniso_dst)

        with open(os.path.join(args.expert_out, "virtual_assembly_macro.sql"), "w") as f:
            f.write(VIRTUAL_SYM_SQL_MACRO)

        # Build explicit row-group 3D AABB catalog for diagnostics / fast verification
        rg_rows = []
        for p in sorted(Path(args.expert_out, "atoms").glob("part_*.parquet")):
            pf = pq.ParquetFile(str(p))
            schema_names = pf.schema_arrow.names
            ix, iy, iz = schema_names.index("Cartn_x"), schema_names.index("Cartn_y"), schema_names.index("Cartn_z")
            ip = schema_names.index("pdb_id")
            for rg in range(pf.num_row_groups):
                m = pf.metadata.row_group(rg)
                sx, sy, sz, sp = m.column(ix).statistics, m.column(iy).statistics, m.column(iz).statistics, m.column(ip).statistics
                rg_rows.append((
                    p.name, rg, m.num_rows,
                    sp.min if sp else "", sp.max if sp else "",
                    float(sx.min) if sx else 0.0, float(sx.max) if sx else 0.0,
                    float(sy.min) if sy else 0.0, float(sy.max) if sy else 0.0,
                    float(sz.min) if sz else 0.0, float(sz.max) if sz else 0.0,
                ))
        rg_tbl = pa.table({
            "file": [r[0] for r in rg_rows],
            "row_group": pa.array([r[1] for r in rg_rows], type=pa.int32()),
            "num_rows": pa.array([r[2] for r in rg_rows], type=pa.int64()),
            "pdb_min": [r[3] for r in rg_rows],
            "pdb_max": [r[4] for r in rg_rows],
            "xmin": pa.array([r[5] for r in rg_rows], type=pa.float64()),
            "xmax": pa.array([r[6] for r in rg_rows], type=pa.float64()),
            "ymin": pa.array([r[7] for r in rg_rows], type=pa.float64()),
            "ymax": pa.array([r[8] for r in rg_rows], type=pa.float64()),
            "zmin": pa.array([r[9] for r in rg_rows], type=pa.float64()),
            "zmax": pa.array([r[10] for r in rg_rows], type=pa.float64()),
        })
        pq.write_table(rg_tbl, os.path.join(args.expert_out, "row_group_aabb.parquet"), compression="zstd")

        ru_e1 = resource.getrusage(resource.RUSAGE_CHILDREN)
        expert_wall = time.time() - t_exp0
        expert_cpu_hrs = ((ru_e1.ru_utime - ru_e0.ru_utime) + (ru_e1.ru_stime - ru_e0.ru_stime)) / 3600.0
        # Include anisotrop size transparently
        expert_bytes = dir_size_bytes(args.expert_out) + dir_size_bytes(os.path.join(args.naive_out, "anisotrop"))
        print(f"[build_parquet_expert:{args.slice}] Done in {expert_wall:.2f}s, {len(rg_rows)} row groups, {expert_bytes/1e9:.2f} GB")

    peak_rss_mb = max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss) / 1024.0
    metrics = {
        "slice": args.slice,
        "entries": n_entries,
        "asym_atoms": total_asym_atoms,
        "assembly_atoms": total_asm_atoms,
        "anisotrop_rows": total_aniso,
        "symmetry_ops_rows": total_sym,
        "parquet_naive": {
            "wall_sec": round(naive_wall, 3),
            "asym_wall_sec": round(t_asym, 3),
            "asm_wall_sec": round(t_asm, 3),
            "cpu_core_hrs": round(naive_cpu_hrs, 4),
            "disk_bytes": naive_bytes,
            "peak_rss_mb": round(peak_rss_mb, 1),
        },
        "parquet_expert": {
            "wall_sec_from_parquet": round(expert_wall, 3),
            "wall_sec_e2e_est": round(t_asym + expert_wall, 3),
            "cpu_core_hrs_from_parquet": round(expert_cpu_hrs, 4),
            "disk_bytes": expert_bytes,
            "disk_bytes_no_anisotrop": dir_size_bytes(args.expert_out),
            "peak_rss_mb": round(peak_rss_mb, 1),
        },
    }
    os.makedirs(os.path.dirname(args.metrics_json), exist_ok=True)
    with open(args.metrics_json, "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
