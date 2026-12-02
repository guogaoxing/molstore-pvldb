#!/usr/bin/env python3
"""
Baseline #8: ClickHouse MergeTree (ordered by (pdb_id, morton3d), Delta+ZSTD codecs on
coordinates, minmax skip indexes on Cartn_x, Cartn_y, Cartn_z, resolution).
Supports 100% asym + 100% materialized assembly via standalone clickhouse-local --path.
"""
import argparse
import json
import os
import resource
import shutil
import subprocess
import time


def dir_size_bytes(path: str) -> int:
    tot = 0
    for r, _, fs in os.walk(path):
        for fn in fs:
            fp = os.path.join(r, fn)
            if not os.path.islink(fp):
                tot += os.path.getsize(fp)
    return tot


def run_ch(ch_bin: str, db_path: str, sql: str, threads: int = 64):
    cmd = [
        ch_bin, "local",
        "--path", db_path,
        "--max_threads", str(threads),
        "--max_insert_threads", str(threads),
        "--input_format_parquet_preserve_order", "0",
        "--multiquery", sql,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ClickHouse error ({res.returncode}):\nSTDERR:\n{res.stderr}\nSTDOUT:\n{res.stdout}")
    return res.stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ch-bin", default="/n1_ssd3/users/gaoxing.guo/pdb_pvldb/env/bin/clickhouse")
    ap.add_argument("--parquet-in", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--threads", type=int, default=64)
    ap.add_argument("--skip-assembly", action="store_true")
    ap.add_argument("--metrics-json", required=True)
    args = ap.parse_args()

    t0 = time.time()
    ru0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    if os.path.exists(args.out_dir):
        shutil.rmtree(args.out_dir)
    os.makedirs(args.out_dir, exist_ok=True)

    pq_in = os.path.abspath(args.parquet_in)

    ddl = """
    CREATE TABLE entries (
        entry_id Int32,
        pdb_id String,
        method LowCardinality(String),
        raw_method LowCardinality(String),
        resolution Nullable(Float32),
        release_date String,
        release_year Int16,
        deposition_date Nullable(String),
        n_models Int32,
        n_entities Int32,
        n_chains Int32,
        n_residues Int32,
        n_atoms Int32,
        n_hetatms Int32,
        n_waters Int32,
        n_anisotrop Int32,
        n_assemblies Int16,
        max_coord_decimals Int8,
        modality LowCardinality(String),
        modality_mask UInt16,
        has_protein Bool,
        has_dna Bool,
        has_rna Bool,
        has_ligand Bool,
        has_antibody Bool,
        xmin Nullable(Float32),
        ymin Nullable(Float32),
        zmin Nullable(Float32),
        xmax Nullable(Float32),
        ymax Nullable(Float32),
        zmax Nullable(Float32),
        INDEX idx_res resolution TYPE minmax GRANULARITY 1,
        INDEX idx_method method TYPE set(16) GRANULARITY 1,
        INDEX idx_modality modality TYPE set(16) GRANULARITY 1
    ) ENGINE = MergeTree()
    ORDER BY (pdb_id);

    CREATE TABLE entities (
        entry_id Int32,
        pdb_id String,
        entity_id String,
        entity_type LowCardinality(String),
        poly_type Nullable(String),
        pdbx_seq_one_letter_code_can Nullable(String),
        seq_len Int32,
        description Nullable(String)
    ) ENGINE = MergeTree()
    ORDER BY (pdb_id, entity_id);

    CREATE TABLE chains (
        entry_id Int32,
        pdb_id String,
        label_asym_id String,
        auth_asym_id String,
        entity_id String,
        poly_type Nullable(String),
        seqres_len Int32,
        resolved_res_count Int32,
        resolved_backbone_res_count Int32,
        atom_count Int32,
        xmin Nullable(Float32),
        ymin Nullable(Float32),
        zmin Nullable(Float32),
        xmax Nullable(Float32),
        ymax Nullable(Float32),
        zmax Nullable(Float32)
    ) ENGINE = MergeTree()
    ORDER BY (pdb_id, label_asym_id);

    CREATE TABLE mod_residues (
        entry_id Int32,
        pdb_id String,
        mod_id String,
        label_asym_id Nullable(String),
        auth_asym_id Nullable(String),
        label_seq_id Nullable(Int32),
        auth_seq_id Nullable(Int32),
        pdbx_PDB_ins_code Nullable(String),
        label_comp_id LowCardinality(String),
        parent_comp_id Nullable(String),
        details Nullable(String)
    ) ENGINE = MergeTree()
    ORDER BY (pdb_id, mod_id);

    CREATE TABLE symmetry_ops (
        entry_id Int32,
        pdb_id String,
        assembly_id String,
        assembly_idx Int16,
        instance_idx Int32,
        label_asym_id String,
        oper_id String,
        is_identity Bool,
        r00 Float64, r01 Float64, r02 Float64,
        r10 Float64, r11 Float64, r12 Float64,
        r20 Float64, r21 Float64, r22 Float64,
        t0 Float64, t1 Float64, t2 Float64
    ) ENGINE = MergeTree()
    ORDER BY (pdb_id, assembly_id, instance_idx, label_asym_id);

    CREATE TABLE atoms (
        entry_id Int32,
        pdb_id String,
        atom_id Int32 CODEC(Delta, ZSTD(3)),
        group_PDB LowCardinality(String),
        type_symbol LowCardinality(String),
        label_atom_id LowCardinality(String),
        label_alt_id Nullable(String),
        label_comp_id LowCardinality(String),
        label_asym_id String,
        label_entity_id LowCardinality(String),
        label_seq_id Nullable(Int32),
        pdbx_PDB_ins_code Nullable(String),
        Cartn_x Float64 CODEC(Delta(8), ZSTD(3)),
        Cartn_y Float64 CODEC(Delta(8), ZSTD(3)),
        Cartn_z Float64 CODEC(Delta(8), ZSTD(3)),
        occupancy Float64 CODEC(ZSTD(3)),
        B_iso_or_equiv Float64 CODEC(Delta(8), ZSTD(3)),
        pdbx_formal_charge Nullable(Int16),
        auth_seq_id Int32,
        auth_comp_id LowCardinality(String),
        auth_asym_id String,
        auth_atom_id LowCardinality(String),
        pdbx_PDB_model_num Int16,
        atom_role UInt8,
        morton3d UInt64 CODEC(Delta(8), ZSTD(3)),
        INDEX idx_x Cartn_x TYPE minmax GRANULARITY 4,
        INDEX idx_y Cartn_y TYPE minmax GRANULARITY 4,
        INDEX idx_z Cartn_z TYPE minmax GRANULARITY 4,
        INDEX idx_role atom_role TYPE set(8) GRANULARITY 4
    ) ENGINE = MergeTree()
    ORDER BY (pdb_id, morton3d)
    SETTINGS index_granularity = 8192;

    CREATE TABLE anisotrop (
        entry_id Int32,
        pdb_id String,
        atom_id Int32 CODEC(Delta, ZSTD(3)),
        u11 Float64 CODEC(ZSTD(3)),
        u22 Float64 CODEC(ZSTD(3)),
        u33 Float64 CODEC(ZSTD(3)),
        u12 Float64 CODEC(ZSTD(3)),
        u13 Float64 CODEC(ZSTD(3)),
        u23 Float64 CODEC(ZSTD(3))
    ) ENGINE = MergeTree()
    ORDER BY (pdb_id, atom_id);
    """
    run_ch(args.ch_bin, args.out_dir, ddl, threads=args.threads)

    if not args.skip_assembly:
        asm_ddl = """
        CREATE TABLE assembly_atoms (
            entry_id Int32,
            pdb_id String,
            assembly_id String,
            atom_id Int32 CODEC(Delta, ZSTD(3)),
            group_PDB LowCardinality(String),
            type_symbol LowCardinality(String),
            label_atom_id LowCardinality(String),
            label_alt_id Nullable(String),
            label_comp_id LowCardinality(String),
            label_asym_id String,
            label_entity_id LowCardinality(String),
            label_seq_id Nullable(Int32),
            pdbx_PDB_ins_code Nullable(String),
            Cartn_x Float64 CODEC(Delta(8), ZSTD(3)),
            Cartn_y Float64 CODEC(Delta(8), ZSTD(3)),
            Cartn_z Float64 CODEC(Delta(8), ZSTD(3)),
            occupancy Float64 CODEC(ZSTD(3)),
            B_iso_or_equiv Float64 CODEC(Delta(8), ZSTD(3)),
            pdbx_formal_charge Nullable(Int16),
            auth_seq_id Int32,
            auth_comp_id LowCardinality(String),
            auth_asym_id String,
            auth_atom_id LowCardinality(String),
            pdbx_PDB_model_num Int16,
            atom_role UInt8,
            morton3d UInt64 CODEC(Delta(8), ZSTD(3)),
            INDEX idx_x Cartn_x TYPE minmax GRANULARITY 4,
            INDEX idx_y Cartn_y TYPE minmax GRANULARITY 4,
            INDEX idx_z Cartn_z TYPE minmax GRANULARITY 4
        ) ENGINE = MergeTree()
        ORDER BY (pdb_id, assembly_id, morton3d)
        SETTINGS index_granularity = 8192;
        """
        run_ch(args.ch_bin, args.out_dir, asm_ddl, threads=args.threads)

    # Load metadata tables
    for tbl in ["entries", "entities", "chains", "mod_residues", "symmetry_ops"]:
        f_pq = os.path.join(pq_in, f"{tbl}.parquet")
        if os.path.exists(f_pq):
            run_ch(args.ch_bin, args.out_dir, f"INSERT INTO {tbl} SELECT * FROM file('{f_pq}', Parquet);", threads=args.threads)

    # Load atoms
    t_at0 = time.time()
    run_ch(args.ch_bin, args.out_dir, f"INSERT INTO atoms SELECT * FROM file('{pq_in}/atoms/part_*.parquet', Parquet);", threads=args.threads)
    t_at = time.time() - t_at0

    # Load anisotrop if non-empty
    if os.path.isdir(os.path.join(pq_in, "anisotrop")) and any(os.scandir(os.path.join(pq_in, "anisotrop"))):
        run_ch(args.ch_bin, args.out_dir, f"INSERT INTO anisotrop SELECT * FROM file('{pq_in}/anisotrop/part_*.parquet', Parquet);", threads=args.threads)

    # Load assembly_atoms
    t_asm = 0.0
    if not args.skip_assembly and os.path.isdir(os.path.join(pq_in, "assembly_atoms")) and any(os.scandir(os.path.join(pq_in, "assembly_atoms"))):
        t_asm0 = time.time()
        run_ch(args.ch_bin, args.out_dir, f"INSERT INTO assembly_atoms SELECT * FROM file('{pq_in}/assembly_atoms/part_*.parquet', Parquet);", threads=args.threads)
        t_asm = time.time() - t_asm0

    # Verify counts
    counts = run_ch(args.ch_bin, args.out_dir, "SELECT count() FROM entries; SELECT count() FROM atoms;", threads=args.threads).splitlines()
    ent_cnt = int(counts[0])
    at_cnt = int(counts[1])
    asm_cnt = 0
    if not args.skip_assembly:
        asm_cnt = int(run_ch(args.ch_bin, args.out_dir, "SELECT count() FROM assembly_atoms;", threads=args.threads))

    ru1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    wall = time.time() - t0
    cpu_hrs = ((ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)) / 3600.0
    disk_b = dir_size_bytes(args.out_dir)
    peak_rss = max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, ru1.ru_maxrss) / 1024.0

    metrics = {
        "engine": "clickhouse",
        "entries_rows": ent_cnt,
        "atoms_rows": at_cnt,
        "assembly_atoms_rows": asm_cnt,
        "atoms_load_sec": round(t_at, 3),
        "assembly_load_sec": round(t_asm, 3),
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
