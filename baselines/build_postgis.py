#!/usr/bin/env python3
"""
Baseline #9: PostgreSQL + PostGIS 3D POINTZ GiST (&&&, gist_geometry_ops_nd) + pgvector HNSW
on transparent stratified scale curve: slice_1pct, slice_5pct, slice_10pct.
Runs purely in user-space using /n1_ssd3/.../env/pg_env and /n1_ssd3/.../pgdata.
Records exact ingest wall time, 3D GiST index build time, HNSW index build time, and disk bloat.
"""
import argparse
import concurrent.futures as cf
import io
import json
import os
import resource
import subprocess
import time
from pathlib import Path

import numpy as np
import psycopg2
import pyarrow.parquet as pq


PG_BIN = "/n1_ssd3/users/gaoxing.guo/pdb_pvldb/env/pg_env/bin"
PGDATA = "/n1_ssd3/users/gaoxing.guo/pdb_pvldb/pgdata/cluster"
PGSOCK = "/n1_ssd3/users/gaoxing.guo/pdb_pvldb/pgdata/sock"
PGPORT = 55432


def ensure_pg_running():
    os.makedirs(PGSOCK, exist_ok=True)
    if not os.path.exists(os.path.join(PGDATA, "PG_VERSION")):
        os.makedirs(PGDATA, exist_ok=True)
        subprocess.run(
            [f"{PG_BIN}/initdb", "-D", PGDATA, "-U", "postgres", "--auth=trust", "--no-locale", "--encoding=UTF8"],
            check=True,
        )
        # Fair expert tuning for 1.5 TiB RAM / 128-core local NVMe server
        with open(os.path.join(PGDATA, "postgresql.auto.conf"), "w") as f:
            f.write(
                "shared_buffers = '32GB'\n"
                "effective_cache_size = '256GB'\n"
                "work_mem = '256MB'\n"
                "maintenance_work_mem = '16GB'\n"
                "max_worker_processes = 64\n"
                "max_parallel_workers = 64\n"
                "max_parallel_workers_per_gather = 16\n"
                "max_parallel_maintenance_workers = 16\n"
                "max_wal_size = '32GB'\n"
                "min_wal_size = '4GB'\n"
                "checkpoint_completion_target = 0.9\n"
                "synchronous_commit = off\n"
                "random_page_cost = 1.1\n"
                "effective_io_concurrency = 200\n"
                "max_connections = 128\n"
                "listen_addresses = ''\n"
                f"unix_socket_directories = '{PGSOCK}'\n"
                f"port = {PGPORT}\n"
            )
    # Check if already running
    st = subprocess.run([f"{PG_BIN}/pg_ctl", "-D", PGDATA, "status"], capture_output=True)
    if st.returncode != 0:
        log_file = os.path.join(os.path.dirname(PGDATA), "postgres.log")
        subprocess.run([f"{PG_BIN}/pg_ctl", "-D", PGDATA, "-l", log_file, "start"], check=True)


def connect_pg(dbname="postgres"):
    conn = psycopg2.connect(host=PGSOCK, port=PGPORT, user="postgres", dbname=dbname)
    conn.autocommit = True
    return conn


def _copy_atoms_shard(args):
    dbname, pq_path = args
    import pandas as pd
    df = pq.read_table(pq_path).to_pandas(types_mapper=pd.ArrowDtype)
    if len(df) == 0:
        return 0
    conn = psycopg2.connect(host=PGSOCK, port=PGPORT, user="postgres", dbname=dbname)
    conn.autocommit = False
    cur = conn.cursor()
    cols = [
        "entry_id", "pdb_id", "atom_id", "group_PDB", "type_symbol", "label_atom_id",
        "label_alt_id", "label_comp_id", "label_asym_id", "label_entity_id",
        "label_seq_id", "pdbx_PDB_ins_code", "Cartn_x", "Cartn_y", "Cartn_z",
        "occupancy", "B_iso_or_equiv", "pdbx_formal_charge", "auth_seq_id",
        "auth_comp_id", "auth_asym_id", "auth_atom_id", "pdbx_PDB_model_num",
        "atom_role", "morton3d",
    ]
    all_cols = cols + ["geom"]
    chunk_sz = 200_000
    n_tot = len(df)
    xs = df["Cartn_x"].to_numpy(dtype=np.float64).tolist()
    ys = df["Cartn_y"].to_numpy(dtype=np.float64).tolist()
    zs = df["Cartn_z"].to_numpy(dtype=np.float64).tolist()
    for st in range(0, n_tot, chunk_sz):
        en = min(st + chunk_sz, n_tot)
        sub = df.iloc[st:en][cols].copy()
        # Direct EWKT POINT Z avoids post-load UPDATE table rewrite & dead-tuple bloat!
        sub["geom"] = [
            f"POINT Z({x} {y} {z})"
            for x, y, z in zip(xs[st:en], ys[st:en], zs[st:en])
        ]
        buf = io.StringIO()
        sub.to_csv(buf, header=False, index=False, na_rep="\\N")
        buf.seek(0)
        cur.copy_expert(
            f"COPY atoms ({','.join(c.lower() for c in all_cols)}) FROM STDIN WITH (FORMAT csv, NULL '\\N')",
            buf,
        )
    conn.commit()
    cur.close()
    conn.close()
    return n_tot


def copy_df_simple(conn, table_name, df, cols):
    if len(df) == 0:
        return
    cur = conn.cursor()
    buf = io.StringIO()
    df[cols].to_csv(buf, header=False, index=False, na_rep="\\N")
    buf.seek(0)
    cur.copy_expert(
        f"COPY {table_name} ({','.join(c.lower() for c in cols)}) FROM STDIN WITH (FORMAT csv, NULL '\\N')",
        buf,
    )
    cur.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slice", required=True, choices=["slice_1pct", "slice_5pct", "slice_10pct"])
    ap.add_argument("--parquet-in", required=True)
    ap.add_argument("--embeddings-npy", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--metrics-json", required=True)
    args = ap.parse_args()

    dbname = "pdb_" + args.slice.replace("slice_", "")
    ensure_pg_running()

    t0 = time.time()
    ru0 = resource.getrusage(resource.RUSAGE_CHILDREN)

    admin = connect_pg("postgres")
    with admin.cursor() as cur:
        cur.execute(f"SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = '{dbname}' AND pid <> pg_backend_pid();")
        cur.execute(f"DROP DATABASE IF EXISTS {dbname};")
        cur.execute(f"CREATE DATABASE {dbname};")
    admin.close()

    conn = connect_pg(dbname)
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION postgis;")
        cur.execute("CREATE EXTENSION vector;")
        cur.execute("""
            CREATE UNLOGGED TABLE entries (
                entry_id INT PRIMARY KEY,
                pdb_id TEXT NOT NULL,
                method TEXT NOT NULL,
                raw_method TEXT NOT NULL,
                resolution REAL,
                release_date TEXT NOT NULL,
                release_year SMALLINT NOT NULL,
                deposition_date TEXT,
                n_models INT NOT NULL,
                n_entities INT NOT NULL,
                n_chains INT NOT NULL,
                n_residues INT NOT NULL,
                n_atoms INT NOT NULL,
                n_hetatms INT NOT NULL,
                n_waters INT NOT NULL,
                n_anisotrop INT NOT NULL,
                n_assemblies SMALLINT NOT NULL,
                max_coord_decimals SMALLINT NOT NULL,
                modality TEXT NOT NULL,
                modality_mask INT NOT NULL,
                has_protein BOOLEAN NOT NULL,
                has_dna BOOLEAN NOT NULL,
                has_rna BOOLEAN NOT NULL,
                has_ligand BOOLEAN NOT NULL,
                has_antibody BOOLEAN NOT NULL,
                bbox_xmin REAL, bbox_ymin REAL, bbox_zmin REAL, bbox_xmax REAL, bbox_ymax REAL, bbox_zmax REAL,
                embedding vector(256)
            );
            CREATE UNLOGGED TABLE entities (
                entry_id INT NOT NULL, pdb_id TEXT NOT NULL, entity_id TEXT NOT NULL,
                entity_type TEXT NOT NULL, poly_type TEXT, pdbx_seq_one_letter_code_can TEXT,
                seq_len INT NOT NULL, description TEXT
            );
            CREATE UNLOGGED TABLE chains (
                entry_id INT NOT NULL, pdb_id TEXT NOT NULL, label_asym_id TEXT NOT NULL,
                auth_asym_id TEXT NOT NULL, entity_id TEXT NOT NULL, poly_type TEXT,
                seqres_len INT NOT NULL, resolved_res_count INT NOT NULL,
                resolved_backbone_res_count INT NOT NULL, atom_count INT NOT NULL,
                bbox_xmin REAL, bbox_ymin REAL, bbox_zmin REAL, bbox_xmax REAL, bbox_ymax REAL, bbox_zmax REAL
            );
            CREATE UNLOGGED TABLE anisotrop (
                entry_id INT NOT NULL, pdb_id TEXT NOT NULL, atom_id INT NOT NULL,
                u11 DOUBLE PRECISION NOT NULL, u22 DOUBLE PRECISION NOT NULL, u33 DOUBLE PRECISION NOT NULL,
                u12 DOUBLE PRECISION NOT NULL, u13 DOUBLE PRECISION NOT NULL, u23 DOUBLE PRECISION NOT NULL
            );
            CREATE UNLOGGED TABLE mod_residues (
                entry_id INT NOT NULL, pdb_id TEXT NOT NULL, mod_id TEXT NOT NULL,
                label_asym_id TEXT, auth_asym_id TEXT, label_seq_id INT, auth_seq_id INT,
                pdbx_pdb_ins_code TEXT, label_comp_id TEXT NOT NULL, parent_comp_id TEXT, details TEXT
            );
            CREATE UNLOGGED TABLE symmetry_ops (
                entry_id INT NOT NULL, pdb_id TEXT NOT NULL, assembly_id TEXT NOT NULL,
                assembly_idx SMALLINT NOT NULL, instance_idx INT NOT NULL,
                label_asym_id TEXT NOT NULL, oper_id TEXT NOT NULL, is_identity BOOLEAN NOT NULL,
                r00 DOUBLE PRECISION, r01 DOUBLE PRECISION, r02 DOUBLE PRECISION,
                r10 DOUBLE PRECISION, r11 DOUBLE PRECISION, r12 DOUBLE PRECISION,
                r20 DOUBLE PRECISION, r21 DOUBLE PRECISION, r22 DOUBLE PRECISION,
                t0 DOUBLE PRECISION, t1 DOUBLE PRECISION, t2 DOUBLE PRECISION
            );
            CREATE UNLOGGED TABLE atoms (
                entry_id INT NOT NULL,
                pdb_id TEXT NOT NULL,
                atom_id INT NOT NULL,
                group_pdb TEXT NOT NULL,
                type_symbol TEXT NOT NULL,
                label_atom_id TEXT NOT NULL,
                label_alt_id TEXT,
                label_comp_id TEXT NOT NULL,
                label_asym_id TEXT NOT NULL,
                label_entity_id TEXT NOT NULL,
                label_seq_id INT,
                pdbx_pdb_ins_code TEXT,
                cartn_x DOUBLE PRECISION NOT NULL,
                cartn_y DOUBLE PRECISION NOT NULL,
                cartn_z DOUBLE PRECISION NOT NULL,
                occupancy DOUBLE PRECISION NOT NULL,
                b_iso_or_equiv DOUBLE PRECISION NOT NULL,
                pdbx_formal_charge SMALLINT,
                auth_seq_id INT NOT NULL,
                auth_comp_id TEXT NOT NULL,
                auth_asym_id TEXT NOT NULL,
                auth_atom_id TEXT NOT NULL,
                pdbx_pdb_model_num SMALLINT NOT NULL,
                atom_role SMALLINT NOT NULL,
                morton3d NUMERIC(20,0) NOT NULL,
                geom geometry(POINTZ, 0)
            );
        """)

    # 1. Load entries + aligned 256-dim embedding vector
    import pandas as pd
    bbox_rename = {c: f"bbox_{c}" for c in ("xmin", "ymin", "zmin", "xmax", "ymax", "zmax")}
    t_ing0 = time.time()
    ent_df = pq.read_table(os.path.join(args.parquet_in, "entries.parquet")).to_pandas(types_mapper=pd.ArrowDtype)
    ent_df = ent_df.rename(columns=bbox_rename)
    emb_all = np.load(args.embeddings_npy, mmap_mode="r")
    emb_sub = np.array(emb_all[ent_df["entry_id"].to_numpy(dtype=np.int64)])
    del emb_all  # release mmap immediately so cold-cache fadvise on q11_embeddings_253k.npy is never blocked!
    ent_df["embedding"] = ["[" + ",".join(f"{x:.6f}" for x in row) + "]" for row in emb_sub]
    copy_df_simple(conn, "entries", ent_df, list(ent_df.columns))

    for tbl in ["entities", "chains", "mod_residues", "symmetry_ops"]:
        f_pq = os.path.join(args.parquet_in, f"{tbl}.parquet")
        if os.path.exists(f_pq):
            df_m = pq.read_table(f_pq).to_pandas(types_mapper=pd.ArrowDtype)
            if tbl == "chains":
                df_m = df_m.rename(columns=bbox_rename)
            copy_df_simple(conn, tbl, df_m, list(df_m.columns))

    # Load anisotrop shards for Q5 parity
    aniso_parts = sorted(Path(args.parquet_in, "anisotrop").glob("part_*.parquet"))
    for ap_p in aniso_parts:
        df_an = pq.read_table(str(ap_p)).to_pandas(types_mapper=pd.ArrowDtype)
        copy_df_simple(conn, "anisotrop", df_an, list(df_an.columns))

    # 2. Parallel COPY of atoms shards (with inline EWKT POINT Z geometry!)
    atom_parts = sorted(Path(args.parquet_in, "atoms").glob("part_*.parquet"))
    print(f"[build_postgis:{dbname}] Loading {len(atom_parts)} atom shards with inline POINTZ ({args.workers} workers)...")
    n_atoms = 0
    with cf.ProcessPoolExecutor(max_workers=min(args.workers, max(1, len(atom_parts)))) as ex:
        for cnt in ex.map(_copy_atoms_shard, [(dbname, str(p)) for p in atom_parts]):
            n_atoms += cnt

    t_geom = 0.0
    t_ingest = time.time() - t_ing0
    print(f"[build_postgis:{dbname}] Ingested {n_atoms:,} atoms + POINTZ geom in {t_ingest:.2f}s")

    # 3. Build Indexes: B-trees + pgvector HNSW + PostGIS 3D GiST (gist_geometry_ops_nd)
    t_hnsw0 = time.time()
    with conn.cursor() as cur:
        cur.execute("CREATE INDEX idx_entries_pdb ON entries (pdb_id);")
        cur.execute("CREATE INDEX idx_entries_filt ON entries (method, modality, resolution);")
        cur.execute("CREATE INDEX idx_entries_hnsw ON entries USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);")
        cur.execute("CREATE INDEX idx_entities_pdb ON entities (pdb_id);")
        cur.execute("CREATE INDEX idx_chains_pdb ON chains (pdb_id);")
        cur.execute("CREATE INDEX idx_sym_pdb ON symmetry_ops (pdb_id, assembly_id);")
        cur.execute("CREATE INDEX idx_aniso_pdb ON anisotrop (pdb_id);")
        cur.execute("CREATE INDEX idx_atoms_pdb ON atoms (pdb_id);")
    t_hnsw_btree = time.time() - t_hnsw0

    t_gist0 = time.time()
    with conn.cursor() as cur:
        cur.execute("CREATE INDEX idx_atoms_geom_3d ON atoms USING gist (geom gist_geometry_ops_nd);")
        cur.execute("VACUUM ANALYZE;")
    t_gist = time.time() - t_gist0
    print(f"[build_postgis:{dbname}] Btree+HNSW={t_hnsw_btree:.2f}s, 3D GiST+VACUUM={t_gist:.2f}s")

    # Measure exact table, index, and total database bytes
    with conn.cursor() as cur:
        cur.execute("SELECT pg_database_size(%s), pg_relation_size('atoms'), pg_relation_size('idx_atoms_geom_3d'), pg_indexes_size('atoms'), pg_total_relation_size('entries');", (dbname,))
        db_bytes, atoms_heap_bytes, gist_idx_bytes, atoms_all_idx_bytes, entries_tot_bytes = cur.fetchone()

    conn.close()
    ru1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    wall = time.time() - t0
    cpu_hrs = ((ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)) / 3600.0

    metrics = {
        "engine": "postgis",
        "slice": args.slice,
        "dbname": dbname,
        "pg_socket": PGSOCK,
        "pg_port": PGPORT,
        "entries_rows": int(len(ent_df)),
        "atoms_rows": int(n_atoms),
        "ingest_wall_sec": round(t_ingest, 3),
        "pointz_update_sec": round(t_geom, 3),
        "btree_hnsw_wall_sec": round(t_hnsw_btree, 3),
        "gist_3d_vacuum_wall_sec": round(t_gist, 3),
        "total_wall_sec": round(wall, 3),
        "cpu_core_hrs": round(cpu_hrs, 4),
        "db_total_bytes": int(db_bytes),
        "atoms_heap_bytes": int(atoms_heap_bytes),
        "atoms_gist_3d_index_bytes": int(gist_idx_bytes),
        "atoms_all_indexes_bytes": int(atoms_all_idx_bytes),
        "entries_total_bytes": int(entries_tot_bytes),
        "bytes_per_atom_total": round(db_bytes / max(n_atoms, 1), 2),
    }
    os.makedirs(os.path.dirname(args.metrics_json), exist_ok=True)
    with open(args.metrics_json, "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
