#!/usr/bin/env python3
"""
Baseline #10:
  (a) zarr_v3: Zarr v3 sharded ragged CSR scientific arrays (100% asym) with ShardingCodec + ZstdCodec.
  (b) webdataset: Sharded .tar training shards (~256 MB each) over curated ProteinMPNN / structural-AI
      complexes for ML1-ML3 (alongside existing /n1_ssd4/.../proteinmpnn_full_260510/dataset_pt).
"""
import argparse
import io
import json
import os
import resource
import shutil
import tarfile
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import zarr
from zarr.codecs import ZstdCodec


def dir_size_bytes(path: str) -> int:
    tot = 0
    for r, _, fs in os.walk(path):
        for fn in fs:
            fp = os.path.join(r, fn)
            if not os.path.islink(fp):
                tot += os.path.getsize(fp)
    return tot


def build_zarr_v3(parquet_in: str, out_dir: str):
    t0 = time.time()
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)

    atom_parts = sorted(Path(parquet_in, "atoms").glob("part_*.parquet"))
    entries_df = pq.read_table(os.path.join(parquet_in, "entries.parquet")).to_pandas().sort_values("entry_id").reset_index(drop=True)

    # First pass: exact total atom count and CSR entry offsets
    total_atoms = int(sum(pq.read_metadata(str(p)).num_rows for p in atom_parts))
    print(f"[build_zarr_v3] Creating Zarr v3 sharded ragged CSR store ({total_atoms:,} atoms)...")

    root = zarr.open_group(store=out_dir, mode="w", zarr_format=3)
    inner_chunk = 65536
    shard_size = inner_chunk * 64  # 4,194,304 atoms per Zarr v3 shard file!

    def make_1d(name, dtype, size=total_atoms):
        sz = max(1, size)
        ic = min(inner_chunk, sz)
        sc = max(ic, (min(shard_size, max(ic, ((sz + ic - 1) // ic) * ic)) // ic) * ic)
        return root.create_array(
            name=name,
            shape=(sz,),
            chunks=(ic,),
            shards=(sc,),
            dtype=dtype,
            compressors=ZstdCodec(level=3),
        )

    arr_entry_id = make_1d("entry_id", np.int32)
    arr_atom_id = make_1d("atom_id", np.int32)
    arr_x = make_1d("Cartn_x", np.float64)
    arr_y = make_1d("Cartn_y", np.float64)
    arr_z = make_1d("Cartn_z", np.float64)
    arr_occ = make_1d("occupancy", np.float64)
    arr_b = make_1d("B_iso_or_equiv", np.float64)
    arr_lseq = make_1d("label_seq_id", np.int32)
    arr_aseq = make_1d("auth_seq_id", np.int32)
    arr_model = make_1d("pdbx_PDB_model_num", np.int16)
    arr_role = make_1d("atom_role", np.uint8)
    arr_morton = make_1d("morton3d", np.uint64)
    # Dictionary-coded integer arrays for ALL remaining categorical atom columns (full 21-col lossless Q4a parity!)
    arr_grp = make_1d("group_PDB_id", np.uint8)
    arr_elem = make_1d("type_symbol_id", np.uint16)
    arr_latom = make_1d("label_atom_id_code", np.uint16)
    arr_lalt = make_1d("label_alt_id_code", np.uint16)
    arr_lcomp = make_1d("label_comp_id_code", np.uint16)
    arr_lasym = make_1d("label_asym_id_code", np.uint32)
    arr_lent = make_1d("label_entity_id_code", np.uint16)
    arr_ins = make_1d("pdbx_PDB_ins_code_id", np.uint16)
    arr_chg = make_1d("pdbx_formal_charge", np.int16)
    arr_acomp = make_1d("auth_comp_id_code", np.uint16)
    arr_aasym = make_1d("auth_asym_id_code", np.uint32)
    arr_aatom = make_1d("auth_atom_id_code", np.uint16)

    vocabs = {
        "group_PDB": {}, "type_symbol": {}, "label_atom_id": {}, "label_alt_id": {},
        "label_comp_id": {}, "label_asym_id": {}, "label_entity_id": {},
        "pdbx_PDB_ins_code": {}, "auth_comp_id": {}, "auth_asym_id": {}, "auth_atom_id": {},
    }

    def encode_vocab(str_arr, vname, dtype):
        v = vocabs[vname]
        # PyArrow dictionary_encode is pure C++ -> blazing fast! Fill nulls with "" sentinel
        arr_single = str_arr.combine_chunks() if hasattr(str_arr, "combine_chunks") else str_arr
        d_arr = arr_single.fill_null("").dictionary_encode()
        dict_vals = d_arr.dictionary.to_pylist()
        remap = np.empty(len(dict_vals), dtype=dtype)
        for i, s in enumerate(dict_vals):
            if s not in v:
                v[s] = len(v)
            remap[i] = v[s]
        idx = d_arr.indices.to_numpy(zero_copy_only=False)
        return remap[idx]

    # CSR entry offsets aligned with entries_df order
    n_ent = len(entries_df)
    eid_to_pos = {int(eid): i for i, eid in enumerate(entries_df["entry_id"].values)}
    entry_counts = np.zeros(n_ent, dtype=np.int64)

    cursor = 0
    for p in atom_parts:
        tbl = pq.read_table(str(p))
        nr = tbl.num_rows
        if nr == 0:
            continue
        eids = tbl["entry_id"].to_numpy()
        arr_entry_id[cursor:cursor + nr] = eids
        arr_atom_id[cursor:cursor + nr] = tbl["atom_id"].to_numpy()
        arr_x[cursor:cursor + nr] = tbl["Cartn_x"].to_numpy()
        arr_y[cursor:cursor + nr] = tbl["Cartn_y"].to_numpy()
        arr_z[cursor:cursor + nr] = tbl["Cartn_z"].to_numpy()
        arr_occ[cursor:cursor + nr] = tbl["occupancy"].to_numpy()
        arr_b[cursor:cursor + nr] = tbl["B_iso_or_equiv"].to_numpy()
        lseq = tbl["label_seq_id"].fill_null(-1).to_numpy()
        arr_lseq[cursor:cursor + nr] = lseq
        arr_aseq[cursor:cursor + nr] = tbl["auth_seq_id"].to_numpy()
        arr_model[cursor:cursor + nr] = tbl["pdbx_PDB_model_num"].to_numpy()
        arr_role[cursor:cursor + nr] = tbl["atom_role"].to_numpy()
        arr_morton[cursor:cursor + nr] = tbl["morton3d"].to_numpy()
        arr_chg[cursor:cursor + nr] = tbl["pdbx_formal_charge"].fill_null(-32768).to_numpy()
        arr_grp[cursor:cursor + nr] = encode_vocab(tbl["group_PDB"], "group_PDB", np.uint8)
        arr_elem[cursor:cursor + nr] = encode_vocab(tbl["type_symbol"], "type_symbol", np.uint16)
        arr_latom[cursor:cursor + nr] = encode_vocab(tbl["label_atom_id"], "label_atom_id", np.uint16)
        arr_lalt[cursor:cursor + nr] = encode_vocab(tbl["label_alt_id"], "label_alt_id", np.uint16)
        arr_lcomp[cursor:cursor + nr] = encode_vocab(tbl["label_comp_id"], "label_comp_id", np.uint16)
        arr_lasym[cursor:cursor + nr] = encode_vocab(tbl["label_asym_id"], "label_asym_id", np.uint32)
        arr_lent[cursor:cursor + nr] = encode_vocab(tbl["label_entity_id"], "label_entity_id", np.uint16)
        arr_ins[cursor:cursor + nr] = encode_vocab(tbl["pdbx_PDB_ins_code"], "pdbx_PDB_ins_code", np.uint16)
        arr_acomp[cursor:cursor + nr] = encode_vocab(tbl["auth_comp_id"], "auth_comp_id", np.uint16)
        arr_aasym[cursor:cursor + nr] = encode_vocab(tbl["auth_asym_id"], "auth_asym_id", np.uint32)
        arr_aatom[cursor:cursor + nr] = encode_vocab(tbl["auth_atom_id"], "auth_atom_id", np.uint16)

        # Accumulate per-entry counts for CSR offsets
        uniq_e, cnts = np.unique(eids, return_counts=True)
        for ue, c in zip(uniq_e, cnts):
            pos = eid_to_pos.get(int(ue))
            if pos is not None:
                entry_counts[pos] += int(c)

        cursor += nr

    # Also store decoupled cold anisotrop subgroup for Q5 full parity!
    aniso_parts = sorted(Path(parquet_in, "anisotrop").glob("part_*.parquet"))
    total_aniso = int(sum(pq.read_metadata(str(p)).num_rows for p in aniso_parts)) if aniso_parts else 0
    if total_aniso > 0:
        ag = root.create_group("anisotrop")
        def make_aniso_1d(name, dtype):
            ic = min(inner_chunk, total_aniso)
            sc = max(ic, (min(shard_size, total_aniso) // ic) * ic)
            return ag.create_array(
                name=name, shape=(total_aniso,), chunks=(ic,), shards=(sc,), dtype=dtype,
                compressors=ZstdCodec(level=3),
            )
        an_eid = make_aniso_1d("entry_id", np.int32)
        an_aid = make_aniso_1d("atom_id", np.int32)
        an_u = {k: make_aniso_1d(k, np.float64) for k in ("u11", "u22", "u33", "u12", "u13", "u23")}
        an_counts = np.zeros(n_ent, dtype=np.int64)
        ac = 0
        for p in aniso_parts:
            at = pq.read_table(str(p))
            nr = at.num_rows
            if nr == 0:
                continue
            ae = at["entry_id"].to_numpy()
            an_eid[ac:ac + nr] = ae
            an_aid[ac:ac + nr] = at["atom_id"].to_numpy()
            for k in ("u11", "u22", "u33", "u12", "u13", "u23"):
                an_u[k][ac:ac + nr] = at[k].to_numpy()
            ue, cnts = np.unique(ae, return_counts=True)
            for u, c in zip(ue, cnts):
                pos = eid_to_pos.get(int(u))
                if pos is not None:
                    an_counts[pos] += int(c)
            ac += nr
        an_off = np.zeros(n_ent + 1, dtype=np.int64)
        np.cumsum(an_counts, out=an_off[1:])
        ag.create_array("entry_csr_offsets", data=an_off, compressors=ZstdCodec(level=3))

    offsets = np.zeros(n_ent + 1, dtype=np.int64)
    np.cumsum(entry_counts, out=offsets[1:])
    root.create_array("entry_csr_offsets", data=offsets, compressors=ZstdCodec(level=3))
    root.create_array("entry_ids", data=entries_df["entry_id"].values.astype(np.int32), compressors=ZstdCodec(level=3))

    # Store vocabularies + pdb_id mapping as metadata JSON
    meta = {
        "n_entries": n_ent,
        "total_atoms": total_atoms,
        "pdb_ids": entries_df["pdb_id"].tolist(),
        "vocabs": vocabs,
    }
    with open(os.path.join(out_dir, "csr_metadata.json"), "w") as f:
        json.dump(meta, f)

    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    wall = time.time() - t0
    cpu_hrs = ((ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)) / 3600.0
    disk_b = dir_size_bytes(out_dir)
    return {
        "engine": "zarr_v3",
        "entries": n_ent,
        "total_atoms": total_atoms,
        "wall_sec_from_parquet": round(wall, 3),
        "cpu_core_hrs_from_parquet": round(cpu_hrs, 4),
        "disk_bytes": disk_b,
        "peak_rss_mb": round(ru1.ru_maxrss / 1024.0, 1),
    }


def _wds_worker(args):
    shard_idx, part_paths, out_dir, elig_set, meta_by_pdb, sym_by_pdb = args
    tar_path = os.path.join(out_dir, f"train_{shard_idx:05d}.tar")
    bb_map = {"N": 0, "CA": 1, "C": 2, "O": 3}
    n_samples = 0
    with tarfile.open(tar_path, "w") as tf:
        def add_bytes(name: str, payload: bytes):
            ti = tarfile.TarInfo(name=name)
            ti.size = len(payload)
            tf.addfile(ti, io.BytesIO(payload))

        for p in part_paths:
            tbl = pq.read_table(
                str(p),
                columns=["pdb_id", "group_PDB", "label_atom_id", "label_asym_id", "label_seq_id", "label_comp_id",
                         "Cartn_x", "Cartn_y", "Cartn_z", "pdbx_PDB_model_num", "atom_role"],
            )
            df = tbl.to_pandas()
            df = df[(df["pdb_id"].isin(elig_set)) & (df["pdbx_PDB_model_num"] == 1)]
            if len(df) == 0:
                continue
            for pid, g in df.groupby("pdb_id", sort=False):
                bb = g[(g["group_PDB"] == "ATOM") & (g["label_atom_id"].isin(["N", "CA", "C", "O"]))]
                if len(bb) == 0:
                    continue
                res_keys = list(dict.fromkeys(zip(bb["label_asym_id"].values, bb["label_seq_id"].values)))
                r2i = {k: i for i, k in enumerate(res_keys)}
                coords = np.full((len(res_keys), 4, 3), np.nan, dtype=np.float32)
                for las, lsq, lat, x, y, z in zip(
                    bb["label_asym_id"].values, bb["label_seq_id"].values, bb["label_atom_id"].values,
                    bb["Cartn_x"].values, bb["Cartn_y"].values, bb["Cartn_z"].values
                ):
                    ri = r2i[(las, lsq)]
                    ai = bb_map[lat]
                    coords[ri, ai, 0] = x
                    coords[ri, ai, 1] = y
                    coords[ri, ai, 2] = z

                het = g[g["atom_role"] == 3]
                if len(het) > 0:
                    het_xyz = np.stack([het["Cartn_x"].values, het["Cartn_y"].values, het["Cartn_z"].values], axis=1).astype(np.float32)
                else:
                    het_xyz = np.zeros((0, 3), dtype=np.float32)

                bb_buf = io.BytesIO()
                np.save(bb_buf, coords)
                add_bytes(f"{pid}.bb.npy", bb_buf.getvalue())

                het_buf = io.BytesIO()
                np.save(het_buf, het_xyz)
                add_bytes(f"{pid}.het.npy", het_buf.getvalue())

                m_obj = dict(meta_by_pdb[pid])
                m_obj["n_bb_residues"] = len(res_keys)
                m_obj["n_het_atoms"] = int(len(het_xyz))
                m_obj["sym_ops_asm1"] = sym_by_pdb.get(pid, [])
                add_bytes(f"{pid}.meta.json", json.dumps(m_obj).encode("utf-8"))
                n_samples += 1
    if n_samples == 0 and os.path.exists(tar_path):
        os.unlink(tar_path)
    return n_samples


def build_webdataset(parquet_in: str, out_dir: str, shard_mb: int = 256, workers: int = 32):
    """
    Build sharded .tar WebDataset training shards in parallel over curated ML1-ML3 structural-AI
    eligible complexes (method in X-RAY/EM, resolution <= 3.5).
    """
    import concurrent.futures as cf
    t0 = time.time()
    ru0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    entries_df = pq.read_table(os.path.join(parquet_in, "entries.parquet")).to_pandas()
    elig = entries_df[
        (entries_df["has_protein"] == True)
        & (entries_df["method"].isin(["X-RAY", "EM"]))
        & ((entries_df["resolution"].isna()) | (entries_df["resolution"] <= 3.5))
    ]
    elig_set = set(elig["pdb_id"].tolist())
    meta_by_pdb = {
        r.pdb_id: {
            "entry_id": int(r.entry_id),
            "pdb_id": str(r.pdb_id),
            "method": str(r.method),
            "resolution": None if np.isnan(r.resolution) else float(r.resolution),
            "modality": str(r.modality),
            "n_chains": int(r.n_chains),
            "n_residues": int(r.n_residues),
        }
        for r in elig.itertuples(index=False)
    }

    sym_df = pq.read_table(os.path.join(parquet_in, "symmetry_ops.parquet")).to_pandas()
    sym_df = sym_df[(sym_df["pdb_id"].isin(elig_set)) & (sym_df["assembly_idx"] == 1)]
    sym_by_pdb = {}
    for pid, grp in sym_df.groupby("pdb_id", sort=False):
        sym_by_pdb[pid] = grp[["instance_idx", "label_asym_id", "r00", "r01", "r02", "r10", "r11", "r12", "r20", "r21", "r22", "t0", "t1", "t2"]].to_dict(orient="records")

    atom_parts = sorted(Path(parquet_in, "atoms").glob("part_*.parquet"))
    # Group parts into ~target_shards balanced chunks (each -> 1 .tar shard)
    n_shards = min(len(atom_parts), max(1, (len(elig_set) + 2999) // 3000))
    groups = [[] for _ in range(n_shards)]
    for i, p in enumerate(atom_parts):
        groups[i % n_shards].append(str(p))

    tasks = []
    for si, gparts in enumerate(groups):
        if not gparts:
            continue
        tasks.append((si, gparts, out_dir, elig_set, meta_by_pdb, sym_by_pdb))

    n_samples = 0
    with cf.ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
        for ns in ex.map(_wds_worker, tasks):
            n_samples += ns

    ru1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    wall = time.time() - t0
    cpu_hrs = ((ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)) / 3600.0
    disk_b = dir_size_bytes(out_dir)
    n_tar = len(list(Path(out_dir).glob("train_*.tar")))
    return {
        "engine": "webdataset",
        "samples": n_samples,
        "shards": n_tar,
        "wall_sec_from_parquet": round(wall, 3),
        "cpu_core_hrs_from_parquet": round(cpu_hrs, 4),
        "disk_bytes": disk_b,
        "peak_rss_mb": round(max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, ru1.ru_maxrss) / 1024.0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet-in", required=True)
    ap.add_argument("--zarr-out", required=True)
    ap.add_argument("--wds-out", required=True)
    ap.add_argument("--skip-zarr", action="store_true")
    ap.add_argument("--skip-wds", action="store_true")
    ap.add_argument("--metrics-json", required=True)
    args = ap.parse_args()

    out = {}
    if not args.skip_zarr:
        out["zarr_v3"] = build_zarr_v3(args.parquet_in, args.zarr_out)
    if not args.skip_wds:
        out["webdataset"] = build_webdataset(args.parquet_in, args.wds_out)

    os.makedirs(os.path.dirname(args.metrics_json), exist_ok=True)
    with open(args.metrics_json, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
