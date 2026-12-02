#!/usr/bin/env python3
"""
Baseline #3: Official RCSB/wwPDB BinaryCIF v0.3.0 (.bcif) builder + exact precision-loss audit.
Uses C++ gemmi.cif.read_file() + vectorized NumPy column extraction + official biotite 2.0
BinaryCIFFile with standard RCSB BinaryCIF encodings:
  - Cartn_x, Cartn_y, Cartn_z: FixedPoint(1000) -> Delta -> IntegerPacking(byte_count=2) -> ByteArray
  - B_iso_or_equiv, occupancy: FixedPoint(100)  -> Delta -> IntegerPacking(byte_count=2) -> ByteArray
  - id, label_seq_id, auth_seq_id: Delta -> IntegerPacking(byte_count=2) -> ByteArray
  - pdbx_PDB_model_num: RunLength -> ByteArray
  - String columns: StringArrayEncoding()
Records exact coordinate & B-factor precision drift vs lossless IEEE-754 double mmCIF across
ALL high-precision (5-6 decimal) entries in the slice into bcif_precision_audit.json.
"""
import argparse
import concurrent.futures as cf
import gzip
import io
import json
import os
import resource
import time

import biotite.structure.io.pdbx as pdbx
from biotite.structure.io.pdbx.encoding import (
    ByteArrayEncoding,
    DeltaEncoding,
    FixedPointEncoding,
    IntegerPackingEncoding,
    RunLengthEncoding,
    StringArrayEncoding,
)
import gemmi
import numpy as np
import pyarrow.parquet as pq

COORD_COLS = {"Cartn_x", "Cartn_y", "Cartn_z"}
BFAC_COLS = {"B_iso_or_equiv", "occupancy"}
INT_COLS = {"id", "label_seq_id", "auth_seq_id"}
KEEP_CATS = {
    "entry", "exptl", "refine", "em_3d_reconstruction", "reflns",
    "pdbx_audit_revision_history", "pdbx_database_status",
    "entity", "entity_poly", "pdbx_struct_mod_residue",
    "pdbx_struct_oper_list", "pdbx_struct_assembly_gen",
    "atom_site", "atom_site_anisotrop",
}


def _encode_col_vec(cat_name: str, col_name: str, col_list: list):
    col_s = np.array(col_list, dtype=object)
    m1 = (col_s == ".")
    m2 = (col_s == "?")
    has_m = bool(m1.any() or m2.any())
    mask = None
    if has_m:
        mask = np.zeros(len(col_s), dtype=np.uint8)
        mask[m1] = 1
        mask[m2] = 2

    if cat_name == "atom_site" and col_name in COORD_COLS:
        if has_m:
            col_s[m1 | m2] = "0"
        arr = col_s.astype(np.float64)
        enc = [FixedPointEncoding(1000), DeltaEncoding(), IntegerPackingEncoding(byte_count=2), ByteArrayEncoding()]
        return pdbx.BinaryCIFColumn(pdbx.BinaryCIFData(arr, encoding=enc), mask=mask), arr

    if cat_name == "atom_site" and col_name in BFAC_COLS:
        if has_m:
            col_s[m1 | m2] = "0"
        arr = col_s.astype(np.float64)
        enc = [FixedPointEncoding(100), DeltaEncoding(), IntegerPackingEncoding(byte_count=2), ByteArrayEncoding()]
        return pdbx.BinaryCIFColumn(pdbx.BinaryCIFData(arr, encoding=enc), mask=mask), arr

    if cat_name == "atom_site" and col_name in INT_COLS:
        if has_m:
            col_s[m1 | m2] = "0"
        arr = col_s.astype(np.int32)
        enc = [DeltaEncoding(), IntegerPackingEncoding(byte_count=2), ByteArrayEncoding()]
        return pdbx.BinaryCIFColumn(pdbx.BinaryCIFData(arr, encoding=enc), mask=mask), None

    if cat_name == "atom_site" and col_name == "pdbx_PDB_model_num":
        if has_m:
            col_s[m1 | m2] = "1"
        arr = col_s.astype(np.int32)
        enc = [RunLengthEncoding(), ByteArrayEncoding()]
        return pdbx.BinaryCIFColumn(pdbx.BinaryCIFData(arr, encoding=enc), mask=mask), None

    if cat_name == "atom_site_anisotrop" and col_name.startswith("U["):
        if has_m:
            col_s[m1 | m2] = "0"
        arr = col_s.astype(np.float64)
        enc = [FixedPointEncoding(10000), DeltaEncoding(), IntegerPackingEncoding(byte_count=2), ByteArrayEncoding()]
        return pdbx.BinaryCIFColumn(pdbx.BinaryCIFData(arr, encoding=enc), mask=mask), None

    if has_m:
        col_s[m1 | m2] = ""
    # Strip mmCIF quotes on non-atom_site metadata strings; atom_site rarely quoted except nucleic C4'
    if cat_name != "atom_site":
        clean = [gemmi.cif.as_string(v) if (v and (v[0] == "'" or v[0] == '"')) else v for v in col_s.tolist()]
        arr_s = np.array(clean, dtype=str)
    else:
        # Fast strip quotes only if present
        raw_s = col_s.astype(str)
        if col_name in ("label_atom_id", "auth_atom_id"):
            arr_s = np.char.strip(raw_s, "'\"")
        else:
            arr_s = raw_s
    # RCSB BinaryCIF spec: RLE on dictionary-index stream for repetitive polymer/chain/residue columns
    if cat_name == "atom_site" and col_name in (
        "group_PDB", "label_asym_id", "auth_asym_id", "label_entity_id",
        "label_comp_id", "auth_comp_id", "label_alt_id", "pdbx_PDB_ins_code", "pdbx_formal_charge",
    ):
        str_enc = [StringArrayEncoding(data_encoding=[RunLengthEncoding(), ByteArrayEncoding()])]
    else:
        str_enc = [StringArrayEncoding()]
    return pdbx.BinaryCIFColumn(pdbx.BinaryCIFData(arr_s, encoding=str_enc), mask=mask), None


def _convert_one(job):
    pdb_id, in_path, out_path, raw_bytes, audit_prec = job
    try:
        doc = gemmi.cif.read_file(in_path)
        if len(doc) == 0:
            return (0, 0, 0, f"EMPTY:{pdb_id}")
        blk = doc[0]
        cats = {}
        orig_coords = {}

        cat_kv = {}
        cat_loops = {}
        for item in blk:
            if item.pair is not None:
                tag, val = item.pair
                if "." in tag:
                    cn, col = tag[1:].split(".", 1)
                    if cn in KEEP_CATS:
                        cat_kv.setdefault(cn, {})[col] = [val]
            elif item.loop is not None:
                tags = item.loop.tags
                if not tags or "." not in tags[0]:
                    continue
                cn = tags[0][1:].split(".", 1)[0]
                if cn not in KEEP_CATS:
                    continue
                cat_loops[cn] = item.loop

        for cn, kv in cat_kv.items():
            cols = {}
            for col_name, vals in kv.items():
                bc, _ = _encode_col_vec(cn, col_name, vals)
                cols[col_name] = bc
            cats[cn] = pdbx.BinaryCIFCategory(cols)

        for cn, lp in cat_loops.items():
            ncols = lp.width()
            nrows = lp.length()
            if nrows == 0:
                continue
            vals_flat = lp.values
            cols = {}
            for ci, tag in enumerate(lp.tags):
                col_name = tag.split(".", 1)[1]
                col_vals = vals_flat[ci::ncols]
                bc, num_arr = _encode_col_vec(cn, col_name, col_vals)
                cols[col_name] = bc
                if audit_prec and cn == "atom_site" and num_arr is not None and col_name in ("Cartn_x", "Cartn_y", "Cartn_z", "B_iso_or_equiv"):
                    orig_coords[col_name] = num_arr
            cats[cn] = pdbx.BinaryCIFCategory(cols)

        bf = pdbx.BinaryCIFFile()
        bf[blk.name] = pdbx.BinaryCIFBlock(cats)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        # Official RCSB BinaryCIF distribution uses gzip-6 compression (~8-11x vs mmCIF)
        raw_buf = io.BytesIO()
        bf.write(raw_buf)
        raw_bcif_bytes = raw_buf.getvalue()
        gz_bytes = gzip.compress(raw_bcif_bytes, compresslevel=6)
        with open(out_path, "wb") as f_out:
            f_out.write(gz_bytes)
        out_sz = len(gz_bytes)
        raw_bcif_sz = len(raw_bcif_bytes)

        audit = None
        if audit_prec and "Cartn_x" in orig_coords:
            with open(out_path, "rb") as f_in:
                raw_read = f_in.read()
            if raw_read[:2] == b"\x1f\x8b":
                raw_read = gzip.decompress(raw_read)
            bf2 = pdbx.BinaryCIFFile.read(io.BytesIO(raw_read))
            b_as = bf2.block["atom_site"]
            lossy_c = 0
            checked_c = 0
            sum_sq = 0.0
            max_err = 0.0
            for cname in ("Cartn_x", "Cartn_y", "Cartn_z"):
                v0 = orig_coords[cname]
                v1 = b_as[cname].as_array(np.float64)
                diff = np.abs(v0 - v1)
                bad = diff > 1e-12
                checked_c += len(v0)
                nb = int(bad.sum())
                if nb > 0:
                    lossy_c += nb
                    sum_sq += float(np.sum(diff[bad] ** 2))
                    me = float(np.max(diff[bad]))
                    if me > max_err:
                        max_err = me
            lossy_b = 0
            max_berr = 0.0
            if "B_iso_or_equiv" in orig_coords and "B_iso_or_equiv" in b_as:
                bdiff = np.abs(orig_coords["B_iso_or_equiv"] - b_as["B_iso_or_equiv"].as_array(np.float64))
                bbad = bdiff > 1e-12
                lossy_b = int(bbad.sum())
                if lossy_b > 0:
                    max_berr = float(np.max(bdiff[bbad]))
            audit = (pdb_id, checked_c, lossy_c, sum_sq, max_err, lossy_b, max_berr)

        return (1, raw_bytes, out_sz, raw_bcif_sz, audit)
    except Exception as e:
        return (0, 0, 0, 0, f"ERR:{pdb_id}:{e}")


def run_job_batch(jobs, workers, desc):
    # LPT order: largest raw_bytes first!
    jobs.sort(key=lambda x: -x[3])
    t0 = time.time()
    ok = 0
    errs = 0
    raw_b = 0
    out_b = 0
    raw_bcif_b = 0
    aud = {
        "audited_high_prec_entries": 0,
        "lossy_entries": 0,
        "total_coords_checked": 0,
        "lossy_coords": 0,
        "lossy_bfactors": 0,
        "sum_sq_coord_err": 0.0,
        "max_coord_abs_err_angstrom": 0.0,
        "max_bfac_abs_err": 0.0,
        "worst_pdb_id": "",
    }
    with cf.ProcessPoolExecutor(max_workers=workers) as ex:
        # chunksize=1 is CRITICAL with LPT ordering so the top-K mega-complexes run on separate cores!
        for st, rb, ob, rbb, a in ex.map(_convert_one, jobs, chunksize=1):
            if st == 1:
                ok += 1
                raw_b += rb
                out_b += ob
                raw_bcif_b += rbb
                if isinstance(a, tuple):
                    pid, cc, lc, ssq, me, lb, mbe = a
                    aud["audited_high_prec_entries"] += 1
                    aud["total_coords_checked"] += cc
                    aud["lossy_coords"] += lc
                    aud["lossy_bfactors"] += lb
                    aud["sum_sq_coord_err"] += ssq
                    if lc > 0:
                        aud["lossy_entries"] += 1
                    if me > aud["max_coord_abs_err_angstrom"]:
                        aud["max_coord_abs_err_angstrom"] = me
                        aud["worst_pdb_id"] = pid
                    if mbe > aud["max_bfac_abs_err"]:
                        aud["max_bfac_abs_err"] = mbe
            else:
                errs += 1
                if errs <= 10:
                    print(f"[build_bcif:{desc}] {a}")
    wall = time.time() - t0
    if ok == 0 and len(jobs) > 0:
        raise RuntimeError(f"build_bcif:{desc} failed on ALL {len(jobs)} jobs!")
    aud["rmse_on_lossy_coords_angstrom"] = (
        float(np.sqrt(aud["sum_sq_coord_err"] / aud["lossy_coords"])) if aud["lossy_coords"] > 0 else 0.0
    )
    del aud["sum_sq_coord_err"]
    return {
        "files": ok,
        "errors": errs,
        "raw_bytes": raw_b,
        "raw_bcif_bytes": raw_bcif_b,
        "bcif_bytes": out_b,
        "bcif_gz_bytes": out_b,
        "gzip_level": 6,
        "ratio": round(raw_b / max(out_b, 1), 3),
        "ratio_uncompressed": round(raw_b / max(raw_bcif_b, 1), 3),
        "wall_sec": round(wall, 3),
    }, aud


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--corpus-root", required=True)
    ap.add_argument("--slice", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--include-assembly", action="store_true")
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--metrics-json", required=True)
    args = ap.parse_args()

    t0 = time.time()
    ru0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    os.makedirs(args.out_dir, exist_ok=True)

    df = pq.read_table(args.manifest).to_pandas()
    sub = df[df[args.slice]].sort_values("entry_id").reset_index(drop=True)

    asym_jobs = []
    for r in sub.itertuples(index=False):
        in_p = f"{args.corpus_root}/unfiltered_asym_mmcifs/{r.asym_rel_path}"
        out_p = f"{args.out_dir}/asym/{r.asym_rel_path[:-4]}.bcif"
        asym_jobs.append((str(r.pdb_id), in_p, out_p, int(r.asym_bytes), bool(r.is_high_prec_5_6dec)))

    print(f"[build_bcif:{args.slice}] Converting {len(asym_jobs):,} asym entries -> .bcif ({args.workers} workers)...")
    res_asym, aud = run_job_batch(asym_jobs, args.workers, f"{args.slice}_asym")

    audit_path = os.path.join(args.out_dir, "bcif_precision_audit.json")
    with open(audit_path, "w") as f:
        json.dump(aud, f, indent=2)

    res_asm = None
    if args.include_assembly:
        asm_jobs = []
        for r in sub.itertuples(index=False):
            rels = r.assembly_rel_paths
            if rels is None or len(rels) == 0:
                continue
            avg_b = max(1, int(r.assembly_total_bytes) // len(rels))
            for rel in rels:
                in_p = f"{args.corpus_root}/unfiltered_assembly_mmcifs/{rel}"
                out_p = f"{args.out_dir}/assembly/{rel[:-4]}.bcif"
                asm_jobs.append((str(r.pdb_id), in_p, out_p, avg_b, False))
        print(f"[build_bcif:{args.slice}] Converting {len(asm_jobs):,} assembly files -> .bcif ({args.workers} workers)...")
        res_asm, _ = run_job_batch(asm_jobs, args.workers, f"{args.slice}_asm")

    ru1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    wall = time.time() - t0
    cpu_hrs = ((ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)) / 3600.0
    peak_rss = max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, ru1.ru_maxrss) / 1024.0
    tot_bytes = res_asym["bcif_bytes"] + (res_asm["bcif_bytes"] if res_asm else 0)

    metrics = {
        "engine": "bcif",
        "slice": args.slice,
        "asym": res_asym,
        "assembly": res_asm,
        "precision_audit": aud,
        "precision_audit_file": audit_path,
        "wall_sec": round(wall, 3),
        "cpu_core_hrs": round(cpu_hrs, 4),
        "peak_rss_mb": round(peak_rss, 1),
        "disk_bytes": tot_bytes,
    }
    os.makedirs(os.path.dirname(args.metrics_json), exist_ok=True)
    with open(args.metrics_json, "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
