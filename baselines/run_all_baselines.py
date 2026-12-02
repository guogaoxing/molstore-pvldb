#!/usr/bin/env python3
"""
Master Stage 2 Baseline Orchestrator for PDBBench (PVLDB Vol. 20).
Builds all 10 competing baselines at slice_1pct, slice_10pct, and slice_100pct
(plus slice_5pct for PostGIS transparent 1%/5%/10% scaling curve) and records
unified build_metrics.json with exact wall time, CPU-core-hrs, peak RSS, and disk bytes.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = os.environ.get("PDBBENCH_BASE", "/n1_ssd3/users/gaoxing.guo/pdb_pvldb")
CORPUS = os.environ.get("PDBBENCH_SOURCE_PDB", "/n1_ssd2/share/data/pdb/cif_all_260510")
MANIFEST = f"{ROOT}/manifests/corpus_manifest.parquet"
EMB_NPY = f"{ROOT}/manifests/q11_embeddings_253k.npy"
ENGINES = f"{ROOT}/engines"
ENV_ROOT = os.environ.get("PDBBENCH_ENV", f"{ROOT}/env")
PY = os.environ.get("PDBBENCH_PYTHON", sys.executable)
SCRIPTS = Path(__file__).resolve().parent


def check_disk_headroom_gb(min_free_gb: int = 750):
    os.makedirs(ROOT, exist_ok=True)
    st = os.statvfs(ROOT)
    free_gb = (st.f_bavail * st.f_frsize) / (1024 ** 3)
    used_gb = ((st.f_blocks - st.f_bfree) * st.f_frsize) / (1024 ** 3)
    print(f"[DISK CHECK {ROOT}] Used={used_gb:.1f} GiB, Free={free_gb:.1f} GiB ({free_gb*1.07374:.1f} GB dec, min={min_free_gb} GiB)")
    if free_gb < min_free_gb:
        raise RuntimeError(f"SAFETY STOP: {ROOT} free space {free_gb:.1f} GiB < {min_free_gb} GiB!")
    return free_gb


def run_cmd(cmd, desc=""):
    print(f"\n>>> [{desc}] {' '.join(cmd)}")
    t0 = time.time()
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {desc}")
    print(f"<<< [{desc}] finished in {time.time() - t0:.2f}s")


def compile_cpp_tools():
    bin_dir = SCRIPTS / "bin"
    bin_dir.mkdir(exist_ok=True)

    # 1. build_zstd_sharded
    zstd_bin = bin_dir / "build_zstd_sharded"
    run_cmd([
        "g++", "-std=c++20", "-O3", "-march=native", "-pthread",
        str(SCRIPTS / "build_zstd_sharded.cpp"),
        f"-I{ENV_ROOT}/py312/include",
        f"-L{ENV_ROOT}/py312/lib", f"-Wl,-rpath,{ENV_ROOT}/py312/lib",
        "-lzstd", "-o", str(zstd_bin),
    ], "Compile build_zstd_sharded")

    # 2. _fast_cif_extract.so (PyBind11)
    py_inc = subprocess.check_output([PY, "-m", "pybind11", "--includes"], text=True).strip().split()
    ext_suf = subprocess.check_output(
        [PY, "-c", "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))"], text=True
    ).strip()
    so_out = SCRIPTS / f"_fast_cif_extract{ext_suf}"
    run_cmd(
        ["g++", "-std=c++20", "-O3", "-march=native", "-shared", "-fPIC"]
        + py_inc
        + [str(SCRIPTS / "fast_cif_extract.cpp"), "-o", str(so_out)],
        "Compile _fast_cif_extract PyBind11 module",
    )
    return str(zstd_bin)


def write_raw_mmcif_pointer(slice_name: str, sub_df):
    out_dir = Path(ENGINES, "raw_mmcif", slice_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    asym_b = int(sub_df["asym_bytes"].sum())
    asm_b = int(sub_df["assembly_total_bytes"].sum())
    ptr = {
        "engine": "raw_mmcif",
        "slice": slice_name,
        "read_only_corpus_root": CORPUS,
        "manifest_path": MANIFEST,
        "entries": int(len(sub_df)),
        "asym_files": int(len(sub_df)),
        "assembly_files": int(sub_df["n_assemblies"].sum()),
        "asym_bytes": asym_b,
        "assembly_bytes": asm_b,
        "total_disk_bytes": asym_b + asm_b,
        "wall_sec": 0.0,
        "cpu_core_hrs": 0.0,
        "peak_rss_mb": 0.0,
    }
    with open(out_dir / "manifest_pointer.json", "w") as f:
        json.dump(ptr, f, indent=2)
    return ptr


def run_zstd_sharded(zstd_bin: str, slice_name: str, sub_df, threads: int = 96):
    out_dir = Path(ENGINES, "zstd_sharded", slice_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    asym_list = out_dir / "_asym_list.tsv"
    asm_list = out_dir / "_asm_list.tsv"

    with open(asym_list, "w") as f:
        for r in sub_df.itertuples(index=False):
            fp = f"{CORPUS}/unfiltered_asym_mmcifs/{r.asym_rel_path}"
            f.write(f"{r.pdb_id}\t{r.pdb_id}\t{fp}\t{int(r.asym_bytes)}\n")

    with open(asm_list, "w") as f:
        for r in sub_df.itertuples(index=False):
            rels = r.assembly_rel_paths
            if rels is None or len(rels) == 0:
                continue
            avg_b = max(1, int(r.assembly_total_bytes) // len(rels))
            for rel in rels:
                item_id = os.path.basename(rel).replace(".cif", "")
                fp = f"{CORPUS}/unfiltered_assembly_mmcifs/{rel}"
                f.write(f"{r.pdb_id}\t{item_id}\t{fp}\t{avg_b}\n")

    res_asym = json.loads(subprocess.check_output(
        [zstd_bin, str(asym_list), str(out_dir), "asym", str(threads), "3", "256"], text=True
    ).strip().splitlines()[-1])

    res_asm = json.loads(subprocess.check_output(
        [zstd_bin, str(asm_list), str(out_dir), "asm", str(threads), "3", "256"], text=True
    ).strip().splitlines()[-1])

    # Convert TSV byte-offset indices to Parquet for fast lookup
    import pandas as pd
    for pfx in ["asym", "asm"]:
        tsv = out_dir / f"{pfx}_index.tsv"
        if tsv.exists():
            idf = pd.read_csv(tsv, sep="\t")
            pq.write_table(pa.Table.from_pandas(idf, preserve_index=False), str(out_dir / f"{pfx}_index.parquet"), compression="zstd")
            tsv.unlink()
    asym_list.unlink(missing_ok=True)
    asm_list.unlink(missing_ok=True)

    tot_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
    metrics = {
        "engine": "zstd_sharded",
        "slice": slice_name,
        "asym": res_asym,
        "assembly": res_asm,
        "wall_sec": round(res_asym["wall_sec"] + res_asm["wall_sec"], 3),
        "cpu_core_hrs": round(res_asym["cpu_core_hrs"] + res_asm["cpu_core_hrs"], 4),
        "peak_rss_mb": round(max(res_asym["peak_rss_mb"], res_asm["peak_rss_mb"]), 1),
        "disk_bytes": tot_bytes,
    }
    with open(out_dir / "build_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def run_bcif(bcif_bin: str, slice_name: str, sub_df, include_assembly: bool, threads: int = 96):
    out_dir = Path(ENGINES, "bcif", slice_name)
    out_dir.mkdir(parents=True, exist_ok=True)

    asym_list = out_dir / "_asym_jobs.tsv"
    with open(asym_list, "w") as f:
        for r in sub_df.itertuples(index=False):
            fp = f"{CORPUS}/unfiltered_asym_mmcifs/{r.asym_rel_path}"
            aud = "1" if bool(r.is_high_prec_5_6dec) else "0"
            f.write(f"{r.pdb_id}\t{r.asym_rel_path}\t{fp}\t{int(r.asym_bytes)}\t{aud}\n")

    audit_path = out_dir / "bcif_precision_audit.json"
    res_asym = json.loads(subprocess.check_output(
        [bcif_bin, str(asym_list), str(out_dir / "asym"), str(threads), str(audit_path)], text=True
    ).strip().splitlines()[-1])
    asym_list.unlink(missing_ok=True)

    res_asm = None
    if include_assembly:
        asm_list = out_dir / "_asm_jobs.tsv"
        with open(asm_list, "w") as f:
            for r in sub_df.itertuples(index=False):
                rels = r.assembly_rel_paths
                if rels is None or len(rels) == 0:
                    continue
                avg_b = max(1, int(r.assembly_total_bytes) // len(rels))
                for rel in rels:
                    fp = f"{CORPUS}/unfiltered_assembly_mmcifs/{rel}"
                    f.write(f"{r.pdb_id}\t{rel}\t{fp}\t{avg_b}\t0\n")
        res_asm = json.loads(subprocess.check_output(
            [bcif_bin, str(asm_list), str(out_dir / "assembly"), str(threads)], text=True
        ).strip().splitlines()[-1])
        asm_list.unlink(missing_ok=True)

    tot_bytes = sum(p.stat().st_size for p in out_dir.rglob("*.bcif"))
    metrics = {
        "engine": "bcif",
        "slice": slice_name,
        "asym": res_asym,
        "assembly": res_asm,
        "wall_sec": round(res_asym["wall_sec"] + (res_asm["wall_sec"] if res_asm else 0.0), 3),
        "cpu_core_hrs": round(res_asym["cpu_core_hrs"] + (res_asm["cpu_core_hrs"] if res_asm else 0.0), 4),
        "peak_rss_mb": round(max(res_asym["peak_rss_mb"], res_asm["peak_rss_mb"] if res_asm else 0.0), 1),
        "disk_bytes": tot_bytes,
        "precision_audit_file": str(audit_path),
    }
    with open(out_dir / "build_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def load_or_init_master_metrics():
    p = Path(ENGINES, "build_metrics.json")
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return {"slices": {}}


def save_master_metrics(m):
    p = Path(ENGINES, "build_metrics.json")
    with open(p, "w") as f:
        json.dump(m, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slice", required=True, choices=["slice_1pct", "slice_5pct", "slice_10pct", "slice_100pct"])
    ap.add_argument("--engines", default="all", help="Comma-separated list or 'all'")
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--resume", action="store_true", help="Skip engines already recorded with valid disk_bytes in build_metrics.json")
    args = ap.parse_args()

    wanted = set(args.engines.split(",")) if args.engines != "all" else {
        "raw_mmcif", "zstd_sharded", "bcif", "parquet", "vortex", "lance", "clickhouse", "postgis", "zarr_wds"
    }
    if args.slice == "slice_5pct" and args.engines == "all":
        # 5% slice is specifically for PostGIS transparent 1%/5%/10% scale curve (+ parquet source)
        wanted = {"parquet", "postgis"}
    if args.slice == "slice_100pct" and "postgis" in wanted:
        # PostGIS scale policy: 1%/5%/10% transparent scale curve on zp-nc01:/n1_ssd3
        wanted.discard("postgis")

    check_disk_headroom_gb(750)
    zstd_bin = compile_cpp_tools()

    df = pq.read_table(MANIFEST).to_pandas()
    sub_df = df[df[args.slice]].sort_values("entry_id").reset_index(drop=True)
    master = load_or_init_master_metrics()
    master["slices"].setdefault(args.slice, {})
    s_metrics = master["slices"][args.slice]

    if args.resume:
        def _done(k):
            v = s_metrics.get(k)
            return isinstance(v, dict) and (v.get("disk_bytes", 0) > 0 or v.get("db_total_bytes", 0) > 0 or v.get("total_disk_bytes", 0) > 0)
        for eng in list(wanted):
            if eng == "parquet" and _done("parquet_naive") and (args.slice == "slice_5pct" or _done("parquet_expert")):
                print(f"[RESUME] Skipping already-completed parquet ({args.slice})")
                wanted.discard("parquet")
            elif eng == "zarr_wds" and _done("zarr_v3") and _done("webdataset"):
                print(f"[RESUME] Skipping already-completed zarr_wds ({args.slice})")
                wanted.discard("zarr_wds")
            elif _done(eng):
                print(f"[RESUME] Skipping already-completed {eng} ({args.slice})")
                wanted.discard(eng)

    # 1. raw_mmcif
    if "raw_mmcif" in wanted:
        s_metrics["raw_mmcif"] = write_raw_mmcif_pointer(args.slice, sub_df)
        save_master_metrics(master)

    # 2. parquet_naive & parquet_expert (foundation for columnar/DB engines!)
    pq_naive_dir = f"{ROOT}/tmp_cache/pq_5pct_tmp" if args.slice == "slice_5pct" else f"{ENGINES}/parquet_naive/{args.slice}"
    pq_expert_dir = f"{ENGINES}/parquet_expert/{args.slice}"
    if "parquet" in wanted:
        check_disk_headroom_gb(750)
        pq_mjson = f"{pq_naive_dir}/build_metrics.json"
        cmd = [
            PY, str(SCRIPTS / "build_parquet.py"),
            "--manifest", MANIFEST,
            "--corpus-root", CORPUS,
            "--slice", args.slice,
            "--naive-out", pq_naive_dir,
            "--expert-out", pq_expert_dir,
            "--workers", str(args.workers),
            "--metrics-json", pq_mjson,
        ]
        if args.slice == "slice_5pct":
            cmd.extend(["--skip-assembly", "--skip-expert"])
        run_cmd(cmd, f"Build parquet_naive & parquet_expert ({args.slice})")
        if args.slice != "slice_5pct":
            with open(pq_mjson) as f:
                pm = json.load(f)
            s_metrics["parquet_naive"] = pm["parquet_naive"]
            s_metrics["parquet_expert"] = pm["parquet_expert"]
            save_master_metrics(master)

    # 3. zstd_sharded (100% asym + 100% assembly)
    if "zstd_sharded" in wanted:
        check_disk_headroom_gb(750)
        s_metrics["zstd_sharded"] = run_zstd_sharded(zstd_bin, args.slice, sub_df, threads=min(96, args.workers + 32))
        save_master_metrics(master)

    # 4. bcif (100% asym + 10% assembly; official RCSB BinaryCIF v0.3.0 via gemmi+biotite)
    if "bcif" in wanted:
        check_disk_headroom_gb(750)
        bcif_dir = f"{ENGINES}/bcif/{args.slice}"
        bcif_mjson = f"{bcif_dir}/build_metrics.json"
        cmd = [
            PY, str(SCRIPTS / "build_bcif.py"),
            "--manifest", MANIFEST,
            "--corpus-root", CORPUS,
            "--slice", args.slice,
            "--out-dir", bcif_dir,
            "--workers", str(args.workers),
            "--metrics-json", bcif_mjson,
        ]
        if args.slice in ("slice_1pct", "slice_10pct"):
            cmd.append("--include-assembly")
        run_cmd(cmd, f"Build bcif ({args.slice})")
        with open(bcif_mjson) as f:
            s_metrics["bcif"] = json.load(f)
        save_master_metrics(master)

    # 5. vortex (100% asym + 100% assembly)
    if "vortex" in wanted:
        check_disk_headroom_gb(750)
        vx_dir = f"{ENGINES}/vortex/{args.slice}"
        vx_mjson = f"{vx_dir}/build_metrics.json"
        run_cmd([
            PY, str(SCRIPTS / "build_vortex.py"),
            "--parquet-in", pq_naive_dir,
            "--out-dir", vx_dir,
            "--workers", str(min(32, args.workers)),
            "--metrics-json", vx_mjson,
        ], f"Build vortex ({args.slice})")
        with open(vx_mjson) as f:
            s_metrics["vortex"] = json.load(f)
        save_master_metrics(master)

    # 6. lance (100% asym + scalar B-tree/bitmap + IVF-PQ ANN)
    if "lance" in wanted:
        check_disk_headroom_gb(750)
        ln_dir = f"{ENGINES}/lance/{args.slice}"
        ln_mjson = f"{ln_dir}/build_metrics.json"
        run_cmd([
            PY, str(SCRIPTS / "build_lance.py"),
            "--parquet-in", pq_naive_dir,
            "--embeddings-npy", EMB_NPY,
            "--out-dir", ln_dir,
            "--metrics-json", ln_mjson,
        ], f"Build lance ({args.slice})")
        with open(ln_mjson) as f:
            s_metrics["lance"] = json.load(f)
        save_master_metrics(master)

    # 7. clickhouse (100% asym + 100% assembly)
    if "clickhouse" in wanted:
        check_disk_headroom_gb(750)
        ch_dir = f"{ENGINES}/clickhouse/{args.slice}"
        ch_mjson = f"{ch_dir}/build_metrics.json"
        run_cmd([
            PY, str(SCRIPTS / "build_clickhouse.py"),
            "--parquet-in", pq_naive_dir,
            "--out-dir", ch_dir,
            "--threads", str(args.workers),
            "--metrics-json", ch_mjson,
        ], f"Build clickhouse ({args.slice})")
        with open(ch_mjson) as f:
            s_metrics["clickhouse"] = json.load(f)
        save_master_metrics(master)

    # 8. zarr_v3 + webdataset
    if "zarr_wds" in wanted:
        check_disk_headroom_gb(750)
        zr_dir = f"{ENGINES}/zarr_v3/{args.slice}"
        wds_dir = f"{ENGINES}/webdataset/{args.slice}"
        zw_mjson = f"{ENGINES}/zarr_v3/{args.slice}_metrics.json"
        run_cmd([
            PY, str(SCRIPTS / "build_zarr_wds.py"),
            "--parquet-in", pq_naive_dir,
            "--zarr-out", zr_dir,
            "--wds-out", wds_dir,
            "--metrics-json", zw_mjson,
        ], f"Build zarr_v3 & webdataset ({args.slice})")
        with open(zw_mjson) as f:
            zwm = json.load(f)
        s_metrics["zarr_v3"] = zwm.get("zarr_v3")
        s_metrics["webdataset"] = zwm.get("webdataset")
        save_master_metrics(master)

    # 9. postgis (1%, 5%, 10% scale curve)
    if "postgis" in wanted and args.slice in ("slice_1pct", "slice_5pct", "slice_10pct"):
        check_disk_headroom_gb(750)
        pg_mjson = f"{ENGINES}/postgis_{args.slice}_metrics.json"
        run_cmd([
            PY, str(SCRIPTS / "build_postgis.py"),
            "--slice", args.slice,
            "--parquet-in", pq_naive_dir,
            "--embeddings-npy", EMB_NPY,
            "--workers", "16",
            "--metrics-json", pg_mjson,
        ], f"Build postgis ({args.slice})")
        with open(pg_mjson) as f:
            s_metrics["postgis"] = json.load(f)
        save_master_metrics(master)
        if args.slice == "slice_5pct" and os.path.isdir(pq_naive_dir):
            print(f"[CLEANUP] Removing temporary 5% staging parquet dir: {pq_naive_dir}")
            shutil.rmtree(pq_naive_dir, ignore_errors=True)

    print(f"\n=== ALL REQUESTED BASELINES FOR {args.slice} COMPLETE ===")
    check_disk_headroom_gb(750)


if __name__ == "__main__":
    main()
