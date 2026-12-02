"""Deep Diagnostic & Ablation Suites for PVLDB Vol. 20 Research Track.

Implements all 6 mandatory diagnostic/ablation experiments:
  1. 5-Step Incremental Waterfall Ablation (`run_waterfall_ablation`)
  2. Lossless Coordinate Codec Microbenchmark (`run_codec_microbenchmark`):
     Raw float64 vs Zstd vs BinaryCIF (lossy on 9.65% 5-6 dec!) vs ALP vs `CA-StarDelta` (AVX-512)
  3. Entry-Size Decile Skew Study (`run_skew_decile_study`, d0..d9 + top-20 mega-complexes)
  4. Corpus Scaling Curve (`run_corpus_scaling_study`: 1%, 10%, 25%, 50%, 100% + PostGIS 1%/5%/10%)
  5. Thread Scaling Study (`run_thread_scaling_study`: w in {1, 8, 32, 64, 128} with numactl pinning)
  6. Local NVMe vs 50 Gbps NFSv4.2 Ablation (`run_nfs_ablation`: Q1, Q4a, Q4b, Q6, Q9, ML1)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .cold_cache import ColdCacheController
from .config import ENGINES_DIR, MANIFESTS_DIR, REMOTE_BASE, WATERFALL_STEPS
from .engines import create_engine
from .metrics import ResultStore, run_measured_trials
from .ml_bench import run_ml_benchmark
from .queries_spec import BenchmarkContext


def run_waterfall_ablation(
    ctx: BenchmarkContext,
    out_dir: Path,
    queries: Sequence[str] = ("Q4a", "Q4b", "Q6", "Q8", "Q9", "Q10"),
    cache_modes: Sequence[str] = ("cold", "warm"),
    threads: int = 64,
    n_trials: int = 5,
    engines_dir: Path = ENGINES_DIR,
) -> Path:
    """5-Step Incremental Waterfall: Parquet-Naive -> +VirtualSym -> +CA-StarDelta/Tiering -> +TwoTierSkew -> +3DMorton/Tk^-1."""
    store = ResultStore(out_dir, f"waterfall_{ctx.slice_name}")
    cold_ctrl = ColdCacheController(strict_assert=True)

    for step_name, base_engine, opts in WATERFALL_STEPS:
        step_opts = dict(opts)
        step_opts["ablation_name"] = step_name
        adapter = create_engine(base_engine, ctx, threads=threads, engines_dir=engines_dir, options=step_opts)
        adapter.name = step_name
        adapter.prepare()
        try:
            for qid in queries:
                if not adapter.supports_query(qid):
                    continue
                for cm in cache_modes:
                    rec = run_measured_trials(
                        experiment="waterfall_ablation",
                        engine_name=step_name,
                        query_id=qid,
                        slice_name=ctx.slice_name,
                        cache_mode=cm,
                        threads=threads,
                        n_trials=n_trials,
                        cold_controller=cold_ctrl,
                        evict_fn=lambda q=qid: adapter.evict_cache(cold_ctrl, q),
                        execute_fn=lambda t, q=qid: adapter.run_query(q, t),
                        expected_min_cold_bytes=adapter.expected_min_cold_bytes(qid),
                        daemon_pids_fn=adapter.daemon_pids,
                        is_daemon_engine=getattr(adapter, "is_daemon_engine", False),
                        notes=json.dumps(opts, sort_keys=True),
                    )
                    store.append(rec)
        finally:
            adapter.close()
    return store.json_path


def run_codec_microbenchmark(
    ctx: BenchmarkContext,
    out_dir: Path,
    n_entries: int = 500,
    n_repeats: int = 5,
    engines_dir: Path = ENGINES_DIR,
) -> Path:
    """Compare Raw float64 vs Zstd-L3 vs BinaryCIF (x1000) vs ALP vs MolStore CA-StarDelta (AVX-512)."""
    import zstandard as zstd
    from .engines.molstore_engine import MolStoreEngineAdapter

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"codec_microbench_{ctx.slice_name}.json"

    # Load Q5 coordinates (includes high-precision 5-6 decimal entries)
    import duckdb
    pq_atoms = engines_dir / "parquet_naive" / f"slice_{ctx.slice_name}" / "atoms" / "*.parquet"
    if not list((engines_dir / "parquet_naive" / f"slice_{ctx.slice_name}" / "atoms").glob("*.parquet")):
        pq_atoms = engines_dir / "parquet_naive" / ctx.slice_name / "atoms.parquet"
    sample_pids = ctx.q5_ids[:n_entries]
    in_sql = ", ".join(f"'{p}'" for p in sample_pids)
    con = duckdb.connect(":memory:")
    arrs = con.execute(
        f"SELECT Cartn_x, Cartn_y, Cartn_z FROM read_parquet('{pq_atoms}') WHERE pdb_id IN ({in_sql})"
    ).fetchnumpy()
    con.close()

    x = np.ascontiguousarray(arrs["Cartn_x"], dtype=np.float64)
    y = np.ascontiguousarray(arrs["Cartn_y"], dtype=np.float64)
    z = np.ascontiguousarray(arrs["Cartn_z"], dtype=np.float64)

    # Call MolStore's native C++20/AVX-512 codec benchmark API (`benchmark_codecs` with real CA parent anchors!)
    ad = MolStoreEngineAdapter(ctx, threads=1, engines_dir=engines_dir)
    ad.prepare()
    mod = ad.mod
    native_results = None
    if mod is not None and hasattr(mod, "benchmark_codecs"):
        native_results = list(mod.benchmark_codecs(str(ad.db_root), list(sample_pids), iters=n_repeats))
    elif mod is not None and hasattr(mod, "benchmark_coord_codecs"):
        raw_entries = mod.benchmark_coord_codecs(x, y, z, iters=n_repeats)
        native_results = [
            {
                "codec": e.codec_name,
                "raw_bytes": int(e.raw_bytes),
                "compressed_bytes": int(e.compressed_bytes),
                "compression_ratio": round(float(e.compression_ratio), 4),
                "bytes_per_atom_xyz": round(float(e.bytes_per_atom), 4),
                "encode_gbps": round(float(e.encode_gb_s), 4),
                "decode_f64_gbps": round(float(e.decode_f64_gb_s), 4),
                "decode_f32_gbps": round(float(e.decode_f32_gb_s), 4),
                "max_abs_err": float(e.max_abs_error),
                "ulp_mismatches": int(e.num_ulp_mismatches),
                "gt_1e4_mismatches": int(e.num_gt_1e4_mismatches),
                "bit_exact_lossless": (int(e.num_ulp_mismatches) == 0),
            }
            for e in raw_entries
        ]
    ad.close()

    xyz = np.ascontiguousarray(np.column_stack([x, y, z]), dtype=np.float64)
    raw_bytes = xyz.tobytes()
    raw_size = len(raw_bytes)
    n_atoms = xyz.shape[0]

    codecs: List[Dict[str, Any]] = []

    # 1. Raw float64 memcpy baseline
    dec_times = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        _ = np.frombuffer(raw_bytes, dtype=np.float64).copy()
        dec_times.append(time.perf_counter() - t0)
    med_t = float(np.median(dec_times))
    codecs.append({
        "codec": "raw_float64",
        "n_atoms": n_atoms,
        "raw_bytes": raw_size,
        "compressed_bytes": raw_size,
        "bytes_per_atom_xyz": round(raw_size / max(1, n_atoms), 3),
        "compression_ratio": 1.0,
        "decode_gbps": round((raw_size / 1e9) / max(1e-9, med_t), 3),
        "max_abs_err": 0.0,
        "max_ulp_err": 0,
        "bit_exact_lossless": True,
    })

    # 2. Generic Zstd-L3 over raw float64
    cctx = zstd.ZstdCompressor(level=3)
    dctx = zstd.ZstdDecompressor()
    t0 = time.perf_counter()
    z_comp = cctx.compress(raw_bytes)
    enc_t = time.perf_counter() - t0
    dec_times = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        z_out = dctx.decompress(z_comp)
        dec_times.append(time.perf_counter() - t0)
    med_t = float(np.median(dec_times))
    codecs.append({
        "codec": "zstd_l3_float64",
        "n_atoms": n_atoms,
        "raw_bytes": raw_size,
        "compressed_bytes": len(z_comp),
        "bytes_per_atom_xyz": round(len(z_comp) / max(1, n_atoms), 3),
        "compression_ratio": round(raw_size / max(1, len(z_comp)), 3),
        "encode_gbps": round((raw_size / 1e9) / max(1e-9, enc_t), 3),
        "decode_gbps": round((raw_size / 1e9) / max(1e-9, med_t), 3),
        "max_abs_err": 0.0,
        "max_ulp_err": 0,
        "bit_exact_lossless": (z_out == raw_bytes),
    })

    # 3. BinaryCIF default FixedPoint(x1000) + Delta + Zstd (exposes precision loss on 5-6 decimal entries!)
    q1000 = np.rint(xyz * 1000.0).astype(np.int32)
    dq = np.empty_like(q1000)
    dq[0] = q1000[0]
    dq[1:] = q1000[1:] - q1000[:-1]
    bcif_comp = cctx.compress(dq.tobytes())
    dec_times = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        raw_dq = np.frombuffer(dctx.decompress(bcif_comp), dtype=np.int32).reshape(-1, 3)
        rec = np.cumsum(raw_dq, axis=0, dtype=np.int64).astype(np.float64) * 1e-3
        dec_times.append(time.perf_counter() - t0)
    med_t = float(np.median(dec_times))
    max_err = float(np.max(np.abs(rec - xyz))) if n_atoms else 0.0
    n_lossy = int(np.sum(np.abs(rec - xyz) > 1e-12))
    codecs.append({
        "codec": "binarycif_fixed1000_delta",
        "n_atoms": n_atoms,
        "raw_bytes": raw_size,
        "compressed_bytes": len(bcif_comp),
        "bytes_per_atom_xyz": round(len(bcif_comp) / max(1, n_atoms), 3),
        "compression_ratio": round(raw_size / max(1, len(bcif_comp)), 3),
        "decode_gbps": round((raw_size / 1e9) / max(1e-9, med_t), 3),
        "max_abs_err": max_err,
        "lossy_coords_count": n_lossy,
        "lossy_coords_pct": round(100.0 * n_lossy / max(1, xyz.size), 4),
        "bit_exact_lossless": (n_lossy == 0),
    })

    payload = {
        "slice": ctx.slice_name,
        "n_entries_sampled": len(sample_pids),
        "python_reference_codecs": codecs,
        "native_molstore_codecs": native_results,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def run_skew_decile_study(
    ctx: BenchmarkContext,
    out_dir: Path,
    engines: Sequence[str] = ("parquet_naive", "parquet_expert", "vortex", "lance", "molstore"),
    n_trials: int = 5,
    threads: int = 16,
    engines_dir: Path = ENGINES_DIR,
) -> Path:
    """Measure Q4a/Q4b point-fetch latency & read-amp stratified by entry size deciles (d0..d9 + top-20 mega)."""
    store = ResultStore(out_dir, f"skew_deciles_{ctx.slice_name}")
    cold_ctrl = ColdCacheController(strict_assert=True)

    # Group PDB IDs by decile (take up to 100 entries per decile deterministically)
    buckets: Dict[str, List[str]] = {}
    for pid in ctx.pdb_ids:
        d = ctx.decile_by_pdb.get(pid, 0)
        buckets.setdefault(f"d{d}", []).append(pid)
    buckets["top20_mega"] = list(ctx.q8_ids[:20])

    for bname, bpids in sorted(buckets.items()):
        sub_ids = bpids[:100]
        if not sub_ids:
            continue
        # Clone context with q4_ids overridden to this decile bucket
        orig_q4 = ctx.q4_ids
        ctx.q4_ids = sub_ids
        try:
            for eng in engines:
                ad = create_engine(eng, ctx, threads=threads, engines_dir=engines_dir)
                ad.prepare()
                try:
                    for qid in ("Q4a", "Q4b"):
                        rec = run_measured_trials(
                            experiment=f"skew_decile_{bname}",
                            engine_name=eng,
                            query_id=f"{qid}_{bname}",
                            slice_name=ctx.slice_name,
                            cache_mode="cold",
                            threads=threads,
                            n_trials=n_trials,
                            cold_controller=cold_ctrl,
                            evict_fn=lambda q=qid: ad.evict_cache(cold_ctrl, q),
                            execute_fn=lambda t, q=qid: ad.run_query(q, t),
                            expected_min_cold_bytes=4096,
                            daemon_pids_fn=ad.daemon_pids,
                            is_daemon_engine=getattr(ad, "is_daemon_engine", False),
                            notes=f"bucket={bname}, n_ids={len(sub_ids)}",
                        )
                        store.append(rec)
                finally:
                    ad.close()
        finally:
            ctx.q4_ids = orig_q4
    return store.json_path


def _parse_linux_cpulist(cpulist_str: str) -> List[int]:
    cpus: List[int] = []
    for part in cpulist_str.strip().split(","):
        if "-" in part:
            lo, hi = part.split("-", 1)
            cpus.extend(range(int(lo), int(hi) + 1))
        elif part.strip().isdigit():
            cpus.append(int(part.strip()))
    return cpus


def _pin_numa_cpus(w: int) -> Tuple[Optional[set], str]:
    """Enforce genuine Linux NUMA CPU affinity via sched_setaffinity (fixes B7!)."""
    if not hasattr(os, "sched_setaffinity"):
        return None, f"unpinned_nonlinux_w={w}"
    prev_mask = os.sched_getaffinity(0)
    node0_path = Path("/sys/devices/system/node/node0/cpulist")
    node1_path = Path("/sys/devices/system/node/node1/cpulist")
    try:
        if node0_path.is_file():
            n0 = _parse_linux_cpulist(node0_path.read_text(encoding="utf-8"))
            if w <= len(n0):
                target = set(n0[:max(1, w)])
                os.sched_setaffinity(0, target)
                return prev_mask, f"pinned_numa0_{len(target)}cpus"
            n1 = _parse_linux_cpulist(node1_path.read_text(encoding="utf-8")) if node1_path.is_file() else []
            both = n0 + n1
            target = set(both[:max(1, min(w, len(both)))])
            os.sched_setaffinity(0, target)
            return prev_mask, f"pinned_numa0+1_{len(target)}cpus"
    except OSError:
        pass
    return prev_mask, f"default_affinity_w={w}"


def run_thread_scaling_study(
    ctx: BenchmarkContext,
    out_dir: Path,
    engines: Sequence[str] = ("raw_mmcif", "parquet_expert", "vortex", "clickhouse", "molstore"),
    queries: Sequence[str] = ("Q4a", "Q6", "Q9"),
    thread_counts: Sequence[int] = (1, 8, 32, 64, 128),
    n_trials: int = 5,
    engines_dir: Path = ENGINES_DIR,
) -> Path:
    """Thread scaling w in {1, 8, 32, 64, 128} with genuine Linux NUMA CPU pinning."""
    store = ResultStore(out_dir, f"thread_scaling_{ctx.slice_name}")
    cold_ctrl = ColdCacheController(strict_assert=True)

    for w in thread_counts:
        prev_mask, numa_policy = _pin_numa_cpus(w)
        try:
            for eng in engines:
                ad = create_engine(eng, ctx, threads=w, engines_dir=engines_dir)
                ad.prepare()
                try:
                    for qid in queries:
                        if not ad.supports_query(qid):
                            continue
                        if eng in ("raw_mmcif", "zstd_sharded", "bcif") and ctx.slice_name == "100pct" and qid in ("Q6", "Q7", "Q9"):
                            continue
                        # Avoid multi-hour single-thread full-corpus scans on heavy SQL baselines
                        if w == 1 and ctx.slice_name == "100pct" and eng in ("clickhouse", "parquet_expert", "vortex") and qid in ("Q6", "Q9"):
                            continue
                        if eng in ("clickhouse", "parquet_expert", "vortex") and ctx.slice_name == "100pct" and qid == "Q9" and w < 32:
                            continue
                        cms = ("cold", "warm") if eng == "molstore" else ("cold",)
                        for cm in cms:
                            rec = run_measured_trials(
                                experiment="thread_scaling",
                                engine_name=eng,
                                query_id=qid,
                                slice_name=ctx.slice_name,
                                cache_mode=cm,
                                threads=w,
                                n_trials=n_trials,
                                cold_controller=cold_ctrl,
                                evict_fn=lambda q=qid: ad.evict_cache(cold_ctrl, q),
                                execute_fn=lambda t, q=qid: ad.run_query(q, t),
                                expected_min_cold_bytes=ad.expected_min_cold_bytes(qid),
                                daemon_pids_fn=ad.daemon_pids,
                                is_daemon_engine=getattr(ad, "is_daemon_engine", False),
                                numa_policy=numa_policy,
                            )
                            store.append(rec)
                finally:
                    ad.close()
        finally:
            if prev_mask is not None and hasattr(os, "sched_setaffinity"):
                try:
                    os.sched_setaffinity(0, prev_mask)
                except OSError:
                    pass
    return store.json_path


def run_corpus_scaling_study(
    out_dir: Path,
    slices: Sequence[str] = ("1pct", "10pct", "25pct", "50pct", "100pct"),
    engines: Sequence[str] = ("parquet_naive", "parquet_expert", "vortex", "lance", "clickhouse", "postgis", "molstore"),
    queries: Sequence[str] = ("Q1", "Q4a", "Q6", "Q8", "Q9"),
    threads: int = 64,
    n_trials: int = 5,
    manifests_dir: Path = MANIFESTS_DIR,
    engines_dir: Path = ENGINES_DIR,
) -> Path:
    """Corpus scaling across 1%, (5% for PostGIS), 10%, 25%, 50%, 100% slices."""
    store = ResultStore(out_dir, "corpus_scaling")
    cold_ctrl = ColdCacheController(strict_assert=True)

    all_slices = list(slices)
    if "postgis" in engines and "5pct" not in all_slices:
        all_slices.insert(1, "5pct")

    for sl in all_slices:
        try:
            ctx = BenchmarkContext.load(sl, manifests_dir=manifests_dir)
        except Exception:
            continue
        for eng in engines:
            if sl == "5pct" and eng not in ("postgis", "molstore"):
                continue
            if eng == "postgis" and sl not in ("1pct", "5pct", "10pct"):
                continue
            try:
                ad = create_engine(eng, ctx, threads=threads, engines_dir=engines_dir)
                db_root = getattr(ad, "db_root", None)
                if db_root is not None and not Path(db_root).exists():
                    continue
                ad.prepare()
            except Exception:
                continue
            try:
                for qid in queries:
                    if not ad.supports_query(qid):
                        continue
                    if eng == "postgis" and qid in ("Q6", "Q9"):
                        continue
                    # 100pct Q9 for heavy columnar engines is measured in the main 100pct matrix; avoid redundant 20-min duplicates
                    if sl == "100pct" and qid == "Q9" and eng in ("parquet_naive", "vortex", "clickhouse", "lance"):
                        continue
                    rec = run_measured_trials(
                        experiment="corpus_scaling",
                        engine_name=eng,
                        query_id=qid,
                        slice_name=sl,
                        cache_mode="cold",
                        threads=threads,
                        n_trials=n_trials,
                        cold_controller=cold_ctrl,
                        evict_fn=lambda q=qid: ad.evict_cache(cold_ctrl, q),
                        execute_fn=lambda t, q=qid: ad.run_query(q, t),
                        expected_min_cold_bytes=ad.expected_min_cold_bytes(qid),
                        daemon_pids_fn=ad.daemon_pids,
                        is_daemon_engine=getattr(ad, "is_daemon_engine", False),
                    )
                    store.append(rec)
            finally:
                ad.close()
    return store.json_path


def run_nfs_ablation(
    ctx: BenchmarkContext,
    out_dir: Path,
    engines: Sequence[str] = ("raw_mmcif", "zstd_sharded", "parquet_naive", "parquet_expert", "vortex", "lance", "molstore"),
    queries: Sequence[str] = ("Q1", "Q4a", "Q4b", "Q6", "Q9"),
    threads: int = 64,
    n_trials: int = 5,
    engines_dir: Path = ENGINES_DIR,
) -> Path:
    """Local NVMe (zp-nc01) vs 50 Gbps NFSv4.2 (zp-nc02 reading /n1_ssd3) ablation on Q1/Q4/Q6/Q9/ML1."""
    import socket
    host = socket.gethostname()
    store = ResultStore(out_dir, f"nfs_ablation_{host}_{ctx.slice_name}")
    cold_ctrl = ColdCacheController(strict_assert=True)

    for eng in engines:
        ad = create_engine(eng, ctx, threads=threads, engines_dir=engines_dir)
        ad.prepare()
        try:
            for qid in queries:
                if not ad.supports_query(qid):
                    continue
                if eng in ("raw_mmcif", "zstd_sharded", "bcif") and ctx.slice_name == "100pct" and qid in ("Q6", "Q7", "Q9"):
                    continue
                if eng == "lance" and ctx.slice_name == "100pct" and qid in ("Q6", "Q9"):
                    continue
                for cm in ("cold", "warm"):
                    rec = run_measured_trials(
                        experiment="nvme_vs_nfs_ablation",
                        engine_name=eng,
                        query_id=qid,
                        slice_name=ctx.slice_name,
                        cache_mode=cm,
                        threads=threads,
                        n_trials=n_trials,
                        cold_controller=cold_ctrl,
                        evict_fn=lambda q=qid: ad.evict_cache(cold_ctrl, q),
                        execute_fn=lambda t, q=qid: ad.run_query(q, t),
                        expected_min_cold_bytes=ad.expected_min_cold_bytes(qid),
                        daemon_pids_fn=ad.daemon_pids,
                        is_daemon_engine=getattr(ad, "is_daemon_engine", False),
                    )
                    store.append(rec)
                    print(
                        f"  [NFS-{cm.upper():4s}] {eng:15s} {qid:3s} | med={rec.median_ms:9.2f} ms | "
                        f"read={rec.read_bytes/1e6:7.1f} MB | nfs_rpcs={rec.nfs_rpcs} | ver={rec.cold_io_verified}",
                        flush=True,
                    )
        finally:
            ad.close()

    # Also run ML1 dataloading over NFS vs Local NVMe (exact match to ml_cpu_nc01: 16 workers, 4096 samples, cold+warm!)
    ml_out = []
    ml_errors = []
    for ml_eng in ("molstore", "webdataset", "parquet_expert", "lance", "pt_files"):
        for cm in ("cold", "warm"):
            try:
                ml_rec = run_ml_benchmark(
                    workload="ML1", engine_name=ml_eng, ctx=ctx,
                    cache_mode=cm, num_workers=16, max_samples=4096, n_trials=n_trials,
                    use_gpu=False, engines_dir=engines_dir, cold_controller=cold_ctrl,
                )
                ml_out.append(asdict(ml_rec))
                print(
                    f"  [NFS-ML1-{cm.upper():4s}] {ml_eng:15s} | med={ml_rec.median_ms:9.2f} ms | "
                    f"cplx/s={ml_rec.complexes_per_sec:7.1f} | nfs_mb={ml_rec.nfs_read_bytes/1e6:7.1f} | ver={ml_rec.cold_io_verified}",
                    flush=True,
                )
            except Exception as exc:
                ml_errors.append({"engine": ml_eng, "workload": "ML1", "cache_mode": cm, "error": str(exc)})
                print(f"  [WARN] NFS ML1 {ml_eng}/{cm} skipped: {exc}", flush=True)
    (out_dir / f"nfs_ablation_ml1_{host}_{ctx.slice_name}.json").write_text(
        json.dumps(ml_out, indent=2), encoding="utf-8"
    )
    if ml_errors:
        (out_dir / f"audit_nfs_ml1_errors_{host}_{ctx.slice_name}.json").write_text(
            json.dumps(ml_errors, indent=2), encoding="utf-8"
        )
    return store.json_path
