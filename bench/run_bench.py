#!/usr/bin/env python3
"""PDBBench Unified CLI Orchestrator for PVLDB Vol. 20 Full-Scale Experiments.

Examples:
  # Milestone 1: 1% parity dry-run across all engines (cold + warm)
  python -m bench.run_bench --phase parity_1pct --trials 3

  # 10% parity verification
  python -m bench.run_bench --phase parity_10pct --trials 5

  # Full 100% scale matrix (5 trials, cold & warm, 64 threads)
  python -m bench.run_bench --phase full_100pct --trials 5 --threads 64

  # Deep diagnostic suites
  python -m bench.run_bench --phase waterfall --slice 100pct --trials 5
  python -m bench.run_bench --phase codec --slice 10pct
  python -m bench.run_bench --phase skew --slice 100pct --trials 5
  python -m bench.run_bench --phase scaling --trials 5
  python -m bench.run_bench --phase threads --slice 100pct --trials 5
  python -m bench.run_bench --phase ml --slice 100pct --trials 5
  python -m bench.run_bench --phase nfs_ablation --slice 100pct --trials 5
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import List, Sequence

from .ablations import (
    run_codec_microbenchmark,
    run_corpus_scaling_study,
    run_nfs_ablation,
    run_skew_decile_study,
    run_thread_scaling_study,
    run_waterfall_ablation,
)
from .cold_cache import ColdCacheController
from .config import (
    ALL_ENGINES,
    ALL_ML_WORKLOADS,
    ALL_QUERIES,
    ENGINES_DIR,
    MANIFESTS_DIR,
    ML_ENGINES,
    RESULTS_DIR,
)
from .engines import create_engine
from .metrics import ResultStore, run_measured_trials
from .ml_bench import run_ml_benchmark
from .parity import ParitySummary, compare_parity_matrix, save_parity_report
from .queries_spec import BenchmarkContext


def run_matrix(
    experiment: str,
    slice_name: str,
    engines: Sequence[str],
    queries: Sequence[str],
    cache_modes: Sequence[str],
    threads: int,
    n_trials: int,
    out_dir: Path,
    manifests_dir: Path,
    engines_dir: Path,
    strict_cold: bool = True,
    numa_policy: str = "default",
) -> int:
    ctx = BenchmarkContext.load(slice_name, manifests_dir=manifests_dir)
    store = ResultStore(out_dir, f"{experiment}_{slice_name}")
    cold_ctrl = ColdCacheController(strict_assert=strict_cold)
    parity_summaries: List[ParitySummary] = []
    errors = []

    for eng in engines:
        if eng == "postgis" and slice_name not in ("1pct", "5pct", "10pct"):
            print(f"[SKIP] {eng} on {slice_name} (PostGIS runs on 1%/5%/10% scale curve)")
            continue
        print(f"\n=== Engine: {eng} | Slice: {slice_name} | Threads: {threads} ===", flush=True)
        try:
            adapter = create_engine(eng, ctx, threads=threads, engines_dir=engines_dir)
            adapter.prepare()
        except Exception as exc:
            print(f"  [ERROR] Failed to initialize {eng}: {exc}", flush=True)
            errors.append({"engine": eng, "stage": "prepare", "error": str(exc)})
            continue

        try:
            for qid in queries:
                if not adapter.supports_query(qid):
                    print(f"  [SKIP] {eng}/{qid} unsupported", flush=True)
                    continue
                for cm in cache_modes:
                    try:
                        rec = run_measured_trials(
                            experiment=experiment,
                            engine_name=eng,
                            query_id=qid,
                            slice_name=slice_name,
                            cache_mode=cm,
                            threads=threads,
                            n_trials=n_trials,
                            cold_controller=cold_ctrl,
                            evict_fn=lambda q=qid: adapter.evict_cache(cold_ctrl, q),
                            execute_fn=lambda t, q=qid: adapter.run_query(q, t),
                            expected_min_cold_bytes=adapter.expected_min_cold_bytes(qid),
                            daemon_pids_fn=adapter.daemon_pids,
                            is_daemon_engine=getattr(adapter, "is_daemon_engine", False),
                            numa_policy=numa_policy,
                        )
                        store.append(rec)
                        if cm == cache_modes[0]:
                            parity_summaries.append(
                                ParitySummary(
                                    query_id=qid,
                                    engine=eng,
                                    slice_name=slice_name,
                                    row_count=rec.row_count,
                                    result_sha256=rec.result_sha256,
                                    aggregates=rec.aggregates,
                                    useful_logical_bytes=rec.useful_logical_bytes,
                                )
                            )
                        print(
                            f"  [{cm.upper():4s}] {eng:15s} {qid:4s} | med={rec.median_ms:9.2f} ms "
                            f"(IQR={rec.iqr_ms:6.2f}) | read={rec.read_bytes/1e6:8.2f} MB "
                            f"(amp={rec.read_amp:6.2f}x) | verified={rec.cold_io_verified} "
                            f"| rows={rec.row_count} sha={rec.result_sha256[:10]}",
                            flush=True,
                        )
                    except Exception as exc:
                        tb = traceback.format_exc()
                        print(f"  [FAIL] {eng}/{qid}/{cm}: {exc}", flush=True)
                        errors.append({"engine": eng, "query_id": qid, "cache_mode": cm, "error": str(exc), "trace": tb[-800:]})
        finally:
            adapter.close()

    # Cross-engine parity matrix export
    parity_report = compare_parity_matrix(parity_summaries, reference_engine="parquet_naive")
    parity_path = out_dir / f"parity_{experiment}_{slice_name}.json"
    save_parity_report(parity_report, str(parity_path))
    if errors:
        (out_dir / f"audit_errors_{experiment}_{slice_name}.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")

    print(
        f"\n[SUMMARY] {experiment} ({slice_name}): "
        f"records={len(store.records)}, errors={len(errors)}, "
        f"parity_all_passed={parity_report['all_passed']} -> {parity_path}",
        flush=True,
    )
    return 0 if (parity_report["all_passed"] and not errors) else 1


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="PDBBench PVLDB Vol. 20 Benchmark Runner")
    ap.add_argument(
        "--phase",
        required=True,
        choices=[
            "parity_1pct", "parity_10pct", "full_100pct", "custom",
            "waterfall", "codec", "skew", "scaling", "threads", "ml", "nfs_ablation",
        ],
    )
    ap.add_argument("--slice", default="100pct", help="1pct | 5pct | 10pct | 25pct | 50pct | 100pct")
    ap.add_argument("--engines", nargs="+", default=None, help="Subset of engines to run")
    ap.add_argument("--queries", nargs="+", default=None, help="Subset of queries (Q1..Q11) or ML1..ML3")
    ap.add_argument("--cache", nargs="+", default=["cold", "warm"], choices=["cold", "warm"])
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--threads", type=int, default=64)
    ap.add_argument("--numa", default="default")
    ap.add_argument("--manifests-dir", type=Path, default=MANIFESTS_DIR)
    ap.add_argument("--engines-dir", type=Path, default=ENGINES_DIR)
    ap.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    ap.add_argument("--no-strict-cold", action="store_true", help="Log cold_io_verified without raising on dry-run")
    ap.add_argument("--no-gpu", action="store_true", help="Disable GPU step in ML benchmarks")
    ap.add_argument("--ml-samples", type=int, default=4096, help="Complexes per ML benchmark epoch")
    args = ap.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    strict_cold = not args.no_strict_cold

    if args.phase == "parity_1pct":
        return run_matrix(
            experiment="parity_1pct",
            slice_name="1pct",
            engines=args.engines or list(ALL_ENGINES),
            queries=args.queries or list(ALL_QUERIES),
            cache_modes=args.cache,
            threads=args.threads,
            n_trials=args.trials,
            out_dir=args.output_dir,
            manifests_dir=args.manifests_dir,
            engines_dir=args.engines_dir,
            strict_cold=strict_cold,
            numa_policy=args.numa,
        )

    if args.phase == "parity_10pct":
        return run_matrix(
            experiment="parity_10pct",
            slice_name="10pct",
            engines=args.engines or list(ALL_ENGINES),
            queries=args.queries or list(ALL_QUERIES),
            cache_modes=args.cache,
            threads=args.threads,
            n_trials=args.trials,
            out_dir=args.output_dir,
            manifests_dir=args.manifests_dir,
            engines_dir=args.engines_dir,
            strict_cold=strict_cold,
            numa_policy=args.numa,
        )

    if args.phase in ("full_100pct", "custom"):
        sl = "100pct" if args.phase == "full_100pct" else args.slice
        return run_matrix(
            experiment=args.phase,
            slice_name=sl,
            engines=args.engines or list(ALL_ENGINES),
            queries=args.queries or list(ALL_QUERIES),
            cache_modes=args.cache,
            threads=args.threads,
            n_trials=args.trials,
            out_dir=args.output_dir,
            manifests_dir=args.manifests_dir,
            engines_dir=args.engines_dir,
            strict_cold=strict_cold,
            numa_policy=args.numa,
        )

    if args.phase == "waterfall":
        ctx = BenchmarkContext.load(args.slice, manifests_dir=args.manifests_dir)
        out = run_waterfall_ablation(
            ctx, args.output_dir,
            queries=args.queries or ("Q4a", "Q4b", "Q6", "Q8", "Q9", "Q10"),
            cache_modes=args.cache,
            threads=args.threads,
            n_trials=args.trials,
            engines_dir=args.engines_dir,
        )
        print(f"Waterfall complete -> {out}")
        return 0

    if args.phase == "codec":
        ctx = BenchmarkContext.load(args.slice, manifests_dir=args.manifests_dir)
        out = run_codec_microbenchmark(ctx, args.output_dir, engines_dir=args.engines_dir)
        print(f"Codec microbenchmark complete -> {out}")
        return 0

    if args.phase == "skew":
        ctx = BenchmarkContext.load(args.slice, manifests_dir=args.manifests_dir)
        out = run_skew_decile_study(
            ctx, args.output_dir,
            engines=args.engines or ("parquet_naive", "parquet_expert", "vortex", "lance", "molstore"),
            n_trials=args.trials,
            threads=args.threads,
            engines_dir=args.engines_dir,
        )
        print(f"Skew decile study complete -> {out}")
        return 0

    if args.phase == "scaling":
        out = run_corpus_scaling_study(
            args.output_dir,
            engines=args.engines or ("parquet_naive", "parquet_expert", "vortex", "lance", "clickhouse", "postgis", "molstore"),
            queries=args.queries or ("Q1", "Q4a", "Q6", "Q8", "Q9"),
            threads=args.threads,
            n_trials=args.trials,
            manifests_dir=args.manifests_dir,
            engines_dir=args.engines_dir,
        )
        print(f"Corpus scaling study complete -> {out}")
        return 0

    if args.phase == "threads":
        ctx = BenchmarkContext.load(args.slice, manifests_dir=args.manifests_dir)
        out = run_thread_scaling_study(
            ctx, args.output_dir,
            engines=args.engines or ("raw_mmcif", "parquet_expert", "vortex", "clickhouse", "molstore"),
            queries=args.queries or ("Q4a", "Q6", "Q9"),
            n_trials=args.trials,
            engines_dir=args.engines_dir,
        )
        print(f"Thread scaling study complete -> {out}")
        return 0

    if args.phase == "ml":
        ctx = BenchmarkContext.load(args.slice, manifests_dir=args.manifests_dir)
        cold_ctrl = ColdCacheController(strict_assert=strict_cold)
        ml_wls = args.queries or list(ALL_ML_WORKLOADS)
        ml_engs = args.engines or list(ML_ENGINES)
        records = []
        out_p = args.output_dir / f"ml_bench_{args.slice}.json"
        for wl in ml_wls:
            for eng in ml_engs:
                if eng == "pt_files" and wl == "ML3":
                    print("  [SKIP] pt_files/ML3 unsupported (legacy .pt stores protein backbone only)", flush=True)
                    continue
                for cm in args.cache:
                    try:
                        rec = run_ml_benchmark(
                            workload=wl,
                            engine_name=eng,
                            ctx=ctx,
                            cache_mode=cm,
                            num_workers=min(16, max(1, args.threads // 4)),
                            max_samples=args.ml_samples,
                            n_trials=args.trials,
                            use_gpu=(not args.no_gpu),
                            engines_dir=args.engines_dir,
                            cold_controller=cold_ctrl,
                        )
                        records.append(asdict(rec))
                        out_p.write_text(json.dumps(records, indent=2), encoding="utf-8")
                        print(
                            f"  [{cm.upper():4s}] {wl} {eng:15s} | med={rec.median_ms:8.2f} ms "
                            f"| cplx/s={rec.complexes_per_sec:7.1f} | gpu_util={rec.gpu_util_ratio:.2f} "
                            f"| verified={rec.cold_io_verified}",
                            flush=True,
                        )
                    except Exception as exc:
                        print(f"  [FAIL] {wl}/{eng}/{cm}: {exc}", flush=True)
        out_p.write_text(json.dumps(records, indent=2), encoding="utf-8")
        print(f"ML benchmark complete -> {out_p}")
        return 0

    if args.phase == "nfs_ablation":
        ctx = BenchmarkContext.load(args.slice, manifests_dir=args.manifests_dir)
        out = run_nfs_ablation(
            ctx, args.output_dir,
            engines=args.engines or ("raw_mmcif", "zstd_sharded", "parquet_naive", "parquet_expert", "vortex", "lance", "molstore"),
            queries=args.queries or ("Q1", "Q4a", "Q4b", "Q6", "Q9"),
            threads=args.threads,
            n_trials=args.trials,
            engines_dir=args.engines_dir,
        )
        print(f"NFS ablation complete -> {out}")
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
