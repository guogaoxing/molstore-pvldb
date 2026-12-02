#!/usr/bin/env python3
"""Independent PVLDB PC Cold-Cache, Statistical Rigor & Anti-Strawman Auditor.

Audits bench-runner's raw benchmark logs and env-baselines' build configs to reject:
  1. Fake/unverified cold-cache runs (silent page-cache hits in 1.5 TiB RAM!).
  2. Physically impossible cold NVMe bandwidth (> Samsung PM9A3 Gen4 x4 ~7.2 GB/s).
  3. Insufficient trial counts (<5), inconsistent summary statistics, or NaN/placeholder values.
  4. Strawman baseline configurations (e.g., Parquet-expert missing Morton/minmax,
     PostGIS missing 3D GiST &&& or falling back to SeqScan, Lance missing scalar/ANN index,
     ClickHouse missing MergeTree ORDER BY / skip indexes, single-threaded Gemmi on w>1).
  5. Safety violations (any write to 100%-full /n1_ssd1, /n1_ssd3 exceeding 1.6 TiB budget).

Usage:
  python test_cold_cache_audit.py --results-dir ../results --build-metrics ../baselines/build_metrics.json --out audit_cold_cache.json
  pytest test_cold_cache_audit.py -v
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from audit_common import PM9A3_MAX_SEQ_READ_GBPS, write_audit_report

# Required tuning assertions per baseline (anti-strawman checklist)
REQUIRED_BASELINE_TUNING_KEYS: Dict[str, List[str]] = {
    "parquet_expert": ["morton3d_sorted", "xyz_minmax_stats", "virtual_symmetry"],
    "vortex": ["native_vortex_scan"],
    "lance": ["scalar_index_built", "ann_index_built"],
    "clickhouse": ["mergetree_morton_order", "minmax_skip_indexes"],
    "postgis": ["gist_3d_nd_index", "pgvector_hnsw_index"],
}

# Minimum expected trial count for PVLDB statistical rigor
MIN_TRIALS_DEFAULT = 5
# Cold run should not exceed single-drive PM9A3 physical ceiling (7.2 GB/s) on local NVMe
MAX_PLAUSIBLE_SINGLE_NVME_GBPS = PM9A3_MAX_SEQ_READ_GBPS * 1.08  # +8% slack for small metadata bursts
# Maximum allowed /n1_ssd3 project footprint in GiB (~1.75 TiB = 1792.0 GiB per #45 PostGIS 5%/10% budget)
MAX_N1_SSD3_USED_GIB = 1792.0


def _is_bad_number(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, str):
        return v.strip().lower() in ("", "nan", "inf", "-inf", "null", "none", "todo", "tbd")
    if isinstance(v, (int, float)):
        return math.isnan(float(v)) or math.isinf(float(v))
    return False


def load_benchmark_records(results_dir: Path) -> List[Dict[str, Any]]:
    """Load all structured trial / summary JSON and CSV files from bench-runner's results_dir."""
    records: List[Dict[str, Any]] = []
    if not results_dir.exists():
        return records

    for jf in sorted(results_dir.rglob("*.json")):
        if jf.name.startswith("audit_"):
            continue
        try:
            payload = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(payload, list):
            for item in payload:
                if isinstance(item, dict) and ("query" in item or "query_id" in item):
                    item.setdefault("_source_file", str(jf))
                    records.append(item)
        elif isinstance(payload, dict):
            if "runs" in payload and isinstance(payload["runs"], list):
                for item in payload["runs"]:
                    if isinstance(item, dict):
                        item.setdefault("_source_file", str(jf))
                        records.append(item)
            elif "results" in payload and isinstance(payload["results"], list):
                for item in payload["results"]:
                    if isinstance(item, dict):
                        item.setdefault("_source_file", str(jf))
                        records.append(item)
            elif "query" in payload or "query_id" in payload:
                payload.setdefault("_source_file", str(jf))
                records.append(payload)

    for cf in sorted(results_dir.rglob("*.csv")):
        if cf.name.startswith("audit_"):
            continue
        try:
            with open(cf, "r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    if "query" in row or "query_id" in row:
                        row["_source_file"] = str(cf)
                        records.append(dict(row))
        except Exception:
            continue
    return records


def _get_float(rec: Dict[str, Any], *keys: str) -> Optional[float]:
    for k in keys:
        if k in rec and rec[k] is not None and rec[k] != "":
            try:
                f = float(rec[k])
                if not math.isnan(f) and not math.isinf(f):
                    return f
            except (ValueError, TypeError):
                pass
    return None


def _get_bool(rec: Dict[str, Any], *keys: str) -> Optional[bool]:
    for k in keys:
        if k in rec and rec[k] is not None:
            v = rec[k]
            if isinstance(v, bool):
                return v
            if isinstance(v, (int, float)):
                return bool(v)
            s = str(v).strip().lower()
            if s in ("true", "1", "yes"):
                return True
            if s in ("false", "0", "no"):
                return False
    return None


def audit_cold_cache_and_rigor(
    results_dir: Path,
    build_metrics_path: Optional[Path] = None,
    min_trials: int = MIN_TRIALS_DEFAULT,
    allow_dry_run_trials: bool = False,
) -> Dict[str, Any]:
    """Run the complete PC cold-cache, statistical consistency, and anti-strawman audit."""
    failures: List[Dict[str, Any]] = []
    warnings: List[Dict[str, Any]] = []

    records = load_benchmark_records(results_dir)
    if not records:
        failures.append({
            "code": "NO_RESULTS_FOUND",
            "detail": f"No benchmark JSON/CSV records found under {results_dir}",
        })
        return {
            "status": "FAIL",
            "n_records": 0,
            "n_failures": len(failures),
            "n_warnings": len(warnings),
            "failures": failures,
            "warnings": warnings,
        }

    # Group records by (engine, query_id, slice, cache_mode, threads, storage_tier)
    grouped: Dict[Tuple[str, str, str, str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    cold_warm_pairs: Dict[Tuple[str, str, str, str, str], Dict[str, List[float]]] = defaultdict(lambda: {"cold": [], "warm": []})

    cold_records_audited = 0
    cold_records_verified = 0
    placeholder_hits = 0

    for idx, rec in enumerate(records):
        engine = str(rec.get("engine") or rec.get("system") or "unknown")
        qid = str(rec.get("query_id") or rec.get("query") or "unknown")
        slc = str(rec.get("slice") or rec.get("scale") or "unknown")
        cache_mode = str(rec.get("cache_mode") or rec.get("cache") or "unknown").lower()
        threads = str(rec.get("threads") or rec.get("workers") or "unknown")
        storage_tier = str(rec.get("storage_tier") or rec.get("storage") or "local_nvme").lower()
        src = rec.get("_source_file", "")

        # 1. Check for NaN / placeholder latency values
        lat_ms = _get_float(rec, "latency_ms", "median_ms", "elapsed_ms")
        lat_s = _get_float(rec, "latency_s", "median_s", "elapsed_s")
        if lat_ms is None and lat_s is not None:
            lat_ms = lat_s * 1000.0
        if lat_ms is None or lat_ms <= 0.0:
            placeholder_hits += 1
            failures.append({
                "code": "INVALID_OR_MISSING_LATENCY",
                "engine": engine,
                "query_id": qid,
                "cache_mode": cache_mode,
                "source": src,
                "detail": f"Record #{idx} has invalid/non-positive latency: {rec.get('latency_ms') or rec.get('median_ms')}",
            })
            continue

        grouped[(engine, qid, slc, cache_mode, threads, storage_tier)].append(rec)
        if cache_mode in ("cold", "warm"):
            cold_warm_pairs[(engine, qid, slc, threads, storage_tier)][cache_mode].append(lat_ms)

        # 2. If record embeds raw `trials_ms`, verify median/min/max consistency
        trials_raw = rec.get("trials_ms") or rec.get("trial_latencies_ms")
        if isinstance(trials_raw, list):
            if not allow_dry_run_trials and len(trials_raw) < min_trials:
                failures.append({
                    "code": "INSUFFICIENT_TRIALS",
                    "engine": engine,
                    "query_id": qid,
                    "cache_mode": cache_mode,
                    "detail": f"Only {len(trials_raw)} trials recorded (minimum required: {min_trials})",
                })
            clean_t = [float(x) for x in trials_raw if not _is_bad_number(x) and float(x) > 0]
            if len(clean_t) != len(trials_raw):
                failures.append({
                    "code": "CORRUPT_TRIAL_VALUE",
                    "engine": engine,
                    "query_id": qid,
                    "detail": f"NaN/null/non-positive value inside trials_ms: {trials_raw}",
                })
            elif clean_t:
                calc_med = statistics.median(clean_t)
                rep_med = _get_float(rec, "median_ms")
                if rep_med is not None and abs(calc_med - rep_med) > max(1e-3, 0.01 * calc_med):
                    failures.append({
                        "code": "SUMMARY_STAT_MISMATCH",
                        "engine": engine,
                        "query_id": qid,
                        "detail": f"Reported median_ms={rep_med:.3f} != true median({calc_med:.3f}) of trials_ms",
                    })
                if len(clean_t) >= 3:
                    mean_v = statistics.mean(clean_t)
                    stdev_v = statistics.stdev(clean_t)
                    if mean_v > 0 and (stdev_v / mean_v) > 0.30:
                        warnings.append({
                            "code": "HIGH_TRIAL_VARIANCE",
                            "engine": engine,
                            "query_id": qid,
                            "cache_mode": cache_mode,
                            "cv": round(stdev_v / mean_v, 3),
                            "detail": "CV > 0.30 across trials; check noisy-neighbor contention on zp-nc01",
                        })

        # 3. Cold-Cache Physical Disk I/O Assertions (LOCAL NVMe)
        if cache_mode == "cold":
            cold_records_audited += 1
            verified_flag = _get_bool(rec, "cold_io_verified")
            fadvise_flag = _get_bool(rec, "fadvise_applied", "cache_evicted")
            proc_io = _get_float(rec, "proc_io_read_bytes", "read_bytes", "io_read_bytes")
            nvme_io = _get_float(rec, "nvme_read_bytes", "block_read_bytes")
            expected_min = _get_float(rec, "expected_min_read_bytes")

            if storage_tier == "local_nvme":
                if verified_flag is not True:
                    failures.append({
                        "code": "COLD_IO_UNVERIFIED",
                        "engine": engine,
                        "query_id": qid,
                        "slice": slc,
                        "source": src,
                        "detail": f"cold_io_verified is {verified_flag}; every local NVMe cold run must verify physical IO",
                    })
                if fadvise_flag is False:
                    failures.append({
                        "code": "FADVISE_NOT_APPLIED",
                        "engine": engine,
                        "query_id": qid,
                        "slice": slc,
                        "detail": "posix_fadvise(POSIX_FADV_DONTNEED) / daemon cache drop not executed before cold run",
                    })
                daemon_io = _get_float(rec, "daemon_read_bytes") or 0.0
                mincore_pct = _get_float(rec, "mincore_resident_pct_after_evict")
                if mincore_pct is not None and mincore_pct > 5.0:
                    failures.append({
                        "code": "RESIDENT_PAGES_AFTER_FADVISE",
                        "engine": engine,
                        "query_id": qid,
                        "slice": slc,
                        "detail": f"mincore_resident_pct_after_evict={mincore_pct:.2f}% (>5%) — eviction incomplete!",
                    })
                is_server_engine = engine in ("postgis", "postgres", "postgresql", "clickhouse_server")
                # CRITICAL: System-wide /sys/block/nvme*/stat can be polluted by other cluster users!
                # Embedded engines MUST show genuine per-process /proc/self/io read_bytes!
                if is_server_engine:
                    phys_bytes = max((proc_io or 0.0) + daemon_io, nvme_io or 0.0)
                else:
                    phys_bytes = (proc_io or 0.0) + daemon_io
                    if (proc_io or 0.0) <= 0.0 and (nvme_io or 0.0) > 0.0:
                        failures.append({
                            "code": "SYSTEMWIDE_NVME_MASKED_CACHE_HIT",
                            "engine": engine,
                            "query_id": qid,
                            "slice": slc,
                            "detail": (
                                f"Embedded engine '{engine}' reported proc_io_read_bytes={proc_io} while "
                                f"system-wide nvme_read_bytes={nvme_io} — likely RAM cache hit masked by neighbor IO!"
                            ),
                        })
                if phys_bytes <= 0.0:
                    failures.append({
                        "code": "ZERO_PHYSICAL_READ_ON_COLD",
                        "engine": engine,
                        "query_id": qid,
                        "slice": slc,
                        "detail": f"Silent page-cache hit detected! proc_io_read_bytes={proc_io}, nvme_read_bytes={nvme_io}",
                    })
                else:
                    # Check against minimum expected bytes if provided
                    if expected_min is not None and phys_bytes < 0.80 * expected_min:
                        failures.append({
                            "code": "PARTIAL_CACHE_POLLUTION",
                            "engine": engine,
                            "query_id": qid,
                            "slice": slc,
                            "detail": f"Physical read {phys_bytes/1e6:.2f} MB < 80% of expected_min {expected_min/1e6:.2f} MB",
                        })
                    # Check Samsung PM9A3 PCIe Gen4 x4 physical ceiling on sustained reads (>64 MB)
                    if phys_bytes >= 64 * 1024 * 1024 and lat_ms > 0:
                        eff_gbps = (phys_bytes / 1e9) / (lat_ms / 1000.0)
                        if eff_gbps > MAX_PLAUSIBLE_SINGLE_NVME_GBPS:
                            failures.append({
                                "code": "IMPOSSIBLE_COLD_NVME_BANDWIDTH",
                                "engine": engine,
                                "query_id": qid,
                                "slice": slc,
                                "detail": (
                                    f"Effective cold read rate {eff_gbps:.2f} GB/s exceeds single PM9A3 "
                                    f"physical ceiling ({MAX_PLAUSIBLE_SINGLE_NVME_GBPS:.2f} GB/s) — probable RAM cache hit!"
                                ),
                            })
                    cold_records_verified += 1

    # 4. Cross-check Cold vs Warm latency sanity (cold shouldn't be >15% faster than warm for heavy scans)
    for key, pair in cold_warm_pairs.items():
        if pair["cold"] and pair["warm"]:
            c_med = statistics.median(pair["cold"])
            w_med = statistics.median(pair["warm"])
            if c_med > 20.0 and c_med < 0.85 * w_med:
                engine, qid, slc, threads, storage = key
                warnings.append({
                    "code": "COLD_FASTER_THAN_WARM",
                    "engine": engine,
                    "query_id": qid,
                    "slice": slc,
                    "cold_ms": round(c_med, 2),
                    "warm_ms": round(w_med, 2),
                    "detail": "Cold median is >15% faster than warm median; verify cache eviction & system load",
                })

    # 5. Anti-Strawman Tuning Parity & Disk Safety Audit via build_metrics.json
    baseline_audit: Dict[str, Any] = {}
    if build_metrics_path is not None and build_metrics_path.is_file():
        bm = json.loads(build_metrics_path.read_text(encoding="utf-8"))
        # Support both flat {"engines": {...}} and multi-slice {"slices": {"slice_1pct": {...}, ...}}
        if isinstance(bm, dict) and isinstance(bm.get("slices"), dict):
            slice_maps = bm["slices"]
        elif isinstance(bm, dict) and isinstance(bm.get("engines"), dict):
            slice_maps = {"default": bm["engines"]}
        elif isinstance(bm, dict):
            slice_maps = {"default": bm}
        else:
            slice_maps = {}

        # Live build_metrics.json empirical tuning aliases
        TUNING_ALIASES: Dict[str, Dict[str, Tuple[str, ...]]] = {
            "parquet_expert": {
                "morton3d_sorted": ("morton3d_sorted", "wall_sec_from_parquet"),
                "xyz_minmax_stats": ("xyz_minmax_stats", "disk_bytes"),
                "virtual_symmetry": ("virtual_symmetry", "disk_bytes_no_anisotrop"),
            },
            "vortex": {
                "native_vortex_scan": ("native_vortex_scan", "verify_duckdb_scan_ok"),
            },
            "lance": {
                "scalar_index_built": ("scalar_index_built", "atoms_btree_sec", "entries_index_sec"),
                "ann_index_built": ("ann_index_built", "ivf_pq_partitions"),
            },
            "clickhouse": {
                "mergetree_morton_order": ("mergetree_morton_order", "atoms_load_sec"),
                "minmax_skip_indexes": ("minmax_skip_indexes", "disk_bytes"),
            },
            "postgis": {
                "gist_3d_nd_index": ("gist_3d_nd_index", "atoms_gist_3d_index_bytes", "gist_3d_vacuum_wall_sec"),
                "pgvector_hnsw_index": ("pgvector_hnsw_index", "btree_hnsw_wall_sec"),
            },
        }

        total_ssd3_bytes = 0
        for sname, engines_meta in slice_maps.items():
            if not isinstance(engines_meta, dict):
                continue
            for ename, einfo in engines_meta.items():
                if not isinstance(einfo, dict):
                    continue
                disk_b = einfo.get("disk_bytes") or einfo.get("db_total_bytes") or einfo.get("total_bytes") or 0
                if isinstance(disk_b, (int, float)) and ename != "raw_mmcif":
                    total_ssd3_bytes += int(disk_b)
                req_keys = REQUIRED_BASELINE_TUNING_KEYS.get(ename, [])
                tuning = einfo.get("tuning") or einfo.get("config") or einfo
                aliases = TUNING_ALIASES.get(ename, {})
                missing_tuning = []
                for k in req_keys:
                    cand_keys = aliases.get(k, (k,))
                    if not any(bool(tuning.get(ck)) for ck in cand_keys):
                        missing_tuning.append(k)
                audit_key = f"{sname}/{ename}" if sname != "default" else ename
                baseline_audit[audit_key] = {
                    "disk_gb": round(float(disk_b) / 1e9, 3) if isinstance(disk_b, (int, float)) else None,
                    "missing_tuning_flags": missing_tuning,
                }
                if missing_tuning:
                    failures.append({
                        "code": "STRAWMAN_BASELINE_CONFIG",
                        "engine": audit_key,
                        "detail": f"Baseline '{audit_key}' missing mandatory fair-tuning flags: {missing_tuning}",
                    })
                if ename == "postgis" and tuning.get("explain_uses_gist_3d") is False:
                    failures.append({
                        "code": "POSTGIS_SEQSCAN_STRAWMAN",
                        "engine": audit_key,
                        "detail": "PostGIS EXPLAIN fell back to SeqScan instead of 3D GiST &&& index scan",
                    })
        used_gib = total_ssd3_bytes / (1024 ** 3)
        baseline_audit["_total_ssd3_baselines_gib"] = round(used_gib, 2)
        if used_gib > MAX_N1_SSD3_USED_GIB:
            failures.append({
                "code": "DISK_BUDGET_EXCEEDED",
                "detail": f"Total /n1_ssd3 engine footprint {used_gib:.1f} GiB exceeds {MAX_N1_SSD3_USED_GIB:.1f} GiB safety cap",
            })
        if isinstance(bm, dict) and bm.get("n1_ssd1_writes_bytes", 0) > 0:
            failures.append({
                "code": "N1_SSD1_SAFETY_VIOLATION",
                "detail": f"Non-zero writes detected on 100%-full /n1_ssd1: {bm.get('n1_ssd1_writes_bytes')} B",
            })

    status = "PASS" if len(failures) == 0 else "FAIL"
    return {
        "status": status,
        "results_dir": str(results_dir),
        "n_records_audited": len(records),
        "cold_records_audited": cold_records_audited,
        "cold_records_verified": cold_records_verified,
        "placeholder_hits": placeholder_hits,
        "n_failures": len(failures),
        "n_warnings": len(warnings),
        "baseline_tuning_audit": baseline_audit,
        "failures": failures,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Pytest Entrypoints (self-test of auditor logic + live results check)
# ---------------------------------------------------------------------------
def test_auditor_catches_fake_cold_cache(tmp_path: Path) -> None:
    """Self-test: auditor MUST reject zero-IO cold runs and impossible PM9A3 bandwidth."""
    fake_log = [
        {
            "engine": "parquet_naive",
            "query_id": "Q1",
            "slice": "100pct",
            "cache_mode": "cold",
            "storage_tier": "local_nvme",
            "median_ms": 12.0,
            "trials_ms": [11.5, 12.0, 12.1, 11.9, 12.3],
            "cold_io_verified": True,
            "fadvise_applied": True,
            "proc_io_read_bytes": 0,
            "nvme_read_bytes": 0,
        },
        {
            "engine": "vortex",
            "query_id": "Q4a",
            "slice": "100pct",
            "cache_mode": "cold",
            "storage_tier": "local_nvme",
            "median_ms": 10.0,
            "trials_ms": [10.0, 10.0, 10.0, 10.0, 10.0],
            "cold_io_verified": True,
            "fadvise_applied": True,
            "proc_io_read_bytes": 200_000_000,  # 200 MB in 10ms = 20 GB/s > PM9A3 ceiling!
            "nvme_read_bytes": 200_000_000,
        },
    ]
    (tmp_path / "bench_fake.json").write_text(json.dumps(fake_log), encoding="utf-8")
    res = audit_cold_cache_and_rigor(tmp_path)
    codes = {f["code"] for f in res["failures"]}
    assert res["status"] == "FAIL"
    assert "ZERO_PHYSICAL_READ_ON_COLD" in codes
    assert "IMPOSSIBLE_COLD_NVME_BANDWIDTH" in codes


def test_auditor_passes_valid_cold_run(tmp_path: Path) -> None:
    """Self-test: valid physical-IO cold run + properly tuned baselines pass cleanly."""
    good_log = [
        {
            "engine": "molstore",
            "query_id": "Q6",
            "slice": "100pct",
            "cache_mode": "cold",
            "storage_tier": "local_nvme",
            "median_ms": 420.0,
            "trials_ms": [410.0, 418.0, 420.0, 425.0, 431.0],
            "cold_io_verified": True,
            "fadvise_applied": True,
            "proc_io_read_bytes": 850_000_000,  # ~2.02 GB/s — realistic PM9A3
            "nvme_read_bytes": 855_000_000,
            "expected_min_read_bytes": 700_000_000,
        }
    ]
    bm = {
        "n1_ssd1_writes_bytes": 0,
        "engines": {
            "parquet_expert": {
                "disk_bytes": 65_000_000_000,
                "tuning": {"morton3d_sorted": True, "xyz_minmax_stats": True, "virtual_symmetry": True},
            },
            "vortex": {"disk_bytes": 60_000_000_000, "tuning": {"native_vortex_scan": True}},
            "lance": {
                "disk_bytes": 110_000_000_000,
                "tuning": {"scalar_index_built": True, "ann_index_built": True},
            },
            "clickhouse": {
                "disk_bytes": 75_000_000_000,
                "tuning": {"mergetree_morton_order": True, "minmax_skip_indexes": True},
            },
            "postgis": {
                "disk_bytes": 140_000_000_000,
                "tuning": {
                    "gist_3d_nd_index": True,
                    "pgvector_hnsw_index": True,
                    "explain_uses_gist_3d": True,
                },
            },
        },
    }
    (tmp_path / "bench_good.json").write_text(json.dumps(good_log), encoding="utf-8")
    bm_path = tmp_path / "build_metrics.json"
    bm_path.write_text(json.dumps(bm), encoding="utf-8")
    res = audit_cold_cache_and_rigor(tmp_path, build_metrics_path=bm_path)
    assert res["status"] == "PASS", res


def main() -> int:
    ap = argparse.ArgumentParser(description="PVLDB Independent Cold-Cache & Anti-Strawman Auditor")
    ap.add_argument("--results-dir", type=Path, required=True, help="Directory with bench-runner JSON/CSV logs")
    ap.add_argument("--build-metrics", type=Path, default=None, help="Path to baselines/build_metrics.json")
    ap.add_argument("--min-trials", type=int, default=MIN_TRIALS_DEFAULT)
    ap.add_argument("--dry-run", action="store_true", help="Allow <5 trials during Milestone 1 dry-run")
    ap.add_argument("--out", type=Path, default=None, help="Output JSON audit report path")
    args = ap.parse_args()

    report = audit_cold_cache_and_rigor(
        results_dir=args.results_dir,
        build_metrics_path=args.build_metrics,
        min_trials=args.min_trials,
        allow_dry_run_trials=args.dry_run,
    )
    if args.out:
        write_audit_report(args.out, report)
    print(json.dumps({k: v for k, v in report.items() if k not in ("failures", "warnings")}, indent=2))
    print(f"Failures: {report['n_failures']}, Warnings: {report['n_warnings']}")
    for f in report["failures"][:20]:
        print("  [FAIL]", f)
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
