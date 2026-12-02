"""Trial Execution, Stacked Phase Timing, Statistical Aggregation, and Result Persistence.

Emits all fields required by @arch-critic's independent `test_cold_cache_audit.py`:
  - `engine`, `query_id`, `slice`, `cache_mode`, `threads`, `storage_tier` ('local_nvme' / 'nfs_v42')
  - `median_ms`, `iqr_ms`, `p95_ms`, `min_ms`, `max_ms`, `trials_ms` (and `_sec` equivalents)
  - `cold_io_verified`, `fadvise_applied`, `proc_io_read_bytes`, `nvme_read_bytes`,
    `expected_min_read_bytes`, `read_bytes`, `read_amp`, `peak_rss_mb`
  - `t_io`, `t_decode`, `t_filter`, `t_sym`, `t_pack`, `t_other` (median ms and sec)
  - `row_count`, `result_sha256`, `aggregates`
"""
from __future__ import annotations

import csv
import json
import os
import socket
import statistics
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from .cold_cache import ColdCacheController, IOAuditResult
from .config import detect_storage_tier
from .parity import ParitySummary


class PhaseTimer:
    """Accumulates stacked wall-clock latency breakdown: t_io / t_decode / t_filter / t_sym / t_pack."""

    PHASES = ("t_io", "t_decode", "t_filter", "t_sym", "t_pack")

    def __init__(self) -> None:
        self.times: Dict[str, float] = {p: 0.0 for p in self.PHASES}
        self._t_start: float = 0.0
        self._t_total: float = 0.0

    def start_total(self) -> None:
        self._t_start = time.perf_counter()

    def stop_total(self) -> float:
        self._t_total = time.perf_counter() - self._t_start
        return self._t_total

    def add(self, phase: str, seconds: float) -> None:
        if phase in self.times:
            self.times[phase] += max(0.0, float(seconds))

    def set_from_dict(self, breakdown: Dict[str, float]) -> None:
        for p in self.PHASES:
            if p in breakdown and breakdown[p] is not None:
                self.times[p] = max(0.0, float(breakdown[p]))

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.add(name, time.perf_counter() - t0)

    def summary(self) -> Dict[str, float]:
        accounted = sum(self.times.values())
        t_other = max(0.0, self._t_total - accounted)
        out = dict(self.times)
        out["t_other"] = t_other
        out["t_total"] = self._t_total
        return out


@dataclass
class TrialRecord:
    """Single measured trial record."""
    trial_idx: int
    wall_sec: float
    wall_ms: float
    phases: Dict[str, float]
    io_audit: Dict[str, Any]
    read_amp: float
    row_count: int
    result_sha256: str
    useful_logical_bytes: int
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BenchmarkResult:
    """Aggregated N-trial benchmark record for one (experiment, engine, query, slice, cache_mode, threads)."""
    timestamp_utc: str
    hostname: str
    storage_tier: str       # 'local_nvme' or 'nfs_v42'
    storage_detail: str
    experiment: str
    engine: str
    query_id: str
    slice: str              # matches test_cold_cache_audit.py key 'slice'
    cache_mode: str         # 'cold' or 'warm'
    threads: int
    numa_policy: str
    n_trials: int
    # Millisecond latency metrics (audited by test_cold_cache_audit.py)
    median_ms: float
    iqr_ms: float
    p95_ms: float
    min_ms: float
    max_ms: float
    mean_ms: float
    std_ms: float
    trials_ms: List[float]
    # Second equivalents
    median_sec: float
    iqr_sec: float
    p95_sec: float
    min_sec: float
    max_sec: float
    # Median phase breakdown (seconds)
    t_io: float
    t_decode: float
    t_filter: float
    t_sym: float
    t_pack: float
    t_other: float
    # I/O & Memory metrics (median across trials)
    fadvise_applied: bool
    cold_io_verified: bool
    cold_io_all_trials_verified: bool
    proc_io_read_bytes: int
    nvme_read_bytes: int
    nfs_read_bytes: int
    nfs_rpcs: int
    read_bytes: int
    expected_min_read_bytes: int
    useful_logical_bytes: int
    read_amp: float
    peak_rss_mb: float
    mincore_resident_pct_after_evict: float
    # Parity metrics
    row_count: int
    result_sha256: str
    aggregates: Dict[str, Any]
    # Detailed per-trial records
    trials: List[Dict[str, Any]] = field(default_factory=list)
    notes: str = ""

    def to_flat_csv_row(self) -> Dict[str, Any]:
        return {
            "timestamp_utc": self.timestamp_utc,
            "hostname": self.hostname,
            "storage_tier": self.storage_tier,
            "experiment": self.experiment,
            "engine": self.engine,
            "query_id": self.query_id,
            "slice": self.slice,
            "cache_mode": self.cache_mode,
            "threads": self.threads,
            "numa_policy": self.numa_policy,
            "n_trials": self.n_trials,
            "median_ms": round(self.median_ms, 4),
            "iqr_ms": round(self.iqr_ms, 4),
            "p95_ms": round(self.p95_ms, 4),
            "min_ms": round(self.min_ms, 4),
            "max_ms": round(self.max_ms, 4),
            "mean_ms": round(self.mean_ms, 4),
            "std_ms": round(self.std_ms, 4),
            "median_sec": round(self.median_sec, 6),
            "t_io": round(self.t_io, 6),
            "t_decode": round(self.t_decode, 6),
            "t_filter": round(self.t_filter, 6),
            "t_sym": round(self.t_sym, 6),
            "t_pack": round(self.t_pack, 6),
            "t_other": round(self.t_other, 6),
            "fadvise_applied": self.fadvise_applied,
            "cold_io_verified": self.cold_io_verified,
            "proc_io_read_bytes": self.proc_io_read_bytes,
            "nvme_read_bytes": self.nvme_read_bytes,
            "nfs_read_bytes": self.nfs_read_bytes,
            "nfs_rpcs": self.nfs_rpcs,
            "read_bytes": self.read_bytes,
            "expected_min_read_bytes": self.expected_min_read_bytes,
            "useful_logical_bytes": self.useful_logical_bytes,
            "read_amp": round(self.read_amp, 4),
            "peak_rss_mb": round(self.peak_rss_mb, 2),
            "mincore_resident_pct_after_evict": round(self.mincore_resident_pct_after_evict, 3),
            "row_count": self.row_count,
            "result_sha256": self.result_sha256,
            "notes": self.notes,
        }


def _compute_stats(values: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"median": 0.0, "iqr": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0}
    q25, q50, q75, p95 = np.percentile(arr, [25, 50, 75, 95])
    return {
        "median": float(q50),
        "iqr": float(q75 - q25),
        "p95": float(p95),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
    }


def run_measured_trials(
    experiment: str,
    engine_name: str,
    query_id: str,
    slice_name: str,
    cache_mode: str,
    threads: int,
    n_trials: int,
    cold_controller: ColdCacheController,
    evict_fn: Callable[[], None],
    execute_fn: Callable[[PhaseTimer], Tuple[ParitySummary, Dict[str, Any]]],
    expected_min_cold_bytes: int = 4096,
    daemon_pids_fn: Optional[Callable[[], Sequence[int]]] = None,
    is_daemon_engine: bool = False,
    numa_policy: str = "default",
    warmup_trials_if_warm: int = 1,
    notes: str = "",
) -> BenchmarkResult:
    """Execute `n_trials` rigorously instrumented trials for 'cold' or 'warm' cache mode."""
    assert cache_mode in ("cold", "warm"), f"Invalid cache_mode: {cache_mode}"
    is_cold = (cache_mode == "cold")
    storage_tier, storage_detail = detect_storage_tier()
    is_nfs = (storage_tier == "nfs_v42")

    if not is_cold:
        for _ in range(max(1, warmup_trials_if_warm)):
            wt = PhaseTimer()
            wt.start_total()
            execute_fn(wt)
            wt.stop_total()

    trial_records: List[TrialRecord] = []
    parity_ref: Optional[ParitySummary] = None
    all_cold_verified = True

    for t_idx in range(n_trials):
        if is_cold:
            evict_fn()

        daemon_pids = list(daemon_pids_fn()) if daemon_pids_fn else []
        io_before = cold_controller.snapshot_io(daemon_pids=daemon_pids)

        timer = PhaseTimer()
        timer.start_total()
        parity, extra = execute_fn(timer)
        wall_sec = timer.stop_total()

        daemon_pids_after = list(daemon_pids_fn()) if daemon_pids_fn else daemon_pids
        io_after = cold_controller.snapshot_io(daemon_pids=daemon_pids_after)

        subproc_rb = int(extra.get("subprocess_read_bytes", 0)) if extra else 0
        io_audit: IOAuditResult = cold_controller.audit_delta(
            before=io_before,
            after=io_after,
            is_cold=is_cold,
            expected_min_bytes=expected_min_cold_bytes if is_cold else 0,
            daemon_pids=daemon_pids_after,
            subprocess_read_bytes=subproc_rb,
            is_daemon_engine=is_daemon_engine,
            is_nfs=is_nfs,
        )
        if not io_audit.cold_io_verified:
            all_cold_verified = False

        if parity_ref is None:
            parity_ref = parity
        else:
            if parity.row_count != parity_ref.row_count or parity.result_sha256 != parity_ref.result_sha256:
                raise RuntimeError(
                    f"Non-deterministic result across trials for {engine_name}/{query_id}/{slice_name}: "
                    f"trial 0=({parity_ref.row_count}, {parity_ref.result_sha256[:12]}) vs "
                    f"trial {t_idx}=({parity.row_count}, {parity.result_sha256[:12]})"
                )

        useful_bytes = max(1, parity.useful_logical_bytes)
        read_amp = io_audit.effective_read_bytes / float(useful_bytes)

        trial_records.append(
            TrialRecord(
                trial_idx=t_idx,
                wall_sec=wall_sec,
                wall_ms=wall_sec * 1000.0,
                phases=timer.summary(),
                io_audit=io_audit.to_dict(),
                read_amp=read_amp,
                row_count=parity.row_count,
                result_sha256=parity.result_sha256,
                useful_logical_bytes=parity.useful_logical_bytes,
                extra=extra or {},
            )
        )

    assert parity_ref is not None
    walls_sec = [tr.wall_sec for tr in trial_records]
    walls_ms = [tr.wall_ms for tr in trial_records]
    st_sec = _compute_stats(walls_sec)
    st_ms = _compute_stats(walls_ms)

    def _med(vals: Sequence[float]) -> float:
        return float(statistics.median(vals)) if vals else 0.0

    result = BenchmarkResult(
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        hostname=socket.gethostname(),
        storage_tier=storage_tier,
        storage_detail=storage_detail,
        experiment=experiment,
        engine=engine_name,
        query_id=query_id,
        slice=slice_name,
        cache_mode=cache_mode,
        threads=threads,
        numa_policy=numa_policy,
        n_trials=n_trials,
        median_ms=st_ms["median"],
        iqr_ms=st_ms["iqr"],
        p95_ms=st_ms["p95"],
        min_ms=st_ms["min"],
        max_ms=st_ms["max"],
        mean_ms=st_ms["mean"],
        std_ms=st_ms["std"],
        trials_ms=[round(x, 4) for x in walls_ms],
        median_sec=st_sec["median"],
        iqr_sec=st_sec["iqr"],
        p95_sec=st_sec["p95"],
        min_sec=st_sec["min"],
        max_sec=st_sec["max"],
        t_io=_med([tr.phases["t_io"] for tr in trial_records]),
        t_decode=_med([tr.phases["t_decode"] for tr in trial_records]),
        t_filter=_med([tr.phases["t_filter"] for tr in trial_records]),
        t_sym=_med([tr.phases["t_sym"] for tr in trial_records]),
        t_pack=_med([tr.phases["t_pack"] for tr in trial_records]),
        t_other=_med([tr.phases["t_other"] for tr in trial_records]),
        fadvise_applied=is_cold,
        cold_io_verified=(all_cold_verified if is_cold else True),
        cold_io_all_trials_verified=all_cold_verified,
        proc_io_read_bytes=int(_med([tr.io_audit["proc_read_bytes"] + tr.io_audit["daemon_read_bytes"] for tr in trial_records])),
        nvme_read_bytes=int(_med([tr.io_audit["nvme_read_bytes_total"] for tr in trial_records])),
        nfs_read_bytes=int(_med([tr.io_audit["nfs_read_bytes_total"] for tr in trial_records])),
        nfs_rpcs=int(_med([tr.io_audit["nfs_total_rpcs"] for tr in trial_records])),
        read_bytes=int(_med([tr.io_audit["effective_read_bytes"] for tr in trial_records])),
        expected_min_read_bytes=expected_min_cold_bytes if is_cold else 0,
        useful_logical_bytes=parity_ref.useful_logical_bytes,
        read_amp=_med([tr.read_amp for tr in trial_records]),
        peak_rss_mb=max(tr.io_audit["peak_rss_mb"] for tr in trial_records),
        mincore_resident_pct_after_evict=_med(
            [tr.io_audit["mincore_resident_pct_after_evict"] for tr in trial_records]
        ),
        row_count=parity_ref.row_count,
        result_sha256=parity_ref.result_sha256,
        aggregates=parity_ref.aggregates,
        trials=[asdict(tr) for tr in trial_records],
        notes=notes,
    )
    return result


class ResultStore:
    """Atomic append-only JSONL + structured CSV/JSON writer for PDBBench results."""

    def __init__(self, out_dir: Path, run_name: str) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.run_name = run_name
        self.jsonl_path = self.out_dir / f"{run_name}.jsonl"
        self.csv_path = self.out_dir / f"{run_name}.csv"
        self.json_path = self.out_dir / f"{run_name}.json"
        self.records: List[BenchmarkResult] = []

    def append(self, rec: BenchmarkResult) -> None:
        self.records.append(rec)
        with open(self.jsonl_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(rec), sort_keys=True) + "\n")
            fh.flush()
        self._rewrite_csv_and_json()

    def _rewrite_csv_and_json(self) -> None:
        if not self.records:
            return
        flat_rows = [r.to_flat_csv_row() for r in self.records]
        fieldnames = list(flat_rows[0].keys())
        tmp_csv = self.csv_path.with_suffix(".csv.tmp")
        with open(tmp_csv, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(flat_rows)
        os.replace(tmp_csv, self.csv_path)

        tmp_json = self.json_path.with_suffix(".json.tmp")
        with open(tmp_json, "w", encoding="utf-8") as fh:
            json.dump([asdict(r) for r in self.records], fh, indent=2)
        os.replace(tmp_json, self.json_path)
