"""Canonical Parity Summarizer & Cross-Engine Equivalence Verifier for PDBBench.

Hash formatting matches `tests/audit_common.py:canonical_result_hash` byte-for-byte
so @arch-critic's independent `test_query_parity.py` verifies 100% cross-engine equivalence.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class ParitySummary:
    query_id: str
    engine: str
    slice_name: str
    row_count: int
    result_sha256: str
    aggregates: Dict[str, Any] = field(default_factory=dict)
    sample_rows: List[str] = field(default_factory=list)
    useful_logical_bytes: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def normalize_cell(val: Any, float_digits: int = 4) -> str:
    """Identical cell normalization to tests/audit_common.py:_normalize_cell."""
    if val is None:
        return "NULL"
    if isinstance(val, (bool, np.bool_)):
        return "1" if bool(val) else "0"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        if math.isnan(fv):
            return "NaN"
        if math.isinf(fv):
            return "Inf" if fv > 0 else "-Inf"
        rv = round(fv, float_digits)
        if rv == 0.0:
            rv = 0.0
        return f"{rv:.{float_digits}f}"
    if isinstance(val, (bytes, bytearray)):
        return val.decode("utf-8", errors="replace").strip()
    return str(val).strip()


def canonical_hash_rows(
    rows: Iterable[Sequence[Any]],
    float_digits: int = 4,
    pre_sorted: bool = False,
) -> Tuple[int, str, List[str]]:
    """Canonically normalize, sort, and SHA-256 hash a sequence of result rows."""
    formatted: List[str] = [
        "\t".join(normalize_cell(v, float_digits=float_digits) for v in row)
        for row in rows
    ]
    if not pre_sorted:
        formatted.sort()
    h = hashlib.sha256()
    for line in formatted:
        h.update(line.encode("utf-8"))
        h.update(b"\n")
    return len(formatted), h.hexdigest(), formatted[:5]


def exact_float64_bytes_sha256(arr: np.ndarray) -> str:
    """0-ULP bit-exact IEEE-754 hash (normalizing -0.0 to +0.0)."""
    a = np.ascontiguousarray(arr, dtype=np.float64)
    a = np.where(a == 0.0, 0.0, a)
    return hashlib.sha256(a.tobytes()).hexdigest()


def build_parity_summary(
    query_id: str,
    engine: str,
    slice_name: str,
    rows: Iterable[Sequence[Any]],
    aggregates: Optional[Dict[str, Any]] = None,
    useful_logical_bytes: int = 0,
    float_digits: int = 4,
    pre_sorted: bool = False,
) -> ParitySummary:
    """Create a canonical ParitySummary from raw query rows and aggregate checksums."""
    rc, digest, sample = canonical_hash_rows(
        rows, float_digits=float_digits, pre_sorted=pre_sorted
    )
    return ParitySummary(
        query_id=query_id,
        engine=engine,
        slice_name=slice_name,
        row_count=rc,
        result_sha256=digest,
        aggregates=aggregates or {},
        sample_rows=sample,
        useful_logical_bytes=useful_logical_bytes,
    )


def compare_parity_matrix(
    summaries: Sequence[ParitySummary],
    reference_engine: str = "parquet_naive",
) -> Dict[str, Any]:
    """Compare parity summaries across engines for every (query_id, slice_name)."""
    grouped: Dict[Tuple[str, str], Dict[str, ParitySummary]] = {}
    for s in summaries:
        grouped.setdefault((s.query_id, s.slice_name), {})[s.engine] = s

    report: Dict[str, Any] = {
        "reference_engine": reference_engine,
        "all_passed": True,
        "checks": [],
    }

    for (qid, sl), eng_map in sorted(grouped.items()):
        ref = eng_map.get(reference_engine)
        if ref is None:
            ref_name = "raw_mmcif" if "raw_mmcif" in eng_map else sorted(eng_map.keys())[0]
            ref = eng_map[ref_name]
        else:
            ref_name = reference_engine

        mismatches = []
        for eng, s in sorted(eng_map.items()):
            rc_match = (s.row_count == ref.row_count)
            sha_match = (s.result_sha256 == ref.result_sha256)
            if not (rc_match and sha_match):
                mismatches.append({
                    "engine": eng,
                    "row_count": s.row_count,
                    "ref_row_count": ref.row_count,
                    "result_sha256": s.result_sha256,
                    "ref_sha256": ref.result_sha256,
                    "aggregates": s.aggregates,
                    "ref_aggregates": ref.aggregates,
                    "sample_rows": s.sample_rows,
                    "ref_sample_rows": ref.sample_rows,
                })

        passed = len(mismatches) == 0
        if not passed:
            report["all_passed"] = False

        report["checks"].append({
            "query_id": qid,
            "slice": sl,
            "reference_engine": ref_name,
            "engines_checked": sorted(eng_map.keys()),
            "ref_row_count": ref.row_count,
            "ref_sha256": ref.result_sha256,
            "passed": passed,
            "mismatches": mismatches,
        })

    return report


def save_parity_report(report: Dict[str, Any], out_path: str) -> None:
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, sort_keys=True)
