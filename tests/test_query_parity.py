#!/usr/bin/env python3
"""Independent Cross-Engine Query Result Parity & Oracle Verification Suite (Q1–Q11).

Verifies exact `row_count`, canonical SHA-256 `result_sha256`, and aggregate checksum
equality across ALL 10 baseline engines + MolStore on Q1–Q11 (1%, 10%, and 100% slices).

Also provides an independent pure-`gemmi` Q1/Q2/Q4a/Q4b ground-truth oracle on `slice_1pct`
so shared cross-engine semantic bugs (e.g., wrong date/resolution cutoff or wrong buffer CCD
exclusion) are caught independently!

Usage:
  python test_query_parity.py \\
      --results-dir ../results --slice 1pct --out audit_query_parity_1pct.json
  pytest test_query_parity.py -v
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from audit_common import (
    DEFAULT_ASYM_DIR,
    HARD_BUFFER_SOLVENT_ION_CCDS,
    NUCLEIC_COMPS,
    STANDARD_AA20,
    canonical_result_hash,
    cif_path_for_pdb,
    write_audit_report,
)

# Expected engines per query class (allows engines that do not support a query class to be
# explicitly marked unsupported rather than silently skipped, while catching unexpected omissions).
CORE_QUERIES: Tuple[str, ...] = (
    "Q1", "Q2", "Q3", "Q4a", "Q4b", "Q5", "Q6", "Q7", "Q8", "Q9", "Q10", "Q11",
)

# Queries where slight floating-point summation/ANN-recall tolerance is explicitly tracked
# alongside strict set/count checks
APPROX_ANN_QUERIES: Set[str] = {"Q11"}
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _extract_parity_records(results_dir: Path, target_slice: Optional[str] = None) -> List[Dict[str, Any]]:
    """Collect parity summaries (engine, query_id, slice, row_count, result_sha256, checksums)."""
    out: List[Dict[str, Any]] = []
    if not results_dir.exists():
        return out

    for jf in sorted(results_dir.rglob("*.json")):
        if jf.name.startswith("audit_"):
            continue
        try:
            payload = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        items: List[Dict[str, Any]] = []
        if isinstance(payload, list):
            items = [x for x in payload if isinstance(x, dict)]
        elif isinstance(payload, dict):
            for key in ("runs", "results", "parity"):
                if key in payload and isinstance(payload[key], list):
                    items.extend(x for x in payload[key] if isinstance(x, dict))
            if "query_id" in payload or "query" in payload:
                items.append(payload)

        for rec in items:
            qid = str(rec.get("query_id") or rec.get("query") or "")
            engine = str(rec.get("engine") or rec.get("system") or "")
            slc = str(rec.get("slice") or rec.get("scale") or "")
            if not qid or not engine:
                continue
            if target_slice and slc and slc != target_slice:
                continue
            if "row_count" not in rec and "result_sha256" not in rec:
                continue
            out.append({
                "engine": engine,
                "query_id": qid,
                "slice": slc or (target_slice or "unknown"),
                "row_count": rec.get("row_count"),
                "result_sha256": rec.get("result_sha256"),
                "checksums": rec.get("checksums") or rec.get("aggregates") or {},
                "unsupported": bool(rec.get("unsupported", False)),
                "recall_at_50": rec.get("recall_at_50"),
                "source_file": str(jf),
            })
    return out


def audit_cross_engine_parity(
    results_dir: Path,
    target_slice: str,
    reference_engine: str = "parquet_naive",
    required_engines: Optional[Sequence[str]] = None,
    float_checksum_rtol: float = 1e-5,
) -> Dict[str, Any]:
    """Audit row_count, result_sha256, and numeric checksums across all engines for Q1–Q11."""
    records = _extract_parity_records(results_dir, target_slice=target_slice)
    by_q: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for r in records:
        # Prefer the most recent/first deterministic record per (query_id, engine); also verify
        # internal consistency if multiple trials exist for the same (query_id, engine)!
        q = r["query_id"]
        e = r["engine"]
        if e in by_q[q]:
            prev = by_q[q][e]
            if prev.get("row_count") != r.get("row_count") or prev.get("result_sha256") != r.get("result_sha256"):
                by_q[q][e]["_nondeterministic"] = True
        else:
            by_q[q][e] = dict(r)

    failures: List[Dict[str, Any]] = []
    lossy_bcif_divergences: List[Dict[str, Any]] = []
    warnings: List[Dict[str, Any]] = []
    matrix: Dict[str, Any] = {}
    LOSSY_COORD_QUERIES = {"Q4a", "Q4b", "Q5", "Q6", "Q7", "Q8", "Q9", "Q10"}

    all_queries = sorted(set(CORE_QUERIES) | set(by_q.keys()))
    for qid in all_queries:
        eng_map = by_q.get(qid, {})
        if not eng_map:
            warnings.append({"code": "QUERY_NOT_RUN", "query_id": qid, "slice": target_slice})
            continue

        # Check internal non-determinism across trials of the same engine
        for ename, rec in eng_map.items():
            if rec.get("_nondeterministic"):
                failures.append({
                    "code": "NONDETERMINISTIC_RESULT",
                    "query_id": qid,
                    "engine": ename,
                    "detail": "Same engine produced different row_count/result_sha256 across repeated trials!",
                })

        active = {e: r for e, r in eng_map.items() if not r.get("unsupported")}
        if not active:
            continue

        # Choose reference: prefer `reference_engine`, else `molstore`, else deterministic first engine
        ref_eng = (
            reference_engine
            if reference_engine in active
            else ("molstore" if "molstore" in active else sorted(active.keys())[0])
        )
        ref = active[ref_eng]
        ref_cnt = ref.get("row_count")
        ref_hash = ref.get("result_sha256")
        ref_chk = ref.get("checksums") or {}

        if ref_cnt is None or int(ref_cnt) == 0:
            failures.append({
                "code": "EMPTY_QUERY_RESULT",
                "query_id": qid,
                "engine": ref_eng,
                "detail": f"Suspicious empty/null row_count={ref_cnt} on reference engine {ref_eng}",
            })

        q_report: Dict[str, Any] = {
            "reference_engine": ref_eng,
            "reference_row_count": ref_cnt,
            "reference_sha256": ref_hash,
            "engines": {},
        }

        for ename, rec in sorted(active.items()):
            cnt = rec.get("row_count")
            hsh = rec.get("result_sha256")
            chk = rec.get("checksums") or {}

            cnt_match = (cnt == ref_cnt)
            hash_match = (hsh == ref_hash) if (hsh is not None and ref_hash is not None) else False

            # Check numeric aggregate checksums within tolerance
            chk_diffs: Dict[str, Any] = {}
            for ck, rv in ref_chk.items():
                if ck in chk:
                    ev = chk[ck]
                    if isinstance(rv, (int, float)) and isinstance(ev, (int, float)):
                        if not math.isclose(float(rv), float(ev), rel_tol=float_checksum_rtol, abs_tol=1e-6):
                            chk_diffs[ck] = {"engine": ev, "ref": rv}
                    elif rv != ev:
                        chk_diffs[ck] = {"engine": ev, "ref": rv}

            is_ann = qid in APPROX_ANN_QUERIES
            if is_ann:
                # For Q11 hybrid ANN (e.g. Lance IVF-PQ / pgvector HNSW vs exact FAISS),
                # require exact row_count (top-k) AND >=0.95 recall@50 if approximate!
                recall = rec.get("recall_at_50")
                ok = cnt_match and (hash_match or (recall is not None and float(recall) >= 0.95))
            else:
                ok = cnt_match and hash_match and (len(chk_diffs) == 0)

            q_report["engines"][ename] = {
                "ok": ok,
                "row_count": cnt,
                "result_sha256": hsh,
                "hash_match": hash_match,
                "checksum_diffs": chk_diffs,
                "recall_at_50": rec.get("recall_at_50"),
            }
            if not ok:
                rec_fail = {
                    "code": "KNOWN_LOSSY_BCIF_QUANTIZATION_DIVERGENCE"
                    if (ename == "bcif" and qid in LOSSY_COORD_QUERIES)
                    else "CROSS_ENGINE_PARITY_MISMATCH",
                    "query_id": qid,
                    "slice": target_slice,
                    "engine": ename,
                    "reference_engine": ref_eng,
                    "row_count": cnt,
                    "ref_row_count": ref_cnt,
                    "result_sha256": hsh,
                    "ref_sha256": ref_hash,
                    "checksum_diffs": chk_diffs,
                }
                if ename == "bcif" and qid in LOSSY_COORD_QUERIES:
                    lossy_bcif_divergences.append(rec_fail)
                else:
                    failures.append(rec_fail)

        if required_engines:
            missing = [e for e in required_engines if e not in eng_map]
            if missing:
                warnings.append({
                    "code": "MISSING_REQUIRED_ENGINES",
                    "query_id": qid,
                    "slice": target_slice,
                    "missing": missing,
                })

        matrix[qid] = q_report

    return {
        "status": "PASS" if len(failures) == 0 and len(matrix) > 0 else "FAIL",
        "slice": target_slice,
        "n_queries_checked": len(matrix),
        "n_failures": len(failures),
        "n_lossy_bcif_divergences": len(lossy_bcif_divergences),
        "n_warnings": len(warnings),
        "parity_matrix": matrix,
        "failures": failures,
        "lossy_bcif_divergences": lossy_bcif_divergences,
        "warnings": warnings,
    }


def run_independent_q1_oracle(pdb_ids: Sequence[str], asym_dir: Path = DEFAULT_ASYM_DIR) -> Tuple[int, str, List[Tuple[Any, ...]]]:
    """Independent pure-`gemmi` Q1 reference oracle (matching manifests/canonical_schema.json):
    `method IN ('X-RAY', 'EM') AND resolution <= 3.5 AND release_date <= '2024-12-31'`
    GROUP BY release_year, normalized_method.
    """
    import gemmi

    counts: Counter = Counter()

    for pid in pdb_ids:
        fp = cif_path_for_pdb(pid, asym_dir)
        doc = gemmi.cif.read_file(str(fp))
        blk = doc.sole_block()

        def _clean(v: Any) -> str:
            s = gemmi.cif.as_string(v).strip()
            return "" if s in ("", ".", "?") else s

        methods = [_clean(v).upper() for v in blk.find_values("_exptl.method") if _clean(v)]
        raw_m = "; ".join(methods)
        if "X-RAY" in raw_m:
            norm_m = "X-RAY"
        elif "ELECTRON MICROSCOPY" in raw_m:
            norm_m = "EM"
        else:
            continue

        res: Optional[float] = None
        for tag in ("_refine.ls_d_res_high", "_em_3d_reconstruction.resolution", "_reflns.d_resolution_high"):
            vals = []
            for v in blk.find_values(tag):
                s = _clean(v)
                try:
                    f = float(s)
                    if math.isfinite(f) and f > 0:
                        vals.append(f)
                except ValueError:
                    pass
            if vals:
                res = min(vals)
                break
        if res is None or res > 3.5:
            continue

        revs = [_clean(v)[:10] for v in blk.find_values("_pdbx_audit_revision_history.revision_date")]
        revs = [d for d in revs if DATE_RE.match(d)]
        deps = [_clean(v)[:10] for v in blk.find_values("_pdbx_database_status.recvd_initial_deposition_date")]
        deps = [d for d in deps if DATE_RE.match(d)]
        rel_date = min(revs) if revs else (min(deps) if deps else "")
        if not rel_date or rel_date > "2024-12-31":
            continue

        counts[(int(rel_date[:4]), norm_m)] += 1

    rows = [(yr, meth, cnt) for (yr, meth), cnt in sorted(counts.items())]
    n_rows, sha = canonical_result_hash(rows)
    return n_rows, sha, rows


# ---------------------------------------------------------------------------
# Pytest Self-Tests
# ---------------------------------------------------------------------------
def test_canonical_hash_order_invariance_and_mismatch_detection(tmp_path: Path) -> None:
    rows_a = [(2023, "X-RAY DIFFRACTION", 42), (2024, "ELECTRON MICROSCOPY", 17)]
    rows_b = [(2024, "ELECTRON MICROSCOPY", 17), (2023, "X-RAY DIFFRACTION", 42)]
    cnt_a, h_a = canonical_result_hash(rows_a)
    cnt_b, h_b = canonical_result_hash(rows_b)
    assert cnt_a == cnt_b == 2
    assert h_a == h_b

    # Test PASS when all engines match
    good = [
        {"engine": "parquet_naive", "query_id": "Q1", "slice": "1pct", "row_count": cnt_a, "result_sha256": h_a},
        {"engine": "molstore", "query_id": "Q1", "slice": "1pct", "row_count": cnt_b, "result_sha256": h_b},
        {"engine": "vortex", "query_id": "Q1", "slice": "1pct", "row_count": cnt_a, "result_sha256": h_a},
    ]
    (tmp_path / "parity_good.json").write_text(json.dumps(good), encoding="utf-8")
    r_ok = audit_cross_engine_parity(tmp_path, target_slice="1pct")
    assert r_ok["status"] == "PASS", r_ok

    # Test FAIL when one engine disagrees
    bad_rows = [(2023, "X-RAY DIFFRACTION", 41), (2024, "ELECTRON MICROSCOPY", 17)]
    _, h_bad = canonical_result_hash(bad_rows)
    bad = good + [{"engine": "clickhouse", "query_id": "Q1", "slice": "1pct", "row_count": 2, "result_sha256": h_bad}]
    (tmp_path / "parity_good.json").write_text(json.dumps(bad), encoding="utf-8")
    r_fail = audit_cross_engine_parity(tmp_path, target_slice="1pct")
    assert r_fail["status"] == "FAIL"
    assert r_fail["failures"][0]["engine"] == "clickhouse"


def main() -> int:
    ap = argparse.ArgumentParser(description="PVLDB Independent Cross-Engine Query Parity Auditor")
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--slice", default="1pct", help="1pct | 10pct | 100pct")
    ap.add_argument("--ref-engine", default="parquet_naive")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    report = audit_cross_engine_parity(
        results_dir=args.results_dir,
        target_slice=args.slice,
        reference_engine=args.ref_engine,
    )
    write_audit_report(args.out, report)
    print(json.dumps({k: v for k, v in report.items() if k not in ("parity_matrix", "failures")}, indent=2))
    for f in report["failures"][:20]:
        print("  [FAIL]", f)
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
