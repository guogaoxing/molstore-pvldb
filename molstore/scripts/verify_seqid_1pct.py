#!/usr/bin/env python3
import csv
import time
from concurrent.futures import ProcessPoolExecutor
import gemmi
import numpy as np
import molstore

TSV = "/n1_ssd3/users/gaoxing.guo/pdb_pvldb/molstore_build/job_lists/slice_1pct.tsv"
DB = "/n1_ssd3/users/gaoxing.guo/pdb_pvldb/engines/molstore/slice_1pct"

_MS = None
def _init_worker():
    global _MS
    _MS = molstore.MolStore(DB)

def parse_i32(s):
    if not s or s in (".", "?"):
        return -1
    try:
        return int(s)
    except ValueError:
        return -1

def check_one(item):
    pid, path = item
    da = _MS.fetch_entry(pid, backbone_only=False, exact_f64=True, restore_row_order=True)
    doc = gemmi.cif.read_file(path)
    blk = doc.sole_block()
    tbl = blk.find("_atom_site.", ["id", "?auth_seq_id", "?label_seq_id"])
    n = len(tbl)
    ms_aseq = da["auth_seq_id"]
    ms_lseq = da["label_seq_id"]
    ms_aid = da["id"]
    if len(ms_aseq) != n:
        return (pid, False, False, f"count {len(ms_aseq)} != {n}")
    gt_aid = np.fromiter((max(0, parse_i32(r[0])) for r in tbl), dtype=np.uint32, count=n)
    gt_aseq = np.fromiter((parse_i32(r[1]) if r.has(1) else -1 for r in tbl), dtype=np.int32, count=n)
    gt_lseq = np.fromiter((parse_i32(r[2]) if r.has(2) else -1 for r in tbl), dtype=np.int32, count=n)
    has_neg = bool(np.any(gt_aseq <= 0))
    ok = bool(np.array_equal(ms_aseq, gt_aseq) and np.array_equal(ms_lseq, gt_lseq) and np.array_equal(ms_aid, gt_aid))
    if not ok:
        ad = int(np.sum(ms_aseq != gt_aseq))
        ld = int(np.sum(ms_lseq != gt_lseq))
        id_d = int(np.sum(ms_aid != gt_aid))
        return (pid, False, has_neg, f"aseq_diff={ad} lseq_diff={ld} id_diff={id_d}")
    return (pid, True, has_neg, "")

def main():
    t0 = time.perf_counter()
    jobs = []
    with open(TSV, "r", encoding="utf-8") as f:
        for r in csv.reader(f, delimiter="\t"):
            if len(r) >= 2 and r[0].lower() != "pdb_id":
                jobs.append((r[0].lower(), r[1]))
    # Sort descending by size/idx so giant entries start first (LPT!)
    jobs_sorted = sorted(jobs, key=lambda x: -int(x[0] in ("9fqr", "6ncl", "1m4x")))
    n_ok = 0
    n_neg = 0
    fails = []
    with ProcessPoolExecutor(max_workers=32, initializer=_init_worker) as ex:
        for pid, ok, has_neg, msg in ex.map(check_one, jobs_sorted, chunksize=8):
            if has_neg:
                n_neg += 1
            if ok:
                n_ok += 1
            else:
                fails.append((pid, msg))
            if pid in ("1bon", "1sdj", "9fqr", "6ncl"):
                print(f"  [TARGET] {pid}: ok={ok} has_neg_or_zero_aseq={has_neg} {msg}")
    dt = time.perf_counter() - t0
    print(f"FULL SLICE_1PCT INT-COL AUDIT: {n_ok}/{len(jobs)} PASS, {n_neg} entries with auth_seq_id<=0, fails={len(fails)} ({dt:.2f}s)")
    for pid, msg in fails[:20]:
        print(f"  FAIL {pid}: {msg}")
    assert len(fails) == 0, f"{len(fails)} failures!"

if __name__ == "__main__":
    main()
