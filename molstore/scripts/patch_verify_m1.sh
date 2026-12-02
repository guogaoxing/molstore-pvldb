#!/usr/bin/env bash
set -euo pipefail

BASE="/n1_ssd3/users/gaoxing.guo/pdb_pvldb"
SRC="${BASE}/molstore_build/src_molstore"
BLD="${BASE}/molstore_build/build"
ENG="${BASE}/engines/molstore"
JOBS="${BASE}/molstore_build/job_lists"
BUF="${BASE}/manifests/buffer_ccds.json"

source "${BASE}/env/activate_env.sh"

echo "=== 1. Rebuilding patched C++20 targets ==="
cmake --build "${BLD}" -j 32

echo "=== 2. Deploying _molstore_cpp.so ==="
cp -f "${SRC}/python/molstore"/_molstore_cpp*.so "${BASE}/molstore_build/"
cp -f "${SRC}/python/molstore"/_molstore_cpp*.so "${ENG}/"

echo "=== 3. Running C++20 unit tests (6/6 incl. negative auth_seq_id & INT32_MIN) ==="
"${BLD}/test_molstore_cpp"

echo "=== 4. Rebuilding slice_1pct cleanly (64 threads, LPT) ==="
rm -rf "${ENG}/slice_1pct"
"${BLD}/molstore_cli" ingest "${JOBS}/slice_1pct.tsv" "${ENG}/slice_1pct" --threads 64 --buffer-json "${BUF}"
"${BLD}/molstore_cli" info "${ENG}/slice_1pct"

echo "=== 5. Verifying 1bon, 1sdj, 9fqr, 6ncl & negative/zero auth_seq_id across slice_1pct ==="
PYTHONPATH="${SRC}/python:${ENG}" python - <<'PYEOF'
import gemmi, numpy as np, molstore
ms = molstore.MolStore("/n1_ssd3/users/gaoxing.guo/pdb_pvldb/engines/molstore/slice_1pct")
for pid in ["1bon", "1sdj", "9fqr", "6ncl"]:
    path = f"/n1_ssd2/share/data/pdb/cif_all_260510/asym_mmcifs/{pid[1:3]}/{pid}.cif"
    doc = gemmi.cif.read_file(path)
    blk = doc.sole_block()
    tbl = blk.find("_atom_site.", ["auth_seq_id", "?label_seq_id", "Cartn_x", "Cartn_y", "Cartn_z"])
    gt_aseq = np.array([int(r[0]) if r[0] not in (".", "?") else -2147483648 for r in tbl], dtype=np.int32)
    gt_lseq = np.array([int(r[1]) if (r.has(1) and r[1] not in (".", "?")) else -2147483648 for r in tbl], dtype=np.int32)
    da = ms.read_entry_full(pid, exact_f64=True)
    order = np.argsort(da["orig_row_idx"])
    ms_aseq = da["auth_seq_id"][order]
    ms_lseq = da["label_seq_id"][order]
    aseq_diff = int(np.sum(ms_aseq != gt_aseq))
    lseq_diff = int(np.sum(ms_lseq != gt_lseq))
    print(f"  {pid}: n={len(gt_aseq)} min_aseq={gt_aseq.min()} aseq_diff={aseq_diff} lseq_diff={lseq_diff}")
    assert aseq_diff == 0 and lseq_diff == 0, f"MISMATCH on {pid}!"
print("ALL TARGETED NEGATIVE/ZERO auth_seq_id & label_seq_id CHECKS PASSED 0-DIFF!")
PYEOF

PYTHONPATH="${SRC}/python:${ENG}" python "${SRC}/scripts/audit_m1.py"
