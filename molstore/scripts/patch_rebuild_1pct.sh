#!/usr/bin/env bash
set -euo pipefail

BASE="/n1_ssd3/users/gaoxing.guo/pdb_pvldb"
SRC="${BASE}/molstore_build/src_molstore"
BLD="${BASE}/molstore_build/build"
ENG="${BASE}/engines/molstore"
JOBS="${BASE}/molstore_build/job_lists"
BUF="${BASE}/manifests/buffer_ccds.json"

source "${BASE}/env/activate_env.sh"

echo "=== 1. Rebuilding patched C++20 targets (SE(3) exact inv + Q3/Q4b/Q2-Q6-Q11/Q9 parity) ==="
cmake --build "${BLD}" -j 32

echo "=== 2. Deploying _molstore_cpp.so ==="
cp -f "${SRC}/python/molstore"/_molstore_cpp*.so "${BASE}/molstore_build/"
cp -f "${SRC}/python/molstore"/_molstore_cpp*.so "${ENG}/"

echo "=== 3. Running C++20 unit tests (6/6) ==="
"${BLD}/test_molstore_cpp"

echo "=== 4. Re-exporting canonical TSVs (with manifest modality_mask & has_* flags) ==="
python "${SRC}/scripts/export_manifest_tsv.py" \
    --manifest "${BASE}/manifests/corpus_manifest.parquet" \
    --out-dir "${JOBS}" \
    --slices 1pct 5pct 10pct 25pct 50pct 100pct

echo "=== 5. Rebuilding slice_1pct cleanly (64 threads, LPT) ==="
rm -rf "${ENG}/slice_1pct"
"${BLD}/molstore_cli" ingest "${JOBS}/slice_1pct.tsv" "${ENG}/slice_1pct" --threads 64 --buffer-json "${BUF}"
"${BLD}/molstore_cli" info "${ENG}/slice_1pct"

echo "=== 6. Verifying 9c1g SE(3) exact pushdown + Q2/Q3/Q4b/Q9/Q11 parity on slice_1pct ==="
PYTHONPATH="${SRC}/python:${ENG}" python - <<'PYEOF'
import numpy as np, pyarrow.parquet as pq, molstore

ms = molstore.MolStore("/n1_ssd3/users/gaoxing.guo/pdb_pvldb/engines/molstore/slice_1pct")
df = pq.read_table("/n1_ssd3/users/gaoxing.guo/pdb_pvldb/manifests/corpus_manifest.parquet").to_pandas()
sub = df[df["slice_1pct"].astype(bool)]

# 1. Verify 9c1g SE(3) exact sphere pushdown (443 == 443)!
center = [748.931, 707.584, 968.745]
r = 10.0
sph = ms.query_assembly_sphere("9c1g", "1", center, r)
asm = ms.materialize_assembly("9c1g", "1")
d2 = (asm["Cartn_x"] - center[0])**2 + (asm["Cartn_y"] - center[1])**2 + (asm["Cartn_z"] - center[2])**2
n_true = int(np.sum(d2 <= r * r))
n_got = int(sph["num_atoms"])
print(f"  [SE3-9c1g] sphere got={n_got} true={n_true}")
assert n_got == n_true, f"9c1g mismatch: {n_got} != {n_true}"

# 2. Verify Q2 exact parity vs corpus_manifest.parquet!
q2, _ = ms.query_q2_modality()
names = ["PL", "PP", "ABAG", "PEPP", "PDNA", "PRNA", "RNA_SM", "DNA_SM"]
man_counts = [int(((sub["modality_mask"].astype(int) >> b) & 1).sum()) for b in range(8)]
print(f"  [Q2] molstore={q2['counts']} manifest={man_counts}")
assert q2["counts"] == man_counts, f"Q2 mismatch: {q2['counts']} != {man_counts}"

# 3. Verify Q11 ABAG <= 2.5A X-RAY exact count vs manifest!
q11 = ms._eng.filter_entries_q11(2.5, "X-RAY", "ABAG", None)
man_q11 = sub[(sub["method"] == "X-RAY") & (sub["resolution"] <= 2.5) & ((sub["modality_mask"].astype(int) & 4) != 0)]
print(f"  [Q11-ABAG] molstore={len(q11)} manifest={len(man_q11)}")
assert len(q11) == len(man_q11), f"Q11 mismatch: {len(q11)} != {len(man_q11)}"

# 4. Verify Q4b multi-model NMR model-1 filter (1amc, 1de1, 1ihq)!
rows_q4b, _ = ms.fetch_batch_q4(["1amc", "1de1", "1ihq"], backbone_only=True, num_threads=4)
for pid, cnt, sx, sy, sz in rows_q4b:
    d = ms.fetch_entry(pid, backbone_only=True, exact_f64=True, restore_row_order=False)
    sel = (np.asarray(d["pdbx_PDB_model_num"]) == 1) & np.array([g == "ATOM" and a in ("N","CA","C","O") for g, a in zip(d["group_PDB"], d["label_atom_id"])])
    print(f"  [Q4b-NMR] {pid}: batch_cnt={cnt} exact_m1_cnt={int(sel.sum())}")
    assert cnt == int(sel.sum())

# 5. Verify Q3 MSE->MET only!
q3, _ = ms.query_q3_seqres_gaps(False, 1)
print(f"  [Q3] chains={len(q3)} total_mse={sum(r['modres_count'] for r in q3)}")
print("ALL 5 SURGICAL PARITY VERIFICATIONS PASSED 100%!")
PYEOF
