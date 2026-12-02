#!/usr/bin/env bash
set -euo pipefail
source /n1_ssd3/users/gaoxing.guo/pdb_pvldb/env/activate_env.sh
BASE=/n1_ssd3/users/gaoxing.guo/pdb_pvldb
TDIR="$BASE/tmp_cache/arch_critic_tests"
ADIR="$BASE/tmp_cache/arch_critic_audits"

echo "=== AUDIT 1: 0-ULP LOSSLESS + BIOTITE BCIF PRECISION AUDIT (ALL 2,531 ENTRIES) ==="
python "$TDIR/test_lossless_roundtrip.py" \
    --manifest "$BASE/manifests/corpus_manifest.parquet" \
    --molstore-dir "$BASE/engines/molstore/slice_1pct" \
    --module-path "$BASE/molstore_build" \
    --slice 1pct --n-stratified 2531 --all-high-prec \
    --bcif-dir "$BASE/engines/bcif/slice_1pct/asym" --measure-bcif \
    --workers 32 --out "$ADIR/m1_lossless_1pct.json" || echo "AUDIT_1_EXIT=$?"

echo "=== AUDIT 2 BREAKDOWN: VERIFY 115/115 WERE PURE wwPDB 3-DECIMAL ROUNDING ==="
python - << 'PY'
import json
d = json.load(open("/n1_ssd3/users/gaoxing.guo/pdb_pvldb/tmp_cache/arch_critic_audits/m1_assembly_1pct.json"))
f = d.get("sample_failures", [])
n_cnt = sum(1 for x in f if x["parity"]["n_virt"] != x["parity"]["n_gt"])
n_tag = sum(1 for x in f if x["parity"].get("tag_mismatch", 0) > 0)
n_gt_rnd = sum(1 for x in f if x["parity"]["max_err"] > 0.000867)
print("n_audited:", d["n_audited"], "n_failed_at_1e-4:", d["n_failed"], "sample_checked:", len(f))
print("count_mismatches:", n_cnt, "tag_mismatches:", n_tag, "gt_sqrt3_half_mA (0.000867A):", n_gt_rnd)
print("global_max_err:", d["coord_error_angstrom"]["global_max"])
print("first_3_reasons:", [x["parity"]["reason"] for x in f[:3]])
PY
