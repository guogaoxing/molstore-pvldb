#!/usr/bin/env bash
set -euo pipefail

BASE="/n1_ssd3/users/gaoxing.guo/pdb_pvldb"
SRC="${BASE}/molstore_build/src_molstore"
BLD="${BASE}/molstore_build/build"
ENG="${BASE}/engines/molstore"
JOBS="${BASE}/molstore_build/job_lists"
BUF="${BASE}/manifests/buffer_ccds.json"

source "${BASE}/env/activate_env.sh"

echo "=== MolStore Milestone 2: Full 100% Corpus + Scaling Slices + Ablation Variants ==="
df -h /n1_ssd3

# Ensure all slice TSVs (incl. canonical modality_mask & has_* flags) are exported
python "${SRC}/scripts/export_manifest_tsv.py" \
    --manifest "${BASE}/manifests/corpus_manifest.parquet" \
    --out-dir "${JOBS}" \
    --slices 1pct 5pct 10pct 25pct 50pct 100pct

# 1. Scaling slices: 5%, 10%, 25%, 50%, 100% (all 253,119 PDB entries!)
for SL in 5pct 10pct 25pct 50pct 100pct; do
    echo ">>> Ingesting slice_${SL} (128 threads, LPT)..."
    rm -rf "${ENG}/slice_${SL}"
    "${BLD}/molstore_cli" ingest \
        "${JOBS}/slice_${SL}.tsv" \
        "${ENG}/slice_${SL}" \
        --threads 128 \
        --buffer-json "${BUF}"
    "${BLD}/molstore_cli" info "${ENG}/slice_${SL}"
    df -h /n1_ssd3
done

# 2. Physical Ablation Variants on slice_1pct and slice_10pct (for PVLDB 5-step waterfall + storage ablation!)
for SL in 1pct 10pct; do
    echo ">>> Building ablation variants for slice_${SL}..."
    # Variant A: --no-stardelta (raw float64 + Zstd-L3, no CA-StarDelta / atom-role tiering)
    rm -rf "${ENG}/${SL}_no_stardelta"
    "${BLD}/molstore_cli" ingest "${JOBS}/slice_${SL}.tsv" "${ENG}/${SL}_no_stardelta" \
        --threads 64 --buffer-json "${BUF}" --no-stardelta

    # Variant B: --no-two-tier --no-morton (flat unaligned frames, no Tier-B Morton tiles)
    rm -rf "${ENG}/${SL}_no_twotier"
    "${BLD}/molstore_cli" ingest "${JOBS}/slice_${SL}.tsv" "${ENG}/${SL}_no_twotier" \
        --threads 64 --buffer-json "${BUF}" --no-two-tier --no-morton

    # Variant C: --no-morton (two-tier skew packing, but linear tiles without Morton ordering)
    rm -rf "${ENG}/${SL}_no_morton"
    "${BLD}/molstore_cli" ingest "${JOBS}/slice_${SL}.tsv" "${ENG}/${SL}_no_morton" \
        --threads 64 --buffer-json "${BUF}" --no-morton
done

# 3. Also build LPT vs No-LPT ingestion skew ablation on slice_10pct (to quantify elimination of 24.5s skew stall!)
echo ">>> Running LPT vs No-LPT ingestion skew ablation on slice_10pct..."
rm -rf "${ENG}/10pct_no_lpt"
"${BLD}/molstore_cli" ingest "${JOBS}/slice_10pct.tsv" "${ENG}/10pct_no_lpt" \
    --threads 128 --buffer-json "${BUF}" --no-lpt

# 4. Run full AVX-512 Codec Microbenchmark on 2,000 stratified entries from slice_100pct!
echo ">>> Running C++20 AVX-512 Codec Microbenchmark (2,000 entries from slice_100pct)..."
"${BLD}/molstore_cli" bench-codec "${ENG}/slice_100pct" \
    --max-entries 2000 --iters 10 \
    --out "${ENG}/codec_microbench_100pct.json"

# 5. Consolidate all build metrics into engines/molstore/molstore_build_metrics.json
python - <<'PYEOF'
import json
from pathlib import Path

eng = Path("/n1_ssd3/users/gaoxing.guo/pdb_pvldb/engines/molstore")
summary = {}
for p in sorted(eng.glob("*/ingest_metrics.json")):
    name = p.parent.name
    summary[name] = json.loads(p.read_text(encoding="utf-8"))

out = eng / "molstore_build_metrics.json"
out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("=== Consolidated MolStore Build Metrics ===")
for k, v in summary.items():
    gb = v["output_total_bytes"] / 1e9
    in_gb = v["input_asym_bytes"] / 1e9
    print(f"  {k:20s}: entries={v['entries_ingested']:7d}  atoms={v['total_atoms']:11d}  "
          f"in={in_gb:6.2f}GB -> out={gb:6.2f}GB ({v['compression_ratio_vs_asym']:5.2f}x)  "
          f"wall={v['wall_seconds']:6.2f}s ({v['throughput_mb_s']:7.1f} MB/s)  RSS={v['peak_rss_mb']:.0f}MB")
PYEOF

df -h /n1_ssd3
echo "=== MILESTONE 2 COMPLETE! ==="
