#!/usr/bin/env bash
# =============================================================================
# MolStore & PDBBench — End-to-End PVLDB Vol. 20 Reproduction Script
# Usage:
#   bash artifact/reproduce.sh --scale 1pct|10pct|100pct [--stage all|env|build|audit|bench|figures] [--threads 64] [--trials 5]
# =============================================================================
set -euo pipefail

SCALE="1pct"
STAGE="all"
THREADS="64"
TRIALS="5"
MOLSTORE_ONLY="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --scale)         SCALE="$2"; shift 2 ;;
    --stage)         STAGE="$2"; shift 2 ;;
    --threads)       THREADS="$2"; shift 2 ;;
    --trials)        TRIALS="$2"; shift 2 ;;
    --pdb-dir)       PDBBENCH_SOURCE_PDB="$2"; shift 2 ;;
    --work-dir)      PDBBENCH_BASE="$2"; shift 2 ;;
    --molstore-only) MOLSTORE_ONLY="1"; shift ;;
    -h|--help)
      echo "Usage: $0 --scale {1pct|10pct|100pct} [--stage {all|env|build|audit|bench|figures}] [--threads 64] [--trials 5] [--pdb-dir DIR] [--work-dir DIR] [--molstore-only]"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

case "${SCALE}" in
  1pct|10pct|100pct) ;;
  *) echo "Invalid --scale '${SCALE}'. Expected 1pct, 10pct, or 100pct." >&2; exit 1 ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

export PDBBENCH_BASE="${PDBBENCH_BASE:-/n1_ssd3/users/gaoxing.guo/pdb_pvldb}"
export PDBBENCH_ENV="${PDBBENCH_ENV:-${PDBBENCH_BASE}/env}"
export PDBBENCH_SOURCE_PDB="${PDBBENCH_SOURCE_PDB:-/n1_ssd2/share/data/pdb/cif_all_260510}"
export PDBBENCH_RESULTS_DIR="${PDBBENCH_RESULTS_DIR:-${REPO_ROOT}/results/final_100pct}"

mkdir -p "${PDBBENCH_RESULTS_DIR}" "${REPO_ROOT}/tests/audit_reports"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] [reproduce:${SCALE}] $*"; }

run_env() {
  log "Stage 1/5: Provisioning user-space toolchain & building C++20/AVX-512 MolStore..."
  if [[ ! -f "${PDBBENCH_ENV}/activate_env.sh" ]]; then
    bash "${REPO_ROOT}/env/setup_zp_nc01.sh"
  fi
  # shellcheck disable=SC1090
  source "${PDBBENCH_ENV}/activate_env.sh"

  CMAKE_EXTRA=()
  if [[ -n "${MOLSTORE_GEMMI_INCLUDE:-}" ]]; then
    CMAKE_EXTRA+=("-DGEMMI_INCLUDE_DIR=${MOLSTORE_GEMMI_INCLUDE}")
  fi
  if [[ -n "${MOLSTORE_ZSTD_PREFIX:-}" ]]; then
    CMAKE_EXTRA+=("-DZSTD_INCLUDE_DIR=${MOLSTORE_ZSTD_PREFIX}/include" "-DZSTD_LIBRARY=${MOLSTORE_ZSTD_PREFIX}/lib/libzstd.so")
  fi
  CMAKE_EXTRA+=("-DPython3_EXECUTABLE=$(command -v python3)")

  cmake -S "${REPO_ROOT}/molstore" -B "${PDBBENCH_BASE}/molstore_build/build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_FLAGS="-O3 -march=native -DNDEBUG" \
    "${CMAKE_EXTRA[@]}"
  ninja -C "${PDBBENCH_BASE}/molstore_build/build"
  "${PDBBENCH_BASE}/molstore_build/build/test_molstore_cpp"
  cp -f "${REPO_ROOT}/molstore/python/molstore/"_molstore_cpp*.so "${PDBBENCH_BASE}/molstore_build/"
  cp -f "${PDBBENCH_BASE}/molstore_build/build/molstore_cli" "${PDBBENCH_BASE}/molstore_build/"
}

run_build() {
  log "Stage 2/5: Building manifests, MolStore (${SCALE}), and baselines..."
  # shellcheck disable=SC1090
  source "${PDBBENCH_ENV}/activate_env.sh"

  mkdir -p "${PDBBENCH_BASE}/manifests" "${PDBBENCH_BASE}/engines/molstore"
  if [[ ! -f "${PDBBENCH_BASE}/manifests/corpus_manifest.parquet" ]]; then
    if [[ ! -f "${PDBBENCH_BASE}/manifests/corpus_scan_raw.tsv" ]]; then
      if [[ ! -x "${PDBBENCH_BASE}/manifests/scan_corpus" ]]; then
        log "Compiling C++20 corpus scanner (manifests/scan_corpus.cpp)..."
        g++ -O3 -std=c++20 -pthread "${REPO_ROOT}/manifests/scan_corpus.cpp" -o "${PDBBENCH_BASE}/manifests/scan_corpus"
      fi
      log "Scanning raw mmCIF corpus -> corpus_scan_raw.tsv (${THREADS} threads)..."
      "${PDBBENCH_BASE}/manifests/scan_corpus" \
        "${PDBBENCH_SOURCE_PDB}" \
        "${PDBBENCH_BASE}/manifests/corpus_scan_raw.tsv" \
        "${THREADS}"
    fi
    python "${REPO_ROOT}/manifests/build_manifests.py" \
      --raw-tsv "${PDBBENCH_BASE}/manifests/corpus_scan_raw.tsv" \
      --out-dir "${PDBBENCH_BASE}/manifests"
  fi

  # Export TSV manifest for target slice and ingest into MolStore (LPT enabled by default)
  python "${REPO_ROOT}/molstore/scripts/export_manifest_tsv.py" \
    --manifest "${PDBBENCH_BASE}/manifests/corpus_manifest.parquet" \
    --out-dir "${PDBBENCH_BASE}/manifests" \
    --slices "${SCALE}" \
    --asym-root "${PDBBENCH_SOURCE_PDB}/unfiltered_asym_mmcifs" \
    --asm-root "${PDBBENCH_SOURCE_PDB}/unfiltered_assembly_mmcifs"

  "${PDBBENCH_BASE}/molstore_build/build/molstore_cli" ingest \
    "${PDBBENCH_BASE}/manifests/slice_${SCALE}.tsv" \
    "${PDBBENCH_BASE}/engines/molstore/slice_${SCALE}" \
    --threads "${THREADS}" \
    --buffer-json "${REPO_ROOT}/manifests/buffer_ccds.json"

  if [[ "${MOLSTORE_ONLY}" != "1" ]]; then
    # Build all 10 fairly tuned baselines for target slice
    python "${REPO_ROOT}/baselines/run_all_baselines.py" \
      --slice "slice_${SCALE}" \
      --workers "${THREADS}" \
      --resume
  else
    log "Skipping external baselines (--molstore-only)."
  fi
}

run_audit() {
  log "Stage 3/5: Running unit self-tests and independent 0-ULP lossless + SE(3) multiset audits..."
  # shellcheck disable=SC1090
  source "${PDBBENCH_ENV}/activate_env.sh"
  export PYTHONPATH="${PDBBENCH_BASE}/molstore_build:${REPO_ROOT}/molstore/python:${REPO_ROOT}:${PYTHONPATH:-}"

  # Unit self-tests (including per-atom multiset drop+dup negative self-test)
  pytest -v \
    "${REPO_ROOT}/tests/test_assembly_parity.py" \
    "${REPO_ROOT}/tests/test_cold_cache_audit.py" \
    "${REPO_ROOT}/tests/test_query_parity.py"

  # Full corpus lossless round-trip audit (0-ULP + optional BinaryCIF precision loss proof)
  BCIF_ARGS=()
  if [[ -d "${PDBBENCH_BASE}/engines/bcif/slice_${SCALE}/asym" ]]; then
    BCIF_ARGS=(--bcif-dir "${PDBBENCH_BASE}/engines/bcif/slice_${SCALE}/asym" --measure-bcif)
  fi
  python "${REPO_ROOT}/tests/test_lossless_roundtrip.py" \
    --manifest "${PDBBENCH_BASE}/manifests/corpus_manifest.parquet" \
    --molstore-dir "${PDBBENCH_BASE}/engines/molstore/slice_${SCALE}" \
    --module-path "${PDBBENCH_BASE}/molstore_build" \
    --slice "${SCALE}" --all-high-prec "${BCIF_ARGS[@]}" \
    --workers "${THREADS}" \
    --out "${REPO_ROOT}/tests/audit_reports/repro_lossless_${SCALE}.json"

  # Virtual assembly & per-atom multiset SE(3) cofactor-inverse pushdown + boundary-shell audit
  python "${REPO_ROOT}/tests/test_assembly_parity.py" \
    --manifest "${PDBBENCH_BASE}/manifests/corpus_manifest.parquet" \
    --molstore-dir "${PDBBENCH_BASE}/engines/molstore/slice_${SCALE}" \
    --module-path "${PDBBENCH_BASE}/molstore_build" \
    --slice "${SCALE}" --tol-angstrom 1e-4 \
    --workers "${THREADS}" \
    --out "${REPO_ROOT}/tests/audit_reports/repro_assembly_${SCALE}.json"
}

run_bench() {
  log "Stage 4/5: Running verified cold/warm PDBBench sweeps, ablations, & ML1-ML3 (${SCALE})..."
  # shellcheck disable=SC1090
  source "${PDBBENCH_ENV}/activate_env.sh"
  export PYTHONPATH="${PDBBENCH_BASE}/molstore_build:${REPO_ROOT}/molstore/python:${REPO_ROOT}:${PYTHONPATH:-}"

  local MAIN_PHASE="full_100pct"
  if [[ "${SCALE}" == "1pct" ]]; then MAIN_PHASE="parity_1pct"; fi
  if [[ "${SCALE}" == "10pct" ]]; then MAIN_PHASE="parity_10pct"; fi

  # Main Cold & Warm Q1-Q11 sweep across all engines (also emits cross-engine parity hashes)
  python -m bench.run_bench --phase "${MAIN_PHASE}" --slice "${SCALE}" --cache cold warm \
    --threads "${THREADS}" --trials "${TRIALS}" --output-dir "${PDBBENCH_RESULTS_DIR}"

  # 5-Step Incremental Waterfall Ablation + Codec Microbenchmark
  python -m bench.run_bench --phase waterfall --slice "${SCALE}" --cache cold warm \
    --threads "${THREADS}" --trials "${TRIALS}" --output-dir "${PDBBENCH_RESULTS_DIR}"
  python -m bench.run_bench --phase codec --slice "${SCALE}" --output-dir "${PDBBENCH_RESULTS_DIR}"

  # Skew deciles, corpus scaling, NUMA thread scaling, and ML1-ML3 GPU/CPU dataloading
  python -m bench.run_bench --phase skew --slice "${SCALE}" --cache cold \
    --threads "${THREADS}" --trials "${TRIALS}" --output-dir "${PDBBENCH_RESULTS_DIR}"
  python -m bench.run_bench --phase scaling --cache cold \
    --threads "${THREADS}" --trials "${TRIALS}" --output-dir "${PDBBENCH_RESULTS_DIR}"
  python -m bench.run_bench --phase threads --slice "${SCALE}" --cache cold warm \
    --trials "${TRIALS}" --output-dir "${PDBBENCH_RESULTS_DIR}"
  python -m bench.run_bench --phase ml --slice "${SCALE}" --cache cold warm \
    --threads "${THREADS}" --trials "${TRIALS}" --output-dir "${PDBBENCH_RESULTS_DIR}"

  # Independent post-benchmark cold-cache & cross-engine parity audits
  python "${REPO_ROOT}/tests/test_cold_cache_audit.py" \
    --results-dir "${PDBBENCH_RESULTS_DIR}" \
    --build-metrics "${REPO_ROOT}/baselines/build_metrics.json" \
    --min-trials "${TRIALS}" \
    --out "${REPO_ROOT}/tests/audit_reports/repro_cold_io_${SCALE}.json"
  python "${REPO_ROOT}/tests/test_query_parity.py" \
    --results-dir "${PDBBENCH_RESULTS_DIR}" \
    --slice "${SCALE}" \
    --out "${REPO_ROOT}/tests/audit_reports/repro_query_parity_${SCALE}.json"
}

run_figures() {
  log "Stage 5/5: Regenerating verified LaTeX macros, tables, vector PDFs, and paper PDF..."
  python "${REPO_ROOT}/paper/scripts/generate_macros_and_figs.py"

  if command -v pdflatex >/dev/null 2>&1; then
    (
      cd "${REPO_ROOT}/paper"
      pdflatex -interaction=nonstopmode main.tex
      bibtex main
      pdflatex -interaction=nonstopmode main.tex
      pdflatex -interaction=nonstopmode main.tex
    )
    log "Compiled manuscript -> ${REPO_ROOT}/paper/main.pdf"
  else
    log "pdflatex not found in PATH; generated_macros.tex and figures/fig*.pdf are ready for compilation."
  fi
}

case "${STAGE}" in
  env)     run_env ;;
  build)   run_build ;;
  audit)   run_audit ;;
  bench)   run_bench ;;
  figures) run_figures ;;
  all)     run_env; run_build; run_audit; run_bench; run_figures ;;
  *) echo "Invalid --stage '${STAGE}'." >&2; exit 1 ;;
esac

log "Reproduction stage '${STAGE}' at scale '${SCALE}' completed successfully."
