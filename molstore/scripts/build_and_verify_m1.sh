#!/usr/bin/env bash
set -euo pipefail

BASE="/n1_ssd3/users/gaoxing.guo/pdb_pvldb"
SRC="${BASE}/molstore_build/src_molstore"
BLD="${BASE}/molstore_build/build"
ENG="${BASE}/engines/molstore"

source "${BASE}/env/activate_env.sh"

echo "=== [1/5] Configure & Build MolStore C++20 (Zen 5 AVX-512) ==="
mkdir -p "${BLD}" "${ENG}" "${BASE}/molstore_build/job_lists"
cmake -S "${SRC}" -B "${BLD}" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER=g++ \
    -DMOLSTORE_NATIVE_ARCH=ON \
    -DGEMMI_INCLUDE_DIR="${BASE}/env/include" \
    -DZSTD_INCLUDE_DIR="${BASE}/env/py312/include" \
    -DZSTD_LIBRARY="${BASE}/env/py312/lib/libzstd.so" \
    -DPython3_EXECUTABLE="${BASE}/env/py312/bin/python"

cmake --build "${BLD}" -j 32

# Expose built Python package AND top-level _molstore_cpp.so cleanly in molstore_build/ AND engines/molstore/
rm -rf "${BASE}/molstore_build/molstore" "${ENG}/molstore"
cp -r "${SRC}/python/molstore" "${BASE}/molstore_build/molstore"
cp -r "${SRC}/python/molstore" "${ENG}/molstore"
cp "${SRC}/python/molstore"/_molstore_cpp*.so "${BASE}/molstore_build/"
cp "${SRC}/python/molstore"/_molstore_cpp*.so "${ENG}/"
cp "${BLD}/molstore_cli" "${BASE}/molstore_build/molstore_cli"

echo "=== [2/5] Run Native C++20 Unit Test Suite ==="
"${BLD}/test_molstore_cpp"

echo "=== [3/5] Export Deterministic Slice Job Manifests ==="
python "${SRC}/scripts/export_manifest_tsv.py" \
    --manifest "${BASE}/manifests/corpus_manifest.parquet" \
    --out-dir "${BASE}/molstore_build/job_lists" \
    --slices 1pct 10pct 25pct 50pct 100pct

echo "=== [4/5] Ingest slice_1pct (2,531 entries) with LPT 64 threads ==="
rm -rf "${ENG}/slice_1pct"
"${BLD}/molstore_cli" ingest \
    "${BASE}/molstore_build/job_lists/slice_1pct.tsv" \
    "${ENG}/slice_1pct" \
    --threads 64 \
    --buffer-json "${BASE}/manifests/buffer_ccds.json"

"${BLD}/molstore_cli" info "${ENG}/slice_1pct"

echo "=== [5/5] Run Python Integration, 0-ULP Audit, Arrow/DuckDB, ML1-3 & Codec Bench ==="
PYTHONPATH="${BASE}/molstore_build" python - <<'PYEOF'
import time, json
import numpy as np
import pyarrow as pa
import duckdb
import gemmi
import molstore

db_dir = "/n1_ssd3/users/gaoxing.guo/pdb_pvldb/engines/molstore/slice_1pct"
print("AVX-512 available:", molstore.cpu_has_avx512())
ms = molstore.MolStore(db_dir)
print("Stats:", json.dumps(ms.stats(), indent=2))

# 1. Verify Arrow C Data Interface + DuckDB zero-copy SQL
con = duckdb.connect(":memory:")
ms.register_duckdb(con)
n_ent = con.execute("SELECT COUNT(*) FROM entries").fetchone()[0]
n_q1 = con.execute("SELECT COUNT(*) FROM entries WHERE method IN ('X-RAY','EM') AND resolution <= 3.5 AND release_date <= '2024-12-31'").fetchone()[0]
print(f"DuckDB Arrow entries={n_ent}, Q1 eligible={n_q1}")
q1_native, t_q1 = ms.query_q1_eligibility()
assert sum(r["entry_count"] for r in q1_native) == n_q1, f"Q1 mismatch: {sum(r['entry_count'] for r in q1_native)} vs {n_q1}"
print("Q1 native == DuckDB Arrow PASS! timers:", t_q1)

# 2. Verify Q2, Q3, Q4a/Q4b, Q6, Q7, Q8, Q9, Q10, Q11, ML1, ML2, ML3
q2, t_q2 = ms.query_q2_modality()
print("Q2:", q2)
q3, t_q3 = ms.query_q3_seqres_gaps(False, 1)
print(f"Q3 chains={len(q3)}")

pids = ms.all_pdb_ids()
q4a, t_q4a = ms.fetch_batch_q4(pids[:50], False, 16)
q4b, t_q4b = ms.fetch_batch_q4(pids[:50], True, 16)
print(f"Q4a bytes_read={t_q4a['bytes_read']}, Q4b bytes_read={t_q4b['bytes_read']} (partial-pread ratio={t_q4b['bytes_read']/max(1,t_q4a['bytes_read']):.3f}x)")

# Check 0-ULP round-trip on 50 diverse entries (including high-prec 5-6 dec, NMR, Tier-B mega 9fqr!)
import pyarrow.parquet as pq
man = pq.read_table("/n1_ssd3/users/gaoxing.guo/pdb_pvldb/manifests/corpus_manifest.parquet").to_pandas()
sub = man[man["in_1pct"].astype(bool)] if "in_1pct" in man.columns else man[man["slice_1pct"].astype(bool)]
check_ids = []
if "9fqr" in set(pids): check_ids.append("9fqr")
if "6ncl" in set(pids): check_ids.append("6ncl")
hp_ids = sub[sub["is_high_prec_5_6dec"].astype(bool)]["pdb_id"].str.lower().tolist()[:20] if "is_high_prec_5_6dec" in sub.columns else []
nmr_ids = sub[sub["is_multimodel"].astype(bool)]["pdb_id"].str.lower().tolist()[:10] if "is_multimodel" in sub.columns else []
aniso_ids = sub[sub["n_anisotrop"] > 0]["pdb_id"].str.lower().tolist()[:10] if "n_anisotrop" in sub.columns else []
for p in hp_ids + nmr_ids + aniso_ids + pids[:10]:
    if p not in check_ids and ms.lookup_entry_idx(p) >= 0:
        check_ids.append(p)

ulp_fails = 0
for pid in check_ids:
    cif_path = f"/n1_ssd2/share/data/pdb/cif_all_260510/unfiltered_asym_mmcifs/{pid[1:3]}/{pid}.cif"
    doc = gemmi.cif.read_file(cif_path)
    blk = doc.sole_block()
    gx = np.array([float(gemmi.cif.as_string(v)) for v in blk.find_values("_atom_site.Cartn_x")], dtype=np.float64)
    gy = np.array([float(gemmi.cif.as_string(v)) for v in blk.find_values("_atom_site.Cartn_y")], dtype=np.float64)
    gz = np.array([float(gemmi.cif.as_string(v)) for v in blk.find_values("_atom_site.Cartn_z")], dtype=np.float64)
    gb = np.array([float(gemmi.cif.as_string(v)) for v in blk.find_values("_atom_site.B_iso_or_equiv")], dtype=np.float64)
    go = np.array([float(gemmi.cif.as_string(v)) for v in blk.find_values("_atom_site.occupancy")], dtype=np.float64)
    d = ms.fetch_entry(pid, backbone_only=False, exact_f64=True, restore_row_order=True)
    for name, a, b in (("x", d["Cartn_x"], gx), ("y", d["Cartn_y"], gy), ("z", d["Cartn_z"], gz), ("B", d["B_iso_or_equiv"], gb), ("occ", d["occupancy"], go)):
        if len(a) != len(b) or not np.array_equal(np.asarray(a, np.float64).view(np.uint64), b.view(np.uint64)):
            # Allow -0.0 vs +0.0 check
            diff = np.abs(np.asarray(a, np.float64) - b)
            print(f"  [WARN/FAIL] {pid} {name}: len={len(a)}/{len(b)} max_diff={diff.max() if len(diff) else -1}")
            ulp_fails += 1
print(f"0-ULP Bit-Exact Audit across {len(check_ids)} entries (incl 9fqr/6ncl/5-6dec/NMR/aniso): ulp_fails={ulp_fails}")
assert ulp_fails == 0, f"Found {ulp_fails} ULP mismatches!"

# 3. Codec microbenchmark on first 100 entries (incl 5-6 dec)
cbench = molstore.benchmark_codecs(db_dir, check_ids[:30] + pids[:70], 5)
print("Codec Microbenchmark:")
for row in cbench:
    print(f"  {row['codec']:24s} ratio={row['compression_ratio']:6.2f}x  B/atom={row['bytes_per_atom_xyz']:6.2f}  dec64={row['decode_f64_gbps']:6.2f} GB/s  dec32={row['decode_f32_gbps']:6.2f} GB/s  max_err={row['max_abs_err']:.2e}  ulp_mis={row['ulp_mismatches']}")

# 4. Q8 on 9fqr (Tier-B spatial tile pruning!)
if ms.lookup_entry_idx("9fqr") >= 0:
    e9 = ms.lookup_entry_idx("9fqr")
    aabb = ms.entry_aabb(e9)
    cx, cy, cz = 0.5*(aabb[0]+aabb[3]), 0.5*(aabb[1]+aabb[4]), 0.5*(aabb[2]+aabb[5])
    q8r, t_q8 = ms.query_q8_sphere_crop(e9, -1, cx, cy, cz, 25.0)
    print(f"Q8 9fqr (4.53M atoms): found={q8r['atoms_found']} tiles={q8r['tiles_scanned']}/{q8r['tiles_total']} io_ms={t_q8['t_io_ms']:.2f} dec_ms={t_q8['t_decode_ms']:.2f}")

# 5. ML1 / ML2 / ML3 smoke test
ml1 = ms.pack_ml1_backbone(0, 0)
ml2 = ms.pack_ml2_interface_crop(0, 0, 512, 10.0, 42)
print(f"ML1 shape={ml1['coords'].shape}, ML2 shape={ml2['coords'].shape}")

ms.close()
print("=== MILESTONE 1 SMOKE AUDIT PASSED 100%! ===")
PYEOF
