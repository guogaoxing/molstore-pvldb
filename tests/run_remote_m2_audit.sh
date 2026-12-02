#!/usr/bin/env bash
set -euo pipefail

source /n1_ssd3/users/gaoxing.guo/pdb_pvldb/env/activate_env.sh
BASE=/n1_ssd3/users/gaoxing.guo/pdb_pvldb
TDIR="$BASE/tmp_cache/arch_critic_tests"
ADIR="$BASE/tmp_cache/arch_critic_audits"
mkdir -p "$TDIR" "$ADIR"

echo "=== [0/3] DISK SAFETY CHECK (MILESTONE 2 - 100PCT) ==="
df -h /n1_ssd1 /n1_ssd2 /n1_ssd3

BCIF_ARG=""
if [ -d "$BASE/engines/bcif/slice_100pct/asym" ]; then
    N_BCIF=$(find "$BASE/engines/bcif/slice_100pct/asym" -type f -name '*.bcif*' 2>/dev/null | wc -l || true)
    echo "BCIF slice_100pct/asym files found: $N_BCIF"
    if [ "${N_BCIF:-0}" -ge 250000 ]; then
        BCIF_ARG="--bcif-dir $BASE/engines/bcif/slice_100pct/asym --measure-bcif"
        echo "BCIF 100pct complete -> enabling Biotite BinaryCIF precision-loss audit!"
    fi
fi

echo "=== [1/3] 0-ULP BIT-EXACT LOSSLESS ROUND-TRIP (10,000 STRATIFIED + 100% OF ALL 17,141 5-6 DEC ENTRIES ON slice_100pct) ==="
python "$TDIR/test_lossless_roundtrip.py" \
    --manifest "$BASE/manifests/corpus_manifest.parquet" \
    --molstore-dir "$BASE/engines/molstore/slice_100pct" \
    --module-path "$BASE/molstore_build" \
    --slice 100pct --n-stratified 10000 --all-high-prec $BCIF_ARG \
    --workers 48 --out "$ADIR/m2_lossless_100pct.json" || echo "M2_AUDIT_1_EXIT=$?"

echo "=== [2/3] VIRTUAL ASSEMBLY & SE(3) T_k^-1 PUSHDOWN PARITY (>=2,000 ENTRIES INCL. TOP-20 CAPSIDS ON slice_100pct) ==="
python "$TDIR/test_assembly_parity.py" \
    --manifest "$BASE/manifests/corpus_manifest.parquet" \
    --molstore-dir "$BASE/engines/molstore/slice_100pct" \
    --module-path "$BASE/molstore_build" \
    --slice 100pct --n-entries 2050 --tol-angstrom 1e-4 \
    --workers 32 --out "$ADIR/m2_assembly_100pct.json" || echo "M2_AUDIT_2_EXIT=$?"

echo "=== [3/3] COLD ANISOTROP ISOLATION (mincore) ON slice_100pct ==="
python - << 'PY'
import sys, os, json, ctypes, mmap
sys.path.insert(0, "/n1_ssd3/users/gaoxing.guo/pdb_pvldb/molstore_build")
import _molstore_cpp as ms

db_dir = "/n1_ssd3/users/gaoxing.guo/pdb_pvldb/engines/molstore/slice_100pct"
out_path = "/n1_ssd3/users/gaoxing.guo/pdb_pvldb/tmp_cache/arch_critic_audits/m2_aniso_isolation_100pct.json"
eng = ms.MolStoreEngine()
eng.open(db_dir)
stats = eng.stats()
print("100PCT STATS:", json.dumps(stats))
eng.advise_cold_cache()
aniso_files = sorted(f for f in os.listdir(db_dir) if "aniso" in f and f.endswith(".mstr"))

libc = ctypes.CDLL("libc.so.6")
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
libc.mmap.restype = ctypes.c_void_p
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]

def res_pages(fp):
    fd = os.open(fp, os.O_RDONLY)
    sz = os.fstat(fd).st_size
    if sz <= 0:
        os.close(fd)
        return (0, 0)
    npages = (sz + 4095) // 4096
    ptr = libc.mmap(None, sz, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
    vec = (ctypes.c_ubyte * npages)()
    libc.mincore(ctypes.c_void_p(ptr), ctypes.c_size_t(sz), ctypes.byref(vec))
    r = sum(1 for b in vec if (b & 1))
    libc.munmap(ctypes.c_void_p(ptr), ctypes.c_size_t(sz))
    os.close(fd)
    return (r, npages)

for af in aniso_files:
    p = os.path.join(db_dir, af)
    fd = os.open(p, os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)

before_tot = [0, 0]
for af in aniso_files:
    r, n = res_pages(os.path.join(db_dir, af))
    before_tot[0] += r; before_tot[1] += n

for pid in eng.all_pdb_ids()[:500]:
    _ = eng.fetch_entry(pid, backbone_only=False, exact_f64=True, restore_row_order=False, include_anisotrop=False)

after_tot = [0, 0]
for af in aniso_files:
    r, n = res_pages(os.path.join(db_dir, af))
    after_tot[0] += r; after_tot[1] += n

rep = {
    "status": "PASS" if (before_tot[0] == 0 and after_tot[0] == 0) else "FAIL",
    "slice": "100pct",
    "n_anisotrop_files": len(aniso_files),
    "n_coord_fetches": 500,
    "pages_before": {"resident": before_tot[0], "total": before_tot[1]},
    "pages_after": {"resident": after_tot[0], "total": after_tot[1]},
    "engine_stats": stats,
}
with open(out_path, "w") as f:
    json.dump(rep, f, indent=2)
print("ANISO_ISOLATION_100PCT:", json.dumps(rep, indent=2))
PY
