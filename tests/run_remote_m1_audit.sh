#!/usr/bin/env bash
set -euo pipefail

source /n1_ssd3/users/gaoxing.guo/pdb_pvldb/env/activate_env.sh
BASE=/n1_ssd3/users/gaoxing.guo/pdb_pvldb
TDIR="$BASE/tmp_cache/arch_critic_tests"
ADIR="$BASE/tmp_cache/arch_critic_audits"
mkdir -p "$TDIR" "$ADIR"

echo "=== [0/3] DISK SAFETY CHECK ==="
df -h /n1_ssd1 /n1_ssd2 /n1_ssd3

BCIF_ARG=""
if [ -d "$BASE/engines/bcif/slice_1pct/asym" ]; then
    BCIF_ARG="--bcif-dir $BASE/engines/bcif/slice_1pct/asym --measure-bcif"
    echo "BCIF asym dir found -> enabling Biotite BinaryCIF precision-loss audit!"
elif [ -d "$BASE/engines/bcif/asym" ]; then
    BCIF_ARG="--bcif-dir $BASE/engines/bcif/asym --measure-bcif"
    echo "BCIF asym dir found -> enabling Biotite BinaryCIF precision-loss audit!"
else
    echo "BCIF asym dir not found -> skipping BCIF check"
fi

echo "=== [1/3] 0-ULP BIT-EXACT LOSSLESS ROUND-TRIP (ALL 2,531 ENTRIES OF slice_1pct) ==="
python "$TDIR/test_lossless_roundtrip.py" \
    --manifest "$BASE/manifests/corpus_manifest.parquet" \
    --molstore-dir "$BASE/engines/molstore/slice_1pct" \
    --module-path "$BASE/molstore_build" \
    --slice 1pct --n-stratified 2531 --all-high-prec $BCIF_ARG \
    --workers 32 --out "$ADIR/m1_lossless_1pct.json" || echo "AUDIT_1_EXIT=$?"

echo "=== [2/3] VIRTUAL ASSEMBLY & SE(3) T_k^-1 PUSHDOWN PARITY (500 ENTRIES OF slice_1pct) ==="
python "$TDIR/test_assembly_parity.py" \
    --manifest "$BASE/manifests/corpus_manifest.parquet" \
    --molstore-dir "$BASE/engines/molstore/slice_1pct" \
    --module-path "$BASE/molstore_build" \
    --slice 1pct --n-entries 500 --tol-angstrom 1e-4 \
    --workers 24 --out "$ADIR/m1_assembly_1pct.json" || echo "AUDIT_2_EXIT=$?"

echo "=== [3/3] COLD ANISOTROP ISOLATION & ENGINE STATS ==="
python - << 'PY'
import sys, os, json, ctypes, mmap
sys.path.insert(0, "/n1_ssd3/users/gaoxing.guo/pdb_pvldb/molstore_build")
import _molstore_cpp as ms
db_dir = "/n1_ssd3/users/gaoxing.guo/pdb_pvldb/engines/molstore/slice_1pct"
eng = ms.MolStoreEngine()
eng.open(db_dir)
print("STATS:", json.dumps(eng.stats()))
eng.advise_cold_cache()
aniso_files = sorted(f for f in os.listdir(db_dir) if "aniso" in f)
print("ANISO_FILES:", aniso_files)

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

before = {af: res_pages(os.path.join(db_dir, af)) for af in aniso_files}
for pid in eng.all_pdb_ids()[:250]:
    _ = eng.fetch_entry(pid, backbone_only=False, exact_f64=True, restore_row_order=False, include_anisotrop=False)
after = {af: res_pages(os.path.join(db_dir, af)) for af in aniso_files}
print("ANISO_PAGES_BEFORE_250_COORD_FETCHES:", before)
print("ANISO_PAGES_AFTER_250_COORD_FETCHES:", after)
PY
