#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# Reproducible User-Space Toolchain Setup for MolStore & PDBBench on zp-nc01
# - Zero sudo / zero Docker
# - Zero writes to /n1_ssd1 (100% full) or small $HOME caches
# - Uses fast regional mirrors (Aliyun PyPI + TUNA conda-forge) with official fallback
# =============================================================================

BASE="/n1_ssd3/users/gaoxing.guo/pdb_pvldb"
CACHE="$BASE/tmp_cache"
ENV_ROOT="$BASE/env"
MAMBA_BIN="/n1_ssd4/users/gaoxing.guo/miniforge3/bin/mamba"
CONDA_FORGE_MIRROR="https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge"
PYPI_MIRROR="https://mirrors.aliyun.com/pypi/simple/"

mkdir -p "$BASE"/{env,manifests,engines,molstore_build,bench_results,tmp_cache,pgdata}
mkdir -p "$CACHE"/{tmp,pip,uv,conda_pkgs,xdg,mamba,duckdb_home}
mkdir -p "$ENV_ROOT"/{bin,include,lib,src,duckdb_extensions}

export TMPDIR="$CACHE/tmp"
export TEMP="$CACHE/tmp"
export TMP="$CACHE/tmp"
export PIP_CACHE_DIR="$CACHE/pip"
export UV_CACHE_DIR="$CACHE/uv"
export CONDA_PKGS_DIRS="$CACHE/conda_pkgs"
export XDG_CACHE_HOME="$CACHE/xdg"
export XDG_CONFIG_HOME="$CACHE/xdg"
export PATH="$ENV_ROOT/py312/bin:$ENV_ROOT/bin:$PATH"

# Kill any lingering old uv process from interrupted run
pkill -f "$ENV_ROOT/py312/bin/uv" 2>/dev/null || true

echo "[1/7] Checking disk headroom on /n1_ssd3..."
df -h /n1_ssd3

echo "[2/7] Creating Python 3.12 + C++ dev environment at $ENV_ROOT/py312..."
if [ ! -x "$ENV_ROOT/py312/bin/python" ]; then
    "$MAMBA_BIN" create -y -p "$ENV_ROOT/py312" -c "$CONDA_FORGE_MIRROR" --override-channels \
        python=3.12 pip cmake ninja pybind11 zstd lz4-c zlib libgomp pkg-config
else
    echo "  -> $ENV_ROOT/py312 already exists, verifying C++ libs..."
fi

PY="$ENV_ROOT/py312/bin/python"
UV="$ENV_ROOT/py312/bin/uv"
if [ ! -x "$UV" ]; then
    "$ENV_ROOT/py312/bin/pip" install -i "$PYPI_MIRROR" uv
fi

echo "[3/7] Installing Python benchmark/ML/columnar packages via Aliyun PyPI mirror (strictly fast domestic mirror)..."
"$UV" pip install --python "$PY" \
    --no-progress \
    --default-index "$PYPI_MIRROR" \
    duckdb \
    pyarrow \
    polars \
    pylance \
    vortex-data \
    "zarr>=3.0" \
    zstandard \
    lz4 \
    gemmi \
    biotite \
    faiss-cpu \
    numpy \
    scipy \
    pandas \
    matplotlib \
    seaborn \
    pybind11 \
    cmake \
    ninja \
    pytest \
    psutil \
    psycopg2-binary \
    pgvector \
    webdataset \
    tqdm \
    sympy \
    filelock \
    jinja2 \
    fsspec \
    typing-extensions \
    networkx

# Reuse matching Python 3.12.16 RTX 6000D cu130 PyTorch from local mol-1 env (instant, avoids 3.5 GB download)
MOL1_SP="/n1_ssd4/users/gaoxing.guo/miniforge3/envs/mol-1/lib/python3.12/site-packages"
DST_SP="$ENV_ROOT/py312/lib/python3.12/site-packages"
if ! "$PY" -c "import torch" 2>/dev/null; then
    if [ -d "$MOL1_SP/torch" ]; then
        echo "  -> Copying RTX 6000D cu130 PyTorch + NVIDIA CUDA libs from local Python 3.12 mol-1 env..."
        for pat in torch torch-* torchgen functorch triton triton-* nvidia nvidia_*; do
            for src in "$MOL1_SP"/$pat; do
                [ -e "$src" ] && cp -a "$src" "$DST_SP/"
            done
        done
    else
        "$UV" pip install --python "$PY" --default-index "$PYPI_MIRROR" torch
    fi
fi
"$PY" -c "import torch; print('  -> TORCH_OK:', torch.__version__, 'cuda=', torch.version.cuda, 'avail=', torch.cuda.is_available())"

echo "[4/7] Building C++ gemmi (headers + static lib + CLI) & linking Arrow C ABI headers..."
if [ ! -d "$ENV_ROOT/src/gemmi" ]; then
    git clone --depth 1 --branch v0.7.5 https://github.com/project-gemmi/gemmi.git "$ENV_ROOT/src/gemmi" || \
    git clone --depth 1 https://github.com/project-gemmi/gemmi.git "$ENV_ROOT/src/gemmi"
fi
mkdir -p "$ENV_ROOT/src/gemmi/build"
"$ENV_ROOT/py312/bin/cmake" -S "$ENV_ROOT/src/gemmi" -B "$ENV_ROOT/src/gemmi/build" -G Ninja \
    -DCMAKE_MAKE_PROGRAM="$ENV_ROOT/py312/bin/ninja" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$ENV_ROOT" \
    -DCMAKE_CXX_FLAGS="-O3 -march=native" \
    -DUSE_PYTHON=OFF \
    -DBUILD_GEMMI_PROGRAM=ON \
    -DBUILD_SHARED_LIBS=OFF
"$ENV_ROOT/py312/bin/cmake" --build "$ENV_ROOT/src/gemmi/build" -j 64
"$ENV_ROOT/py312/bin/cmake" --install "$ENV_ROOT/src/gemmi/build"

# Expose PyArrow C Data Interface header (arrow/c/abi.h) in $ENV_ROOT/include/arrow/c/abi.h
PYARROW_INC=$("$PY" -c "import pyarrow; print(pyarrow.get_include())")
mkdir -p "$ENV_ROOT/include/arrow/c"
if [ -f "$PYARROW_INC/arrow/c/abi.h" ]; then
    cp -f "$PYARROW_INC/arrow/c/abi.h" "$ENV_ROOT/include/arrow/c/abi.h"
    cp -f "$PYARROW_INC/arrow/c/helpers.h" "$ENV_ROOT/include/arrow/c/helpers.h" 2>/dev/null || true
fi

# Compile & run C++20 AVX-512 + gemmi + zstd + arrow C ABI verification test
cat > "$CACHE/tmp/verify_cpp.cpp" << 'EOF'
#include <immintrin.h>
#include <iostream>
#include <vector>
#include <zstd.h>
#include <gemmi/version.hpp>
#include <gemmi/cif.hpp>
#include <arrow/c/abi.h>

int main() {
    alignas(64) int32_t a[16], b[16], out[16];
    for (int i = 0; i < 16; ++i) { a[i] = i * 10; b[i] = 5; }
    __m512i va = _mm512_load_si512(a);
    __m512i vb = _mm512_load_si512(b);
    __m512i vc = _mm512_add_epi32(va, vb);
    _mm512_store_si512(out, vc);
    ArrowArray arr{};
    arr.length = 16;
    std::cout << "AVX512_OK sum[15]=" << out[15]
              << " ZSTD=" << ZSTD_versionString()
              << " GEMMI=" << GEMMI_VERSION
              << " ARROW_C_ABI_LEN=" << arr.length << std::endl;
    return (out[15] == 155) ? 0 : 1;
}
EOF
g++ -std=c++20 -O3 -march=native \
    -I"$ENV_ROOT/include" -I"$ENV_ROOT/py312/include" \
    "$CACHE/tmp/verify_cpp.cpp" \
    -L"$ENV_ROOT/lib" -L"$ENV_ROOT/py312/lib" -Wl,-rpath,"$ENV_ROOT/py312/lib" \
    -lzstd -lz -o "$CACHE/tmp/verify_cpp"
"$CACHE/tmp/verify_cpp"

echo "[5/7] Installing standalone static ClickHouse binary..."
if [ ! -x "$ENV_ROOT/bin/clickhouse" ]; then
    (
        cd "$ENV_ROOT/bin"
        CH_OK=0
        # Method 1: Tsinghua mirror deb (fast domestic mirror, extract purely in user-space with dpkg-deb -x)
        CH_DEB=$(curl -fsSL --max-time 15 "https://mirrors.tuna.tsinghua.edu.cn/clickhouse/deb/stable/main/" 2>/dev/null \
            | grep -oE 'clickhouse-common-static_[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+_amd64\.deb' | sort -V | tail -n 1 || true)
        if [ -n "$CH_DEB" ]; then
            echo "  -> Downloading $CH_DEB from Tsinghua deb mirror..."
            if curl -fL --max-time 180 "https://mirrors.tuna.tsinghua.edu.cn/clickhouse/deb/stable/main/$CH_DEB" -o "$CACHE/tmp/ch.deb"; then
                rm -rf "$CACHE/tmp/ch_ext" && mkdir -p "$CACHE/tmp/ch_ext"
                dpkg-deb -x "$CACHE/tmp/ch.deb" "$CACHE/tmp/ch_ext"
                if [ -x "$CACHE/tmp/ch_ext/usr/bin/clickhouse" ]; then
                    mv "$CACHE/tmp/ch_ext/usr/bin/clickhouse" "$ENV_ROOT/bin/clickhouse"
                    CH_OK=1
                fi
                rm -rf "$CACHE/tmp/ch.deb" "$CACHE/tmp/ch_ext"
            fi
        fi
        # Method 2: Tsinghua mirror tgz
        if [ "$CH_OK" -eq 0 ]; then
            CH_TGZ=$(curl -fsSL --max-time 15 "https://mirrors.tuna.tsinghua.edu.cn/clickhouse/tgz/stable/" 2>/dev/null \
                | grep -oE 'href="[^"]*clickhouse-common-static[^"]*amd64\.tgz"' | sed 's/href="//;s/"//' | sort -V | tail -n 1 || true)
            if [ -n "$CH_TGZ" ]; then
                echo "  -> Downloading $CH_TGZ from Tsinghua tgz mirror..."
                if curl -fL --max-time 180 "https://mirrors.tuna.tsinghua.edu.cn/clickhouse/tgz/stable/$CH_TGZ" -o "$CACHE/tmp/ch.tgz"; then
                    tar -xzf "$CACHE/tmp/ch.tgz" -C "$CACHE/tmp/" --wildcards '*/usr/bin/clickhouse'
                    mv "$CACHE/tmp"/clickhouse-common-static-*/usr/bin/clickhouse "$ENV_ROOT/bin/clickhouse"
                    rm -rf "$CACHE/tmp/ch.tgz" "$CACHE/tmp"/clickhouse-common-static-*
                    CH_OK=1
                fi
            fi
        fi
        # Method 3: Official ClickHouse static installer
        if [ "$CH_OK" -eq 0 ]; then
            echo "  -> Falling back to official clickhouse.com installer..."
            curl -fsSL https://clickhouse.com/ | sh
        fi
        chmod +x clickhouse
        ln -sf clickhouse clickhouse-local
        ln -sf clickhouse clickhouse-server
        ln -sf clickhouse clickhouse-client
    )
fi
"$ENV_ROOT/bin/clickhouse" local --query "SELECT 'CLICKHOUSE_OK', version()"

echo "[6/7] Creating user-space PostgreSQL + PostGIS + pgvector at $ENV_ROOT/pg_env..."
if [ ! -x "$ENV_ROOT/pg_env/bin/initdb" ]; then
    "$MAMBA_BIN" create -y -p "$ENV_ROOT/pg_env" -c "$CONDA_FORGE_MIRROR" --override-channels \
        postgresql postgis
fi

if [ ! -f "$ENV_ROOT/pg_env/share/extension/vector.control" ]; then
    if [ ! -f "$ENV_ROOT/src/pgvector/Makefile" ]; then
        rm -rf "$ENV_ROOT/src/pgvector"
        git clone --depth 1 https://github.com/pgvector/pgvector.git "$ENV_ROOT/src/pgvector" || \
        (curl -fL --retry 5 https://github.com/pgvector/pgvector/archive/refs/heads/master.tar.gz -o "$CACHE/tmp/pgv.tar.gz" && \
         tar -xzf "$CACHE/tmp/pgv.tar.gz" -C "$ENV_ROOT/src" && mv "$ENV_ROOT/src/pgvector-master" "$ENV_ROOT/src/pgvector")
    fi
    (
        mkdir -p "$CACHE/tmp/pgvec_inc"
        echo '#include <locale.h>' > "$CACHE/tmp/pgvec_inc/xlocale.h"
        cd "$ENV_ROOT/src/pgvector"
        PG_CONFIG="$ENV_ROOT/pg_env/bin/pg_config" make clean || true
        PG_CONFIG="$ENV_ROOT/pg_env/bin/pg_config" make -j 16 CC=gcc with_llvm=no \
            CFLAGS="-O3 -march=native -fPIC -fvisibility=hidden -I$CACHE/tmp/pgvec_inc" \
            SHLIB_LINK="-L$ENV_ROOT/pg_env/lib"
        PG_CONFIG="$ENV_ROOT/pg_env/bin/pg_config" make CC=gcc with_llvm=no \
            CFLAGS="-O3 -march=native -fPIC -fvisibility=hidden -I$CACHE/tmp/pgvec_inc" \
            SHLIB_LINK="-L$ENV_ROOT/pg_env/lib" install
    )
fi

# Smoke-test initdb + CREATE EXTENSION postgis + vector
PG_SMOKE="$CACHE/tmp/pg_smoke_data"
PG_SOCK="$CACHE/tmp/pg_smoke_sock"
rm -rf "$PG_SMOKE" "$PG_SOCK"
mkdir -p "$PG_SOCK"
"$ENV_ROOT/pg_env/bin/initdb" -D "$PG_SMOKE" -U postgres --auth=trust --no-locale --encoding=UTF8 >/dev/null
"$ENV_ROOT/pg_env/bin/pg_ctl" -D "$PG_SMOKE" -l "$CACHE/tmp/pg_smoke.log" \
    -o "-k $PG_SOCK -h '' -p 55439" start
"$ENV_ROOT/pg_env/bin/psql" -h "$PG_SOCK" -p 55439 -U postgres -d postgres -v ON_ERROR_STOP=1 -c "
CREATE EXTENSION postgis;
CREATE EXTENSION vector;
SELECT 'POSTGIS_PGVECTOR_OK', PostGIS_Version(), (SELECT extversion FROM pg_extension WHERE extname='vector') AS pgvector_ver;
"
"$ENV_ROOT/pg_env/bin/pg_ctl" -D "$PG_SMOKE" -m immediate stop
rm -rf "$PG_SMOKE" "$PG_SOCK"

echo "[7/7] Writing activation helper & running full Python + DuckDB verification..."
cat > "$ENV_ROOT/activate_env.sh" << 'EOF'
export PDB_PVLDB_ROOT="/n1_ssd3/users/gaoxing.guo/pdb_pvldb"
export PDB_CORPUS_ROOT="/n1_ssd2/share/data/pdb/cif_all_260510"
export TMPDIR="$PDB_PVLDB_ROOT/tmp_cache/tmp"
export TEMP="$TMPDIR"
export TMP="$TMPDIR"
export PIP_CACHE_DIR="$PDB_PVLDB_ROOT/tmp_cache/pip"
export UV_CACHE_DIR="$PDB_PVLDB_ROOT/tmp_cache/uv"
export CONDA_PKGS_DIRS="$PDB_PVLDB_ROOT/tmp_cache/conda_pkgs"
export XDG_CACHE_HOME="$PDB_PVLDB_ROOT/tmp_cache/xdg"
export DUCKDB_EXTENSION_DIR="$PDB_PVLDB_ROOT/env/duckdb_extensions"
export PATH="$PDB_PVLDB_ROOT/env/py312/bin:$PDB_PVLDB_ROOT/env/bin:$PDB_PVLDB_ROOT/env/pg_env/bin:$PATH"
export CPATH="$PDB_PVLDB_ROOT/env/include:$PDB_PVLDB_ROOT/env/py312/include:${CPATH:-}"
export LIBRARY_PATH="$PDB_PVLDB_ROOT/env/lib:$PDB_PVLDB_ROOT/env/py312/lib:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="$PDB_PVLDB_ROOT/env/lib:$PDB_PVLDB_ROOT/env/py312/lib:$PDB_PVLDB_ROOT/env/pg_env/lib:${LD_LIBRARY_PATH:-}"
export PKG_CONFIG_PATH="$PDB_PVLDB_ROOT/env/lib/pkgconfig:$PDB_PVLDB_ROOT/env/py312/lib/pkgconfig:${PKG_CONFIG_PATH:-}"
export MOLSTORE_GEMMI_INCLUDE="$PDB_PVLDB_ROOT/env/include"
export MOLSTORE_GEMMI_LIB="$PDB_PVLDB_ROOT/env/lib/libgemmi_cpp.a"
export MOLSTORE_ZSTD_PREFIX="$PDB_PVLDB_ROOT/env/py312"
export MOLSTORE_ARROW_INCLUDE="$PDB_PVLDB_ROOT/env/include"
EOF

source "$ENV_ROOT/activate_env.sh"
"$PY" - << 'PYEOF'
import importlib, sys, os
mods = [
    ("duckdb", "duckdb"),
    ("pyarrow", "pyarrow"),
    ("polars", "polars"),
    ("lance", "pylance"),
    ("vortex", "vortex-data"),
    ("zarr", "zarr"),
    ("zstandard", "zstandard"),
    ("lz4", "lz4"),
    ("gemmi", "gemmi"),
    ("biotite", "biotite"),
    ("faiss", "faiss-cpu"),
    ("torch", "torch"),
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("pandas", "pandas"),
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
    ("pybind11", "pybind11"),
    ("pytest", "pytest"),
    ("psycopg2", "psycopg2-binary"),
    ("pgvector", "pgvector"),
    ("webdataset", "webdataset"),
]
failed = []
for mod, pkg in mods:
    try:
        m = importlib.import_module(mod)
        ver = getattr(m, "__version__", "ok")
        print(f"  OK {mod:14s} ({pkg}): {ver}")
    except Exception as e:
        print(f"  FAIL {mod:14s} ({pkg}): {e}")
        failed.append(mod)

import duckdb
con = duckdb.connect()
ext_dir = os.environ["DUCKDB_EXTENSION_DIR"]
con.execute(f"SET extension_directory='{ext_dir}'")
for ext in ["spatial", "vortex"]:
    try:
        con.execute(f"INSTALL {ext}; LOAD {ext};")
        print(f"  DUCKDB_EXT OK: {ext}")
    except Exception as e:
        print(f"  DUCKDB_EXT WARN: {ext} -> {e}")

import torch
print("  TORCH CUDA:", torch.__version__, "cuda=", torch.version.cuda, "avail=", torch.cuda.is_available(), "count=", torch.cuda.device_count())

if failed:
    sys.exit(1)
PYEOF

echo "=== LATEX CHECK ON ZP-NC01 ==="
which pdflatex bibtex 2>&1 || echo "NO_LATEX_ON_ZP_NC01"
echo "=== FINAL DISK CHECK ==="
df -h /n1_ssd3
echo "=== SETUP COMPLETE ==="
