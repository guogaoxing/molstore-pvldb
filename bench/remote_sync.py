#!/usr/bin/env python3
"""Remote deploy, C++ gemmi runner compile, execution, and result sync helper for zp-nc01 / zp-nc02.

Strictly writes remote harness scripts & outputs ONLY under:
  /n1_ssd3/users/gaoxing.guo/pdb_pvldb/bench_results/
Zero writes to /n1_ssd1; read-only access to /n1_ssd2.
Batches SSH operations cleanly to respect gateway rate limits.
"""
from __future__ import annotations

import argparse
import io
import os
import subprocess
import sys
import tarfile
from pathlib import Path

LOCAL_BENCH = Path(r"c:\Users\guo\Desktop\Geminicoding\molstore_pvldb\bench")
LOCAL_RESULTS = Path(r"c:\Users\guo\Desktop\Geminicoding\molstore_pvldb\results")
REMOTE_BASE = "/n1_ssd3/users/gaoxing.guo/pdb_pvldb"
REMOTE_RESULTS = f"{REMOTE_BASE}/bench_results"
REMOTE_HARNESS = f"{REMOTE_RESULTS}/harness"
REMOTE_PY = f"{REMOTE_BASE}/env/py312/bin/python"

SSH_OPTS = [
    "-o", "BatchMode=yes",
    "-o", "ConnectTimeout=15",
    "-o", "ServerAliveInterval=30",
]


def deploy_and_compile(host: str = "zp-nc01", compile_cpp: bool = True) -> None:
    """Tar `bench/` locally and stream in ONE SSH call to zp-nc01, optionally compiling gemmi_bench."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for p in sorted(LOCAL_BENCH.rglob("*")):
            if "__pycache__" in p.parts or p.suffix in (".pyc", ".o"):
                continue
            rel = Path("bench") / p.relative_to(LOCAL_BENCH)
            tf.add(str(p), arcname=str(rel).replace("\\", "/"))
    payload = buf.getvalue()

    remote_script = f"""set -euo pipefail
mkdir -p "{REMOTE_HARNESS}" "{REMOTE_RESULTS}/raw"
tar -xzf - -C "{REMOTE_HARNESS}"
"""
    if compile_cpp:
        remote_script += f"""
if [ -f "{REMOTE_BASE}/env/lib/libgemmi_cpp.a" ] && [ -d "{REMOTE_BASE}/env/include/gemmi" ]; then
    g++ -O3 -march=native -std=c++20 -fopenmp \\
        -I"{REMOTE_BASE}/env/include" \\
        "{REMOTE_HARNESS}/bench/cpp_gemmi_runner/gemmi_bench.cpp" \\
        "{REMOTE_BASE}/env/lib/libgemmi_cpp.a" \\
        -lz -o "{REMOTE_HARNESS}/bench/cpp_gemmi_runner/gemmi_bench"
    echo "[OK] Compiled native C++20 OpenMP gemmi_bench"
else
    echo "[WARN] gemmi headers/lib not yet present; skipping C++ gemmi_bench compile"
fi
"""
    remote_script += f'echo "[OK] Deployed harness ({len(payload)} bytes) to {REMOTE_HARNESS}"\n'

    proc = subprocess.run(
        ["ssh", *SSH_OPTS, host, remote_script],
        input=payload,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    sys.stdout.write(proc.stdout.decode("utf-8", errors="replace"))
    sys.stderr.write(proc.stderr.decode("utf-8", errors="replace"))
    if proc.returncode != 0:
        raise RuntimeError(f"Deploy failed on {host} with rc={proc.returncode}")


def sync_results(host: str = "zp-nc01") -> None:
    """Pull all JSON/CSV/JSONL result files from zp-nc01 back to local molstore_pvldb/results/ in ONE SSH stream."""
    LOCAL_RESULTS.mkdir(parents=True, exist_ok=True)
    cmd = (
        f'cd "{REMOTE_RESULTS}" && '
        f'find . -maxdepth 3 \\( -name "*.json" -o -name "*.csv" -o -name "*.jsonl" \\) '
        f'-not -path "./harness/*" -print0 | tar --null -czf - -T -'
    )
    proc = subprocess.run(
        ["ssh", *SSH_OPTS, host, cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Sync failed: {proc.stderr.decode('utf-8', errors='replace')}")
    if not proc.stdout:
        print("[INFO] No remote result files found yet.")
        return
    with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode="r:gz") as tf:
        tf.extractall(path=str(LOCAL_RESULTS))
        names = tf.getnames()
    print(f"[OK] Synced {len(names)} result files to {LOCAL_RESULTS}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["deploy", "sync"])
    ap.add_argument("--host", default="zp-nc01")
    ap.add_argument("--no-compile", action="store_true")
    args = ap.parse_args()
    if args.action == "deploy":
        deploy_and_compile(host=args.host, compile_cpp=(not args.no_compile))
    else:
        sync_results(host=args.host)
    return 0


if __name__ == "__main__":
    sys.exit(main())
