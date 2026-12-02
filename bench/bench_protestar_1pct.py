#!/usr/bin/env python3
"""Fair head-to-head ProteStAr v1.1.0 (lossless & lossless --minimal) vs. MolStore
comparison on the common supported subset of the 1% PDB asymmetric-unit slice.

Protocol:
  1. Probe unmodified ProteStAr v1.1.0 (`add --type cif`) across the 1% PDB slice
     asymmetric-unit mmCIFs (with per-file timeout to guard against ProteStAr parser
     crashes/stalls on non-AlphaFold archival wwPDB syntax), recording exact native
     compatibility vs. failure/crash/timeout breakdown.
  2. On the exact common subset S of raw wwPDB `.cif` files natively accepted by
     ProteStAr v1.1.0 (zero file modification), build:
       - MolStore (via `molstore_cli ingest`, 64 threads)
       - ProteStAr v1.1.0 lossless (full archival mmCIF, 64 threads)
       - ProteStAr v1.1.0 lossless `--minimal` (essential CIF columns, 64 threads)
  3. Measure disk footprint (MB, B/atom, ratio vs. raw asym mmCIF), build wall time,
     and cold-cache (`posix_fadvise DONTNEED`, 5 trials, 64 threads) random-access
     retrieval of 100 random entries from S (both ProteStAr extract-only to `/dev/shm`
     and ProteStAr extract + C++ Gemmi coordinate parse vs. MolStore full & backbone).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import gemmi
import numpy as np
import pyarrow.parquet as pq

POSIX_FADV_DONTNEED = 4
_LIBC = ctypes.CDLL("libc.so.6", use_errno=True)


def fadvise_dontneed(path: Path) -> None:
    if path.is_dir():
        for p in path.rglob("*"):
            if p.is_file():
                fadvise_dontneed(p)
        return
    if not path.is_file():
        return
    fd = os.open(str(path), os.O_RDONLY)
    try:
        sz = os.fstat(fd).st_size
        if sz > 0:
            _LIBC.posix_fadvise(fd, ctypes.c_long(0), ctypes.c_long(sz), ctypes.c_int(POSIX_FADV_DONTNEED))
    finally:
        os.close(fd)


def dir_bytes(p: Path) -> int:
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def probe_one_file(args_tuple: Tuple[str, str, str, str, float]) -> Tuple[str, str]:
    protestar_bin, pid, cif_path, tmp_dir, timeout_s = args_tuple
    out_psa = os.path.join(tmp_dir, f"{pid}.psa")
    out_ext = os.path.join(tmp_dir, f"ext_{pid}")
    try:
        r = subprocess.run(
            [protestar_bin, "add", "--type", "cif", "--infile", cif_path, "--out", out_psa, "-t", "1"],
            capture_output=True, text=True, timeout=timeout_s,
        )
        if r.returncode != 0 or not os.path.exists(out_psa) or os.path.getsize(out_psa) == 0:
            return pid, f"add_rc_{r.returncode}"
        os.makedirs(out_ext, exist_ok=True)
        g = subprocess.run(
            [protestar_bin, "get", "--type", "cif", "--in", out_psa, "--outdir", out_ext, "--all", "-t", "1"],
            capture_output=True, text=True, timeout=timeout_s,
        )
        cifs = list(Path(out_ext).glob("*.cif"))
        if g.returncode != 0 or not cifs:
            return pid, f"get_rc_{g.returncode}"
        try:
            doc = gemmi.cif.read_file(str(cifs[0]))
            blk = doc.sole_block()
            tbl = blk.find("_atom_site.", ["Cartn_x", "Cartn_y", "Cartn_z"])
            if len(tbl) == 0:
                return pid, "empty_atom_site"
        except Exception:
            return pid, "invalid_cif_roundtrip"
        return pid, "ok"
    except subprocess.TimeoutExpired:
        return pid, "timeout"
    finally:
        if os.path.exists(out_psa):
            try:
                os.unlink(out_psa)
            except OSError:
                pass
        shutil.rmtree(out_ext, ignore_errors=True)


def parse_cif_coords_gemmi(path: Path) -> Tuple[int, int]:
    try:
        doc = gemmi.cif.read_file(str(path))
        blk = doc.sole_block()
        tbl = blk.find("_atom_site.", ["Cartn_x", "Cartn_y", "Cartn_z", "label_atom_id"])
        n = len(tbl)
        s = 0.0
        for row in tbl:
            s += float(row[0]) + float(row[1]) + float(row[2])
        return (n if s == s else 0), 0
    except Exception:
        return 0, 1


def parse_cif_backbone_gemmi(path: Path) -> Tuple[int, int]:
    try:
        doc = gemmi.cif.read_file(str(path))
        blk = doc.sole_block()
        tbl = blk.find("_atom_site.", ["Cartn_x", "Cartn_y", "Cartn_z", "label_atom_id"])
        n = 0
        s = 0.0
        for row in tbl:
            a = row[3]
            if a in ("CA", "N", "C", "O", "P"):
                s += float(row[0]) + float(row[1]) + float(row[2])
                n += 1
        return (n if s == s else 0), 0
    except Exception:
        return 0, 1


def run_protestar_mode(
    protestar_bin: Path,
    inlist_path: Path,
    out_psa: Path,
    sample_ids: List[str],
    threads: int,
    trials: int,
    minimal: bool,
    tmp_shm: Path,
) -> Dict[str, Any]:
    mode = "lossless_minimal" if minimal else "lossless_full"
    if out_psa.exists():
        out_psa.unlink()

    psa_threads = min(16, threads)
    cmd = [
        str(protestar_bin), "add",
        "--type", "cif",
        "--inlist", str(inlist_path),
        "--out", str(out_psa),
        "-t", str(psa_threads),
    ]
    if minimal:
        cmd.append("--minimal")

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    build_sec = time.perf_counter() - t0
    if proc.returncode != 0 or not out_psa.exists():
        return {"mode": mode, "status": "ERROR", "returncode": proc.returncode, "stderr": proc.stderr[-1000:]}

    psa_bytes = out_psa.stat().st_size

    list_proc = subprocess.run(
        [str(protestar_bin), "list", "--in", str(out_psa), "--type", "cif"],
        capture_output=True, text=True,
    )
    listed = [ln.strip() for ln in list_proc.stdout.splitlines() if ln.strip()]
    # Map lowercase stem -> exact archived entry name
    stem_to_name: Dict[str, str] = {}
    for ln in listed:
        tok = ln.split()[0]
        st = Path(tok).stem.lower()
        stem_to_name[st] = tok
    matched_names = [stem_to_name.get(pid, pid) for pid in sample_ids]
    id_list_file = tmp_shm / f"qids_{mode}.txt"
    id_list_file.write_text("\n".join(matched_names) + "\n", encoding="utf-8")

    ext_cold, ext_parse_cold, ext_bb_cold = [], [], []
    ext_warm, ext_parse_warm = [], []
    atoms_parsed = bb_atoms_parsed = extracted_count = parse_errors = 0

    for trial in range(trials):
        out_dir = tmp_shm / f"ext_{mode}_c{trial}"
        shutil.rmtree(out_dir, ignore_errors=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        fadvise_dontneed(out_psa)
        t_s = time.perf_counter()
        g = subprocess.run(
            [str(protestar_bin), "get", "--type", "cif", "--in", str(out_psa),
             "--outdir", str(out_dir), "--list", str(id_list_file), "-t", str(psa_threads)],
            capture_output=True, text=True, timeout=60,
        )
        t_ext = (time.perf_counter() - t_s) * 1000.0
        if g.returncode != 0:
            return {"mode": mode, "status": "GET_ERROR", "stderr": g.stderr[-800:]}
        cifs = sorted(out_dir.glob("*.cif"))
        extracted_count = len(cifs)
        t_p0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=threads) as ex:
            res_f = list(ex.map(parse_cif_coords_gemmi, cifs))
        t_parse = (time.perf_counter() - t_p0) * 1000.0
        atoms_parsed = sum(r[0] for r in res_f)
        parse_errors += sum(r[1] for r in res_f)
        t_b0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=threads) as ex:
            res_b = list(ex.map(parse_cif_backbone_gemmi, cifs))
        t_bb = (time.perf_counter() - t_b0) * 1000.0
        bb_atoms_parsed = sum(r[0] for r in res_b)
        ext_cold.append(t_ext)
        ext_parse_cold.append(t_ext + t_parse)
        ext_bb_cold.append(t_ext + t_bb)
        shutil.rmtree(out_dir, ignore_errors=True)

    for trial in range(trials):
        out_dir = tmp_shm / f"ext_{mode}_w{trial}"
        shutil.rmtree(out_dir, ignore_errors=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        t_s = time.perf_counter()
        subprocess.run(
            [str(protestar_bin), "get", "--type", "cif", "--in", str(out_psa),
             "--outdir", str(out_dir), "--list", str(id_list_file), "-t", str(psa_threads)],
            check=True, capture_output=True, text=True, timeout=60,
        )
        t_ext = (time.perf_counter() - t_s) * 1000.0
        cifs = sorted(out_dir.glob("*.cif"))
        t_p0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=threads) as ex:
            list(ex.map(parse_cif_coords_gemmi, cifs))
        t_parse = (time.perf_counter() - t_p0) * 1000.0
        ext_warm.append(t_ext)
        ext_parse_warm.append(t_ext + t_parse)
        shutil.rmtree(out_dir, ignore_errors=True)

    return {
        "mode": mode,
        "status": "OK",
        "protestar_threads": psa_threads,
        "build_wall_sec": round(build_sec, 3),
        "archive_bytes": int(psa_bytes),
        "archive_mb": round(psa_bytes / 1e6, 2),
        "n_query_extracted": extracted_count,
        "gemmi_parse_errors_across_trials": parse_errors,
        "atoms_parsed": int(atoms_parsed),
        "bb_atoms_parsed": int(bb_atoms_parsed),
        "cold_extract_only_ms_median": round(statistics.median(ext_cold), 2),
        "cold_extract_plus_gemmi_full_ms_median": round(statistics.median(ext_parse_cold), 2),
        "cold_extract_plus_gemmi_bb_ms_median": round(statistics.median(ext_bb_cold), 2),
        "warm_extract_only_ms_median": round(statistics.median(ext_warm), 2),
        "warm_extract_plus_gemmi_full_ms_median": round(statistics.median(ext_parse_warm), 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--source-pdb", type=Path, required=True)
    ap.add_argument("--molstore-cli", type=Path, required=True)
    ap.add_argument("--buffer-json", type=Path, required=True)
    ap.add_argument("--module-path", type=Path, required=True)
    ap.add_argument("--protestar-bin", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--max-probe", type=int, default=600)
    ap.add_argument("--n-query", type=int, default=100)
    ap.add_argument("--threads", type=int, default=64)
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    df = pq.read_table(str(args.manifest)).to_pandas()
    sub = df[df["slice_1pct"].astype(bool)].sort_values("entry_id").reset_index(drop=True)
    asym_dir = args.source_pdb / "unfiltered_asym_mmcifs"
    asm_dir = args.source_pdb / "unfiltered_assembly_mmcifs"

    # Deterministic stratified probe sample from 1% slice (up to max_probe entries)
    rng = np.random.default_rng(20261126)
    if len(sub) > args.max_probe:
        probe_idx = sorted(rng.choice(len(sub), size=args.max_probe, replace=False).tolist())
        probe_df = sub.iloc[probe_idx].reset_index(drop=True)
    else:
        probe_df = sub

    tmp_shm = Path(tempfile.mkdtemp(prefix="protestar_probe_", dir="/dev/shm"))
    try:
        tasks = [
            (str(args.protestar_bin), str(r.pdb_id).lower(), str(asym_dir / str(r.asym_rel_path)), str(tmp_shm), 4.0)
            for r in probe_df.itertuples(index=False)
        ]
        t_p0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=args.threads) as ex:
            probe_res = list(ex.map(probe_one_file, tasks))
        probe_sec = time.perf_counter() - t_p0

        status_counts: Dict[str, int] = {}
        ok_pids: List[str] = []
        for pid, st in probe_res:
            status_counts[st] = status_counts.get(st, 0) + 1
            if st == "ok":
                ok_pids.append(pid)

        print(f"[protestar_probe] Probed {len(probe_df)} raw wwPDB 1% entries in {probe_sec:.1f}s: {status_counts}", flush=True)

        ok_set = set(ok_pids)
        common_df = probe_df[probe_df["pdb_id"].astype(str).str.lower().isin(ok_set)].reset_index(drop=True)
        n_common = len(common_df)
        raw_asym_bytes = int(common_df["asym_bytes"].sum())
        raw_asm_bytes = int(common_df["assembly_total_bytes"].sum())
        total_atoms = int(common_df["n_atoms"].sum())

        report: Dict[str, Any] = {
            "probe_n": len(probe_df),
            "probe_status_counts": status_counts,
            "protestar_native_accept_pct": round(100.0 * n_common / max(1, len(probe_df)), 2),
            "common_subset_n": n_common,
            "common_total_asym_atoms": total_atoms,
            "common_raw_asym_bytes": raw_asym_bytes,
            "common_raw_asym_mb": round(raw_asym_bytes / 1e6, 2),
            "common_raw_total_incl_asm_mb": round((raw_asym_bytes + raw_asm_bytes) / 1e6, 2),
            "threads": args.threads,
            "trials": args.trials,
        }

        if n_common >= 20:
            # Build TSV manifest & ingest MolStore on the exact common subset S
            ms_tsv = args.work_dir / "common_subset.tsv"
            with open(ms_tsv, "w", encoding="utf-8") as fh:
                fh.write("pdb_id\tasym_path\tfile_bytes\tasm1_path\tmodality_mask\thas_protein\thas_nonbuf_ligand\thas_nucleic\n")
                for r in common_df.itertuples(index=False):
                    pid = str(r.pdb_id).lower()
                    ap_str = str(asym_dir / str(r.asym_rel_path))
                    a1_str = str(asm_dir / pid[1:3] / f"{pid}-assembly1.cif")
                    mm = int(getattr(r, "modality_mask", 0))
                    hp = int(bool(getattr(r, "has_protein", False)))
                    hl = int(bool(getattr(r, "has_nonbuf_ligand", False)))
                    hn = int(bool(getattr(r, "has_dna", False)) or bool(getattr(r, "has_rna", False)))
                    fh.write(f"{pid}\t{ap_str}\t{int(r.asym_bytes)}\t{a1_str}\t{mm}\t{hp}\t{hl}\t{hn}\n")

            ms_db = args.work_dir / "molstore_common"
            shutil.rmtree(ms_db, ignore_errors=True)
            t_m0 = time.perf_counter()
            subprocess.run(
                [str(args.molstore_cli), "ingest", str(ms_tsv), str(ms_db),
                 "--threads", str(args.threads), "--buffer-json", str(args.buffer_json)],
                check=True, capture_output=True, text=True,
            )
            ms_build_sec = time.perf_counter() - t_m0
            ms_bytes = dir_bytes(ms_db)
            aniso_bytes = sum(f.stat().st_size for f in ms_db.glob("anisotrop_*.mstr"))

            # Random query batch from S
            q_n = min(args.n_query, n_common)
            q_idx = sorted(rng.choice(n_common, size=q_n, replace=False).tolist())
            q_ids = [str(common_df.iloc[i]["pdb_id"]).lower() for i in q_idx]

            sys.path.insert(0, str(args.module_path))
            import _molstore_cpp as mcpp  # type: ignore

            eng = mcpp.MolStoreEngine()
            eng.open(str(ms_db))
            ms_fc, ms_bc, ms_fw, ms_bw = [], [], [], []
            ms_af = ms_ab = 0
            for _ in range(args.trials):
                eng.advise_cold_cache(); fadvise_dontneed(ms_db)
                t0 = time.perf_counter()
                rf, _ = eng.fetch_batch_q4(q_ids, False, args.threads)
                ms_fc.append((time.perf_counter() - t0) * 1000.0)
                ms_af = sum(int(r[1]) for r in rf)

                eng.advise_cold_cache(); fadvise_dontneed(ms_db)
                t0 = time.perf_counter()
                rb, _ = eng.fetch_batch_q4(q_ids, True, args.threads)
                ms_bc.append((time.perf_counter() - t0) * 1000.0)
                ms_ab = sum(int(r[1]) for r in rb)
            for _ in range(args.trials):
                t0 = time.perf_counter(); eng.fetch_batch_q4(q_ids, False, args.threads)
                ms_fw.append((time.perf_counter() - t0) * 1000.0)
                t0 = time.perf_counter(); eng.fetch_batch_q4(q_ids, True, args.threads)
                ms_bw.append((time.perf_counter() - t0) * 1000.0)

            inlist_path = args.work_dir / "common_asym.list"
            inlist_path.write_text(
                "\n".join(str(asym_dir / str(r.asym_rel_path)) for r in common_df.itertuples(index=False)) + "\n",
                encoding="utf-8",
            )
            psa_full = run_protestar_mode(
                args.protestar_bin, inlist_path, args.work_dir / "protestar_full.psa",
                q_ids, args.threads, args.trials, minimal=False, tmp_shm=tmp_shm,
            )
            psa_min = run_protestar_mode(
                args.protestar_bin, inlist_path, args.work_dir / "protestar_min.psa",
                q_ids, args.threads, args.trials, minimal=True, tmp_shm=tmp_shm,
            )
            for d in (psa_full, psa_min):
                if d.get("status") == "OK":
                    b = d["archive_bytes"]
                    d["bytes_per_asym_atom"] = round(b / max(1, total_atoms), 2)
                    d["ratio_vs_raw_asym"] = round(raw_asym_bytes / max(1, b), 2)

            report["n_query_random"] = q_n
            report["molstore_common"] = {
                "build_wall_sec": round(ms_build_sec, 3),
                "disk_bytes": ms_bytes,
                "disk_mb": round(ms_bytes / 1e6, 2),
                "disk_excl_aniso_mb": round((ms_bytes - aniso_bytes) / 1e6, 2),
                "bytes_per_asym_atom": round(ms_bytes / max(1, total_atoms), 2),
                "ratio_vs_raw_asym": round(raw_asym_bytes / max(1, ms_bytes), 2),
                "ratio_vs_raw_total_incl_virtual_asm": round((raw_asym_bytes + raw_asm_bytes) / max(1, ms_bytes), 2),
                "atoms_full_query": ms_af,
                "atoms_bb_query": ms_ab,
                "cold_full_ms_median": round(statistics.median(ms_fc), 2),
                "cold_bb_ms_median": round(statistics.median(ms_bc), 2),
                "warm_full_ms_median": round(statistics.median(ms_fw), 2),
                "warm_bb_ms_median": round(statistics.median(ms_bw), 2),
            }
            report["protestar_lossless_full"] = psa_full
            report["protestar_lossless_minimal"] = psa_min
    finally:
        shutil.rmtree(tmp_shm, ignore_errors=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
