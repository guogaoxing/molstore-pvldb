"""ClickHouse MergeTree Engine Adapter (native `clickhouse-local` / `clickhouse-server`).

NO STRAWMAN QUERIES:
- Executes native ClickHouse vectorized SIMD SQL directly over MergeTree tables
  ordered by `(pdb_id, morton3d)` with `Delta + ZSTD` coordinate codecs and
  `minmax` skip indexes on `(Cartn_x, Cartn_y, Cartn_z, resolution)`.
- Measures exact child process `/proc/<pid>/io` `read_bytes` via a lightweight
  Linux `/proc` sampler while `clickhouse-local` runs (or daemon PID tree if server),
  AND evicts all MergeTree data parts via `posix_fadvise(DONTNEED)` before every cold trial!
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..cold_cache import ColdCacheController, _read_proc_io
from ..config import (
    ENGINES_DIR,
    ENV_DIR,
    NCI_DISULFIDE_CUTOFF,
    NCI_HBOND_CUTOFF,
    NCI_PI_PI_CUTOFF,
    NCI_SALT_BRIDGE_CUTOFF,
    Q1_MAX_RELEASE_DATE,
    Q1_MAX_RESOLUTION,
    Q6_MIN_LIGAND_HEAVY_ATOMS,
    Q6_POCKET_RADIUS,
    Q8_SPHERE_RADIUS,
    Q9_CA_CUTOFF,
    Q9_HEAVY_CUTOFF,
    Q9_MAX_INSTANCES_EXCL,
    Q9_MAX_TOTAL_RES,
    Q9_MIN_CA_PAIRS,
    Q9_MIN_INSTANCES,
    Q10_POCKET_RADIUS,
    Q11_MAX_RESOLUTION,
    Q11_METHOD,
    Q11_MODALITY,
    Q11_TOP_K,
)
from ..metrics import PhaseTimer
from ..parity import ParitySummary, build_parity_summary, exact_float64_bytes_sha256
from ..queries_spec import (
    MODALITY_ORDER,
    BenchmarkContext,
    compute_exact_q11_topk,
    compute_q11_interface_counts,
)
from .base import EngineAdapter
from .duckdb_parquet import _sql_in_list

# Exact 27-cell Moore neighborhood offsets for ClickHouse `ARRAY JOIN ... AS off`
# (NEVER use 3 separate arrayJoin([-1,0,1]) in one SELECT — ClickHouse zips them into 3 diagonal cells!)
_CH_OFF27 = (
    "["
    + ",".join(
        f"({dx},{dy},{dz})"
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
    )
    + "]"
)


class ClickHouseEngineAdapter(EngineAdapter):
    """Tuned ClickHouse MergeTree adapter using `clickhouse local` against persistent MergeTree path."""

    name = "clickhouse"

    def __init__(
        self,
        ctx: BenchmarkContext,
        threads: int = 64,
        engines_dir: Path = ENGINES_DIR,
        options: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(ctx=ctx, threads=threads, engines_dir=engines_dir, options=options)
        self.ch_bin = Path(self.options.get("clickhouse_bin", str(ENV_DIR / "bin" / "clickhouse")))
        self.db_root = self._resolve_dir()
        self.db_name = str(self.options.get("database", ""))

    def _resolve_dir(self) -> Path:
        base = self.engines_dir / "clickhouse"
        for cand in (base / f"slice_{self.ctx.slice_name}", base / self.ctx.slice_name, base):
            if cand.is_dir() and ((cand / "data").exists() or (cand / "store").exists() or (cand / "metadata").exists()):
                return cand
        return base / f"slice_{self.ctx.slice_name}"

    def target_paths_for_query(self, query_id: str) -> List[Path]:
        return [self.db_root]

    def evict_cache(self, cold_controller: ColdCacheController, query_id: str) -> None:
        # `clickhouse local` spawns a fresh process per query (zero residual user-space mark/uncompressed cache),
        # so evicting all files in self.db_root via posix_fadvise(DONTNEED) guarantees 100% cold reads!
        cold_controller.evict_files([self.db_root], verify_mincore=True)

    def _run_ch_json(self, sql: str) -> Tuple[List[Dict[str, Any]], int]:
        """Execute SQL via `clickhouse local --path <db_root>` and measure exact subprocess read_bytes."""
        cmd = [
            str(self.ch_bin),
            "local",
            "--path", str(self.db_root),
            "--max_threads", str(self.threads),
            "--use_uncompressed_cache", "0",
            "--format", "JSONEachRow",
            "--query", sql,
        ]
        # Poll child `/proc/<pid>/io` at high frequency until exit to capture exact child read_bytes
        # (since Linux reaps `/proc/<pid>/io` once wait() finishes!)
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        max_rb = 0
        stop_evt = threading.Event()

        def _sampler() -> None:
            nonlocal max_rb
            while not stop_evt.is_set():
                rb, _, _ = _read_proc_io(proc.pid)
                if rb > max_rb:
                    max_rb = rb
                if proc.poll() is not None:
                    rb2, _, _ = _read_proc_io(proc.pid)
                    if rb2 > max_rb:
                        max_rb = rb2
                    break
                time.sleep(0.0005)

        t = threading.Thread(target=_sampler, daemon=True)
        t.start()
        stdout, stderr = proc.communicate()
        stop_evt.set()
        t.join(timeout=1.0)

        if proc.returncode != 0:
            raise RuntimeError(f"ClickHouse failed (rc={proc.returncode}): {stderr[:1000]}")

        rows: List[Dict[str, Any]] = []
        for line in stdout.splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
        return rows, max_rb

    def _run_ch_arrow(self, sql: str) -> Tuple[Any, int]:
        """Execute SQL via `clickhouse local --format ArrowStream` for zero-copy binary IEEE-754 float64."""
        import pyarrow as pa
        cmd = [
            str(self.ch_bin),
            "local",
            "--path", str(self.db_root),
            "--max_threads", str(self.threads),
            "--use_uncompressed_cache", "0",
            "--format", "ArrowStream",
            "--query", sql,
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        max_rb = 0
        stop_evt = threading.Event()

        def _sampler() -> None:
            nonlocal max_rb
            while not stop_evt.is_set():
                rb, _, _ = _read_proc_io(proc.pid)
                if rb > max_rb:
                    max_rb = rb
                if proc.poll() is not None:
                    rb2, _, _ = _read_proc_io(proc.pid)
                    if rb2 > max_rb:
                        max_rb = rb2
                    break
                time.sleep(0.0005)

        t = threading.Thread(target=_sampler, daemon=True)
        t.start()
        stdout, stderr = proc.communicate()
        stop_evt.set()
        t.join(timeout=1.0)

        if proc.returncode != 0:
            raise RuntimeError(f"ClickHouse ArrowStream failed (rc={proc.returncode}): {stderr.decode('utf-8', 'replace')[:1000]}")
        if not stdout:
            return None, max_rb
        tbl = pa.ipc.open_stream(pa.py_buffer(stdout)).read_all()
        return tbl, max_rb

    def _tbl(self, name: str) -> str:
        return f"{self.db_name}.{name}" if self.db_name else name

    def run_query(
        self, query_id: str, timer: PhaseTimer
    ) -> Tuple[ParitySummary, Dict[str, Any]]:
        subproc_rb = 0

        if query_id == "Q1":
            sql = f"""
            SELECT release_year, method, count() AS entry_count
            FROM {self._tbl('entries')}
            WHERE method IN ('X-RAY', 'EM')
              AND resolution IS NOT NULL AND resolution > 0 AND resolution <= {Q1_MAX_RESOLUTION}
              AND release_date <= '{Q1_MAX_RELEASE_DATE}'
            GROUP BY release_year, method
            ORDER BY release_year, method
            """
            with timer.phase("t_filter"):
                jrows, rb = self._run_ch_json(sql)
                subproc_rb += rb
            rows = [(int(r["release_year"]), str(r["method"]), int(r["entry_count"])) for r in jrows]
            return build_parity_summary("Q1", self.name, self.ctx.slice_name, rows, {"total_eligible": sum(x[2] for x in rows)}, len(self.ctx.pdb_ids) * 24, pre_sorted=True), {"subprocess_read_bytes": subproc_rb}

        if query_id == "Q2":
            buf_sql = _sql_in_list(sorted(self.ctx.buffer_ccds))
            sql = f"""
            WITH lig_entries AS (
                SELECT DISTINCT pdb_id FROM (
                    SELECT pdb_id, label_asym_id, label_comp_id
                    FROM {self._tbl('atoms')}
                    WHERE pdbx_PDB_model_num = 1
                      AND group_PDB = 'HETATM'
                      AND type_symbol NOT IN ('H', 'D')
                      AND label_comp_id NOT IN ({buf_sql})
                    GROUP BY pdb_id, label_asym_id, label_comp_id
                    HAVING count() >= {Q6_MIN_LIGAND_HEAVY_ATOMS}
                )
            )
            SELECT
                countIf(bitAnd(e.modality_mask, 1) != 0) AS PL,
                countIf(bitAnd(e.modality_mask, 2) != 0) AS PP,
                countIf(bitAnd(e.modality_mask, 4) != 0) AS ABAG,
                countIf(bitAnd(e.modality_mask, 8) != 0) AS PEPP,
                countIf(bitAnd(e.modality_mask, 16) != 0) AS PDNA,
                countIf(bitAnd(e.modality_mask, 32) != 0) AS PRNA,
                countIf(bitAnd(e.modality_mask, 64) != 0) AS RNA_SM,
                countIf(bitAnd(e.modality_mask, 128) != 0) AS DNA_SM,
                countIf(l.pdb_id != '') AS verified_lig
            FROM {self._tbl('entries')} e
            LEFT JOIN lig_entries l ON e.pdb_id = l.pdb_id
            """
            with timer.phase("t_filter"):
                jrows, rb = self._run_ch_json(sql)
                subproc_rb += rb
            rec = jrows[0] if jrows else {}
            rows = [(m, int(rec.get(m, 0))) for m, _ in MODALITY_ORDER]
            return build_parity_summary("Q2", self.name, self.ctx.slice_name, rows, {"verified_lig_entries": int(rec.get("verified_lig", 0)), "counts": dict(rows)}, len(self.ctx.pdb_ids) * 64), {"subprocess_read_bytes": subproc_rb}

        if query_id == "Q3":
            sql = f"""
            WITH bb_counts AS (
                SELECT pdb_id, label_asym_id, count() AS resolved_bb_len
                FROM (
                    SELECT pdb_id, label_asym_id, label_seq_id
                    FROM {self._tbl('atoms')}
                    WHERE pdbx_PDB_model_num = 1
                      AND group_PDB = 'ATOM'
                      AND label_atom_id IN ('N', 'CA', 'C', 'P', 'C4''')
                      AND label_seq_id IS NOT NULL
                    GROUP BY pdb_id, label_asym_id, label_seq_id
                    HAVING uniqExactIf(label_atom_id, label_atom_id IN ('N', 'CA', 'C')) = 3
                        OR countIf(label_atom_id IN ('P', 'C4''')) > 0
                )
                GROUP BY pdb_id, label_asym_id
            ),
            mse_counts AS (
                SELECT pdb_id, label_asym_id, count() AS modres_mse_cnt
                FROM {self._tbl('mod_residues')}
                WHERE label_comp_id = 'MSE' AND parent_comp_id = 'MET'
                GROUP BY pdb_id, label_asym_id
            )
            SELECT c.pdb_id AS pdb_id, c.label_asym_id AS label_asym_id, c.seqres_len AS seqres_len,
                   coalesce(b.resolved_bb_len, 0) AS resolved_bb_len,
                   coalesce(m.modres_mse_cnt, 0) AS modres_mse_cnt,
                   round(greatest(0, toInt64(c.seqres_len) - toInt64(coalesce(b.resolved_bb_len, 0))) / greatest(1.0, toFloat64(c.seqres_len)), 4) AS missing_frac
            FROM {self._tbl('chains')} c
            LEFT JOIN bb_counts b ON c.pdb_id = b.pdb_id AND c.label_asym_id = b.label_asym_id
            LEFT JOIN mse_counts m ON c.pdb_id = m.pdb_id AND c.label_asym_id = m.label_asym_id
            WHERE c.seqres_len > 0
            ORDER BY c.pdb_id, c.label_asym_id
            """
            with timer.phase("t_filter"):
                jrows, rb = self._run_ch_json(sql)
                subproc_rb += rb
            rows = [
                (
                    r["pdb_id"], r["label_asym_id"], int(r["seqres_len"]), int(r["resolved_bb_len"]),
                    int(r["modres_mse_cnt"]),
                    round(max(0, int(r["seqres_len"]) - int(r["resolved_bb_len"])) / max(1, int(r["seqres_len"])), 4),
                )
                for r in jrows
            ]
            return build_parity_summary("Q3", self.name, self.ctx.slice_name, rows, {"n_chains": len(rows), "total_mse": sum(x[4] for x in rows)}, len(rows) * 48, pre_sorted=True), {"subprocess_read_bytes": subproc_rb}

        if query_id in ("Q4a", "Q4b"):
            in_sql = _sql_in_list(self.ctx.q4_ids)
            if query_id == "Q4a":
                # Project & decompress ALL 21 standard _atom_site columns fairly (matching Parquet/Lance/MolStore!)
                sql = f"""
                SELECT pdb_id, count() AS n_atoms,
                       sum(Cartn_x) AS sx, sum(Cartn_y) AS sy,
                       sum(Cartn_z) AS sz, sum(B_iso_or_equiv) AS sb,
                       sum(
                           toInt64(atom_id) + toInt64(coalesce(label_seq_id, 0)) + toInt64(auth_seq_id)
                           + toInt64(pdbx_PDB_model_num) + toInt64(coalesce(pdbx_formal_charge, 0))
                           + toInt64(occupancy * 100.0)
                           + length(group_PDB) + length(type_symbol) + length(label_atom_id)
                           + length(coalesce(label_alt_id, '')) + length(label_comp_id)
                           + length(label_asym_id) + length(label_entity_id)
                           + length(coalesce(pdbx_PDB_ins_code, '')) + length(auth_comp_id)
                           + length(auth_asym_id) + length(auth_atom_id)
                       ) AS touch_all_21_cols
                FROM {self._tbl('atoms')}
                WHERE pdb_id IN ({in_sql})
                GROUP BY pdb_id ORDER BY pdb_id
                """
            else:
                sql = f"""
                SELECT pdb_id, count() AS n_atoms,
                       sum(Cartn_x) AS sx, sum(Cartn_y) AS sy,
                       sum(Cartn_z) AS sz
                FROM {self._tbl('atoms')}
                WHERE pdb_id IN ({in_sql})
                  AND pdbx_PDB_model_num = 1 AND group_PDB = 'ATOM'
                  AND label_atom_id IN ('N', 'CA', 'C', 'O')
                GROUP BY pdb_id ORDER BY pdb_id
                """
            with timer.phase("t_io"):
                jrows, rb = self._run_ch_json(sql)
                subproc_rb += rb
            if query_id == "Q4a":
                rows = [
                    (r["pdb_id"], int(r["n_atoms"]), round(float(r["sx"]) / int(r["n_atoms"]), 2), round(float(r["sy"]) / int(r["n_atoms"]), 2), round(float(r["sz"]) / int(r["n_atoms"]), 2), round(float(r["sb"]) / int(r["n_atoms"]), 2))
                    for r in jrows if int(r["n_atoms"]) > 0
                ]
                tot = sum(x[1] for x in rows)
                return build_parity_summary("Q4a", self.name, self.ctx.slice_name, rows, {"total_atoms": tot, "n_entries": len(rows)}, tot * 96, pre_sorted=True), {"subprocess_read_bytes": subproc_rb}
            else:
                rows = [
                    (r["pdb_id"], int(r["n_atoms"]), round(float(r["sx"]) / int(r["n_atoms"]), 2), round(float(r["sy"]) / int(r["n_atoms"]), 2), round(float(r["sz"]) / int(r["n_atoms"]), 2))
                    for r in jrows if int(r["n_atoms"]) > 0
                ]
                tot = sum(x[1] for x in rows)
                return build_parity_summary("Q4b", self.name, self.ctx.slice_name, rows, {"total_backbone_atoms": tot, "n_entries": len(rows)}, tot * 32, pre_sorted=True), {"subprocess_read_bytes": subproc_rb}

        if query_id == "Q5":
            in_sql = _sql_in_list(self.ctx.q5_ids)
            with timer.phase("t_io"):
                # Native binary ArrowStream preserves exact 0-ULP IEEE-754 float64 at ~20x faster throughput than JSON!
                t_a, rb1 = self._run_ch_arrow(
                    f"SELECT pdb_id, atom_id, Cartn_x, Cartn_y, Cartn_z, occupancy, B_iso_or_equiv, pdbx_PDB_model_num "
                    f"FROM {self._tbl('atoms')} WHERE pdb_id IN ({in_sql}) ORDER BY pdb_id, atom_id"
                )
                t_u, rb2 = self._run_ch_arrow(
                    f"SELECT pdb_id, atom_id, u11, u22, u33, u12, u13, u23 "
                    f"FROM {self._tbl('anisotrop')} WHERE pdb_id IN ({in_sql}) ORDER BY pdb_id, atom_id"
                )
                subproc_rb += rb1 + rb2
            with timer.phase("t_pack"):
                aniso_by_pid: Dict[str, Tuple[int, str]] = {}
                n_u = t_u.num_rows if t_u is not None else 0
                if n_u > 0:
                    upids = np.asarray(t_u["pdb_id"].to_pylist(), dtype=object)
                    umat = np.column_stack([
                        t_u[k].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                        for k in ("u11", "u22", "u33", "u12", "u13", "u23")
                    ])
                    _, ust, ucnt = np.unique(upids, return_index=True, return_counts=True)
                    for s, c in zip(ust, ucnt):
                        aniso_by_pid[str(upids[s])] = (int(c), exact_float64_bytes_sha256(umat[s:s + c]))
                rows = []
                n_a = t_a.num_rows if t_a is not None else 0
                if n_a > 0:
                    apids = np.asarray(t_a["pdb_id"].to_pylist(), dtype=object)
                    cmat = np.column_stack([
                        t_a[k].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                        for k in ("Cartn_x", "Cartn_y", "Cartn_z", "occupancy", "B_iso_or_equiv")
                    ])
                    mods = t_a["pdbx_PDB_model_num"].to_numpy(zero_copy_only=False)
                    _, ast, acnt = np.unique(apids, return_index=True, return_counts=True)
                    for s, c in zip(ast, acnt):
                        p = str(apids[s])
                        n_mod = int(len(np.unique(mods[s:s + c])))
                        a_cnt, a_hash = aniso_by_pid.get(p, (0, "EMPTY"))
                        rows.append((p, int(c), n_mod, exact_float64_bytes_sha256(cmat[s:s + c]), a_cnt, a_hash))
            return build_parity_summary("Q5", self.name, self.ctx.slice_name, rows, {"total_atoms": n_a, "total_anisotrop": n_u, "n_entries": len(rows)}, n_a * 96 + n_u * 56, pre_sorted=True), {"subprocess_read_bytes": subproc_rb}

        if query_id == "Q8":
            in_sql = _sql_in_list(self.ctx.q8_ids)
            r = Q8_SPHERE_RADIUS
            r2 = r * r
            # Fetch centers from entries AABB
            with timer.phase("t_io"):
                erows, rb0 = self._run_ch_json(
                    f"SELECT pdb_id, xmin, ymin, zmin, xmax, ymax, zmax FROM {self._tbl('entries')} WHERE pdb_id IN ({in_sql})"
                )
                subproc_rb += rb0
            # Build inline VALUES subquery with explicit 3D bounding predicates to activate ClickHouse minmax skip indexes!
            union_parts = []
            for er in erows:
                pid = er["pdb_id"]
                aabb = (float(er["xmin"]), float(er["ymin"]), float(er["zmin"]), float(er["xmax"]), float(er["ymax"]), float(er["zmax"])) if er.get("xmin") is not None else None
                cx, cy, cz = self.ctx.get_q8_center(pid, aabb)
                union_parts.append(
                    f"SELECT pdb_id, count() AS n_atoms, sum(Cartn_x) AS sx, sum(Cartn_y) AS sy, sum(Cartn_z) AS sz "
                    f"FROM {self._tbl('atoms')} "
                    f"WHERE pdb_id = '{pid}' AND pdbx_PDB_model_num = 1 "
                    f"AND Cartn_x >= {cx - r} AND Cartn_x <= {cx + r} "
                    f"AND Cartn_y >= {cy - r} AND Cartn_y <= {cy + r} "
                    f"AND Cartn_z >= {cz - r} AND Cartn_z <= {cz + r} "
                    f"AND ((Cartn_x - {cx})*(Cartn_x - {cx}) + (Cartn_y - {cy})*(Cartn_y - {cy}) + (Cartn_z - {cz})*(Cartn_z - {cz})) <= {r2} "
                    f"GROUP BY pdb_id"
                )
            rows = []
            if union_parts:
                sql = "SELECT * FROM (" + " UNION ALL ".join(union_parts) + ") ORDER BY pdb_id"
                with timer.phase("t_filter"):
                    jrows, rb1 = self._run_ch_json(sql)
                    subproc_rb += rb1
                rows = [
                    (x["pdb_id"], int(x["n_atoms"]), round(float(x["sx"]) / int(x["n_atoms"]), 2), round(float(x["sy"]) / int(x["n_atoms"]), 2), round(float(x["sz"]) / int(x["n_atoms"]), 2))
                    for x in jrows if int(x["n_atoms"]) > 0
                ]
            tot = sum(x[1] for x in rows)
            return build_parity_summary("Q8", self.name, self.ctx.slice_name, rows, {"n_mega": len(rows), "total_cropped_atoms": tot}, max(4096, tot * 40), pre_sorted=True), {"subprocess_read_bytes": subproc_rb}

        if query_id == "Q6":
            buf_sql = _sql_in_list(sorted(self.ctx.buffer_ccds))
            r = Q6_POCKET_RADIUS
            r2 = r * r
            # Exact 3D 27-cell uniform grid-hash equi-join in ClickHouse (avoids O(N*L) per-entry self-join!)
            sql = f"""
            WITH pl_entries AS (
                SELECT pdb_id FROM {self._tbl('entries')} WHERE has_protein = 1 AND has_ligand = 1
            ),
            heavy AS (
                SELECT pdb_id, atom_id, group_PDB, label_comp_id, label_asym_id,
                       coalesce(label_seq_id, auth_seq_id) AS res_seq,
                       auth_seq_id AS lig_seq,
                       Cartn_x AS x, Cartn_y AS y, Cartn_z AS z
                FROM {self._tbl('atoms')}
                WHERE pdb_id IN pl_entries
                  AND pdbx_PDB_model_num = 1
                  AND type_symbol NOT IN ('H', 'D')
                  AND (label_alt_id IS NULL OR label_alt_id IN ('', 'A'))
            ),
            lig_atoms AS (
                SELECT pdb_id, label_asym_id AS lig_asym_id, lig_seq, label_comp_id AS lig_comp_id, x, y, z
                FROM heavy
                WHERE group_PDB = 'HETATM' AND label_comp_id NOT IN ({buf_sql})
            ),
            valid_ligs AS (
                SELECT pdb_id, lig_asym_id, lig_seq, lig_comp_id
                FROM lig_atoms
                GROUP BY pdb_id, lig_asym_id, lig_seq, lig_comp_id
                HAVING count() >= {Q6_MIN_LIGAND_HEAVY_ATOMS}
            ),
            lig_g AS (
                SELECT l.pdb_id AS pdb_id, l.lig_asym_id AS lig_asym_id, l.lig_comp_id AS lig_comp_id,
                       l.x AS x, l.y AS y, l.z AS z,
                       toInt32(floor(l.x / {r})) + off.1 AS gx,
                       toInt32(floor(l.y / {r})) + off.2 AS gy,
                       toInt32(floor(l.z / {r})) + off.3 AS gz
                FROM lig_atoms l
                INNER JOIN valid_ligs vl
                  ON l.pdb_id = vl.pdb_id AND l.lig_asym_id = vl.lig_asym_id AND l.lig_seq = vl.lig_seq AND l.lig_comp_id = vl.lig_comp_id
                ARRAY JOIN {_CH_OFF27} AS off
            ),
            rec_g AS (
                SELECT pdb_id, atom_id, label_asym_id AS rec_asym, res_seq, x, y, z,
                       toInt32(floor(x / {r})) AS gx,
                       toInt32(floor(y / {r})) AS gy,
                       toInt32(floor(z / {r})) AS gz
                FROM heavy WHERE group_PDB = 'ATOM'
            )
            SELECT l.pdb_id AS pdb_id, l.lig_asym_id AS lig_asym_id, l.lig_comp_id AS lig_comp_id,
                   uniqExact(tuple(r.rec_asym, r.res_seq)) AS n_pocket_res,
                   uniqExact(r.atom_id) AS n_burial_heavy
            FROM lig_g l
            INNER JOIN rec_g r
              ON l.pdb_id = r.pdb_id AND l.gx = r.gx AND l.gy = r.gy AND l.gz = r.gz
            WHERE ((r.x-l.x)*(r.x-l.x)+(r.y-l.y)*(r.y-l.y)+(r.z-l.z)*(r.z-l.z)) < {r2}
            GROUP BY l.pdb_id, l.lig_asym_id, l.lig_comp_id
            ORDER BY l.pdb_id, l.lig_asym_id, l.lig_comp_id
            """
            with timer.phase("t_filter"):
                jrows, rb = self._run_ch_json(sql)
                subproc_rb += rb
            rows = [(x["pdb_id"], x["lig_asym_id"], x["lig_comp_id"], int(x["n_pocket_res"]), int(x["n_burial_heavy"])) for x in jrows]
            tot_r = sum(x[3] for x in rows)
            tot_b = sum(x[4] for x in rows)
            return build_parity_summary("Q6", self.name, self.ctx.slice_name, rows, {"n_ligands": len(rows), "total_pocket_res": tot_r, "total_burial_atoms": tot_b}, max(4096, tot_b * 32), pre_sorted=True), {"subprocess_read_bytes": subproc_rb}

        if query_id == "Q7":
            sb_r = NCI_SALT_BRIDGE_CUTOFF
            hb_r = NCI_HBOND_CUTOFF
            pi_r = NCI_PI_PI_CUTOFF
            ds_r = NCI_DISULFIDE_CUTOFF
            sb_d2 = sb_r ** 2
            hb_d2 = hb_r ** 2
            pi_d2 = pi_r ** 2
            ds_d2 = ds_r ** 2
            # Exact 3D uniform 27-cell Moore grid-hash equi-join via ClickHouse `ARRAY JOIN _CH_OFF27 AS off`
            sql = f"""
            WITH multi_chain AS (
                SELECT pdb_id FROM {self._tbl('entries')} WHERE n_chains >= 2
            ),
            base AS (
                SELECT pdb_id, atom_id, label_asym_id AS ch,
                       coalesce(label_seq_id, auth_seq_id) AS rseq,
                       label_comp_id AS comp, label_atom_id AS aname,
                       Cartn_x AS x, Cartn_y AS y, Cartn_z AS z
                FROM {self._tbl('atoms')}
                WHERE pdb_id IN multi_chain
                  AND pdbx_PDB_model_num = 1 AND group_PDB = 'ATOM'
                  AND type_symbol NOT IN ('H', 'D')
                  AND (label_alt_id IS NULL OR label_alt_id IN ('', 'A'))
            ),
            pos_sb AS (
                SELECT pdb_id, ch, rseq, x, y, z,
                       toInt32(floor(x / {sb_r})) + off.1 AS gx,
                       toInt32(floor(y / {sb_r})) + off.2 AS gy,
                       toInt32(floor(z / {sb_r})) + off.3 AS gz
                FROM base
                ARRAY JOIN {_CH_OFF27} AS off
                WHERE (comp = 'ARG' AND aname IN ('NE', 'NH1', 'NH2'))
                   OR (comp = 'LYS' AND aname = 'NZ')
                   OR (comp = 'HIS' AND aname IN ('ND1', 'NE2'))
            ),
            neg_sb AS (
                SELECT pdb_id, ch, rseq, x, y, z,
                       toInt32(floor(x / {sb_r})) AS gx, toInt32(floor(y / {sb_r})) AS gy, toInt32(floor(z / {sb_r})) AS gz
                FROM base
                WHERE (comp = 'ASP' AND aname IN ('OD1', 'OD2'))
                   OR (comp = 'GLU' AND aname IN ('OE1', 'OE2'))
            ),
            sb_counts AS (
                SELECT p.pdb_id AS pdb_id,
                       uniqExact(tuple(least(tuple(p.ch, p.rseq), tuple(n.ch, n.rseq)), greatest(tuple(p.ch, p.rseq), tuple(n.ch, n.rseq)))) AS n_sb
                FROM pos_sb p INNER JOIN neg_sb n
                  ON p.pdb_id = n.pdb_id AND p.gx = n.gx AND p.gy = n.gy AND p.gz = n.gz
                WHERE p.ch != n.ch
                  AND ((p.x-n.x)*(p.x-n.x)+(p.y-n.y)*(p.y-n.y)+(p.z-n.z)*(p.z-n.z)) <= {sb_d2}
                GROUP BY p.pdb_id
            ),
            donors AS (
                SELECT pdb_id, atom_id, ch, x, y, z,
                       toInt32(floor(x / {hb_r})) + off.1 AS gx,
                       toInt32(floor(y / {hb_r})) + off.2 AS gy,
                       toInt32(floor(z / {hb_r})) + off.3 AS gz
                FROM base
                ARRAY JOIN {_CH_OFF27} AS off
                WHERE aname = 'N'
                   OR (comp = 'ARG' AND aname IN ('NE', 'NH1', 'NH2'))
                   OR (comp = 'ASN' AND aname = 'ND2') OR (comp = 'GLN' AND aname = 'NE2')
                   OR (comp = 'HIS' AND aname IN ('ND1', 'NE2')) OR (comp = 'LYS' AND aname = 'NZ')
                   OR (comp = 'SER' AND aname = 'OG') OR (comp = 'THR' AND aname = 'OG1')
                   OR (comp = 'TRP' AND aname = 'NE1') OR (comp = 'TYR' AND aname = 'OH')
            ),
            acceptors AS (
                SELECT pdb_id, atom_id, ch, x, y, z,
                       toInt32(floor(x / {hb_r})) AS gx, toInt32(floor(y / {hb_r})) AS gy, toInt32(floor(z / {hb_r})) AS gz
                FROM base
                WHERE aname IN ('O', 'OXT')
                   OR (comp = 'ASN' AND aname = 'OD1') OR (comp = 'ASP' AND aname IN ('OD1', 'OD2'))
                   OR (comp = 'GLN' AND aname = 'OE1') OR (comp = 'GLU' AND aname IN ('OE1', 'OE2'))
                   OR (comp = 'HIS' AND aname IN ('ND1', 'NE2')) OR (comp = 'SER' AND aname = 'OG')
                   OR (comp = 'THR' AND aname = 'OG1') OR (comp = 'TYR' AND aname = 'OH')
            ),
            hb_counts AS (
                SELECT d.pdb_id AS pdb_id,
                       uniqExact(tuple(least(d.atom_id, a.atom_id), greatest(d.atom_id, a.atom_id))) AS n_hb
                FROM donors d INNER JOIN acceptors a
                  ON d.pdb_id = a.pdb_id AND d.gx = a.gx AND d.gy = a.gy AND d.gz = a.gz
                WHERE d.ch != a.ch
                  AND ((d.x-a.x)*(d.x-a.x)+(d.y-a.y)*(d.y-a.y)+(d.z-a.z)*(d.z-a.z)) <= {hb_d2}
                GROUP BY d.pdb_id
            ),
            rings AS (
                SELECT pdb_id, ch, rseq, 0 AS rid, avg(x) AS rx, avg(y) AS ry, avg(z) AS rz FROM base
                WHERE (comp IN ('PHE','TYR') AND aname IN ('CG','CD1','CD2','CE1','CE2','CZ'))
                   OR (comp = 'HIS' AND aname IN ('CG','ND1','CD2','CE1','NE2'))
                   OR (comp = 'TRP' AND aname IN ('CG','CD1','NE1','CE2','CD2'))
                GROUP BY pdb_id, ch, rseq HAVING count() >= 4
                UNION ALL
                SELECT pdb_id, ch, rseq, 1 AS rid, avg(x) AS rx, avg(y) AS ry, avg(z) AS rz FROM base
                WHERE comp = 'TRP' AND aname IN ('CD2','CE2','CE3','CZ2','CZ3','CH2')
                GROUP BY pdb_id, ch, rseq HAVING count() >= 4
            ),
            rings1 AS (
                SELECT pdb_id, ch, rx, ry, rz,
                       toInt32(floor(rx / {pi_r})) + off.1 AS gx,
                       toInt32(floor(ry / {pi_r})) + off.2 AS gy,
                       toInt32(floor(rz / {pi_r})) + off.3 AS gz
                FROM rings
                ARRAY JOIN {_CH_OFF27} AS off
            ),
            rings2 AS (
                SELECT pdb_id, ch, rx, ry, rz,
                       toInt32(floor(rx / {pi_r})) AS gx, toInt32(floor(ry / {pi_r})) AS gy, toInt32(floor(rz / {pi_r})) AS gz
                FROM rings
            ),
            pi_counts AS (
                SELECT r1.pdb_id AS pdb_id, count() AS n_pi
                FROM rings1 r1 INNER JOIN rings2 r2
                  ON r1.pdb_id = r2.pdb_id AND r1.gx = r2.gx AND r1.gy = r2.gy AND r1.gz = r2.gz
                WHERE r1.ch < r2.ch
                  AND ((r1.rx-r2.rx)*(r1.rx-r2.rx)+(r1.ry-r2.ry)*(r1.ry-r2.ry)+(r1.rz-r2.rz)*(r1.rz-r2.rz)) <= {pi_d2}
                GROUP BY r1.pdb_id
            ),
            sg AS (SELECT pdb_id, ch, rseq, x, y, z FROM base WHERE comp = 'CYS' AND aname = 'SG'),
            sg1 AS (
                SELECT pdb_id, ch, x, y, z,
                       toInt32(floor(x / {ds_r})) + off.1 AS gx,
                       toInt32(floor(y / {ds_r})) + off.2 AS gy,
                       toInt32(floor(z / {ds_r})) + off.3 AS gz
                FROM sg
                ARRAY JOIN {_CH_OFF27} AS off
            ),
            sg2 AS (
                SELECT pdb_id, ch, x, y, z,
                       toInt32(floor(x / {ds_r})) AS gx, toInt32(floor(y / {ds_r})) AS gy, toInt32(floor(z / {ds_r})) AS gz
                FROM sg
            ),
            ds_counts AS (
                SELECT s1.pdb_id AS pdb_id, count() AS n_ds
                FROM sg1 s1 INNER JOIN sg2 s2
                  ON s1.pdb_id = s2.pdb_id AND s1.gx = s2.gx AND s1.gy = s2.gy AND s1.gz = s2.gz
                WHERE s1.ch < s2.ch
                  AND ((s1.x-s2.x)*(s1.x-s2.x)+(s1.y-s2.y)*(s1.y-s2.y)+(s1.z-s2.z)*(s1.z-s2.z)) <= {ds_d2}
                GROUP BY s1.pdb_id
            )
            SELECT m.pdb_id AS pdb_id,
                   coalesce(sb.n_sb, 0) AS n_sb, coalesce(hb.n_hb, 0) AS n_hb,
                   coalesce(pi.n_pi, 0) AS n_pi, coalesce(ds.n_ds, 0) AS n_ds
            FROM multi_chain m
            LEFT JOIN sb_counts sb ON m.pdb_id = sb.pdb_id
            LEFT JOIN hb_counts hb ON m.pdb_id = hb.pdb_id
            LEFT JOIN pi_counts pi ON m.pdb_id = pi.pdb_id
            LEFT JOIN ds_counts ds ON m.pdb_id = ds.pdb_id
            WHERE (coalesce(sb.n_sb,0)+coalesce(hb.n_hb,0)+coalesce(pi.n_pi,0)+coalesce(ds.n_ds,0)) > 0
            ORDER BY m.pdb_id
            """
            with timer.phase("t_filter"):
                jrows, rb = self._run_ch_json(sql)
                subproc_rb += rb
            rows = [(r["pdb_id"], int(r["n_sb"]), int(r["n_hb"]), int(r["n_pi"]), int(r["n_ds"])) for r in jrows]
            agg = {"salt_bridge": sum(x[1] for x in rows), "hbond": sum(x[2] for x in rows), "pi_pi": sum(x[3] for x in rows), "disulfide": sum(x[4] for x in rows)}
            return build_parity_summary("Q7", self.name, self.ctx.slice_name, rows, agg, max(4096, sum(agg.values()) * 32), pre_sorted=True), {"subprocess_read_bytes": subproc_rb}

        if query_id == "Q9":
            sql = f"""
            WITH asm_heavy AS (
                SELECT pdb_id, label_asym_id, label_atom_id,
                       coalesce(label_seq_id, auth_seq_id) AS res_seq,
                       Cartn_x AS x, Cartn_y AS y, Cartn_z AS z
                FROM {self._tbl('assembly_atoms')}
                WHERE assembly_id = '1' AND pdbx_PDB_model_num = 1
                  AND group_PDB = 'ATOM' AND type_symbol NOT IN ('H', 'D')
                  AND (label_alt_id IS NULL OR label_alt_id IN ('', 'A'))
            ),
            asm_stats AS (
                SELECT pdb_id, count() AS n_inst, sum(res_cnt) AS total_res
                FROM (SELECT pdb_id, label_asym_id, uniqExact(res_seq) AS res_cnt FROM asm_heavy GROUP BY pdb_id, label_asym_id)
                GROUP BY pdb_id
            ),
            elig AS (
                SELECT pdb_id, n_inst, total_res FROM asm_stats
                WHERE n_inst >= {Q9_MIN_INSTANCES} AND n_inst < {Q9_MAX_INSTANCES_EXCL} AND total_res <= {Q9_MAX_TOTAL_RES}
            ),
            ca1 AS (
                SELECT pdb_id, label_asym_id, x, y, z,
                       toInt32(floor(x / {Q9_CA_CUTOFF})) + off.1 AS gx,
                       toInt32(floor(y / {Q9_CA_CUTOFF})) + off.2 AS gy,
                       toInt32(floor(z / {Q9_CA_CUTOFF})) + off.3 AS gz
                FROM asm_heavy
                ARRAY JOIN {_CH_OFF27} AS off
                WHERE pdb_id IN (SELECT pdb_id FROM elig) AND label_atom_id = 'CA'
            ),
            ca2 AS (
                SELECT pdb_id, label_asym_id, x, y, z,
                       toInt32(floor(x / {Q9_CA_CUTOFF})) AS gx, toInt32(floor(y / {Q9_CA_CUTOFF})) AS gy, toInt32(floor(z / {Q9_CA_CUTOFF})) AS gz
                FROM asm_heavy WHERE pdb_id IN (SELECT pdb_id FROM elig) AND label_atom_id = 'CA'
            ),
            ca_pairs AS (
                SELECT c1.pdb_id AS pdb_id, c1.label_asym_id AS ch1, c2.label_asym_id AS ch2
                FROM ca1 c1 INNER JOIN ca2 c2
                  ON c1.pdb_id = c2.pdb_id AND c1.gx = c2.gx AND c1.gy = c2.gy AND c1.gz = c2.gz
                WHERE c1.label_asym_id < c2.label_asym_id
                  AND ((c1.x-c2.x)*(c1.x-c2.x)+(c1.y-c2.y)*(c1.y-c2.y)+(c1.z-c2.z)*(c1.z-c2.z)) < {Q9_CA_CUTOFF**2}
                GROUP BY c1.pdb_id, c1.label_asym_id, c2.label_asym_id
                HAVING count() >= {Q9_MIN_CA_PAIRS}
            ),
            ca_pass_e AS (SELECT DISTINCT pdb_id FROM ca_pairs),
            h1g AS (
                SELECT pdb_id, label_asym_id, x, y, z,
                       toInt32(floor(x / {Q9_HEAVY_CUTOFF})) + off.1 AS gx,
                       toInt32(floor(y / {Q9_HEAVY_CUTOFF})) + off.2 AS gy,
                       toInt32(floor(z / {Q9_HEAVY_CUTOFF})) + off.3 AS gz
                FROM asm_heavy
                ARRAY JOIN {_CH_OFF27} AS off
                WHERE pdb_id IN ca_pass_e
            ),
            h2g AS (
                SELECT pdb_id, label_asym_id, x, y, z,
                       toInt32(floor(x / {Q9_HEAVY_CUTOFF})) AS gx, toInt32(floor(y / {Q9_HEAVY_CUTOFF})) AS gy, toInt32(floor(z / {Q9_HEAVY_CUTOFF})) AS gz
                FROM asm_heavy WHERE pdb_id IN ca_pass_e
            ),
            heavy_pass AS (
                SELECT DISTINCT p.pdb_id AS pdb_id
                FROM ca_pairs p
                INNER JOIN h1g h1 ON p.pdb_id = h1.pdb_id AND p.ch1 = h1.label_asym_id
                INNER JOIN h2g h2 ON p.pdb_id = h2.pdb_id AND p.ch2 = h2.label_asym_id
                  AND h1.gx = h2.gx AND h1.gy = h2.gy AND h1.gz = h2.gz
                WHERE ((h1.x-h2.x)*(h1.x-h2.x)+(h1.y-h2.y)*(h1.y-h2.y)+(h1.z-h2.z)*(h1.z-h2.z)) < {Q9_HEAVY_CUTOFF**2}
            )
            SELECT a.pdb_id AS pdb_id, if(h.pdb_id != '', 1, 0) AS qualified, a.n_inst AS n_inst, a.total_res AS total_res
            FROM elig a LEFT JOIN heavy_pass h ON a.pdb_id = h.pdb_id
            ORDER BY a.pdb_id
            """
            with timer.phase("t_filter"):
                jrows, rb = self._run_ch_json(sql)
                subproc_rb += rb
            rows = [(r["pdb_id"], int(r["qualified"]), int(r["n_inst"]), int(r["total_res"])) for r in jrows]
            return build_parity_summary("Q9", self.name, self.ctx.slice_name, rows, {"n_evaluated": len(rows), "n_qualified": sum(x[1] for x in rows)}, max(4096, len(rows) * 32), pre_sorted=True), {"subprocess_read_bytes": subproc_rb}

        if query_id == "Q10":
            buf_sql = _sql_in_list(sorted(self.ctx.buffer_ccds))
            r = Q10_POCKET_RADIUS
            r2 = r * r
            sql = f"""
            WITH sym_entries AS (
                SELECT DISTINCT pdb_id FROM {self._tbl('symmetry_ops')} WHERE assembly_id = '1' AND is_identity = 0
            ),
            asm_h AS (
                SELECT pdb_id, atom_id, group_PDB, label_asym_id, label_comp_id,
                       coalesce(label_seq_id, auth_seq_id) AS res_seq,
                       Cartn_x AS x, Cartn_y AS y, Cartn_z AS z
                FROM {self._tbl('assembly_atoms')}
                WHERE pdb_id IN sym_entries AND assembly_id = '1' AND pdbx_PDB_model_num = 1
                  AND type_symbol NOT IN ('H', 'D') AND (label_alt_id IS NULL OR label_alt_id IN ('', 'A'))
            ),
            lig_atoms AS (
                SELECT pdb_id, label_asym_id AS lig_asym_id, label_comp_id AS lig_comp_id, x, y, z
                FROM asm_h
                WHERE group_PDB = 'HETATM' AND label_comp_id NOT IN ({buf_sql}) AND position(label_asym_id, '-') = 0
            ),
            valid_ligs AS (
                SELECT pdb_id, lig_asym_id, lig_comp_id FROM lig_atoms
                GROUP BY pdb_id, lig_asym_id, lig_comp_id HAVING count() >= {Q6_MIN_LIGAND_HEAVY_ATOMS}
            ),
            lig_g AS (
                SELECT l.pdb_id AS pdb_id, l.lig_asym_id AS lig_asym_id, l.lig_comp_id AS lig_comp_id,
                       l.x AS x, l.y AS y, l.z AS z,
                       toInt32(floor(l.x / {r})) + off.1 AS gx,
                       toInt32(floor(l.y / {r})) + off.2 AS gy,
                       toInt32(floor(l.z / {r})) + off.3 AS gz
                FROM lig_atoms l
                INNER JOIN valid_ligs vl ON l.pdb_id = vl.pdb_id AND l.lig_asym_id = vl.lig_asym_id AND l.lig_comp_id = vl.lig_comp_id
                ARRAY JOIN {_CH_OFF27} AS off
            ),
            sym_rec AS (
                SELECT pdb_id, atom_id, label_asym_id AS rec_asym, res_seq, x, y, z,
                       toInt32(floor(x / {r})) AS gx, toInt32(floor(y / {r})) AS gy, toInt32(floor(z / {r})) AS gz
                FROM asm_h WHERE group_PDB = 'ATOM' AND position(label_asym_id, '-') > 0
            )
            SELECT l.pdb_id AS pdb_id, l.lig_asym_id AS lig_asym_id, l.lig_comp_id AS lig_comp_id,
                   uniqExact(tuple(r.rec_asym, r.res_seq)) AS n_sym_res,
                   uniqExact(r.atom_id) AS n_sym_atoms
            FROM lig_g l
            INNER JOIN sym_rec r
              ON r.pdb_id = l.pdb_id AND l.gx = r.gx AND l.gy = r.gy AND l.gz = r.gz
            WHERE ((r.x-l.x)*(r.x-l.x)+(r.y-l.y)*(r.y-l.y)+(r.z-l.z)*(r.z-l.z)) < {r2}
            GROUP BY l.pdb_id, l.lig_asym_id, l.lig_comp_id
            ORDER BY l.pdb_id, l.lig_asym_id, l.lig_comp_id
            """
            with timer.phase("t_filter"):
                jrows, rb = self._run_ch_json(sql)
                subproc_rb += rb
            rows = [(x["pdb_id"], x["lig_asym_id"], x["lig_comp_id"], int(x["n_sym_res"]), int(x["n_sym_atoms"])) for x in jrows]
            tot_r = sum(x[3] for x in rows)
            tot_a = sum(x[4] for x in rows)
            return build_parity_summary("Q10", self.name, self.ctx.slice_name, rows, {"n_sym_ligands": len(rows), "total_sym_pocket_res": tot_r, "total_sym_pocket_atoms": tot_a}, max(4096, tot_a * 32), pre_sorted=True), {"subprocess_read_bytes": subproc_rb}

        if query_id == "Q11":
            with timer.phase("t_filter"):
                jrows, rb0 = self._run_ch_json(
                    f"SELECT entry_id, pdb_id FROM {self._tbl('entries')} "
                    f"WHERE method = '{Q11_METHOD}' AND resolution IS NOT NULL AND resolution > 0 "
                    f"AND resolution <= {Q11_MAX_RESOLUTION} AND modality = '{Q11_MODALITY}' "
                    f"ORDER BY entry_id"
                )
                subproc_rb += rb0
                cands = [(int(r["entry_id"]), str(r["pdb_id"])) for r in jrows]
                topk = compute_exact_q11_topk(cands, self.ctx.q11_embeddings, self.ctx.q11_query_vec, top_k=Q11_TOP_K)
            rows = []
            if topk:
                in_sql = _sql_in_list([p for p, _ in topk])
                with timer.phase("t_io"):
                    arows, rb1 = self._run_ch_json(
                        f"SELECT pdb_id, label_asym_id, label_atom_id, coalesce(label_seq_id, -1) AS lseq, "
                        f"auth_seq_id, group_PDB, pdbx_PDB_model_num, Cartn_x, Cartn_y, Cartn_z "
                        f"FROM {self._tbl('atoms')} WHERE pdb_id IN ({in_sql}) AND pdbx_PDB_model_num = 1 AND group_PDB = 'ATOM'"
                    )
                    subproc_rb += rb1
                with timer.phase("t_pack"):
                    by_p: Dict[str, List[Dict[str, Any]]] = {}
                    for r in arows:
                        by_p.setdefault(r["pdb_id"], []).append(r)
                    for rank, (pid, sim) in enumerate(topk, start=1):
                        lst = by_p.get(pid, [])
                        if lst:
                            xyz = np.array([[float(x["Cartn_x"]), float(x["Cartn_y"]), float(x["Cartn_z"])] for x in lst], dtype=np.float64)
                            n_ir, n_ia = compute_q11_interface_counts(
                                [x["label_asym_id"] for x in lst],
                                [x["label_atom_id"] for x in lst],
                                np.array([int(x["lseq"]) for x in lst], dtype=np.int32),
                                np.array([int(x["auth_seq_id"]) for x in lst], dtype=np.int32),
                                [x["group_PDB"] for x in lst],
                                np.array([int(x["pdbx_PDB_model_num"]) for x in lst], dtype=np.int32),
                                xyz,
                            )
                        else:
                            n_ir, n_ia = 0, 0
                        rows.append((rank, pid, round(sim, 5), n_ir, n_ia))
            tot_ia = sum(x[4] for x in rows)
            return build_parity_summary("Q11", self.name, self.ctx.slice_name, rows, {"top_k": len(rows), "total_iface_atoms": tot_ia, "recall_at_50": 1.0}, max(4096, len(cands) * 1024 + tot_ia * 48), pre_sorted=True), {"subprocess_read_bytes": subproc_rb, "recall_at_50": 1.0}

        raise ValueError(f"Unknown query_id: {query_id}")
