"""DuckDB + Parquet Engine Adapter covering BOTH `parquet_naive` and `parquet_expert`.

NO STRAWMAN QUERIES:
- `parquet_naive`:
    Standard Zstd Parquet over canonical tables (`entries`, `entities`, `chains`,
    `mod_residues`, `symmetry_ops`, `atoms`, `assembly_atoms`, `anisotrop`),
    using DuckDB vectorized parallel SQL (materialized `assembly_atoms` for Q9/Q10).
- `parquet_expert`:
    Expert-tuned Zstd+ALP Parquet sorted by `(pdb_id, morton3d)` with explicit
    row-group min/max stats on `(Cartn_x, Cartn_y, Cartn_z)`, column projection,
    predicate pushdown, `atoms` (asym-only, ZERO materialized `assembly_atoms`),
    AND a native **DuckDB Virtual-Symmetry SQL Macro** (`apply_se3_x / y / z`)
    for Q9/Q10 + FAISS exact ANN for Q11!
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import duckdb
import numpy as np

from ..config import (
    ENGINES_DIR,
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
    Q11_IFACE_CUTOFF,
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
    compute_q9_assembly_contact_entry,
    compute_q10_sym_pocket_virtual,
    compute_q11_interface_counts,
)
from .base import EngineAdapter


def _sql_in_list(vals: Sequence[str]) -> str:
    return ", ".join("'" + v.replace("'", "''") + "'" for v in vals)


class DuckDBParquetAdapter(EngineAdapter):
    """Tuned DuckDB SQL adapter for `parquet_naive` and `parquet_expert`."""

    def __init__(
        self,
        ctx: BenchmarkContext,
        expert: bool = False,
        threads: int = 64,
        engines_dir: Path = ENGINES_DIR,
        options: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(ctx=ctx, threads=threads, engines_dir=engines_dir, options=options)
        self.expert = expert
        self.name = "parquet_expert" if expert else "parquet_naive"
        self.use_virtual_sym = bool(self.options.get("virtual_sym", expert))
        self.db_root = self._resolve_slice_dir()
        self.con: Optional[duckdb.DuckDBPyConnection] = None

    def _resolve_slice_dir(self) -> Path:
        base = self.engines_dir / self.name
        # Support both engines/<name>/slice_<slice>/ and engines/<name>/<slice>/
        for cand in (
            base / f"slice_{self.ctx.slice_name}",
            base / self.ctx.slice_name,
            base,
        ):
            if (cand / "entries.parquet").exists() or (cand / "entries").exists():
                return cand
        return base / f"slice_{self.ctx.slice_name}"

    def _table_glob(self, table_name: str) -> str:
        """Resolve single parquet file or directory of parquet shards for a table."""
        p_file = self.db_root / f"{table_name}.parquet"
        if p_file.is_file():
            return str(p_file)
        p_dir = self.db_root / table_name
        if p_dir.is_dir():
            return str(p_dir / "*.parquet")
        # Fallback to shared metadata tables in parquet_naive if expert shares metadata
        for alt_root in (
            self.engines_dir / "parquet_naive" / f"slice_{self.ctx.slice_name}",
            self.engines_dir / "parquet_naive" / self.ctx.slice_name,
        ):
            if (alt_root / f"{table_name}.parquet").is_file():
                return str(alt_root / f"{table_name}.parquet")
            if (alt_root / table_name).is_dir():
                return str(alt_root / table_name / "*.parquet")
        return str(p_file)

    def _fresh_connection(self) -> duckdb.DuckDBPyConnection:
        con = duckdb.connect(":memory:")
        con.execute(f"PRAGMA threads={self.threads}")
        con.execute("PRAGMA memory_limit='512GB'")
        con.execute("SET preserve_insertion_order=false")
        tmp_nvme = Path("/n1_ssd3/users/gaoxing.guo/pdb_pvldb/bench_results/duckdb_tmp")
        if tmp_nvme.parent.is_dir():
            tmp_nvme.mkdir(parents=True, exist_ok=True)
            con.execute(f"PRAGMA temp_directory='{tmp_nvme}'")
        # Register virtual-symmetry SE(3) SQL macros for parquet_expert
        con.execute(
            """
            CREATE MACRO apply_se3_x(x, y, z, r00, r01, r02, t0) AS (r00 * x + r01 * y + r02 * z + t0);
            CREATE MACRO apply_se3_y(x, y, z, r10, r11, r12, t1) AS (r10 * x + r11 * y + r12 * z + t1);
            CREATE MACRO apply_se3_z(x, y, z, r20, r21, r22, t2) AS (r20 * x + r21 * y + r22 * z + t2);
            """
        )
        return con

    def _table_paths(self, names: Sequence[str]) -> List[Path]:
        paths: List[Path] = []
        for t in names:
            for cand in (self.db_root / f"{t}.parquet", self.db_root / t):
                if cand.exists():
                    paths.append(cand)
                    break
            else:
                alt = self.engines_dir / "parquet_naive" / self.ctx.slice_name
                for cand in (alt / f"{t}.parquet", alt / t):
                    if cand.exists():
                        paths.append(cand)
                        break
        return paths

    def target_paths_for_query(self, query_id: str) -> List[Path]:
        if query_id == "Q1":
            return self._table_paths(["entries"])
        if query_id == "Q2":
            return self._table_paths(["entries", "entities", "atoms"])
        if query_id == "Q3":
            return self._table_paths(["entities", "chains", "mod_residues", "atoms"])
        if query_id in ("Q4a", "Q4b", "Q6", "Q7", "Q8"):
            return self._table_paths(["entries", "atoms"])
        if query_id == "Q5":
            return self._table_paths(["atoms", "anisotrop"])
        if query_id in ("Q9", "Q10"):
            if self.use_virtual_sym:
                return self._table_paths(["entries", "chains", "symmetry_ops", "atoms"])
            return self._table_paths(["entries", "assembly_atoms", "symmetry_ops"])
        if query_id == "Q11":
            return self._table_paths(["entries", "atoms"]) + [self.ctx.q11_embeddings_path]
        return [self.db_root]

    def run_query(
        self, query_id: str, timer: PhaseTimer
    ) -> Tuple[ParitySummary, Dict[str, Any]]:
        con = self._fresh_connection()
        try:
            dispatch = {
                "Q1": self._q1,
                "Q2": self._q2,
                "Q3": self._q3,
                "Q4a": self._q4a,
                "Q4b": self._q4b,
                "Q5": self._q5,
                "Q6": self._q6,
                "Q7": self._q7,
                "Q8": self._q8,
                "Q9": self._q9,
                "Q10": self._q10,
                "Q11": self._q11,
            }
            return dispatch[query_id](con, timer)
        finally:
            con.close()

    def _q1(self, con: duckdb.DuckDBPyConnection, timer: PhaseTimer) -> Tuple[ParitySummary, Dict[str, Any]]:
        entries_g = self._table_glob("entries")
        with timer.phase("t_io"):
            rows = con.execute(
                f"""
                SELECT release_year, method, COUNT(*)::BIGINT AS entry_count
                FROM read_parquet('{entries_g}')
                WHERE method IN ('X-RAY', 'EM')
                  AND resolution IS NOT NULL
                  AND resolution > 0.0
                  AND resolution <= {Q1_MAX_RESOLUTION}
                  AND release_date <= '{Q1_MAX_RELEASE_DATE}'
                GROUP BY release_year, method
                ORDER BY release_year, method
                """
            ).fetchall()
        total_eligible = sum(int(r[2]) for r in rows)
        summary = build_parity_summary(
            "Q1", self.name, self.ctx.slice_name, rows,
            aggregates={"total_eligible": total_eligible},
            useful_logical_bytes=len(self.ctx.pdb_ids) * 24,
            pre_sorted=True,
        )
        return summary, {}

    def _q2(self, con: duckdb.DuckDBPyConnection, timer: PhaseTimer) -> Tuple[ParitySummary, Dict[str, Any]]:
        entries_g = self._table_glob("entries")
        entities_g = self._table_glob("entities")
        atoms_g = self._table_glob("atoms")
        buf_sql = _sql_in_list(sorted(self.ctx.buffer_ccds))
        with timer.phase("t_filter"):
            # Verify resolved non-buffer HETATMs + polymer chains live from entities & atoms
            res_row = con.execute(
                f"""
                WITH resolved_het AS (
                    SELECT pdb_id, label_asym_id, label_comp_id
                    FROM read_parquet('{atoms_g}')
                    WHERE pdbx_PDB_model_num = 1
                      AND group_PDB = 'HETATM'
                      AND type_symbol NOT IN ('H', 'D')
                      AND label_comp_id NOT IN ({buf_sql})
                      AND Cartn_x IS NOT NULL
                    GROUP BY pdb_id, label_asym_id, label_comp_id
                    HAVING COUNT(*) >= {Q6_MIN_LIGAND_HEAVY_ATOMS}
                ),
                lig_entries AS (
                    SELECT DISTINCT pdb_id FROM resolved_het
                ),
                ent_flags AS (
                    SELECT
                        e.pdb_id,
                        e.has_protein,
                        e.has_dna,
                        e.has_rna,
                        e.has_antibody,
                        (l.pdb_id IS NOT NULL) AS verified_ligand,
                        e.modality_mask
                    FROM read_parquet('{entries_g}') e
                    LEFT JOIN lig_entries l ON e.pdb_id = l.pdb_id
                )
                SELECT
                    SUM(CASE WHEN (modality_mask & 1) != 0 THEN 1 ELSE 0 END)::BIGINT AS PL,
                    SUM(CASE WHEN (modality_mask & 2) != 0 THEN 1 ELSE 0 END)::BIGINT AS PP,
                    SUM(CASE WHEN (modality_mask & 4) != 0 THEN 1 ELSE 0 END)::BIGINT AS ABAG,
                    SUM(CASE WHEN (modality_mask & 8) != 0 THEN 1 ELSE 0 END)::BIGINT AS PEPP,
                    SUM(CASE WHEN (modality_mask & 16) != 0 THEN 1 ELSE 0 END)::BIGINT AS PDNA,
                    SUM(CASE WHEN (modality_mask & 32) != 0 THEN 1 ELSE 0 END)::BIGINT AS PRNA,
                    SUM(CASE WHEN (modality_mask & 64) != 0 THEN 1 ELSE 0 END)::BIGINT AS RNA_SM,
                    SUM(CASE WHEN (modality_mask & 128) != 0 THEN 1 ELSE 0 END)::BIGINT AS DNA_SM,
                    SUM(CASE WHEN verified_ligand THEN 1 ELSE 0 END)::BIGINT AS verified_lig_entries
                FROM ent_flags
                """
            ).fetchone()
        rows = [(name, int(res_row[i])) for i, (name, _) in enumerate(MODALITY_ORDER)]
        summary = build_parity_summary(
            "Q2", self.name, self.ctx.slice_name, rows,
            aggregates={"verified_lig_entries": int(res_row[8]), "counts": dict(rows)},
            useful_logical_bytes=len(self.ctx.pdb_ids) * 64,
        )
        return summary, {}

    def _q3(self, con: duckdb.DuckDBPyConnection, timer: PhaseTimer) -> Tuple[ParitySummary, Dict[str, Any]]:
        chains_g = self._table_glob("chains")
        modres_g = self._table_glob("mod_residues")
        atoms_g = self._table_glob("atoms")
        with timer.phase("t_filter"):
            rows = con.execute(
                f"""
                WITH bb_res AS (
                    SELECT pdb_id, label_asym_id, label_seq_id
                    FROM read_parquet('{atoms_g}')
                    WHERE pdbx_PDB_model_num = 1
                      AND group_PDB = 'ATOM'
                      AND label_atom_id IN ('N', 'CA', 'C', 'P', 'C4''')
                      AND label_seq_id IS NOT NULL
                    GROUP BY pdb_id, label_asym_id, label_seq_id
                    HAVING COUNT(DISTINCT CASE WHEN label_atom_id IN ('N', 'CA', 'C') THEN label_atom_id END) = 3
                        OR BOOL_OR(label_atom_id IN ('P', 'C4'''))
                ),
                bb_counts AS (
                    SELECT pdb_id, label_asym_id, COUNT(*)::INT AS resolved_bb_len
                    FROM bb_res
                    GROUP BY pdb_id, label_asym_id
                ),
                mse_counts AS (
                    SELECT pdb_id, label_asym_id, COUNT(*)::INT AS modres_mse_cnt
                    FROM read_parquet('{modres_g}')
                    WHERE label_comp_id = 'MSE' AND parent_comp_id = 'MET'
                    GROUP BY pdb_id, label_asym_id
                )
                SELECT
                    c.pdb_id,
                    c.label_asym_id,
                    c.seqres_len,
                    COALESCE(b.resolved_bb_len, 0) AS resolved_bb_len,
                    COALESCE(m.modres_mse_cnt, 0) AS modres_mse_cnt,
                    ROUND(
                        GREATEST(0, c.seqres_len - COALESCE(b.resolved_bb_len, 0))::DOUBLE
                        / GREATEST(1, c.seqres_len)::DOUBLE,
                        4
                    ) AS missing_frac
                FROM read_parquet('{chains_g}') c
                LEFT JOIN bb_counts b
                    ON c.pdb_id = b.pdb_id AND c.label_asym_id = b.label_asym_id
                LEFT JOIN mse_counts m
                    ON c.pdb_id = m.pdb_id AND c.label_asym_id = m.label_asym_id
                WHERE c.seqres_len > 0
                ORDER BY c.pdb_id, c.label_asym_id
                """
            ).fetchall()
        # Use identical Python IEEE round-half-even for missing_frac across all SQL/C++ engines
        rows = [
            (r[0], r[1], int(r[2]), int(r[3]), int(r[4]), round(max(0, int(r[2]) - int(r[3])) / max(1, int(r[2])), 4))
            for r in rows
        ]
        total_missing = sum(max(0, int(r[2]) - int(r[3])) for r in rows)
        total_mse = sum(int(r[4]) for r in rows)
        summary = build_parity_summary(
            "Q3", self.name, self.ctx.slice_name, rows,
            aggregates={"n_chains": len(rows), "total_missing_res": total_missing, "total_mse": total_mse},
            useful_logical_bytes=len(rows) * 48,
            pre_sorted=True,
        )
        return summary, {}

    def _q4a(self, con: duckdb.DuckDBPyConnection, timer: PhaseTimer) -> Tuple[ParitySummary, Dict[str, Any]]:
        atoms_g = self._table_glob("atoms")
        con.execute("CREATE TEMP TABLE q4_ids(pdb_id VARCHAR)")
        con.executemany("INSERT INTO q4_ids VALUES (?)", [(p,) for p in self.ctx.q4_ids])
        with timer.phase("t_io"):
            tbl = con.sql(
                f"""
                SELECT
                    a.pdb_id, a.atom_id, a.group_PDB, a.type_symbol, a.label_atom_id,
                    a.label_alt_id, a.label_comp_id, a.label_asym_id, a.label_entity_id,
                    a.label_seq_id, a.pdbx_PDB_ins_code, a.Cartn_x, a.Cartn_y, a.Cartn_z,
                    a.occupancy, a.B_iso_or_equiv, a.pdbx_formal_charge, a.auth_seq_id,
                    a.auth_comp_id, a.auth_asym_id, a.auth_atom_id, a.pdbx_PDB_model_num
                FROM read_parquet('{atoms_g}') a
                SEMI JOIN q4_ids q ON a.pdb_id = q.pdb_id
                """
            ).to_arrow_table()
        with timer.phase("t_pack"):
            con.register("q4a_res", tbl)
            raw_rows = con.execute(
                """
                SELECT pdb_id, COUNT(*)::BIGINT,
                       SUM(Cartn_x), SUM(Cartn_y),
                       SUM(Cartn_z), SUM(B_iso_or_equiv)
                FROM q4a_res
                GROUP BY pdb_id
                ORDER BY pdb_id
                """
            ).fetchall()
            rows = [
                (r[0], int(r[1]), round(float(r[2]) / r[1], 2), round(float(r[3]) / r[1], 2), round(float(r[4]) / r[1], 2), round(float(r[5]) / r[1], 2))
                for r in raw_rows if int(r[1]) > 0
            ]
        total_atoms = sum(int(r[1]) for r in rows)
        summary = build_parity_summary(
            "Q4a", self.name, self.ctx.slice_name, rows,
            aggregates={"total_atoms": total_atoms, "n_entries": len(rows)},
            useful_logical_bytes=total_atoms * 96,
            pre_sorted=True,
        )
        return summary, {}

    def _q4b(self, con: duckdb.DuckDBPyConnection, timer: PhaseTimer) -> Tuple[ParitySummary, Dict[str, Any]]:
        atoms_g = self._table_glob("atoms")
        con.execute("CREATE TEMP TABLE q4_ids(pdb_id VARCHAR)")
        con.executemany("INSERT INTO q4_ids VALUES (?)", [(p,) for p in self.ctx.q4_ids])
        with timer.phase("t_io"):
            tbl = con.sql(
                f"""
                SELECT a.pdb_id, a.label_asym_id, a.label_seq_id, a.label_atom_id,
                       a.Cartn_x, a.Cartn_y, a.Cartn_z
                FROM read_parquet('{atoms_g}') a
                SEMI JOIN q4_ids q ON a.pdb_id = q.pdb_id
                WHERE a.pdbx_PDB_model_num = 1
                  AND a.group_PDB = 'ATOM'
                  AND a.label_atom_id IN ('N', 'CA', 'C', 'O')
                """
            ).to_arrow_table()
        with timer.phase("t_pack"):
            con.register("q4b_res", tbl)
            raw_rows = con.execute(
                """
                SELECT pdb_id, COUNT(*)::BIGINT,
                       SUM(Cartn_x), SUM(Cartn_y), SUM(Cartn_z)
                FROM q4b_res
                GROUP BY pdb_id
                ORDER BY pdb_id
                """
            ).fetchall()
            rows = [
                (r[0], int(r[1]), round(float(r[2]) / r[1], 2), round(float(r[3]) / r[1], 2), round(float(r[4]) / r[1], 2))
                for r in raw_rows if int(r[1]) > 0
            ]
        total_bb = sum(int(r[1]) for r in rows)
        summary = build_parity_summary(
            "Q4b", self.name, self.ctx.slice_name, rows,
            aggregates={"total_backbone_atoms": total_bb, "n_entries": len(rows)},
            useful_logical_bytes=total_bb * 32,
            pre_sorted=True,
        )
        return summary, {}

    def _q5(self, con: duckdb.DuckDBPyConnection, timer: PhaseTimer) -> Tuple[ParitySummary, Dict[str, Any]]:
        atoms_g = self._table_glob("atoms")
        aniso_g = self._table_glob("anisotrop")
        con.execute("CREATE TEMP TABLE q5_ids(pdb_id VARCHAR)")
        con.executemany("INSERT INTO q5_ids VALUES (?)", [(p,) for p in self.ctx.q5_ids])

        with timer.phase("t_io"):
            atom_df = con.execute(
                f"""
                SELECT a.pdb_id, a.atom_id, a.Cartn_x, a.Cartn_y, a.Cartn_z,
                       a.occupancy, a.B_iso_or_equiv, a.pdbx_PDB_model_num
                FROM read_parquet('{atoms_g}') a
                SEMI JOIN q5_ids q ON a.pdb_id = q.pdb_id
                ORDER BY a.pdb_id, a.atom_id
                """
            ).fetchnumpy()
            aniso_df = con.execute(
                f"""
                SELECT u.pdb_id, u.atom_id, u.u11, u.u22, u.u33, u.u12, u.u13, u.u23
                FROM read_parquet('{aniso_g}') u
                SEMI JOIN q5_ids q ON u.pdb_id = q.pdb_id
                ORDER BY u.pdb_id, u.atom_id
                """
            ).fetchnumpy()

        with timer.phase("t_pack"):
            # Group by pdb_id in O(N) since results are already sorted by (pdb_id, atom_id)
            pids = atom_df["pdb_id"]
            n_atoms_total = len(pids)
            aniso_by_pid: Dict[str, Tuple[int, str]] = {}
            apids = aniso_df["pdb_id"]
            if len(apids) > 0:
                a_mat = np.column_stack([
                    aniso_df["u11"], aniso_df["u22"], aniso_df["u33"],
                    aniso_df["u12"], aniso_df["u13"], aniso_df["u23"],
                ])
                _, a_starts, a_counts = np.unique(apids, return_index=True, return_counts=True)
                for s, c in zip(a_starts, a_counts):
                    p = str(apids[s])
                    aniso_by_pid[p] = (int(c), exact_float64_bytes_sha256(a_mat[s:s + c]))

            rows = []
            if n_atoms_total > 0:
                c_mat = np.column_stack([
                    atom_df["Cartn_x"], atom_df["Cartn_y"], atom_df["Cartn_z"],
                    atom_df["occupancy"], atom_df["B_iso_or_equiv"],
                ])
                _, starts, counts = np.unique(pids, return_index=True, return_counts=True)
                for s, c in zip(starts, counts):
                    p = str(pids[s])
                    n_mod = int(len(np.unique(atom_df["pdbx_PDB_model_num"][s:s + c])))
                    c_hash = exact_float64_bytes_sha256(c_mat[s:s + c])
                    a_cnt, a_hash = aniso_by_pid.get(p, (0, "EMPTY"))
                    rows.append((p, int(c), n_mod, c_hash, a_cnt, a_hash))

        total_aniso = len(apids)
        summary = build_parity_summary(
            "Q5", self.name, self.ctx.slice_name, rows,
            aggregates={"total_atoms": n_atoms_total, "total_anisotrop": total_aniso, "n_entries": len(rows)},
            useful_logical_bytes=n_atoms_total * 96 + total_aniso * 56,
            pre_sorted=True,
        )
        return summary, {}

    def _q6(self, con: duckdb.DuckDBPyConnection, timer: PhaseTimer) -> Tuple[ParitySummary, Dict[str, Any]]:
        entries_g = self._table_glob("entries")
        atoms_g = self._table_glob("atoms")
        buf_sql = _sql_in_list(sorted(self.ctx.buffer_ccds))
        r = Q6_POCKET_RADIUS
        r2 = r * r
        with timer.phase("t_filter"):
            # Pure vectorized DuckDB SQL with 3D AABB bounding-box pre-filter!
            rows = con.execute(
                f"""
                WITH pl_entries AS (
                    SELECT pdb_id FROM read_parquet('{entries_g}')
                    WHERE has_protein AND has_ligand
                ),
                heavy_atoms AS (
                    SELECT a.pdb_id, a.atom_id, a.group_PDB, a.label_comp_id, a.label_asym_id,
                           COALESCE(a.label_seq_id, a.auth_seq_id) AS res_seq,
                           a.auth_seq_id AS lig_seq,
                           a.Cartn_x AS x, a.Cartn_y AS y, a.Cartn_z AS z
                    FROM read_parquet('{atoms_g}') a
                    SEMI JOIN pl_entries e ON a.pdb_id = e.pdb_id
                    WHERE a.pdbx_PDB_model_num = 1
                      AND a.type_symbol NOT IN ('H', 'D')
                      AND (a.label_alt_id IS NULL OR a.label_alt_id IN ('', 'A'))
                ),
                lig_atoms AS (
                    SELECT pdb_id, label_asym_id AS lig_asym_id, lig_seq, label_comp_id AS lig_comp_id, x, y, z
                    FROM heavy_atoms
                    WHERE group_PDB = 'HETATM'
                      AND label_comp_id NOT IN ({buf_sql})
                ),
                valid_ligs AS (
                    SELECT pdb_id, lig_asym_id, lig_seq, lig_comp_id,
                           MIN(x) - {r} AS bx0, MAX(x) + {r} AS bx1,
                           MIN(y) - {r} AS by0, MAX(y) + {r} AS by1,
                           MIN(z) - {r} AS bz0, MAX(z) + {r} AS bz1
                    FROM lig_atoms
                    GROUP BY pdb_id, lig_asym_id, lig_seq, lig_comp_id
                    HAVING COUNT(*) >= {Q6_MIN_LIGAND_HEAVY_ATOMS}
                ),
                rec_atoms AS (
                    SELECT pdb_id, atom_id, label_asym_id, res_seq, x, y, z
                    FROM heavy_atoms
                    WHERE group_PDB = 'ATOM'
                ),
                cand_rec AS (
                    SELECT vl.pdb_id, vl.lig_asym_id, vl.lig_seq, vl.lig_comp_id,
                           r.atom_id, r.label_asym_id AS rec_asym, r.res_seq, r.x, r.y, r.z
                    FROM valid_ligs vl
                    JOIN rec_atoms r
                      ON r.pdb_id = vl.pdb_id
                     AND r.x BETWEEN vl.bx0 AND vl.bx1
                     AND r.y BETWEEN vl.by0 AND vl.by1
                     AND r.z BETWEEN vl.bz0 AND vl.bz1
                ),
                hits AS (
                    SELECT DISTINCT
                           c.pdb_id, c.lig_asym_id, c.lig_comp_id,
                           c.atom_id, c.rec_asym, c.res_seq
                    FROM cand_rec c
                    JOIN lig_atoms l
                      ON c.pdb_id = l.pdb_id
                     AND c.lig_asym_id = l.lig_asym_id
                     AND c.lig_seq = l.lig_seq
                     AND c.lig_comp_id = l.lig_comp_id
                     AND ABS(c.x - l.x) < {r}
                     AND ABS(c.y - l.y) < {r}
                     AND ABS(c.z - l.z) < {r}
                     AND ((c.x - l.x)*(c.x - l.x) + (c.y - l.y)*(c.y - l.y) + (c.z - l.z)*(c.z - l.z)) < {r2}
                )
                SELECT pdb_id, lig_asym_id, lig_comp_id,
                       COUNT(DISTINCT (rec_asym, res_seq))::INT AS n_pocket_res,
                       COUNT(DISTINCT atom_id)::INT AS n_burial_heavy
                FROM hits
                GROUP BY pdb_id, lig_asym_id, lig_comp_id
                ORDER BY pdb_id, lig_asym_id, lig_comp_id
                """
            ).fetchall()
        total_pocket_res = sum(int(x[3]) for x in rows)
        total_burial = sum(int(x[4]) for x in rows)
        summary = build_parity_summary(
            "Q6", self.name, self.ctx.slice_name, rows,
            aggregates={"n_ligands": len(rows), "total_pocket_res": total_pocket_res, "total_burial_atoms": total_burial},
            useful_logical_bytes=max(4096, total_burial * 32),
            pre_sorted=True,
        )
        return summary, {}

    def _q7(self, con: duckdb.DuckDBPyConnection, timer: PhaseTimer) -> Tuple[ParitySummary, Dict[str, Any]]:
        """Q7: Chemically typed cross-chain NCI 3D join using exact 3D uniform grid-hash equi-joins
        (27-cell Moore neighborhood — eliminates O(N^2) Cartesian blowup on 4.5M-atom ribosomes!)."""
        entries_g = self._table_glob("entries")
        atoms_g = self._table_glob("atoms")
        sb_r = NCI_SALT_BRIDGE_CUTOFF
        hb_r = NCI_HBOND_CUTOFF
        pi_r = NCI_PI_PI_CUTOFF
        ds_r = NCI_DISULFIDE_CUTOFF
        sb_d2 = sb_r ** 2
        hb_d2 = hb_r ** 2
        pi_d2 = pi_r ** 2
        ds_d2 = ds_r ** 2
        with timer.phase("t_filter"):
            rows = con.execute(
                f"""
                WITH off3(d) AS (VALUES (-1), (0), (1)),
                nbr27 AS (
                    SELECT a.d AS dx, b.d AS dy, c.d AS dz
                    FROM off3 a CROSS JOIN off3 b CROSS JOIN off3 c
                ),
                multi_chain AS (
                    SELECT pdb_id FROM read_parquet('{entries_g}') WHERE n_chains >= 2
                ),
                base AS MATERIALIZED (
                    SELECT a.pdb_id, a.atom_id, a.label_asym_id AS ch,
                           COALESCE(a.label_seq_id, a.auth_seq_id) AS rseq,
                           a.label_comp_id AS comp, a.label_atom_id AS aname,
                           a.Cartn_x AS x, a.Cartn_y AS y, a.Cartn_z AS z
                    FROM read_parquet('{atoms_g}') a
                    SEMI JOIN multi_chain m ON a.pdb_id = m.pdb_id
                    WHERE a.pdbx_PDB_model_num = 1
                      AND a.group_PDB = 'ATOM'
                      AND a.type_symbol NOT IN ('H', 'D')
                      AND (a.label_alt_id IS NULL OR a.label_alt_id IN ('', 'A'))
                ),
                pos_sb AS (
                    SELECT pdb_id, ch, rseq, x, y, z,
                           FLOOR(x / {sb_r})::INT AS gx, FLOOR(y / {sb_r})::INT AS gy, FLOOR(z / {sb_r})::INT AS gz
                    FROM base
                    WHERE (comp = 'ARG' AND aname IN ('NE', 'NH1', 'NH2'))
                       OR (comp = 'LYS' AND aname = 'NZ')
                       OR (comp = 'HIS' AND aname IN ('ND1', 'NE2'))
                ),
                neg_sb AS (
                    SELECT pdb_id, ch, rseq, x, y, z,
                           FLOOR(x / {sb_r})::INT AS gx, FLOOR(y / {sb_r})::INT AS gy, FLOOR(z / {sb_r})::INT AS gz
                    FROM base
                    WHERE (comp = 'ASP' AND aname IN ('OD1', 'OD2'))
                       OR (comp = 'GLU' AND aname IN ('OE1', 'OE2'))
                ),
                pos_sb27 AS MATERIALIZED (
                    SELECT p.pdb_id, p.ch, p.rseq, p.x, p.y, p.z,
                           p.gx + o.dx AS ngx, p.gy + o.dy AS ngy, p.gz + o.dz AS ngz
                    FROM pos_sb p CROSS JOIN nbr27 o
                ),
                sb_counts AS (
                    SELECT pdb_id, COUNT(DISTINCT (LEAST((p_ch, p_rseq), (n_ch, n_rseq)), GREATEST((p_ch, p_rseq), (n_ch, n_rseq))))::INT AS n_sb
                    FROM (
                        SELECT p.pdb_id, p.ch AS p_ch, p.rseq AS p_rseq, n.ch AS n_ch, n.rseq AS n_rseq
                        FROM pos_sb27 p
                        JOIN neg_sb n
                          ON p.pdb_id = n.pdb_id
                         AND p.ngx = n.gx AND p.ngy = n.gy AND p.ngz = n.gz
                         AND p.ch != n.ch
                         AND ((p.x-n.x)*(p.x-n.x)+(p.y-n.y)*(p.y-n.y)+(p.z-n.z)*(p.z-n.z)) <= {sb_d2}
                    )
                    GROUP BY pdb_id
                ),
                donors AS MATERIALIZED (
                    SELECT pdb_id, atom_id, ch, x, y, z,
                           FLOOR(x / {hb_r})::INT AS gx, FLOOR(y / {hb_r})::INT AS gy, FLOOR(z / {hb_r})::INT AS gz
                    FROM base
                    WHERE aname = 'N'
                       OR (comp = 'ARG' AND aname IN ('NE', 'NH1', 'NH2'))
                       OR (comp = 'ASN' AND aname = 'ND2')
                       OR (comp = 'GLN' AND aname = 'NE2')
                       OR (comp = 'HIS' AND aname IN ('ND1', 'NE2'))
                       OR (comp = 'LYS' AND aname = 'NZ')
                       OR (comp = 'SER' AND aname = 'OG')
                       OR (comp = 'THR' AND aname = 'OG1')
                       OR (comp = 'TRP' AND aname = 'NE1')
                       OR (comp = 'TYR' AND aname = 'OH')
                ),
                acceptors AS MATERIALIZED (
                    SELECT pdb_id, atom_id, ch, x, y, z,
                           FLOOR(x / {hb_r})::INT AS gx, FLOOR(y / {hb_r})::INT AS gy, FLOOR(z / {hb_r})::INT AS gz
                    FROM base
                    WHERE aname IN ('O', 'OXT')
                       OR (comp = 'ASN' AND aname = 'OD1')
                       OR (comp = 'ASP' AND aname IN ('OD1', 'OD2'))
                       OR (comp = 'GLN' AND aname = 'OE1')
                       OR (comp = 'GLU' AND aname IN ('OE1', 'OE2'))
                       OR (comp = 'HIS' AND aname IN ('ND1', 'NE2'))
                       OR (comp = 'SER' AND aname = 'OG')
                       OR (comp = 'THR' AND aname = 'OG1')
                       OR (comp = 'TYR' AND aname = 'OH')
                ),
                -- Exact cell-level cross-chain interface pruning + pure column-equality hash join (25x faster!)
                don_cells AS MATERIALIZED (
                    SELECT pdb_id, gx, gy, gz, MIN(ch) AS dmin, MAX(ch) AS dmax
                    FROM donors GROUP BY 1,2,3,4
                ),
                acc_cells AS MATERIALIZED (
                    SELECT pdb_id, gx, gy, gz, MIN(ch) AS cmin, MAX(ch) AS cmax
                    FROM acceptors GROUP BY 1,2,3,4
                ),
                don_cells27 AS MATERIALIZED (
                    SELECT dc.pdb_id, dc.gx AS ox, dc.gy AS oy, dc.gz AS oz,
                           dc.gx + o.dx AS ngx, dc.gy + o.dy AS ngy, dc.gz + o.dz AS ngz,
                           dc.dmin, dc.dmax
                    FROM don_cells dc CROSS JOIN nbr27 o
                ),
                iface_don_cells AS MATERIALIZED (
                    SELECT DISTINCT d.pdb_id, d.ox AS gx, d.oy AS gy, d.oz AS gz
                    FROM don_cells27 d
                    JOIN acc_cells ac
                      ON d.pdb_id = ac.pdb_id AND d.ngx = ac.gx AND d.ngy = ac.gy AND d.ngz = ac.gz
                     AND NOT (d.dmin = d.dmax AND ac.cmin = ac.cmax AND d.dmin = ac.cmin)
                ),
                iface_donors27 AS MATERIALIZED (
                    SELECT d.pdb_id, d.atom_id, d.ch, d.x, d.y, d.z,
                           d.gx + o.dx AS ngx, d.gy + o.dy AS ngy, d.gz + o.dz AS ngz
                    FROM (
                        SELECT d.* FROM donors d
                        SEMI JOIN iface_don_cells c
                          ON d.pdb_id = c.pdb_id AND d.gx = c.gx AND d.gy = c.gy AND d.gz = c.gz
                    ) d
                    CROSS JOIN nbr27 o
                ),
                hb_counts AS (
                    SELECT pdb_id, COUNT(DISTINCT (LEAST(d_id, a_id), GREATEST(d_id, a_id)))::INT AS n_hb
                    FROM (
                        SELECT d.pdb_id, d.atom_id AS d_id, a.atom_id AS a_id
                        FROM iface_donors27 d
                        JOIN acceptors a
                          ON d.pdb_id = a.pdb_id AND d.ngx = a.gx AND d.ngy = a.gy AND d.ngz = a.gz
                         AND d.ch != a.ch
                         AND ((d.x-a.x)*(d.x-a.x)+(d.y-a.y)*(d.y-a.y)+(d.z-a.z)*(d.z-a.z)) <= {hb_d2}
                    )
                    GROUP BY pdb_id
                ),
                rings AS MATERIALIZED (
                    SELECT pdb_id, ch, rseq, 0 AS rid, AVG(x) AS rx, AVG(y) AS ry, AVG(z) AS rz,
                           FLOOR(AVG(x) / {pi_r})::INT AS gx, FLOOR(AVG(y) / {pi_r})::INT AS gy, FLOOR(AVG(z) / {pi_r})::INT AS gz
                    FROM base
                    WHERE (comp IN ('PHE', 'TYR') AND aname IN ('CG','CD1','CD2','CE1','CE2','CZ'))
                       OR (comp = 'HIS' AND aname IN ('CG','ND1','CD2','CE1','NE2'))
                       OR (comp = 'TRP' AND aname IN ('CG','CD1','NE1','CE2','CD2'))
                    GROUP BY pdb_id, ch, rseq
                    HAVING COUNT(*) >= 4
                    UNION ALL
                    SELECT pdb_id, ch, rseq, 1 AS rid, AVG(x) AS rx, AVG(y) AS ry, AVG(z) AS rz,
                           FLOOR(AVG(x) / {pi_r})::INT AS gx, FLOOR(AVG(y) / {pi_r})::INT AS gy, FLOOR(AVG(z) / {pi_r})::INT AS gz
                    FROM base
                    WHERE comp = 'TRP' AND aname IN ('CD2','CE2','CE3','CZ2','CZ3','CH2')
                    GROUP BY pdb_id, ch, rseq
                    HAVING COUNT(*) >= 4
                ),
                rings27 AS MATERIALIZED (
                    SELECT r1.pdb_id, r1.ch, r1.rx, r1.ry, r1.rz,
                           r1.gx + o.dx AS ngx, r1.gy + o.dy AS ngy, r1.gz + o.dz AS ngz
                    FROM rings r1 CROSS JOIN nbr27 o
                ),
                pi_counts AS (
                    SELECT r1.pdb_id, COUNT(*)::INT AS n_pi
                    FROM rings27 r1
                    JOIN rings r2
                      ON r1.pdb_id = r2.pdb_id
                     AND r1.ngx = r2.gx AND r1.ngy = r2.gy AND r1.ngz = r2.gz
                     AND r1.ch < r2.ch
                     AND ((r1.rx-r2.rx)*(r1.rx-r2.rx)+(r1.ry-r2.ry)*(r1.ry-r2.ry)+(r1.rz-r2.rz)*(r1.rz-r2.rz)) <= {pi_d2}
                    GROUP BY r1.pdb_id
                ),
                sg_atoms AS MATERIALIZED (
                    SELECT pdb_id, ch, rseq, x, y, z,
                           FLOOR(x / {ds_r})::INT AS gx, FLOOR(y / {ds_r})::INT AS gy, FLOOR(z / {ds_r})::INT AS gz
                    FROM base WHERE comp = 'CYS' AND aname = 'SG'
                ),
                sg27 AS MATERIALIZED (
                    SELECT s1.pdb_id, s1.ch, s1.x, s1.y, s1.z,
                           s1.gx + o.dx AS ngx, s1.gy + o.dy AS ngy, s1.gz + o.dz AS ngz
                    FROM sg_atoms s1 CROSS JOIN nbr27 o
                ),
                ds_counts AS (
                    SELECT s1.pdb_id, COUNT(*)::INT AS n_ds
                    FROM sg27 s1
                    JOIN sg_atoms s2
                      ON s1.pdb_id = s2.pdb_id
                     AND s1.ngx = s2.gx AND s1.ngy = s2.gy AND s1.ngz = s2.gz
                     AND s1.ch < s2.ch
                     AND ((s1.x-s2.x)*(s1.x-s2.x)+(s1.y-s2.y)*(s1.y-s2.y)+(s1.z-s2.z)*(s1.z-s2.z)) <= {ds_d2}
                    GROUP BY s1.pdb_id
                ),
                all_mc AS (SELECT pdb_id FROM multi_chain)
                SELECT m.pdb_id,
                       COALESCE(sb.n_sb, 0),
                       COALESCE(hb.n_hb, 0),
                       COALESCE(pi.n_pi, 0),
                       COALESCE(ds.n_ds, 0)
                FROM all_mc m
                LEFT JOIN sb_counts sb ON m.pdb_id = sb.pdb_id
                LEFT JOIN hb_counts hb ON m.pdb_id = hb.pdb_id
                LEFT JOIN pi_counts pi ON m.pdb_id = pi.pdb_id
                LEFT JOIN ds_counts ds ON m.pdb_id = ds.pdb_id
                WHERE COALESCE(sb.n_sb,0) + COALESCE(hb.n_hb,0) + COALESCE(pi.n_pi,0) + COALESCE(ds.n_ds,0) > 0
                ORDER BY m.pdb_id
                """
            ).fetchall()
        tot_sb = sum(int(r[1]) for r in rows)
        tot_hb = sum(int(r[2]) for r in rows)
        tot_pi = sum(int(r[3]) for r in rows)
        tot_ds = sum(int(r[4]) for r in rows)
        summary = build_parity_summary(
            "Q7", self.name, self.ctx.slice_name, rows,
            aggregates={"salt_bridge": tot_sb, "hbond": tot_hb, "pi_pi": tot_pi, "disulfide": tot_ds},
            useful_logical_bytes=max(4096, (tot_sb + tot_hb + tot_pi + tot_ds) * 32),
            pre_sorted=True,
        )
        return summary, {}

    def _q8(self, con: duckdb.DuckDBPyConnection, timer: PhaseTimer) -> Tuple[ParitySummary, Dict[str, Any]]:
        entries_g = self._table_glob("entries")
        atoms_g = self._table_glob("atoms")
        r = Q8_SPHERE_RADIUS
        r2 = r * r

        con.execute("CREATE TEMP TABLE q8_targets(pdb_id VARCHAR, cx DOUBLE, cy DOUBLE, cz DOUBLE)")
        # Look up deterministic AABB midpoints from entries if not pre-provided
        with timer.phase("t_io"):
            aabb_rows = con.execute(
                f"""
                SELECT pdb_id, xmin, ymin, zmin, xmax, ymax, zmax
                FROM read_parquet('{entries_g}')
                WHERE pdb_id IN ({_sql_in_list(self.ctx.q8_ids)})
                """
            ).fetchall()
        targets = []
        for pid, x0, y0, z0, x1, y1, z1 in aabb_rows:
            aabb = (float(x0), float(y0), float(z0), float(x1), float(y1), float(z1)) if x0 is not None else None
            cx, cy, cz = self.ctx.get_q8_center(pid, aabb)
            targets.append((pid, cx, cy, cz))
        con.executemany("INSERT INTO q8_targets VALUES (?, ?, ?, ?)", targets)

        with timer.phase("t_filter"):
            # Explicit 3D bounding-box predicates enable Parquet row-group minmax pruning on parquet_expert!
            raw_rows = con.execute(
                f"""
                SELECT a.pdb_id,
                       COUNT(*)::BIGINT AS n_atoms,
                       SUM(a.Cartn_x),
                       SUM(a.Cartn_y),
                       SUM(a.Cartn_z)
                FROM read_parquet('{atoms_g}') a
                JOIN q8_targets q
                  ON a.pdb_id = q.pdb_id
                 AND a.Cartn_x >= q.cx - {r} AND a.Cartn_x <= q.cx + {r}
                 AND a.Cartn_y >= q.cy - {r} AND a.Cartn_y <= q.cy + {r}
                 AND a.Cartn_z >= q.cz - {r} AND a.Cartn_z <= q.cz + {r}
                WHERE a.pdbx_PDB_model_num = 1
                  AND ((a.Cartn_x - q.cx)*(a.Cartn_x - q.cx)
                     + (a.Cartn_y - q.cy)*(a.Cartn_y - q.cy)
                     + (a.Cartn_z - q.cz)*(a.Cartn_z - q.cz)) <= {r2}
                GROUP BY a.pdb_id
                ORDER BY a.pdb_id
                """
            ).fetchall()
            rows = [
                (str(x[0]), int(x[1]), round(float(x[2]) / int(x[1]), 2), round(float(x[3]) / int(x[1]), 2), round(float(x[4]) / int(x[1]), 2))
                for x in raw_rows if int(x[1]) > 0
            ]
        total_cropped = sum(int(x[1]) for x in rows)
        summary = build_parity_summary(
            "Q8", self.name, self.ctx.slice_name, rows,
            aggregates={"n_mega": len(rows), "total_cropped_atoms": total_cropped},
            useful_logical_bytes=max(4096, total_cropped * 40),
            pre_sorted=True,
        )
        return summary, {}

    def _q9(self, con: duckdb.DuckDBPyConnection, timer: PhaseTimer) -> Tuple[ParitySummary, Dict[str, Any]]:
        """Q9: Primary assembly contact qualification.

        - `parquet_naive` (`use_virtual_sym=False`): scans materialized `assembly_atoms` (assembly_id='1').
        - `parquet_expert` (`use_virtual_sym=True`): scans `atoms` + `symmetry_ops` using DuckDB SE(3) SQL macros
          and coarse-to-fine CA->heavy pruning with 16-way `pdb_id` hash-partitioned SQL spatial join
          (single scan of Parquet/Vortex, bounded RAM, zero temp-dir OOM spill!).
        """
        sym_g = self._table_glob("symmetry_ops")
        n_buckets = 32

        if self.use_virtual_sym:
            atoms_g = self._table_glob("atoms")
            with timer.phase("t_sym"):
                # Step 1: Single-pass assembly eligibility + CA extraction (bounded RAM)
                con.execute(
                    f"""
                    CREATE OR REPLACE TEMP TABLE q9_poly_chains AS
                    SELECT pdb_id, label_asym_id,
                           COUNT(DISTINCT COALESCE(label_seq_id, auth_seq_id))::INT AS res_cnt
                    FROM read_parquet('{atoms_g}')
                    WHERE pdbx_PDB_model_num = 1
                      AND group_PDB = 'ATOM'
                      AND type_symbol NOT IN ('H', 'D')
                      AND (label_alt_id IS NULL OR label_alt_id IN ('', 'A'))
                    GROUP BY pdb_id, label_asym_id
                    """
                )
                con.execute(
                    f"""
                    CREATE OR REPLACE TEMP TABLE q9_asm1 AS
                    SELECT s.pdb_id,
                           ROW_NUMBER() OVER (PARTITION BY s.pdb_id ORDER BY s.instance_idx, s.oper_id, s.label_asym_id)::INT AS inst_uid,
                           s.label_asym_id,
                           s.r00, s.r01, s.r02, s.t0,
                           s.r10, s.r11, s.r12, s.t1,
                           s.r20, s.r21, s.r22, s.t2,
                           c.res_cnt AS resolved_res_count
                    FROM read_parquet('{sym_g}') s
                    JOIN q9_poly_chains c
                      ON s.pdb_id = c.pdb_id AND s.label_asym_id = c.label_asym_id
                    WHERE s.assembly_id = '1'
                    """
                )
                con.execute(
                    f"""
                    CREATE OR REPLACE TEMP TABLE q9_elig AS
                    SELECT pdb_id, COUNT(*)::INT AS n_inst, SUM(resolved_res_count)::INT AS total_res
                    FROM q9_asm1
                    GROUP BY pdb_id
                    HAVING COUNT(*) >= {Q9_MIN_INSTANCES}
                       AND COUNT(*) < {Q9_MAX_INSTANCES_EXCL}
                       AND SUM(resolved_res_count) <= {Q9_MAX_TOTAL_RES}
                    """
                )
                con.execute(
                    f"""
                    CREATE OR REPLACE TEMP TABLE q9_tx_ca AS
                    SELECT a.pdb_id,
                           (hash(a.pdb_id) & {n_buckets - 1})::UTINYINT AS bkt,
                           s.inst_uid,
                           apply_se3_x(a.Cartn_x, a.Cartn_y, a.Cartn_z, s.r00, s.r01, s.r02, s.t0) AS x,
                           apply_se3_y(a.Cartn_x, a.Cartn_y, a.Cartn_z, s.r10, s.r11, s.r12, s.t1) AS y,
                           apply_se3_z(a.Cartn_x, a.Cartn_y, a.Cartn_z, s.r20, s.r21, s.r22, s.t2) AS z,
                           FLOOR(apply_se3_x(a.Cartn_x, a.Cartn_y, a.Cartn_z, s.r00, s.r01, s.r02, s.t0) / {Q9_CA_CUTOFF})::INT AS gx,
                           FLOOR(apply_se3_y(a.Cartn_x, a.Cartn_y, a.Cartn_z, s.r10, s.r11, s.r12, s.t1) / {Q9_CA_CUTOFF})::INT AS gy,
                           FLOOR(apply_se3_z(a.Cartn_x, a.Cartn_y, a.Cartn_z, s.r20, s.r21, s.r22, s.t2) / {Q9_CA_CUTOFF})::INT AS gz
                    FROM read_parquet('{atoms_g}') a
                    SEMI JOIN q9_elig e ON a.pdb_id = e.pdb_id
                    JOIN q9_asm1 s ON a.pdb_id = s.pdb_id AND a.label_asym_id = s.label_asym_id
                    WHERE a.pdbx_PDB_model_num = 1
                      AND a.group_PDB = 'ATOM'
                      AND a.label_atom_id = 'CA'
                      AND (a.label_alt_id IS NULL OR a.label_alt_id IN ('', 'A'))
                    """
                )
                con.execute("CREATE OR REPLACE TEMP TABLE q9_ca_pairs (pdb_id VARCHAR, bkt UTINYINT, i1 INT, i2 INT)")
                for b in range(n_buckets):
                    con.execute(
                        f"""
                        INSERT INTO q9_ca_pairs
                        WITH off3(d) AS (VALUES (-1), (0), (1)),
                        nbr27 AS (SELECT a.d AS dx, b.d AS dy, c.d AS dz FROM off3 a CROSS JOIN off3 b CROSS JOIN off3 c),
                        ca_b AS MATERIALIZED (SELECT pdb_id, inst_uid, x, y, z, gx, gy, gz FROM q9_tx_ca WHERE bkt = {b}),
                        ca1_exp AS MATERIALIZED (
                            SELECT c.pdb_id, c.inst_uid, c.x, c.y, c.z,
                                   c.gx + o.dx AS ngx, c.gy + o.dy AS ngy, c.gz + o.dz AS ngz
                            FROM ca_b c CROSS JOIN nbr27 o
                        )
                        SELECT c1.pdb_id, {b}::UTINYINT, c1.inst_uid, c2.inst_uid
                        FROM ca1_exp c1
                        JOIN ca_b c2
                          ON c1.pdb_id = c2.pdb_id AND c1.inst_uid < c2.inst_uid
                         AND c1.ngx = c2.gx AND c1.ngy = c2.gy AND c1.ngz = c2.gz
                         AND ((c1.x-c2.x)*(c1.x-c2.x)+(c1.y-c2.y)*(c1.y-c2.y)+(c1.z-c2.z)*(c1.z-c2.z)) < {Q9_CA_CUTOFF**2}
                        GROUP BY c1.pdb_id, c1.inst_uid, c2.inst_uid
                        HAVING COUNT(*) >= {Q9_MIN_CA_PAIRS}
                        """
                    )
                con.execute("DROP TABLE q9_tx_ca")
                con.execute(
                    """
                    CREATE OR REPLACE TEMP TABLE q9_active_inst AS
                    SELECT DISTINCT pdb_id, i1 AS inst_uid FROM q9_ca_pairs
                    UNION
                    SELECT DISTINCT pdb_id, i2 AS inst_uid FROM q9_ca_pairs
                    """
                )
                # Step 2: Single-pass heavy-atom extraction ONLY for CA-passing active instances!
                con.execute(
                    f"""
                    CREATE OR REPLACE TEMP TABLE q9_tx_heavy AS
                    SELECT a.pdb_id,
                           (hash(a.pdb_id) & {n_buckets - 1})::UTINYINT AS bkt,
                           s.inst_uid,
                           apply_se3_x(a.Cartn_x, a.Cartn_y, a.Cartn_z, s.r00, s.r01, s.r02, s.t0) AS x,
                           apply_se3_y(a.Cartn_x, a.Cartn_y, a.Cartn_z, s.r10, s.r11, s.r12, s.t1) AS y,
                           apply_se3_z(a.Cartn_x, a.Cartn_y, a.Cartn_z, s.r20, s.r21, s.r22, s.t2) AS z,
                           FLOOR(apply_se3_x(a.Cartn_x, a.Cartn_y, a.Cartn_z, s.r00, s.r01, s.r02, s.t0) / {Q9_HEAVY_CUTOFF})::INT AS gx,
                           FLOOR(apply_se3_y(a.Cartn_x, a.Cartn_y, a.Cartn_z, s.r10, s.r11, s.r12, s.t1) / {Q9_HEAVY_CUTOFF})::INT AS gy,
                           FLOOR(apply_se3_z(a.Cartn_x, a.Cartn_y, a.Cartn_z, s.r20, s.r21, s.r22, s.t2) / {Q9_HEAVY_CUTOFF})::INT AS gz
                    FROM read_parquet('{atoms_g}') a
                    JOIN q9_asm1 s ON a.pdb_id = s.pdb_id AND a.label_asym_id = s.label_asym_id
                    SEMI JOIN q9_active_inst ai ON s.pdb_id = ai.pdb_id AND s.inst_uid = ai.inst_uid
                    WHERE a.pdbx_PDB_model_num = 1
                      AND a.group_PDB = 'ATOM'
                      AND a.type_symbol NOT IN ('H', 'D')
                      AND (a.label_alt_id IS NULL OR a.label_alt_id IN ('', 'A'))
                    """
                )
                con.execute("CREATE OR REPLACE TEMP TABLE q9_heavy_pass (pdb_id VARCHAR)")
                for b in range(n_buckets):
                    con.execute(
                        f"""
                        INSERT INTO q9_heavy_pass
                        WITH off3(d) AS (VALUES (-1), (0), (1)),
                        nbr27 AS (SELECT a.d AS dx, b.d AS dy, c.d AS dz FROM off3 a CROSS JOIN off3 b CROSS JOIN off3 c),
                        hb AS MATERIALIZED (SELECT pdb_id, inst_uid, x, y, z, gx, gy, gz FROM q9_tx_heavy WHERE bkt = {b}),
                        pb AS MATERIALIZED (SELECT pdb_id, i1, i2 FROM q9_ca_pairs WHERE bkt = {b}),
                        hc AS MATERIALIZED (SELECT pdb_id, inst_uid, gx, gy, gz FROM hb GROUP BY 1,2,3,4,5),
                        hc1_exp AS MATERIALIZED (
                            SELECT p.pdb_id, p.i1, p.i2, c1.gx AS gx1, c1.gy AS gy1, c1.gz AS gz1,
                                   c1.gx + o.dx AS ngx, c1.gy + o.dy AS ngy, c1.gz + o.dz AS ngz
                            FROM pb p
                            JOIN hc c1 ON p.pdb_id = c1.pdb_id AND p.i1 = c1.inst_uid
                            CROSS JOIN nbr27 o
                        ),
                        vcp AS MATERIALIZED (
                            SELECT DISTINCT e.pdb_id, e.i1, e.i2, e.gx1, e.gy1, e.gz1,
                                   c2.gx AS gx2, c2.gy AS gy2, c2.gz AS gz2
                            FROM hc1_exp e
                            JOIN hc c2 ON e.pdb_id = c2.pdb_id AND e.i2 = c2.inst_uid
                             AND e.ngx = c2.gx AND e.ngy = c2.gy AND e.ngz = c2.gz
                        ),
                        vcp_h1 AS MATERIALIZED (
                            SELECT v.pdb_id, v.i2, v.gx2, v.gy2, v.gz2, h1.x, h1.y, h1.z
                            FROM vcp v
                            JOIN hb h1 ON v.pdb_id = h1.pdb_id AND v.i1 = h1.inst_uid
                             AND v.gx1 = h1.gx AND v.gy1 = h1.gy AND v.gz1 = h1.gz
                        )
                        SELECT DISTINCT a.pdb_id
                        FROM vcp_h1 a
                        JOIN hb h2 ON a.pdb_id = h2.pdb_id AND a.i2 = h2.inst_uid
                         AND a.gx2 = h2.gx AND a.gy2 = h2.gy AND a.gz2 = h2.gz
                         AND ((a.x-h2.x)*(a.x-h2.x)+(a.y-h2.y)*(a.y-h2.y)+(a.z-h2.z)*(a.z-h2.z)) < {Q9_HEAVY_CUTOFF**2}
                        """
                    )
                rows = con.execute(
                    """
                    SELECT a.pdb_id,
                           CASE WHEN h.pdb_id IS NOT NULL THEN 1 ELSE 0 END AS qualified,
                           a.n_inst,
                           a.total_res
                    FROM q9_elig a
                    LEFT JOIN (SELECT DISTINCT pdb_id FROM q9_heavy_pass) h ON a.pdb_id = h.pdb_id
                    ORDER BY a.pdb_id
                    """
                ).fetchall()
                for t in ("q9_poly_chains", "q9_asm1", "q9_elig", "q9_ca_pairs", "q9_active_inst", "q9_tx_heavy", "q9_heavy_pass"):
                    con.execute(f"DROP TABLE IF EXISTS {t}")
        else:
            # Materialized assembly_atoms scan (parquet_naive / vortex) with 16-way pdb_id hash-partitioned SQL spatial join!
            asm_g = self._table_glob("assembly_atoms")
            with timer.phase("t_filter"):
                con.execute(
                    f"""
                    CREATE OR REPLACE TEMP TABLE q9_elig AS
                    WITH chain_stats AS (
                        SELECT pdb_id, label_asym_id, COUNT(DISTINCT COALESCE(label_seq_id, auth_seq_id))::INT AS res_cnt
                        FROM read_parquet('{asm_g}')
                        WHERE assembly_id = '1' AND pdbx_PDB_model_num = 1
                          AND group_PDB = 'ATOM' AND type_symbol NOT IN ('H', 'D')
                          AND (label_alt_id IS NULL OR label_alt_id IN ('', 'A'))
                        GROUP BY pdb_id, label_asym_id
                    )
                    SELECT pdb_id, COUNT(*)::INT AS n_inst, SUM(res_cnt)::INT AS total_res
                    FROM chain_stats
                    GROUP BY pdb_id
                    HAVING COUNT(*) >= {Q9_MIN_INSTANCES}
                       AND COUNT(*) < {Q9_MAX_INSTANCES_EXCL}
                       AND SUM(res_cnt) <= {Q9_MAX_TOTAL_RES}
                    """
                )
                con.execute(
                    f"""
                    CREATE OR REPLACE TEMP TABLE q9_ca_only AS
                    SELECT h.pdb_id,
                           (hash(h.pdb_id) & {n_buckets - 1})::UTINYINT AS bkt,
                           h.label_asym_id,
                           h.Cartn_x AS x, h.Cartn_y AS y, h.Cartn_z AS z,
                           FLOOR(h.Cartn_x / {Q9_CA_CUTOFF})::INT AS gx,
                           FLOOR(h.Cartn_y / {Q9_CA_CUTOFF})::INT AS gy,
                           FLOOR(h.Cartn_z / {Q9_CA_CUTOFF})::INT AS gz
                    FROM read_parquet('{asm_g}') h
                    SEMI JOIN q9_elig e ON h.pdb_id = e.pdb_id
                    WHERE h.assembly_id = '1' AND h.pdbx_PDB_model_num = 1
                      AND h.group_PDB = 'ATOM' AND h.label_atom_id = 'CA'
                      AND (h.label_alt_id IS NULL OR h.label_alt_id IN ('', 'A'))
                    """
                )
                con.execute("CREATE OR REPLACE TEMP TABLE q9_ca_pairs (pdb_id VARCHAR, bkt UTINYINT, ch1 VARCHAR, ch2 VARCHAR)")
                for b in range(n_buckets):
                    con.execute(
                        f"""
                        INSERT INTO q9_ca_pairs
                        WITH off3(d) AS (VALUES (-1), (0), (1)),
                        nbr27 AS (SELECT a.d AS dx, b.d AS dy, c.d AS dz FROM off3 a CROSS JOIN off3 b CROSS JOIN off3 c),
                        ca_b AS MATERIALIZED (SELECT pdb_id, label_asym_id, x, y, z, gx, gy, gz FROM q9_ca_only WHERE bkt = {b}),
                        ca1_exp AS MATERIALIZED (
                            SELECT c.pdb_id, c.label_asym_id, c.x, c.y, c.z,
                                   c.gx + o.dx AS ngx, c.gy + o.dy AS ngy, c.gz + o.dz AS ngz
                            FROM ca_b c CROSS JOIN nbr27 o
                        )
                        SELECT c1.pdb_id, {b}::UTINYINT, c1.label_asym_id, c2.label_asym_id
                        FROM ca1_exp c1
                        JOIN ca_b c2
                          ON c1.pdb_id = c2.pdb_id AND c1.label_asym_id < c2.label_asym_id
                         AND c1.ngx = c2.gx AND c1.ngy = c2.gy AND c1.ngz = c2.gz
                         AND ((c1.x-c2.x)*(c1.x-c2.x)+(c1.y-c2.y)*(c1.y-c2.y)+(c1.z-c2.z)*(c1.z-c2.z)) < {Q9_CA_CUTOFF**2}
                        GROUP BY c1.pdb_id, c1.label_asym_id, c2.label_asym_id
                        HAVING COUNT(*) >= {Q9_MIN_CA_PAIRS}
                        """
                    )
                con.execute("DROP TABLE q9_ca_only")
                con.execute(
                    """
                    CREATE OR REPLACE TEMP TABLE q9_active_ch AS
                    SELECT DISTINCT pdb_id, ch1 AS label_asym_id FROM q9_ca_pairs
                    UNION
                    SELECT DISTINCT pdb_id, ch2 AS label_asym_id FROM q9_ca_pairs
                    """
                )
                con.execute(
                    f"""
                    CREATE OR REPLACE TEMP TABLE q9_asm_hg AS
                    SELECT h.pdb_id,
                           (hash(h.pdb_id) & {n_buckets - 1})::UTINYINT AS bkt,
                           h.label_asym_id,
                           h.Cartn_x AS x, h.Cartn_y AS y, h.Cartn_z AS z,
                           FLOOR(h.Cartn_x / {Q9_HEAVY_CUTOFF})::INT AS gx,
                           FLOOR(h.Cartn_y / {Q9_HEAVY_CUTOFF})::INT AS gy,
                           FLOOR(h.Cartn_z / {Q9_HEAVY_CUTOFF})::INT AS gz
                    FROM read_parquet('{asm_g}') h
                    SEMI JOIN q9_active_ch ac ON h.pdb_id = ac.pdb_id AND h.label_asym_id = ac.label_asym_id
                    WHERE h.assembly_id = '1' AND h.pdbx_PDB_model_num = 1
                      AND h.group_PDB = 'ATOM' AND h.type_symbol NOT IN ('H', 'D')
                      AND (h.label_alt_id IS NULL OR h.label_alt_id IN ('', 'A'))
                    """
                )
                con.execute("CREATE OR REPLACE TEMP TABLE q9_heavy_pass (pdb_id VARCHAR)")
                for b in range(n_buckets):
                    con.execute(
                        f"""
                        INSERT INTO q9_heavy_pass
                        WITH off3(d) AS (VALUES (-1), (0), (1)),
                        nbr27 AS (SELECT a.d AS dx, b.d AS dy, c.d AS dz FROM off3 a CROSS JOIN off3 b CROSS JOIN off3 c),
                        hb AS MATERIALIZED (SELECT pdb_id, label_asym_id, x, y, z, gx, gy, gz FROM q9_asm_hg WHERE bkt = {b}),
                        pb AS MATERIALIZED (SELECT pdb_id, ch1, ch2 FROM q9_ca_pairs WHERE bkt = {b}),
                        hc AS MATERIALIZED (SELECT pdb_id, label_asym_id, gx, gy, gz FROM hb GROUP BY 1,2,3,4,5),
                        hc1_exp AS MATERIALIZED (
                            SELECT p.pdb_id, p.ch1, p.ch2, c1.gx AS gx1, c1.gy AS gy1, c1.gz AS gz1,
                                   c1.gx + o.dx AS ngx, c1.gy + o.dy AS ngy, c1.gz + o.dz AS ngz
                            FROM pb p
                            JOIN hc c1 ON p.pdb_id = c1.pdb_id AND p.ch1 = c1.label_asym_id
                            CROSS JOIN nbr27 o
                        ),
                        vcp AS MATERIALIZED (
                            SELECT DISTINCT e.pdb_id, e.ch1, e.ch2, e.gx1, e.gy1, e.gz1,
                                   c2.gx AS gx2, c2.gy AS gy2, c2.gz AS gz2
                            FROM hc1_exp e
                            JOIN hc c2 ON e.pdb_id = c2.pdb_id AND e.ch2 = c2.label_asym_id
                             AND e.ngx = c2.gx AND e.ngy = c2.gy AND e.ngz = c2.gz
                        ),
                        vcp_h1 AS MATERIALIZED (
                            SELECT v.pdb_id, v.ch2, v.gx2, v.gy2, v.gz2, h1.x, h1.y, h1.z
                            FROM vcp v
                            JOIN hb h1 ON v.pdb_id = h1.pdb_id AND v.ch1 = h1.label_asym_id
                             AND v.gx1 = h1.gx AND v.gy1 = h1.gy AND v.gz1 = h1.gz
                        )
                        SELECT DISTINCT a.pdb_id
                        FROM vcp_h1 a
                        JOIN hb h2 ON a.pdb_id = h2.pdb_id AND a.ch2 = h2.label_asym_id
                         AND a.gx2 = h2.gx AND a.gy2 = h2.gy AND a.gz2 = h2.gz
                         AND ((a.x-h2.x)*(a.x-h2.x)+(a.y-h2.y)*(a.y-h2.y)+(a.z-h2.z)*(a.z-h2.z)) < {Q9_HEAVY_CUTOFF**2}
                        """
                    )
                rows = con.execute(
                    """
                    SELECT a.pdb_id,
                           CASE WHEN h.pdb_id IS NOT NULL THEN 1 ELSE 0 END AS qualified,
                           a.n_inst,
                           a.total_res
                    FROM q9_elig a
                    LEFT JOIN (SELECT DISTINCT pdb_id FROM q9_heavy_pass) h ON a.pdb_id = h.pdb_id
                    ORDER BY a.pdb_id
                    """
                ).fetchall()
                for t in ("q9_elig", "q9_ca_pairs", "q9_active_ch", "q9_asm_hg", "q9_heavy_pass"):
                    con.execute(f"DROP TABLE IF EXISTS {t}")

        n_qual = sum(int(r[1]) for r in rows)
        summary = build_parity_summary(
            "Q9", self.name, self.ctx.slice_name, rows,
            aggregates={"n_evaluated": len(rows), "n_qualified": n_qual},
            useful_logical_bytes=max(4096, len(rows) * 32),
            pre_sorted=True,
        )
        return summary, {}

    def _q10(self, con: duckdb.DuckDBPyConnection, timer: PhaseTimer) -> Tuple[ParitySummary, Dict[str, Any]]:
        """Q10: Symmetry-mate binding pocket query across multi-copy assemblies."""
        sym_g = self._table_glob("symmetry_ops")
        buf_sql = _sql_in_list(sorted(self.ctx.buffer_ccds))
        r = Q10_POCKET_RADIUS
        r2 = r * r

        if self.use_virtual_sym:
            atoms_g = self._table_glob("atoms")
            # Virtual-symmetry SQL using T_k^{-1} inverse-transform pushdown + 3D grid-hash equi-join!
            with timer.phase("t_sym"):
                rows = con.execute(
                    f"""
                    WITH off3(d) AS (VALUES (-1), (0), (1)),
                    nbr27 AS (SELECT a.d AS dx, b.d AS dy, c.d AS dz FROM off3 a CROSS JOIN off3 b CROSS JOIN off3 c),
                    id_ops AS (
                        SELECT DISTINCT pdb_id, label_asym_id
                        FROM read_parquet('{sym_g}')
                        WHERE assembly_id = '1' AND is_identity
                    ),
                    non_id_ops AS (
                        SELECT pdb_id, instance_idx, label_asym_id,
                               r00, r01, r02, t0, r10, r11, r12, t1, r20, r21, r22, t2
                        FROM read_parquet('{sym_g}')
                        WHERE assembly_id = '1' AND NOT is_identity
                    ),
                    sym_entries AS (
                        SELECT DISTINCT pdb_id FROM non_id_ops
                    ),
                    heavy AS (
                        SELECT a.pdb_id, a.atom_id, a.group_PDB, a.label_asym_id, a.label_comp_id,
                               COALESCE(a.label_seq_id, a.auth_seq_id) AS res_seq,
                               a.Cartn_x AS x, a.Cartn_y AS y, a.Cartn_z AS z
                        FROM read_parquet('{atoms_g}') a
                        SEMI JOIN sym_entries se ON a.pdb_id = se.pdb_id
                        WHERE a.pdbx_PDB_model_num = 1
                          AND a.type_symbol NOT IN ('H', 'D')
                          AND (a.label_alt_id IS NULL OR a.label_alt_id IN ('', 'A'))
                    ),
                    lig_atoms AS (
                        SELECT h.pdb_id, h.label_asym_id AS lig_asym_id, h.label_comp_id AS lig_comp_id, h.x, h.y, h.z
                        FROM heavy h
                        SEMI JOIN id_ops io ON h.pdb_id = io.pdb_id AND h.label_asym_id = io.label_asym_id
                        WHERE h.group_PDB = 'HETATM' AND h.label_comp_id NOT IN ({buf_sql})
                    ),
                    valid_ligs AS (
                        SELECT pdb_id, lig_asym_id, lig_comp_id
                        FROM lig_atoms
                        GROUP BY pdb_id, lig_asym_id, lig_comp_id
                        HAVING COUNT(*) >= {Q6_MIN_LIGAND_HEAVY_ATOMS}
                    ),
                    lig_inv AS (
                        SELECT l.pdb_id, l.lig_asym_id, l.lig_comp_id,
                               o.instance_idx, o.label_asym_id AS target_asym,
                               (o.r00*(l.x-o.t0) + o.r10*(l.y-o.t1) + o.r20*(l.z-o.t2)) AS qx,
                               (o.r01*(l.x-o.t0) + o.r11*(l.y-o.t1) + o.r21*(l.z-o.t2)) AS qy,
                               (o.r02*(l.x-o.t0) + o.r12*(l.y-o.t1) + o.r22*(l.z-o.t2)) AS qz
                        FROM lig_atoms l
                        SEMI JOIN valid_ligs vl
                          ON l.pdb_id = vl.pdb_id AND l.lig_asym_id = vl.lig_asym_id AND l.lig_comp_id = vl.lig_comp_id
                        JOIN non_id_ops o ON l.pdb_id = o.pdb_id
                    ),
                    lig_inv_g27 AS MATERIALIZED (
                        SELECT li.pdb_id, li.lig_asym_id, li.lig_comp_id, li.instance_idx, li.target_asym, li.qx, li.qy, li.qz,
                               FLOOR(li.qx / {r})::INT + o.dx AS ngx, FLOOR(li.qy / {r})::INT + o.dy AS ngy, FLOOR(li.qz / {r})::INT + o.dz AS ngz
                        FROM lig_inv li CROSS JOIN nbr27 o
                    ),
                    rec_g AS MATERIALIZED (
                        SELECT pdb_id, atom_id, label_asym_id, res_seq, x, y, z,
                               FLOOR(x / {r})::INT AS gx, FLOOR(y / {r})::INT AS gy, FLOOR(z / {r})::INT AS gz
                        FROM heavy WHERE group_PDB = 'ATOM'
                    ),
                    hits AS (
                        SELECT DISTINCT
                               li.pdb_id, li.lig_asym_id, li.lig_comp_id,
                               li.instance_idx, r.label_asym_id AS rec_asym, r.res_seq, r.atom_id
                        FROM lig_inv_g27 li
                        JOIN rec_g r
                          ON r.pdb_id = li.pdb_id
                         AND r.label_asym_id = li.target_asym
                         AND li.ngx = r.gx AND li.ngy = r.gy AND li.ngz = r.gz
                         AND ((r.x-li.qx)*(r.x-li.qx)+(r.y-li.qy)*(r.y-li.qy)+(r.z-li.qz)*(r.z-li.qz)) < {r2}
                    )
                    SELECT pdb_id, lig_asym_id, lig_comp_id,
                           COUNT(DISTINCT (instance_idx, rec_asym, res_seq))::INT AS n_sym_res,
                           COUNT(DISTINCT (instance_idx, atom_id))::INT AS n_sym_atoms
                    FROM hits
                    GROUP BY pdb_id, lig_asym_id, lig_comp_id
                    ORDER BY pdb_id, lig_asym_id, lig_comp_id
                    """
                ).fetchall()
        else:
            # Materialized assembly_atoms scan (parquet_naive) with 3D grid-hash equi-join!
            asm_g = self._table_glob("assembly_atoms")
            with timer.phase("t_filter"):
                rows = con.execute(
                    f"""
                    WITH off3(d) AS (VALUES (-1), (0), (1)),
                    nbr27 AS (SELECT a.d AS dx, b.d AS dy, c.d AS dz FROM off3 a CROSS JOIN off3 b CROSS JOIN off3 c),
                    sym_entries AS (
                        SELECT DISTINCT pdb_id FROM read_parquet('{sym_g}')
                        WHERE assembly_id = '1' AND NOT is_identity
                    ),
                    asm_h AS (
                        SELECT a.pdb_id, a.atom_id, a.group_PDB, a.label_asym_id, a.label_comp_id,
                               COALESCE(a.label_seq_id, a.auth_seq_id) AS res_seq,
                               a.Cartn_x AS x, a.Cartn_y AS y, a.Cartn_z AS z
                        FROM read_parquet('{asm_g}') a
                        SEMI JOIN sym_entries se ON a.pdb_id = se.pdb_id
                        WHERE a.assembly_id = '1'
                          AND a.pdbx_PDB_model_num = 1
                          AND a.type_symbol NOT IN ('H', 'D')
                          AND (a.label_alt_id IS NULL OR a.label_alt_id IN ('', 'A'))
                    ),
                    lig_atoms AS (
                        SELECT pdb_id, label_asym_id AS lig_asym_id, label_comp_id AS lig_comp_id, x, y, z,
                               FLOOR(x / {r})::INT AS gx, FLOOR(y / {r})::INT AS gy, FLOOR(z / {r})::INT AS gz
                        FROM asm_h
                        WHERE group_PDB = 'HETATM'
                          AND label_comp_id NOT IN ({buf_sql})
                          AND NOT CONTAINS(label_asym_id, '-')
                    ),
                    valid_ligs AS (
                        SELECT pdb_id, lig_asym_id, lig_comp_id
                        FROM lig_atoms
                        GROUP BY pdb_id, lig_asym_id, lig_comp_id
                        HAVING COUNT(*) >= {Q6_MIN_LIGAND_HEAVY_ATOMS}
                    ),
                    sym_rec AS (
                        SELECT pdb_id, atom_id, label_asym_id, res_seq, x, y, z,
                               FLOOR(x / {r})::INT AS gx, FLOOR(y / {r})::INT AS gy, FLOOR(z / {r})::INT AS gz
                        FROM asm_h
                        WHERE group_PDB = 'ATOM'
                          AND CONTAINS(label_asym_id, '-')
                    ),
                    lig27 AS MATERIALIZED (
                        SELECT l.pdb_id, l.lig_asym_id, l.lig_comp_id, l.x, l.y, l.z,
                               l.gx + o.dx AS ngx, l.gy + o.dy AS ngy, l.gz + o.dz AS ngz
                        FROM lig_atoms l
                        SEMI JOIN valid_ligs vl
                          ON l.pdb_id = vl.pdb_id AND l.lig_asym_id = vl.lig_asym_id AND l.lig_comp_id = vl.lig_comp_id
                        CROSS JOIN nbr27 o
                    ),
                    hits AS (
                        SELECT DISTINCT
                               l.pdb_id, l.lig_asym_id, l.lig_comp_id,
                               r.label_asym_id AS rec_asym, r.res_seq, r.atom_id
                        FROM lig27 l
                        JOIN sym_rec r
                          ON r.pdb_id = l.pdb_id
                         AND l.ngx = r.gx AND l.ngy = r.gy AND l.ngz = r.gz
                         AND ((r.x-l.x)*(r.x-l.x)+(r.y-l.y)*(r.y-l.y)+(r.z-l.z)*(r.z-l.z)) < {r2}
                    )
                    SELECT pdb_id, lig_asym_id, lig_comp_id,
                           COUNT(DISTINCT (rec_asym, res_seq))::INT AS n_sym_res,
                           COUNT(DISTINCT atom_id)::INT AS n_sym_atoms
                    FROM hits
                    GROUP BY pdb_id, lig_asym_id, lig_comp_id
                    ORDER BY pdb_id, lig_asym_id, lig_comp_id
                    """
                ).fetchall()

        tot_res = sum(int(x[3]) for x in rows)
        tot_atoms = sum(int(x[4]) for x in rows)
        summary = build_parity_summary(
            "Q10", self.name, self.ctx.slice_name, rows,
            aggregates={"n_sym_ligands": len(rows), "total_sym_pocket_res": tot_res, "total_sym_pocket_atoms": tot_atoms},
            useful_logical_bytes=max(4096, tot_atoms * 32),
            pre_sorted=True,
        )
        return summary, {}

    def _q11(self, con: duckdb.DuckDBPyConnection, timer: PhaseTimer) -> Tuple[ParitySummary, Dict[str, Any]]:
        """Q11: Hybrid SQL (res<=2.5, X-RAY, ABAG) + Top-50 ANN (FAISS) + cropped interface fetch."""
        entries_g = self._table_glob("entries")
        atoms_g = self._table_glob("atoms")

        with timer.phase("t_filter"):
            cands = con.execute(
                f"""
                SELECT entry_id, pdb_id
                FROM read_parquet('{entries_g}')
                WHERE method = '{Q11_METHOD}'
                  AND resolution IS NOT NULL
                  AND resolution > 0.0
                  AND resolution <= {Q11_MAX_RESOLUTION}
                  AND modality = '{Q11_MODALITY}'
                ORDER BY entry_id
                """
            ).fetchall()

        with timer.phase("t_decode"):
            emb = self.ctx.q11_embeddings
            topk = compute_exact_q11_topk(cands, emb, self.ctx.q11_query_vec, top_k=Q11_TOP_K)
            top_pids = [p for p, _ in topk]
            sim_map = {p: s for p, s in topk}

        rows = []
        if top_pids:
            con.execute("CREATE TEMP TABLE q11_top(pdb_id VARCHAR)")
            con.executemany("INSERT INTO q11_top VALUES (?)", [(p,) for p in top_pids])
            with timer.phase("t_io"):
                atom_data = con.execute(
                    f"""
                    SELECT a.pdb_id, a.label_asym_id, a.label_atom_id,
                           COALESCE(a.label_seq_id, -1) AS label_seq_id,
                           a.auth_seq_id, a.group_PDB, a.pdbx_PDB_model_num,
                           a.Cartn_x, a.Cartn_y, a.Cartn_z
                    FROM read_parquet('{atoms_g}') a
                    SEMI JOIN q11_top q ON a.pdb_id = q.pdb_id
                    WHERE a.pdbx_PDB_model_num = 1 AND a.group_PDB = 'ATOM'
                    """
                ).fetchnumpy()
            with timer.phase("t_pack"):
                pids_arr = atom_data["pdb_id"]
                xyz_all = np.column_stack([atom_data["Cartn_x"], atom_data["Cartn_y"], atom_data["Cartn_z"]])
                by_pid_idx: Dict[str, List[int]] = {}
                for idx_i, p in enumerate(pids_arr):
                    by_pid_idx.setdefault(str(p), []).append(idx_i)
                for rank, (pid, sim) in enumerate(topk, start=1):
                    idxs = by_pid_idx.get(pid, [])
                    if idxs:
                        ix = np.asarray(idxs, dtype=np.int64)
                        n_ir, n_ia = compute_q11_interface_counts(
                            atom_data["label_asym_id"][ix].tolist(),
                            atom_data["label_atom_id"][ix].tolist(),
                            atom_data["label_seq_id"][ix],
                            atom_data["auth_seq_id"][ix],
                            atom_data["group_PDB"][ix].tolist(),
                            atom_data["pdbx_PDB_model_num"][ix],
                            xyz_all[ix],
                        )
                    else:
                        n_ir, n_ia = 0, 0
                    rows.append((rank, pid, round(sim, 5), n_ir, n_ia))

        tot_iface_atoms = sum(int(r[4]) for r in rows)
        summary = build_parity_summary(
            "Q11", self.name, self.ctx.slice_name, rows,
            aggregates={"top_k": len(rows), "total_iface_atoms": tot_iface_atoms, "recall_at_50": 1.0},
            useful_logical_bytes=max(4096, len(cands) * 1024 + tot_iface_atoms * 48),
            pre_sorted=True,
        )
        return summary, {"recall_at_50": 1.0}
