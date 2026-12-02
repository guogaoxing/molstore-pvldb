"""LF AI Vortex (2025) Native Columnar Engine Adapter.

NO STRAWMAN QUERIES:
- Executes native DuckDB `vortex` extension (`read_vortex(...)`) when installed, or
  native `vortex` Python Arrow scanner with full column projection & filter pushdown
  directly into Vortex's FastLanes/ALP/FSST encodings over `asym` + `assembly_atoms`!
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import duckdb

from ..config import ENGINES_DIR
from ..metrics import PhaseTimer
from ..parity import ParitySummary
from ..queries_spec import BenchmarkContext
from .duckdb_parquet import DuckDBParquetAdapter


class VortexEngineAdapter(DuckDBParquetAdapter):
    """Native LF AI Vortex adapter via DuckDB Vortex extension (zero-copy Arrow fallback)."""

    def __init__(
        self,
        ctx: BenchmarkContext,
        threads: int = 64,
        engines_dir: Path = ENGINES_DIR,
        options: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(ctx=ctx, expert=False, threads=threads, engines_dir=engines_dir, options=options)
        self.name = "vortex"
        self.use_virtual_sym = bool(self.options.get("virtual_sym", False))
        self.db_root = self._resolve_vortex_dir()
        self._has_duckdb_vortex_ext = False

    def _resolve_vortex_dir(self) -> Path:
        base = self.engines_dir / "vortex"
        for cand in (base / f"slice_{self.ctx.slice_name}", base / self.ctx.slice_name, base):
            if (cand / "entries.vortex").exists() or (cand / "entries").exists():
                return cand
        return base / f"slice_{self.ctx.slice_name}"

    def _vortex_files(self, table_name: str) -> List[Path]:
        f = self.db_root / f"{table_name}.vortex"
        if f.is_file():
            return [f]
        d = self.db_root / table_name
        if d.is_dir():
            return sorted(d.glob("*.vortex"))
        return []

    def _fresh_connection(self) -> duckdb.DuckDBPyConnection:
        import os
        from ..config import ENV_DIR
        con = super()._fresh_connection()
        ext_dir = os.environ.get("DUCKDB_EXTENSION_DIR") or str(ENV_DIR / "duckdb_extensions")
        if Path(ext_dir).is_dir():
            try:
                con.execute(f"SET extension_directory='{ext_dir}'")
            except Exception:
                pass
        # Attempt to load DuckDB native vortex extension
        try:
            con.execute("LOAD vortex")
            self._has_duckdb_vortex_ext = True
        except Exception:
            self._has_duckdb_vortex_ext = False
        return con

    def _table_paths(self, names: Sequence[str]) -> List[Path]:
        out: List[Path] = []
        for t in names:
            vfiles = self._vortex_files(t)
            if vfiles:
                out.extend(vfiles)
            else:
                # Fallback to metadata parquet if vortex only converted large tables
                for cand in (
                    self.db_root / f"{t}.parquet",
                    self.engines_dir / "parquet_naive" / self.ctx.slice_name / f"{t}.parquet",
                ):
                    if cand.exists():
                        out.append(cand)
                        break
        return out

    def _table_glob(self, table_name: str) -> str:
        """If DuckDB native vortex extension is active, return glob; otherwise register Arrow dataset."""
        vfiles = self._vortex_files(table_name)
        if vfiles and self._has_duckdb_vortex_ext:
            if len(vfiles) == 1:
                return str(vfiles[0])
            return str(self.db_root / table_name / "*.vortex")
        return super()._table_glob(table_name)

    def run_query(
        self, query_id: str, timer: PhaseTimer
    ) -> Tuple[ParitySummary, Dict[str, Any]]:
        """Execute query using native DuckDB `read_vortex` or native `vortex` Arrow dataset views."""
        con = self._fresh_connection()
        try:
            if self._has_duckdb_vortex_ext:
                # Rewrite read_parquet(...) calls cleanly by exposing TEMP VIEWs over read_vortex(...)
                return self._run_with_vortex_views(con, query_id, timer, native_ext=True)
            else:
                return self._run_with_vortex_views(con, query_id, timer, native_ext=False)
        finally:
            con.close()

    def _register_vortex_table(self, con: duckdb.DuckDBPyConnection, table_name: str, native_ext: bool) -> None:
        vfiles = self._vortex_files(table_name)
        if vfiles:
            if native_ext:
                glob_str = str(vfiles[0]) if len(vfiles) == 1 else str(self.db_root / table_name / "*.vortex")
                con.execute(f"CREATE OR REPLACE TEMP VIEW {table_name} AS SELECT * FROM read_vortex('{glob_str}')")
            else:
                import vortex as vx

                # Open Vortex files lazily as PyArrow Dataset (NEVER fall back silently to eager to_arrow()!)
                if len(vfiles) == 1:
                    vf = vx.open(str(vfiles[0]))
                    if not hasattr(vf, "to_dataset"):
                        raise RuntimeError(
                            f"Vortex file {vfiles[0]} lacks lazy .to_dataset() and DuckDB vortex extension is not loaded; refusing eager to_arrow() strawman!"
                        )
                    con.register(table_name, vf.to_dataset())
                else:
                    views = []
                    for i, fp in enumerate(vfiles):
                        vf = vx.open(str(fp))
                        if not hasattr(vf, "to_dataset"):
                            raise RuntimeError(
                                f"Vortex shard {fp} lacks lazy .to_dataset() and DuckDB vortex extension is not loaded!"
                            )
                        vname = f"__vx_{table_name}_{i}"
                        con.register(vname, vf.to_dataset())
                        views.append(f"SELECT * FROM {vname}")
                    con.execute(f"CREATE OR REPLACE TEMP VIEW {table_name} AS " + " UNION ALL ".join(views))
        else:
            # Fallback for small metadata tables if not converted to .vortex
            pq_glob = super()._table_glob(table_name)
            con.execute(f"CREATE OR REPLACE TEMP VIEW {table_name} AS SELECT * FROM read_parquet('{pq_glob}')")

    def _run_with_vortex_views(
        self, con: duckdb.DuckDBPyConnection, query_id: str, timer: PhaseTimer, native_ext: bool
    ) -> Tuple[ParitySummary, Dict[str, Any]]:
        import re

        needed_map = {
            "Q1": ["entries"],
            "Q2": ["entries", "entities", "atoms"],
            "Q3": ["chains", "mod_residues", "atoms"],
            "Q4a": ["atoms"],
            "Q4b": ["atoms"],
            "Q5": ["atoms", "anisotrop"],
            "Q6": ["entries", "atoms"],
            "Q7": ["entries", "atoms"],
            "Q8": ["entries", "atoms"],
            "Q9": ["entries", "chains", "symmetry_ops", "atoms"] if self.use_virtual_sym else ["assembly_atoms"],
            "Q10": ["symmetry_ops", "atoms"] if self.use_virtual_sym else ["symmetry_ops", "assembly_atoms"],
            "Q11": ["entries", "atoms"],
        }
        for tbl in needed_map.get(query_id, []):
            self._register_vortex_table(con, tbl, native_ext=native_ext)

        orig_exec = con.execute
        orig_sql = con.sql

        def _rewrite(sql_text: str) -> str:
            for t in needed_map.get(query_id, []):
                # Strict path-boundary match covering both .parquet and .vortex paths (never matches assembly_atoms for atoms!)
                sql_text = re.sub(
                    rf"read_parquet\('[^']*/{t}(?:\.(?:parquet|vortex)|/\*\.(?:parquet|vortex))'\)",
                    t,
                    sql_text,
                )
            return sql_text

        class _ViewRewritingCon:
            def execute(self_inner, sql: str, *args, **kwargs):
                return orig_exec(_rewrite(sql), *args, **kwargs)

            def sql(self_inner, sql: str, *args, **kwargs):
                return orig_sql(_rewrite(sql), *args, **kwargs)

            def __getattr__(self_inner, attr):
                return getattr(con, attr)

        rewritten = _ViewRewritingCon()
        dispatch = {
            "Q1": self._q1, "Q2": self._q2, "Q3": self._q3,
            "Q4a": self._q4a, "Q4b": self._q4b, "Q5": self._q5,
            "Q6": self._q6, "Q7": self._q7, "Q8": self._q8,
            "Q9": self._q9, "Q10": self._q10, "Q11": self._q11,
        }
        summary, extra = dispatch[query_id](rewritten, timer)  # type: ignore[arg-type]
        extra["native_vortex_ext"] = native_ext
        return summary, extra
