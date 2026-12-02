"""Engine adapter factory for all 10 tuned baselines + MolStore."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from ..config import ENGINES_DIR
from ..queries_spec import BenchmarkContext
from .base import EngineAdapter
from .clickhouse_engine import ClickHouseEngineAdapter
from .duckdb_parquet import DuckDBParquetAdapter
from .gemmi_files import GemmiFilesAdapter
from .lance_engine import LanceEngineAdapter
from .molstore_engine import MolStoreEngineAdapter
from .postgis_engine import PostGISEngineAdapter
from .vortex_engine import VortexEngineAdapter
from .zarr_engine import ZarrV3EngineAdapter


def create_engine(
    engine_name: str,
    ctx: BenchmarkContext,
    threads: int = 64,
    engines_dir: Path = ENGINES_DIR,
    options: Optional[Dict[str, Any]] = None,
) -> EngineAdapter:
    """Instantiate the fairly-tuned adapter for `engine_name`."""
    opts = dict(options or {})
    if engine_name in ("raw_mmcif", "zstd_sharded", "bcif"):
        return GemmiFilesAdapter(ctx, mode=engine_name, threads=threads, engines_dir=engines_dir, options=opts)
    if engine_name == "parquet_naive":
        return DuckDBParquetAdapter(ctx, expert=False, threads=threads, engines_dir=engines_dir, options=opts)
    if engine_name == "parquet_expert":
        return DuckDBParquetAdapter(ctx, expert=True, threads=threads, engines_dir=engines_dir, options=opts)
    if engine_name == "vortex":
        return VortexEngineAdapter(ctx, threads=threads, engines_dir=engines_dir, options=opts)
    if engine_name == "lance":
        return LanceEngineAdapter(ctx, threads=threads, engines_dir=engines_dir, options=opts)
    if engine_name == "clickhouse":
        return ClickHouseEngineAdapter(ctx, threads=threads, engines_dir=engines_dir, options=opts)
    if engine_name == "postgis":
        return PostGISEngineAdapter(ctx, threads=threads, engines_dir=engines_dir, options=opts)
    if engine_name == "zarr_v3":
        return ZarrV3EngineAdapter(ctx, threads=threads, engines_dir=engines_dir, options=opts)
    if engine_name == "molstore" or engine_name.startswith("step"):
        return MolStoreEngineAdapter(ctx, threads=threads, engines_dir=engines_dir, options=opts)
    raise ValueError(f"Unknown engine: {engine_name}")


__all__ = ["EngineAdapter", "create_engine"]
