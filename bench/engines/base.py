"""Abstract base interface for all 11 PDBBench storage/query engine adapters."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..cold_cache import ColdCacheController
from ..config import ENGINES_DIR
from ..metrics import PhaseTimer
from ..parity import ParitySummary
from ..queries_spec import BenchmarkContext


class EngineAdapter(ABC):
    """Unified interface for running Q1-Q11 with verified cold-cache eviction & parity."""

    name: str = "base"

    def __init__(
        self,
        ctx: BenchmarkContext,
        threads: int = 64,
        engines_dir: Path = ENGINES_DIR,
        options: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.ctx = ctx
        self.threads = int(threads)
        self.engines_dir = Path(engines_dir)
        self.options = dict(options or {})
        self._prepared = False

    def prepare(self) -> None:
        """One-time lightweight open/setup (must not warm data pages before cold runs)."""
        self._prepared = True

    def close(self) -> None:
        """Release connections/handles."""
        pass

    @abstractmethod
    def target_paths_for_query(self, query_id: str) -> List[Path]:
        """Return the exact files/directories touched by `query_id` for posix_fadvise eviction."""

    def explicit_files_for_query(self, query_id: str) -> Optional[List[str]]:
        """Optional explicit file list (faster than os.walk for 253K-file directories)."""
        return None

    def daemon_pids(self) -> Sequence[int]:
        """Return active daemon PIDs (e.g., PostgreSQL / ClickHouse server) for I/O accounting."""
        return ()

    def evict_cache(self, cold_controller: ColdCacheController, query_id: str) -> None:
        """Drop OS page cache (and any user-space DB buffers) before a cold trial."""
        self.ctx.release_q11_mmap()
        explicit = self.explicit_files_for_query(query_id)
        if explicit is not None:
            cold_controller.evict_files([], explicit_file_list=explicit, verify_mincore=True)
        else:
            cold_controller.evict_files(self.target_paths_for_query(query_id), verify_mincore=True)

    def expected_min_cold_bytes(self, query_id: str) -> int:
        """Minimum physical bytes a genuine cold run MUST read from disk (prevents fake cold cache)."""
        # Default conservative floor (at least 4 KB; full scans scale with slice size)
        if query_id in ("Q1", "Q2", "Q3", "Q11"):
            return 4096
        if query_id in ("Q4a", "Q4b", "Q5", "Q8"):
            return 16384
        return 32768

    def supports_query(self, query_id: str) -> bool:
        return True

    @abstractmethod
    def run_query(
        self, query_id: str, timer: PhaseTimer
    ) -> Tuple[ParitySummary, Dict[str, Any]]:
        """Execute `query_id` using this engine's best idiomatic, fairly-tuned path."""
