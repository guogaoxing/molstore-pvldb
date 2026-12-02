"""High-level Python interface to MolStore C++20/AVX-512 Storage & Query Engine.

100% aligned with `bench/engines/molstore_engine.py`, `bench/ablations.py`,
`manifests/canonical_schema.json`, and `tests/audit_common.py`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import _molstore_cpp as _cpp

AblationConfig = _cpp.AblationConfig
PhaseTimers = _cpp.PhaseTimers
benchmark_codecs = _cpp.benchmark_codecs
benchmark_coord_codecs = _cpp.benchmark_coord_codecs
cpu_has_avx512 = _cpp.cpu_has_avx512
load_buffer_ccds_from_json = _cpp.load_buffer_ccds_from_json


class MolStore:
    """Zero-copy mmap/pread handle to a MolStore (`MSTR` v1) database directory."""

    def __init__(self, store_dir: str | Path, buffer_ccds_json: Optional[str | Path] = None):
        self.store_dir = Path(store_dir)
        if buffer_ccds_json is not None:
            _cpp.load_buffer_ccds_from_json(str(buffer_ccds_json))
        else:
            for cand in (
                self.store_dir.parent.parent / "manifests" / "buffer_ccds.json",
                self.store_dir.parent.parent.parent / "manifests" / "buffer_ccds.json",
                Path(__file__).resolve().parents[3] / "manifests" / "buffer_ccds.json",
            ):
                if cand.is_file():
                    _cpp.load_buffer_ccds_from_json(str(cand))
                    break
        self._eng = _cpp.MolStoreEngine()
        self._eng.open(str(self.store_dir))

    def close(self) -> None:
        self._eng.close()

    def __enter__(self) -> "MolStore":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    @property
    def num_entries(self) -> int:
        return int(self._eng.num_entries())

    def all_pdb_ids(self) -> List[str]:
        return list(self._eng.all_pdb_ids())

    def lookup_entry_idx(self, pdb_id: str) -> int:
        return int(self._eng.lookup_entry_idx(pdb_id.lower()))

    def entry_aabb(self, entry_idx: int) -> Tuple[float, float, float, float, float, float]:
        return tuple(float(v) for v in self._eng.entry_aabb(int(entry_idx)))  # type: ignore[return-value]

    def entry_info(self, pdb_id: str) -> Dict[str, Any]:
        return dict(self._eng.entry_info(pdb_id.lower()))

    def stats(self) -> Dict[str, Any]:
        d = dict(self._eng.stats())
        metrics_path = self.store_dir / "ingest_metrics.json"
        if metrics_path.is_file():
            try:
                d["ingest_metrics"] = json.loads(metrics_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return d

    def assembly_exception_stats(self) -> Dict[str, Any]:
        st = self.stats()
        im = st.get("ingest_metrics", {})
        return {
            "num_asm_exceptions": st.get("num_asm_exceptions", 0),
            "asm_verified_count": im.get("asm_verified_count", 0),
            "asm_exact_match_count": im.get("asm_exact_match_count", 0),
            "asm_exception_patch_count": im.get("asm_exception_patch_count", 0),
        }

    def set_ablation(self, cfg: Any) -> None:
        if isinstance(cfg, dict):
            c = AblationConfig()
            for k, v in cfg.items():
                if hasattr(c, k):
                    setattr(c, k, bool(v))
            self._eng.set_ablation(c)
        else:
            self._eng.set_ablation(cfg)

    def get_ablation(self) -> AblationConfig:
        return self._eng.ablation()

    def advise_cold_cache(self) -> None:
        self._eng.advise_cold_cache()

    # ------------------------------------------------------------------
    # Point & Partial-Range Retrieval (Q4a, Q4b, Q5, Lossless Audits)
    # ------------------------------------------------------------------
    def fetch_entry(
        self,
        pdb_id: str,
        backbone_only: bool = False,
        exact_f64: bool = True,
        restore_row_order: bool = True,
        include_anisotrop: bool = False,
        timers: Optional[PhaseTimers] = None,
    ) -> Dict[str, Any]:
        return dict(
            self._eng.fetch_entry(
                pdb_id.lower(),
                backbone_only=backbone_only,
                exact_f64=exact_f64,
                restore_row_order=restore_row_order,
                include_anisotrop=include_anisotrop,
                timers=timers,
            )
        )

    def fetch_backbone(self, pdb_id: str, timers: Optional[PhaseTimers] = None) -> Dict[str, Any]:
        return self.fetch_entry(pdb_id, backbone_only=True, exact_f64=True, restore_row_order=False, timers=timers)

    def fetch_batch_q4(
        self, pdb_ids: Sequence[str], backbone_only: bool = False, num_threads: int = 16
    ) -> Tuple[List[Tuple[Any, ...]], Dict[str, Any]]:
        rows, t = self._eng.fetch_batch_q4([p.lower() for p in pdb_ids], bool(backbone_only), int(num_threads))
        return list(rows), dict(t)

    def fetch_anisotrop(self, pdb_id: str, timers: Optional[PhaseTimers] = None) -> Dict[str, Any]:
        return dict(self._eng.fetch_anisotrop(pdb_id.lower(), timers=timers))

    def materialize_assembly(
        self,
        pdb_id: str,
        assembly_id: str = "1",
        backbone_only: bool = False,
        timers: Optional[PhaseTimers] = None,
    ) -> Dict[str, Any]:
        return dict(
            self._eng.materialize_assembly(
                pdb_id.lower(),
                assembly_id=str(assembly_id),
                backbone_only=backbone_only,
                timers=timers,
            )
        )

    def query_assembly_sphere(
        self,
        pdb_id: str,
        assembly_id: str,
        center: Sequence[float],
        radius: float,
        timers: Optional[PhaseTimers] = None,
    ) -> Dict[str, Any]:
        c = [float(center[0]), float(center[1]), float(center[2])]
        return dict(
            self._eng.query_assembly_sphere(
                pdb_id.lower(), str(assembly_id), c, float(radius), timers=timers
            )
        )

    # ------------------------------------------------------------------
    # Zero-Copy Arrow C Stream Interface -> DuckDB / PyArrow
    # ------------------------------------------------------------------
    def entries_arrow(self) -> Any:
        return self._eng.entries_arrow()

    def chains_arrow(self) -> Any:
        return self._eng.chains_arrow()

    def entities_arrow(self) -> Any:
        return self._eng.entities_arrow()

    def mod_residues_arrow(self) -> Any:
        return self._eng.mod_residues_arrow()

    def symmetry_ops_arrow(self) -> Any:
        return self._eng.symmetry_ops_arrow()

    def atoms_arrow(
        self,
        pdb_ids: Sequence[str],
        backbone_only: bool = False,
        restore_row_order: bool = True,
        asm_local_idx: int = -1,
    ) -> Any:
        return self._eng.atoms_arrow(
            [p.lower() for p in pdb_ids],
            backbone_only=backbone_only,
            restore_row_order=restore_row_order,
            asm_local_idx=asm_local_idx,
        )

    def anisotrop_arrow(self, pdb_ids: Sequence[str]) -> Any:
        return self._eng.anisotrop_arrow([p.lower() for p in pdb_ids])

    def register_duckdb(self, con: Any, prefix: str = "") -> None:
        import pyarrow as pa

        for tbl_name, fn in (
            ("entries", self.entries_arrow),
            ("chains", self.chains_arrow),
            ("entities", self.entities_arrow),
            ("mod_residues", self.mod_residues_arrow),
            ("symmetry_ops", self.symmetry_ops_arrow),
        ):
            tbl = pa.RecordBatchReader.from_stream(fn()).read_all()
            con.register(f"{prefix}{tbl_name}", tbl)

    # ------------------------------------------------------------------
    # Native C++20 Vectorized Queries (Q1 - Q11, ML1 - ML3)
    # ------------------------------------------------------------------
    def _to_indices(self, ids: Optional[Sequence[Any]] = None) -> List[int]:
        if ids is None:
            return list(range(self.num_entries))
        if len(ids) == 0:
            return []
        if isinstance(ids[0], int):
            return [int(x) for x in ids]
        out: List[int] = []
        for p in ids:
            idx = self._eng.lookup_entry_idx(str(p).lower())
            if idx >= 0:
                out.append(idx)
        return out

    def query_q1_eligibility(
        self, max_resolution: float = 3.5, max_release_date_days: int = 20088
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        rows, t = self._eng.query_q1_eligibility(float(max_resolution), int(max_release_date_days))
        return list(rows), dict(t)

    def query_q2_modality(self) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        res, t = self._eng.query_q2_modality()
        return dict(res), dict(t)

    def query_q3_seqres_gaps(
        self, verify_backbone: bool = False, num_threads: int = 1
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        rows, t = self._eng.query_q3_seqres_gaps(bool(verify_backbone), int(num_threads))
        return list(rows), dict(t)

    def query_q6_ligand_pockets(
        self,
        entry_indices: Optional[Sequence[Any]] = None,
        radius: float = 6.0,
        min_ligand_heavy: int = 5,
        num_threads: int = 16,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        rows, t = self._eng.query_q6_ligand_pockets(
            self._to_indices(entry_indices), float(radius), int(min_ligand_heavy), int(num_threads)
        )
        return list(rows), dict(t)

    def query_q7_typed_nci(
        self, entry_indices: Optional[Sequence[Any]] = None, num_threads: int = 16
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        rows, t = self._eng.query_q7_typed_nci(self._to_indices(entry_indices), int(num_threads))
        return list(rows), dict(t)

    def query_q8_sphere_crop(
        self,
        entry_idx: int,
        asm_local_idx: int = -1,
        cx: float = 0.0,
        cy: float = 0.0,
        cz: float = 0.0,
        radius: float = 25.0,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        res, t = self._eng.query_q8_sphere_crop(
            int(entry_idx), int(asm_local_idx), float(cx), float(cy), float(cz), float(radius)
        )
        return dict(res), dict(t)

    def query_q9_assembly_contacts(
        self,
        entry_indices: Optional[Sequence[Any]] = None,
        min_instances: int = 2,
        max_instances: int = 351,
        max_total_res: int = 10000,
        min_ca_contacts: int = 3,
        ca_cutoff: float = 8.0,
        heavy_cutoff: float = 5.0,
        num_threads: int = 16,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        rows, t = self._eng.query_q9_assembly_contacts(
            self._to_indices(entry_indices),
            int(min_instances),
            int(max_instances),
            int(max_total_res),
            int(min_ca_contacts),
            float(ca_cutoff),
            float(heavy_cutoff),
            int(num_threads),
        )
        return list(rows), dict(t)

    def query_q10_sym_ligand_pockets(
        self,
        entry_indices: Optional[Sequence[Any]] = None,
        radius: float = 6.0,
        min_ligand_heavy: int = 5,
        num_threads: int = 16,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        rows, t = self._eng.query_q10_sym_ligand_pockets(
            self._to_indices(entry_indices), float(radius), int(min_ligand_heavy), int(num_threads)
        )
        return list(rows), dict(t)

    def filter_entries_q11(
        self, max_resolution: float = 2.5, method: str = "X-RAY", modality: str = "ABAG"
    ) -> List[Tuple[int, str]]:
        return list(self._eng.filter_entries_q11(float(max_resolution), str(method), str(modality)))

    # ML1 / ML2 / ML3 Zero-Copy Tensor Packers
    def pack_ml1_backbone(
        self, entry_idx: int, asm_local_idx: int = 0, timers: Optional[PhaseTimers] = None
    ) -> Dict[str, Any]:
        return dict(self._eng.pack_ml1_backbone(int(entry_idx), int(asm_local_idx), timers=timers))

    def pack_ml2_interface_crop(
        self,
        entry_idx: int,
        asm_local_idx: int = 0,
        max_len: int = 512,
        iface_cutoff: float = 10.0,
        seed: int = 42,
        timers: Optional[PhaseTimers] = None,
    ) -> Dict[str, Any]:
        return dict(
            self._eng.pack_ml2_interface_crop(
                int(entry_idx), int(asm_local_idx), int(max_len), float(iface_cutoff), int(seed), timers=timers
            )
        )

    def pack_ml3_pocket(
        self,
        entry_idx: int,
        pocket_cutoff: float = 8.0,
        min_ligand_heavy: int = 5,
        timers: Optional[PhaseTimers] = None,
    ) -> Dict[str, Any]:
        return dict(
            self._eng.pack_ml3_pocket(int(entry_idx), float(pocket_cutoff), int(min_ligand_heavy), timers=timers)
        )
