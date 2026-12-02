#!/usr/bin/env python3
"""Shared independent ground-truth parsers, bit-exact comparators, canonical hashers,
and pluggable engine adapters for the PVLDB MolStore + PDBBench verification suite.

Owned strictly by @arch-critic under molstore_pvldb/tests/.
Never depends on MolStore or baseline build code for ground truth — reads raw mmCIF
files directly via official `gemmi.cif`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Standard Remote Paths (zp-nc01) & Domain Constants
# ---------------------------------------------------------------------------
DEFAULT_PDB_ROOT = Path("/n1_ssd2/share/data/pdb/cif_all_260510")
DEFAULT_ASYM_DIR = DEFAULT_PDB_ROOT / "unfiltered_asym_mmcifs"
DEFAULT_ASMB_DIR = DEFAULT_PDB_ROOT / "unfiltered_assembly_mmcifs"
DEFAULT_WORK_ROOT = Path("/n1_ssd3/users/gaoxing.guo/pdb_pvldb")

# Standard 21 _atom_site columns present in 100% of asym mmCIFs
STANDARD_ATOM_SITE_COLS: Tuple[str, ...] = (
    "group_PDB",
    "id",
    "type_symbol",
    "label_atom_id",
    "label_alt_id",
    "label_comp_id",
    "label_asym_id",
    "label_entity_id",
    "label_seq_id",
    "pdbx_PDB_ins_code",
    "Cartn_x",
    "Cartn_y",
    "Cartn_z",
    "occupancy",
    "B_iso_or_equiv",
    "pdbx_formal_charge",
    "auth_seq_id",
    "auth_comp_id",
    "auth_asym_id",
    "auth_atom_id",
    "pdbx_PDB_model_num",
)

ANISOTROP_COLS: Tuple[str, ...] = (
    "id",
    "U[1][1]",
    "U[2][2]",
    "U[3][3]",
    "U[1][2]",
    "U[1][3]",
    "U[2][3]",
)

# Fallback buffer/solvent/ion CCD exclusion list — ALWAYS prefer loading
# `molstore_pvldb/manifests/buffer_ccds.json` at runtime via load_canonical_buffer_ccds()!
_DEFAULT_BUFFER_CCDS_FALLBACK: Set[str] = {
    "HOH", "DOD", "WAT", "SO4", "PO4", "SUL", "PI", "POP", "PYR", "NO3",
    "CO3", "HCO", "BCT", "BO3", "CLO", "PER", "SCN", "AZI", "CN", "CYN",
    "GOL", "EDO", "PEG", "PGE", "1PE", "2PE", "P6G", "PG4", "PG0", "1PG",
    "P33", "P4G", "PE4", "PE5", "PE8", "PEU", "7PE", "MPD", "MRD", "DMS",
    "DMSO", "EOH", "MOH", "IPA", "FMT", "ACT", "ACY", "ACE", "NH2", "NH4",
    "CIT", "FLC", "TAR", "TLA", "MLA", "SIN", "SUC", "GLC", "BGC", "GAL",
    "MAN", "FUC", "NAG", "NDG", "TRS", "EPE", "MES", "MOPS", "MPO", "BES",
    "BIS", "BTB", "CAC", "CAPS", "CHES", "HEPES", "IMD", "TAPS", "TES", "TRIS",
    "URE", "GAI", "GDM", "NA", "K", "LI", "RB", "CS", "MG", "CA",
    "SR", "BA", "ZN", "FE", "FE2", "MN", "MN3", "CU", "CU1", "NI",
    "CO", "3CO", "CD", "HG", "PB", "PT", "AU", "AG", "AL", "GA",
    "CL", "BR", "IOD", "F", "BOG", "LMT", "LDA", "SDS", "C8E", "OLC",
}


def load_canonical_buffer_ccds(manifest_json: Optional[Path] = None) -> Set[str]:
    """Load the exact canonical 120-CCD exclusion list from manifests/buffer_ccds.json."""
    candidates = []
    if manifest_json is not None:
        candidates.append(manifest_json)
    candidates.append(Path(__file__).resolve().parent.parent / "manifests" / "buffer_ccds.json")
    candidates.append(DEFAULT_WORK_ROOT / "manifests" / "buffer_ccds.json")
    for p in candidates:
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            if "buffer_ccds" in data:
                return set(data["buffer_ccds"])
    return set(_DEFAULT_BUFFER_CCDS_FALLBACK)


HARD_BUFFER_SOLVENT_ION_CCDS: Set[str] = load_canonical_buffer_ccds()

STANDARD_AA20: Set[str] = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
}

NUCLEIC_COMPS: Set[str] = {
    "A", "C", "G", "U", "I", "DA", "DC", "DG", "DT", "DI",
}

BACKBONE_4_ATOMS: Set[str] = {"N", "CA", "C", "O"}

# Hardware ceilings for Samsung PM9A3 PCIe Gen4 x4 (MZQL23T8HCLS-00B7C) on zp-nc01
PM9A3_MAX_SEQ_READ_GBPS = 7.2  # physical PCIe Gen4 x4 limit (~6.8-7.0 GB/s)


# ---------------------------------------------------------------------------
# Bit-Exact Float64 ULP & Decimal Precision Utilities
# ---------------------------------------------------------------------------
def float64_to_ordered_int64(arr: np.ndarray) -> np.ndarray:
    """Map IEEE-754 float64 values to monotonic signed int64 so subtraction gives ULP distance.
    Normalizes -0.0 to +0.0 so -0.0 and +0.0 have 0 ULP distance.
    """
    a = np.asarray(arr, dtype=np.float64)
    a = np.where(a == 0.0, 0.0, a)
    bits = a.view(np.int64)
    # Two's-complement conversion from sign-magnitude IEEE-754
    ordered = np.where(bits < 0, np.int64(-0x8000000000000000) - bits, bits)
    return ordered


def float64_ulp_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute elementwise ULP distance between two float64 arrays.
    NaN == NaN yields 0 ULP; NaN vs finite yields int64 max sentinel (2**62).
    """
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    if a64.shape != b64.shape:
        raise ValueError(f"Shape mismatch: {a64.shape} vs {b64.shape}")
    both_nan = np.isnan(a64) & np.isnan(b64)
    one_nan = np.isnan(a64) ^ np.isnan(b64)
    oa = float64_to_ordered_int64(np.where(both_nan | one_nan, 0.0, a64))
    ob = float64_to_ordered_int64(np.where(both_nan | one_nan, 0.0, b64))
    # Compute unsigned diff safely using uint64 to avoid int64 overflow across +-inf
    ua = oa.astype(np.uint64) + np.uint64(1 << 63)
    ub = ob.astype(np.uint64) + np.uint64(1 << 63)
    diff = np.where(ua >= ub, ua - ub, ub - ua)
    out = np.minimum(diff, np.uint64((1 << 62) - 1)).astype(np.int64)
    out = np.where(both_nan, np.int64(0), out)
    out = np.where(one_nan, np.int64(1 << 62), out)
    return out


def count_decimal_places(raw_token: str) -> int:
    """Return exact decimal digit count in an mmCIF numeric token (ignoring trailing zeros only?
    No: counts exact fractional digits present in raw text, e.g., '12.34500' -> 5, '1.2e-5' -> 6).
    """
    s = raw_token.strip()
    if not s or s in (".", "?"):
        return 0
    if "e" in s or "E" in s:
        try:
            mant, exp_s = re.split(r"[eE]", s, maxsplit=1)
            exp = int(exp_s)
            frac = len(mant.split(".", 1)[1]) if "." in mant else 0
            return max(0, frac - exp)
        except Exception:
            return 6
    if "." not in s:
        return 0
    return len(s.split(".", 1)[1])


def clean_cif_null(val: Optional[str]) -> Optional[str]:
    """Normalize mmCIF missing/inapplicable tokens ('.', '?') to None."""
    if val is None:
        return None
    s = val.strip()
    if not s or s in (".", "?"):
        return None
    return s


# ---------------------------------------------------------------------------
# Independent Raw mmCIF Ground-Truth Extractor (gemmi.cif only)
# ---------------------------------------------------------------------------
@dataclass
class AtomSiteGroundTruth:
    pdb_id: str
    cif_path: str
    n_atoms: int
    # Exact float64 arrays
    cartn_x: np.ndarray
    cartn_y: np.ndarray
    cartn_z: np.ndarray
    occupancy: np.ndarray
    b_iso: np.ndarray
    # Exact integer/string columns (null normalized to "")
    atom_id_num: np.ndarray  # int64 _atom_site.id
    model_num: np.ndarray    # int32 _atom_site.pdbx_PDB_model_num
    label_seq_id: np.ndarray  # int32 (-1 for null/HETATM)
    auth_seq_id: np.ndarray   # int32
    cols_str: Dict[str, List[str]]
    # Precision & modality diagnostics
    max_coord_decimals: int
    max_bfac_decimals: int
    has_high_precision_coords: bool
    has_high_precision_bfac: bool
    n_models: int
    has_hetatm: bool
    has_nucleic: bool
    has_anisotrop: bool
    anisotrop_ids: np.ndarray
    anisotrop_u: np.ndarray  # shape (N_aniso, 6), float64


def cif_path_for_pdb(pdb_id: str, asym_dir: Path = DEFAULT_ASYM_DIR) -> Path:
    pid = pdb_id.lower()
    return asym_dir / pid[1:3] / f"{pid}.cif"


def assembly_cif_paths_for_pdb(pdb_id: str, asmb_dir: Path = DEFAULT_ASMB_DIR) -> List[Tuple[str, Path]]:
    pid = pdb_id.lower()
    bucket = asmb_dir / pid[1:3]
    if not bucket.is_dir():
        return []
    prefix = f"{pid}-assembly"
    out: List[Tuple[str, Path]] = []
    for p in sorted(bucket.iterdir()):
        name = p.name
        if name.startswith(prefix) and name.endswith(".cif"):
            aid = name[len(prefix):-4]
            out.append((aid, p))
    return out


def extract_ground_truth_asym(cif_path: Path, include_anisotrop: bool = True) -> AtomSiteGroundTruth:
    """Parse raw mmCIF directly using official gemmi.cif without going through any DB engine."""
    import gemmi

    doc = gemmi.cif.read_file(str(cif_path))
    block = doc.sole_block()
    pdb_id = cif_path.stem.lower()
    if "-assembly" in pdb_id:
        pdb_id = pdb_id.split("-assembly", 1)[0]

    def _col_raw(tag: str) -> List[str]:
        col = block.find_values(tag)
        if not col:
            return []
        return [gemmi.cif.as_string(v) for v in col]

    raw_x = _col_raw("_atom_site.Cartn_x")
    n = len(raw_x)
    raw_y = _col_raw("_atom_site.Cartn_y")
    raw_z = _col_raw("_atom_site.Cartn_z")
    raw_occ = _col_raw("_atom_site.occupancy")
    raw_b = _col_raw("_atom_site.B_iso_or_equiv")

    max_cdec = 0
    for seq in (raw_x, raw_y, raw_z):
        for tok in seq:
            d = count_decimal_places(tok)
            if d > max_cdec:
                max_cdec = d

    max_bdec = 0
    for tok in raw_b:
        d = count_decimal_places(tok)
        if d > max_bdec:
            max_bdec = d

    def _to_f64(raw: List[str]) -> np.ndarray:
        if not raw:
            return np.full(n, np.nan, dtype=np.float64)
        out = np.empty(n, dtype=np.float64)
        for i, v in enumerate(raw):
            s = v.strip()
            if not s or s in (".", "?"):
                out[i] = np.nan
            else:
                out[i] = float(s)
        return out

    def _to_i32(raw: List[str], default: int = -1) -> np.ndarray:
        if not raw:
            return np.full(n, default, dtype=np.int32)
        out = np.empty(n, dtype=np.int32)
        for i, v in enumerate(raw):
            s = v.strip()
            if not s or s in (".", "?"):
                out[i] = default
            else:
                try:
                    out[i] = int(s)
                except ValueError:
                    out[i] = default
        return out

    def _to_i64(raw: List[str], default: int = -1) -> np.ndarray:
        if not raw:
            return np.full(n, default, dtype=np.int64)
        m = len(raw)
        out = np.empty(m, dtype=np.int64)
        for i, v in enumerate(raw):
            s = v.strip()
            if not s or s in (".", "?"):
                out[i] = default
            else:
                try:
                    out[i] = int(s)
                except ValueError:
                    out[i] = default
        return out

    cartn_x = _to_f64(raw_x)
    cartn_y = _to_f64(raw_y)
    cartn_z = _to_f64(raw_z)
    occupancy = _to_f64(raw_occ)
    b_iso = _to_f64(raw_b)

    atom_id_num = _to_i64(_col_raw("_atom_site.id"), default=-1)
    model_num = _to_i32(_col_raw("_atom_site.pdbx_PDB_model_num"), default=1)
    label_seq_id = _to_i32(_col_raw("_atom_site.label_seq_id"), default=-1)
    auth_seq_id = _to_i32(_col_raw("_atom_site.auth_seq_id"), default=-1)

    str_tags = (
        "group_PDB",
        "type_symbol",
        "label_atom_id",
        "label_alt_id",
        "label_comp_id",
        "label_asym_id",
        "label_entity_id",
        "pdbx_PDB_ins_code",
        "pdbx_formal_charge",
        "auth_comp_id",
        "auth_asym_id",
        "auth_atom_id",
    )
    cols_str: Dict[str, List[str]] = {}
    for st in str_tags:
        vals = _col_raw(f"_atom_site.{st}")
        if not vals:
            cols_str[st] = [""] * n
        else:
            cols_str[st] = [("" if (v.strip() in ("", ".", "?")) else v.strip()) for v in vals]

    # Standard mmCIF fallback when optional auth_* columns are omitted (e.g., IHM entry 9a8v)
    for auth_col, label_col in (
        ("auth_atom_id", "label_atom_id"),
        ("auth_comp_id", "label_comp_id"),
        ("auth_asym_id", "label_asym_id"),
    ):
        if all(x == "" for x in cols_str[auth_col]) and any(x != "" for x in cols_str[label_col]):
            cols_str[auth_col] = list(cols_str[label_col])

    n_models = int(len(set(model_num.tolist()))) if n > 0 else 0
    has_hetatm = any(g == "HETATM" for g in cols_str["group_PDB"])
    has_nucleic = any(c in NUCLEIC_COMPS for c in cols_str["label_comp_id"])

    aniso_ids = np.empty(0, dtype=np.int64)
    aniso_u = np.empty((0, 6), dtype=np.float64)
    if include_anisotrop:
        aid_raw = _col_raw("_atom_site_anisotrop.id")
        if aid_raw:
            m = len(aid_raw)
            aniso_ids = _to_i64(aid_raw, default=-1)
            aniso_u = np.empty((m, 6), dtype=np.float64)
            u_tags = ("U[1][1]", "U[2][2]", "U[3][3]", "U[1][2]", "U[1][3]", "U[2][3]")
            for j, ut in enumerate(u_tags):
                ur = _col_raw(f"_atom_site_anisotrop.{ut}")
                if len(ur) == m:
                    for i, v in enumerate(ur):
                        s = v.strip()
                        aniso_u[i, j] = np.nan if (not s or s in (".", "?")) else float(s)
                else:
                    aniso_u[:, j] = np.nan

    return AtomSiteGroundTruth(
        pdb_id=pdb_id,
        cif_path=str(cif_path),
        n_atoms=n,
        cartn_x=cartn_x,
        cartn_y=cartn_y,
        cartn_z=cartn_z,
        occupancy=occupancy,
        b_iso=b_iso,
        atom_id_num=atom_id_num,
        model_num=model_num,
        label_seq_id=label_seq_id,
        auth_seq_id=auth_seq_id,
        cols_str=cols_str,
        max_coord_decimals=max_cdec,
        max_bfac_decimals=max_bdec,
        has_high_precision_coords=(max_cdec > 3),
        has_high_precision_bfac=(max_bdec > 2),
        n_models=n_models,
        has_hetatm=has_hetatm,
        has_nucleic=has_nucleic,
        has_anisotrop=(len(aniso_ids) > 0),
        anisotrop_ids=aniso_ids,
        anisotrop_u=aniso_u,
    )


# ---------------------------------------------------------------------------
# Canonical Cross-Engine Query Result Hasher (aligned with bench/parity.py)
# ---------------------------------------------------------------------------
def _normalize_cell(val: Any, float_digits: int = 4) -> str:
    if val is None:
        return "NULL"
    if isinstance(val, (bool, np.bool_)):
        return "1" if bool(val) else "0"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        if math.isnan(fv):
            return "NaN"
        if math.isinf(fv):
            return "Inf" if fv > 0 else "-Inf"
        rv = round(fv, float_digits)
        if rv == 0.0:
            rv = 0.0
        return f"{rv:.{float_digits}f}"
    if isinstance(val, (bytes, bytearray)):
        return val.decode("utf-8", errors="replace").strip()
    return str(val).strip()


def canonical_result_hash(
    rows: Iterable[Sequence[Any]],
    float_digits: int = 4,
) -> Tuple[int, str]:
    """Compute an order-independent canonical SHA-256 digest over query result rows."""
    encoded_rows: List[str] = []
    for r in rows:
        encoded_rows.append("\t".join(_normalize_cell(c, float_digits=float_digits) for c in r))
    encoded_rows.sort()
    h = hashlib.sha256()
    for line in encoded_rows:
        h.update(line.encode("utf-8"))
        h.update(b"\n")
    return len(encoded_rows), h.hexdigest()


# ---------------------------------------------------------------------------
# Pluggable MolStore Adapter (auto-adapts to molstore-core Python/Arrow API)
# ---------------------------------------------------------------------------
class MolStoreReaderAdapter:
    """Thin read-only adapter over molstore-core's Python bindings / Arrow C stream.

    Supports multiple possible entrypoints so tests immediately bind once
    molstore-core publishes its exact module API (`molstore`, `pymolstore`, or `_molstore`).
    """

    def __init__(self, store_dir: Path, module_path: Optional[Path] = None):
        import importlib
        import sys

        self.store_dir = Path(store_dir)
        if module_path and str(module_path) not in sys.path:
            sys.path.insert(0, str(module_path))

        mod = None
        last_err = None
        for mod_name in ("_molstore_cpp", "molstore", "pymolstore", "_molstore"):
            try:
                mod = importlib.import_module(mod_name)
                break
            except ImportError as exc:
                last_err = exc
        if mod is None:
            raise ImportError(
                f"Could not import MolStore Python binding (tried _molstore_cpp/molstore/pymolstore/_molstore): {last_err}"
            )
        self.mod = mod
        if hasattr(mod, "MolStoreEngine"):
            self.db = mod.MolStoreEngine()
            self.db.open(str(self.store_dir))
        elif hasattr(mod, "MolStore"):
            self.db = mod.MolStore(str(self.store_dir))
        elif hasattr(mod, "open"):
            self.db = mod.open(str(self.store_dir))
        elif hasattr(mod, "Store"):
            self.db = mod.Store(str(self.store_dir))
        else:
            raise AttributeError(f"MolStore module {mod} exposes no MolStoreEngine/MolStore/Store/open entrypoint")

    def _to_column_dict(self, obj: Any) -> Dict[str, Any]:
        if isinstance(obj, dict):
            return obj
        # PyArrow Table / RecordBatch / __arrow_c_stream__
        if hasattr(obj, "to_pydict"):
            return obj.to_pydict()
        if hasattr(obj, "__arrow_c_stream__"):
            import pyarrow as pa
            reader = pa.RecordBatchReader.from_stream(obj)
            return reader.read_all().to_pydict()
        if hasattr(obj, "read_all"):
            return obj.read_all().to_pydict()
        raise TypeError(f"Unsupported MolStore return type: {type(obj)}")

    def fetch_atoms(self, pdb_id: str, include_anisotrop: bool = False) -> Dict[str, Any]:
        """Fetch full lossless _atom_site (and optionally _atom_site_anisotrop) for pdb_id."""
        pid = pdb_id.lower()
        for meth in ("fetch_entry", "get_entry", "get_atoms", "read_entry", "scan_entry"):
            fn = getattr(self.db, meth, None)
            if fn is not None:
                try:
                    return self._to_column_dict(fn(pid, include_anisotrop=include_anisotrop))
                except TypeError:
                    return self._to_column_dict(fn(pid))
        raise AttributeError("MolStore handle missing fetch_entry/get_entry/get_atoms/read_entry method")

    def fetch_anisotrop(self, pdb_id: str) -> Dict[str, Any]:
        pid = pdb_id.lower()
        for meth in ("fetch_anisotrop", "get_anisotrop", "read_anisotrop"):
            fn = getattr(self.db, meth, None)
            if fn is not None:
                return self._to_column_dict(fn(pid))
        data = self.fetch_atoms(pid, include_anisotrop=True)
        if "anisotrop" in data:
            return self._to_column_dict(data["anisotrop"])
        return {}

    def fetch_virtual_assembly(self, pdb_id: str, assembly_id: str = "1") -> Dict[str, Any]:
        pid = pdb_id.lower()
        for meth in ("materialize_assembly", "get_assembly", "fetch_assembly", "virtual_assembly"):
            fn = getattr(self.db, meth, None)
            if fn is not None:
                return self._to_column_dict(fn(pid, str(assembly_id)))
        raise AttributeError("MolStore handle missing materialize_assembly/get_assembly/fetch_assembly method")

    def query_assembly_sphere(
        self,
        pdb_id: str,
        assembly_id: str,
        center: Sequence[float],
        radius: float,
        include_identity: bool = False,
    ) -> Dict[str, Any]:
        """Invoke MolStore's SE(3) T_k^{-1} pushed-down spherical query over a virtual assembly."""
        pid = pdb_id.lower()
        cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
        for meth in ("query_assembly_sphere", "assembly_ball_query", "sphere_query_assembly"):
            fn = getattr(self.db, meth, None)
            if fn is not None:
                if include_identity:
                    try:
                        return self._to_column_dict(
                            fn(pid, str(assembly_id), (cx, cy, cz), float(radius), include_identity=True)
                        )
                    except TypeError:
                        pass
                return self._to_column_dict(fn(pid, str(assembly_id), (cx, cy, cz), float(radius)))
        raise AttributeError("MolStore handle missing query_assembly_sphere method")

    def assembly_exception_stats(self) -> Dict[str, Any]:
        for meth in ("assembly_exception_stats", "get_exception_stats", "stats"):
            fn = getattr(self.db, meth, None)
            if fn is not None:
                res = fn()
                if isinstance(res, dict):
                    return res
        return {}


# ---------------------------------------------------------------------------
# Process & NVMe Physical I/O Inspection Helpers (Linux /proc & /sys)
# ---------------------------------------------------------------------------
def read_proc_self_io() -> Dict[str, int]:
    """Read /proc/self/io counters on Linux; returns empty dict on non-Linux."""
    p = Path("/proc/self/io")
    if not p.is_file():
        return {}
    out: Dict[str, int] = {}
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            try:
                out[k.strip()] = int(v.strip())
            except ValueError:
                pass
    return out


def read_nvme_block_read_bytes(device_name: str = "nvme2n1") -> Optional[int]:
    """Read cumulative physical sector read bytes from /sys/block/<dev>/stat (field 2 * 512)."""
    p = Path(f"/sys/block/{device_name}/stat")
    if not p.is_file():
        return None
    parts = p.read_text(encoding="utf-8").split()
    if len(parts) < 3:
        return None
    # Field 2 (0-based) is sectors read (512 bytes per sector in Linux kernel)
    return int(parts[2]) * 512


def write_audit_report(out_json: Path, report: Dict[str, Any]) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, sort_keys=False)
