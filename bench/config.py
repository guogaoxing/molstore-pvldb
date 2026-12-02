"""Central configuration, canonical biochemical constants, paths, and schema adapter for PDBBench.

100% aligned with `manifests/canonical_schema.json` and `manifests/buffer_ccds.json`.
"""
from __future__ import annotations

import json
import os
import socket
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, FrozenSet, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Cluster & Workspace Paths (zp-nc01 local NVMe /n1_ssd3; /n1_ssd2 READ-ONLY)
# ZERO writes to /n1_ssd1!
# ---------------------------------------------------------------------------
REMOTE_BASE = Path(os.environ.get("PDBBENCH_BASE", "/n1_ssd3/users/gaoxing.guo/pdb_pvldb"))
SOURCE_PDB_DIR = Path(os.environ.get("PDBBENCH_SOURCE_PDB", "/n1_ssd2/share/data/pdb/cif_all_260510"))
SOURCE_ASYM_DIR = SOURCE_PDB_DIR / "unfiltered_asym_mmcifs"
SOURCE_ASM_DIR = SOURCE_PDB_DIR / "unfiltered_assembly_mmcifs"

MANIFESTS_DIR = REMOTE_BASE / "manifests"
ENGINES_DIR = REMOTE_BASE / "engines"
PGDATA_DIR = REMOTE_BASE / "pgdata"
ENV_DIR = REMOTE_BASE / "env"
RESULTS_DIR = Path(os.environ.get("PDBBENCH_RESULTS_DIR", str(REMOTE_BASE / "bench_results")))

# Existing ProteinMPNN .pt dataset on /n1_ssd4 (strictly READ-ONLY)
LEGACY_PT_DIR = Path("/n1_ssd4/users/gaoxing.guo/proteinmpnn_full_260510/dataset_pt")

# Local Windows paths (used when syncing/analyzing locally)
LOCAL_BASE = Path(r"c:\Users\guo\Desktop\Geminicoding\molstore_pvldb")
LOCAL_MANIFESTS_DIR = LOCAL_BASE / "manifests"
LOCAL_BENCH_DIR = LOCAL_BASE / "bench"
LOCAL_RESULTS_DIR = LOCAL_BASE / "results"

# ---------------------------------------------------------------------------
# Engine Registry (10 Fairly-Tuned Baselines + MolStore + 5-Step Waterfall)
# ---------------------------------------------------------------------------
ALL_ENGINES: Tuple[str, ...] = (
    "raw_mmcif",
    "zstd_sharded",
    "bcif",
    "parquet_naive",
    "parquet_expert",
    "vortex",
    "lance",
    "clickhouse",
    "postgis",
    "zarr_v3",
    "molstore",
)

ML_ENGINES: Tuple[str, ...] = (
    "pt_files",
    "webdataset",
    "parquet_expert",
    "vortex",
    "lance",
    "zarr_v3",
    "molstore",
)

# 5-Step Incremental Waterfall Ablation configurations
WATERFALL_STEPS: Tuple[Tuple[str, str, Dict[str, object]], ...] = (
    ("step0_parquet_naive", "parquet_naive", {"virtual_sym": False}),
    ("step1_plus_virtual_sym", "parquet_expert", {"virtual_sym": True, "use_morton": False}),
    (
        "step2_plus_stardelta_tiering",
        "molstore",
        {
            "variant": "no_twotier",
            "virtual_sym": True,
            "stardelta_tiering": True,
            "two_tier_skew": False,
            "morton_aabb_pushdown": False,
            "tk_inv_orbit_pushdown": False,
        },
    ),
    (
        "step3_plus_twotier_skew",
        "molstore",
        {
            "variant": "no_morton",
            "virtual_sym": True,
            "stardelta_tiering": True,
            "two_tier_skew": True,
            "morton_aabb_pushdown": False,
            "tk_inv_orbit_pushdown": False,
        },
    ),
    (
        "step4_full_molstore",
        "molstore",
        {
            "virtual_sym": True,
            "stardelta_tiering": True,
            "two_tier_skew": True,
            "morton_aabb_pushdown": True,
            "tk_inv_orbit_pushdown": True,
        },
    ),
)

ALL_QUERIES: Tuple[str, ...] = (
    "Q1", "Q2", "Q3", "Q4a", "Q4b", "Q5", "Q6", "Q7", "Q8", "Q9", "Q10", "Q11",
)
ALL_ML_WORKLOADS: Tuple[str, ...] = ("ML1", "ML2", "ML3")

VALID_SLICES: Tuple[str, ...] = ("1pct", "5pct", "10pct", "25pct", "50pct", "100pct")


# ---------------------------------------------------------------------------
# Canonical Schema (100% matched to manifests/canonical_schema.json v1.0.0)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SchemaSpec:
    """Canonical table and column names from manifests/canonical_schema.json."""
    # Tables
    t_entries: str = "entries"
    t_entities: str = "entities"
    t_chains: str = "chains"
    t_mod_residues: str = "mod_residues"
    t_symmetry_ops: str = "symmetry_ops"
    t_atoms: str = "atoms"
    t_asm_atoms: str = "assembly_atoms"
    t_anisotrop: str = "anisotrop"

    # entries columns
    c_entry_id: str = "entry_id"
    c_pdb_id: str = "pdb_id"
    c_method: str = "method"
    c_raw_method: str = "raw_method"
    c_resolution: str = "resolution"
    c_release_date: str = "release_date"
    c_release_year: str = "release_year"
    c_deposition_date: str = "deposition_date"
    c_modality: str = "modality"
    c_modality_mask: str = "modality_mask"
    c_n_atoms: str = "n_atoms"
    c_n_models: str = "n_models"
    c_n_assemblies: str = "n_assemblies"

    # atoms / assembly_atoms columns (exact 21 standard mmCIF + atom_role + morton3d)
    c_atom_id: str = "atom_id"
    c_group_pdb: str = "group_PDB"
    c_type_symbol: str = "type_symbol"
    c_label_atom_id: str = "label_atom_id"
    c_label_alt_id: str = "label_alt_id"
    c_label_comp_id: str = "label_comp_id"
    c_label_asym_id: str = "label_asym_id"
    c_label_entity_id: str = "label_entity_id"
    c_label_seq_id: str = "label_seq_id"
    c_ins_code: str = "pdbx_PDB_ins_code"
    c_x: str = "Cartn_x"
    c_y: str = "Cartn_y"
    c_z: str = "Cartn_z"
    c_occupancy: str = "occupancy"
    c_b_factor: str = "B_iso_or_equiv"
    c_formal_charge: str = "pdbx_formal_charge"
    c_auth_seq_id: str = "auth_seq_id"
    c_auth_comp_id: str = "auth_comp_id"
    c_auth_asym_id: str = "auth_asym_id"
    c_auth_atom_id: str = "auth_atom_id"
    c_model_num: str = "pdbx_PDB_model_num"
    c_atom_role: str = "atom_role"
    c_morton3d: str = "morton3d"

    # symmetry_ops columns
    c_assembly_id: str = "assembly_id"
    c_assembly_idx: str = "assembly_idx"
    c_instance_idx: str = "instance_idx"
    c_oper_id: str = "oper_id"
    c_is_identity: str = "is_identity"


SCHEMA = SchemaSpec()

# ---------------------------------------------------------------------------
# Canonical Biochemical Constants
# ---------------------------------------------------------------------------
STANDARD_AA20: FrozenSet[str] = frozenset({
    "ALA", "ARG", "ASN", "ASP", "CYS",
    "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO",
    "SER", "THR", "TRP", "TYR", "VAL",
})

BACKBONE_ATOMS: FrozenSet[str] = frozenset({"N", "CA", "C", "O"})
DNA_RESNAMES: FrozenSet[str] = frozenset({"DA", "DC", "DG", "DT", "DI", "DU"})
RNA_RESNAMES: FrozenSet[str] = frozenset({"A", "C", "G", "U", "I"})
NUCLEIC_RESNAMES: FrozenSet[str] = DNA_RESNAMES | RNA_RESNAMES

# Exact 120-CCD exclusion list from manifests/buffer_ccds.json (fallback embedded verbatim)
_DEFAULT_BUFFER_CCDS: Tuple[str, ...] = (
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
)


def load_buffer_ccds(manifests_dir: Optional[Path] = None) -> FrozenSet[str]:
    """Load exact 120-CCD exclusion list from manifests/buffer_ccds.json."""
    candidates = []
    if manifests_dir is not None:
        candidates.append(Path(manifests_dir) / "buffer_ccds.json")
    candidates.extend([
        MANIFESTS_DIR / "buffer_ccds.json",
        LOCAL_MANIFESTS_DIR / "buffer_ccds.json",
    ])
    for p in candidates:
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            return frozenset(str(x).strip().upper() for x in data["buffer_ccds"])
    return frozenset(_DEFAULT_BUFFER_CCDS)


BUFFER_CCDS: FrozenSet[str] = load_buffer_ccds()

# Exact Q7 Chemically Typed NCI definitions
NCI_SALT_BRIDGE_CUTOFF: float = 4.0   # <= 4.0 A
NCI_HBOND_CUTOFF: float = 3.5         # <= 3.5 A
NCI_PI_PI_CUTOFF: float = 5.5         # <= 5.5 A (aromatic ring centroid-centroid)
NCI_DISULFIDE_CUTOFF: float = 2.40    # <= 2.40 A (CYS SG - CYS SG)

POS_SALT_ATOMS: Dict[str, FrozenSet[str]] = {
    "ARG": frozenset({"NE", "NH1", "NH2"}),
    "LYS": frozenset({"NZ"}),
    "HIS": frozenset({"ND1", "NE2"}),
}
NEG_SALT_ATOMS: Dict[str, FrozenSet[str]] = {
    "ASP": frozenset({"OD1", "OD2"}),
    "GLU": frozenset({"OE1", "OE2"}),
}
AROMATIC_RING_ATOMS: Dict[str, Tuple[FrozenSet[str], ...]] = {
    "PHE": (frozenset({"CG", "CD1", "CD2", "CE1", "CE2", "CZ"}),),
    "TYR": (frozenset({"CG", "CD1", "CD2", "CE1", "CE2", "CZ"}),),
    "HIS": (frozenset({"CG", "ND1", "CD2", "CE1", "NE2"}),),
    "TRP": (
        frozenset({"CG", "CD1", "NE1", "CE2", "CD2"}),
        frozenset({"CD2", "CE2", "CE3", "CZ2", "CZ3", "CH2"}),
    ),
}
HBOND_DONOR_ATOMS: Dict[str, FrozenSet[str]] = {
    "ARG": frozenset({"NE", "NH1", "NH2"}),
    "ASN": frozenset({"ND2"}),
    "GLN": frozenset({"NE2"}),
    "HIS": frozenset({"ND1", "NE2"}),
    "LYS": frozenset({"NZ"}),
    "SER": frozenset({"OG"}),
    "THR": frozenset({"OG1"}),
    "TRP": frozenset({"NE1"}),
    "TYR": frozenset({"OH"}),
}
HBOND_ACCEPTOR_ATOMS: Dict[str, FrozenSet[str]] = {
    "ASN": frozenset({"OD1"}),
    "ASP": frozenset({"OD1", "OD2"}),
    "GLN": frozenset({"OE1"}),
    "GLU": frozenset({"OE1", "OE2"}),
    "HIS": frozenset({"ND1", "NE2"}),
    "SER": frozenset({"OG"}),
    "THR": frozenset({"OG1"}),
    "TYR": frozenset({"OH"}),
}
BACKBONE_HBOND_DONORS: FrozenSet[str] = frozenset({"N"})
BACKBONE_HBOND_ACCEPTORS: FrozenSet[str] = frozenset({"O", "OXT"})

# Query constants (aligned with canonical_schema.json)
Q1_ALLOWED_METHODS: FrozenSet[str] = frozenset({"X-RAY", "EM"})
Q1_MAX_RESOLUTION: float = 3.5
Q1_MAX_RELEASE_DATE: str = "2024-12-31"

Q6_POCKET_RADIUS: float = 6.0
Q6_MIN_LIGAND_HEAVY_ATOMS: int = 5

Q8_SPHERE_RADIUS: float = 25.0

Q9_MIN_INSTANCES: int = 2
Q9_MAX_INSTANCES_EXCL: int = 352
Q9_MAX_TOTAL_RES: int = 10000
Q9_CA_CUTOFF: float = 8.0
Q9_MIN_CA_PAIRS: int = 3
Q9_HEAVY_CUTOFF: float = 5.0

Q10_POCKET_RADIUS: float = 6.0

Q11_MAX_RESOLUTION: float = 2.5
Q11_METHOD: str = "X-RAY"
Q11_MODALITY: str = "ABAG"
Q11_TOP_K: int = 50
Q11_IFACE_CUTOFF: float = 8.0

ML2_MAX_LEN: int = 512
ML2_IFACE_CUTOFF: float = 10.0
ML3_POCKET_CUTOFF: float = 8.0


def normalize_method(raw_method: str) -> str:
    """Normalize _exptl.method identically to canonical_schema.json."""
    u = (raw_method or "").upper()
    if "X-RAY" in u:
        return "X-RAY"
    if "ELECTRON MICROSCOPY" in u:
        return "EM"
    if "NMR" in u:
        return "NMR"
    if "ELECTRON CRYSTALLOGRAPHY" in u:
        return "ELECTRON_CRYST"
    if "NEUTRON" in u:
        return "NEUTRON"
    return "OTHER"


def detect_storage_tier(target_path: Path = REMOTE_BASE) -> Tuple[str, str]:
    """Return (storage_tier, storage_detail) where storage_tier is 'local_nvme' or 'nfs_v42'."""
    hostname = socket.gethostname()
    try:
        with open("/proc/mounts", "r", encoding="utf-8") as fh:
            best_mount = ""
            best_fstype = "unknown"
            target_str = str(target_path.resolve())
            for line in fh:
                parts = line.split()
                if len(parts) >= 3:
                    mnt, fstype = parts[1], parts[2]
                    if target_str.startswith(mnt) and len(mnt) > len(best_mount):
                        best_mount = mnt
                        best_fstype = fstype
            if best_fstype.startswith("nfs"):
                return "nfs_v42", f"nfs_v42_from_{hostname}"
            return "local_nvme", f"local_nvme_on_{hostname}"
    except OSError:
        return "local_nvme", f"unknown_on_{hostname}"
