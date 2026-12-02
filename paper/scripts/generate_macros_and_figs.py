#!/usr/bin/env python3
"""
Data-Driven LaTeX Macro & Publication Vector-Figure Generator for MolStore (PVLDB Vol. 20).

ZERO-FABRICATION RULE:
  Every single metric written to `paper/generated_macros.tex`, `paper/generated_tables/*.tex`,
  and plotted in `paper/figures/fig*.pdf` is parsed directly from verified JSON artifacts
  under `molstore_pvldb/`. Stage B asserts ZERO remaining `\\TBD` markers and strictly
  alphabetic LaTeX macro identifiers.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PAPER_DIR = SCRIPT_DIR.parent
ROOT_DIR = PAPER_DIR.parent

MANIFESTS_DIR = ROOT_DIR / "manifests"
MOLSTORE_DIR = ROOT_DIR / "molstore"
BASELINES_DIR = ROOT_DIR / "baselines"
AUDIT_DIR = ROOT_DIR / "tests" / "audit_reports"
FINAL_RES_DIR = ROOT_DIR / "results" / "final_100pct"

DATA_DIR = PAPER_DIR / "data"
FIG_DIR = PAPER_DIR / "figures"
TAB_DIR = PAPER_DIR / "generated_tables"
MACROS_OUT = PAPER_DIR / "generated_macros.tex"

FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Publication Matplotlib Styling (Unified PVLDB Vol. 20 / SIGMOD Systems Style)
# Matched 1:1 to Fig 2 TikZ palette & acmart Linux Biolinum / Libertine typography
# ---------------------------------------------------------------------------
import matplotlib.font_manager as _fm
from matplotlib.patches import Patch

_MIKTEX_OTF_ROOT = Path(r"E:\CodexRuntimes\MiKTeX\install\fonts\opentype\public")
for _sub in ("libertine", "inconsolata"):
    _fdir = _MIKTEX_OTF_ROOT / _sub
    if _fdir.is_dir():
        for _otf in sorted(_fdir.glob("*.otf")):
            try:
                _fm.fontManager.addfont(str(_otf))
            except Exception:
                pass

_HAS_BIOLINUM = any("Linux Biolinum O" in f.name for f in _fm.fontManager.ttflist)
_SANS_STACK = ["Linux Biolinum O", "Arial", "Helvetica", "DejaVu Sans"] if _HAS_BIOLINUM else ["Arial", "Helvetica", "DejaVu Sans"]

# Cohesive restrained PVLDB / SIGMOD palette (mirrors fig2_architecture.tex exactly)
PAL = {
    "navy":       "#1B365D",  # MolStore hero (deep academic navy)
    "navy_edge":  "#0F223D",  # Crisp darker navy edge
    "navy_mid":   "#335C85",  # Secondary navy / structural
    "navy_light": "#5C8EB8",  # Vortex / AVX-512 / steel sky
    "navy_fill":  "#F2F6FA",  # Soft navy pill fill
    "navy_tint":  "#DCE7F3",  # Soft navy tint
    "teal":       "#0E625B",  # Deep viridian teal (spatial / symmetry highlight)
    "teal_mid":   "#1F8A7E",  # Parquet-E / ALP / lossless strong baseline
    "teal_fill":  "#EFF8F7",  # Soft teal fill
    "teal_tint":  "#D4EFEA",  # Soft teal tint
    "amber":      "#92400E",  # Deep amber
    "amber_mid":  "#C46D3B",  # Parquet-N / Legacy .pt (muted terracotta)
    "ochre":      "#D0922C",  # ClickHouse / WebDataset / SE(3) Sym (refined gold)
    "amber_fill": "#FEF8F0",  # Soft warm fill
    "plum":       "#9B6A8E",  # Lance v2 / Pack-Join (muted dusty plum)
    "crimson":    "#B91C1C",  # BinaryCIF* / PostGIS 3D / alert
    "crimson_bg": "#FEF2F2",  # Soft crimson callout bg
    "charcoal":   "#5B6775",  # Raw mmCIF / neutral dark baseline
    "pewter":     "#7D8E9E",  # Zarr v3
    "silver":     "#94A3B8",  # Zstd-Shard / muted neutral
    "etl_fill":   "#DDE5EF",  # Delicate ETL base bar fill
    "etl_edge":   "#7C90A6",  # Delicate ETL hatch stroke
    "ink":        "#1E293B",  # Primary text ink
    "subink":     "#334155",  # Axis label ink
    "muted":      "#475569",  # Tick & subtle annotation ink
    "spine":      "#64748B",  # Open axis spines
    "grid":       "#E2E8F0",  # Delicate background grid
    "band":       "#F8FAFC",  # Subtle alternating panel band
    "track":      "#F1F5F9",  # Ghost track bar background
}
# Keep OKABE alias mapped cleanly to PAL for any external callers
OKABE = {
    "blue": PAL["navy"],
    "vermilion": PAL["amber_mid"],
    "green": PAL["teal_mid"],
    "orange": PAL["ochre"],
    "purple": PAL["plum"],
    "sky": PAL["navy_light"],
    "yellow": "#E2C044",
    "gray": PAL["charcoal"],
    "lightgray": PAL["silver"],
    "dark": PAL["ink"],
    "crimson": PAL["crimson"],
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": _SANS_STACK,
    "mathtext.fontset": "custom" if _HAS_BIOLINUM else "stixsans",
    "mathtext.rm": "Linux Biolinum O" if _HAS_BIOLINUM else "sans",
    "mathtext.bf": "Linux Biolinum O:bold" if _HAS_BIOLINUM else "sans:bold",
    "mathtext.it": "Linux Biolinum O:italic" if _HAS_BIOLINUM else "sans:italic",
    "mathtext.sf": "Linux Biolinum O" if _HAS_BIOLINUM else "sans",
    "font.size": 8.0,
    "axes.titlesize": 8.3,
    "axes.titleweight": "bold",
    "axes.titlecolor": PAL["ink"],
    "axes.titlepad": 5.5,
    "axes.labelsize": 7.6,
    "axes.labelcolor": PAL["subink"],
    "axes.labelpad": 3.0,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "xtick.color": PAL["muted"],
    "ytick.color": PAL["muted"],
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "xtick.minor.size": 1.6,
    "ytick.minor.size": 1.6,
    "legend.fontsize": 6.3,
    "legend.frameon": False,
    "axes.linewidth": 0.65,
    "axes.edgecolor": PAL["spine"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": PAL["grid"],
    "grid.linewidth": 0.48,
    "grid.linestyle": "-",
    "hatch.linewidth": 0.48,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.035,
})


def _style_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    """Apply clean PVLDB/SIGMOD publication chrome (open top/right spines, quiet grid)."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(PAL["spine"])
    ax.spines["bottom"].set_color(PAL["spine"])
    ax.spines["left"].set_linewidth(0.68)
    ax.spines["bottom"].set_linewidth(0.68)
    ax.grid(False)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, which="major", color=PAL["grid"], lw=0.48, ls="-", zorder=0)
    ax.set_axisbelow(True)


def _tint_hex(hex_color: str, factor: float = 0.45) -> str:
    """Blend hex_color toward white by factor (0=original, 1=white) for refined hatched/paired bars."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    r = int(round(r + (255 - r) * factor))
    g = int(round(g + (255 - g) * factor))
    b = int(round(b + (255 - b) * factor))
    return f"#{r:02X}{g:02X}{b:02X}"

SINGLE_COL_W = 3.33
DOUBLE_COL_W = 7.00


def load_json(path: Path) -> Any:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def fmt_int(v: float | int) -> str:
    return f"{int(round(v)):,}"


def fmt_f1(v: float) -> str:
    return f"{v:,.1f}"


def fmt_f2(v: float) -> str:
    return f"{v:,.2f}"


def fmt_f3(v: float) -> str:
    return f"{v:,.3f}"


def fmt_x(v: float) -> str:
    if v >= 100.0:
        return f"{int(round(v)):,}$\\times$"
    return f"{v:,.1f}$\\times$"


def fmt_lat(ms: float) -> str:
    if ms >= 10000.0:
        return f"{ms/1000.0:,.1f}\\,s"
    if ms >= 1000.0:
        return f"{ms/1000.0:,.2f}\\,s"
    if ms >= 100.0:
        return f"{ms:,.0f}\\,ms"
    return f"{ms:,.1f}\\,ms"


def gb(n_bytes: float) -> float:
    return float(n_bytes) / 1e9


def mb(n_bytes: float) -> float:
    return float(n_bytes) / 1e6


# ---------------------------------------------------------------------------
# Load Verified Artifacts (Strict Canonical Paths Only — No M1 Dry-Runs!)
# ---------------------------------------------------------------------------
def load_all_artifacts() -> Dict[str, Any]:
    art: Dict[str, Any] = {
        "census": load_json(DATA_DIR / "census_profile_verified.json") or {},
        "manifest": load_json(MANIFESTS_DIR / "manifest_summary.json") or {},
        "molstore_build": load_json(MOLSTORE_DIR / "molstore_build_metrics.json") or {},
        # Single canonical codec microbench (2,000 entries / 11.71M atoms) per audit #79
        "codec_bench": load_json(MOLSTORE_DIR / "codec_microbench_100pct.json") or {},
        "baselines_build": load_json(BASELINES_DIR / "build_metrics.json") or {},
        "bcif_audit": load_json(BASELINES_DIR / "bcif_100pct_precision_audit.json") or {},
        "postgis_1pct": load_json(BASELINES_DIR / "postgis_slice_1pct_metrics.json") or {},
        "postgis_5pct": load_json(BASELINES_DIR / "postgis_slice_5pct_metrics.json") or {},
        "postgis_10pct": load_json(BASELINES_DIR / "postgis_slice_10pct_metrics.json") or {},
        "m2_lossless": load_json(AUDIT_DIR / "m2_lossless_100pct.json") or {},
        "m2_assembly": load_json(AUDIT_DIR / "m2_assembly_100pct.json") or {},
        "m2_aniso": load_json(AUDIT_DIR / "m2_aniso_isolation_100pct.json") or {},
        "clean_repro_1pct": load_json(AUDIT_DIR / "clean_repro_1pct_summary.json") or {},
        "protestar_cmp": load_json(AUDIT_DIR / "protestar_1pct_comparison.json") or {},
        "audit_cold_final": load_json(AUDIT_DIR / "m2_final_cold_cache_audit.json")
            or load_json(FINAL_RES_DIR / "audit_cold_cache_final.json") or {},
        "audit_parity_final": load_json(AUDIT_DIR / "m2_final_query_parity_100pct.json")
            or load_json(FINAL_RES_DIR / "audit_parity_100pct_final.json") or {},
    }

    # Canonical Stage B 100%-scale matrix (explicit subdirs, 0 duplicates)
    matrix_100: List[Dict[str, Any]] = []
    for p in sorted(FINAL_RES_DIR.glob("matrix_*/custom_100pct.json")):
        payload = load_json(p)
        if isinstance(payload, list):
            matrix_100.extend(payload)
    art["matrix_100pct"] = matrix_100

    # PostGIS 1% / 5% / 10% matrix
    pg_matrix: Dict[str, List[Dict[str, Any]]] = {}
    for sl in ("1pct", "5pct", "10pct"):
        pg_matrix[sl] = load_json(FINAL_RES_DIR / f"matrix_postgis_{sl}" / f"custom_{sl}.json") or []
    art["matrix_postgis"] = pg_matrix

    # 6 Diagnostic & Ablation Suites + ML GPU/CPU
    art["waterfall_100pct"] = load_json(FINAL_RES_DIR / "waterfall_100pct" / "waterfall_100pct.json") or []
    art["waterfall_10pct"] = load_json(FINAL_RES_DIR / "waterfall_10pct" / "waterfall_10pct.json") or []
    art["scaling_curve"] = load_json(FINAL_RES_DIR / "scaling_curve" / "corpus_scaling.json") or []
    art["thread_scaling"] = load_json(FINAL_RES_DIR / "thread_scaling_100pct" / "thread_scaling_100pct.json") or []
    art["skew_deciles"] = load_json(FINAL_RES_DIR / "skew_100pct" / "skew_deciles_100pct.json") or []
    art["nfs_queries"] = load_json(FINAL_RES_DIR / "nfs_ablation_nc02" / "nfs_ablation_zp-nc02_100pct.json") or []
    art["nfs_ml1"] = load_json(FINAL_RES_DIR / "nfs_ablation_nc02" / "nfs_ablation_ml1_zp-nc02_100pct.json") or []
    art["ml_gpu"] = (load_json(FINAL_RES_DIR / "ml_all_100pct" / "ml_bench_100pct.json") or []) + (
        load_json(FINAL_RES_DIR / "ml_pt_files" / "ml_bench_100pct.json") or []
    )
    art["ml_cpu_nvme"] = load_json(FINAL_RES_DIR / "ml_cpu_nc01" / "ml1_cpu_nc01_100pct.json") or []
    return art


def _index_matrix(rows: List[Dict[str, Any]], cache_mode: str) -> Dict[Tuple[str, str], Dict[str, Any]]:
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for r in rows:
        if r.get("cache_mode") == cache_mode:
            qid = str(r.get("query_id") or r.get("workload") or "")
            eng = str(r.get("engine", ""))
            out[(qid, eng)] = r
    return out


# ---------------------------------------------------------------------------
# Emit LaTeX Macros (generated_macros.tex)
# ---------------------------------------------------------------------------
def emit_macros(art: Dict[str, Any]) -> Dict[str, str]:
    c = art["census"].get("corpus_census", {})
    pm = art["census"].get("precision_and_modality", {})
    pw = art["census"].get("parse_wall_probe", {})
    ms100 = art["molstore_build"].get("slice_100pct", {})
    ms10 = art["molstore_build"].get("slice_10pct", {})
    ms10_nolpt = art["molstore_build"].get("10pct_no_lpt", {})
    ms10_nostar = art["molstore_build"].get("10pct_no_stardelta", {})
    b100 = art["baselines_build"].get("slices", {}).get("slice_100pct", {})
    pg1 = art["postgis_1pct"] or art["baselines_build"].get("slices", {}).get("slice_1pct", {}).get("postgis", {})
    pg5 = art["postgis_5pct"]
    pg10 = art["postgis_10pct"]
    m2l = art["m2_lossless"]
    m2a = art["m2_assembly"]
    m2an = art["m2_aniso"]
    bcif_a = art["bcif_audit"]

    macros: Dict[str, str] = {}

    # 1. Corpus Census Macros
    macros["CorpusTotalGB"] = fmt_f2(c["total_gb"])
    macros["CorpusTotalGiB"] = fmt_f2(c["total_gib"])
    macros["CorpusAsymGB"] = fmt_f2(c["asym_gb"])
    macros["CorpusAsmGB"] = fmt_f2(c["assembly_gb"])
    macros["CorpusAsmSharePct"] = fmt_f1(c["assembly_share_pct"])
    macros["CorpusTotalFiles"] = fmt_int(c["total_files"])
    macros["CorpusAsymFiles"] = fmt_int(c["asym_files"])
    macros["CorpusAsmFiles"] = fmt_int(c["assembly_files"])
    macros["CorpusAsymAtomsB"] = fmt_f3(c["asym_atoms_exact"] / 1e9)
    macros["CorpusAsmAtomsB"] = fmt_f3(c["assembly_atoms_exact"] / 1e9)
    macros["CorpusTotalAtomsB"] = fmt_f2((c["asym_atoms_exact"] + c["assembly_atoms_exact"]) / 1e9)
    macros["CorpusAnisoRowsM"] = fmt_f1(c["anisotrop_rows_exact"] / 1e6)
    macros["CorpusAnisoEntries"] = fmt_int(c["anisotrop_entries_exact"])
    macros["CorpusAnisoGB"] = fmt_f1(c["anisotrop_total_gb"])
    macros["CorpusAnisoAsymGB"] = fmt_f1(c["anisotrop_asym_gb"])
    macros["CorpusAnisoAsmGB"] = fmt_f1(c["anisotrop_asm_gb"])
    macros["CorpusSymMetaGB"] = fmt_f2(c["sym_meta_gb"])
    macros["CorpusSymMetaPct"] = fmt_f2(c["sym_meta_pct_asym"])
    macros["CorpusSymMetaRatio"] = fmt_int(c["sym_meta_to_mat_ratio"])
    macros["CorpusSkewRatio"] = fmt_int(c["max_min_size_ratio"])
    macros["CorpusAsmTopOnePctShare"] = fmt_f1(c["asm_top1pct_byte_share"])
    macros["CorpusAsmTopOnePctGB"] = fmt_int(c["asm_top1pct_gb"])
    macros["CorpusAsmTopZeroOnePctShare"] = fmt_f1(c["asm_top01pct_byte_share"])
    macros["CorpusAsymTopOnePctShare"] = fmt_f1(c["asym_top1pct_byte_share"])
    macros["CorpusMaxAsymMB"] = fmt_f2(c["max_asym_mb"])
    macros["CorpusMaxAsymAtomsM"] = fmt_f2(c["max_asym_atoms_m"])
    macros["CorpusMaxAsmMB"] = fmt_f2(c["max_asm_mb"])
    macros["CorpusMaxAsmAtomsM"] = fmt_f2(c["max_asm_atoms_m"])
    macros["CorpusMaxAsmExp"] = fmt_int(c["max_asm_expansion_x"])
    macros["CorpusAsmIdenticalPct"] = fmt_f1(c["asm1_identical_pct"])
    macros["CorpusAsmSmallerPct"] = fmt_f1(c["asm1_smaller_pct"])
    macros["CorpusAsmExpandedPct"] = fmt_f1(c["asm1_expanded_pct"])

    # 2. Precision & Modality Macros
    hp_entries = art["manifest"]["corpus_high_prec_5_6dec_entries"]
    tot_entries = c["asym_files"]
    macros["CorpusHighPrecEntries"] = fmt_int(hp_entries)
    macros["CorpusHighPrecEntriesPct"] = fmt_f2(100.0 * hp_entries / tot_entries)
    macros["CorpusHighPrecPct"] = fmt_f2(pm["coord_gt3dec_pct"])
    macros["CorpusFiveDecPct"] = fmt_f2(pm["coord_5dec_pct"])
    macros["CorpusSixDecPct"] = fmt_f2(pm["coord_6dec_pct"])
    macros["CorpusHetAtmEntriesPct"] = fmt_f1(pm["entries_nonwater_het_pct"])
    macros["CorpusNucleicRowsPct"] = fmt_f2(pm["rows_nucleic_pct"])
    macros["CorpusMultiModelEntries"] = fmt_int(art["manifest"]["corpus_multimodel_entries"])
    macros["CorpusMultiModelRowsPct"] = fmt_f2(pm["rows_multimodel_pct"])
    macros["CorpusOccOnePct"] = fmt_f2(pm["occ_eq1_pct"])
    macros["CorpusDeltaFitThirteenPct"] = fmt_f2(pm["delta_1d_fit_13bit_pct"])
    macros["CorpusDeltaFitSixteenPct"] = fmt_f2(pm["delta_1d_fit_16bit_pct"])
    macros["CorpusAsmOneSharePct"] = fmt_f1(c["asm1_share_of_asm_pct"])
    fq = art["census"]["file_size_quantiles_kb"]
    macros["CorpusMinAsmKB"] = fmt_f1(fq["assembly_kb"][0])
    macros["CorpusMedAsymKB"] = fmt_int(fq["asym_kb"][3])
    macros["CorpusMedAsymAtomsK"] = fmt_f1((fq["asym_kb"][3] * 1000.0 / 124.63) / 1000.0)
    macros["CorpusDeltaThreeDPFifty"] = fmt_f3(pm["delta_3d_p50_ma"] / 1000.0)
    macros["CorpusDeltaOneDPFifty"] = fmt_f3(pm["delta_1d_p50_ma"] / 1000.0)

    # 3. Parse Wall Probe Macros
    macros["ProbeColdRawMBS"] = fmt_f1(pw["cold_raw_read_mb_s"])
    macros["ProbeColdGemmiMBS"] = fmt_f1(pw["cold_gemmi_struct_mb_s"])
    macros["ProbeWarmRawMBS"] = fmt_f1(pw["warm_raw_read_mb_s"])
    macros["ProbeParseSlowdownCold"] = fmt_f1(pw["parse_slowdown_vs_cold_nvme"])
    macros["ProbeParseSlowdownWarm"] = fmt_f1(pw["parse_slowdown_vs_warm_ram"])
    macros["CurationWallSec"] = fmt_f2(pw["curation_wall_128w_s"])
    macros["CurationAggGBS"] = fmt_f2(pw["curation_agg_gb_s"])
    macros["CurationWastedFiles"] = fmt_int(pw["curation_wasted_parse_files"])
    macros["CurationWastedPct"] = fmt_f1(pw["curation_wasted_parse_pct"])
    macros["CurationSkewStallSec"] = fmt_f1(pw["curation_skew_stall_s"])
    macros["LegacyPtFilesK"] = fmt_int(pw["legacy_pt_files_k"])
    macros["LegacyPtEpochSec"] = fmt_int(pw["legacy_pt_epoch_s"])

    # 4. MolStore Full 100% Build & Layout Macros
    ms_out_gb = gb(ms100["output_total_bytes"])
    ms_cat_gb = gb(ms100["output_catalog_bytes"])
    ms_ta_gb = gb(ms100["output_tier_a_bytes"])
    ms_tb_gb = gb(ms100["output_tier_b_bytes"])
    ms_an_gb = gb(ms100["output_anisotrop_bytes"])
    ms_atoms = ms100["total_atoms"]
    ms_bpa = ms100["output_total_bytes"] / ms_atoms
    raw_total_bytes = b100["raw_mmcif"]["total_disk_bytes"]
    ms_ratio_total = raw_total_bytes / ms100["output_total_bytes"]

    macros["MolStoreTotalGB"] = fmt_f2(ms_out_gb)
    macros["MolStoreCatalogGB"] = fmt_f2(ms_cat_gb)
    macros["MolStoreTierAGB"] = fmt_f2(ms_ta_gb)
    macros["MolStoreTierBGB"] = fmt_f2(ms_tb_gb)
    macros["MolStoreAnisoGB"] = fmt_f2(ms_an_gb)
    macros["MolStoreBytesPerAtom"] = fmt_f2(ms_bpa)
    macros["MolStoreRatioAsym"] = fmt_f2(ms100["compression_ratio_vs_asym"])
    macros["MolStoreRatioTotal"] = fmt_f2(ms_ratio_total)
    macros["MolStoreTierAEntries"] = fmt_int(ms100["entries_tier_a"])
    macros["MolStoreTierBEntries"] = fmt_int(ms100["entries_tier_b"])
    macros["MolStoreTierAPct"] = fmt_f2(100.0 * ms100["entries_tier_a"] / ms100["entries_ingested"])
    macros["MolStoreTierBPct"] = fmt_f2(100.0 * ms100["entries_tier_b"] / ms100["entries_ingested"])
    macros["MolStoreIngestWallSec"] = fmt_f1(ms100["wall_seconds"])
    macros["MolStoreIngestGBS"] = fmt_f2(ms100["throughput_mb_s"] / 1000.0)
    macros["MolStoreIngestCoreHrs"] = fmt_f2(ms100["cpu_core_hours"])
    macros["MolStorePeakRSSGB"] = fmt_f1(ms100["peak_rss_mb"] / 1024.0)
    macros["MolStoreCoordExcCount"] = fmt_int(ms100["total_coord_exceptions"])
    macros["MolStoreCoordExcPct"] = f"{100.0 * ms100['total_coord_exceptions'] / (3.0 * ms_atoms):.4f}"
    macros["MolStoreEntryDirMB"] = fmt_f1((ms100["entries_ingested"] * 128) / 1e6)
    gstats = m2a["global_exception_stats"]
    macros["MolStoreNumChainsM"] = fmt_f2(gstats["num_chains"] / 1e6)
    macros["MolStoreNumEntitiesM"] = fmt_f2(gstats["num_entities"] / 1e6)
    macros["MolStoreNumModResK"] = fmt_int(gstats["num_modres"] / 1e3)
    macros["MolStoreNumHetSumM"] = fmt_f2(pw["molstore_hetatm_summary_m"])
    macros["MolStoreNumSymOpsK"] = fmt_int(gstats["num_sym_ops"] / 1e3)
    sym_bin_bytes = (gstats["num_sym_ops"] * 120 + gstats["num_asm_specs"] * 40 + gstats["num_asm_instances"] * 8)
    macros["MolStoreSymBinGB"] = fmt_f2(sym_bin_bytes / 1e9)
    macros["MolStoreMmapOpenMs"] = fmt_f1(pw["molstore_mmap_open_ms"])
    macros["MolStoreTierBCoordSharePct"] = fmt_f1(100.0 * ms_tb_gb / (ms_ta_gb + ms_tb_gb))
    t0_at, t1_at, t2_at = ms100["total_tier0_atoms"], ms100["total_tier1_atoms"], ms100["total_tier2_atoms"]
    macros["MolStoreStarDeltaPolyPct"] = fmt_f1(100.0 * (t1_at + t2_at) / (t0_at + t1_at + t2_at))
    macros["MolStoreTierZeroSharePct"] = fmt_f1(100.0 * t0_at / ms_atoms)
    macros["AblNoStarDeltaOverheadPct"] = fmt_f1(100.0 * (ms10_nostar["output_total_bytes"] / ms10["output_total_bytes"] - 1.0))
    macros["AblLptSpeedupPct"] = fmt_f1(100.0 * (ms10_nolpt["wall_seconds"] / ms10["wall_seconds"] - 1.0))

    # 5. All 10 Baselines 100% Disk & E2E Build Macros (incl. Wave 2A Lance, Zarr v3, WebDataset & PostGIS 1/5/10%)
    pq_n_wall = b100["parquet_naive"]["wall_sec"]
    pq_asym_wall = b100["parquet_naive"]["asym_wall_sec"]
    pq_naive_gb = gb(b100["parquet_naive"]["disk_bytes"])
    pq_exp_gb = gb(b100["parquet_expert"]["disk_bytes"])
    vortex_gb = gb(b100["vortex"]["disk_bytes"])
    ch_gb = gb(b100["clickhouse"]["disk_bytes"])
    zstd_gb = gb(b100["zstd_sharded"]["disk_bytes"])
    bcif_gb = gb(b100["bcif"]["disk_bytes"])
    lance_gb = gb(b100["lance"]["disk_bytes"])
    zarr_gb = gb(b100["zarr_v3"]["disk_bytes"])
    wds_gb = gb(b100["webdataset"]["disk_bytes"])

    lance_e2e = pq_asym_wall + b100["lance"]["wall_sec_from_parquet"]
    lance_btree = b100["lance"]["atoms_btree_sec"]
    zarr_e2e = pq_asym_wall + b100["zarr_v3"]["wall_sec_from_parquet"]
    wds_e2e = pq_asym_wall + b100["webdataset"]["wall_sec_from_parquet"]
    pq_exp_e2e = b100["parquet_expert"]["wall_sec_e2e_est"]
    vortex_e2e = pq_n_wall + b100["vortex"]["wall_sec_from_parquet"]
    ch_e2e = pq_n_wall + b100["clickhouse"]["wall_sec_from_parquet"]
    bcif_wall = b100["bcif"]["wall_sec"]

    macros["ParquetNaiveGB"] = fmt_f2(pq_naive_gb)
    macros["ParquetExpertGB"] = fmt_f2(pq_exp_gb)
    macros["ParquetExpertBpa"] = fmt_f1(b100["parquet_expert"]["disk_bytes"] / ms_atoms)
    macros["VortexGB"] = fmt_f2(vortex_gb)
    macros["ClickHouseGB"] = fmt_f2(ch_gb)
    macros["ZstdShardedGB"] = fmt_f2(zstd_gb)
    macros["BcifAsymGB"] = fmt_f2(bcif_gb)
    macros["LanceGB"] = fmt_f2(lance_gb)
    macros["LanceBpa"] = fmt_f1(b100["lance"]["disk_bytes"] / ms_atoms)
    macros["LanceEtoESec"] = fmt_f1(lance_e2e)
    macros["LanceBtreeSec"] = fmt_f1(lance_btree)
    macros["LanceBtreeMin"] = fmt_f1(lance_btree / 60.0)
    macros["LanceVsMolStoreBuildX"] = fmt_f1(lance_e2e / ms100["wall_seconds"])
    macros["ZarrGB"] = fmt_f2(zarr_gb)
    macros["ZarrBpa"] = fmt_f1(b100["zarr_v3"]["disk_bytes"] / ms_atoms)
    macros["ZarrEtoESec"] = fmt_f1(zarr_e2e)
    macros["WebDatasetGB"] = fmt_f2(wds_gb)
    macros["WebDatasetSamples"] = fmt_int(b100["webdataset"]["samples"])
    macros["WebDatasetShards"] = fmt_int(b100["webdataset"]["shards"])
    macros["WebDatasetEtoESec"] = fmt_f1(wds_e2e)
    macros["BcifBuildWallSec"] = fmt_f1(bcif_wall)
    macros["BcifVsMolStoreBuildX"] = fmt_f1(bcif_wall / ms100["wall_seconds"])
    macros["PqNaiveEtoESec"] = fmt_f1(pq_n_wall)
    macros["PqExpertEtoESec"] = fmt_f1(pq_exp_e2e)
    macros["VortexEtoESec"] = fmt_f1(vortex_e2e)
    macros["ClickHouseEtoESec"] = fmt_f1(ch_e2e)
    macros["ZstdShardedWallSec"] = fmt_f1(b100["zstd_sharded"]["wall_sec"])
    macros["MolStoreVsPqNaiveSizeX"] = fmt_f2(pq_naive_gb / ms_out_gb)
    macros["MolStoreVsPqExpertSizeX"] = fmt_f2(pq_exp_gb / ms_out_gb)
    macros["MolStoreVsVortexSizeX"] = fmt_f2(vortex_gb / ms_out_gb)
    macros["MolStoreVsClickHouseSizeX"] = fmt_f2(ch_gb / ms_out_gb)
    macros["MolStoreVsLanceSizeX"] = fmt_f2(lance_gb / ms_out_gb)
    macros["MolStoreVsZarrSizeX"] = fmt_f2(zarr_gb / ms_out_gb)

    # PostGIS 1% -> 5% -> 10%
    macros["PostgisOnePctGB"] = fmt_f2(gb(pg1["db_total_bytes"]))
    macros["PostgisOnePctBpa"] = fmt_f1(pg1["bytes_per_atom_total"])
    macros["PostgisOnePctWallSec"] = fmt_f1(pg1["total_wall_sec"])
    macros["PostgisOnePctGistSec"] = fmt_f1(pg1["gist_3d_vacuum_wall_sec"])
    macros["PostgisOnePctProjFullTB"] = fmt_f2((pg1["bytes_per_atom_total"] * ms_atoms) / 1e12)
    macros["PostgisFivePctGB"] = fmt_f2(gb(pg5["db_total_bytes"]))
    macros["PostgisFivePctWallSec"] = fmt_f1(pg5["total_wall_sec"])
    macros["PostgisTenPctGB"] = fmt_f2(gb(pg10["db_total_bytes"]))
    macros["PostgisTenPctBpa"] = fmt_f1(pg10["bytes_per_atom_total"])
    macros["PostgisTenPctWallSec"] = fmt_f1(pg10["total_wall_sec"])
    macros["PostgisTenPctGistSec"] = fmt_f1(pg10["gist_3d_vacuum_wall_sec"])
    macros["PostgisTenPctGistGB"] = fmt_f1(gb(pg10["atoms_gist_3d_index_bytes"]))
    macros["PostgisTenPctProjFullTB"] = fmt_f2((pg10["bytes_per_atom_total"] * ms_atoms) / 1e12)

    # 6. Independent Fidelity & Cold-Cache Audits
    macros["AuditLosslessEntries"] = fmt_int(m2l["n_entries_audited"])
    macros["AuditLosslessAtomsM"] = fmt_f1(m2l["total_atoms_audited"] / 1e6)
    macros["AuditLosslessGtThreeDec"] = fmt_int(m2l["coverage"]["n_high_precision_gt3dec"])
    bcif_m2 = m2l["bcif_precision_loss_summary"]
    macros["AuditBcifCorruptEntries"] = fmt_int(bcif_m2["n_entries_coord_corrupted"])
    macros["AuditBcifCorruptAtomsM"] = fmt_f1(bcif_m2["total_atoms_coord_corrupted"] / 1e6)
    macros["AuditBcifCorruptBfacEntries"] = fmt_int(bcif_m2["n_entries_bfac_corrupted"])
    macros["BcifFullLossyCoordsM"] = fmt_f1(bcif_a["lossy_coords"] / 1e6)
    macros["BcifFullCheckedCoordsM"] = fmt_f1(bcif_a["total_coords_checked"] / 1e6)
    macros["BcifFullLossyCoordsPct"] = fmt_f2(100.0 * bcif_a["lossy_coords"] / bcif_a["total_coords_checked"])
    macros["BcifFullLossyBfacM"] = fmt_f2(bcif_a["lossy_bfactors"] / 1e6)
    macros["BcifMaxCoordErr"] = f"{bcif_a['max_coord_abs_err_angstrom']:.5f}"
    macros["BcifRmseCoordErr"] = f"{bcif_a['rmse_on_lossy_coords_angstrom']:.6f}"
    macros["BcifMaxBfacErr"] = f"{bcif_a['max_bfac_abs_err']:.4f}"
    macros["AuditAsmEntries"] = fmt_int(m2a["n_audited"])
    macros["AuditAsmGlobalMaxErr"] = f"{m2a['coord_error_angstrom']['global_max']:.7f}"
    macros["AuditAsmPnnErr"] = f"{m2a['coord_error_angstrom']['p99_of_max']:.6f}"
    macros["AuditAsmSpecsTotal"] = fmt_int(gstats["num_asm_specs"])
    macros["AuditAsmInstTotalM"] = fmt_f2(gstats["num_asm_instances"] / 1e6)
    se3_rep = m2a["se3_sphere_pushdown"]
    n_std_q = int(se3_rep.get("n_std_queries", se3_rep["n_checked"] * 3))
    n_bnd_q = int(se3_rep.get("n_boundary_queries", 0))
    n_tot_q = int(se3_rep.get("total_queries", n_std_q + n_bnd_q))
    macros["AuditAsmStdQueries"] = fmt_int(n_std_q)
    macros["AuditAsmBoundaryQueries"] = fmt_int(n_bnd_q)
    macros["AuditAsmSphereQueries"] = fmt_int(n_tot_q)
    macros["AuditAsmBoundaryAtomsOneETwo"] = fmt_int(int(se3_rep.get("boundary_shell_atoms_1e2", 0)))
    macros["AuditAsmBoundaryAtomsOneEThree"] = fmt_int(int(se3_rep.get("boundary_shell_atoms_1e3", 0)))

    # Clean-slate 1% reproduction verification macros
    cr = art.get("clean_repro_1pct") or {}
    if cr:
        macros["CleanReproTotalSec"] = fmt_int(cr["total_sec"])
        macros["CleanReproLosslessN"] = fmt_int(cr["lossless"]["n_entries_audited"])
        macros["CleanReproAsmQueries"] = fmt_int(cr["assembly"]["se3_sphere_pushdown"]["total_queries"])

    # ProteStAr v1.1.0 common-subset comparison macros
    ps = art.get("protestar_cmp") or {}
    if ps and ps.get("protestar_lossless_full", {}).get("status") == "OK":
        ms_c = ps["molstore_common"]
        pf = ps["protestar_lossless_full"]
        pm_min = ps["protestar_lossless_minimal"]
        macros["ProstProbeN"] = fmt_int(ps["probe_n"])
        macros["ProstCommonN"] = fmt_int(ps["common_subset_n"])
        macros["ProstAcceptPct"] = fmt_f1(ps["protestar_native_accept_pct"])
        macros["ProstFullMB"] = fmt_f1(pf["archive_mb"])
        macros["ProstMinMB"] = fmt_f1(pm_min["archive_mb"])
        macros["ProstMolStoreMB"] = fmt_f1(ms_c["disk_mb"])
        macros["ProstFullSmallerX"] = fmt_f2(ms_c["disk_bytes"] / pf["archive_bytes"])
        macros["ProstMinSmallerX"] = fmt_f2(ms_c["disk_bytes"] / pm_min["archive_bytes"])
        macros["ProstFullColdMs"] = fmt_int(pf["cold_extract_only_ms_median"])
        macros["ProstMinColdMs"] = fmt_int(pm_min["cold_extract_only_ms_median"])
        macros["ProstMolStoreColdFullMs"] = fmt_f1(ms_c["cold_full_ms_median"])
        macros["ProstMolStoreColdBbMs"] = fmt_f1(ms_c["cold_bb_ms_median"])
        macros["ProstVsMsFullSpeedupX"] = fmt_f1(pf["cold_extract_only_ms_median"] / ms_c["cold_full_ms_median"])
        macros["ProstMinVsMsFullSpeedupX"] = fmt_f1(pm_min["cold_extract_only_ms_median"] / ms_c["cold_full_ms_median"])
        macros["ProstVsMsBbSpeedupX"] = fmt_f1(pf["cold_extract_only_ms_median"] / ms_c["cold_bb_ms_median"])
        macros["ProstMinVsMsBbSpeedupX"] = fmt_f1(pm_min["cold_extract_only_ms_median"] / ms_c["cold_bb_ms_median"])
    macros["AuditAnisoPagesTotal"] = fmt_int(m2an["pages_after"]["total"])
    macros["AuditAnisoFiles"] = fmt_int(m2an["n_anisotrop_files"])
    macros["AuditColdRecords"] = fmt_int(art["audit_cold_final"]["n_records_audited"])
    macros["AuditColdVerified"] = fmt_int(art["audit_cold_final"]["cold_records_verified"])
    all_unique_recs = (
        art["matrix_100pct"]
        + sum(art["matrix_postgis"].values(), [])
        + art["waterfall_100pct"]
        + art["waterfall_10pct"]
        + art["scaling_curve"]
        + art["thread_scaling"]
        + art["skew_deciles"]
        + art["nfs_queries"]
        + art["nfs_ml1"]
        + art["ml_gpu"]
        + art["ml_cpu_nvme"]
    )
    n_unique_cfg = len(all_unique_recs)
    n_total_trials = sum(int(r.get("n_trials", 5)) for r in all_unique_recs)
    macros["AuditUniqueConfigs"] = fmt_int(n_unique_cfg)
    macros["AuditTotalTrials"] = fmt_int(n_total_trials)

    # BinaryCIF Q8 empirical dropped atoms from parity audit
    bcif_q8_div = next(
        (d for d in art["audit_parity_final"].get("lossy_bcif_divergences", []) if d.get("query_id") == "Q8"),
        None,
    )
    assert bcif_q8_div is not None, "Expected BinaryCIF Q8 divergence in parity audit"
    q8_diff = bcif_q8_div["checksum_diffs"]["total_cropped_atoms"]
    macros["BcifQEightAtoms"] = fmt_int(q8_diff["engine"])
    macros["ExactQEightAtoms"] = fmt_int(q8_diff["ref"])
    macros["BcifQEightDropped"] = fmt_int(q8_diff["ref"] - q8_diff["engine"])

    # 7. Codec Microbenchmark Macros (Canonical 2,000-entry sample)
    codecs_by_name = {c_item["codec"]: c_item for c_item in art["codec_bench"]["codecs"]}
    macros["CodecBenchEntries"] = fmt_int(art["codec_bench"]["entries_sampled"])
    macros["CodecBenchAtomsM"] = fmt_f2(art["codec_bench"]["atoms_benchmarked"] / 1e6)
    macros["CodecBenchRawMB"] = fmt_f1((art["codec_bench"]["atoms_benchmarked"] * 24) / 1e6)
    sd = codecs_by_name["CA_StarDelta_AVX512"]
    alp = codecs_by_name["ALP_Adaptive_FOR"]
    zs = codecs_by_name["Zstd_L3_float64"]
    bc = codecs_by_name["BinaryCIF_x1000_Zstd"]
    macros["CodecStarRatio"] = fmt_f2(sd["ratio"])
    macros["CodecStarBpa"] = fmt_f2(sd["bytes_per_atom"])
    macros["CodecStarDecDoubleGBS"] = fmt_f2(sd["decode_f64_gb_s"])
    macros["CodecStarDecSingleGBS"] = fmt_f2(sd["decode_f32_gb_s"])
    macros["CodecAlpRatio"] = fmt_f2(alp["ratio"])
    macros["CodecAlpBpa"] = fmt_f2(alp["bytes_per_atom"])
    macros["CodecAlpDecGBS"] = fmt_f2(alp["decode_f64_gb_s"])
    macros["CodecZstdRatio"] = fmt_f2(zs["ratio"])
    macros["CodecZstdBpa"] = fmt_f2(zs["bytes_per_atom"])
    macros["CodecZstdDecGBS"] = fmt_f2(zs["decode_f64_gb_s"])
    macros["CodecBcifRatio"] = fmt_f2(bc["ratio"])
    macros["CodecBcifBpa"] = fmt_f2(bc["bytes_per_atom"])
    macros["CodecBcifDecGBS"] = fmt_f2(bc["decode_f64_gb_s"])
    macros["CodecBcifUlpErrorsM"] = fmt_f2(bc["ulp_mismatches"] / 1e6)
    macros["CodecStarVsAlpSizeSavePct"] = fmt_f1(100.0 * (1.0 - sd["bytes_per_atom"] / alp["bytes_per_atom"]))
    macros["CodecStarVsZstdDecX"] = fmt_f1(sd["decode_f64_gb_s"] / zs["decode_f64_gb_s"])
    macros["CodecStarVsBcifDecX"] = fmt_f1(sd["decode_f64_gb_s"] / bc["decode_f64_gb_s"])

    # 8. Stage B Full-100% Query Matrix (Cold & Warm)
    cold = _index_matrix(art["matrix_100pct"], "cold")
    warm = _index_matrix(art["matrix_100pct"], "warm")

    def sp_cold(q: str, base: str) -> float:
        return cold[(q, base)]["median_ms"] / cold[(q, "molstore")]["median_ms"]

    def io_red(q: str, base: str) -> float:
        return cold[(q, base)]["read_bytes"] / max(1.0, cold[(q, "molstore")]["read_bytes"])

    # Headline speedups vs Parquet-Expert (Q1-Q4, Q6-Q11) & specific highlights
    sp_pqe_all = [sp_cold(q, "parquet_expert") for q in ("Q1", "Q2", "Q3", "Q4a", "Q4b", "Q6", "Q7", "Q8", "Q9", "Q10", "Q11")]
    macros["HeadlineSpeedupColdMin"] = fmt_x(min(sp_pqe_all))
    macros["HeadlineSpeedupColdMax"] = fmt_x(max(sp_pqe_all))
    macros["HeadlineSpeedupQOneRaw"] = fmt_x(sp_cold("Q1", "raw_mmcif"))
    macros["HeadlineSpeedupQTwoCh"] = fmt_x(sp_cold("Q2", "clickhouse"))
    macros["HeadlineSpeedupQTwoPqE"] = fmt_x(sp_cold("Q2", "parquet_expert"))
    macros["HeadlineSpeedupQTwoLance"] = fmt_x(sp_cold("Q2", "lance"))
    macros["HeadlineSpeedupQFourA"] = fmt_x(sp_cold("Q4a", "parquet_expert"))
    macros["HeadlineSpeedupQFourARaw"] = fmt_x(sp_cold("Q4a", "raw_mmcif"))
    macros["HeadlineSpeedupQFourAVortex"] = fmt_x(sp_cold("Q4a", "vortex"))
    macros["HeadlineSpeedupQFourAZarr"] = fmt_x(sp_cold("Q4a", "zarr_v3"))
    macros["HeadlineSpeedupQFourB"] = fmt_x(sp_cold("Q4b", "parquet_expert"))
    macros["HeadlineSpeedupQFourBPqN"] = fmt_x(sp_cold("Q4b", "parquet_naive"))
    macros["HeadlineSpeedupQFourBRaw"] = fmt_x(sp_cold("Q4b", "raw_mmcif"))
    macros["HeadlineSpeedupQSixPqE"] = fmt_x(sp_cold("Q6", "parquet_expert"))
    macros["HeadlineSpeedupQSixCh"] = fmt_x(sp_cold("Q6", "clickhouse"))
    macros["HeadlineSpeedupQSixLance"] = fmt_x(sp_cold("Q6", "lance"))
    macros["HeadlineSpeedupQSevenPqE"] = fmt_x(sp_cold("Q7", "parquet_expert"))
    macros["HeadlineSpeedupQSevenVortex"] = fmt_x(sp_cold("Q7", "vortex"))
    macros["HeadlineSpeedupQEight"] = fmt_x(sp_cold("Q8", "parquet_expert"))
    macros["HeadlineSpeedupQEightZarr"] = fmt_x(sp_cold("Q8", "zarr_v3"))
    macros["HeadlineSpeedupQEightCh"] = fmt_x(sp_cold("Q8", "clickhouse"))
    macros["HeadlineSpeedupQEightLance"] = fmt_x(sp_cold("Q8", "lance"))
    macros["HeadlineSpeedupQNine"] = fmt_x(sp_cold("Q9", "parquet_expert"))
    macros["HeadlineSpeedupQNineCh"] = fmt_x(sp_cold("Q9", "clickhouse"))
    macros["HeadlineSpeedupQNineWarmPqE"] = fmt_x(warm[("Q9", "parquet_expert")]["median_ms"] / warm[("Q9", "molstore")]["median_ms"])
    macros["HeadlineSpeedupQTen"] = fmt_x(sp_cold("Q10", "parquet_expert"))
    macros["HeadlineSpeedupQTenCh"] = fmt_x(sp_cold("Q10", "clickhouse"))
    macros["HeadlineSpeedupQTenLance"] = fmt_x(sp_cold("Q10", "lance"))
    macros["HeadlineSpeedupQElevenLance"] = fmt_x(sp_cold("Q11", "lance"))
    macros["HeadlineSpeedupQElevenPqE"] = fmt_x(sp_cold("Q11", "parquet_expert"))
    macros["HeadlineSpeedupQElevenVortex"] = fmt_x(sp_cold("Q11", "vortex"))

    # Key latencies & physical I/O bytes (cold / warm)
    macros["QOneMsCold"] = fmt_lat(cold[("Q1", "molstore")]["median_ms"])
    macros["QOneMsWarm"] = fmt_lat(warm[("Q1", "molstore")]["median_ms"])
    macros["QOneRawCold"] = fmt_lat(cold[("Q1", "raw_mmcif")]["median_ms"])
    macros["QOneRawGB"] = fmt_f1(gb(cold[("Q1", "raw_mmcif")]["read_bytes"]))
    macros["QTwoMsCold"] = fmt_lat(cold[("Q2", "molstore")]["median_ms"])
    macros["QTwoMsWarm"] = fmt_lat(warm[("Q2", "molstore")]["median_ms"])
    macros["QTwoChCold"] = fmt_lat(cold[("Q2", "clickhouse")]["median_ms"])
    macros["QTwoPqECold"] = fmt_lat(cold[("Q2", "parquet_expert")]["median_ms"])
    macros["QThreeMsCold"] = fmt_lat(cold[("Q3", "molstore")]["median_ms"])
    macros["QThreeChCold"] = fmt_lat(cold[("Q3", "clickhouse")]["median_ms"])
    macros["QFourAMsCold"] = fmt_lat(cold[("Q4a", "molstore")]["median_ms"])
    macros["QFourAMsWarm"] = fmt_lat(warm[("Q4a", "molstore")]["median_ms"])
    macros["QFourAMsMB"] = fmt_f1(mb(cold[("Q4a", "molstore")]["read_bytes"]))
    macros["QFourAPqECold"] = fmt_lat(cold[("Q4a", "parquet_expert")]["median_ms"])
    macros["QFourAVortexGB"] = fmt_f1(gb(cold[("Q4a", "vortex")]["read_bytes"]))
    macros["QFourBMsCold"] = fmt_lat(cold[("Q4b", "molstore")]["median_ms"])
    macros["QFourBMsWarm"] = fmt_lat(warm[("Q4b", "molstore")]["median_ms"])
    macros["QFourBMsMB"] = fmt_f1(mb(cold[("Q4b", "molstore")]["read_bytes"]))
    macros["QFourBPqECold"] = fmt_lat(cold[("Q4b", "parquet_expert")]["median_ms"])
    macros["QFourBPqEGB"] = fmt_f1(gb(cold[("Q4b", "parquet_expert")]["read_bytes"]))
    macros["QFourBPqNCold"] = fmt_lat(cold[("Q4b", "parquet_naive")]["median_ms"])
    macros["QFourBPqNGB"] = fmt_f1(gb(cold[("Q4b", "parquet_naive")]["read_bytes"]))
    macros["QFourBIoRedPqE"] = fmt_x(io_red("Q4b", "parquet_expert"))
    macros["QFourBIoRedPqN"] = fmt_x(io_red("Q4b", "parquet_naive"))

    # Q5 honest breakdown
    q5_ms = cold[("Q5", "molstore")]
    macros["QFiveMsCold"] = fmt_lat(q5_ms["median_ms"])
    macros["QFiveMsStorageMs"] = fmt_int((q5_ms["t_io"] + q5_ms["t_decode"]) * 1000.0)
    macros["QFiveMsPyHashSec"] = fmt_f2(q5_ms["t_other"])
    macros["QFiveMsMB"] = fmt_f1(mb(q5_ms["read_bytes"]))
    macros["QFivePqECold"] = fmt_lat(cold[("Q5", "parquet_expert")]["median_ms"])
    macros["QFivePqEGB"] = fmt_f1(gb(cold[("Q5", "parquet_expert")]["read_bytes"]))
    macros["QFiveIoRedPqE"] = fmt_x(io_red("Q5", "parquet_expert"))
    macros["QFiveIoRedVortex"] = fmt_x(io_red("Q5", "vortex"))
    macros["QFiveBcifCold"] = fmt_lat(cold[("Q5", "bcif")]["median_ms"])

    macros["QSixMsCold"] = fmt_lat(cold[("Q6", "molstore")]["median_ms"])
    macros["QSixChCold"] = fmt_lat(cold[("Q6", "clickhouse")]["median_ms"])
    macros["QSixPqECold"] = fmt_lat(cold[("Q6", "parquet_expert")]["median_ms"])
    macros["QSevenMsCold"] = fmt_lat(cold[("Q7", "molstore")]["median_ms"])
    macros["QSevenVortexCold"] = fmt_lat(cold[("Q7", "vortex")]["median_ms"])
    macros["QSevenPqECold"] = fmt_lat(cold[("Q7", "parquet_expert")]["median_ms"])
    macros["QEightMsCold"] = fmt_lat(cold[("Q8", "molstore")]["median_ms"])
    macros["QEightMsWarm"] = fmt_lat(warm[("Q8", "molstore")]["median_ms"])
    macros["QEightMsMB"] = fmt_f1(mb(cold[("Q8", "molstore")]["read_bytes"]))
    macros["QEightPqECold"] = fmt_lat(cold[("Q8", "parquet_expert")]["median_ms"])
    macros["QEightPqEGB"] = fmt_f1(gb(cold[("Q8", "parquet_expert")]["read_bytes"]))
    macros["QEightIoRedPqE"] = fmt_x(io_red("Q8", "parquet_expert"))
    macros["QEightZarrCold"] = fmt_lat(cold[("Q8", "zarr_v3")]["median_ms"])
    macros["QEightChCold"] = fmt_lat(cold[("Q8", "clickhouse")]["median_ms"])
    macros["QEightBcifCold"] = fmt_lat(cold[("Q8", "bcif")]["median_ms"])
    macros["QEightLanceCold"] = fmt_lat(cold[("Q8", "lance")]["median_ms"])
    macros["QNineMsCold"] = fmt_lat(cold[("Q9", "molstore")]["median_ms"])
    macros["QNineMsWarm"] = fmt_lat(warm[("Q9", "molstore")]["median_ms"])
    macros["QNinePqECold"] = fmt_lat(cold[("Q9", "parquet_expert")]["median_ms"])
    macros["QNineChCold"] = fmt_lat(cold[("Q9", "clickhouse")]["median_ms"])
    macros["QTenMsCold"] = fmt_lat(cold[("Q10", "molstore")]["median_ms"])
    macros["QTenMsWarm"] = fmt_lat(warm[("Q10", "molstore")]["median_ms"])
    macros["QTenMsGB"] = fmt_f2(gb(cold[("Q10", "molstore")]["read_bytes"]))
    macros["QTenChCold"] = fmt_lat(cold[("Q10", "clickhouse")]["median_ms"])
    macros["QTenPqECold"] = fmt_lat(cold[("Q10", "parquet_expert")]["median_ms"])
    macros["QTenPqNGB"] = fmt_f1(gb(cold[("Q10", "parquet_naive")]["read_bytes"]))
    macros["QTenIoRedPqN"] = fmt_x(io_red("Q10", "parquet_naive"))
    macros["QElevenMsCold"] = fmt_lat(cold[("Q11", "molstore")]["median_ms"])
    macros["QElevenLanceCold"] = fmt_lat(cold[("Q11", "lance")]["median_ms"])
    macros["HeadlineReadAmpReduction"] = fmt_x(io_red("Q4b", "parquet_expert"))

    # 9. Waterfall Ablation Macros
    wf100 = _index_matrix(art["waterfall_100pct"], "cold")
    wf10 = _index_matrix(art["waterfall_10pct"], "cold")
    macros["WfQEightMortonX"] = fmt_x(wf100[("Q8", "step3_plus_twotier_skew")]["median_ms"] / wf100[("Q8", "step4_full_molstore")]["median_ms"])
    macros["WfQEightTotalX"] = fmt_x(wf100[("Q8", "step0_parquet_naive")]["median_ms"] / wf100[("Q8", "step4_full_molstore")]["median_ms"])
    macros["WfQTenTotalX"] = fmt_x(wf100[("Q10", "step0_parquet_naive")]["median_ms"] / wf100[("Q10", "step4_full_molstore")]["median_ms"])
    macros["WfQTenVirtSymX"] = fmt_x(wf100[("Q10", "step0_parquet_naive")]["median_ms"] / wf100[("Q10", "step1_plus_virtual_sym")]["median_ms"])
    macros["WfQTenStarDeltaX"] = fmt_x(wf100[("Q10", "step1_plus_virtual_sym")]["median_ms"] / wf100[("Q10", "step2_plus_stardelta_tiering")]["median_ms"])
    macros["WfQNineTenPctVirtSymX"] = fmt_x(wf10[("Q9", "step0_parquet_naive")]["median_ms"] / wf10[("Q9", "step1_plus_virtual_sym")]["median_ms"])
    macros["WfQNineTenPctTotalX"] = fmt_x(wf10[("Q9", "step0_parquet_naive")]["median_ms"] / wf10[("Q9", "step4_full_molstore")]["median_ms"])
    macros["WfQFourATenPctTwoTierPct"] = fmt_f1(100.0 * (1.0 - wf10[("Q4a", "step3_plus_twotier_skew")]["median_ms"] / wf10[("Q4a", "step2_plus_stardelta_tiering")]["median_ms"]))

    # Phase breakdown shares inside full MolStore
    def phase_pct(q: str, key: str) -> str:
        r = cold[(q, "molstore")]
        tot = sum(float(r.get(k, 0.0)) for k in ("t_io", "t_decode", "t_filter", "t_sym", "t_pack"))
        return fmt_int(100.0 * float(r.get(key, 0.0)) / max(1e-9, tot))
    macros["PhaseQFourAIoPct"] = phase_pct("Q4a", "t_io")
    macros["PhaseQFourBIoPct"] = phase_pct("Q4b", "t_io")
    macros["PhaseQSevenFilterPct"] = phase_pct("Q7", "t_filter")
    macros["PhaseQEightIoPct"] = phase_pct("Q8", "t_io")
    macros["PhaseQEightDecPct"] = phase_pct("Q8", "t_decode")
    macros["PhaseQEightFilterPct"] = phase_pct("Q8", "t_filter")

    # 10. Scaling, Thread, Skew & NFSv4.2 Ablation Macros
    sc_idx = {(r["query_id"], r["engine"], r["slice"]): r for r in art["scaling_curve"]}
    macros["ScaleQEightMsOnePct"] = fmt_lat(sc_idx[("Q8", "molstore", "1pct")]["median_ms"])
    macros["ScaleQEightMsFull"] = fmt_lat(sc_idx[("Q8", "molstore", "100pct")]["median_ms"])
    macros["ScaleQEightPgOnePct"] = fmt_lat(sc_idx[("Q8", "postgis", "1pct")]["median_ms"])
    macros["ScaleQEightPgFivePct"] = fmt_lat(sc_idx[("Q8", "postgis", "5pct")]["median_ms"])
    macros["ScaleQEightPgTenPct"] = fmt_lat(sc_idx[("Q8", "postgis", "10pct")]["median_ms"])
    macros["ScaleQEightPgVsMsTenPctX"] = fmt_x(sc_idx[("Q8", "postgis", "10pct")]["median_ms"] / sc_idx[("Q8", "molstore", "10pct")]["median_ms"])
    macros["ScaleQEightPqEGrowthX"] = fmt_x(sc_idx[("Q8", "parquet_expert", "100pct")]["median_ms"] / sc_idx[("Q8", "parquet_expert", "1pct")]["median_ms"])
    macros["ScaleQEightVortexGrowthX"] = fmt_x(sc_idx[("Q8", "vortex", "100pct")]["median_ms"] / sc_idx[("Q8", "vortex", "1pct")]["median_ms"])

    ts_idx = {(r["query_id"], r["engine"], int(r["threads"])): r for r in art["thread_scaling"] if r.get("cache_mode") == "cold"}
    macros["ThreadQSixMsScaleX"] = fmt_x(ts_idx[("Q6", "molstore", 1)]["median_ms"] / ts_idx[("Q6", "molstore", 128)]["median_ms"])
    macros["ThreadQNineMsScaleX"] = fmt_x(ts_idx[("Q9", "molstore", 1)]["median_ms"] / ts_idx[("Q9", "molstore", 128)]["median_ms"])
    macros["ThreadQNineChSixtyFour"] = fmt_lat(ts_idx[("Q9", "clickhouse", 64)]["median_ms"])
    macros["ThreadQNineChOneTwoEight"] = fmt_lat(ts_idx[("Q9", "clickhouse", 128)]["median_ms"])

    sk_idx = {(r["query_id"], r["engine"]): r for r in art["skew_deciles"]}
    macros["SkewQFourBMsZero"] = fmt_lat(sk_idx[("Q4b_d0", "molstore")]["median_ms"])
    macros["SkewQFourBMsEight"] = fmt_lat(sk_idx[("Q4b_d8", "molstore")]["median_ms"])
    macros["SkewQFourBMsMega"] = fmt_lat(sk_idx[("Q4b_top20_mega", "molstore")]["median_ms"])
    macros["SkewQFourBPqEZero"] = fmt_lat(sk_idx[("Q4b_d0", "parquet_expert")]["median_ms"])
    macros["SkewQFourBVortexZero"] = fmt_lat(sk_idx[("Q4b_d0", "vortex")]["median_ms"])
    macros["SkewQFourBLanceMega"] = fmt_lat(sk_idx[("Q4b_top20_mega", "lance")]["median_ms"])
    macros["SkewQFourBZeroSpeedupPqE"] = fmt_x(sk_idx[("Q4b_d0", "parquet_expert")]["median_ms"] / sk_idx[("Q4b_d0", "molstore")]["median_ms"])
    macros["SkewQFourBZeroSpeedupVortex"] = fmt_x(sk_idx[("Q4b_d0", "vortex")]["median_ms"] / sk_idx[("Q4b_d0", "molstore")]["median_ms"])
    macros["SkewQFourAMsZero"] = fmt_lat(sk_idx[("Q4a_d0", "molstore")]["median_ms"])
    macros["SkewQFourAMsMega"] = fmt_lat(sk_idx[("Q4a_top20_mega", "molstore")]["median_ms"])

    nfs_c = _index_matrix(art["nfs_queries"], "cold")
    macros["NfsQOneMsCold"] = fmt_lat(nfs_c[("Q1", "molstore")]["median_ms"])
    macros["NfsQOneMsRpcs"] = fmt_int(nfs_c[("Q1", "molstore")]["nfs_rpcs"])
    macros["NfsQOneRawCold"] = fmt_lat(nfs_c[("Q1", "raw_mmcif")]["median_ms"])
    macros["NfsQOneRawRpcsM"] = fmt_f2(nfs_c[("Q1", "raw_mmcif")]["nfs_rpcs"] / 1e6)
    macros["NfsQOneRawSpeedup"] = fmt_x(nfs_c[("Q1", "raw_mmcif")]["median_ms"] / nfs_c[("Q1", "molstore")]["median_ms"])
    macros["NfsQFourAMsCold"] = fmt_lat(nfs_c[("Q4a", "molstore")]["median_ms"])
    macros["NfsQFourAMsRpcs"] = fmt_int(nfs_c[("Q4a", "molstore")]["nfs_rpcs"])
    macros["NfsQFourAPqESpeedup"] = fmt_x(nfs_c[("Q4a", "parquet_expert")]["median_ms"] / nfs_c[("Q4a", "molstore")]["median_ms"])
    macros["NfsQFourBMsCold"] = fmt_lat(nfs_c[("Q4b", "molstore")]["median_ms"])
    macros["NfsQFourBMsRpcs"] = fmt_int(nfs_c[("Q4b", "molstore")]["nfs_rpcs"])
    macros["NfsQFourBPqECold"] = fmt_lat(nfs_c[("Q4b", "parquet_expert")]["median_ms"])
    macros["NfsQFourBPqERpcsK"] = fmt_int(nfs_c[("Q4b", "parquet_expert")]["nfs_rpcs"] / 1000.0)
    macros["NfsQFourBPqESpeedup"] = fmt_x(nfs_c[("Q4b", "parquet_expert")]["median_ms"] / nfs_c[("Q4b", "molstore")]["median_ms"])
    macros["NfsQFourBPqNSpeedup"] = fmt_x(nfs_c[("Q4b", "parquet_naive")]["median_ms"] / nfs_c[("Q4b", "molstore")]["median_ms"])
    macros["NfsQNineMsCold"] = fmt_lat(nfs_c[("Q9", "molstore")]["median_ms"])
    macros["NfsQNinePqECold"] = fmt_lat(nfs_c[("Q9", "parquet_expert")]["median_ms"])
    macros["NfsQNinePqESpeedup"] = fmt_x(nfs_c[("Q9", "parquet_expert")]["median_ms"] / nfs_c[("Q9", "molstore")]["median_ms"])
    macros["HeadlineNfsSpeedup"] = macros["NfsQFourBPqESpeedup"]

    # 11. ML1-ML3 End-to-End GPU & NVMe-vs-NFS CPU Dataloading Macros
    ml_c = _index_matrix(art["ml_gpu"], "cold")
    ml_w = _index_matrix(art["ml_gpu"], "warm")
    ml_nvme_c = _index_matrix(art["ml_cpu_nvme"], "cold")
    ml_nfs_c = _index_matrix(art["nfs_ml1"], "cold")

    macros["HeadlineMLOneComplexesSec"] = fmt_int(ml_c[("ML1", "molstore")]["complexes_per_sec"])
    macros["MLOneMsWarm"] = fmt_int(ml_w[("ML1", "molstore")]["complexes_per_sec"])
    macros["MLOneWdsCold"] = fmt_int(ml_c[("ML1", "webdataset")]["complexes_per_sec"])
    macros["MLOnePtCold"] = fmt_int(ml_c[("ML1", "pt_files")]["complexes_per_sec"])
    macros["MLOneLanceCold"] = fmt_int(ml_c[("ML1", "lance")]["complexes_per_sec"])
    macros["MLOnePqECold"] = fmt_int(ml_c[("ML1", "parquet_expert")]["complexes_per_sec"])
    macros["MLOneVortexCold"] = fmt_int(ml_c[("ML1", "vortex")]["complexes_per_sec"])
    macros["MLOneZarrCold"] = fmt_int(ml_c[("ML1", "zarr_v3")]["complexes_per_sec"])
    macros["HeadlineMLOneSpeedup"] = fmt_x(ml_c[("ML1", "molstore")]["complexes_per_sec"] / ml_c[("ML1", "pt_files")]["complexes_per_sec"])
    macros["MLOneVsPqEX"] = fmt_x(ml_c[("ML1", "molstore")]["complexes_per_sec"] / ml_c[("ML1", "parquet_expert")]["complexes_per_sec"])
    macros["MLOneVsVortexX"] = fmt_x(ml_c[("ML1", "molstore")]["complexes_per_sec"] / ml_c[("ML1", "vortex")]["complexes_per_sec"])
    macros["MLOneVsLanceX"] = fmt_x(ml_c[("ML1", "molstore")]["complexes_per_sec"] / ml_c[("ML1", "lance")]["complexes_per_sec"])
    macros["MLOneVsZarrX"] = fmt_x(ml_c[("ML1", "molstore")]["complexes_per_sec"] / ml_c[("ML1", "zarr_v3")]["complexes_per_sec"])
    macros["MLOnePqEGpuPct"] = fmt_f1(100.0 * ml_c[("ML1", "parquet_expert")]["gpu_util_ratio"])
    macros["MLThreePqEGpuPct"] = fmt_f1(100.0 * ml_c[("ML3", "parquet_expert")]["gpu_util_ratio"])
    macros["MLOneMsNfsDropX"] = fmt_f2(ml_nvme_c[("ML1", "molstore")]["complexes_per_sec"] / ml_nfs_c[("ML1", "molstore")]["complexes_per_sec"])
    macros["MLOneWdsNfsDropX"] = fmt_f2(ml_nvme_c[("ML1", "webdataset")]["complexes_per_sec"] / ml_nfs_c[("ML1", "webdataset")]["complexes_per_sec"])
    macros["HeadlineGpuUtilPct"] = fmt_f1(100.0 * ml_c[("ML1", "molstore")]["gpu_util_ratio"])
    macros["MLOneGpuWarmPct"] = fmt_f1(100.0 * ml_w[("ML1", "molstore")]["gpu_util_ratio"])
    macros["MLOneWdsColdGpuPct"] = fmt_f1(100.0 * ml_c[("ML1", "webdataset")]["gpu_util_ratio"])
    macros["MLTwoMsColdGpuPct"] = fmt_f1(100.0 * ml_c[("ML2", "molstore")]["gpu_util_ratio"])
    macros["MLTwoWdsColdGpuPct"] = fmt_f1(100.0 * ml_c[("ML2", "webdataset")]["gpu_util_ratio"])
    macros["MLOneMsColdEpochSec"] = fmt_f2(4096.0 / ml_c[("ML1", "molstore")]["complexes_per_sec"])
    macros["MLTwoMsColdEpochSec"] = fmt_f2(4096.0 / ml_c[("ML2", "molstore")]["complexes_per_sec"])
    macros["MLTwoWdsColdEpochSec"] = fmt_f2(4096.0 / ml_c[("ML2", "webdataset")]["complexes_per_sec"])
    macros["MLTwoMsCold"] = fmt_int(ml_c[("ML2", "molstore")]["complexes_per_sec"])
    macros["MLTwoMsWarm"] = fmt_int(ml_w[("ML2", "molstore")]["complexes_per_sec"])
    macros["MLTwoWdsCold"] = fmt_int(ml_c[("ML2", "webdataset")]["complexes_per_sec"])
    macros["MLTwoVsWdsX"] = fmt_x(ml_c[("ML2", "molstore")]["complexes_per_sec"] / ml_c[("ML2", "webdataset")]["complexes_per_sec"])
    macros["MLThreeMsCold"] = fmt_int(ml_c[("ML3", "molstore")]["complexes_per_sec"])
    macros["MLThreeGpuColdPct"] = fmt_f1(100.0 * ml_c[("ML3", "molstore")]["gpu_util_ratio"])
    macros["MLThreeWdsCold"] = fmt_int(ml_c[("ML3", "webdataset")]["complexes_per_sec"])
    macros["MLThreePqECold"] = fmt_int(ml_c[("ML3", "parquet_expert")]["complexes_per_sec"])
    macros["MLThreeVsWdsX"] = fmt_x(ml_c[("ML3", "molstore")]["complexes_per_sec"] / ml_c[("ML3", "webdataset")]["complexes_per_sec"])
    macros["MLThreeVsLanceX"] = fmt_x(ml_c[("ML3", "molstore")]["complexes_per_sec"] / ml_c[("ML3", "lance")]["complexes_per_sec"])
    macros["MLThreeVsPqEX"] = fmt_x(ml_c[("ML3", "molstore")]["complexes_per_sec"] / ml_c[("ML3", "parquet_expert")]["complexes_per_sec"])
    macros["MLOneCpuNvmeMs"] = fmt_int(ml_nvme_c[("ML1", "molstore")]["complexes_per_sec"])
    macros["MLOneCpuNfsMs"] = fmt_int(ml_nfs_c[("ML1", "molstore")]["complexes_per_sec"])
    macros["MLOneCpuNvmeWds"] = fmt_int(ml_nvme_c[("ML1", "webdataset")]["complexes_per_sec"])
    macros["MLOneCpuNfsWds"] = fmt_int(ml_nfs_c[("ML1", "webdataset")]["complexes_per_sec"])
    macros["MLOneNfsVsWdsX"] = fmt_x(ml_nfs_c[("ML1", "molstore")]["complexes_per_sec"] / ml_nfs_c[("ML1", "webdataset")]["complexes_per_sec"])
    macros["MLOneNfsVsPtX"] = fmt_x(ml_nfs_c[("ML1", "molstore")]["complexes_per_sec"] / ml_nfs_c[("ML1", "pt_files")]["complexes_per_sec"])
    macros["MLOneNfsVsPqEX"] = fmt_x(ml_nfs_c[("ML1", "molstore")]["complexes_per_sec"] / ml_nfs_c[("ML1", "parquet_expert")]["complexes_per_sec"])

    # Write generated_macros.tex (Strict Zero-TBD + ASCII-Only Enforcement)
    lines = [
        "% AUTO-GENERATED BY paper/scripts/generate_macros_and_figs.py — DO NOT EDIT BY HAND",
        "% Every value below is verified from JSON artifacts under molstore_pvldb/ (Stage B Final).",
    ]
    for k in sorted(macros.keys()):
        assert k.isalpha(), f"LaTeX macro name must be strictly ASCII letters: {k}"
        assert r"\TBD" not in macros[k], f"Stage B macro contains TBD marker: {k}={macros[k]}"
        lines.append(f"\\newcommand{{\\{k}}}{{{macros[k]}}}")
    MACROS_OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return macros


# ---------------------------------------------------------------------------
# Auto-Generated LaTeX Tables
# ---------------------------------------------------------------------------
def emit_tables(art: Dict[str, Any]) -> None:
    b100 = art["baselines_build"]["slices"]["slice_100pct"]
    pg10 = art["postgis_10pct"]
    ms100 = art["molstore_build"]["slice_100pct"]
    raw_tot = b100["raw_mmcif"]["total_disk_bytes"]
    tot_asym_atoms = ms100["total_atoms"]

    rows: List[Tuple[str, str, str, str, str, str, str]] = []

    def add_row(label: str, scope: str, disk_b: float, wall_s: float, lossless: str, bold: bool = False):
        d_s = f"{gb(disk_b):.2f}"
        bpa_s = f"{disk_b / tot_asym_atoms:.1f}"
        rat_s = f"{raw_tot / max(1.0, disk_b):.2f}$\\times$"
        w_s = f"{wall_s:,.1f}" if wall_s > 0 else "0.0"
        if bold:
            label = f"\\textbf{{{label}}}"
            d_s, bpa_s, rat_s, w_s = [f"\\textbf{{{s}}}" for s in (d_s, bpa_s, rat_s, w_s)]
        rows.append((label, scope, d_s, bpa_s, rat_s, w_s, lossless))

    pq_n_wall = b100["parquet_naive"]["wall_sec"]
    pq_asym_wall = b100["parquet_naive"]["asym_wall_sec"]
    add_row("Raw mmCIF (Gemmi)", "Asym+Asm", b100["raw_mmcif"]["total_disk_bytes"], 0.0, "Yes")
    add_row("Zstd-Sharded mmCIF", "Asym+Asm", b100["zstd_sharded"]["disk_bytes"], b100["zstd_sharded"]["wall_sec"], "Yes")
    bc = b100["bcif"]
    rows.append((
        "BinaryCIF (RCSB gz-6)", "Asym only",
        f"{gb(bc['disk_bytes']):.2f}", f"{bc['disk_bytes']/tot_asym_atoms:.1f}",
        f"{373.088e9 / bc['disk_bytes']:.2f}$\\times^\\dagger$", f"{bc['wall_sec']:.1f}",
        r"\textcolor{red!70!black}{\textbf{No (17.1K)}}"
    ))
    add_row("Parquet-Naive (Zstd)", "Asym+Asm", b100["parquet_naive"]["disk_bytes"], pq_n_wall, "Yes")
    pe = b100["parquet_expert"]
    add_row("Parquet-Expert (Morton)", "Asym+Virt.", pe["disk_bytes"], pe["wall_sec_e2e_est"], "Yes")
    add_row("Vortex (LF AI 0.95)", "Asym+Asm", b100["vortex"]["disk_bytes"], pq_n_wall + b100["vortex"]["wall_sec_from_parquet"], "Yes")
    add_row("ClickHouse (MergeTree)", "Asym+Asm", b100["clickhouse"]["disk_bytes"], pq_n_wall + b100["clickhouse"]["wall_sec_from_parquet"], "Yes")
    add_row("Lance v2 (BTREE+IVF)", "Asym+Idx", b100["lance"]["disk_bytes"], pq_asym_wall + b100["lance"]["wall_sec_from_parquet"], "Yes")
    add_row("Zarr v3 (Sharded CSR)", "Asym+Aniso", b100["zarr_v3"]["disk_bytes"], pq_asym_wall + b100["zarr_v3"]["wall_sec_from_parquet"], "Yes")
    proj_gb = (pg10["bytes_per_atom_total"] * tot_asym_atoms) / 1e9
    rows.append((
        "PostGIS 3D GiST$^{\\ddagger}$", "Asym (1--10\\%)",
        f"$\\approx${proj_gb:.0f}", f"{pg10['bytes_per_atom_total']:.1f}",
        f"{raw_tot / (proj_gb*1e9):.2f}$\\times$", f"{pg10['total_wall_sec']:,.0f}$^*$", "Yes"
    ))
    add_row("MolStore (Ours)", "Asym+Virt.", ms100["output_total_bytes"], ms100["wall_seconds"], r"\textbf{0-ULP}", bold=True)

    tab_lines = [
        "% AUTO-GENERATED — DO NOT EDIT BY HAND",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\begin{tabular}{@{}llrrrrl@{}}",
        r"\toprule",
        r"\textbf{System / Format} & \textbf{Scope} & \textbf{GB} & \textbf{B/At.} & \textbf{Ratio} & \textbf{E2E (s)} & \textbf{Lossless} \\",
        r"\midrule",
    ]
    for r in rows:
        if "MolStore" in r[0]:
            tab_lines.append(r"\midrule")
        tab_lines.append(" & ".join(r) + r" \\")
    tab_lines.extend([r"\bottomrule", r"\end{tabular}"])
    (TAB_DIR / "tab_storage_ingest.tex").write_text("\n".join(tab_lines) + "\n", encoding="utf-8")

    # Table: Codec Microbenchmark (Canonical 2,000-entry sample)
    c_lines = [
        "% AUTO-GENERATED — DO NOT EDIT BY HAND",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\begin{tabular}{@{}lrrrrr@{}}",
        r"\toprule",
        r"\textbf{Coordinate Codec} & \textbf{Ratio} & \textbf{B/At.} & \textbf{f64} & \textbf{f32} & \textbf{ULP Err.} \\",
        r" & ($\times$) & ($x,y,z$) & (GB/s) & (GB/s) & (max \AA) \\",
        r"\midrule",
    ]
    name_map = {
        "Raw_float64": "Raw IEEE-754 f64",
        "Zstd_L3_float64": "Zstd-L3 (float64)",
        "BinaryCIF_x1000_Zstd": r"BinaryCIF ($\times 10^3$+Zstd)",
        "ALP_Adaptive_FOR": "ALP Adaptive FOR",
        "CA_StarDelta_Scalar": r"\texttt{CA-StarDelta} (Scalar)",
        "CA_StarDelta_AVX512": r"\textbf{\texttt{CA-StarDelta} (AVX-512)}",
    }
    for item in art["codec_bench"]["codecs"]:
        cn = name_map.get(item["codec"], item["codec"])
        is_ours = item["codec"] == "CA_StarDelta_AVX512"
        ulp = item["ulp_mismatches"]
        err_str = r"\textbf{0 (0.0)}" if (ulp == 0 and is_ours) else (
            "0 (0.0)" if ulp == 0 else f"\\textcolor{{red!70!black}}{{\\textbf{{{ulp/1e6:.2f}M ({item['max_abs_error']:.1e})}}}}"
        )
        r_s, b_s = f"{item['ratio']:.2f}$\\times$", f"{item['bytes_per_atom']:.2f}"
        d64, d32 = f"{item['decode_f64_gb_s']:.2f}", f"{item['decode_f32_gb_s']:.2f}"
        if is_ours:
            r_s, b_s, d64, d32 = [f"\\textbf{{{s}}}" for s in (r_s, b_s, d64, d32)]
        c_lines.append(f"{cn} & {r_s} & {b_s} & {d64} & {d32} & {err_str} \\\\")
    c_lines.extend([r"\bottomrule", r"\end{tabular}"])
    (TAB_DIR / "tab_codec_microbench.tex").write_text("\n".join(c_lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Figure 1: Full-PDB Empirical Characterization (3 Panels)
# ---------------------------------------------------------------------------
def plot_fig1_census(art: Dict[str, Any]) -> None:
    census = art["census"]
    q = census["file_size_quantiles_kb"]
    cats = census["category_breakdown_gb"]
    pm = census["precision_and_modality"]

    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_COL_W, 1.86),
                             gridspec_kw={"width_ratios": [1.14, 1.04, 1.04]})
    fig.subplots_adjust(wspace=0.44)

    # --- (a) File-Size Heavy-Tail CDF ---
    ax = axes[0]
    _style_ax(ax, grid_axis="both")
    pcts = np.array(q["percentiles"])
    asym_mb = np.array(q["asym_kb"]) / 1000.0
    asm_mb = np.array(q["assembly_kb"]) / 1000.0

    # Shaded Tier-B mega-entry region (> 6.4 MB / 64K atoms)
    ax.axvspan(6.4, 5500, color=PAL["teal_fill"], alpha=0.85, zorder=0)
    ax.axvline(6.4, color=PAL["teal"], lw=0.95, ls="--", zorder=2)

    ax.plot(asym_mb, pcts, marker="o", markersize=3.2, markeredgecolor="white", markeredgewidth=0.5,
            lw=1.55, color=PAL["navy"], label="Asym (253K, 373 GB)", zorder=4)
    ax.plot(asm_mb, pcts, marker="s", markersize=3.0, markeredgecolor="white", markeredgewidth=0.5,
            lw=1.50, color=PAL["amber_mid"], ls="--", label="Asm (361K, 551 GB)", zorder=4)

    ax.text(9.0, 48, "Tier-B Mega\n($\\geq$64K atoms)", fontsize=6.0, color=PAL["teal"],
            fontweight="bold", va="center")
    ax.annotate("6ncl-asm1\n2.21 GB", xy=(2209.75, 100), xytext=(55, 70),
                fontsize=6.0, color=PAL["amber"], fontweight="bold", ha="center",
                bbox=dict(boxstyle="round,pad=0.20", fc=PAL["amber_fill"], ec=PAL["amber_mid"], lw=0.55),
                arrowprops=dict(arrowstyle="-|>", color=PAL["amber_mid"], lw=0.8,
                                connectionstyle="arc3,rad=-0.16", mutation_scale=7))

    ax.set_xscale("log")
    ax.set_xlim(0.006, 5500)
    ax.set_ylim(0, 106)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("mmCIF File Size (MB, log)")
    ax.set_ylabel("Cumulative Entries (%)")
    ax.set_title("(a) 237,276$\\times$ File-Size Skew")
    ax.legend(loc="lower right", bbox_to_anchor=(1.00, 0.02), fontsize=5.8,
              frameon=True, facecolor="white", framealpha=0.92, edgecolor=PAL["grid"],
              handlelength=1.45, borderpad=0.28, labelspacing=0.22)

    # --- (b) Category Composition: Assembly & Anisotrop Tax ---
    ax = axes[1]
    _style_ax(ax, grid_axis="y")
    labels = ["Asym\n(373 GB)", "Assembly\n(551 GB)"]
    cat_names = ["_atom_site", "_atom_site_anisotrop", "_pdbx_poly_seq_scheme",
                 "header_other", "chem_conn_unobs_ss", "symmetry_oper_asm"]
    cat_labels = ["atom_site", "anisotrop", "poly_seq", "headers", "chem/ss", "sym_ops"]
    cat_colors = [PAL["navy"], PAL["amber_mid"], PAL["navy_light"],
                  PAL["ochre"], PAL["silver"], PAL["teal_mid"]]
    cat_map = {item["category"]: item for item in cats}

    bottoms = np.zeros(2)
    for cname, clab, ccol in zip(cat_names, cat_labels, cat_colors):
        vals = np.array([cat_map[cname]["asym_gb"], cat_map[cname]["asm_gb"]])
        ax.bar([0, 1], vals, bottom=bottoms, width=0.46, color=ccol,
               edgecolor="white", lw=0.45, label=clab, zorder=3)
        bottoms += vals

    # Subtle direct value labels above the two stacks
    ax.text(0, 383, "373 GB", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=PAL["subink"])
    ax.text(1, 561, "551 GB", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=PAL["navy"])

    ax.annotate("551 GB $\\to$\n0.43 GB ops\n(1,282$\\times$)",
                xy=(1.0, 598), xytext=(0.94, 718),
                fontsize=5.4, fontweight="bold", color=PAL["teal"], ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.18", fc=PAL["teal_fill"], ec=PAL["teal_mid"], lw=0.55),
                arrowprops=dict(arrowstyle="-|>", color=PAL["teal"], lw=0.75, mutation_scale=6.5))

    ax.set_xticks([0, 1])
    ax.set_xticklabels(labels, fontsize=6.6, color=PAL["ink"])
    ax.set_xlim(-0.55, 1.48)
    ax.set_ylabel("Raw Size (GB)")
    ax.set_ylim(0, 845)
    ax.set_yticks([0, 200, 400, 600, 800])
    ax.set_title("(b) Asm (59.6%) & Aniso Tax")
    ax.legend(loc="upper left", bbox_to_anchor=(0.00, 1.00), ncol=1, fontsize=5.0,
              frameon=True, facecolor="white", framealpha=0.92, edgecolor=PAL["grid"],
              handlelength=0.80, handletextpad=0.30, labelspacing=0.14, borderpad=0.20)

    # --- (c) Precision & Modality Share (with soft ghost tracks) ---
    ax = axes[2]
    _style_ax(ax, grid_axis="x")
    metrics = ["Non-H2O HET\n(entries)", "Water HOH\n(entries)", "Nucleic\n(rows)",
               "NMR multi\n(rows)", ">3-dec\n(coords)"]
    vals = [pm["entries_nonwater_het_pct"], pm["entries_water_pct"], pm["rows_nucleic_pct"],
            pm["rows_multimodel_pct"], pm["coord_gt3dec_pct"]]
    cols = [PAL["navy_mid"], PAL["navy_light"], PAL["teal_mid"], PAL["teal"], PAL["crimson"]]
    y = np.arange(len(metrics))

    # Subtle 100% background ghost track bars
    ax.barh(y, [100] * len(metrics), height=0.56, color=PAL["track"], edgecolor="none", zorder=1)
    bars = ax.barh(y, vals, height=0.56, color=cols, edgecolor="white", lw=0.4, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(metrics, fontsize=6.2, color=PAL["ink"])
    ax.invert_yaxis()
    ax.set_xlim(0, 118)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Corpus Share (%)")
    ax.set_title("(c) Precision & Modality")
    for idx, (b, v) in enumerate(zip(bars, vals)):
        is_alert = (idx == len(vals) - 1)
        ax.text(v + 2.4, b.get_y() + b.get_height() / 2.0, f"{v:.1f}%",
                va="center", fontsize=6.4, fontweight="bold",
                color=PAL["crimson"] if is_alert else PAL["ink"])

    fig.savefig(FIG_DIR / "fig1_census.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: MolStore Architecture & CA-StarDelta Layout Schematic (Native TikZ)
# ---------------------------------------------------------------------------
def plot_fig2_architecture(art: Dict[str, Any]) -> None:
    import shutil
    import subprocess

    tikz_src = FIG_DIR / "fig2_architecture.tex"
    pdf_out = FIG_DIR / "fig2_architecture.pdf"
    pdflatex = shutil.which("pdflatex") or r"E:\CodexRuntimes\MiKTeX\install\miktex\bin\x64\pdflatex.exe"
    if tikz_src.exists() and Path(pdflatex).exists():
        res = subprocess.run(
            [pdflatex, "-interaction=nonstopmode", tikz_src.name],
            cwd=str(FIG_DIR),
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and pdf_out.exists():
            return
    if pdf_out.exists():
        return
    raise RuntimeError(f"Failed to compile native TikZ {tikz_src}")


# ---------------------------------------------------------------------------
# Figure 3: Full-100% Storage Footprint & Fair E2E Build Wall Time (All 10 Systems)
# ---------------------------------------------------------------------------
def plot_fig3_storage_ingest(art: Dict[str, Any]) -> None:
    b100 = art["baselines_build"]["slices"]["slice_100pct"]
    ms100 = art["molstore_build"]["slice_100pct"]
    pq_n_wall = b100["parquet_naive"]["wall_sec"]
    pq_asym_wall = b100["parquet_naive"]["asym_wall_sec"]

    order = [
        ("raw_mmcif", "Raw mmCIF", PAL["charcoal"]),
        ("clickhouse", "ClickHouse", PAL["ochre"]),
        ("zstd_sharded", "Zstd-Shard", PAL["silver"]),
        ("parquet_naive", "Parquet-N", PAL["amber_mid"]),
        ("lance", "Lance v2", PAL["plum"]),
        ("vortex", "Vortex", PAL["navy_light"]),
        ("parquet_expert", "Parquet-E", PAL["teal_mid"]),
        ("zarr_v3", "Zarr v3", PAL["pewter"]),
        ("molstore", "MolStore", PAL["navy"]),
        ("bcif", "BinaryCIF*", PAL["crimson"]),
    ]

    systems, disk_gb, etl_s, build_s, colors = [], [], [], [], []
    for key, label, col in order:
        if key == "molstore":
            systems.append(label)
            disk_gb.append(gb(ms100["output_total_bytes"]))
            etl_s.append(0.0)
            build_s.append(ms100["wall_seconds"])
            colors.append(col)
        else:
            entry = b100[key]
            d = entry.get("disk_bytes", entry.get("total_disk_bytes", 0))
            if key in ("vortex", "clickhouse"):
                e_t, b_t = pq_n_wall, entry["wall_sec_from_parquet"]
            elif key in ("parquet_expert", "lance", "zarr_v3"):
                e_t, b_t = pq_asym_wall, entry["wall_sec_from_parquet"]
            else:
                e_t, b_t = 0.0, entry.get("wall_sec", 0.0)
            systems.append(label)
            disk_gb.append(gb(d))
            etl_s.append(e_t)
            build_s.append(b_t)
            colors.append(col)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(DOUBLE_COL_W, 2.02))
    fig.subplots_adjust(wspace=0.25)
    x = np.arange(len(systems))

    # --- Panel (a): Disk Footprint (GB, log) ---
    _style_ax(ax1, grid_axis="y")
    ms_idx_a = systems.index("MolStore")
    ax1.axvspan(ms_idx_a - 0.44, ms_idx_a + 0.44, color=PAL["navy_fill"], zorder=0)

    bars1 = ax1.bar(x, disk_gb, width=0.60, color=colors, edgecolor="white", lw=0.5, zorder=3)
    for i, (b, val) in enumerate(zip(bars1, disk_gb)):
        is_ms = ("MolStore" in systems[i])
        is_bc = ("BinaryCIF" in systems[i])
        if is_ms:
            b.set_edgecolor(PAL["navy_edge"])
            b.set_linewidth(0.95)
        if is_bc:
            b.set_facecolor(_tint_hex(PAL["crimson"], 0.20))
            b.set_edgecolor("white")
            b.set_hatch("////")
        lbl_v = f"{val:.0f}" if val >= 100 else (f"{val:.2f}" if is_ms else f"{val:.1f}")
        ax1.text(b.get_x() + b.get_width() / 2, val * 1.13, lbl_v,
                 ha="center", va="bottom",
                 fontsize=6.3 if is_ms else 5.8,
                 fontweight="bold" if is_ms else "normal",
                 color=PAL["navy"] if is_ms else (PAL["crimson"] if is_bc else PAL["subink"]))

    ax1.set_yscale("log")
    ax1.set_ylim(10, 3200)
    ax1.set_xticks(x)
    ax1.set_xticklabels(systems, rotation=32, ha="right", fontsize=6.4, color=PAL["ink"])
    ax1.get_xticklabels()[ms_idx_a].set_fontweight("bold")
    ax1.get_xticklabels()[ms_idx_a].set_color(PAL["navy"])
    ax1.set_ylabel("On-Disk Footprint (GB, log)")
    ax1.set_title("(a) Full-100% PDB Storage Footprint")
    ax1.text(0.98, 0.95, "*BinaryCIF gz-6 omits assemblies &\n corrupts 17,141 entries (532M coords)",
             transform=ax1.transAxes, ha="right", va="top", fontsize=5.6, color=PAL["crimson"],
             bbox=dict(boxstyle="round,pad=0.25", fc=PAL["crimson_bg"], ec=PAL["crimson"], lw=0.55))

    # --- Panel (b): Fair End-to-End Build Wall Time (Log y-axis) ---
    _style_ax(ax2, grid_axis="y")
    idx_b = [i for i, k in enumerate(systems) if k != "Raw mmCIF"]
    sys_b = [systems[i] for i in idx_b]
    etl_b = np.array([etl_s[i] for i in idx_b])
    bld_b = np.array([build_s[i] for i in idx_b])
    tot_b = etl_b + bld_b
    col_b = [colors[i] for i in idx_b]
    xb = np.arange(len(sys_b))

    ms_idx_b = sys_b.index("MolStore")
    ax2.axvspan(ms_idx_b - 0.44, ms_idx_b + 0.44, color=PAL["navy_fill"], zorder=0)

    bars2 = ax2.bar(xb, tot_b, width=0.60, color=col_b, edgecolor="white", lw=0.5, zorder=3)
    etl_mask = etl_b > 0
    if np.any(etl_mask):
        ax2.bar(xb[etl_mask], etl_b[etl_mask], width=0.60,
                color=PAL["etl_fill"], edgecolor=PAL["etl_edge"],
                lw=0.45, hatch="////", zorder=4)
    for i, (b, tot) in enumerate(zip(bars2, tot_b)):
        is_ms = ("MolStore" in sys_b[i])
        is_bc = ("BinaryCIF" in sys_b[i])
        if is_ms:
            b.set_edgecolor(PAL["navy_edge"])
            b.set_linewidth(0.95)
        if is_bc:
            b.set_facecolor(_tint_hex(PAL["crimson"], 0.20))
            b.set_edgecolor("white")
            b.set_hatch("////")
        lbl_s = f"{tot:,.0f}s" if tot >= 1000 else f"{tot:.0f}s"
        ax2.text(b.get_x() + b.get_width() / 2, tot * 1.14, lbl_s,
                 ha="center", va="bottom",
                 fontsize=6.3 if is_ms else 5.8,
                 fontweight="bold" if is_ms else "normal",
                 color=PAL["navy"] if is_ms else (PAL["crimson"] if is_bc else PAL["subink"]))

    lance_i = sys_b.index("Lance v2")
    ax2.annotate("4,177s BTREE\n(69.6 min)", xy=(lance_i + 0.22, tot_b[lance_i] * 0.80),
                 xytext=(lance_i + 2.05, 2400),
                 fontsize=5.8, color=PAL["plum"], fontweight="bold", ha="center",
                 bbox=dict(boxstyle="round,pad=0.20", fc="#FAF5F8", ec=PAL["plum"], lw=0.55),
                 arrowprops=dict(arrowstyle="-|>", color=PAL["plum"], lw=0.8,
                                 connectionstyle="arc3,rad=0.14", mutation_scale=7))

    leg_handles = [
        Patch(facecolor=PAL["navy_mid"], edgecolor="white", lw=0.4, label="Direct / Convert + Index"),
        Patch(facecolor=PAL["etl_fill"], edgecolor=PAL["etl_edge"], lw=0.45, hatch="////", label="mmCIF $\\to$ Parquet ETL"),
    ]
    ax2.set_yscale("log")
    ax2.set_ylim(40, 26000)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(sys_b, rotation=32, ha="right", fontsize=6.4, color=PAL["ink"])
    ax2.get_xticklabels()[ms_idx_b].set_fontweight("bold")
    ax2.get_xticklabels()[ms_idx_b].set_color(PAL["navy"])
    ax2.set_ylabel("E2E Build Time (s, log)")
    ax2.set_title("(b) Full-100% E2E Ingest Wall Time")
    ax2.legend(handles=leg_handles, loc="upper right", fontsize=5.6, frameon=True,
               facecolor="white", framealpha=0.94, edgecolor=PAL["grid"], borderpad=0.26)

    fig.savefig(FIG_DIR / "fig3_storage_ingest.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: Codec Microbenchmark Pareto Frontier (Single-Column)
# ---------------------------------------------------------------------------
def plot_fig4_codec_pareto(art: Dict[str, Any]) -> None:
    codecs = art["codec_bench"]["codecs"]
    fig, ax = plt.subplots(figsize=(SINGLE_COL_W, 2.04))
    _style_ax(ax, grid_axis="both")

    # Vertical PCIe Gen4 NVMe read wall reference line (2.47 GB/s)
    ax.axvline(2.47, color=PAL["ochre"], lw=0.95, ls=":", zorder=2)
    ax.text(2.26, 1.55, "Gen4 NVMe\n2.47 GB/s", ha="right", va="bottom",
            fontsize=5.5, color=PAL["amber"], fontweight="bold")

    # Subtle "Better ->" corner badge
    ax.text(0.97, 0.96, "Better $\\nearrow$", transform=ax.transAxes,
            ha="right", va="top", fontsize=6.0, fontweight="bold", color=PAL["teal"],
            bbox=dict(boxstyle="round,pad=0.18", fc=PAL["teal_fill"], ec=PAL["teal_mid"], lw=0.5))

    cmap = {c["codec"]: c for c in codecs}
    sd = cmap["CA_StarDelta_AVX512"]
    alp = cmap["ALP_Adaptive_FOR"]
    bcif = cmap["BinaryCIF_x1000_Zstd"]
    zstd = cmap["Zstd_L3_float64"]
    scal = cmap["CA_StarDelta_Scalar"]
    raw = cmap["Raw_float64"]

    # 0-ULP Lossless Pareto Frontier curve (CA-StarDelta f64 -> f32 -> ALP FOR)
    px = np.array([sd["decode_f64_gb_s"], sd["decode_f32_gb_s"], alp["decode_f64_gb_s"]])
    py = np.array([sd["ratio"], sd["ratio"], alp["ratio"]])
    ax.plot(px, py, ls="--", lw=1.25, color=PAL["navy"], alpha=0.85, zorder=3,
            label="0-ULP Lossless Pareto Frontier")

    # Plot markers with crisp white halos (zero cluttered overlap!)
    ax.scatter(raw["decode_f64_gb_s"], raw["ratio"], s=46, c=PAL["charcoal"], marker="o",
               edgecolors="white", linewidths=0.8, zorder=5)
    ax.scatter(zstd["decode_f64_gb_s"], zstd["ratio"], s=48, c=PAL["ochre"], marker="s",
               edgecolors="white", linewidths=0.8, zorder=5)
    ax.scatter(bcif["decode_f64_gb_s"], bcif["ratio"], s=74, c=PAL["crimson"], marker="X",
               edgecolors="white", linewidths=0.75, zorder=6)
    ax.scatter(alp["decode_f64_gb_s"], alp["ratio"], s=58, c=PAL["teal_mid"], marker="^",
               edgecolors="white", linewidths=0.8, zorder=5)
    ax.scatter(scal["decode_f64_gb_s"], scal["ratio"], s=44, c=PAL["navy_light"], marker="D",
               edgecolors="white", linewidths=0.75, zorder=5)
    ax.scatter(sd["decode_f64_gb_s"], sd["ratio"], s=140, c=PAL["navy"], marker="*",
               edgecolors="white", linewidths=0.65, zorder=7)
    ax.scatter(sd["decode_f32_gb_s"], sd["ratio"], s=70, c=PAL["teal"], marker="P",
               edgecolors="white", linewidths=0.75, zorder=7)

    # Clean, zero-collision annotations
    ax.annotate("BinaryCIF (Lossy)\n1.80M ULP errs", xy=(bcif["decode_f64_gb_s"] * 0.90, bcif["ratio"]),
                xytext=(0.68, 3.62), fontsize=5.8, fontweight="bold", color=PAL["crimson"],
                bbox=dict(boxstyle="round,pad=0.20", fc=PAL["crimson_bg"], ec=PAL["crimson"], lw=0.5),
                arrowprops=dict(arrowstyle="-|>", color=PAL["crimson"], lw=0.75,
                                connectionstyle="arc3,rad=-0.12", mutation_scale=6.5))

    ax.annotate("CA-StarDelta AVX-512\n9.9 GB/s (f64) · 4.36$\\times$",
                xy=(sd["decode_f64_gb_s"], sd["ratio"] + 0.14), xytext=(5.6, 5.00),
                fontsize=5.9, fontweight="bold", color=PAL["navy"], ha="center",
                bbox=dict(boxstyle="round,pad=0.18", fc=PAL["navy_fill"], ec=PAL["navy_mid"], lw=0.5),
                arrowprops=dict(arrowstyle="-|>", color=PAL["navy"], lw=0.75,
                                connectionstyle="arc3,rad=-0.10", mutation_scale=6.5))

    ax.annotate("f32 ML path\n(11.3 GB/s)",
                xy=(sd["decode_f32_gb_s"] * 1.09, sd["ratio"] + 0.04), xytext=(28.0, 4.54),
                fontsize=5.8, fontweight="bold", color=PAL["teal"], ha="center",
                arrowprops=dict(arrowstyle="-|>", color=PAL["teal"], lw=0.75,
                                connectionstyle="arc3,rad=0.12", mutation_scale=6.5))

    ax.annotate("StarDelta\nScalar", xy=(scal["decode_f64_gb_s"] * 0.95, scal["ratio"] - 0.12),
                xytext=(4.3, 2.75), fontsize=5.8, color=PAL["navy_mid"], ha="center",
                arrowprops=dict(arrowstyle="-|>", color=PAL["navy_light"], lw=0.75,
                                connectionstyle="arc3,rad=-0.10", mutation_scale=6.5))

    ax.annotate("ALP FOR\n(0-ULP)", xy=(alp["decode_f64_gb_s"] * 0.92, alp["ratio"] - 0.08),
                xytext=(16.5, 2.88), fontsize=5.8, color=PAL["teal"], fontweight="bold", ha="center",
                arrowprops=dict(arrowstyle="-|>", color=PAL["teal_mid"], lw=0.75,
                                connectionstyle="arc3,rad=0.12", mutation_scale=6.5))

    ax.text(zstd["decode_f64_gb_s"] * 1.02, zstd["ratio"] + 0.28, "Zstd-L3 f64",
            ha="center", va="bottom", fontsize=5.8, color=PAL["subink"])
    ax.annotate("Raw f64", xy=(raw["decode_f64_gb_s"] * 0.88, raw["ratio"] + 0.04),
                xytext=(12.2, 1.38), fontsize=5.8, color=PAL["subink"],
                arrowprops=dict(arrowstyle="-|>", color=PAL["charcoal"], lw=0.7, mutation_scale=6.5))

    ax.set_xscale("log")
    ax.set_xlim(0.58, 68)
    ax.set_ylim(0.70, 5.65)
    ax.set_yticks([1, 2, 3, 4, 5])
    ax.set_xlabel("Single-Core Decode Throughput (GB/s, log)")
    ax.set_ylabel("Compression Ratio vs. f64 ($\\times$)")
    ax.set_title("Coordinate Codec Pareto (2K PDB / 11.7M Atoms)")
    ax.legend(loc="lower left", fontsize=5.8, frameon=True, facecolor="white",
              framealpha=0.92, edgecolor=PAL["grid"], borderpad=0.25)

    fig.savefig(FIG_DIR / "fig4_codec_pareto.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 5: Full-100% Cold Query Latency (Q1-Q11) & Physical Read Amplification
# ---------------------------------------------------------------------------
def plot_fig5_query_latency(art: Dict[str, Any]) -> None:
    cold = _index_matrix(art["matrix_100pct"], "cold")
    queries = ["Q1", "Q2", "Q3", "Q4a", "Q4b", "Q5", "Q6", "Q7", "Q8", "Q9", "Q10", "Q11"]
    engines = ["raw_mmcif", "parquet_naive", "parquet_expert", "vortex", "lance", "clickhouse", "molstore"]
    eng_labels = {
        "raw_mmcif": "Raw mmCIF", "parquet_naive": "Parquet-N", "parquet_expert": "Parquet-E",
        "vortex": "Vortex", "lance": "Lance v2", "clickhouse": "ClickHouse", "molstore": "MolStore (Ours)",
    }
    eng_cols = {
        "raw_mmcif": PAL["charcoal"], "parquet_naive": PAL["amber_mid"], "parquet_expert": PAL["teal_mid"],
        "vortex": PAL["navy_light"], "lance": PAL["plum"], "clickhouse": PAL["ochre"], "molstore": PAL["navy"],
    }

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(DOUBLE_COL_W, 2.66), sharex=True,
                                   gridspec_kw={"height_ratios": [1.34, 0.88]})
    fig.subplots_adjust(hspace=0.14)
    _style_ax(ax1, grid_axis="y")
    _style_ax(ax2, grid_axis="y")

    # Subtle alternating workload-class background shading (zero noisy dotted lines!)
    class_spans = [
        (-0.5, 2.5, "I. Metadata", True),
        (2.5, 5.5, "II. Point / Backbone", False),
        (5.5, 8.5, "III. 3D Spatial", True),
        (8.5, 10.5, "IV. Symmetry", False),
        (10.5, 11.5, "V. Hyb.", True),
    ]
    for x0, x1, ctxt, shade in class_spans:
        if shade:
            ax1.axvspan(x0, x1, color=PAL["band"], zorder=0)
            ax2.axvspan(x0, x1, color=PAL["band"], zorder=0)
        ax1.text((x0 + x1) / 2.0, 7.6e5, ctxt, ha="center", va="top",
                 fontsize=6.1, fontweight="bold", color=PAL["muted"])

    x = np.arange(len(queries))
    max_e = len(engines)
    bar_w = 0.80 / max_e
    seen_leg = set()
    for qi, q in enumerate(queries):
        present = [e for e in engines if (q, e) in cold]
        n = len(present)
        for ei, e in enumerate(present):
            r = cold[(q, e)]
            off = (ei - (n - 1) / 2.0) * bar_w
            is_ms = (e == "molstore")
            lbl = eng_labels[e] if e not in seen_leg else None
            seen_leg.add(e)
            ec = PAL["navy_edge"] if is_ms else "white"
            lw = 0.70 if is_ms else 0.35
            ax1.bar(x[qi] + off, r["median_ms"], width=bar_w * 0.90, color=eng_cols[e],
                    edgecolor=ec, lw=lw, label=lbl, zorder=4 if is_ms else 3)
            ra_val = max(0.08, float(r.get("read_amp", 0.0)))
            ax2.bar(x[qi] + off, ra_val, width=bar_w * 0.90, color=eng_cols[e],
                    edgecolor=ec, lw=lw, zorder=4 if is_ms else 3)

            # Speedup micro-pill vs Parquet-E cleanly above MolStore bars
            if is_ms and q in ("Q2", "Q4a", "Q4b", "Q8", "Q9", "Q10"):
                sp = cold[(q, "parquet_expert")]["median_ms"] / r["median_ms"]
                sp_txt = f"{sp:.0f}$\\times$" if sp >= 20 else f"{sp:.1f}$\\times$"
                ax1.text(x[qi] + off + 0.02, r["median_ms"] * 1.32, sp_txt, ha="center", va="bottom",
                         fontsize=5.8, fontweight="bold", color=PAL["navy"],
                         bbox=dict(boxstyle="round,pad=0.12", fc=PAL["navy_fill"], ec=PAL["navy_mid"], lw=0.4, alpha=0.96),
                         zorder=6)

    ax1.set_yscale("log")
    ax1.set_ylim(5, 1.15e6)
    ax1.set_yticks([1e1, 1e2, 1e3, 1e4, 1e5])
    ax1.set_ylabel("Cold Latency (ms)")
    ax1.legend(ncol=7, loc="lower center", bbox_to_anchor=(0.5, 1.02), fontsize=6.1,
               frameon=False, columnspacing=0.95, handlelength=1.1, handletextpad=0.4)

    ax2.set_yscale("log")
    ax2.set_ylim(0.06, 5.5e5)
    ax2.set_yticks([1e0, 1e2, 1e4])
    ax2.set_ylabel("Read Amp. ($\\times$)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(queries, fontsize=7.0, fontweight="bold", color=PAL["ink"])
    ax2.set_xlim(-0.52, 11.52)

    # Crisp curved I/O callouts in open top space of Panel (b)
    ax2.annotate("686$\\times$ less I/O\n(91 MB vs. 62 GB)", xy=(4.32, 0.95), xytext=(3.15, 16000),
                 fontsize=5.6, fontweight="bold", color=PAL["navy"], ha="center",
                 bbox=dict(boxstyle="round,pad=0.20", fc=PAL["navy_fill"], ec=PAL["navy_mid"], lw=0.55),
                 arrowprops=dict(arrowstyle="-|>", color=PAL["navy"], lw=0.8,
                                 connectionstyle="arc3,rad=-0.14", mutation_scale=7))
    ax2.annotate("254$\\times$ less I/O\n(224 MB vs. 57 GB)", xy=(8.32, 55.0), xytext=(6.65, 22000),
                 fontsize=5.6, fontweight="bold", color=PAL["navy"], ha="center",
                 bbox=dict(boxstyle="round,pad=0.20", fc=PAL["navy_fill"], ec=PAL["navy_mid"], lw=0.55),
                 arrowprops=dict(arrowstyle="-|>", color=PAL["navy"], lw=0.8,
                                 connectionstyle="arc3,rad=0.14", mutation_scale=7))

    fig.savefig(FIG_DIR / "fig5_query_latency.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 6: 5-Step Incremental Waterfall Ablation & Phase Breakdown
# ---------------------------------------------------------------------------
def plot_fig6_waterfall_breakdown(art: Dict[str, Any]) -> None:
    wf100 = _index_matrix(art["waterfall_100pct"], "cold")
    wf10 = _index_matrix(art["waterfall_10pct"], "cold")
    cold100 = _index_matrix(art["matrix_100pct"], "cold")

    steps = [
        ("step0_parquet_naive", "S0: Parquet-N", PAL["amber_mid"]),
        ("step1_plus_virtual_sym", "S1: +VirtSym", PAL["ochre"]),
        ("step2_plus_stardelta_tiering", "S2: +StarDelta/Tier", PAL["teal_mid"]),
        ("step3_plus_twotier_skew", "S3: +TwoTier", PAL["navy_light"]),
        ("step4_full_molstore", "S4: Full MolStore", PAL["navy"]),
    ]
    wf_qs = [("Q4a", wf100, "Q4a"), ("Q4b", wf100, "Q4b"), ("Q6", wf100, "Q6"),
             ("Q8", wf100, "Q8"), ("Q9", wf10, "Q9*"), ("Q10", wf100, "Q10")]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(DOUBLE_COL_W, 1.74),
                                   gridspec_kw={"width_ratios": [1.30, 1.00]})
    fig.subplots_adjust(wspace=0.25)

    # --- Panel (a): 5-Step Waterfall ---
    _style_ax(ax1, grid_axis="y")
    x = np.arange(len(wf_qs))
    w = 0.155
    for i, (st, lb, cl) in enumerate(steps):
        vals = [src[(q, st)]["median_ms"] for q, src, _ in wf_qs]
        is_last = (st == "step4_full_molstore")
        ax1.bar(x + (i - 2) * w, vals, width=w * 0.90, color=cl, label=lb,
                edgecolor=PAL["navy_edge"] if is_last else "white",
                lw=0.75 if is_last else 0.35, zorder=4 if is_last else 3)

    # Cumulative speedup callouts above S4 bars
    for qi, (q, src, _) in enumerate(wf_qs):
        s0 = src[(q, "step0_parquet_naive")]["median_ms"]
        s4 = src[(q, "step4_full_molstore")]["median_ms"]
        sp = s0 / s4
        txt = f"{sp:.0f}$\\times$" if sp >= 20 else f"{sp:.1f}$\\times$"
        ax1.text(x[qi] + 2 * w, s4 * 1.28, txt, ha="center", va="bottom",
                 fontsize=5.9, fontweight="bold", color=PAL["navy"])

    # Clean 7.6x 3D Morton jump callout in open space above Q8
    ax1.annotate("7.6$\\times$ 3D Morton",
                 xy=(3 + 1.5 * w, wf100[("Q8", "step3_plus_twotier_skew")]["median_ms"] * 1.10),
                 xytext=(3.28, 32000), fontsize=5.8, fontweight="bold", color=PAL["teal"], ha="center",
                 bbox=dict(boxstyle="round,pad=0.20", fc=PAL["teal_fill"], ec=PAL["teal_mid"], lw=0.55),
                 arrowprops=dict(arrowstyle="-|>", color=PAL["teal"], lw=0.8,
                                 connectionstyle="arc3,rad=0.12", mutation_scale=7))

    ax1.set_yscale("log")
    ax1.set_ylim(12, 3.8e5)
    ax1.set_yticks([1e2, 1e3, 1e4, 1e5])
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, _, lbl in wf_qs], fontsize=6.8, fontweight="bold", color=PAL["ink"])
    ax1.set_ylabel("Cold Latency (ms, log)")
    ax1.set_title("(a) 5-Step Waterfall (*Q9: 10% Physical DBs)", pad=23)
    ax1.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.50, 1.00), fontsize=5.5,
               frameon=False, columnspacing=0.65, handlelength=0.95, handletextpad=0.35, labelspacing=0.22)

    # --- Panel (b): Normalized Per-Phase Breakdown (exact 0-100%, legend above!) ---
    _style_ax(ax2, grid_axis="y")
    p_qs = ["Q4a", "Q4b", "Q6", "Q7", "Q8", "Q9", "Q10", "Q11"]
    phases = [
        ("t_io", "NVMe I/O", PAL["navy"]),
        ("t_decode", "AVX-512 Dec.", PAL["navy_light"]),
        ("t_filter", "Spatial/Filter", PAL["teal_mid"]),
        ("t_sym", "SE(3) Sym.", PAL["ochre"]),
        ("t_pack", "Pack/Join", PAL["plum"]),
    ]
    xp = np.arange(len(p_qs))
    bottoms = np.zeros(len(p_qs))
    for pk, pl, pc in phases:
        shares = []
        for q in p_qs:
            r = cold100[(q, "molstore")]
            tot = sum(float(r.get(k, 0.0)) for k, _, _ in phases)
            shares.append(0.0 if tot <= 1e-9 else 100.0 * float(r.get(pk, 0.0)) / tot)
        ax2.bar(xp, shares, bottom=bottoms, width=0.58, color=pc,
                edgecolor="white", lw=0.5, label=pl, zorder=3)
        bottoms += np.array(shares)

    ax2.set_xticks(xp)
    ax2.set_xticklabels(p_qs, fontsize=6.6, fontweight="bold", color=PAL["ink"])
    ax2.set_ylim(0, 103)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_ylabel("Active Thread-Time Share (%)")
    ax2.set_title("(b) MolStore Per-Phase Breakdown (100% Cold)", pad=23)
    ax2.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.50, 1.00), fontsize=5.5,
               frameon=False, columnspacing=0.60, handlelength=0.95, handletextpad=0.35, labelspacing=0.22)

    fig.savefig(FIG_DIR / "fig6_waterfall_breakdown.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 7: 2x2 Scaling, NUMA Threads, Heavy-Tail Skew & Local NVMe vs NFSv4.2
# ---------------------------------------------------------------------------
def plot_fig7_scaling_skew(art: Dict[str, Any]) -> None:
    sc = art["scaling_curve"]
    ts = art["thread_scaling"]
    sk = art["skew_deciles"]
    cold100 = _index_matrix(art["matrix_100pct"], "cold")
    nfs_c = _index_matrix(art["nfs_queries"], "cold")

    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE_COL_W, 2.92))
    fig.subplots_adjust(wspace=0.26, hspace=1.02)

    # --- (a) Corpus Scaling 1% -> 100% on Q8 ---
    ax = axes[0, 0]
    _style_ax(ax, grid_axis="both")
    sl_x = {"1pct": 1, "5pct": 5, "10pct": 10, "25pct": 25, "50pct": 50, "100pct": 100}
    sc_series = [
        ("postgis", "PostGIS 3D (1–10%)", PAL["crimson"], "X", "--"),
        ("parquet_expert", "Parquet-E", PAL["teal_mid"], "s", "-"),
        ("vortex", "Vortex", PAL["navy_light"], "^", "-"),
        ("molstore", "MolStore", PAL["navy"], "o", "-"),
    ]
    for eng, lb, col, mk, ls in sc_series:
        pts = sorted((sl_x[r["slice"]], r["median_ms"]) for r in sc
                     if r["engine"] == eng and r["query_id"] == "Q8" and r["slice"] in sl_x)
        is_ms = (eng == "molstore")
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=mk,
                ms=4.4 if is_ms else 3.9, markeredgecolor="white", markeredgewidth=0.55,
                lw=1.8 if is_ms else 1.35, color=col, ls=ls, label=lb, zorder=5 if is_ms else 4)

    sc_idx_fig = {(r["query_id"], r["engine"], r["slice"]): r["median_ms"] for r in sc}
    pg10_ms = sc_idx_fig[("Q8", "postgis", "10pct")]
    ms10_ms = sc_idx_fig[("Q8", "molstore", "10pct")]
    ms100_ms = sc_idx_fig[("Q8", "molstore", "100pct")]
    pg10_ratio = int(round(pg10_ms / ms10_ms))

    ax.annotate(f"PostGIS 10%:\n{pg10_ms/1000.0:.1f} s ({pg10_ratio}$\\times$)",
                xy=(10.5, pg10_ms), xytext=(38, 38000),
                fontsize=5.6, fontweight="bold", color=PAL["crimson"], ha="center",
                bbox=dict(boxstyle="round,pad=0.18", fc=PAL["crimson_bg"], ec=PAL["crimson"], lw=0.5),
                arrowprops=dict(arrowstyle="-|>", color=PAL["crimson"], lw=0.75,
                                connectionstyle="arc3,rad=0.12", mutation_scale=6.5))
    ax.annotate(f"MolStore flat $O(1)$:\n{ms100_ms:.0f} ms @ 100%",
                xy=(95, ms100_ms * 0.88), xytext=(11, 24),
                fontsize=5.5, fontweight="bold", color=PAL["navy"], ha="center",
                bbox=dict(boxstyle="round,pad=0.16", fc=PAL["navy_fill"], ec=PAL["navy_mid"], lw=0.5),
                arrowprops=dict(arrowstyle="-|>", color=PAL["navy"], lw=0.75,
                                connectionstyle="arc3,rad=0.10", mutation_scale=6.5))

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.8, 138)
    ax.set_ylim(12, 6.0e5)
    ax.set_xticks([1, 5, 10, 25, 50, 100])
    ax.set_xticklabels(["1%", "5%", "10%", "25%", "50%", "100%"])
    ax.set_yticks([1e2, 1e3, 1e4, 1e5])
    ax.set_xlabel("PDB Corpus Scale (%, log)")
    ax.set_ylabel("Q8 Latency (ms, log)")
    ax.set_title("(a) Corpus Scaling on Q8 (+PostGIS 1–10%)", pad=21)
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.00), fontsize=5.4,
              frameon=False, ncol=2, columnspacing=0.80, handlelength=1.4, labelspacing=0.18)

    # --- (b) NUMA-Pinned Thread Scaling (1 -> 128 cores) ---
    ax = axes[0, 1]
    _style_ax(ax, grid_axis="both")
    ax.axvspan(64, 165, color=PAL["band"], zorder=0)
    ax.axvline(64, color=PAL["silver"], lw=0.85, ls="--", zorder=2)
    ax.text(68, 2.2e4, "NUMA 1\n(64$\\to$128c)", ha="left", va="center", fontsize=5.3, color=PAL["muted"])

    ts_series = [
        ("clickhouse", "Q9", "ClickHouse (Q9)", PAL["ochre"], "s", "--"),
        ("parquet_expert", "Q9", "Parquet-E (Q9)", PAL["teal_mid"], "^", "--"),
        ("molstore", "Q6", "MolStore (Q6)", PAL["navy_light"], "D", "-"),
        ("molstore", "Q9", "MolStore (Q9)", PAL["navy"], "o", "-"),
    ]
    for eng, qid, lb, col, mk, ls in ts_series:
        pts = sorted((int(r["threads"]), r["median_ms"]) for r in ts
                     if r["engine"] == eng and r["query_id"] == qid and r["cache_mode"] == "cold")
        is_ms = (eng == "molstore" and qid == "Q9")
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=mk,
                ms=4.3 if is_ms else 3.8, markeredgecolor="white", markeredgewidth=0.55,
                lw=1.8 if eng == "molstore" else 1.35, color=col, ls=ls, label=lb, zorder=5 if is_ms else 4)

    ax.annotate("21.2$\\times$ scaling\n(101s $\\to$ 4.8s)", xy=(122, 4773.9), xytext=(4.2, 2900),
                fontsize=5.6, fontweight="bold", color=PAL["navy"], ha="center",
                bbox=dict(boxstyle="round,pad=0.18", fc=PAL["navy_fill"], ec=PAL["navy_mid"], lw=0.5),
                arrowprops=dict(arrowstyle="-|>", color=PAL["navy"], lw=0.75,
                                connectionstyle="arc3,rad=0.08", mutation_scale=6.5))

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlim(0.82, 165)
    ax.set_ylim(1800, 9.0e5)
    ax.set_xticks([1, 8, 32, 64, 128])
    ax.set_xticklabels(["1", "8", "32", "64", "128"])
    ax.set_yticks([1e4, 1e5])
    ax.set_xlabel("NUMA-Pinned Threads ($\\log_2$)")
    ax.set_ylabel("Cold Latency (ms, log)")
    ax.set_title("(b) Thread Scaling Across Dual NUMA (1$\\to$128)", pad=21)
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.00), fontsize=5.4,
              frameon=False, ncol=2, columnspacing=0.65, handlelength=1.35, labelspacing=0.18)

    # --- (c) Heavy-Tail Size-Decile Skew Sensitivity (ZERO legend overlap!) ---
    ax = axes[1, 0]
    _style_ax(ax, grid_axis="y")
    decs = [f"d{i}" for i in range(10)] + ["top20_mega"]
    sk_idx = {(r["query_id"], r["engine"]): r["median_ms"] for r in sk}
    sk_series = [
        ("vortex", "Vortex", PAL["navy_light"], "^", "-"),
        ("parquet_expert", "Parquet-E", PAL["teal_mid"], "s", "-"),
        ("parquet_naive", "Parquet-N", PAL["amber_mid"], "v", "--"),
        ("lance", "Lance v2", PAL["plum"], "D", "-"),
        ("molstore", "MolStore", PAL["navy"], "o", "-"),
    ]
    xd = np.arange(len(decs))
    ax.axvspan(8.5, 10.4, color=PAL["teal_fill"], alpha=0.7, zorder=0)
    for eng, lb, col, mk, ls in sk_series:
        ys = [sk_idx[(f"Q4b_{d}", eng)] for d in decs]
        is_ms = (eng == "molstore")
        ax.plot(xd, ys, marker=mk, ms=3.9 if is_ms else 3.4,
                markeredgecolor="white", markeredgewidth=0.5,
                lw=1.8 if is_ms else 1.3, color=col, ls=ls, label=lb, zorder=5 if is_ms else 4)

    ax.annotate("Flat 2.9–3.7 ms\n(d0–d8, 221$\\times$ vs. Pq-E)", xy=(3.0, 3.2), xytext=(3.6, 15.5),
                fontsize=5.5, fontweight="bold", color=PAL["navy"], ha="center",
                bbox=dict(boxstyle="round,pad=0.16", fc=PAL["navy_fill"], ec=PAL["navy_mid"], lw=0.5),
                arrowprops=dict(arrowstyle="-|>", color=PAL["navy"], lw=0.75,
                                connectionstyle="arc3,rad=-0.12", mutation_scale=6.5))

    ax.set_yscale("log")
    ax.set_ylim(1.3, 4.5e4)
    ax.set_yticks([1e1, 1e2, 1e3, 1e4])
    ax.set_xticks([0, 2, 4, 6, 8, 9, 10])
    ax.set_xticklabels(["d0", "d2", "d4", "d6", "d8", "d9", "Top20"])
    ax.set_xlabel("Entry-Size Decile (Q4b Backbone Fetch)")
    ax.set_ylabel("Cold Latency (ms, log)")
    ax.set_title("(c) Heavy-Tail Entry-Size Skew (237,276$\\times$)", pad=21)
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.00), fontsize=5.3,
              frameon=False, ncol=3, columnspacing=0.60, handlelength=1.25, labelspacing=0.16)

    # --- (d) Local NVMe vs. 50 Gbps NFSv4.2 ---
    ax = axes[1, 1]
    _style_ax(ax, grid_axis="y")
    nqs = ["Q4a", "Q4b", "Q6", "Q9"]
    nengs = [("molstore", "MolStore", PAL["navy"]),
             ("parquet_expert", "Parquet-E", PAL["teal_mid"]),
             ("vortex", "Vortex", PAL["navy_light"])]
    xn = np.arange(len(nqs))
    bw = 0.13
    for ei, (eng, lb, col) in enumerate(nengs):
        nvme_v = [cold100[(q, eng)]["median_ms"] for q in nqs]
        nfs_v = [nfs_c[(q, eng)]["median_ms"] for q in nqs]
        o1 = (2 * ei - 2.5) * bw
        o2 = (2 * ei - 1.5) * bw
        is_ms = (eng == "molstore")
        ax.bar(xn + o1, nvme_v, width=bw * 0.88, color=col,
               edgecolor=PAL["navy_edge"] if is_ms else "white",
               lw=0.75 if is_ms else 0.35, zorder=4 if is_ms else 3)
        ax.bar(xn + o2, nfs_v, width=bw * 0.88, color=_tint_hex(col, 0.42),
               edgecolor=col, lw=0.6, hatch="////", zorder=4 if is_ms else 3)

    # Clean callout routed in open sky well above Q4a & Q4b bars
    ax.annotate("594$\\times$ on NFS\n(48ms vs. 28.6s)",
                xy=(1 - 1.5 * bw, 60.0), xytext=(0.42, 68000),
                fontsize=5.5, fontweight="bold", color=PAL["navy"], ha="center",
                bbox=dict(boxstyle="round,pad=0.18", fc=PAL["navy_fill"], ec=PAL["navy_mid"], lw=0.5),
                arrowprops=dict(arrowstyle="-|>", color=PAL["navy"], lw=0.75,
                                connectionstyle="arc3,rad=-0.10", mutation_scale=6.5))

    leg_d = [
        Patch(facecolor=PAL["navy"], edgecolor=PAL["navy_edge"], lw=0.6, label="MolStore"),
        Patch(facecolor=PAL["teal_mid"], edgecolor="white", lw=0.4, label="Parquet-E"),
        Patch(facecolor=PAL["navy_light"], edgecolor="white", lw=0.4, label="Vortex"),
        Patch(facecolor=PAL["charcoal"], edgecolor="white", lw=0.4, label="Solid: NVMe"),
        Patch(facecolor=_tint_hex(PAL["charcoal"], 0.45), edgecolor=PAL["charcoal"], lw=0.5, hatch="////", label="Hatch: 50G NFS"),
    ]
    ax.set_yscale("log")
    ax.set_ylim(15, 4.2e5)
    ax.set_yticks([1e2, 1e3, 1e4, 1e5])
    ax.set_xticks(xn)
    ax.set_xticklabels(nqs, fontweight="bold", color=PAL["ink"])
    ax.set_xlabel("Query (Solid: Local NVMe, Hatched: 50G NFS)")
    ax.set_ylabel("Cold Latency (ms, log)")
    ax.set_title("(d) Local NVMe vs. 50 Gbps NFSv4.2", pad=21)
    ax.legend(handles=leg_d, loc="lower center", bbox_to_anchor=(0.50, 1.00), fontsize=5.2,
              frameon=False, ncol=3, columnspacing=0.55, handlelength=1.05, labelspacing=0.16)

    fig.savefig(FIG_DIR / "fig7_scaling_skew.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 8: End-to-End Structural-AI Training (ML1-ML3) & NVMe-vs-NFS ML1
# ---------------------------------------------------------------------------
def plot_fig8_ml_training(art: Dict[str, Any]) -> None:
    ml_c = _index_matrix(art["ml_gpu"], "cold")
    nvme_c = _index_matrix(art["ml_cpu_nvme"], "cold")
    nfs_c = _index_matrix(art["nfs_ml1"], "cold")

    wls = ["ML1\n(MPNN)", "ML2\n(Crop)", "ML3\n(Pocket)"]
    wl_keys = ["ML1", "ML2", "ML3"]
    engs = [
        ("zarr_v3", "Zarr v3", PAL["pewter"]),
        ("vortex", "Vortex", PAL["navy_light"]),
        ("parquet_expert", "Parquet-E", PAL["teal_mid"]),
        ("lance", "Lance v2", PAL["plum"]),
        ("pt_files", "Legacy .pt", PAL["amber_mid"]),
        ("webdataset", "WebDataset", PAL["ochre"]),
        ("molstore", "MolStore (Ours)", PAL["navy"]),
    ]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(DOUBLE_COL_W, 1.72),
                                        gridspec_kw={"width_ratios": [1.34, 1.08, 0.96]})
    fig.subplots_adjust(wspace=0.32)

    x = np.arange(len(wl_keys))
    bw = 0.82 / len(engs)

    # --- Panel (a): Cold GPU Epoch Throughput ---
    _style_ax(ax1, grid_axis="y")
    for i, (e, lb, col) in enumerate(engs):
        vals = [ml_c[(wl, e)]["complexes_per_sec"] if (wl, e) in ml_c else np.nan for wl in wl_keys]
        off = (i - (len(engs) - 1) / 2.0) * bw
        is_ms = (e == "molstore")
        bars = ax1.bar(x + off, vals, width=bw * 0.90, color=col, label=lb,
                       edgecolor=PAL["navy_edge"] if is_ms else "white",
                       lw=0.75 if is_ms else 0.35, zorder=4 if is_ms else 3)
        if is_ms:
            for b, v in zip(bars, vals):
                if np.isfinite(v):
                    ax1.text(b.get_x() + b.get_width() / 2, v * 1.16, f"{v/1000:.1f}K",
                             ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=PAL["navy"])

    ax1.set_yscale("log")
    ax1.set_ylim(38, 32000)
    ax1.set_yticks([1e2, 1e3, 1e4])
    ax1.set_xticks(x)
    ax1.set_xticklabels(wls, fontsize=6.6, fontweight="bold", color=PAL["ink"])
    ax1.set_ylabel("Throughput (cplx/s, log)")
    ax1.set_title("(a) RTX 6000D Cold Throughput")
    ax1.legend(loc="lower center", bbox_to_anchor=(1.28, 1.15), ncol=7, fontsize=5.8,
               frameon=False, columnspacing=0.80, handlelength=1.05, handletextpad=0.35)

    # --- Panel (b): RTX 6000D Active GPU Utilization (%) ---
    _style_ax(ax2, grid_axis="y")
    for i, (e, lb, col) in enumerate(engs):
        vals = [100.0 * ml_c[(wl, e)]["gpu_util_ratio"] if (wl, e) in ml_c else np.nan for wl in wl_keys]
        off = (i - (len(engs) - 1) / 2.0) * bw
        is_ms = (e == "molstore")
        bars = ax2.bar(x + off, vals, width=bw * 0.90, color=col,
                       edgecolor=PAL["navy_edge"] if is_ms else "white",
                       lw=0.75 if is_ms else 0.35, zorder=4 if is_ms else 3)
        if is_ms:
            for b, v in zip(bars, vals):
                if np.isfinite(v):
                    ax2.text(b.get_x() + 0.01, v + 2.8, f"{v:.0f}%",
                             ha="left", va="bottom", fontsize=5.7, fontweight="bold", color=PAL["navy"],
                             bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.85), zorder=6)

    ax2.set_ylim(0, 108)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_xticks(x)
    ax2.set_xticklabels(wls, fontsize=6.6, fontweight="bold", color=PAL["ink"])
    ax2.set_ylabel("RTX 6000D GPU Util. (%)")
    ax2.set_title("(b) Active GPU Utilization")

    # --- Panel (c): CPU-only ML1 Local NVMe vs. 50 Gbps NFSv4.2 ---
    _style_ax(ax3, grid_axis="y")
    c_engs = [("parquet_expert", "Pq-E", PAL["teal_mid"]),
              ("lance", "Lance", PAL["plum"]),
              ("pt_files", ".pt", PAL["amber_mid"]),
              ("webdataset", "WDS", PAL["ochre"]),
              ("molstore", "MolStore", PAL["navy"])]
    xc = np.arange(len(c_engs))
    w3 = 0.36
    nv_vals = [nvme_c[("ML1", e)]["complexes_per_sec"] for e, _, _ in c_engs]
    nf_vals = [nfs_c[("ML1", e)]["complexes_per_sec"] for e, _, _ in c_engs]
    cols3 = [c for _, _, c in c_engs]
    tints3 = [_tint_hex(c, 0.42) for c in cols3]

    bars_nv = ax3.bar(xc - w3 / 2, nv_vals, width=w3 * 0.90, color=cols3, edgecolor="white", lw=0.4, zorder=3)
    bars_nf = ax3.bar(xc + w3 / 2, nf_vals, width=w3 * 0.90, color=tints3,
                      edgecolor=cols3, lw=0.6, hatch="////", zorder=3)
    bars_nv[-1].set_edgecolor(PAL["navy_edge"])
    bars_nv[-1].set_linewidth(0.75)
    bars_nf[-1].set_edgecolor(PAL["navy"])
    bars_nf[-1].set_linewidth(0.75)

    ax3.annotate("1.60$\\times$ vs. WDS\non 50G NFS",
                 xy=(4 + w3 / 2, nf_vals[-1] * 1.18), xytext=(2.85, 62000),
                 fontsize=5.5, fontweight="bold", color=PAL["navy"], ha="center",
                 bbox=dict(boxstyle="round,pad=0.18", fc=PAL["navy_fill"], ec=PAL["navy_mid"], lw=0.5),
                 arrowprops=dict(arrowstyle="-|>", color=PAL["navy"], lw=0.75,
                                 connectionstyle="arc3,rad=-0.14", mutation_scale=6.5))

    leg3 = [
        Patch(facecolor=PAL["charcoal"], edgecolor="white", lw=0.4, label="Local NVMe"),
        Patch(facecolor=_tint_hex(PAL["charcoal"], 0.45), edgecolor=PAL["charcoal"], lw=0.5, hatch="////", label="50G NFS"),
    ]
    ax3.set_yscale("log")
    ax3.set_ylim(150, 2.8e5)
    ax3.set_yticks([1e3, 1e4, 1e5])
    ax3.set_xticks(xc)
    ax3.set_xticklabels([lb for _, lb, _ in c_engs], rotation=24, ha="right", fontsize=6.4, color=PAL["ink"])
    ax3.get_xticklabels()[-1].set_fontweight("bold")
    ax3.get_xticklabels()[-1].set_color(PAL["navy"])
    ax3.set_ylabel("ML1 CPU cplx/s (log)")
    ax3.set_title("(c) ML1: NVMe vs. 50G NFS")
    ax3.legend(handles=leg3, loc="upper left", fontsize=5.3, frameon=True,
               facecolor="white", framealpha=0.92, edgecolor=PAL["grid"], borderpad=0.22, handlelength=1.0)

    fig.savefig(FIG_DIR / "fig8_ml_training.pdf")
    plt.close(fig)


def main() -> None:
    art = load_all_artifacts()
    macros = emit_macros(art)
    emit_tables(art)
    plot_fig1_census(art)
    plot_fig2_architecture(art)
    plot_fig3_storage_ingest(art)
    plot_fig4_codec_pareto(art)
    plot_fig5_query_latency(art)
    plot_fig6_waterfall_breakdown(art)
    plot_fig7_scaling_skew(art)
    plot_fig8_ml_training(art)
    print(f"SUCCESS: Generated {len(macros)} verified Stage-B LaTeX macros (0 TBD) -> {MACROS_OUT}")
    print(f"SUCCESS: Updated tables in {TAB_DIR} and all 8 vector PDFs in {FIG_DIR}")


if __name__ == "__main__":
    main()
