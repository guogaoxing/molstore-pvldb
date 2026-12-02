# MolStore & PDBBench — PVLDB Vol. 20 Reproducibility Artifact

This repository contains the complete source code, deterministic corpus manifests, 11-engine fair-tuning build scripts, hardware-verified cold-cache benchmark harness (`PDBBench`), independent verification audit suite, and automated figure/macro pipeline for our PVLDB Vol. 20 paper:

> **MolStore: A Symmetry-Aware, Skew-Adaptive Columnar Storage and Query Engine for Full-Scale 3D Macromolecular Corpora**

---

## 1. Repository Layout

```text
molstore_pvldb/
├── env/               # User-space environment setup (no sudo / no Docker required)
├── manifests/         # Canonical schema, 120-CCD buffer list, deterministic 1%/5%/10%/25%/50%/100% slices
├── molstore/          # C++20/AVX-512 MolStore engine (MSTR v1), Arrow bridge, pybind11 & PyTorch DataLoader
├── baselines/         # Fairly tuned build scripts for all 10 baselines (mmCIF, Zstd, BinaryCIF, Parquet, Vortex, Lance, ClickHouse, PostGIS, Zarr v3, WebDataset)
├── bench/             # PDBBench query specs (Q1-Q11, ML1-ML3), ColdCacheController, parity & ablation runners
├── tests/             # Independent pytest audit suite (0-ULP lossless, SE(3) assembly parity, cold anisotrop mincore, query parity, cold IO)
├── results/           # Verified JSON benchmark artifacts (input to figure/macro generator)
├── paper/             # PVLDB Vol. 20 LaTeX manuscript + scripts/generate_macros_and_figs.py
└── artifact/          # This reproducibility guide, one-command reproduce.sh, and PVLDB checklist
```

---

## 2. Hardware & Software Requirements

### Reference Evaluation Machine
- **CPU**: Dual AMD EPYC 9575F (Zen 5, 128 physical cores / 256 threads, AVX-512, 2 NUMA nodes)
- **RAM**: 1.5 TiB DDR5 (note: exceeds the 861 GiB full PDB corpus, making our `ColdCacheController` mandatory!)
- **Storage**: Dedicated local PCIe Gen4 NVMe SSD (Samsung PM9A3 3.84 TB) for evaluated databases + separate read-only local NVMe for archival PDB; optional second identical node over 50 Gbps NFSv4.2 for the network-storage ablation.
- **GPU (ML1–ML3 only)**: 1+ idle NVIDIA RTX 6000D (or any CUDA-capable GPU; falls back cleanly to CPU-only if no idle GPU is present).
- **OS & Compiler**: Ubuntu 24.04 (Linux kernel 6.x), `g++ 13.3+` (`-std=c++20 -O3 -march=native`), Python 3.12, CMake/Ninja. **No root/sudo or Docker required.**

### Storage Budget by Scale
| Scale Flag | Entries | Asym Atoms | Source mmCIF | Total Disk Needed (All 11 Engines) | Runtime (64 cores) |
|---|---:|---:|---:|---:|---:|
| `--scale 1pct` | 2,531 (incl. Top-20 mega & 416 5–6 dec) | 83.7 M | 51.7 GB | ~75 GB | ~25 min |
| `--scale 10pct` | 25,312 | 380.3 M | 154.9 GB | ~280 GB | ~90 min |
| `--scale 100pct` | 253,119 (full wwPDB) | 2.984 B | 924.5 GB | ~1.56 TiB | ~6–8 hrs |

---

## 3. Obtaining the Archival wwPDB Corpus

The paper evaluates an unmodified wwPDB mmCIF mirror (`unfiltered_asym_mmcifs/` + `unfiltered_assembly_mmcifs/`). Reviewers can sync a fresh or snapshot mirror directly from RCSB/wwPDB rsync endpoints:

```bash
# Asymmetric unit mmCIFs (~373 GB uncompressed; or download .cif.gz and gunzip)
rsync -rlpt -v -z --delete --port=33444 \
  rsync.rcsb.org::ftp_data/structures/divided/mmCIF/ /path/to/pdb/asym_gz/

# Biological assembly mmCIFs (~551 GB uncompressed)
rsync -rlpt -v -z --delete --port=33444 \
  rsync.rcsb.org::ftp_data/biounit/mmCIF/divided/ /path/to/pdb/asm_gz/
```

For quick reviewer evaluation (`--scale 1pct`), only the 2,531 PDB IDs listed in `manifests/corpus_manifest.parquet` (`slice_1pct == True`) are required.

---

## 4. One-Command Reproduction

```bash
# 1. Configure paths (source PDB is strictly read-only; workspace holds env + DBs + results)
export PDBBENCH_SOURCE_PDB=/n1_ssd2/share/data/pdb/cif_all_260510
export PDBBENCH_BASE=/n1_ssd3/users/gaoxing.guo/pdb_pvldb

# 2. Run end-to-end build, independent audits, PDBBench sweeps, and paper figures/PDF
bash artifact/reproduce.sh --scale 1pct     # Fast functional & audit verification (~25 min)
bash artifact/reproduce.sh --scale 10pct    # Medium-scale + PostGIS 1%/5%/10% scaling (~90 min)
bash artifact/reproduce.sh --scale 100pct   # Full 924.54 GB paper reproduction
```

Individual stages can be invoked directly via `--stage env|build|audit|bench|figures|all`.

---

## 5. Independent Verification Audits (Zero-Fabrication & Parity)

Before any benchmark metric enters the paper, `reproduce.sh` runs five strict automated audits (`tests/`, verified reports saved in `tests/audit_reports/`):
1. `test_lossless_roundtrip.py` (`m2_lossless_100pct.json`): Verifies **0-ULP bit-exactness** across all 21 `_atom_site` columns and `_atom_site_anisotrop` (27,161/27,161 PASS, 361.8M atoms, 100% of 17,141 5–6 dec entries), and reproduces official RCSB BinaryCIF's coordinate/B-factor truncation error.
2. `test_assembly_parity.py` (`m2_assembly_100pct.json`): Verifies virtual assembly coordinates against wwPDB `assembly1` mmCIFs (2,000/2,000 PASS, $\le \sqrt{3}\times 0.0005\ang$) and tests $\mathrm{SE}(3)$ cofactor-inverse sphere pushdown via **exact per-atom `(asm_inst_idx, asm_copy_id, orig_row_idx)` multiset equality** vs. unpruned brute-force scan + 1-to-1 bijective raw-mmCIF matching across `10,000` queries (`6,000` standard 6/10/25 Å + `4,000` dedicated `±1e-4 Å` symmetry-mate boundary probes covering `5,519` atoms within `0.001 Å`; `0 FN / 0 FP / 0 duplicates`).
3. `test_cold_cache_audit.py` (`m2_final_cold_cache_audit.json`, `m2_aniso_isolation_100pct.json`): Audits `mincore(2)` (CVE-2019-5489-aware) and `/proc/self/io` `read_bytes` across all `1,370` final records (`0` failures, `0` placeholders, including `34/34` `zp-nc02` 50 Gbps NFSv4.2 cold runs), plus confirms `0 / 1,168,109` resident pages touched in `anisotrop_*.mstr` during coordinate scans.
4. `test_query_parity.py` (`m2_final_query_parity_100pct.json`): Asserts 100% bit-exact SHA-256 parity across lossless engines on Q1–Q11 (`results/final_100pct/`, 715 unique 5-trial configs = 3,575 measured trials) and empirically records BinaryCIF's `Q8` 2-atom boundary drop (`147,689` vs `147,691` exact).
5. `paper/scripts/generate_macros_and_figs.py`: Regenerates all `378` verified macros (`paper/generated_macros.tex`, `0` `\TBD`), auto-generated LaTeX tables (`paper/generated_tables/*.tex`), and all 8 vector PDFs (`paper/figures/fig1..8.pdf`) strictly from verified JSON artifacts on disk, then compiles `paper/main.pdf` ($\le 12$ pages body before References).
