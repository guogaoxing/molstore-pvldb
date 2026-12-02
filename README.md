# MolStore & PDBBench (PVLDB Vol. 20)

> **MolStore: A Symmetry-Aware, Skew-Adaptive Columnar Storage and Query Engine for Full-Scale 3D Macromolecular Corpora**  
> **Gaoxing Guo**, **Siqi Sun\***  
> *Research Institute of Intelligent Complex Systems, Fudan University, Shanghai, China*  
> `{22210700110@m.fudan.edu.cn, siqisun@fudan.edu.cn}`

This repository contains the complete C++20/AVX-512 **MolStore** engine (`MSTR` v1), the **PDBBench** 11-system full-PDB benchmark suite (`Q1–Q11`, `ML1–ML3`, 5-step waterfall ablations, scaling/skew/NUMA/NFSv4.2 ablations), independent 0-ULP / $SE(3)$ / cold-cache verification audits, raw verified experimental logs (`3,575` measured trials), and the automated PVLDB Vol. 20 LaTeX paper & figure pipeline.

## Key Highlights (100% 2026 wwPDB: 924.54 GB, 614,168 mmCIF Files, 7.25B Atoms)

- **Compact 0-ULP Storage + Virtual Assembly Algebra (`48.25 GB`, `16.17 B/asym-atom`)** in **186.6 s** E2E ingest — **2.10× smaller** than expert Morton-sorted `Parquet-Expert` (`101.48 GB`, `34.0 B/atom`), **3.59×** smaller than LF AI Vortex, **4.23×** smaller than Lance v2, **4.73×** smaller than ClickHouse, **7.73×** smaller than raw asymmetric mmCIFs (`373.09 GB`), and **19.16×** smaller than the full `924.54 GB` archival corpus (via rigid `SE(3)` virtualization of `551.45 GB` biological assemblies). Independently verified **0-ULP bit-exact** across all 21 `_atom_site` columns + `_atom_site_anisotrop` on `27,161 / 27,161` audited entries (`361.8M` atoms, 100% of all `17,141` 5–6 decimal PDB entries where official RCSB gzip-6 BinaryCIF corrupts `532.0M` scalar coordinates and drops 2 real boundary atoms in Q8).
- **Perturbation-Bounded Exact $SE(3)$ Pushdown (Theorem 1)**: Eliminates `551.45 GB` (`59.6%`) of materialized biological assemblies with **0% exception patches** across `366,799` assembly specs and **exact per-atom `(asm_inst_idx, asm_copy_id, orig_row_idx)` multiset parity** (`0 FN / 0 FP / 0 duplicates`, `max_err = 6.53e-13 Å`) against unpruned brute-force scans and 1-to-1 bijective raw-mmCIF matching across **10,000 live spherical queries** (`6,000` standard 6/10/25 Å + `4,000` dedicated `±1e-4 Å` symmetry-mate boundary probes covering `5,519` atoms within `0.001 Å` of the sphere shell).
- **Cold-Cache Analytical, Spatial & Symmetry Speedups**: **1.5×–734×** faster than expert Morton Parquet (**14,408×** vs. raw mmCIF on Q1, **370×** on Q4b backbone retrieval, **29.1×** on Q8 mega-complex 25 Å sphere crops with **254× less NVMe I/O**, **160×** on Q10 symmetry-mate binding pockets, **594×** on Q4b over 50 Gbps NFSv4.2).
- **Unified Structural-AI GPU Dataloading (`RTX 6000D`)**: **6,266–8,285 cplx/s** cold (**9,541** warm) on ML1–ML3 (**13.1×** over legacy 700K `.pt` files, **20.5×–127×** over Parquet-Expert, and **1.09×–2.0×** faster than non-queryable `WebDataset`) directly from the same `48.25 GB` queryable store.
- **Clean-Slate 1% Reproduction Verified**: End-to-end `artifact/reproduce.sh --scale 1pct` verified from an empty workspace (`331 s` total: C++20/AVX-512 build + `scan_corpus` -> `build_manifests.py --raw-tsv` -> `molstore_cli ingest` -> `2,531/2,531` 0-ULP audit + `1,999/1,999` / `9,995`-query per-atom multiset $SE(3)$ audit).

## Repository Layout

```text
molstore_pvldb/
├── molstore/          # C++20/AVX-512 MolStore engine (MSTR v1), Arrow C ABI, DuckDB & PyTorch bridges
├── baselines/         # Fairly tuned build scripts for 10 competing systems (mmCIF, Zstd, BinaryCIF, Parquet, Vortex, Lance, ClickHouse, PostGIS, Zarr v3, WebDataset)
├── bench/             # PDBBench harness (Q1-Q11, ML1-ML3, ColdCacheController fadvise+/proc/self/io, ablations)
├── tests/             # Independent pytest & corpus verification suites + 12 audit reports
├── manifests/         # Canonical schema, 120-CCD buffer list, deterministic slice specs
├── env/               # Zero-sudo, zero-Docker user-space environment setup
├── results/           # Verified raw JSON/JSONL/CSV benchmark logs (3,575 trials)
├── paper/             # PVLDB Vol. 20 LaTeX manuscript, TikZ Fig 2, automated macro/figure scripts, compiled main.pdf
└── artifact/          # PVLDB Reproducibility Guide, one-command reproduce.sh, checklist
```

## Reproducing the Paper & Artifact

See [`artifact/README.md`](artifact/README.md) for full hardware requirements, step-by-step commands, and one-command reproduction via:

```bash
bash artifact/reproduce.sh --scale 1pct --pdb-dir /path/to/cif_all --work-dir /path/to/work
```
