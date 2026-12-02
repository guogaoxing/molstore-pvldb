#!/usr/bin/env python3
"""Export deterministic slice TSV job manifests from corpus_manifest.parquet for molstore_cli ingest."""
from __future__ import annotations

import argparse
from pathlib import Path
import pyarrow.parquet as pq


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="Path to corpus_manifest.parquet")
    ap.add_argument("--out-dir", required=True, help="Output directory for slice_*.tsv")
    ap.add_argument("--slices", nargs="+", default=["1pct", "10pct", "25pct", "50pct", "100pct"])
    ap.add_argument("--asym-root", default="/n1_ssd2/share/data/pdb/cif_all_260510/unfiltered_asym_mmcifs")
    ap.add_argument("--asm-root", default="/n1_ssd2/share/data/pdb/cif_all_260510/unfiltered_assembly_mmcifs")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tbl = pq.read_table(args.manifest)
    df = tbl.to_pandas()
    cols = set(df.columns)
    print(f"[export_manifest_tsv] Loaded {len(df)} entries; columns={sorted(cols)}")

    for sl in args.slices:
        if sl == "100pct":
            sub = df
        else:
            col = None
            for cand in (f"in_{sl}", f"slice_{sl}", f"is_{sl}"):
                if cand in cols:
                    col = cand
                    break
            if col is None:
                raise KeyError(f"Slice column for {sl} not found in {sorted(cols)}")
            sub = df[df[col].astype(bool)]

        out_tsv = out_dir / f"slice_{sl}.tsv"
        has_mod = "modality_mask" in cols
        with open(out_tsv, "w", encoding="utf-8") as fh:
            fh.write("pdb_id\tasym_path\tfile_bytes\tasm1_path\tmodality_mask\thas_protein\thas_nonbuf_ligand\thas_nucleic\n")
            for row in sub.itertuples(index=False):
                pid = str(getattr(row, "pdb_id")).lower()
                asym_p = getattr(row, "asym_path", "") if "asym_path" in cols else ""
                if not asym_p:
                    asym_p = f"{args.asym_root}/{pid[1:3]}/{pid}.cif"
                fbytes = int(getattr(row, "asym_bytes", 0)) if "asym_bytes" in cols else (
                    int(getattr(row, "file_bytes", 0)) if "file_bytes" in cols else 0
                )
                asm1_p = getattr(row, "asm1_path", "") if "asm1_path" in cols else ""
                if not asm1_p:
                    asm1_p = f"{args.asm_root}/{pid[1:3]}/{pid}-assembly1.cif"
                if has_mod:
                    mm = int(getattr(row, "modality_mask", 0))
                    hp = int(bool(getattr(row, "has_protein", False))) if "has_protein" in cols else 0
                    hl = int(bool(getattr(row, "has_nonbuf_ligand", False))) if "has_nonbuf_ligand" in cols else 0
                    hn = int(bool(getattr(row, "has_dna", False)) or bool(getattr(row, "has_rna", False)))
                    fh.write(f"{pid}\t{asym_p}\t{fbytes}\t{asm1_p}\t{mm}\t{hp}\t{hl}\t{hn}\n")
                else:
                    fh.write(f"{pid}\t{asym_p}\t{fbytes}\t{asm1_p}\n")
        print(f"  wrote {out_tsv} ({len(sub)} entries)")


if __name__ == "__main__":
    main()
