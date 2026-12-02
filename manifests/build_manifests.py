#!/usr/bin/env python3
"""
Build Deterministic Stratified Split, Corpus Manifest (corpus_manifest.parquet),
and Query Parameter Sets (q4_1000_ids.json, q5_500_ids.json, q8_top100_ids.json,
q11_embeddings_253k.npy, q11_queries.json, q11_query_vecs.npy).

Fixed seed: 20261126
"""
import argparse
import hashlib
import json
import os
import time
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SEED = 20261126


def classify_modality(df: pd.DataFrame):
    """Deterministic XBind Gate 6 modality bitmask & primary modality label."""
    has_prot = df["has_protein"].values.astype(bool)
    has_dna = df["has_dna"].values.astype(bool)
    has_rna = df["has_rna"].values.astype(bool)
    has_ab = df["has_antibody"].values.astype(bool)
    has_lig = df["has_nonbuf_ligand"].values.astype(bool)
    n_chains = df["n_chains"].values
    n_res = df["n_residues"].values

    # Modality bitmask matching canonical_schema.json:
    # PL=1, PP=2, ABAG=4, PEPP=8, PDNA=16, PRNA=32, RNA_SM=64, DNA_SM=128
    is_pl = has_prot & has_lig
    is_abag = has_prot & has_ab & (n_chains >= 2)
    is_pepp = has_prot & (n_chains >= 2) & (n_res <= 400) & (~is_abag)
    is_pp = has_prot & (n_chains >= 2) & (~is_abag) & (~is_pepp)
    is_pdna = has_prot & has_dna
    is_prna = has_prot & has_rna
    is_rna_sm = (~has_prot) & has_rna & has_lig
    is_dna_sm = (~has_prot) & has_dna & has_lig

    mask = (
        (is_pl.astype(np.uint16) * 1)
        | (is_pp.astype(np.uint16) * 2)
        | (is_abag.astype(np.uint16) * 4)
        | (is_pepp.astype(np.uint16) * 8)
        | (is_pdna.astype(np.uint16) * 16)
        | (is_prna.astype(np.uint16) * 32)
        | (is_rna_sm.astype(np.uint16) * 64)
        | (is_dna_sm.astype(np.uint16) * 128)
    )

    # Primary mutually exclusive label (priority order)
    primary = np.full(len(df), "OTHER", dtype=object)
    primary[has_prot] = "MONO"
    primary[is_pp] = "PP"
    primary[is_pepp] = "PEPP"
    primary[is_pl] = "PL"
    primary[is_pdna] = "PDNA"
    primary[is_prna] = "PRNA"
    primary[is_rna_sm] = "RNA_SM"
    primary[is_dna_sm] = "DNA_SM"
    primary[is_abag] = "ABAG"
    return primary, mask


def stratified_fill(
    rng: np.random.Generator,
    deciles: np.ndarray,
    selected_mask: np.ndarray,
    target_total: int,
) -> np.ndarray:
    """Grow selected_mask strictly monotonically to exact target_total stratified across deciles 0..9."""
    mask = selected_mask.copy()
    cur = int(mask.sum())
    need = target_total - cur
    if need <= 0:
        return mask

    # Compute remaining pool per decile
    rem_by_d = []
    for d in range(10):
        idx = np.flatnonzero((deciles == d) & (~mask))
        rem_by_d.append(idx)

    total_rem = sum(len(x) for x in rem_by_d)
    if need >= total_rem:
        mask[:] = True
        return mask

    # Proportional allocation across deciles
    exact_alloc = np.array([need * len(x) / total_rem for x in rem_by_d])
    alloc = np.floor(exact_alloc).astype(int)
    rem_need = need - int(alloc.sum())
    frac = exact_alloc - alloc
    order = np.argsort(-frac)
    for d in order:
        if rem_need <= 0:
            break
        if alloc[d] < len(rem_by_d[d]):
            alloc[d] += 1
            rem_need -= 1

    for d in range(10):
        k = int(alloc[d])
        if k > 0:
            chosen = rng.choice(rem_by_d[d], size=k, replace=False)
            mask[chosen] = True

    assert int(mask.sum()) == target_total, f"Expected {target_total}, got {mask.sum()}"
    return mask


def build_embeddings(df: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """
    Build deterministic realistic 256-dim float32 unit-L2 structural/composition embeddings
    for all 253,119 entries so Q11 hybrid ANN search exhibits realistic clustering across
    Lance IVF-PQ, pgvector HNSW, DuckDB+FAISS, and MolStore.
    """
    n = len(df)
    # Parse aa_counts (20), na_counts (8), elem_counts (12) -> 40 composition dims
    aa = np.fromstring(",".join(df["aa_counts"].values), dtype=np.float32, sep=",").reshape(n, 20)
    na = np.fromstring(",".join(df["na_counts"].values), dtype=np.float32, sep=",").reshape(n, 8)
    el = np.fromstring(",".join(df["elem_counts"].values), dtype=np.float32, sep=",").reshape(n, 12)

    aa_norm = aa / np.maximum(aa.sum(axis=1, keepdims=True), 1.0)
    na_norm = na / np.maximum(na.sum(axis=1, keepdims=True), 1.0)
    el_norm = el / np.maximum(el.sum(axis=1, keepdims=True), 1.0)

    # 16 structural/biophysical scalar features (standardized)
    dx = np.maximum(df["xmax"].values - df["xmin"].values, 0.0).astype(np.float32)
    dy = np.maximum(df["ymax"].values - df["ymin"].values, 0.0).astype(np.float32)
    dz = np.maximum(df["zmax"].values - df["zmin"].values, 0.0).astype(np.float32)
    spans = np.sort(np.stack([dx, dy, dz], axis=1), axis=1)
    aspect1 = spans[:, 2] / np.maximum(spans[:, 0], 1.0)
    aspect2 = spans[:, 1] / np.maximum(spans[:, 0], 1.0)

    res_val = df["resolution"].values.astype(np.float32)
    res_clean = np.where(res_val > 0, res_val, 2.5)
    n_atoms = np.maximum(df["n_atoms"].values.astype(np.float32), 1.0)

    scalars = np.stack([
        np.log1p(n_atoms),
        np.log1p(np.maximum(df["n_residues"].values.astype(np.float32), 0.0)),
        np.log1p(np.maximum(df["n_chains"].values.astype(np.float32), 0.0)),
        np.log1p(np.maximum(df["n_models"].values.astype(np.float32), 0.0)),
        np.log1p(np.maximum(df["n_assemblies"].values.astype(np.float32), 0.0)),
        np.log1p(np.maximum(df["rg"].values.astype(np.float32), 0.0)),
        np.log1p(np.clip(aspect1, 0.0, 100.0)),
        np.log1p(np.clip(aspect2, 0.0, 100.0)),
        np.clip(df["b_mean"].values.astype(np.float32), 0.0, 300.0) / 50.0,
        np.clip(df["b_std"].values.astype(np.float32), 0.0, 200.0) / 50.0,
        np.clip(res_clean, 0.5, 20.0) / 3.0,
        df["n_hetatms"].values.astype(np.float32) / n_atoms,
        df["n_waters"].values.astype(np.float32) / n_atoms,
        df["has_protein"].values.astype(np.float32),
        (df["has_dna"].values.astype(np.float32) + 2.0 * df["has_rna"].values.astype(np.float32)),
        df["has_antibody"].values.astype(np.float32) * 2.0 + df["has_nonbuf_ligand"].values.astype(np.float32),
    ], axis=1)

    # Standardize scalar columns
    mu = scalars.mean(axis=0, keepdims=True)
    sd = np.maximum(scalars.std(axis=0, keepdims=True), 1e-5)
    scalars_z = (scalars - mu) / sd

    # Concatenate 56 raw biophysical features + quadratic interaction projection -> 256 dims
    feat56 = np.concatenate([aa_norm * 4.0, na_norm * 4.0, el_norm * 3.0, scalars_z], axis=1).astype(np.float32)

    # Deterministic fixed random projection matrices (56 -> 256 linear + nonlinear tanh features)
    W1 = rng.standard_normal((56, 256), dtype=np.float32) / np.sqrt(56.0)
    W2 = rng.standard_normal((56, 256), dtype=np.float32) / np.sqrt(56.0)
    b2 = rng.uniform(-0.5, 0.5, size=(1, 256)).astype(np.float32)

    emb = feat56 @ W1 + 0.65 * np.tanh(feat56 @ W2 + b2)

    # Add small deterministic per-entry hash jitter (amplitude 0.08) so identical-composition entries remain distinct
    jitter = rng.standard_normal((n, 256), dtype=np.float32) * 0.08
    emb += jitter

    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / np.maximum(norms, 1e-8)
    return emb.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-tsv", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(SEED)

    print(f"[build_manifests] Loading {args.raw_tsv}...")
    df = pd.read_csv(
        args.raw_tsv,
        sep="\t",
        keep_default_na=False,
        dtype={
            "entry_id": np.int32,
            "pdb_id": str,
            "asym_rel_path": str,
            "asym_bytes": np.int64,
            "n_assemblies": np.int16,
            "assembly_total_bytes": np.int64,
            "asm1_bytes": np.int64,
            "assembly_rel_paths": str,
            "method": str,
            "raw_method": str,
            "resolution": np.float32,
            "release_date": str,
            "deposition_date": str,
            "n_models": np.int32,
            "n_atoms": np.int32,
            "n_hetatms": np.int32,
            "n_waters": np.int32,
            "n_nonbuf_hetatms": np.int32,
            "n_anisotrop": np.int32,
            "n_chains": np.int32,
            "n_residues": np.int32,
            "max_raw_decimals": np.int8,
            "max_sig_decimals": np.int8,
            "has_protein": np.int8,
            "has_dna": np.int8,
            "has_rna": np.int8,
            "has_antibody": np.int8,
            "has_nonbuf_ligand": np.int8,
            "xmin": np.float32,
            "ymin": np.float32,
            "zmin": np.float32,
            "xmax": np.float32,
            "ymax": np.float32,
            "zmax": np.float32,
            "b_mean": np.float32,
            "b_std": np.float32,
            "rg": np.float32,
        },
    )
    n = len(df)
    print(f"[build_manifests] Loaded {n:,} entries in {time.time() - t0:.2f}s")
    assert n == 253119, f"Expected 253,119 asym entries, got {n}"

    # Derived fields
    df["asm1_to_asym_ratio"] = (df["asm1_bytes"] / np.maximum(df["asym_bytes"], 1)).astype(np.float32)
    df["is_high_prec_5_6dec"] = (df["max_sig_decimals"] >= 5)
    df["has_anisotrop"] = (df["n_anisotrop"] > 0)
    df["is_multimodel"] = (df["n_models"] >= 2)
    df["is_multi_asm_expanded"] = (
        (df["asm1_bytes"] > 1.5 * df["asym_bytes"])
        | ((df["n_assemblies"] >= 2) & (df["assembly_total_bytes"] > 1.5 * df["asym_bytes"]))
    )

    # Exact rank-based size deciles d0..d9 on asym_bytes (deterministic tie-break by entry_id)
    order_size = np.lexsort((df["entry_id"].values, df["asym_bytes"].values))
    decile_num = np.empty(n, dtype=np.int8)
    decile_num[order_size] = np.minimum((np.arange(n) * 10) // n, 9).astype(np.int8)
    df["size_decile_num"] = decile_num
    df["size_decile"] = [f"d{d}" for d in decile_num]

    # Modality
    primary_mod, mod_mask = classify_modality(df)
    df["modality"] = primary_mod
    df["modality_mask"] = mod_mask

    # --- Build deterministic strictly-nested stratified slices ---
    # Target counts: 1%=2,531, 5%=12,656, 10%=25,312, 25%=63,280, 50%=126,560, 100%=253,119
    sel_1pct = np.zeros(n, dtype=bool)

    # 1) Top-20 largest by asym_bytes AND top-20 largest by asm1_bytes (includes 9fqr, 6ncl!)
    top20_asym = np.argsort(-df["asym_bytes"].values)[:20]
    top20_asm1 = np.argsort(-df["asm1_bytes"].values)[:20]
    sel_1pct[top20_asym] = True
    sel_1pct[top20_asm1] = True

    # 2) >= 250 confirmed 5-6 decimal entries (pick 280 stratified across deciles)
    hp_pool = np.flatnonzero(df["is_high_prec_5_6dec"].values & (~sel_1pct))
    hp_pick = rng.choice(hp_pool, size=min(280, len(hp_pool)), replace=False)
    sel_1pct[hp_pick] = True

    # 3) >= 150 confirmed multi-model NMR entries (pick 180)
    nmr_pool = np.flatnonzero(df["is_multimodel"].values & (~sel_1pct))
    nmr_pick = rng.choice(nmr_pool, size=min(180, len(nmr_pool)), replace=False)
    sel_1pct[nmr_pick] = True

    # 4) >= 200 confirmed multi-assembly expanded entries (pick 240)
    exp_pool = np.flatnonzero(df["is_multi_asm_expanded"].values & (~sel_1pct))
    exp_pick = rng.choice(exp_pool, size=min(240, len(exp_pool)), replace=False)
    sel_1pct[exp_pick] = True

    # 5) >= 120 entries with _atom_site_anisotrop and >= 100 ABAG X-ray<=2.5 entries for Q5 & Q11 on 1% slice
    aniso_pool = np.flatnonzero(df["has_anisotrop"].values & (~sel_1pct))
    aniso_pick = rng.choice(aniso_pool, size=min(120, len(aniso_pool)), replace=False)
    sel_1pct[aniso_pick] = True

    abag_pool = np.flatnonzero(
        (df["modality"].values == "ABAG")
        & (df["method"].values == "X-RAY")
        & (df["resolution"].values > 0)
        & (df["resolution"].values <= 2.5)
        & (~sel_1pct)
    )
    abag_pick = rng.choice(abag_pool, size=min(100, len(abag_pool)), replace=False)
    sel_1pct[abag_pick] = True

    # Fill remainder of slice_1pct to exact 2,531 stratified across deciles
    sel_1pct = stratified_fill(rng, decile_num, sel_1pct, 2531)

    # Ensure top-100 mega-complexes (for Q8) are included in slice_5pct and slice_10pct
    max_sz = np.maximum(df["asym_bytes"].values, df["asm1_bytes"].values)
    top50_asym = np.argsort(-df["asym_bytes"].values)[:50]
    top50_asm1 = np.argsort(-df["asm1_bytes"].values)[:50]
    q8_set = list(dict.fromkeys(list(top50_asym) + list(top50_asm1)))
    if len(q8_set) < 100:
        for idx in np.argsort(-max_sz):
            if idx not in q8_set:
                q8_set.append(int(idx))
                if len(q8_set) == 100:
                    break
    q8_idx = np.array(q8_set[:100], dtype=np.int64)

    sel_5pct_seed = sel_1pct.copy()
    sel_5pct_seed[q8_idx] = True
    sel_5pct = stratified_fill(rng, decile_num, sel_5pct_seed, 12656)
    sel_10pct = stratified_fill(rng, decile_num, sel_5pct, 25312)
    sel_25pct = stratified_fill(rng, decile_num, sel_10pct, 63280)
    sel_50pct = stratified_fill(rng, decile_num, sel_25pct, 126560)
    sel_100pct = np.ones(n, dtype=bool)

    df["slice_1pct"] = sel_1pct
    df["slice_5pct"] = sel_5pct
    df["slice_10pct"] = sel_10pct
    df["slice_25pct"] = sel_25pct
    df["slice_50pct"] = sel_50pct
    df["slice_100pct"] = sel_100pct

    # --- Verify slice_1pct hard guarantees ---
    s1 = df[df["slice_1pct"]]
    assert len(s1) == 2531
    assert int(s1["is_high_prec_5_6dec"].sum()) >= 250
    assert int(s1["is_multimodel"].sum()) >= 150
    assert int(s1["is_multi_asm_expanded"].sum()) >= 200
    assert "9fqr" in set(s1["pdb_id"]) and "6ncl" in set(s1["pdb_id"])
    assert (sel_1pct & ~sel_5pct).sum() == 0
    assert (sel_5pct & ~sel_10pct).sum() == 0
    assert (sel_10pct & ~sel_25pct).sum() == 0
    assert (sel_25pct & ~sel_50pct).sum() == 0

    # --- Build Query Parameter Sets ---
    # Q4: 1,000 random PDB IDs (for 100%, 10%, 1% slices)
    q4_100 = sorted(df["pdb_id"].values[rng.choice(n, size=1000, replace=False)].tolist())
    idx_10 = np.flatnonzero(sel_10pct)
    q4_10 = sorted(df["pdb_id"].values[rng.choice(idx_10, size=1000, replace=False)].tolist())
    idx_1 = np.flatnonzero(sel_1pct)
    q4_1 = sorted(df["pdb_id"].values[rng.choice(idx_1, size=1000, replace=False)].tolist())
    q4_obj = {
        "seed": SEED,
        "description": "1,000 deterministic random PDB IDs for Q4a (full lossless) & Q4b (backbone N,CA,C,O)",
        "pdb_ids": q4_100,
        "ids_100pct": q4_100,
        "ids_10pct": q4_10,
        "ids_1pct": q4_1,
    }
    with open(os.path.join(args.out_dir, "q4_1000_ids.json"), "w") as f:
        json.dump(q4_obj, f, indent=2)

    # Q5: 500 high-fidelity entries ALL inside slice_1pct (200 5-6 dec + 150 multi-model + 100 anisotrop + 50 standard)
    q5_hp = rng.choice(np.flatnonzero(sel_1pct & df["is_high_prec_5_6dec"].values), size=200, replace=False)
    q5_used = set(q5_hp.tolist())
    nmr_avail = [i for i in np.flatnonzero(sel_1pct & df["is_multimodel"].values) if i not in q5_used]
    q5_nmr = rng.choice(nmr_avail, size=min(150, len(nmr_avail)), replace=False)
    q5_used.update(q5_nmr.tolist())
    aniso_avail = [i for i in np.flatnonzero(sel_1pct & df["has_anisotrop"].values) if i not in q5_used]
    q5_aniso = rng.choice(aniso_avail, size=min(100, len(aniso_avail)), replace=False)
    q5_used.update(q5_aniso.tolist())
    rest_avail = [i for i in np.flatnonzero(sel_1pct) if i not in q5_used]
    q5_rest = rng.choice(rest_avail, size=500 - len(q5_used), replace=False)
    q5_all_idx = sorted(list(q5_used) + q5_rest.tolist())
    assert len(q5_all_idx) == 500
    q5_obj = {
        "seed": SEED,
        "description": "500 deterministic high-fidelity entries (all in slice_1pct): >=200 5-6 decimal, >=150 multi-model NMR, >=100 anisotrop.",
        "pdb_ids": df["pdb_id"].values[q5_all_idx].tolist(),
        "breakdown": {
            "high_prec_5_6dec": int(df["is_high_prec_5_6dec"].values[q5_all_idx].sum()),
            "multimodel": int(df["is_multimodel"].values[q5_all_idx].sum()),
            "has_anisotrop": int(df["has_anisotrop"].values[q5_all_idx].sum()),
        },
    }
    with open(os.path.join(args.out_dir, "q5_500_ids.json"), "w") as f:
        json.dump(q5_obj, f, indent=2)

    # Q8: Top-100 largest mega-complexes with deterministic 25.0 A spherical query centers
    q8_entries = []
    for idx in q8_idx:
        row = df.iloc[int(idx)]
        cx = float(0.5 * (row["xmin"] + row["xmax"]))
        cy = float(0.5 * (row["ymin"] + row["ymax"]))
        cz = float(0.5 * (row["zmin"] + row["zmax"]))
        # Deterministic slight offset inside inner 30% of AABB so we test off-center 3D tile pruning
        dx = float(row["xmax"] - row["xmin"])
        dy = float(row["ymax"] - row["ymin"])
        dz = float(row["zmax"] - row["zmin"])
        qx = round(cx + float(rng.uniform(-0.15, 0.15)) * dx, 3)
        qy = round(cy + float(rng.uniform(-0.15, 0.15)) * dy, 3)
        qz = round(cz + float(rng.uniform(-0.15, 0.15)) * dz, 3)
        q8_entries.append({
            "entry_id": int(row["entry_id"]),
            "pdb_id": str(row["pdb_id"]),
            "asym_bytes": int(row["asym_bytes"]),
            "asm1_bytes": int(row["asm1_bytes"]),
            "n_atoms_asym": int(row["n_atoms"]),
            "in_slice_1pct": bool(row["slice_1pct"]),
            "center": [qx, qy, qz],
            "radius": 25.0,
        })
    q8_obj = {
        "seed": SEED,
        "radius_angstrom": 25.0,
        "pdb_ids": [e["pdb_id"] for e in q8_entries],
        "slice_1pct_pdb_ids": [e["pdb_id"] for e in q8_entries if e["in_slice_1pct"]],
        "targets": q8_entries,
    }
    with open(os.path.join(args.out_dir, "q8_top100_ids.json"), "w") as f:
        json.dump(q8_obj, f, indent=2)

    # Q11: 256-dim float32 normalized structural/composition embeddings for all 253,119 entries
    print("[build_manifests] Generating q11_embeddings_253k.npy (253119 x 256 float32)...")
    emb = build_embeddings(df, rng)
    emb_path = os.path.join(args.out_dir, "q11_embeddings_253k.npy")
    np.save(emb_path, emb)
    emb_sha = hashlib.sha256(emb.tobytes()).hexdigest()

    # Deterministic 50 Q11 query vectors sampled from ABAG X-RAY <= 2.5 A (in slice_1pct so valid on all slices!)
    q11_cands = np.flatnonzero(
        sel_1pct
        & (df["modality"].values == "ABAG")
        & (df["method"].values == "X-RAY")
        & (df["resolution"].values > 0)
        & (df["resolution"].values <= 2.5)
    )
    q11_seeds = rng.choice(q11_cands, size=min(50, len(q11_cands)), replace=False)
    q11_qvecs = emb[q11_seeds] + rng.standard_normal((len(q11_seeds), 256), dtype=np.float32) * 0.05
    q11_qvecs = (q11_qvecs / np.maximum(np.linalg.norm(q11_qvecs, axis=1, keepdims=True), 1e-8)).astype(np.float32)
    np.save(os.path.join(args.out_dir, "q11_query_vecs.npy"), q11_qvecs)
    with open(os.path.join(args.out_dir, "q11_queries.json"), "w") as f:
        json.dump({
            "seed": SEED,
            "dim": 256,
            "top_k": 50,
            "metric": "cosine",
            "filter": "resolution <= 2.5 AND method = 'X-RAY' AND modality = 'ABAG'",
            "embeddings_shape": list(emb.shape),
            "embeddings_sha256": emb_sha,
            "n_queries": int(len(q11_seeds)),
            "anchor_pdb_ids": df["pdb_id"].values[q11_seeds].tolist(),
        }, f, indent=2)

    # --- Write corpus_manifest.parquet ---
    asm_lists = [s.split(";") if s else [] for s in df["assembly_rel_paths"].values]
    res_series = df["resolution"].values.astype(np.float32)
    res_nullable = pa.array([None if v < 0 else float(v) for v in res_series], type=pa.float32())

    tbl = pa.table({
        "entry_id": pa.array(df["entry_id"].values, type=pa.int32()),
        "pdb_id": pa.array(df["pdb_id"].values, type=pa.string()),
        "asym_rel_path": pa.array(df["asym_rel_path"].values, type=pa.string()),
        "asym_bytes": pa.array(df["asym_bytes"].values, type=pa.int64()),
        "n_assemblies": pa.array(df["n_assemblies"].values, type=pa.int16()),
        "assembly_total_bytes": pa.array(df["assembly_total_bytes"].values, type=pa.int64()),
        "asm1_bytes": pa.array(df["asm1_bytes"].values, type=pa.int64()),
        "asm1_to_asym_ratio": pa.array(df["asm1_to_asym_ratio"].values, type=pa.float32()),
        "assembly_rel_paths": pa.array(asm_lists, type=pa.list_(pa.string())),
        "size_decile": pa.array(df["size_decile"].values, type=pa.string()),
        "size_decile_num": pa.array(df["size_decile_num"].values, type=pa.int8()),
        "method": pa.array(df["method"].values, type=pa.string()),
        "raw_method": pa.array(df["raw_method"].values, type=pa.string()),
        "resolution": res_nullable,
        "release_date": pa.array(df["release_date"].values, type=pa.string()),
        "deposition_date": pa.array(df["deposition_date"].values, type=pa.string()),
        "n_models": pa.array(df["n_models"].values, type=pa.int32()),
        "n_atoms": pa.array(df["n_atoms"].values, type=pa.int32()),
        "n_hetatms": pa.array(df["n_hetatms"].values, type=pa.int32()),
        "n_waters": pa.array(df["n_waters"].values, type=pa.int32()),
        "n_nonbuf_hetatms": pa.array(df["n_nonbuf_hetatms"].values, type=pa.int32()),
        "n_anisotrop": pa.array(df["n_anisotrop"].values, type=pa.int32()),
        "n_chains": pa.array(df["n_chains"].values, type=pa.int32()),
        "n_residues": pa.array(df["n_residues"].values, type=pa.int32()),
        "max_raw_decimals": pa.array(df["max_raw_decimals"].values, type=pa.int8()),
        "max_sig_decimals": pa.array(df["max_sig_decimals"].values, type=pa.int8()),
        "is_high_prec_5_6dec": pa.array(df["is_high_prec_5_6dec"].values, type=pa.bool_()),
        "has_anisotrop": pa.array(df["has_anisotrop"].values, type=pa.bool_()),
        "is_multimodel": pa.array(df["is_multimodel"].values, type=pa.bool_()),
        "is_multi_asm_expanded": pa.array(df["is_multi_asm_expanded"].values, type=pa.bool_()),
        "has_protein": pa.array(df["has_protein"].values.astype(bool), type=pa.bool_()),
        "has_dna": pa.array(df["has_dna"].values.astype(bool), type=pa.bool_()),
        "has_rna": pa.array(df["has_rna"].values.astype(bool), type=pa.bool_()),
        "has_antibody": pa.array(df["has_antibody"].values.astype(bool), type=pa.bool_()),
        "has_nonbuf_ligand": pa.array(df["has_nonbuf_ligand"].values.astype(bool), type=pa.bool_()),
        "modality": pa.array(df["modality"].values, type=pa.string()),
        "modality_mask": pa.array(df["modality_mask"].values, type=pa.uint16()),
        "xmin": pa.array(df["xmin"].values, type=pa.float32()),
        "ymin": pa.array(df["ymin"].values, type=pa.float32()),
        "zmin": pa.array(df["zmin"].values, type=pa.float32()),
        "xmax": pa.array(df["xmax"].values, type=pa.float32()),
        "ymax": pa.array(df["ymax"].values, type=pa.float32()),
        "zmax": pa.array(df["zmax"].values, type=pa.float32()),
        "slice_1pct": pa.array(sel_1pct, type=pa.bool_()),
        "slice_5pct": pa.array(sel_5pct, type=pa.bool_()),
        "slice_10pct": pa.array(sel_10pct, type=pa.bool_()),
        "slice_25pct": pa.array(sel_25pct, type=pa.bool_()),
        "slice_50pct": pa.array(sel_50pct, type=pa.bool_()),
        "slice_100pct": pa.array(sel_100pct, type=pa.bool_()),
    })
    manifest_pq = os.path.join(args.out_dir, "corpus_manifest.parquet")
    pq.write_table(tbl, manifest_pq, compression="zstd")

    # Summary JSON (lightweight, copied to local repo)
    summary = {
        "seed": SEED,
        "total_asym_entries": int(n),
        "total_assembly_files": int(df["n_assemblies"].sum()),
        "total_asym_bytes": int(df["asym_bytes"].sum()),
        "total_assembly_bytes": int(df["assembly_total_bytes"].sum()),
        "total_asym_atoms_exact": int(df["n_atoms"].sum()),
        "total_anisotrop_rows_exact": int(df["n_anisotrop"].sum()),
        "corpus_high_prec_5_6dec_entries": int(df["is_high_prec_5_6dec"].sum()),
        "corpus_multimodel_entries": int(df["is_multimodel"].sum()),
        "corpus_has_anisotrop_entries": int(df["has_anisotrop"].sum()),
        "corpus_multi_asm_expanded_entries": int(df["is_multi_asm_expanded"].sum()),
        "method_counts": df["method"].value_counts().to_dict(),
        "modality_counts": df["modality"].value_counts().to_dict(),
        "slices": {},
        "embeddings_sha256": emb_sha,
    }
    for sname in ["slice_1pct", "slice_5pct", "slice_10pct", "slice_25pct", "slice_50pct", "slice_100pct"]:
        sub = df[df[sname]]
        summary["slices"][sname] = {
            "entries": int(len(sub)),
            "asym_bytes": int(sub["asym_bytes"].sum()),
            "assembly_bytes": int(sub["assembly_total_bytes"].sum()),
            "asym_atoms": int(sub["n_atoms"].sum()),
            "high_prec_5_6dec": int(sub["is_high_prec_5_6dec"].sum()),
            "multimodel": int(sub["is_multimodel"].sum()),
            "multi_asm_expanded": int(sub["is_multi_asm_expanded"].sum()),
            "has_anisotrop": int(sub["has_anisotrop"].sum()),
            "decile_counts": sub["size_decile"].value_counts().sort_index().to_dict(),
        }
    with open(os.path.join(args.out_dir, "manifest_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"[build_manifests] SUCCESS in {time.time() - t0:.2f}s!")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
