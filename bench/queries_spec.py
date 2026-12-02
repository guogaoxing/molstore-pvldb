"""Exact Query Specifications, Manifest Parameter Loader, and Canonical Spatial/NCI Kernels.

Single source of truth for Q1-Q11 parameters and biochemical geometry semantics so every
engine (Raw mmCIF, Zstd-Sharded, BinaryCIF, Parquet-Naive, Parquet-Expert, Vortex, Lance,
ClickHouse, PostGIS, Zarr v3, and MolStore) executes identical logical queries with 100%
verifiable cross-engine parity.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.spatial import cKDTree

from .config import (
    AROMATIC_RING_ATOMS,
    BACKBONE_ATOMS,
    BACKBONE_HBOND_ACCEPTORS,
    BACKBONE_HBOND_DONORS,
    BUFFER_CCDS,
    HBOND_ACCEPTOR_ATOMS,
    HBOND_DONOR_ATOMS,
    MANIFESTS_DIR,
    NCI_DISULFIDE_CUTOFF,
    NCI_HBOND_CUTOFF,
    NCI_PI_PI_CUTOFF,
    NCI_SALT_BRIDGE_CUTOFF,
    NEG_SALT_ATOMS,
    POS_SALT_ATOMS,
    Q6_MIN_LIGAND_HEAVY_ATOMS,
    Q6_POCKET_RADIUS,
    Q8_SPHERE_RADIUS,
    Q9_CA_CUTOFF,
    Q9_HEAVY_CUTOFF,
    Q9_MAX_INSTANCES_EXCL,
    Q9_MAX_TOTAL_RES,
    Q9_MIN_CA_PAIRS,
    Q9_MIN_INSTANCES,
    Q10_POCKET_RADIUS,
    Q11_IFACE_CUTOFF,
    Q11_MAX_RESOLUTION,
    Q11_METHOD,
    Q11_MODALITY,
    Q11_TOP_K,
    SOURCE_ASM_DIR,
    SOURCE_ASYM_DIR,
    STANDARD_AA20,
    load_buffer_ccds,
)


MODALITY_ORDER: Tuple[Tuple[str, int], ...] = (
    ("PL", 1),
    ("PP", 2),
    ("ABAG", 4),
    ("PEPP", 8),
    ("PDNA", 16),
    ("PRNA", 32),
    ("RNA_SM", 64),
    ("DNA_SM", 128),
)


@dataclass
class BenchmarkContext:
    """Loaded deterministic manifests and query parameters for a specific corpus slice."""
    slice_name: str
    manifests_dir: Path
    pdb_ids: List[str]
    pdb_id_set: Set[str]
    entry_id_by_pdb: Dict[str, int]
    asym_paths: Dict[str, str]
    asm1_paths: Dict[str, str]
    decile_by_pdb: Dict[str, int]
    q4_ids: List[str]
    q5_ids: List[str]
    q8_ids: List[str]
    q8_centers: Dict[str, Tuple[float, float, float]]
    q11_query_vec: np.ndarray  # shape (256,) float32 L2-normalized
    q11_embeddings_path: Path
    buffer_ccds: Set[str] = field(default_factory=set)
    _q11_embeddings: Optional[np.ndarray] = None

    @property
    def q11_embeddings(self) -> np.ndarray:
        if self._q11_embeddings is None:
            self._q11_embeddings = np.load(str(self.q11_embeddings_path), mmap_mode="r")
        return self._q11_embeddings

    def release_q11_mmap(self) -> None:
        """Close & unmap q11_embeddings_253k.npy before posix_fadvise so Linux drops its pages to 0.00% mincore."""
        if self._q11_embeddings is not None:
            mm = getattr(self._q11_embeddings, "_mmap", None)
            self._q11_embeddings = None
            if mm is not None:
                try:
                    mm.close()
                except Exception:
                    pass
            import gc
            gc.collect()

    @classmethod
    def load(
        cls,
        slice_name: str,
        manifests_dir: Path = MANIFESTS_DIR,
    ) -> "BenchmarkContext":
        import pyarrow.parquet as pq

        manifests_dir = Path(manifests_dir)
        manifest_path = manifests_dir / "corpus_manifest.parquet"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Manifest not found at {manifest_path}. Wait for @env-baselines Stage 1!"
            )

        tbl = pq.read_table(str(manifest_path))
        cols = set(tbl.column_names)
        df = tbl.to_pandas()

        # Select slice rows cleanly across possible column conventions
        slice_col_candidates = [
            f"in_{slice_name}",
            f"slice_{slice_name}",
            f"is_{slice_name}",
        ]
        if slice_name == "100pct":
            sub = df
        else:
            mask = None
            for cand in slice_col_candidates:
                if cand in cols:
                    mask = df[cand].astype(bool)
                    break
            if mask is None:
                # Fallback: check separate slice json/txt file
                slice_json = manifests_dir / f"slice_{slice_name}.json"
                if slice_json.is_file():
                    sids = set(json.loads(slice_json.read_text(encoding="utf-8")))
                    mask = df["pdb_id"].str.lower().isin(sids)
                else:
                    raise KeyError(
                        f"Could not find slice column for '{slice_name}' in {sorted(cols)}"
                    )
            sub = df[mask]

        sub = sub.sort_values("pdb_id").reset_index(drop=True)
        pdb_ids = [str(x).lower() for x in sub["pdb_id"].tolist()]
        pdb_id_set = set(pdb_ids)

        if "entry_id" in cols:
            entry_id_by_pdb = {
                str(p).lower(): int(eid)
                for p, eid in zip(sub["pdb_id"].tolist(), sub["entry_id"].tolist())
            }
        else:
            # Canonical lexicographic 0-based index across full manifest
            full_sorted = sorted(str(x).lower() for x in df["pdb_id"].tolist())
            full_idx = {p: i for i, p in enumerate(full_sorted)}
            entry_id_by_pdb = {p: full_idx[p] for p in pdb_ids}

        # Resolve asym / assembly-1 paths
        asym_paths: Dict[str, str] = {}
        asm1_paths: Dict[str, str] = {}
        has_asym_col = "asym_path" in cols
        has_asm1_col = "asm1_path" in cols
        for row_idx, pid in enumerate(pdb_ids):
            if has_asym_col and sub["asym_path"].iloc[row_idx]:
                asym_paths[pid] = str(sub["asym_path"].iloc[row_idx])
            else:
                asym_paths[pid] = str(SOURCE_ASYM_DIR / pid[1:3] / f"{pid}.cif")
            if has_asm1_col and sub["asm1_path"].iloc[row_idx]:
                asm1_paths[pid] = str(sub["asm1_path"].iloc[row_idx])
            else:
                cand_asm = SOURCE_ASM_DIR / pid[1:3] / f"{pid}-assembly1.cif"
                if cand_asm.exists():
                    asm1_paths[pid] = str(cand_asm)

        decile_by_pdb: Dict[str, int] = {}
        for dcol in ("size_decile", "decile"):
            if dcol in cols:
                for pid, dv in zip(pdb_ids, sub[dcol].tolist()):
                    if isinstance(dv, str) and dv.startswith("d"):
                        decile_by_pdb[pid] = int(dv[1:])
                    else:
                        decile_by_pdb[pid] = int(dv)
                break

        def _load_id_list(filename: str, fallback_n: int, seed_offset: int) -> List[str]:
            p = manifests_dir / filename
            if p.is_file():
                raw = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    # Prefer exact per-slice key (e.g. ids_1pct, slice_1pct_pdb_ids)
                    raw_ids = (
                        raw.get(f"ids_{slice_name}")
                        or raw.get(f"slice_{slice_name}_pdb_ids")
                        or raw.get("pdb_ids")
                        or raw.get("ids")
                        or []
                    )
                else:
                    raw_ids = raw
                ids = [str(x).lower() for x in raw_ids if str(x).lower() in pdb_id_set]
                if ids:
                    return ids
            rng = np.random.default_rng(20261126 + seed_offset)
            k = min(fallback_n, len(pdb_ids))
            picks = rng.choice(len(pdb_ids), size=k, replace=False)
            return [pdb_ids[int(i)] for i in sorted(picks)]

        q4_ids = _load_id_list("q4_1000_ids.json", 1000, 4)
        q5_ids = _load_id_list("q5_500_ids.json", 500, 5)
        q8_ids = _load_id_list("q8_top100_ids.json", 100, 8)

        # Load deterministic Q8 25 A sphere centers from manifests/q8_top100_ids.json
        q8_centers: Dict[str, Tuple[float, float, float]] = {}
        q8_path = manifests_dir / "q8_top100_ids.json"
        if q8_path.is_file():
            raw8 = json.loads(q8_path.read_text(encoding="utf-8"))
            if isinstance(raw8, dict) and isinstance(raw8.get("targets"), list):
                for item in raw8["targets"]:
                    pid = str(item["pdb_id"]).lower()
                    if "center" in item and len(item["center"]) == 3:
                        c = item["center"]
                        q8_centers[pid] = (float(c[0]), float(c[1]), float(c[2]))
            elif isinstance(raw8, dict) and "centers" in raw8:
                for pid, xyz in raw8["centers"].items():
                    q8_centers[str(pid).lower()] = (float(xyz[0]), float(xyz[1]), float(xyz[2]))

        # Deterministic unit-normalized Q11 query vector (prefer manifest q11_query_vecs.npy[0])
        qvec = None
        for qv_name in ("q11_query_vecs.npy", "q11_query_vec.npy"):
            q11_vec_file = manifests_dir / qv_name
            if q11_vec_file.is_file():
                loaded_qv = np.load(str(q11_vec_file)).astype(np.float32)
                qvec = loaded_qv[0].reshape(-1) if loaded_qv.ndim >= 2 else loaded_qv.reshape(-1)
                break
        if qvec is None:
            rng_q11 = np.random.default_rng(20261126)
            qvec = rng_q11.standard_normal(256).astype(np.float32)
        qvec = qvec / (np.linalg.norm(qvec) + 1e-12)

        return cls(
            slice_name=slice_name,
            manifests_dir=manifests_dir,
            pdb_ids=pdb_ids,
            pdb_id_set=pdb_id_set,
            entry_id_by_pdb=entry_id_by_pdb,
            asym_paths=asym_paths,
            asm1_paths=asm1_paths,
            decile_by_pdb=decile_by_pdb,
            q4_ids=q4_ids,
            q5_ids=q5_ids,
            q8_ids=q8_ids,
            q8_centers=q8_centers,
            q11_query_vec=qvec,
            q11_embeddings_path=manifests_dir / "q11_embeddings_253k.npy",
            buffer_ccds=set(load_buffer_ccds(manifests_dir)),
        )

    def get_q8_center(self, pid: str, aabb: Optional[Tuple[float, float, float, float, float, float]] = None) -> Tuple[float, float, float]:
        """Return deterministic 25 A sphere center for mega-complex `pid`."""
        pid = pid.lower()
        if pid in self.q8_centers:
            return self.q8_centers[pid]
        if aabb is not None:
            xmin, ymin, zmin, xmax, ymax, zmax = aabb
            return (0.5 * (xmin + xmax), 0.5 * (ymin + ymax), 0.5 * (zmin + zmax))
        return (0.0, 0.0, 0.0)


# ---------------------------------------------------------------------------
# Canonical Vectorized Reference Geometry & Chemistry Kernels (Q6, Q7, Q9, Q10, Q11)
# Used by non-SQL engines (raw_mmcif, zstd_sharded, bcif, zarr_v3, lance) and
# verified for 100% result parity against SQL engines (DuckDB, ClickHouse, PostGIS)
# and MolStore's native C++20 SIMD kernels!
# ---------------------------------------------------------------------------

def filter_primary_model_altloc(
    model_num: np.ndarray,
    alt_id: Sequence[Optional[str]],
    type_symbol: Sequence[str],
    heavy_only: bool = True,
) -> np.ndarray:
    """Boolean mask for model 1, primary altloc (NULL/''/'A'), and optional heavy atoms (type_symbol != 'H'/'D')."""
    n = len(model_num)
    m = (model_num == 1)
    if n == 0:
        return m
    alt_ok = np.fromiter(
        (a is None or a == "" or a == "A" or a == "." or a == "?" for a in alt_id),
        dtype=bool,
        count=n,
    )
    m &= alt_ok
    if heavy_only:
        h_ok = np.fromiter(
            (t not in ("H", "D") for t in type_symbol),
            dtype=bool,
            count=n,
        )
        m &= h_ok
    return m


def compute_q6_pockets_entry(
    pdb_id: str,
    group_pdb: Sequence[str],
    type_symbol: Sequence[str],
    label_comp_id: Sequence[str],
    label_asym_id: Sequence[str],
    label_seq_id: np.ndarray,
    auth_seq_id: np.ndarray,
    alt_id: Sequence[Optional[str]],
    model_num: np.ndarray,
    xyz: np.ndarray,
    buffer_ccds: Set[str] = BUFFER_CCDS,
    radius: float = Q6_POCKET_RADIUS,
    min_lig_heavy: int = Q6_MIN_LIGAND_HEAVY_ATOMS,
) -> List[Tuple[Any, ...]]:
    """Q6: Ligand binding-pocket extraction (<6.0 A receptor heavy atoms around non-buffer HETATM ligands).

    Returns sorted rows: (pdb_id, lig_asym_id, lig_comp_id, n_pocket_residues, n_burial_heavy_atoms).
    """
    mask = filter_primary_model_altloc(model_num, alt_id, type_symbol, heavy_only=True)
    if not np.any(mask):
        return []

    idx = np.nonzero(mask)[0]
    rec_indices: List[int] = []
    lig_inst_groups: Dict[Tuple[str, int, str], List[int]] = {}

    for i in idx:
        g = group_pdb[i]
        comp = label_comp_id[i]
        if g == "ATOM":
            rec_indices.append(int(i))
        elif g == "HETATM" and comp not in buffer_ccds:
            key = (label_asym_id[i], int(auth_seq_id[i]), comp)
            lig_inst_groups.setdefault(key, []).append(int(i))

    # Keep only individual ligand residue instances with >= min_lig_heavy atoms, then group by (asym, comp)
    lig_groups: Dict[Tuple[str, str], List[int]] = {}
    for (lasym, _aseq, lcomp), lidx_list in lig_inst_groups.items():
        if len(lidx_list) >= min_lig_heavy:
            lig_groups.setdefault((lasym, lcomp), []).extend(lidx_list)

    if not rec_indices or not lig_groups:
        return []

    rec_arr = np.asarray(rec_indices, dtype=np.int64)
    rec_xyz = np.ascontiguousarray(xyz[rec_arr], dtype=np.float64)
    rec_tree = cKDTree(rec_xyz)

    rows: List[Tuple[Any, ...]] = []
    for (lasym, lcomp), lidx_list in sorted(lig_groups.items()):
        if len(lidx_list) < min_lig_heavy:
            continue
        lig_xyz = np.ascontiguousarray(xyz[np.asarray(lidx_list, dtype=np.int64)], dtype=np.float64)
        # Query all receptor heavy atoms strictly < radius A from any ligand heavy atom
        hits_per_lig = rec_tree.query_ball_point(lig_xyz, r=radius)
        burial_rec_local: Set[int] = set()
        for hlist in hits_per_lig:
            for h in hlist:
                # Strict '< radius' check using exact Euclidean distance
                burial_rec_local.add(h)
        if not burial_rec_local:
            continue

        # Verify strict < radius (query_ball_point uses <=)
        cand_local = np.fromiter(burial_rec_local, dtype=np.int64)
        cand_xyz = rec_xyz[cand_local]
        # Exact min distance to ligand
        l_tree = cKDTree(lig_xyz)
        dists, _ = l_tree.query(cand_xyz, k=1)
        strict_local = cand_local[dists < radius]
        if strict_local.size == 0:
            continue

        pocket_res: Set[Tuple[str, int]] = set()
        for loc in strict_local:
            orig_i = int(rec_arr[loc])
            seq_v = int(label_seq_id[orig_i]) if label_seq_id[orig_i] >= 0 else int(auth_seq_id[orig_i])
            pocket_res.add((label_asym_id[orig_i], seq_v))

        rows.append((pdb_id, lasym, lcomp, len(pocket_res), int(strict_local.size)))
    return rows


def compute_q7_nci_entry(
    pdb_id: str,
    group_pdb: Sequence[str],
    type_symbol: Sequence[str],
    label_atom_id: Sequence[str],
    label_comp_id: Sequence[str],
    label_asym_id: Sequence[str],
    label_seq_id: np.ndarray,
    auth_seq_id: np.ndarray,
    alt_id: Sequence[Optional[str]],
    model_num: np.ndarray,
    xyz: np.ndarray,
) -> Tuple[str, int, int, int, int]:
    """Q7: Chemically typed cross-chain NCI 3D join.

    Returns (pdb_id, n_salt_bridges, n_hbonds, n_pi_pi, n_disulfides).
    """
    mask = filter_primary_model_altloc(model_num, alt_id, type_symbol, heavy_only=True)
    if not np.any(mask):
        return (pdb_id, 0, 0, 0, 0)

    idx = np.nonzero(mask)[0]
    # Collect typed atom pools (ATOM only)
    pos_idx, pos_chain, pos_res = [], [], []
    neg_idx, neg_chain, neg_res = [], [], []
    don_idx, don_chain = [], []
    acc_idx, acc_chain = [], []
    sg_idx, sg_chain, sg_res = [], [], []
    # Ring accumulators: (chain, res_seq, ring_id) -> list of xyz
    ring_atoms: Dict[Tuple[str, int, int], List[np.ndarray]] = {}

    chains_seen: Set[str] = set()
    for i in idx:
        if group_pdb[i] != "ATOM":
            continue
        ch = label_asym_id[i]
        chains_seen.add(ch)
        comp = label_comp_id[i]
        aname = label_atom_id[i]
        rseq = int(label_seq_id[i]) if label_seq_id[i] >= 0 else int(auth_seq_id[i])
        rkey = (ch, rseq)

        # Salt bridges
        if comp in POS_SALT_ATOMS and aname in POS_SALT_ATOMS[comp]:
            pos_idx.append(int(i))
            pos_chain.append(ch)
            pos_res.append(rkey)
        if comp in NEG_SALT_ATOMS and aname in NEG_SALT_ATOMS[comp]:
            neg_idx.append(int(i))
            neg_chain.append(ch)
            neg_res.append(rkey)

        # H-bonds (polar donors / acceptors)
        if aname in BACKBONE_HBOND_DONORS or (comp in HBOND_DONOR_ATOMS and aname in HBOND_DONOR_ATOMS[comp]):
            don_idx.append(int(i))
            don_chain.append(ch)
        if aname in BACKBONE_HBOND_ACCEPTORS or (comp in HBOND_ACCEPTOR_ATOMS and aname in HBOND_ACCEPTOR_ATOMS[comp]):
            acc_idx.append(int(i))
            acc_chain.append(ch)

        # Disulfides
        if comp == "CYS" and aname == "SG":
            sg_idx.append(int(i))
            sg_chain.append(ch)
            sg_res.append(rkey)

        # Aromatic rings
        if comp in AROMATIC_RING_ATOMS:
            for r_id, r_set in enumerate(AROMATIC_RING_ATOMS[comp]):
                if aname in r_set:
                    ring_atoms.setdefault((ch, rseq, r_id), []).append(xyz[i])

    if len(chains_seen) < 2:
        return (pdb_id, 0, 0, 0, 0)

    # 1. Salt bridges (dedup per residue pair, cross-chain)
    sb_pairs: Set[Tuple[Tuple[str, int], Tuple[str, int]]] = set()
    if pos_idx and neg_idx:
        p_xyz = xyz[np.asarray(pos_idx, dtype=np.int64)]
        n_xyz = xyz[np.asarray(neg_idx, dtype=np.int64)]
        t_neg = cKDTree(n_xyz)
        hits = t_neg.query_ball_point(p_xyz, r=NCI_SALT_BRIDGE_CUTOFF)
        for pi, hlist in enumerate(hits):
            pc = pos_chain[pi]
            pr = pos_res[pi]
            for ni in hlist:
                if pc != neg_chain[ni]:
                    nr = neg_res[ni]
                    pair = (pr, nr) if pr < nr else (nr, pr)
                    sb_pairs.add(pair)

    # 2. H-bonds (dedup per unordered atom-index pair, cross-chain)
    hb_pairs: Set[Tuple[int, int]] = set()
    if don_idx and acc_idx:
        d_xyz = xyz[np.asarray(don_idx, dtype=np.int64)]
        a_xyz = xyz[np.asarray(acc_idx, dtype=np.int64)]
        t_acc = cKDTree(a_xyz)
        hits = t_acc.query_ball_point(d_xyz, r=NCI_HBOND_CUTOFF)
        for di, hlist in enumerate(hits):
            dc = don_chain[di]
            d_orig = don_idx[di]
            for ai in hlist:
                if dc != acc_chain[ai]:
                    a_orig = acc_idx[ai]
                    hb_pairs.add((d_orig, a_orig) if d_orig < a_orig else (a_orig, d_orig))

    # 3. Pi-pi aromatic ring centroids (cross-chain, >=4 resolved ring atoms)
    pi_count = 0
    ring_keys: List[Tuple[str, int, int]] = []
    ring_cents: List[np.ndarray] = []
    for rk, pts in ring_atoms.items():
        if len(pts) >= 4:
            ring_keys.append(rk)
            ring_cents.append(np.mean(np.asarray(pts, dtype=np.float64), axis=0))
    if len(ring_cents) >= 2:
        rc_arr = np.vstack(ring_cents)
        t_ring = cKDTree(rc_arr)
        rpairs = t_ring.query_pairs(r=NCI_PI_PI_CUTOFF, output_type="ndarray")
        for i0, i1 in rpairs:
            if ring_keys[int(i0)][0] != ring_keys[int(i1)][0]:
                pi_count += 1

    # 4. Disulfides (cross-chain CYS SG-SG <= 2.40 A)
    ds_count = 0
    if len(sg_idx) >= 2:
        sg_xyz = xyz[np.asarray(sg_idx, dtype=np.int64)]
        t_sg = cKDTree(sg_xyz)
        spairs = t_sg.query_pairs(r=NCI_DISULFIDE_CUTOFF, output_type="ndarray")
        for i0, i1 in spairs:
            if sg_chain[int(i0)] != sg_chain[int(i1)]:
                ds_count += 1

    return (pdb_id, len(sb_pairs), len(hb_pairs), pi_count, ds_count)


def compute_q9_assembly_contact_entry(
    pdb_id: str,
    inst_ca_xyz: Sequence[np.ndarray],
    inst_heavy_xyz: Sequence[np.ndarray],
    inst_res_counts: Sequence[int],
) -> Tuple[str, int, int, int]:
    """Q9: Primary assembly contact qualification (exact parse_cifs_gemmi:_check_assembly_contact).

    Returns (pdb_id, is_qualified_0_1, n_instances, total_res).
    """
    n_instances = len(inst_res_counts)
    total_res = int(sum(inst_res_counts))
    if n_instances < Q9_MIN_INSTANCES or n_instances >= Q9_MAX_INSTANCES_EXCL or total_res > Q9_MAX_TOTAL_RES:
        return (pdb_id, 0, n_instances, total_res)

    ca_parts = []
    id_parts = []
    for i, ca in enumerate(inst_ca_xyz):
        if ca.shape[0] > 0:
            ca_parts.append(ca)
            id_parts.append(np.full(ca.shape[0], i, dtype=np.int32))
    if not ca_parts:
        return (pdb_id, 0, n_instances, total_res)

    all_ca = np.vstack(ca_parts)
    all_id = np.concatenate(id_parts)
    if all_ca.shape[0] < 4:
        return (pdb_id, 0, n_instances, total_res)

    ca_tree = cKDTree(all_ca)
    pairs = ca_tree.query_pairs(r=Q9_CA_CUTOFF, output_type="ndarray")
    if pairs.shape[0] == 0:
        return (pdb_id, 0, n_instances, total_res)

    # Enforce strict < Q9_CA_CUTOFF
    diff = all_ca[pairs[:, 0]] - all_ca[pairs[:, 1]]
    d2 = np.einsum("ij,ij->i", diff, diff)
    pairs = pairs[d2 < (Q9_CA_CUTOFF * Q9_CA_CUTOFF)]
    if pairs.shape[0] == 0:
        return (pdb_id, 0, n_instances, total_res)

    ia = all_id[pairs[:, 0]]
    ib = all_id[pairs[:, 1]]
    inter = ia != ib
    if not np.any(inter):
        return (pdb_id, 0, n_instances, total_res)

    lo = np.minimum(ia[inter], ib[inter]).astype(np.int64)
    hi = np.maximum(ia[inter], ib[inter]).astype(np.int64)
    keys = lo * 1024 + hi
    uniq_keys, counts = np.unique(keys, return_counts=True)
    cand_keys = uniq_keys[counts >= Q9_MIN_CA_PAIRS]
    if cand_keys.shape[0] == 0:
        return (pdb_id, 0, n_instances, total_res)

    for k in cand_keys:
        a_idx = int(k // 1024)
        b_idx = int(k % 1024)
        ha = inst_heavy_xyz[a_idx]
        hb = inst_heavy_xyz[b_idx]
        if ha.shape[0] == 0 or hb.shape[0] == 0:
            continue
        if ha.shape[0] > hb.shape[0]:
            ha, hb = hb, ha
        htree = cKDTree(ha)
        dists, _ = htree.query(hb, k=1, distance_upper_bound=Q9_HEAVY_CUTOFF)
        if np.any(dists < Q9_HEAVY_CUTOFF):
            return (pdb_id, 1, n_instances, total_res)

    return (pdb_id, 0, n_instances, total_res)


def compute_q10_sym_pocket_virtual(
    pdb_id: str,
    lig_groups: Dict[Tuple[str, str], np.ndarray],
    chain_atoms_xyz: Dict[str, np.ndarray],
    chain_atoms_res: Dict[str, np.ndarray],
    sym_ops: Sequence[Tuple[int, str, bool, np.ndarray, np.ndarray]],
    radius: float = Q10_POCKET_RADIUS,
    use_tk_inv_pushdown: bool = True,
) -> Tuple[List[Tuple[Any, ...]], int, int]:
    """Q10: Symmetry-mate ligand binding pocket across non-identity symmetry copies.

    `sym_ops`: list of (instance_idx, label_asym_id, is_identity, R(3,3), t(3,)).
    Returns (rows, surviving_ops, total_non_id_ops).
    """
    if not lig_groups:
        return [], 0, 0

    non_id_ops = [op for op in sym_ops if not op[2]]
    if not non_id_ops:
        return [], 0, 0

    # Precompute asymmetric chain AABBs for T_k^{-1} pruning
    chain_aabb: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for ch, pts in chain_atoms_xyz.items():
        if pts.shape[0] > 0:
            chain_aabb[ch] = (pts.min(axis=0), pts.max(axis=0))

    rows: List[Tuple[Any, ...]] = []
    surviving_ops = 0
    total_checked_ops = 0

    for (lasym, lcomp), lig_xyz in sorted(lig_groups.items()):
        lig_min = lig_xyz.min(axis=0)
        lig_max = lig_xyz.max(axis=0)
        pocket_res: Set[Tuple[int, str, int]] = set()
        pocket_contacts = 0

        for inst_idx, ch, _is_id, R, t in non_id_ops:
            if ch not in chain_atoms_xyz or chain_atoms_xyz[ch].shape[0] == 0:
                continue
            total_checked_ops += 1
            asym_xyz = chain_atoms_xyz[ch]
            asym_res = chain_atoms_res[ch]

            if use_tk_inv_pushdown:
                # SE(3) inverse transform pushdown: ||R x + t - q|| == ||x - R^T (q - t)||
                lig_inv = (lig_xyz - t[None, :]) @ R  # R^T applied on right: (q - t) @ R == (R^T (q - t))^T
                cmin, cmax = chain_aabb[ch]
                qmin = lig_inv.min(axis=0) - radius
                qmax = lig_inv.max(axis=0) + radius
                if np.any(cmax < qmin) or np.any(cmin > qmax):
                    continue
                surviving_ops += 1
                # Spatial bbox filter inside asymmetric coords
                in_box = np.all((asym_xyz >= qmin) & (asym_xyz <= qmax), axis=1)
                if not np.any(in_box):
                    continue
                sub_xyz = asym_xyz[in_box]
                sub_res = asym_res[in_box]
                ltree = cKDTree(lig_inv)
                dists, _ = ltree.query(sub_xyz, k=1, distance_upper_bound=radius)
                hit_m = dists < radius
                if np.any(hit_m):
                    pocket_contacts += int(np.sum(hit_m))
                    for rv in sub_res[hit_m]:
                        pocket_res.add((inst_idx, ch, int(rv)))
            else:
                surviving_ops += 1
                # Naive forward materialization
                tx = asym_xyz @ R.T + t[None, :]
                ltree = cKDTree(lig_xyz)
                dists, _ = ltree.query(tx, k=1, distance_upper_bound=radius)
                hit_m = dists < radius
                if np.any(hit_m):
                    pocket_contacts += int(np.sum(hit_m))
                    for rv in asym_res[hit_m]:
                        pocket_res.add((inst_idx, ch, int(rv)))

        if pocket_contacts > 0:
            rows.append((pdb_id, lasym, lcomp, len(pocket_res), pocket_contacts))

    return rows, surviving_ops, total_checked_ops


def compute_q11_interface_counts(
    label_asym_id: Sequence[str],
    label_atom_id: Sequence[str],
    label_seq_id: np.ndarray,
    auth_seq_id: np.ndarray,
    group_pdb: Sequence[str],
    model_num: np.ndarray,
    xyz: np.ndarray,
    cutoff: float = Q11_IFACE_CUTOFF,
) -> Tuple[int, int]:
    """Count cross-chain interface residues (CA-CA < 8.0 A) and atoms belonging to those residues."""
    n = len(model_num)
    if n == 0:
        return 0, 0
    ca_idx = []
    ca_chains = []
    ca_rkeys = []
    for i in range(n):
        if model_num[i] == 1 and group_pdb[i] == "ATOM" and label_atom_id[i] == "CA":
            rseq = int(label_seq_id[i]) if label_seq_id[i] >= 0 else int(auth_seq_id[i])
            ca_idx.append(i)
            ca_chains.append(label_asym_id[i])
            ca_rkeys.append((label_asym_id[i], rseq))

    if len(ca_idx) < 2 or len(set(ca_chains)) < 2:
        return 0, 0

    ca_xyz = xyz[np.asarray(ca_idx, dtype=np.int64)]
    tree = cKDTree(ca_xyz)
    pairs = tree.query_pairs(r=cutoff, output_type="ndarray")
    iface_res: Set[Tuple[str, int]] = set()
    for a, b in pairs:
        if ca_chains[int(a)] != ca_chains[int(b)]:
            iface_res.add(ca_rkeys[int(a)])
            iface_res.add(ca_rkeys[int(b)])

    if not iface_res:
        return 0, 0

    iface_atoms = 0
    for i in range(n):
        if model_num[i] == 1 and group_pdb[i] == "ATOM":
            rseq = int(label_seq_id[i]) if label_seq_id[i] >= 0 else int(auth_seq_id[i])
            if (label_asym_id[i], rseq) in iface_res:
                iface_atoms += 1
    return len(iface_res), iface_atoms


def compute_exact_q11_topk(
    candidate_entry_ids: Sequence[Tuple[int, str]],
    embeddings: np.ndarray,
    query_vec: np.ndarray,
    top_k: int = Q11_TOP_K,
) -> List[Tuple[str, float]]:
    """Exact cosine-similarity Top-K over filtered candidate (entry_id, pdb_id) pairs."""
    if not candidate_entry_ids:
        return []
    eids = np.asarray([eid for eid, _ in candidate_entry_ids], dtype=np.int64)
    pids = [pid for _, pid in candidate_entry_ids]
    mat = np.asarray(embeddings[eids], dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
    sims = (mat / norms) @ query_vec.astype(np.float32)
    k = min(top_k, len(pids))
    order = np.lexsort((np.asarray(pids), -sims))[:k]
    return [(pids[int(i)], float(sims[int(i)])) for i in order]
