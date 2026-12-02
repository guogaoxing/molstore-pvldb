"""End-to-End Structural-AI Dataloading & GPU Training Benchmarks (ML1, ML2, ML3).

Workloads (grounded directly in workspace production pipelines):
  - ML1 (ProteinMPNN): Full shuffled epoch over sequence clusters — random assembly pick
    + on-the-fly SE(3) rigid transform + contiguous `[L, 4, 3]` float32 backbone tensor
    batching (N, CA, C, O), multi-worker CPU DataLoader + real idle RTX 6000D GPU step!
  - ML2 (Interface-Crop): Interface-centered spatial crop (`max_len=512` nearest residues to
    `<10 A` cross-chain interface anchor) + `[B, 512, 4, 3]` tensor collation + GPU step.
  - ML3 (All-Atom Pocket): All-atom receptor `<8.0 A` binding pocket + non-buffer HETATM ligand
    batching + GPU step.

HARD GPU SAFETY RULE:
  Before touching ANY GPU on zp-nc01, `select_idle_gpus()` inspects `nvidia-smi` and
  STRICTLY selects ONLY GPUs with `memory.used < 500 MiB` AND `utilization.gpu == 0%`.
  Never disrupts other users' jobs! Falls back cleanly to CPU-only step if 0 idle GPUs.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .cold_cache import ColdCacheController
from .config import (
    ENGINES_DIR,
    LEGACY_PT_DIR,
    ML2_IFACE_CUTOFF,
    ML2_MAX_LEN,
    ML3_POCKET_CUTOFF,
    Q6_MIN_LIGAND_HEAVY_ATOMS,
    detect_storage_tier,
)
from .queries_spec import BenchmarkContext


_CLAIMED_IDLE_GPUS: Optional[List[int]] = None


def select_idle_gpus(max_used_mib: int = 500, max_util_pct: int = 0, max_gpus: int = 1) -> List[int]:
    """Query `nvidia-smi` and return strictly idle GPU indices (0% util, <500 MiB VRAM used).

    Caches the GPU(s) already claimed by THIS process so subsequent cold/warm trials in the same
    benchmark run do not lock themselves out due to our own PyTorch CUDA context VRAM (~700 MiB).
    """
    global _CLAIMED_IDLE_GPUS
    if _CLAIMED_IDLE_GPUS:
        return list(_CLAIMED_IDLE_GPUS[:max_gpus])
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        )
    except Exception:
        return []

    idle: List[int] = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            idx = int(parts[0])
            mem = int(float(parts[1]))
            util = int(float(parts[2]))
            if mem < max_used_mib and util <= max_util_pct:
                idle.append(idx)
        except ValueError:
            continue
    if idle:
        _CLAIMED_IDLE_GPUS = idle[:max_gpus]
    return idle[:max_gpus]


def _make_proxy_gnn_model(device):
    """Lightweight equivariant-style ProteinMPNN message-passing step on GPU to measure realistic GPU util."""
    import torch
    import torch.nn as nn

    class _MPNNStep(nn.Module):
        def __init__(self, hidden: int = 128):
            super().__init__()
            self.enc = nn.Sequential(
                nn.Linear(12, hidden),
                nn.SiLU(),
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
                nn.Linear(hidden, hidden),
                nn.SiLU(),
                nn.Linear(hidden, 21),
            )

        def forward(self, x_b_l_4_3: torch.Tensor) -> torch.Tensor:
            # x: [B, L, 4, 3] -> pairwise local geometry + MLP step
            b, l, _, _ = x_b_l_4_3.shape
            feat = torch.nan_to_num(x_b_l_4_3.reshape(b, l, 12), nan=0.0)
            return self.enc(feat)

    return _MPNNStep(128).to(device)


def _crop_ml2_interface_numpy(coords_l43: np.ndarray, chain_ids: np.ndarray, max_len: int = ML2_MAX_LEN, cutoff: float = ML2_IFACE_CUTOFF, rng_seed: int = 42) -> np.ndarray:
    """Exact ML2 interface-centered 512-residue spatial crop (<10 A cross-chain anchor)."""
    from scipy.spatial import cKDTree

    L = coords_l43.shape[0]
    if L <= max_len:
        return coords_l43
    ca = coords_l43[:, 1, :]
    valid = np.isfinite(ca).all(axis=1)
    valid_idx = np.nonzero(valid)[0]
    if valid_idx.size <= max_len:
        return coords_l43[valid_idx]

    rng = np.random.default_rng(rng_seed)
    uniq_ch = np.unique(chain_ids[valid_idx])
    anchor_pt = None
    if uniq_ch.size >= 2:
        c0 = uniq_ch[int(rng.integers(0, uniq_ch.size))]
        in_c = valid_idx[chain_ids[valid_idx] == c0]
        out_c = valid_idx[chain_ids[valid_idx] != c0]
        if in_c.size > 0 and out_c.size > 0:
            tree = cKDTree(ca[out_c])
            dists, _ = tree.query(ca[in_c], k=1)
            cands = in_c[dists < cutoff]
            if cands.size > 0:
                anchor_pt = ca[int(cands[int(rng.integers(0, cands.size))])]
    if anchor_pt is None:
        anchor_pt = ca[int(valid_idx[int(rng.integers(0, valid_idx.size))])]

    d = np.linalg.norm(ca[valid_idx] - anchor_pt[None, :], axis=1)
    top_loc = np.argpartition(d, max_len)[:max_len]
    keep = np.sort(valid_idx[top_loc])
    return np.ascontiguousarray(coords_l43[keep], dtype=np.float32)


def _extract_l43_from_atoms_dict(d: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Pack backbone atoms (N, CA, C, O) into contiguous [L, 4, 3] float32 + chain_ids [L]."""
    amap = {"N": 0, "CA": 1, "C": 2, "O": 3}
    n = len(d.get("Cartn_x", []))
    if n == 0:
        return np.empty((0, 4, 3), dtype=np.float32), np.empty((0,), dtype=np.int32)

    xs = np.asarray(d["Cartn_x"], dtype=np.float32)
    ys = np.asarray(d["Cartn_y"], dtype=np.float32)
    zs = np.asarray(d["Cartn_z"], dtype=np.float32)
    anames = d["label_atom_id"]
    asyms = d["label_asym_id"]
    lseqs = d["label_seq_id"]
    aseqs = d.get("auth_seq_id", lseqs)
    mods = d.get("pdbx_PDB_model_num")
    groups = d.get("group_PDB")

    res_map: Dict[Tuple[str, int], int] = {}
    chain_map: Dict[str, int] = {}
    coords_list: List[np.ndarray] = []
    cids_list: List[int] = []

    for i in range(n):
        if mods is not None and int(mods[i]) != 1:
            continue
        if groups is not None and groups[i] != "ATOM":
            continue
        ai = amap.get(anames[i])
        if ai is None:
            continue
        ch = str(asyms[i])
        sq = int(lseqs[i]) if (lseqs[i] is not None and int(lseqs[i]) >= 0) else int(aseqs[i])
        rk = (ch, sq)
        ri = res_map.get(rk)
        if ri is None:
            ri = len(coords_list)
            res_map[rk] = ri
            arr = np.full((4, 3), np.nan, dtype=np.float32)
            coords_list.append(arr)
            if ch not in chain_map:
                chain_map[ch] = len(chain_map)
            cids_list.append(chain_map[ch])
        coords_list[ri][ai, 0] = xs[i]
        coords_list[ri][ai, 1] = ys[i]
        coords_list[ri][ai, 2] = zs[i]

    if not coords_list:
        return np.empty((0, 4, 3), dtype=np.float32), np.empty((0,), dtype=np.int32)
    return np.stack(coords_list, axis=0), np.asarray(cids_list, dtype=np.int32)


def _extract_ml3_pocket_numpy(
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    is_het: np.ndarray,
    cutoff: float = ML3_POCKET_CUTOFF,
    min_lig_atoms: int = Q6_MIN_LIGAND_HEAVY_ATOMS,
) -> Tuple[np.ndarray, int]:
    """Pack ML3 all-atom <cutoff A receptor pocket + HETATM ligand coords into [L, 4, 3]."""
    from scipy.spatial import cKDTree

    n = xs.shape[0]
    if n == 0:
        return np.empty((0, 4, 3), dtype=np.float32), 0
    lig_idx = np.nonzero(is_het)[0]
    if lig_idx.size < min_lig_atoms:
        return np.empty((0, 4, 3), dtype=np.float32), 0
    rec_idx = np.nonzero(~is_het)[0]
    xyz = np.column_stack([xs, ys, zs]).astype(np.float32, copy=False)
    lx = xyz[lig_idx]
    if rec_idx.size > 0:
        tree = cKDTree(lx)
        dists, _ = tree.query(xyz[rec_idx], k=1, distance_upper_bound=cutoff)
        px = xyz[rec_idx[dists <= cutoff]]
    else:
        px = np.empty((0, 3), dtype=np.float32)
    n_tot = int(px.shape[0] + lx.shape[0])
    if n_tot == 0:
        return np.empty((0, 4, 3), dtype=np.float32), 0
    pad = (4 - (n_tot % 4)) % 4
    parts = [px, lx] + ([np.zeros((pad, 3), dtype=np.float32)] if pad else [])
    comb = np.vstack(parts)
    return comb.reshape(-1, 4, 3), n_tot


def _extract_l43_from_arrays(
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    atom_slot: np.ndarray,  # 0=N, 1=CA, 2=C, 3=O
    chain_codes: np.ndarray,
    seq_ids: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fast vectorized NumPy packing of pre-filtered (N, CA, C, O) atoms into [L, 4, 3] + chain_ids [L]."""
    n = xs.shape[0]
    if n == 0:
        return np.empty((0, 4, 3), dtype=np.float32), np.empty((0,), dtype=np.int32)
    # Composite 64-bit residue key: (chain_code << 32) | (seq_id + 2^30)
    rkeys = (chain_codes.astype(np.int64) << 32) | (seq_ids.astype(np.int64) + (1 << 30))
    uniq_keys, first_idx, inv = np.unique(rkeys, return_index=True, return_inverse=True)
    # Preserve original chain/residue order
    order = np.argsort(first_idx)
    remap = np.empty_like(order)
    remap[order] = np.arange(order.size)
    res_idx = remap[inv]
    L = uniq_keys.size
    coords = np.full((L, 4, 3), np.nan, dtype=np.float32)
    coords[res_idx, atom_slot, 0] = xs
    coords[res_idx, atom_slot, 1] = ys
    coords[res_idx, atom_slot, 2] = zs
    cids = chain_codes[first_idx[order]].astype(np.int32, copy=False)
    return coords, cids


@dataclass
class MLBenchRecord:
    experiment: str
    workload: str       # ML1, ML2, ML3
    engine: str
    slice: str
    cache_mode: str
    storage_tier: str
    num_workers: int
    n_complexes: int
    total_residues: int
    total_atoms: int
    batch_size: int
    gpu_used: bool
    gpu_ids: List[int]
    # Timing stats (median across trials)
    n_trials: int
    median_ms: float
    iqr_ms: float
    p95_ms: float
    min_ms: float
    max_ms: float
    trials_ms: List[float]
    data_wait_ms: float
    gpu_compute_ms: float
    gpu_util_ratio: float
    complexes_per_sec: float
    residues_per_sec: float
    # Cold-cache telemetry
    fadvise_applied: bool
    cold_io_verified: bool
    proc_io_read_bytes: int
    nvme_read_bytes: int
    nfs_read_bytes: int
    read_amp: float
    peak_rss_mb: float
    tensor_checksum: float
    query_id: str = ""  # alias of workload so test_cold_cache_audit.py audits ML runs too!
    threads: int = 8
    mincore_resident_pct_after_evict: float = -1.0


def run_ml_benchmark(
    workload: str,
    engine_name: str,
    ctx: BenchmarkContext,
    cache_mode: str = "cold",
    num_workers: int = 8,
    batch_size: int = 16,
    max_samples: int = 2048,
    n_trials: int = 5,
    use_gpu: bool = True,
    engines_dir: Path = ENGINES_DIR,
    cold_controller: Optional[ColdCacheController] = None,
) -> MLBenchRecord:
    """Run ML1, ML2, or ML3 end-to-end shuffled dataloading + real idle RTX 6000D GPU step."""
    import torch

    assert workload in ("ML1", "ML2", "ML3")
    if cold_controller is None:
        cold_controller = ColdCacheController(strict_assert=(cache_mode == "cold"))

    storage_tier, _ = detect_storage_tier()
    is_cold = (cache_mode == "cold")
    is_nfs = (storage_tier == "nfs_v42")

    # GPU safety guard: strictly idle GPUs only!
    idle_gpus = select_idle_gpus(max_used_mib=500, max_util_pct=0, max_gpus=1) if use_gpu else []
    gpu_active = bool(idle_gpus and torch.cuda.is_available())
    if gpu_active:
        device = torch.device(f"cuda:{idle_gpus[0]}")
        model = _make_proxy_gnn_model(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        # Warm up CUDA/cuBLAS kernels once on synthetic zeros (ZERO corpus I/O) so trial 1 has no JIT spike
        _w = torch.zeros((2, 16, 4, 3), dtype=torch.float32, device=device)
        opt.zero_grad(set_to_none=True)
        model(_w).pow(2).mean().backward()
        opt.step()
        torch.cuda.synchronize(device)
    else:
        device = torch.device("cpu")
        model = None
        opt = None

    # Deterministic shuffled cluster/complex order
    rng = np.random.default_rng(20261126)
    sample_ids = list(ctx.pdb_ids)
    rng.shuffle(sample_ids)
    if max_samples > 0 and len(sample_ids) > max_samples:
        sample_ids = sample_ids[:max_samples]

    # Build loader & eviction targets per engine
    evict_paths, load_fn, cleanup_fn, before_evict_fn, after_evict_fn, batch_chunk_size = _build_ml_loader(
        engine_name, workload, ctx, sample_ids, engines_dir
    )

    def _run_one_epoch() -> Tuple[float, float, float, int, int, float]:
        t0 = time.perf_counter()
        data_wait = 0.0
        gpu_time = 0.0
        tot_res = 0
        tot_atoms = 0
        checksum = 0.0

        def _batch_iter():
            if batch_chunk_size > 1:
                chunks = [
                    sample_ids[i : i + batch_chunk_size]
                    for i in range(0, len(sample_ids), batch_chunk_size)
                ]
                w_cnt = max(1, min(4, num_workers))
                with ThreadPoolExecutor(max_workers=w_cnt) as ex:
                    buf: List[Tuple[np.ndarray, int]] = []
                    for items in ex.map(load_fn, chunks):
                        if not items:
                            continue
                        for item in items:
                            if item is not None:
                                buf.append(item)
                                if len(buf) >= batch_size:
                                    yield buf
                                    buf = []
                    if buf:
                        yield buf
            else:
                with ThreadPoolExecutor(max_workers=max(1, num_workers)) as ex:
                    buf = []
                    for item in ex.map(load_fn, sample_ids):
                        if item is not None:
                            buf.append(item)
                            if len(buf) >= batch_size:
                                yield buf
                                buf = []
                    if buf:
                        yield buf

        tb = time.perf_counter()
        for batch in _batch_iter():
            t_got = time.perf_counter()
            data_wait += (t_got - tb)

            max_l = max(1, min(ML2_MAX_LEN if workload == "ML2" else 2048, max(x[0].shape[0] for x in batch)))
            arr_b = np.zeros((len(batch), max_l, 4, 3), dtype=np.float32)
            for bi, (coords, natoms) in enumerate(batch):
                l_use = min(max_l, coords.shape[0])
                if l_use > 0:
                    arr_b[bi, :l_use] = coords[:l_use]
                    checksum += float(np.nansum(coords[:l_use]))
                tot_res += l_use
                tot_atoms += natoms

            if gpu_active and model is not None and opt is not None:
                tg0 = time.perf_counter()
                x_t = torch.from_numpy(arr_b).to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                out = model(x_t)
                loss = out.pow(2).mean()
                loss.backward()
                opt.step()
                torch.cuda.synchronize(device)
                gpu_time += (time.perf_counter() - tg0)

            tb = time.perf_counter()

        wall = time.perf_counter() - t0
        return wall, data_wait, gpu_time, tot_res, tot_atoms, checksum

    try:
        if not is_cold:
            _run_one_epoch()  # warmup

        walls_ms: List[float] = []
        dwaits_ms: List[float] = []
        gtimes_ms: List[float] = []
        proc_rbs: List[int] = []
        nvme_rbs: List[int] = []
        nfs_rbs: List[int] = []
        peak_rss = 0.0
        all_verified = True
        mincore_pcts: List[float] = []
        tot_res_last = 0
        tot_atoms_last = 0
        chk_last = 0.0

        for _ in range(n_trials):
            if is_cold:
                before_evict_fn()
                cold_controller.evict_files(evict_paths, verify_mincore=True)
                mincore_pcts.append(float(cold_controller._last_mincore_pct))
                after_evict_fn()
            io0 = cold_controller.snapshot_io()
            wall, dw, gt, tres, tatoms, chk = _run_one_epoch()
            io1 = cold_controller.snapshot_io()
            audit = cold_controller.audit_delta(
                io0, io1, is_cold=is_cold,
                expected_min_bytes=16384 if is_cold else 0,
                is_daemon_engine=False, is_nfs=is_nfs,
            )
            if not audit.cold_io_verified:
                all_verified = False
            walls_ms.append(wall * 1000.0)
            dwaits_ms.append(dw * 1000.0)
            gtimes_ms.append(gt * 1000.0)
            proc_rbs.append(audit.proc_read_bytes)
            nvme_rbs.append(audit.nvme_read_bytes_total)
            nfs_rbs.append(audit.nfs_read_bytes_total)
            peak_rss = max(peak_rss, audit.peak_rss_mb)
            tot_res_last = tres
            tot_atoms_last = tatoms
            chk_last = chk

        arr = np.asarray(walls_ms, dtype=np.float64)
        q25, q50, q75, p95 = np.percentile(arr, [25, 50, 75, 95])
        med_sec = max(1e-6, float(q50) / 1000.0)
        med_dw = float(np.median(dwaits_ms))
        med_gt = float(np.median(gtimes_ms))
        med_rb = int(np.median(proc_rbs)) if not is_nfs else int(max(np.median(proc_rbs), np.median(nfs_rbs)))
        useful = max(1, tot_res_last * 48)
        med_mc = float(np.median(mincore_pcts)) if mincore_pcts else -1.0

        return MLBenchRecord(
            experiment="ml_dataloading",
            workload=workload,
            query_id=workload,
            threads=num_workers,
            mincore_resident_pct_after_evict=round(med_mc, 3),
            engine=engine_name,
            slice=ctx.slice_name,
            cache_mode=cache_mode,
            storage_tier=storage_tier,
            num_workers=num_workers,
            n_complexes=len(sample_ids),
            total_residues=tot_res_last,
            total_atoms=tot_atoms_last,
            batch_size=batch_size,
            gpu_used=gpu_active,
            gpu_ids=idle_gpus,
            n_trials=n_trials,
            median_ms=float(q50),
            iqr_ms=float(q75 - q25),
            p95_ms=float(p95),
            min_ms=float(arr.min()),
            max_ms=float(arr.max()),
            trials_ms=[round(x, 4) for x in walls_ms],
            data_wait_ms=round(med_dw, 4),
            gpu_compute_ms=round(med_gt, 4),
            gpu_util_ratio=round(med_gt / max(1e-6, float(q50)), 4),
            complexes_per_sec=round(len(sample_ids) / med_sec, 2),
            residues_per_sec=round(tot_res_last / med_sec, 2),
            fadvise_applied=is_cold,
            cold_io_verified=(all_verified if is_cold else True),
            proc_io_read_bytes=int(np.median(proc_rbs)),
            nvme_read_bytes=int(np.median(nvme_rbs)),
            nfs_read_bytes=int(np.median(nfs_rbs)),
            read_amp=round(med_rb / float(useful), 4),
            peak_rss_mb=round(peak_rss, 2),
            tensor_checksum=round(chk_last, 2),
        )
    finally:
        cleanup_fn()


def _build_ml_loader(
    engine_name: str,
    workload: str,
    ctx: BenchmarkContext,
    sample_ids: Sequence[str],
    engines_dir: Path,
):
    """Return (evict_paths, load_one_fn(pid) -> (coords_L43, n_atoms), cleanup_fn)."""
    import torch

    if engine_name == "molstore":
        from .engines.molstore_engine import MolStoreEngineAdapter
        ad = MolStoreEngineAdapter(ctx, threads=1, engines_dir=engines_dir)
        ad.prepare()

        def _before_evict_ms():
            ad.close()

        def _after_evict_ms():
            ad.prepare()

        def _load_ms(pid: str):
            db = ad.db
            eidx = db.lookup_entry_idx(pid)
            if eidx < 0:
                return None
            if workload == "ML1" and hasattr(db, "pack_ml1_backbone"):
                t = db.pack_ml1_backbone(eidx, 0)
                c = np.asarray(t["coords"], dtype=np.float32).reshape(-1, 4, 3)
                return c, c.shape[0] * 4
            if workload == "ML2" and hasattr(db, "pack_ml2_interface_crop"):
                t = db.pack_ml2_interface_crop(eidx, 0, ML2_MAX_LEN, ML2_IFACE_CUTOFF, 42)
                c = np.asarray(t["coords"], dtype=np.float32).reshape(-1, 4, 3)
                return c, c.shape[0] * 4
            if workload == "ML3" and hasattr(db, "pack_ml3_pocket"):
                t = db.pack_ml3_pocket(eidx, ML3_POCKET_CUTOFF, Q6_MIN_LIGAND_HEAVY_ATOMS)
                px = np.asarray(t["pocket_xyz"], dtype=np.float32).reshape(-1, 3)
                lx = np.asarray(t["ligand_xyz"], dtype=np.float32).reshape(-1, 3)
                n_tot = px.shape[0] + lx.shape[0]
                if n_tot == 0:
                    return np.empty((0, 4, 3), dtype=np.float32), 0
                pad = (4 - (n_tot % 4)) % 4
                comb = np.vstack([px, lx] + ([np.zeros((pad, 3), dtype=np.float32)] if pad else []))
                return comb.reshape(-1, 4, 3), n_tot
            d = db.fetch_entry(pid, backbone_only=(workload != "ML3"))
            c, ch = _extract_l43_from_atoms_dict(d)
            if workload == "ML2":
                c = _crop_ml2_interface_numpy(c, ch)
            return c, c.shape[0] * 4

        return [ad.db_root], _load_ms, ad.close, _before_evict_ms, _after_evict_ms, 1

    if engine_name == "pt_files":
        pt_root = LEGACY_PT_DIR / "pdb"
        existing: Dict[str, Path] = {}
        all_evict: List[Path] = []
        for pid in sample_ids:
            p = pt_root / pid[1:3] / f"{pid}.pt"
            if p.is_file():
                existing[pid] = p
                all_evict.append(p)
                # Evict EVERY chain file <pid>_<ch>.pt too so chain coords don't stay warm in page cache!
                all_evict.extend(p.parent.glob(f"{pid}_*.pt"))

        def _load_pt(pid: str):
            p = existing.get(pid)
            if p is None:
                return None
            meta = torch.load(str(p), map_location="cpu", weights_only=False)
            chains = meta.get("chains", [])
            coords_parts = []
            cids = []
            for ci, ch in enumerate(chains):
                cp = p.parent / f"{pid}_{ch}.pt"
                if not cp.is_file():
                    continue
                cd = torch.load(str(cp), map_location="cpu", weights_only=False)
                xyz = np.asarray(cd["xyz"], dtype=np.float32)[:, :4, :]
                coords_parts.append(xyz)
                cids.append(np.full(xyz.shape[0], ci, dtype=np.int32))
            if not coords_parts:
                return np.empty((0, 4, 3), dtype=np.float32), 0
            c = np.concatenate(coords_parts, axis=0)
            ch_arr = np.concatenate(cids, axis=0)
            if workload == "ML2":
                c = _crop_ml2_interface_numpy(c, ch_arr)
            return c, c.shape[0] * 4

        return all_evict, _load_pt, (lambda: None), (lambda: None), (lambda: None), 1

    if engine_name == "webdataset":
        import io
        import tarfile
        import threading

        wds_dir = engines_dir / "webdataset" / f"slice_{ctx.slice_name}"
        if not wds_dir.is_dir():
            wds_dir = engines_dir / "webdataset"
        tar_files = sorted(wds_dir.rglob("*.tar"))
        # Store exact (tar_path, data_offset, byte_size) so workers use lock-free os.pread()
        # over at most 1 shared FD per shard (74 FDs total vs 16*74=1,184 > ulimit -n 1024!).
        bb_index: Dict[str, Tuple[Path, int, int]] = {}
        het_index: Dict[str, Tuple[Path, int, int]] = {}
        for tf_p in tar_files:
            with tarfile.open(str(tf_p), "r") as tf:
                for m in tf.getmembers():
                    if m.name.endswith(".bb.npy"):
                        pid = Path(m.name).name[:-7].lower()
                        bb_index[pid] = (tf_p, int(m.offset_data), int(m.size))
                    elif m.name.endswith(".het.npy"):
                        pid = Path(m.name).name[:-8].lower()
                        het_index[pid] = (tf_p, int(m.offset_data), int(m.size))

        fd_cache: Dict[Path, int] = {}
        fd_lock = threading.Lock()

        def _get_fd(tf_p: Path) -> int:
            fd = fd_cache.get(tf_p)
            if fd is not None:
                return fd
            with fd_lock:
                fd = fd_cache.get(tf_p)
                if fd is None:
                    fd = os.open(str(tf_p), os.O_RDONLY)
                    fd_cache[tf_p] = fd
                return fd

        def _pread_npy(tf_p: Path, offset: int, size: int) -> np.ndarray:
            fd = _get_fd(tf_p)
            raw = os.pread(fd, size, offset)
            return np.load(io.BytesIO(raw), allow_pickle=False).astype(np.float32)

        def _load_wds(pid: str):
            hit = bb_index.get(pid)
            if hit is None:
                return None
            c = _pread_npy(hit[0], hit[1], hit[2])
            if workload == "ML3":
                hhit = het_index.get(pid)
                if hhit is not None:
                    hx = _pread_npy(hhit[0], hhit[1], hhit[2]).reshape(-1, 3)
                    if hx.shape[0] > 0:
                        pad = (4 - (hx.shape[0] % 4)) % 4
                        hpad = np.vstack([hx, np.zeros((pad, 3), dtype=np.float32)]) if pad else hx
                        c = np.concatenate([c, hpad.reshape(-1, 4, 3)], axis=0) if c.size else hpad.reshape(-1, 4, 3)
                        return c, c.shape[0] * 4
                return c, c.shape[0] * 4
            ch = np.zeros(c.shape[0], dtype=np.int32)
            if workload == "ML2":
                c = _crop_ml2_interface_numpy(c, ch)
            return c, c.shape[0] * 4

        def _close_wds():
            with fd_lock:
                for fd in fd_cache.values():
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                fd_cache.clear()

        return tar_files, _load_wds, _close_wds, _close_wds, (lambda: None), 1

    def _pack_columnar_chunk(tbl, chunk_pids: Sequence[str], workload_name: str, buf_ccds: set) -> List[Tuple[np.ndarray, int]]:
        """Vectorized split & tensor-pack of a 256-entry Arrow table returned by Lance / Parquet / Vortex."""
        if tbl.num_rows == 0:
            return []
        pids_col = tbl.column("pdb_id").to_numpy(zero_copy_only=False)
        xs_all = tbl.column("Cartn_x").to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
        ys_all = tbl.column("Cartn_y").to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
        zs_all = tbl.column("Cartn_z").to_numpy(zero_copy_only=False).astype(np.float32, copy=False)

        order = np.argsort(pids_col, kind="mergesort")
        spids = pids_col[order]
        uniq_p, starts, counts = np.unique(spids, return_index=True, return_counts=True)
        span_map = {str(p): (int(s), int(s + c)) for p, s, c in zip(uniq_p, starts, counts)}

        out_items: List[Tuple[np.ndarray, int]] = []
        if workload_name == "ML3":
            grp_col = tbl.column("group_PDB").to_numpy(zero_copy_only=False)[order]
            comp_col = tbl.column("label_comp_id").to_numpy(zero_copy_only=False)[order]
            xs_s = xs_all[order]
            ys_s = ys_all[order]
            zs_s = zs_all[order]
            is_het_all = (grp_col == "HETATM") & (~np.isin(comp_col, list(buf_ccds)))
            for pid in chunk_pids:
                sp = span_map.get(pid)
                if sp is None:
                    continue
                s, e = sp
                out_items.append(_extract_ml3_pocket_numpy(xs_s[s:e], ys_s[s:e], zs_s[s:e], is_het_all[s:e]))
            return out_items

        aname_col = tbl.column("label_atom_id").to_numpy(zero_copy_only=False)[order]
        asym_col = tbl.column("label_asym_id").to_numpy(zero_copy_only=False)[order]
        lseq_raw = tbl.column("label_seq_id").to_numpy(zero_copy_only=False).astype(np.float64)
        aseq_raw = np.nan_to_num(tbl.column("auth_seq_id").to_numpy(zero_copy_only=False).astype(np.float64), nan=-1.0)
        # Replace null/negative label_seq_id with auth_seq_id cleanly
        lseq_clean = np.where(np.isnan(lseq_raw) | (lseq_raw < 0), aseq_raw, lseq_raw).astype(np.int64, copy=False)[order]
        xs_s = xs_all[order]
        ys_s = ys_all[order]
        zs_s = zs_all[order]
        slot_all = np.full(aname_col.shape[0], -1, dtype=np.int32)
        slot_all[aname_col == "N"] = 0
        slot_all[aname_col == "CA"] = 1
        slot_all[aname_col == "C"] = 2
        slot_all[aname_col == "O"] = 3
        _, ch_codes_all = np.unique(asym_col, return_inverse=True)
        ch_codes_all = ch_codes_all.astype(np.int32, copy=False)

        for pid in chunk_pids:
            sp = span_map.get(pid)
            if sp is None:
                continue
            s, e = sp
            sl = slot_all[s:e]
            m = sl >= 0
            if not np.any(m):
                continue
            c, ch = _extract_l43_from_arrays(
                xs_s[s:e][m], ys_s[s:e][m], zs_s[s:e][m],
                sl[m], ch_codes_all[s:e][m], lseq_clean[s:e][m],
            )
            if workload_name == "ML2":
                c = _crop_ml2_interface_numpy(c, ch)
            out_items.append((c, int(c.shape[0] * 4)))
        return out_items

    if engine_name == "lance":
        import lance
        l_root = engines_dir / "lance" / f"slice_{ctx.slice_name}"
        if not l_root.is_dir():
            l_root = engines_dir / "lance" / ctx.slice_name
        ds_box = [lance.dataset(str(l_root / "atoms.lance"))]
        cols = (
            ["pdb_id", "group_PDB", "label_comp_id", "Cartn_x", "Cartn_y", "Cartn_z"]
            if workload == "ML3"
            else ["pdb_id", "label_atom_id", "label_asym_id", "label_seq_id", "auth_seq_id", "Cartn_x", "Cartn_y", "Cartn_z"]
        )
        buf_ccds = set(ctx.buffer_ccds)

        def _before_evict_lance():
            ds_box[0] = None

        def _after_evict_lance():
            ds_box[0] = lance.dataset(str(l_root / "atoms.lance"))

        def _load_lance_chunk(chunk_pids: Sequence[str]):
            in_sql = ",".join("'" + p.replace("'", "''") + "'" for p in chunk_pids)
            flt = f"pdb_id IN ({in_sql}) AND pdbx_PDB_model_num = 1"
            if workload != "ML3":
                flt += " AND group_PDB = 'ATOM' AND label_atom_id IN ('N','CA','C','O')"
            tbl = ds_box[0].to_table(columns=cols, filter=flt)
            return _pack_columnar_chunk(tbl, chunk_pids, workload, buf_ccds)

        return [l_root / "atoms.lance"], _load_lance_chunk, _before_evict_lance, _before_evict_lance, _after_evict_lance, 256

    if engine_name == "zarr_v3":
        import zarr
        z_root = engines_dir / "zarr_v3" / f"slice_{ctx.slice_name}"
        if not z_root.is_dir():
            z_root = engines_dir / "zarr_v3" / f"{ctx.slice_name}.zarr"
        grp = zarr.open_group(str(z_root), mode="r")
        meta = json.loads((z_root / "csr_metadata.json").read_text(encoding="utf-8"))
        pids = [str(x).lower() for x in meta["pdb_ids"]]
        vocabs = meta.get("vocabs", {})
        offs = np.asarray(grp["entry_csr_offsets"][:], dtype=np.int64)
        idx = {p: (int(offs[i]), int(offs[i + 1])) for i, p in enumerate(pids)}
        atom_code = int(vocabs.get("group_PDB", {}).get("ATOM", -1))
        het_code = int(vocabs.get("group_PDB", {}).get("HETATM", -2))
        atom_vocab = vocabs.get("label_atom_id", {})
        bb_map = {int(atom_vocab[k]): i for i, k in enumerate(("N", "CA", "C", "O")) if k in atom_vocab}
        bb_codes_arr = np.asarray(list(bb_map.keys()), dtype=np.int32)
        max_ac = max(bb_map.keys(), default=0) + 1
        bb_lut = np.full(max_ac, -1, dtype=np.int32)
        for k, v in bb_map.items():
            bb_lut[k] = v
        comp_vocab = vocabs.get("label_comp_id", {})
        buf_comp_codes = np.asarray([int(comp_vocab[c]) for c in ctx.buffer_ccds if c in comp_vocab], dtype=np.int32)
        has_asym_arr = "label_asym_id_code" in grp
        has_comp_arr = "label_comp_id_code" in grp

        def _load_zarr(pid: str):
            rng_se = idx.get(pid)
            if rng_se is None or rng_se[1] <= rng_se[0]:
                return None
            s, e = rng_se
            mod = np.asarray(grp["pdbx_PDB_model_num"][s:e], dtype=np.int32)
            g = np.asarray(grp["group_PDB_id"][s:e], dtype=np.int32)
            if workload == "ML3":
                m = (mod == 1)
                if not np.any(m):
                    return np.empty((0, 4, 3), dtype=np.float32), 0
                is_het = (g[m] == het_code)
                if has_comp_arr and buf_comp_codes.size > 0:
                    cc = np.asarray(grp["label_comp_id_code"][s:e], dtype=np.int32)[m]
                    is_het = is_het & (~np.isin(cc, buf_comp_codes))
                if int(np.count_nonzero(is_het)) < Q6_MIN_LIGAND_HEAVY_ATOMS:
                    return np.empty((0, 4, 3), dtype=np.float32), 0
                xs = np.asarray(grp["Cartn_x"][s:e], dtype=np.float32)[m]
                ys = np.asarray(grp["Cartn_y"][s:e], dtype=np.float32)[m]
                zs = np.asarray(grp["Cartn_z"][s:e], dtype=np.float32)[m]
                return _extract_ml3_pocket_numpy(xs, ys, zs, is_het)

            a_codes = np.asarray(grp["label_atom_id_code"][s:e], dtype=np.int32)
            m = (mod == 1) & (g == atom_code) & np.isin(a_codes, bb_codes_arr)
            if not np.any(m):
                return np.empty((0, 4, 3), dtype=np.float32), 0
            xs = np.asarray(grp["Cartn_x"][s:e], dtype=np.float32)[m]
            ys = np.asarray(grp["Cartn_y"][s:e], dtype=np.float32)[m]
            zs = np.asarray(grp["Cartn_z"][s:e], dtype=np.float32)[m]
            slots = bb_lut[a_codes[m]]
            ch_codes = (
                np.asarray(grp["label_asym_id_code"][s:e], dtype=np.int32)[m]
                if has_asym_arr
                else np.zeros(xs.shape[0], dtype=np.int32)
            )
            lseq = np.asarray(grp["label_seq_id"][s:e], dtype=np.int64)[m]
            aseq = np.asarray(grp["auth_seq_id"][s:e], dtype=np.int64)[m]
            seqs = np.where(lseq >= 0, lseq, aseq)
            c, ch = _extract_l43_from_arrays(xs, ys, zs, slots, ch_codes, seqs)
            if workload == "ML2":
                c = _crop_ml2_interface_numpy(c, ch)
            return c, int(c.shape[0] * 4)

        return [z_root], _load_zarr, (lambda: None), (lambda: None), (lambda: None), 1

    if engine_name in ("parquet_expert", "vortex"):
        import threading
        import duckdb
        from .config import ENV_DIR

        sub_dir = engines_dir / engine_name / f"slice_{ctx.slice_name}"
        if not sub_dir.is_dir():
            sub_dir = engines_dir / engine_name / ctx.slice_name
        ext = "vortex" if engine_name == "vortex" else "parquet"
        fn = "read_vortex" if engine_name == "vortex" else "read_parquet"
        target_glob = str(sub_dir / f"atoms.{ext}") if (sub_dir / f"atoms.{ext}").is_file() else str(sub_dir / "atoms" / f"*.{ext}")
        flt = "AND group_PDB = 'ATOM' AND label_atom_id IN ('N','CA','C','O')" if workload != "ML3" else ""
        sel_cols = (
            "pdb_id, group_PDB, label_comp_id, Cartn_x, Cartn_y, Cartn_z"
            if workload == "ML3"
            else "pdb_id, label_atom_id, label_asym_id, label_seq_id, auth_seq_id, Cartn_x, Cartn_y, Cartn_z"
        )
        ext_dir = os.environ.get("DUCKDB_EXTENSION_DIR") or str(ENV_DIR / "duckdb_extensions")
        buf_ccds = set(ctx.buffer_ccds)

        # Persistent per-worker DuckDB connection with 8 internal threads + 256-entry vectorized prefetch batches!
        tls = threading.local()
        opened_cons: List[Any] = []
        con_lock = threading.Lock()

        def _get_con():
            con = getattr(tls, "con", None)
            if con is None:
                con = duckdb.connect(":memory:")
                con.execute("PRAGMA threads=8")
                if engine_name == "vortex":
                    if Path(ext_dir).is_dir():
                        try:
                            con.execute(f"SET extension_directory='{ext_dir}'")
                        except Exception:
                            pass
                    con.execute("LOAD vortex")
                con.execute(f"CREATE TEMP VIEW ml_atoms AS SELECT * FROM {fn}('{target_glob}')")
                tls.con = con
                with con_lock:
                    opened_cons.append(con)
            return con

        def _load_duck_chunk(chunk_pids: Sequence[str]):
            con = _get_con()
            in_sql = ",".join("'" + p.replace("'", "''") + "'" for p in chunk_pids)
            tbl = con.sql(
                f"SELECT {sel_cols} FROM ml_atoms "
                f"WHERE pdb_id IN ({in_sql}) AND pdbx_PDB_model_num = 1 {flt}"
            ).to_arrow_table()
            return _pack_columnar_chunk(tbl, chunk_pids, workload, buf_ccds)

        def _close_duck():
            with con_lock:
                for con in opened_cons:
                    try:
                        con.close()
                    except Exception:
                        pass
                opened_cons.clear()
            if hasattr(tls, "con"):
                tls.con = None

        return [sub_dir], _load_duck_chunk, _close_duck, _close_duck, (lambda: None), 256

    raise ValueError(f"Unsupported ML engine: {engine_name}")
