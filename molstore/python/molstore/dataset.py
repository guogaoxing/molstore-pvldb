"""Zero-copy PyTorch DataLoader Dataset backed directly by MolStore C++20 mmap/pread.

Eliminates the 700,000+ redundant tiny .pt files used in ProteinMPNN and structural-AI training pipelines!
Supports:
- ML1: Cluster-stratified sampling, random assembly pick + on-the-fly SE(3), direct [L, 4, 3] backbone packing
- ML2: Interface-centered 512-residue spatial crop (<10 A interface anchor)
- ML3: All-atom receptor <8 A binding pocket + HETATM ligand packing
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:
    torch = None  # type: ignore
    Dataset = object  # type: ignore

from .engine import MolStore, PhaseTimers


class MolStoreDataset(Dataset):
    """Multi-worker safe PyTorch Dataset (opens lightweight mmap lazily inside each DataLoader worker)."""

    def __init__(
        self,
        store_dir: str | Path,
        clusters: Sequence[Sequence[str]],
        mode: str = "ml1",
        max_len: int = 512,
        iface_cutoff: float = 10.0,
        pocket_cutoff: float = 8.0,
        seed: int = 20261126,
    ):
        assert mode in ("ml1", "ml2", "ml3"), f"Unknown ML mode: {mode}"
        self.store_dir = str(store_dir)
        self.clusters = [list(c) for c in clusters if len(c) > 0]
        self.mode = mode
        self.max_len = int(max_len)
        self.iface_cutoff = float(iface_cutoff)
        self.pocket_cutoff = float(pocket_cutoff)
        self.seed = int(seed)
        self.epoch = 0
        self._store: Optional[MolStore] = None

    def _get_store(self) -> MolStore:
        if self._store is None:
            self._store = MolStore(self.store_dir)
        return self._store

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.clusters)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        store = self._get_store()
        rng = np.random.default_rng(self.seed + self.epoch * 1_000_003 + idx)
        cluster = self.clusters[idx]
        pdb_id = cluster[int(rng.integers(0, len(cluster)))]
        eidx = store.lookup_entry_idx(pdb_id)
        if eidx < 0:
            raise KeyError(f"PDB ID {pdb_id} missing from MolStore {self.store_dir}")

        info = store.entry_info(pdb_id)
        n_asm = max(1, int(info.get("asm_spec_count", 1)))
        asm_idx = int(rng.integers(0, n_asm))

        timers = PhaseTimers()
        if self.mode == "ml1":
            raw = store.pack_ml1_backbone(eidx, asm_local_idx=asm_idx, timers=timers)
        elif self.mode == "ml2":
            raw = store.pack_ml2_interface_crop(
                eidx,
                asm_local_idx=asm_idx,
                max_len=self.max_len,
                iface_cutoff=self.iface_cutoff,
                seed=int(rng.integers(0, 1 << 31)),
                timers=timers,
            )
        else:
            raw = store.pack_ml3_pocket(
                eidx, pocket_cutoff=self.pocket_cutoff, min_ligand_heavy=5, timers=timers
            )

        if torch is not None:
            out: Dict[str, Any] = {"pdb_id": raw["pdb_id"], "timers": timers.to_dict()}
            for k, v in raw.items():
                if isinstance(v, np.ndarray):
                    out[k] = torch.from_numpy(v)
                elif k != "pdb_id":
                    out[k] = v
            return out
        raw["timers"] = timers.to_dict()
        return raw


def collate_ml1_batch(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Pad variable-length [L, 4, 3] protein complexes into a contiguous batched PyTorch tensor."""
    assert torch is not None, "PyTorch required for collate_ml1_batch"
    bsz = len(batch)
    max_l = max(int(item["coords"].shape[0]) for item in batch)
    coords = torch.zeros((bsz, max_l, 4, 3), dtype=torch.float32)
    mask = torch.zeros((bsz, max_l, 4), dtype=torch.uint8)
    chain_ids = torch.full((bsz, max_l), -1, dtype=torch.int16)
    aa_seq = torch.full((bsz, max_l), 20, dtype=torch.int8)
    lengths = torch.zeros((bsz,), dtype=torch.int32)

    for i, item in enumerate(batch):
        L = int(item["coords"].shape[0])
        lengths[i] = L
        if L > 0:
            coords[i, :L] = torch.nan_to_num(item["coords"], nan=0.0)
            mask[i, :L] = item["mask"]
            chain_ids[i, :L] = item["chain_ids"]
            aa_seq[i, :L] = item["aa_seq"]

    return {
        "pdb_ids": [item["pdb_id"] for item in batch],
        "coords": coords,
        "mask": mask,
        "chain_ids": chain_ids,
        "aa_seq": aa_seq,
        "lengths": lengths,
    }
