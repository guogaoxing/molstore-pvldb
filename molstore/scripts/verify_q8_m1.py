#!/usr/bin/env python3
import numpy as np
import molstore

ms = molstore.MolStore("/n1_ssd3/users/gaoxing.guo/pdb_pvldb/engines/molstore/slice_10pct")
for pid in ("1htq", "2ku2"):
    idx = ms.lookup_entry_idx(pid)
    assert idx >= 0, f"{pid} not in slice_10pct"
    d = ms.fetch_entry(pid, backbone_only=False, exact_f64=True, restore_row_order=False)
    m = np.asarray(d["pdbx_PDB_model_num"])
    x, y, z = np.asarray(d["Cartn_x"]), np.asarray(d["Cartn_y"]), np.asarray(d["Cartn_z"])
    # Entry AABB center
    m1 = (m == 1)
    cx, cy, cz = 0.5*(x[m1].min()+x[m1].max()), 0.5*(y[m1].min()+y[m1].max()), 0.5*(z[m1].min()+z[m1].max())
    r = 25.0
    d2 = (x - cx)**2 + (y - cy)**2 + (z - cz)**2
    n_true_m1 = int(np.sum(m1 & (d2 <= r * r)))
    n_all_mod = int(np.sum(d2 <= r * r))
    q8, _ = ms.query_q8_sphere_crop(idx, -1, cx, cy, cz, r)
    n_got = int(q8["atoms_found"])
    print(f"  [Q8-M1] {pid}: got={n_got} true_m1={n_true_m1} (all_models_would_be={n_all_mod})")
    assert n_got == n_true_m1, f"Mismatch on {pid}: {n_got} != {n_true_m1}"
print("Q8 MULTI-MODEL MODEL-1 FILTER VERIFIED 100%!")
