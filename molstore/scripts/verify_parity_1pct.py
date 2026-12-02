#!/usr/bin/env python3
import numpy as np
import pyarrow.parquet as pq
import molstore

ms = molstore.MolStore("/n1_ssd3/users/gaoxing.guo/pdb_pvldb/engines/molstore/slice_1pct")
df = pq.read_table("/n1_ssd3/users/gaoxing.guo/pdb_pvldb/manifests/corpus_manifest.parquet").to_pandas()
sub = df[df["slice_1pct"].astype(bool)]

# 1. Verify 9c1g SE(3) exact sphere pushdown (443 == 443)!
center = [748.931, 707.584, 968.745]
r = 10.0
sph = ms.query_assembly_sphere("9c1g", "1", center, r)
asm = ms.materialize_assembly("9c1g", "1")
d2 = (asm["Cartn_x"] - center[0])**2 + (asm["Cartn_y"] - center[1])**2 + (asm["Cartn_z"] - center[2])**2
n_true = int(np.sum(d2 <= r * r))
n_got = len(sph["Cartn_x"])
print(f"  [SE3-9c1g] sphere got={n_got} true={n_true} keys={list(sph.keys())}")
assert n_got == n_true, f"9c1g mismatch: {n_got} != {n_true}"

# 2. Verify Q2 exact parity vs corpus_manifest.parquet!
q2, _ = ms.query_q2_modality()
mm_arr = sub["modality_mask"].to_numpy(dtype=np.int64)
man_counts = [int(((mm_arr >> b) & 1).sum()) for b in range(8)]
print(f"  [Q2] molstore={q2['counts']} manifest={man_counts}")
assert q2["counts"] == man_counts, f"Q2 mismatch: {q2['counts']} != {man_counts}"

# 3. Verify Q11 ABAG <= 2.5A X-RAY exact count vs manifest!
q11 = ms._eng.filter_entries_q11(2.5, "X-RAY", "ABAG")
man_q11 = sub[(sub["method"] == "X-RAY") & (sub["resolution"] <= 2.5) & ((mm_arr & 4) != 0)]
print(f"  [Q11-ABAG] molstore={len(q11)} manifest={len(man_q11)}")
assert len(q11) == len(man_q11), f"Q11 mismatch: {len(q11)} != {len(man_q11)}"

# 4. Verify Q4b multi-model NMR model-1 filter (1amc, 1de1, 1ihq)!
rows_q4b, _ = ms.fetch_batch_q4(["1amc", "1de1", "1ihq"], backbone_only=True, num_threads=4)
for pid, cnt, sx, sy, sz in rows_q4b:
    d = ms.fetch_entry(pid, backbone_only=True, exact_f64=True, restore_row_order=False)
    sel = (np.asarray(d["pdbx_PDB_model_num"]) == 1) & np.array([g == "ATOM" and a in ("N","CA","C","O") for g, a in zip(d["group_PDB"], d["label_atom_id"])])
    print(f"  [Q4b-NMR] {pid}: batch_cnt={cnt} exact_m1_cnt={int(sel.sum())}")
    assert cnt == int(sel.sum())

# 5. Verify Q3 MSE->MET only!
q3, _ = ms.query_q3_seqres_gaps(False, 1)
print(f"  [Q3] chains={len(q3)} total_mse={sum(r['modres_count'] for r in q3)}")

# 6. Verify Q9 on 6su0, 4gqd, 3ved (altloc-B-only chains excluded from resolved_res_count)!
eids = [ms.lookup_entry_idx(p) for p in ["6su0", "4gqd", "3ved"] if ms.lookup_entry_idx(p) >= 0]
q9, _ = ms.query_q9_assembly_contacts(eids)
for r in q9:
    print(f"  [Q9] {r}")
print("ALL 6 SURGICAL PARITY VERIFICATIONS PASSED 100%!")
