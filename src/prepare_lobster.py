"""
prepare_lobster.py — CPU-Only Zero-Leakage LOBSTER Dataset Builder:
  1. Matches all 671 LOBSTER representative SDF ensembles to PfamID & UniProt metadata
  2. Strict PfamID + UniProt connected-component split (72% train / 8% val / 20% unseen test Pfams)
  3. Strict cross-split canonical non-isomeric SMILES deduplication (ZERO test ligands in train/val!)
  4. Extracts 24D atom features (10 elem + 6D RDKit pharmacophores + 8 ring/hyb), Bondi vdW alpha,
     and 6D pharmacophore 3D feature centroids
  5. Samples balanced cross-scaffold pairs (10 <= N_heavy <= 60, 2D Morgan Tanimoto < 0.7)
     targeting 2,000 diverse Unseen-Pfam Test pairs + deterministic uniform SO(3) test rotations
  6. Generates fresh zero-leakage RDKit ETKDGv3 + MMFF94 conformers for all unique Test query ligands
"""
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs, RDLogger

from rdkit_features import extract_ligand_features, generate_etkdg_conformer, get_morgan_fp

RDLogger.DisableLog("rdApp.*")


def _random_so3_np(n: int, rng: np.random.Generator) -> np.ndarray:
    """Uniform Haar-distributed proper SO(3) rotation matrices via unit quaternions."""
    q = rng.normal(size=(n, 4))
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((n, 3, 3), dtype=np.float32)
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - z * w)
    R[:, 0, 2] = 2 * (x * z + y * w)
    R[:, 1, 0] = 2 * (x * y + z * w)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - x * w)
    R[:, 2, 0] = 2 * (x * z - y * w)
    R[:, 2, 1] = 2 * (y * z + x * w)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def _kabsch_np(P: np.ndarray, Q: np.ndarray):
    """Align centered P -> centered Q; returns R (3,3) and RMSD (A)."""
    H = Q.T @ P
    U, _, Vt = np.linalg.svd(H.astype(np.float64))
    d = np.linalg.det(U @ Vt)
    S = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
    R = (U @ S @ Vt).astype(np.float32)
    P_al = P @ R.T
    rmsd = float(np.sqrt(np.mean(np.sum((P_al - Q) ** 2, axis=-1))))
    return R, rmsd


def _parse_ensemble_worker(args):
    cluster, sdf_path, pfam_id, pfam_name = args
    if not os.path.exists(sdf_path):
        return cluster, []
    suppl = Chem.SDMolSupplier(sdf_path, removeHs=False, sanitize=True)
    seen_smi = set()
    parsed = []
    for idx, mol in enumerate(suppl):
        if mol is None:
            continue
        try:
            mol_h = Chem.RemoveHs(mol)
            if mol_h is None:
                continue
            n_h = mol_h.GetNumAtoms()
            if n_h < 10 or n_h > 60:
                continue
            # Keep only single-component organic ligands (skip disconnected multi-fragment salts if any)
            if len(Chem.GetMolFrags(mol_h)) > 1:
                continue
            smi_canon = Chem.MolToSmiles(mol_h, canonical=True, isomericSmiles=False)
            if not smi_canon or smi_canon in seen_smi:
                continue
            feats = extract_ligand_features(mol_h)
            if feats is None or feats["n_pharm"] == 0:
                continue
            fp = get_morgan_fp(mol_h)
            name = mol.GetProp("_Name") if mol.HasProp("_Name") else f"{cluster}_{idx}"
            pdb_id = mol.GetProp("pdb_id") if mol.HasProp("pdb_id") else ""
            mol_block = Chem.MolToMolBlock(feats["mol_heavy"])
            del feats["mol_heavy"]
            feats["name"] = name
            feats["pdb_id"] = pdb_id
            feats["cluster"] = cluster
            feats["pfam_id"] = pfam_id
            feats["pfam_name"] = pfam_name
            feats["smiles"] = smi_canon
            feats["mol_block"] = mol_block
            feats["fp_onbits"] = list(fp.GetOnBits())
            seen_smi.add(smi_canon)
            parsed.append(feats)
        except Exception:
            continue
    return cluster, parsed


def _etkdg_worker(args):
    lid, mol_block, pos_cryst, seed = args
    mol_c = Chem.MolFromMolBlock(mol_block, sanitize=True, removeHs=True)
    if mol_c is None:
        return lid, None
    mol_e, feats = generate_etkdg_conformer(mol_c, seed=seed)
    if feats is None:
        return lid, None
    # Compute best rigid Kabsch rotation from ETKDG conformer -> crystal pose via substructure atom mapping
    R_etk_to_cryst = None
    etk_rmsd = float("nan")
    try:
        matches = mol_e.GetSubstructMatches(mol_c, uniquify=False)
        if len(matches) > 0:
            best_rmsd = 1e9
            best_R = None
            for match in matches[:32]:
                if len(match) == pos_cryst.shape[0]:
                    pos_e_matched = feats["pos"][list(match)]
                    R_cand, rmsd_cand = _kabsch_np(pos_e_matched, pos_cryst)
                    if rmsd_cand < best_rmsd:
                        best_rmsd = rmsd_cand
                        best_R = R_cand
            R_etk_to_cryst = best_R
            etk_rmsd = best_rmsd
    except Exception:
        pass
    mol_e_block = Chem.MolToMolBlock(feats["mol_heavy"])
    del feats["mol_heavy"]
    feats["mol_block"] = mol_e_block
    feats["R_etk_to_cryst"] = R_etk_to_cryst
    feats["etk_cryst_rmsd"] = float(etk_rmsd)
    return lid, feats


def _tanimoto_from_onbits(b1: set, b2: set) -> float:
    inter = len(b1 & b2)
    union = len(b1) + len(b2) - inter
    return float(inter / union) if union > 0 else 0.0


def build_pfam_split(df: pd.DataFrame, seed: int = 42):
    """
    Strict connected-component split on PfamID + UniProt IDs.
    Any cluster with PfamID=='failed' is assigned strictly to train so 100% of val/test
    ensembles belong to verified, completely unseen Pfam families.
    """
    clusters = df["Cluster"].tolist()
    n = len(clusters)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    pfam_owner = {}
    uniprot_owner = {}
    failed_indices = set()

    for i, row in df.iterrows():
        pf = str(row["PfamID"]).strip()
        up_raw = str(row["Uniprotids"]).strip()
        if pf.lower() in ("failed", "nan", "none", ""):
            failed_indices.add(i)
            continue
        if pf in pfam_owner:
            union(i, pfam_owner[pf])
        else:
            pfam_owner[pf] = i
        if up_raw.lower() not in ("failed", "nan", "none", ""):
            for up in up_raw.split(";"):
                up = up.strip()
                if not up:
                    continue
                if up in uniprot_owner:
                    union(i, uniprot_owner[up])
                else:
                    uniprot_owner[up] = i

    comp_map = defaultdict(list)
    for i in range(n):
        if i in failed_indices:
            continue
        comp_map[find(i)].append(i)

    comps = list(comp_map.values())
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(comps))

    target_test = int(round(0.20 * n))
    target_val = int(round(0.08 * n))

    test_idx, val_idx, train_idx = [], [], list(failed_indices)
    for ci in order:
        c = comps[ci]
        if len(test_idx) < target_test and len(test_idx) + len(c) <= target_test + 18:
            test_idx.extend(c)
        elif len(val_idx) < target_val and len(c) <= 10 and len(val_idx) + len(c) <= target_val + 6:
            val_idx.extend(c)
        else:
            train_idx.extend(c)

    split_map = {}
    for i in train_idx:
        split_map[clusters[i]] = "train"
    for i in val_idx:
        split_map[clusters[i]] = "val"
    for i in test_idx:
        split_map[clusters[i]] = "test"

    # Strict zero-leakage verification on PfamID & UniProtID
    def _sets(idxs):
        pfs, ups = set(), set()
        for i in idxs:
            pf = str(df.iloc[i]["PfamID"]).strip()
            if pf.lower() not in ("failed", "nan", "none", ""):
                pfs.add(pf)
            up_raw = str(df.iloc[i]["Uniprotids"]).strip()
            if up_raw.lower() not in ("failed", "nan", "none", ""):
                for u in up_raw.split(";"):
                    if u.strip():
                        ups.add(u.strip())
        return pfs, ups

    tr_pf, tr_up = _sets(train_idx)
    va_pf, va_up = _sets(val_idx)
    te_pf, te_up = _sets(test_idx)
    assert len(tr_pf & te_pf) == 0, "Pfam leak train/test!"
    assert len(va_pf & te_pf) == 0, "Pfam leak val/test!"
    assert len(tr_pf & va_pf) == 0, "Pfam leak train/val!"
    assert len(tr_up & te_up) == 0, "UniProt leak train/test!"
    assert len(va_up & te_up) == 0, "UniProt leak val/test!"
    assert len(tr_up & va_up) == 0, "UniProt leak train/val!"

    stats = {
        "n_train_clusters": len(train_idx),
        "n_val_clusters": len(val_idx),
        "n_test_clusters": len(test_idx),
        "n_train_pfams": len(tr_pf),
        "n_val_pfams": len(va_pf),
        "n_test_pfams": len(te_pf),
        "pfam_overlap_train_test": 0,
        "uniprot_overlap_train_test": 0,
    }
    return split_map, stats


def sample_balanced_pairs(ens_pair_dict: dict, target_n: int, rng: np.random.Generator):
    """Round-robin ensemble-balanced sampling so every unseen Pfam ensemble contributes fairly."""
    keys = sorted(ens_pair_dict.keys())
    shuffled = {}
    for k in keys:
        arr = list(ens_pair_dict[k])
        rng.shuffle(arr)
        shuffled[k] = arr

    selected = []
    pos = {k: 0 for k in keys}
    while len(selected) < target_n:
        added_any = False
        for k in keys:
            if pos[k] < len(shuffled[k]):
                selected.append(shuffled[k][pos[k]])
                pos[k] += 1
                added_any = True
                if len(selected) >= target_n:
                    break
        if not added_any:
            break
    return selected


def main():
    t0 = time.time()
    base = "/home/huosimin/mogn_route_a/block3_lobster/data"
    csv_path = os.path.join(base, "protein_diversity/Protein_Diversity_112024/results/lobster_broad_cluster_data.csv")
    rep_dir = os.path.join(base, "lobster_raw/LOBSTER_112024/representatives")
    out_pt = os.path.join(base, "lobster_processed.pt")
    out_json = "/home/huosimin/mogn_route_a/block3_lobster/results/dataset_summary.json"
    os.makedirs(os.path.dirname(out_json), exist_ok=True)

    df = pd.read_csv(csv_path)
    print(f"Loaded Pfam metadata CSV: {len(df)} clusters, {df['PfamID'].nunique()} unique PfamIDs", flush=True)

    # Map cluster names to exact representative SDF files (case-insensitive fallback)
    rep_files = os.listdir(rep_dir)
    rep_lower = {f.lower(): f for f in rep_files}
    tasks = []
    matched = 0
    for _, row in df.iterrows():
        cl = str(row["Cluster"]).strip()
        cand = f"{cl}-ligands.sdf"
        fname = cand if cand in rep_files else rep_lower.get(cand.lower(), None)
        if fname is not None:
            matched += 1
            tasks.append((cl, os.path.join(rep_dir, fname), str(row["PfamID"]).strip(), str(row["PfamName"]).strip()))
    print(f"Matched {matched}/{len(df)} clusters to representative SDF files", flush=True)

    split_map, split_stats = build_pfam_split(df, seed=42)
    print("Pfam Zero-Leakage Split:", json.dumps(split_stats), flush=True)

    n_workers = min(32, os.cpu_count() or 8)
    print(f"Parsing all {len(tasks)} ensembles & extracting 6D pharmacophores on {n_workers} CPU workers...", flush=True)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        parsed_res = list(ex.map(_parse_ensemble_worker, tasks, chunksize=8))

    ens_mols = {cl: mols for cl, mols in parsed_res if len(mols) >= 2}
    print(f"Ensembles with >=2 valid drug-like ligands (10<=N<=60): {len(ens_mols)}", flush=True)

    # Strict cross-split canonical SMILES deduplication (test > val > train priority)
    test_smiles = set()
    val_smiles = set()
    for cl, mols in ens_mols.items():
        sp = split_map[cl]
        if sp == "test":
            for m in mols:
                test_smiles.add(m["smiles"])
    for cl, mols in ens_mols.items():
        sp = split_map[cl]
        if sp == "val":
            for m in mols:
                if m["smiles"] not in test_smiles:
                    val_smiles.add(m["smiles"])

    dropped_train_for_test = 0
    dropped_train_for_val = 0
    dropped_val_for_test = 0

    ligands = {}
    ens_lig_ids = {"train": defaultdict(list), "val": defaultdict(list), "test": defaultdict(list)}
    next_lid = 0
    fp_sets = {}

    for cl in sorted(ens_mols.keys()):
        sp = split_map[cl]
        for m in ens_mols[cl]:
            smi = m["smiles"]
            if sp == "val" and smi in test_smiles:
                dropped_val_for_test += 1
                continue
            if sp == "train":
                if smi in test_smiles:
                    dropped_train_for_test += 1
                    continue
                if smi in val_smiles:
                    dropped_train_for_val += 1
                    continue
            lid = next_lid
            next_lid += 1
            fp_sets[lid] = set(m.pop("fp_onbits"))
            ligands[lid] = m
            ens_lig_ids[sp][cl].append(lid)

    # Verify ZERO SMILES overlap across splits
    smi_by_sp = {
        sp: {ligands[lid]["smiles"] for lids in ens_lig_ids[sp].values() for lid in lids}
        for sp in ("train", "val", "test")
    }
    assert len(smi_by_sp["train"] & smi_by_sp["test"]) == 0
    assert len(smi_by_sp["val"] & smi_by_sp["test"]) == 0
    assert len(smi_by_sp["train"] & smi_by_sp["val"]) == 0
    print(
        f"Canonical SMILES Dedup Verified (0 overlap!): "
        f"train={len(smi_by_sp['train'])} unique, val={len(smi_by_sp['val'])}, test={len(smi_by_sp['test'])} | "
        f"dropped: tr->te={dropped_train_for_test}, tr->va={dropped_train_for_val}, va->te={dropped_val_for_test}",
        flush=True
    )

    # Build cross-scaffold pairs (2D Morgan Tanimoto < 0.7) within each ensemble
    ens_pairs_by_sp = {"train": {}, "val": {}, "test": {}}
    pair_counts = {"train": 0, "val": 0, "test": 0}
    centroid_offsets_test = []

    for sp in ("train", "val", "test"):
        for cl, lids in ens_lig_ids[sp].items():
            if len(lids) < 2:
                continue
            plist = []
            for a_i in range(len(lids)):
                la = lids[a_i]
                for b_i in range(a_i + 1, len(lids)):
                    lb = lids[b_i]
                    if ligands[la]["smiles"] == ligands[lb]["smiles"]:
                        continue
                    t2d = _tanimoto_from_onbits(fp_sets[la], fp_sets[lb])
                    if t2d >= 0.70:
                        continue
                    c_off = float(np.linalg.norm(ligands[la]["centroid"] - ligands[lb]["centroid"]))
                    if sp == "train":
                        plist.append((la, lb, t2d, c_off))
                    else:
                        plist.append({
                            "q_id": la,
                            "r_id": lb,
                            "cluster": cl,
                            "pfam_id": ligands[la]["pfam_id"],
                            "pfam_name": ligands[la]["pfam_name"],
                            "tanimoto_2d": t2d,
                            "centroid_offset_A": c_off,
                        })
                        if sp == "test":
                            centroid_offsets_test.append(c_off)
            if len(plist) > 0:
                ens_pairs_by_sp[sp][cl] = plist
                pair_counts[sp] += len(plist)

    print(
        f"Total valid cross-scaffold pairs (<0.7): train={pair_counts['train']} ({len(ens_pairs_by_sp['train'])} ens), "
        f"val={pair_counts['val']} ({len(ens_pairs_by_sp['val'])} ens), "
        f"test={pair_counts['test']} ({len(ens_pairs_by_sp['test'])} ens)",
        flush=True
    )

    rng = np.random.default_rng(42)
    val_pairs = sample_balanced_pairs(ens_pairs_by_sp["val"], target_n=600, rng=rng)
    test_pairs = sample_balanced_pairs(ens_pairs_by_sp["test"], target_n=2000, rng=rng)

    # Randomly orient (q_id, r_id) order 50/50 for test/val pairs deterministically
    for plist in (val_pairs, test_pairs):
        for p in plist:
            if rng.random() < 0.5:
                p["q_id"], p["r_id"] = p["r_id"], p["q_id"]

    val_R_rand = _random_so3_np(len(val_pairs), rng)
    test_R_rand = _random_so3_np(len(test_pairs), rng)

    # Convert train pairs to compact (la, lb) tuples per ensemble
    train_ens_pairs = {cl: [(x[0], x[1]) for x in plist] for cl, plist in ens_pairs_by_sp["train"].items()}

    # Generate zero-leakage ETKDGv3 + MMFF94 conformers for ALL unique test query ligands
    unique_test_qids = sorted({p["q_id"] for p in test_pairs})
    print(f"Generating zero-leakage ETKDGv3 + MMFF94 conformers for {len(unique_test_qids)} unique test query ligands...", flush=True)
    etk_tasks = [(lid, ligands[lid]["mol_block"], ligands[lid]["pos"], 1000 + lid) for lid in unique_test_qids]
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        etk_res = list(ex.map(_etkdg_worker, etk_tasks, chunksize=8))

    etkdg_ligands = {}
    etk_rmsds = []
    for lid, fdict in etk_res:
        if fdict is not None:
            etkdg_ligands[lid] = fdict
            if np.isfinite(fdict["etk_cryst_rmsd"]):
                etk_rmsds.append(fdict["etk_cryst_rmsd"])
    print(
        f"ETKDGv3 success: {len(etkdg_ligands)}/{len(unique_test_qids)} ligands "
        f"({100.0*len(etkdg_ligands)/max(len(unique_test_qids),1):.1f}%) | "
        f"Median ETKDG-vs-Crystal heavy-atom RMSD = {np.median(etk_rmsds):.2f} A (Mean = {np.mean(etk_rmsds):.2f} A)",
        flush=True
    )

    test_tan = np.array([p["tanimoto_2d"] for p in test_pairs])
    test_coff = np.array([p["centroid_offset_A"] for p in test_pairs])
    summary = {
        "split_stats": split_stats,
        "unique_smiles": {k: len(v) for k, v in smi_by_sp.items()},
        "smiles_overlap_train_test": 0,
        "smiles_overlap_val_test": 0,
        "dropped_for_dedup": {
            "train_in_test": dropped_train_for_test,
            "train_in_val": dropped_train_for_val,
            "val_in_test": dropped_val_for_test,
        },
        "total_cross_scaffold_pairs_lt07": pair_counts,
        "active_ensembles_with_pairs": {sp: len(ens_pairs_by_sp[sp]) for sp in ("train", "val", "test")},
        "val_pairs_sampled": len(val_pairs),
        "test_pairs_sampled": len(test_pairs),
        "test_stratification": {
            "all_lt07": int((test_tan < 0.7).sum()),
            "mod_lt04": int((test_tan < 0.4).sum()),
            "hard_lt03": int((test_tan < 0.3).sum()),
        },
        "test_crystal_centroid_offset_A": {
            "mean": float(np.mean(test_coff)),
            "median": float(np.median(test_coff)),
            "p90": float(np.percentile(test_coff, 90)),
        },
        "etkdg_stress_test": {
            "unique_test_queries": len(unique_test_qids),
            "etkdg_success": len(etkdg_ligands),
            "etkdg_vs_crystal_rmsd_mean_A": float(np.mean(etk_rmsds)) if etk_rmsds else float("nan"),
            "etkdg_vs_crystal_rmsd_med_A": float(np.median(etk_rmsds)) if etk_rmsds else float("nan"),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    print("\n=== DATASET SUMMARY ===")
    print(json.dumps(summary, indent=2), flush=True)

    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    torch.save({
        "ligands": ligands,
        "train_ens_pairs": train_ens_pairs,
        "val_pairs": val_pairs,
        "val_R_rand": val_R_rand,
        "test_pairs": test_pairs,
        "test_R_rand": test_R_rand,
        "etkdg_ligands": etkdg_ligands,
        "summary": summary,
    }, out_pt)
    print(f"Saved preprocessed LOBSTER dataset to {out_pt} ({os.path.getsize(out_pt)/1e6:.1f} MB) in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
