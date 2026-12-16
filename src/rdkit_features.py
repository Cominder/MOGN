"""
rdkit_features.py — 6D RDKit Classic Pharmacophore + Element + Ring/Hybridization Feature Extractor,
Grant & Pickup vdW Parameters, and Zero-Leakage ETKDGv3 + MMFF94 Conformer Generator.
"""
import os
import numpy as np
from rdkit import Chem, RDConfig, RDLogger
from rdkit.Chem import AllChem, ChemicalFeatures, rdFingerprintGenerator
from rocs_metrics import vdw_to_alpha, gaussian_shape_overlap_np, gaussian_color_overlap_np

RDLogger.DisableLog("rdApp.*")

ELEM_LIST = ["C", "N", "O", "S", "F", "P", "Cl", "Br", "I"]
ELEM_TO_IDX = {e: i for i, e in enumerate(ELEM_LIST)}

# 6 classic medicinal-chemistry pharmacophore families in RDKit BaseFeatures.fdef
PHARM_FAMILIES = [
    "Donor",          # 0: HBD
    "Acceptor",       # 1: HBA
    "Aromatic",       # 2: Aromatic ring
    "Hydrophobe",     # 3: Hydrophobic (also maps LumpedHydrophobe)
    "PosIonizable",   # 4: Positively ionizable
    "NegIonizable",   # 5: Negatively ionizable
]
FAM_TO_IDX = {
    "Donor": 0,
    "Acceptor": 1,
    "Aromatic": 2,
    "Hydrophobe": 3,
    "LumpedHydrophobe": 3,
    "PosIonizable": 4,
    "NegIonizable": 5,
}

_FEAT_FACTORY = None
_MORGAN_GEN = None
_PTABLE = Chem.GetPeriodicTable()


def get_feature_factory():
    global _FEAT_FACTORY
    if _FEAT_FACTORY is None:
        fdef = os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
        _FEAT_FACTORY = ChemicalFeatures.BuildFeatureFactory(fdef)
    return _FEAT_FACTORY


def get_morgan_fp(mol):
    global _MORGAN_GEN
    if _MORGAN_GEN is None:
        _MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    return _MORGAN_GEN.GetFingerprint(mol)


def extract_ligand_features(mol_in):
    """
    Extract heavy-atom centered 3D coordinates, 24D scalar features (10 elem + 6 pharm + 8 ring/hyb),
    Bondi vdW alpha exponents, and 6D pharmacophore 3D feature centroids & types.
    Returns dict or None if invalid.
    """
    if mol_in is None:
        return None
    try:
        mol = Chem.RemoveHs(mol_in)
    except Exception:
        return None
    if mol is None or mol.GetNumConformers() == 0:
        return None

    n_heavy = mol.GetNumAtoms()
    conf = mol.GetConformer()
    pos_raw = np.zeros((n_heavy, 3), dtype=np.float32)
    for i in range(n_heavy):
        p = conf.GetAtomPosition(i)
        pos_raw[i, 0] = p.x
        pos_raw[i, 1] = p.y
        pos_raw[i, 2] = p.z

    if not np.all(np.isfinite(pos_raw)):
        return None

    centroid = pos_raw.mean(axis=0).astype(np.float32)
    pos = (pos_raw - centroid[None, :]).astype(np.float32)

    # Extract RDKit classic 6D pharmacophores
    fac = get_feature_factory()
    feats = fac.GetFeaturesForMol(mol)

    # Atom-level 6D pharmacophore flags + 3D feature centroids for T_color
    atom_pharm = np.zeros((n_heavy, 6), dtype=np.float32)
    cpos_list = []
    ctype_list = []

    # Check if LumpedHydrophobe exists; prefer LumpedHydrophobe for color centers (ROCS-style),
    # falling back to Hydrophobe if no LumpedHydrophobe is present, while marking all Hydrophobe atoms in atom_pharm.
    has_lumped = any(f.GetFamily() == "LumpedHydrophobe" for f in feats)

    for f in feats:
        fam = f.GetFamily()
        if fam not in FAM_TO_IDX:
            continue
        fidx = FAM_TO_IDX[fam]
        aids = f.GetAtomIds()
        for aid in aids:
            if 0 <= aid < n_heavy:
                atom_pharm[aid, fidx] = 1.0
        # For 3D Color Tanimoto feature centers: avoid double-counting Hydrophobe + LumpedHydrophobe
        if fam == "Hydrophobe" and has_lumped:
            continue
        fp = f.GetPos()
        cpos_list.append([fp.x - centroid[0], fp.y - centroid[1], fp.z - centroid[2]])
        ctype_list.append(fidx)

    if len(cpos_list) > 0:
        cpos = np.array(cpos_list, dtype=np.float32)
        ctype = np.array(ctype_list, dtype=np.int64)
    else:
        cpos = np.zeros((0, 3), dtype=np.float32)
        ctype = np.zeros((0,), dtype=np.int64)

    # 24D atom scalar features + Bondi vdW radii
    x_feat = np.zeros((n_heavy, 24), dtype=np.float32)
    vdw_r = np.zeros((n_heavy,), dtype=np.float32)

    for i, atom in enumerate(mol.GetAtoms()):
        sym = atom.GetSymbol()
        eidx = ELEM_TO_IDX.get(sym, len(ELEM_LIST))  # 0..9
        x_feat[i, eidx] = 1.0
        x_feat[i, 10:16] = atom_pharm[i]
        x_feat[i, 16] = 1.0 if atom.IsInRing() else 0.0
        x_feat[i, 17] = 1.0 if atom.GetIsAromatic() else 0.0
        hyb = atom.GetHybridization()
        if hyb == Chem.rdchem.HybridizationType.SP:
            x_feat[i, 18] = 1.0
        elif hyb == Chem.rdchem.HybridizationType.SP2:
            x_feat[i, 19] = 1.0
        elif hyb == Chem.rdchem.HybridizationType.SP3:
            x_feat[i, 20] = 1.0
        else:
            x_feat[i, 21] = 1.0
        x_feat[i, 22] = min(atom.GetDegree(), 6) / 4.0
        x_feat[i, 23] = float(np.clip(atom.GetFormalCharge(), -2, 2)) / 2.0

        r = _PTABLE.GetRvdw(atom.GetAtomicNum())
        vdw_r[i] = float(r) if r > 0.5 else 1.70

    alpha = vdw_to_alpha(vdw_r).astype(np.float32)
    vaa = gaussian_shape_overlap_np(pos, alpha, pos, alpha)
    caa = gaussian_color_overlap_np(cpos, ctype, cpos, ctype)

    return {
        "pos": pos,                 # (N, 3) centered
        "centroid": centroid,       # (3,) original crystal centroid
        "x_feat": x_feat,           # (N, 24)
        "vdw_r": vdw_r,             # (N,)
        "alpha": alpha,             # (N,)
        "cpos": cpos,               # (M, 3) centered
        "ctype": ctype,             # (M,)
        "vaa": float(vaa),
        "caa": float(caa),
        "n_heavy": int(n_heavy),
        "n_pharm": int(len(ctype)),
        "mol_heavy": mol,
    }


def generate_etkdg_conformer(mol_crystal, seed: int = 42):
    """
    Generate a fresh zero-leakage 3D conformer from SMILES via RDKit ETKDGv3 + MMFF94 minimization.
    ZERO crystal coordinates are used!
    Returns (mol_etkdg_heavy, features_dict) or (None, None).
    """
    try:
        mol_h = Chem.RemoveHs(mol_crystal)
        smi = Chem.MolToSmiles(mol_h, canonical=True, isomericSmiles=True)
        m2 = Chem.MolFromSmiles(smi)
        if m2 is None:
            return None, None
        m2 = Chem.AddHs(m2)
        params = AllChem.ETKDGv3()
        params.randomSeed = int(seed)
        params.useRandomCoords = False
        rc = AllChem.EmbedMolecule(m2, params)
        if rc != 0:
            params.useRandomCoords = True
            rc = AllChem.EmbedMolecule(m2, params)
        if rc != 0:
            return None, None
        try:
            if AllChem.MMFFHasAllMoleculeParams(m2):
                AllChem.MMFFOptimizeMolecule(m2, maxIters=500)
            else:
                AllChem.UFFOptimizeMolecule(m2, maxIters=500)
        except Exception:
            pass
        m2_heavy = Chem.RemoveHs(m2)
        feats = extract_ligand_features(m2_heavy)
        if feats is None:
            return None, None
        return m2_heavy, feats
    except Exception:
        return None, None


if __name__ == "__main__":
    fac = get_feature_factory()
    print("BaseFeatures families:", fac.GetFeatureFamilies())
    m = Chem.AddHs(Chem.MolFromSmiles("c1ccc(cc1)C(=O)NCCN(C)C"))
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    AllChem.EmbedMolecule(m, params)
    AllChem.MMFFOptimizeMolecule(m)
    m = Chem.RemoveHs(m)
    d = extract_ligand_features(m)
    print("Extracted:", d["n_heavy"], "heavy atoms,", d["n_pharm"], "pharm centers, feat shape:", d["x_feat"].shape)
    print("Pharm counts per type:", [(PHARM_FAMILIES[i], int((d["ctype"] == i).sum())) for i in range(6)])
    print("vaa:", round(d["vaa"], 2), "caa:", round(d["caa"], 2))
    m_etk, d_etk = generate_etkdg_conformer(m, seed=123)
    print("ETKDG ok:", d_etk["n_heavy"], "heavy atoms,", d_etk["n_pharm"], "pharm centers")
