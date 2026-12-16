# MOGN: Multi-Order SO(3) Rotation Gram Geometry & Differentiable Riemannian Gauss–Newton Decoding

This archive provides the complete source code, minimal working example, experiment scripts, publication figure-generation scripts, zero-leakage dataset split metadata, exported 3D molecular showcase structures, and verified multi-seed quantitative result archives accompanying the ACS *Journal of Chemical Information and Modeling* (JCIM) manuscript:

> **Simin Huo and Ning Li\\*** (School of Automation and Intelligent Sensing, Shanghai Jiao Tong University, Shanghai, China)  
> *Multi-Order SO(3) Rotation Gram Geometry and Differentiable Riemannian Gauss–Newton Decoding for 3D Molecular Alignment and Ligand Overlay*  
> Corresponding author: Ning Li (`ning_li@sjtu.edu.cn`)  
> Public GitHub Repository: `https://github.com/cominder/MOGN`

---

## 1. Directory Structure

```text
MOGN/
├── README.md                                  # This guide
├── LICENSE                                    # MIT License
├── requirements.txt                           # Python dependencies
├── mogn_head.py                               # Standalone MOGN decoding module (Remark 3 body-frame H0, GN-IFT, O24, O(3) parity, so3_exp_smooth)
├── mwe_mogn_demo.py                           # Self-contained CPU/GPU minimal working verification demo
├── src/                                       # Shared model, 28D feature, ROCS metric, and split preparation modules
│   ├── pharm_gnn_v2.py                        # 28D strictly O(3)-equivariant PharmGNN encoder
│   ├── rdkit_features.py                      # Chiral-tag-free 28D atom features & exterior-shell Gasteiger Coulomb proxy
│   ├── rocs_metrics.py                        # Exact Gaussian-volume ShapeTanimoto / ColorTanimoto / ComboTanimoto
│   ├── bio_models.py                          # PoseBusters-424 ligand SDF loader & BioEquivGNN encoder
│   └── prepare_lobster.py                     # Zero-leakage LOBSTER 2024 Pfam/UniProt/SMILES split & ETKDGv3 generator
├── experiments/                               # Training & evaluation scripts for all 3 active benchmarks
│   ├── qm9_causal_5seed.py                    # QM9 5-seed causal ablation & l=1 controls (Table 1, Fig. 2a, Fig. S1b)
│   ├── qm9_strong_l1_and_body_frame_H0.py     # QM9 wide/unit-norm l=1 controls & Remark 3 body-frame H0 benchmark (Table 1, Table S2)
│   ├── qm9_rgd_depth_and_latency.py           # QM9 first-order RGD stability, T_eval unrolling, A100 latency (Fig. 2c, Table S2)
│   ├── qm9_plugin_backbones.py                # QM9 plug-and-play transfer: TFN, Equiformer-3D, MACE (Fig. 2b)
│   ├── qm9_singlech_l2_and_latency.py         # Single-channel l=2 Frobenius constancy & LOBSTER RTX 3090 latency (Fig. S1a)
│   ├── posebusters424_clustered_mf.py         # 3-seed zero-leakage scaffold-clustered PoseBusters-424 + Matrix-Fisher (Table S3)
│   ├── lobster_se3_esp_mogn.py                # 3-seed SE(3)-ESP-Implicit-MOGN on unseen-Pfam LOBSTER 2024 (Table 2, Table S4, Fig. 3)
│   ├── lobster_rocs24_smooth.py               # Classical ROCS-Grad-24 smooth SE(3) reference (Table 2, Table S4)
│   ├── lobster_chirality_o3.py                # Zero-retraining O(3) parity chirality evaluation (Table 2, Table S4, Fig. 3d)
│   ├── lobster_and_qm9_retrain_ablations.py   # QM9 Kabsch + MO aux & LOBSTER SE(3)-ESP-Kabsch 3-seed ablations (Tables 1–2, S4)
│   ├── lobster_fast_eval_and_unit_tests.py    # Cluster-bootstrap CIs, classical chirality, equivariance/mirror/GN-IFT tests (Tables S4–S5)
│   ├── lobster_matched_budget_start_sweep.py  # Synchronized ROCS-Grad-k vs MOGN top-k start sweep & 3-stage timing (Table 2, S4, Fig. 4)
│   └── export_fig1_real_qm9.py                # Exports real QM9 molecule #377 energy landscape & GN trajectory for Fig. 1d–e
├── figures_code/                              # Self-contained figure reproduction scripts (writes to figures_out/)
│   ├── make_fig1_v5.py                        # Reproduces Figure 1 (Gram geometry + real QM9 #377 landscape)
│   ├── make_figs_2_3_4_S1_v5.py               # Reproduces Figures 2, 3, 4, and Supporting Figure S1
│   └── make_toc_v5_planB.py                   # Reproduces the ACS JCIM TOC Graphic (3.25 x 1.75 in, PDF/PNG/TIFF)
├── data/                                      # Included dataset artifacts, split metadata, and 3D showcase structures
│   ├── fig1_qm9_real_data.npz                 # Real QM9 #377 rotational energy surface & GN trajectory backing Fig. 1d–e
│   ├── qm9_uncharacterized.txt                # Official QM9 uncharacterized-molecule filter list
│   ├── lobster_protein_diversity_2024.zip     # Official LOBSTER 2024 Pfam/UniProt cluster tables for zero-leakage splitting
│   └── showcases/                             # Exported 3D SDF structures & PyMOL scripts for Fig. 3c (PF00439, PF07714)
└── results_json/                              # Verified multi-seed JSON archives backing every table & figure in main text + SI
    ├── qm9_causal_5seed.json                  # Table 1, Fig. 2a, Fig. S1b
    ├── qm9_plugin_backbones.json              # Fig. 2b (TFN, Equiformer-3D, MACE)
    ├── qm9_rgd_and_a100_latency.json          # Fig. 2c, Table S2
    ├── jcim_patch_results.json                # Table 1 (strong l=1 controls), Table S2 (Remark 3 H0 speedup)
    ├── singlech_l2_and_lobster_latency.json   # Fig. S1a (single-channel l=2 Frobenius vs LogDet)
    ├── posebusters424_clustered_mf.json       # Table S3 (PoseBusters-424 zero-leakage scaffold-clustered split)
    ├── lobster2024_dataset_split_audit.json   # Section 2.3 & Table S1 (0% Pfam / UniProt / SMILES overlap audit)
    ├── lobster2024_se3_esp_3seed.json         # Table 2, Table S4, Fig. 3a–b
    ├── lobster2024_rocs24_smooth.json         # Table 2, Table S4 (ROCS-Grad-24 reference)
    ├── lobster2024_chirality_o3_3seed.json    # Table 2, Table S4, Fig. 3d
    ├── jcim_v3_retrain_results.json           # Tables 1–2, Table S4 (QM9 MO-aux Kabsch & LOBSTER SE(3)-ESP-Kabsch 3-seed)
    ├── jcim_v3_fast_eval_results.json         # Tables S4–S5 (cluster-bootstrap CIs, classical chirality, equivariance/mirror/GN-IFT tests)
    └── jcim_v4_start_sweep_results.json       # Table 2, Table S4, Fig. 4a–b (synchronized start-count sweep & 3-stage timings)
```

---

## 2. Quick Installation & Minimal Working Example (MWE)

```bash
conda create -n mogn python=3.10 -y
conda activate mogn
pip install -r requirements.txt
python mwe_mogn_demo.py
```

`mwe_mogn_demo.py` runs on CPU or GPU in seconds and directly verifies:
1. **Theorem 2** single-channel $l=2$ Frobenius constancy on $S^4$ ($\|M(v^{(2)}) - 2I_3\|_F^2 \equiv 6$, vanishing tangent Frobenius gradient vs. non-vanishing $-\log\det M$ gradient);
2. **Remark 3** constant-$H_0$ body-frame Gauss–Newton convergence (`mogn_head.py`);
3. Zero-retraining $\mathrm{O}(3)$ parity mirror-inversion detection.

---

## 3. Reproducing All Publication Figures from Verified Data

All figures in the manuscript and Supporting Information (Figures 1–4, Supporting Figure S1, and the JCIM TOC Graphic) can be regenerated directly from the included `data/` and `results_json/` files without retraining:

```bash
python figures_code/make_fig1_v5.py
python figures_code/make_figs_2_3_4_S1_v5.py
python figures_code/make_toc_v5_planB.py
```

Rendered PDF, PNG, and TIFF files are written to `figures_out/`.

---

## 4. External Public Datasets (for Full Training from Scratch)

Large third-party raw coordinate archives are not duplicated inside this supplementary archive and can be obtained from their official public repositories:
- **QM9** (Ramakrishnan et al., *Sci. Data* 2014): downloaded automatically via `torch_geometric.datasets.QM9` (using `data/qm9_uncharacterized.txt` for official filtering).
- **PoseBusters-424** (Buttenschoen et al., *Chem. Sci.* 2024): official PoseBusters Benchmark Set (`https://zenodo.org/records/8278563`); zero-leakage Morgan/Butina scaffold clustering (`Tanimoto >= 0.4`, 337 train / 87 test complexes) is performed deterministically inside `experiments/posebusters424_clustered_mf.py`.
- **LOBSTER 2024** (Hönig et al., *J. Comput.-Aided Mol. Des.* 2025): official ligand ensembles from Zenodo DOI `10.5281/zenodo.12658320`. Together with the included `data/lobster_protein_diversity_2024.zip`, run `src/prepare_lobster.py` to reconstruct the exact zero-leakage unseen-Pfam split (481 train / 55 val / 135 test clusters; 0% Pfam, UniProt, or canonical SMILES overlap; 2,000 test pairs across 132 ensembles and 75 represented unseen Pfams) audited in `results_json/lobster2024_dataset_split_audit.json`.

---

## 5. License

Released under the MIT License (see `LICENSE`).
