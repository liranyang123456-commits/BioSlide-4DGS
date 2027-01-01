# BioSlide-4DGS

**Pleura-Gated Gaussian and Periodic Deformation Fields for Thoracic Respiratory Registration**

Research code, pretrained CBCT prior weights, command-line registration interface, archived per-case metrics, and table/figure generation scripts accompanying the manuscript submitted to *Computer Methods and Programs in Biomedicine* (CMPB).

Ranyang Li\*, Zhuoyi Li, Ziyu Zhu, Nan Wei, Wufeng Liu, Chao Fan (Henan University of Technology, Zhengzhou, China)

> **Research-use notice:** This repository provides research software and scalar benchmark logs only (no raw patient scans, masks, landmarks, or displacement fields). It is not a certified clinical medical device.

## Key Results Summary

All reported means use automatic moving-image masks unless noted otherwise (`TempAcc` in mm/phase^2; lower is better).

| Dataset | Metric | BioSlide-4DGS | Strongest Published Competitor | Notes |
| :--- | :--- | :---: | :---: | :--- |
| Lung-DIR-QA (external, 30 patients, 37,855 landmarks) | Landmark TRE (mm) | **0.86 ± 0.66** | 0.91 ± 0.55 (uniGradICON+IO) | HL 0.10 mm ($p_\text{Holm}<0.001$); paired mean diff +0.055 mm (CI −0.047 to +0.123); >2 mm tail 5.79% vs 7.90% (29/30) |
| Lung250M-4B (external, 12 pairs, 1,200 manual landmarks) | Landmark TRE (mm) | 2.40 ± 0.74 | **2.39 ± 0.52** (uniGradICON+IO) | Statistically equal ($p_\text{Holm}=0.407$); >2 mm tail 41.75% vs 46.00% (11/12) |
| NLST (external, 10 patients, 21,349 keypoints) | Keypoint TRE (mm) | **0.92 ± 0.26** | 1.02 ± 0.23 (GaussianDIR) | Post-hoc border-preserving mask fix on `NLST_0106` (original: 3.06 mm); $p_\text{Holm}=0.084$ vs GaussianDIR |
| LungCT (development, 3 patients) | Landmark / Keypoint TRE (mm) | 2.02 / **1.68** | **2.01** / 2.59 (convexAdam, auto mask) | Descriptive (tuned cohort); MIND-based keypoints |
| ThoraxCBCT CV (8 patients, 16 pairs, DeedsBCV keypoints) | Keypoint disagreement (mm) | **10.15 ± 2.01** | 10.26 ± 1.50 (retrained CorrMLP) | Equal ($p=0.64$); peak body folding 0.00004% (3/16 pairs) vs 0.79%; DeedsBCV surrogate, not manual landmarks |
| Multi-breath 4D-CT (3 patients, 15 cycles) | TempAcc (mm/phase²) | **0.59 ± 0.12** | 1.04 ± 0.18 (pairwise convexAdam) | Regularity metric (no landmarks); pairwise $H=3$ basis fit 0.80, $H=1$ fit 0.50 |

### Audited Scope & Limitations
- **Pleural gate:** Across two fixed-protocol Lung-DIR-QA tests (including added chest-wall image supervision), the pleural gate did not reduce near-pleural error and degraded extrapulmonary bone alignment. The deformation field is valid inside the lung parenchyma only.
- **Multi-stencil Jacobian audit:** Central-difference lung folding vanished in main seed-42 runs (`%NDV = 0%`), whereas an independent eight-corner one-sided multi-stencil audit (`scripts/fold_audit.py`, `results_official/fold_audit_30.json`) detected grid-scale lung folds in 30/30 Lung-DIR-QA fields (mean 0.152%, pleural band 0.369%) vs 0.007% (20/30) for convexAdam; over the whole FOV, BioSlide-4DGS folded an order of magnitude less (0.064% vs 1.667%).

## Reproduce Archived Tables, Figures, and Self-Tests

```sh
pip install -r requirements.txt
python scripts/smoke_test.py             # verifies Propositions 1 & 2 and physical losses on CPU
python scripts/fold_audit.py             # 7/7 synthetic self-tests for multi-stencil Jacobian audit
python scripts/build_cmpb_tables_v4.py   # regenerates all LaTeX tables in tables/
python scripts/build_cmpb_charts_v4.py   # regenerates charts in figures/
```

`scripts/rebuild_cmpb_figures_v5.py` contains the v5 publication figure generator (used for the CMPB submission figures and graphical abstract).

## Run Registration CLI

```sh
# Intra-modal CT registration (automatic moving-image lung mask)
python bioslide_register.py --fixed exp.nii.gz --moving insp.nii.gz --out disp.nii.gz --warped warped.nii.gz

# Planning CT (moving) to daily CBCT (fixed) using included pretrained prior weights (weights/cbct_prior/)
python bioslide_register.py --fixed cbct.nii.gz --moving planning_ct.nii.gz --out disp.nii.gz --mode cbct
```

Both input volumes must share the same voxel grid. A CUDA GPU is required (~5 GB VRAM in CT memory-saving mode; ~9 GB in CBCT mode). Output displacements are in millimeters along the fixed-image array axes (`x_moving = x_fixed + u`). CBCT weights in `weights/cbct_prior/` are verified automatically against `SHA256SUMS` at load time. Always check the reported moving/fixed lung volume ratio on CT (the CLI warns outside 0.6–2.0).

## Repository Layout

```text
bioslide_register.py   CLI and Python register() entry point
weights/cbct_prior/    Pretrained dual-scale CBCT prior weights (4 state dicts + SHA256SUMS)
src/                   Core Gaussian/periodic deformation field, physics losses, solvers, metrics
experiments/           Server training and benchmark evaluation scripts
results/               Merged per-case benchmark summaries
results_official/      Archived per-run logs, ablations, seeds, and 30-case multi-stencil fold audit
scripts/               Offline self-tests, multi-stencil audit, table and figure generators
```

## Obtain Public Datasets

- LungCT, NLST, and ThoraxCBCT: https://learn2reg.grand-challenge.org/
- Lung-DIR-QA: https://doi.org/10.5281/zenodo.8200423
- Lung250M-4B: https://github.com/multimodallearning/Lung250M-4B
- Multi-breath 4D-CT: https://doi.org/10.5281/zenodo.10105598

## License

Code and scripts are released under the MIT License (`LICENSE`); upstream datasets and third-party baseline methods retain their original licenses.
