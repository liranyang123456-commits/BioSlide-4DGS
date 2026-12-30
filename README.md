# BioSlide-4DGS

Research code and reproducibility inputs for thoracic respiratory image registration. This is not clinical software. No raw scans, masks, landmarks, displacement fields, manuscript files, or internal reports are distributed here. Metric JSON files contain scalar benchmark results keyed by study identifiers; they are not patient images or landmark coordinates.

## Reproduce the archived metrics

```sh
pip install -r requirements.txt
python scripts/smoke_test.py
python scripts/fold_audit.py
python scripts/build_cmpb_tables_v4.py
python scripts/build_cmpb_charts_v4.py
```

The table generator writes to `tables/`; the plotting script writes to `figures/`. `results_official/fold_audit_30.json` contains the archived 30-case Lung-DIR-QA audit. Central differences and the independent multi-stencil operator answer different questions; a zero central-difference fold rate does not establish invertibility. The archived CBCT keypoints derive from a reference registration, not independent anatomical landmarks. The 4D-CT comparison measures temporal coherence and overlap, not anatomical trajectory accuracy. Corrected NLST results use a post hoc mask fix.

## Run registration

```sh
python bioslide_register.py --fixed exp.nii.gz --moving insp.nii.gz --out displacement.nii.gz
```

Use images on a common grid. For the CT mode, a CUDA GPU is required for end-to-end registration. The field maps fixed-image coordinates into the moving image and is expressed in millimetres along the fixed image array axes. For CBCT mode, provide locally available compatible checkpoints; checkpoints are not distributed in this snapshot. See `python bioslide_register.py --help` and the training and experiment code for details.

`experiments/` contains historical evaluation and training scripts. They need the public datasets, a manually configured workspace and, for some baselines, separate upstream installations. They are not one-command reproduction entry points.

## Obtain data from its original source

- LungCT, NLST and ThoraxCBCT: https://learn2reg.grand-challenge.org/
- Lung-DIR-QA: https://doi.org/10.5281/zenodo.8200423
- Lung250M-4B: https://github.com/multimodallearning/Lung250M-4B
- Multi-breath 4D-CT: https://doi.org/10.5281/zenodo.10105598

The code is licensed under MIT; upstream datasets and methods retain their original terms.
