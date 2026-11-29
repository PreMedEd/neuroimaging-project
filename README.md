# Psychedelic pharmacology & brain networks — research prototype v2

A local Streamlit refactor of the Miller Scholars project for LSD and psilocybin. No third-party data are bundled. Keep the original application as an archive.

## Setup (Windows PowerShell)
Extract this ZIP. Open a terminal inside `psychedelic_v2`, then run:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Create `data/` in the project folder or point the app's sidebar at the folder where the following existing files are stored (keep ZIPs compressed):

- `The polypharmacology of psychedelics reveals multi.zip`
- `hansen_receptors-main (2).zip`
- `trimmed_means.zip`, `metadata.csv`, `tsne.csv`
- `sch.mat`, `psilo.mat`, `5HTvecs_sch232.mat`

The app is intended to run locally. A hosted server would process data server-side. Do not upload restricted data to public hosting without permission. Cite Jain (Mendeley p54dxd7sf6/1), Allen Human Multiple Cortical Areas SMART-seq, Hansen (10.1038/s41593-022-01186-3 and original PET studies in Table S3), Singleton (10.1038/s41467-022-33578-1, Zenodo 6968138). Hansen is CC BY-NC-SA; verify all other source-specific reuse terms before redistribution.

## Scientific scope
- Raw measured assay curves for six overlapping targets, first named assay only, three replicate columns, numeric data only. Starred/non-numeric entries are omitted, not replaced. Excel row/column provenance is exported. Fitted affinity, efficacy, functional potency, and transduction parameters still need to be verified against Jain supplements; no invented parameters or cross-assay pooling.
- Descriptive cell cluster expression and t-SNE, not anatomical spatial mapping or biological activation prediction.
- Hansen 200x19 atlas shown separately; within-target z scores used for display only.
- Empirical paired BOLD FC per study; participant-level means, exploratory paired t-test and CI. No direct between-drug inference.
- LSD-only exploratory linear BOLD-scale network model with stationary covariance, uniform/single/dual receptor profiles. Singleton v1.0.3 `subj_energy.m` uses the Schaefer-232 receptor vector with the 232-region fMRI/network. The pilot assumes the 5-HT1A vector shares that file's ordering. No Hansen–Singleton joins. No psilocybin network model because its structural matrix dimensions differ.
- Fit common structural coupling on training placebo FC, then a single perturbation amplitude on training delta FC; score the held-out participant; zero and training-group-mean benchmarks. Equal-weight dual profile is hypothetical. This is not a neural mass or hemodynamic model, not an empirically validated clinical predictor, and not yet a test of drug-specific pharmacological weighting. No spatial nulls or external replication yet. Leave-one-out errors are descriptive, not independent-fold hypothesis tests.

## Next work
Audit Jain fitted tables and assay normalization; document missing/flagged values; map anatomical labels and verify region order; implement matched psilocybin model; independently constrain receptor coefficients/exposure, compare drug-specific pharmacology versus PET-only profiles, and run spatial nulls and sensitivity analyses. Preserve source licenses. Remove commercial claims from academic presentation.
