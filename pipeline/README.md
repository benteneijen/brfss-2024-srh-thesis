# Analysis pipeline

This folder contains the complete analysis for *Predicting Five-Category Self-Rated Health with Machine Learning Using BRFSS 2024*, organized as stages that follow the thesis methodology. It uses the five-category `GENHLTH` outcome, 20 predictors, a fixed seed-42 split, five fixed cross-validation folds, and the model specifications, metrics, robustness analyses, and SHAP aggregation described in the thesis.

## Inputs

The raw CDC file is not redistributed. Place or retain:

- `data/LLCP2024.XPT` (repository root), the `RAW_XPT` path in `thesis_pipeline.py`.
- `data/codebook/USCODE24_LLCP_082125.HTML`, the official 2024 codebook (`CODEBOOK` path).

Expected XPT SHA-256:

```text
7d53cf088f858e02bcc029a51cf0408cc68f40a0ebeb02a3c0f73058aab36b1c
```

To use another location, change only the paths in the CONFIG block at the top of `thesis_pipeline.py`. The selected LightGBM hyperparameters are read from `config/`, and stored aggregate results used for Figure 2 and the `verify` stage from `results/`.

## Software

Python 3.13.5 was recorded for the SHAP execution. Create an isolated environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r pipeline/requirements.txt
```

Verified versions are pinned. PyArrow, lxml, Matplotlib, and statsmodels remain unpinned because their exact executed versions were not recorded; pinning them would invent evidence. Ordered Forest requires R 4.4.3, `orf` 0.1.4, and `ranger` 0.18.0. `Rscript` must be available on `PATH`.

## Stages and order

Run a single stage with:

```bash
python pipeline/thesis_pipeline.py --stage STAGE
```

Run order (this follows the original order of the analysis):

1. `data` — validate the XPT, construct the eligible respondent table, fixed 80/20 split, and frozen five folds.
2. `cv` — untuned unweighted/class-balanced MLR, Random Forest, and LightGBM comparisons.
3. `tuning` — training-only 50-candidate LightGBM search for unweighted and balanced variants.
4. `final` — original final evaluation of MLR, Random Forest, tuned unweighted LightGBM, and the balanced LightGBM comparator. It writes the Python model predictions and the train/test bridge for the later ordinal extension.
5. `shap` — primary tuned unweighted LightGBM on all 91,272 held-out respondents. Absolute transformed-feature SHAP contributions are summed within each original predictor for every respondent/class and then averaged. Values are on the raw multiclass-margin scale.
6. `ordinal` — **later ordinal extension**, first comparing Ordered Logistic Regression and official `orf` Ordered Forest on training-only frozen folds. Only after this training comparison does the stage fit/evaluate the fixed Ordered Forest once on the held-out test set and assemble the four-model final table. Historically this occurred after the LightGBM final evaluation and SHAP analysis.
7. `robustness` — survey-weighted evaluation (weights never enter fitting) and the separate complete-case split with fixed, untuned specifications.
8. `posthoc` — **added after the primary analysis**: paired 1,000-resample bootstrap for LightGBM and Ordered Forest only, plus fixed LightGBM subgroup evaluation.
9. `figures` — generate Figures 1–6 from code without model execution. Figure 1 is rendered by `make_figure_1_workflow.py`; Figures 2–6 are produced by one plotting function per figure in `thesis_pipeline.py` from cached predictions and compact stored/fresh tables. Graphviz and a `.dot` source are not used.
10. `verify` — compare freshly computed values where a requested stage has run and otherwise compare the retained authoritative aggregate result, marking that distinction explicitly.

`--stage all` follows that dependency chain. It is computationally expensive and has not been executed end-to-end from a clean copy.

## Outputs and cache

- Respondent-level intermediate data, folds, predictions for the four final models, R bridge CSVs, and SHAP/model intermediates: `pipeline/cache/`.
- Tables: `pipeline/outputs/tables/`.
- Figures (PNG 300 dpi and PDF): `pipeline/outputs/figures/`.

The cache is intentionally local and may contain respondent-level records; do not publish it. The post-hoc bootstrap remains restricted to LightGBM and Ordered Forest, matching the thesis addition.

## Expected runtime

Historical timings are hardware-specific:

| Stage | Practical expectation / recorded evidence |
|---|---|
| `data` | Minutes, dominated by XPT reading |
| `cv` | Potentially tens of minutes to hours |
| `tuning` | About 64 minutes historically (510 LightGBM fold fits) |
| `ordinal` | OLR plus official ORF; ORF folds took about 19–194 minutes each historically, including one unusually slow fold |
| `final` | Official ORF alone took about 27 minutes historically |
| `robustness` | Potentially tens of minutes plus an additional ORF fit |
| `shap` | About 139 seconds historically after model reconstruction |
| `posthoc` | Several minutes for 1,000 bootstrap resamples |
| `figures`, `verify` | Seconds |

## Figure numbering

1. Methodology workflow.
2. CV versus final-test model comparison.
3. Primary versus class-balanced LightGBM confusion matrices.
4. Ordinal error structure.
5. Global SHAP top 10.
6. Class-specific SHAP heatmap.

## Reproducibility scope

The `data`, baseline `cv`, Python-only `final`, `shap`, fresh 1,000-resample `posthoc`, and `figures` stages were run during the final validation. Tuning was deliberately not rerun, and no Ordered Forest was fitted; the selected LightGBM parameters and stored official Ordered Forest predictions were reused as specified. This is not a demonstrated clean-room, full-workflow, or cross-platform reproduction. See `VERIFICATION.md`, `stage_runtimes.csv`, and `KNOWN_ISSUES.md`.
