# Predicting Five-Category Self-Rated Health with Machine Learning Using BRFSS 2024

Code and aggregate results for the MSc thesis *Predicting Five-Category Self-Rated Health with Machine Learning Using BRFSS 2024* (MSc Data Science & Society, Tilburg University).

The thesis predicts the original five categories of self-rated health (`GENHLTH`: Excellent, Very good, Good, Fair, Poor) from 20 predictors in the 2024 Behavioral Risk Factor Surveillance System (BRFSS; N = 456,360). It compares Multinomial Logistic Regression, Random Forest, LightGBM (unweighted and class-balanced), and Ordered Forest, and examines class-specific performance, ordinal error structure, subgroup performance, and SHAP predictor importance.

## Repository structure

```text
├── pipeline/                     Analysis code (start here)
│   ├── thesis_pipeline.py        Complete Python pipeline, organized by thesis Sections 3.2–3.11
│   ├── ordered_forest.R          Ordered Forest (R package orf), called by thesis_pipeline.py
│   ├── make_figure_1_workflow.py Figure 1 (methodological workflow)
│   ├── requirements.txt          Python package versions
│   ├── outputs/tables/           All thesis tables (Tables 1–7, Appendix Tables A1–D3), SHAP importances, bootstrap
│   ├── outputs/figures/          Figures 1–6 (PNG and PDF)
│   ├── README.md                 Pipeline stages, run order, and runtimes
│   ├── VERIFICATION.md           Check that the pipeline reproduces the reported values
│   └── KNOWN_ISSUES.md           Known limitations of the code
├── config/                       Selected LightGBM hyperparameters (Appendix B, Table B2)
├── results/                      Stored aggregate results used for Figure 2 and verification
└── data/                         Place the BRFSS data here (not included)
```

## Data

The raw BRFSS 2024 data are **not** included. They are publicly available from the CDC (2024 BRFSS Survey Data and Documentation): <https://www.cdc.gov/brfss/annual_data/annual_2024.html>.

Download the SAS Transport file and the codebook and place them as:

```text
data/LLCP2024.XPT
data/codebook/USCODE24_LLCP_082125.HTML
```

The thesis used the file with SHA-256 `7d53cf088f858e02bcc029a51cf0408cc68f40a0ebeb02a3c0f73058aab36b1c` (457,670 respondents, 301 variables). The pipeline checks this before running.

Respondent-level derived data and predictions are written to `pipeline/cache/`, which is excluded from this repository.

## Running the analysis

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r pipeline/requirements.txt
python pipeline/thesis_pipeline.py --stage data
```

Then run the stages in this order: `cv`, `tuning`, `final`, `shap`, `ordinal`, `robustness`, `posthoc`, `figures`, `verify` (or `--stage all`). Ordered Forest additionally requires R 4.4.3 with `orf` 0.1.4 and `ranger` 0.18.0. The full analysis takes several hours; see `pipeline/README.md` for details.

## Main settings

- Stratified 80/20 train–test split (365,088 / 91,272), random seed 42
- Stratified five-fold cross-validation with fixed folds, within the training set only
- Primary metric: Macro F1; secondary: balanced accuracy, accuracy, QWK, MAE, RPS
- Primary model: tuned unweighted LightGBM; tuned class-balanced LightGBM as secondary comparator

## Analysis chronology

The ordinal extension (Ordered Logistic Regression and Ordered Forest), the paired bootstrap, and the subgroup analysis were added after the primary LightGBM test evaluation, as described in Sections 3.7–3.9 of the thesis. In the code, these parts are marked `[ADDED LATER]`.
