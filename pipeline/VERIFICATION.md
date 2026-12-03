# Verification

Comparison tolerance: absolute difference ≤ 0.000001. The column `freshly computed` distinguishes executed pipeline values from retained authoritative aggregates used because tuning and Ordered Forest fitting were deliberately skipped.

| item | authoritative | observed | difference | freshly computed (yes/no) | match at 6 decimals | source |
|---|---:|---:|---:|:---:|:---:|---|
| CV Multinomial Logistic Regression | Unweighted — macro_f1 | 0.331656538 | 0.331656538 | +0.000000000 | yes | yes | fresh five-fold mean |
| CV Multinomial Logistic Regression | Unweighted — balanced_accuracy | 0.327444914 | 0.327444914 | +0.000000000 | yes | yes | fresh five-fold mean |
| CV Multinomial Logistic Regression | Unweighted — accuracy | 0.437278145 | 0.437278145 | +0.000000000 | yes | yes | fresh five-fold mean |
| CV Multinomial Logistic Regression | Unweighted — quadratic_weighted_kappa | 0.463822589 | 0.463822589 | +0.000000000 | yes | yes | fresh five-fold mean |
| CV Multinomial Logistic Regression | Balanced — macro_f1 | 0.343411930 | 0.343411930 | +0.000000000 | yes | yes | fresh five-fold mean |
| CV Multinomial Logistic Regression | Balanced — balanced_accuracy | 0.421589394 | 0.421589394 | +0.000000000 | yes | yes | fresh five-fold mean |
| CV Multinomial Logistic Regression | Balanced — accuracy | 0.346442505 | 0.346442505 | +0.000000000 | yes | yes | fresh five-fold mean |
| CV Multinomial Logistic Regression | Balanced — quadratic_weighted_kappa | 0.490456557 | 0.490456557 | +0.000000000 | yes | yes | fresh five-fold mean |
| CV Random Forest | Unweighted — macro_f1 | 0.334510966 | 0.334513525 | +0.000002558 | yes | no | fresh five-fold mean |
| CV Random Forest | Unweighted — balanced_accuracy | 0.320641055 | 0.320643135 | +0.000002081 | yes | no | fresh five-fold mean |
| CV Random Forest | Unweighted — accuracy | 0.396559186 | 0.396559186 | -0.000000000 | yes | yes | fresh five-fold mean |
| CV Random Forest | Unweighted — quadratic_weighted_kappa | 0.418147991 | 0.418150180 | +0.000002189 | yes | no | fresh five-fold mean |
| CV Random Forest | Balanced — macro_f1 | 0.335898440 | 0.335898440 | +0.000000000 | yes | yes | fresh five-fold mean |
| CV Random Forest | Balanced — balanced_accuracy | 0.323925103 | 0.323925103 | +0.000000000 | yes | yes | fresh five-fold mean |
| CV Random Forest | Balanced — accuracy | 0.389623871 | 0.389623871 | +0.000000000 | yes | yes | fresh five-fold mean |
| CV Random Forest | Balanced — quadratic_weighted_kappa | 0.422854725 | 0.422854725 | +0.000000000 | yes | yes | fresh five-fold mean |
| CV LightGBM | Unweighted — macro_f1 | 0.358842711 | 0.358842711 | +0.000000000 | yes | yes | fresh five-fold mean |
| CV LightGBM | Unweighted — balanced_accuracy | 0.345195036 | 0.345195036 | +0.000000000 | yes | yes | fresh five-fold mean |
| CV LightGBM | Unweighted — accuracy | 0.443134268 | 0.443134268 | +0.000000000 | yes | yes | fresh five-fold mean |
| CV LightGBM | Unweighted — quadratic_weighted_kappa | 0.487595787 | 0.487595787 | +0.000000000 | yes | yes | fresh five-fold mean |
| CV LightGBM | Balanced — macro_f1 | 0.349283010 | 0.349283010 | +0.000000000 | yes | yes | fresh five-fold mean |
| CV LightGBM | Balanced — balanced_accuracy | 0.428479233 | 0.428479233 | +0.000000000 | yes | yes | fresh five-fold mean |
| CV LightGBM | Balanced — accuracy | 0.352939571 | 0.352939571 | +0.000000000 | yes | yes | fresh five-fold mean |
| CV LightGBM | Balanced — quadratic_weighted_kappa | 0.500629260 | 0.500629260 | +0.000000000 | yes | yes | fresh five-fold mean |
| CV Tuned unweighted LightGBM — macro_f1 | 0.363549657 | 0.363549657 | +0.000000000 | no | yes | retained authoritative aggregate; tuning skipped |
| CV Tuned balanced LightGBM — macro_f1 | 0.355732691 | 0.355732691 | +0.000000000 | no | yes | retained authoritative aggregate; tuning skipped |
| CV Ordered Logistic Regression — macro_f1 | 0.319221803 | 0.319221803 | +0.000000000 | no | yes | retained authoritative aggregate; ordinal fitting skipped |
| CV Ordered Forest — macro_f1 | 0.355216293 | 0.355216293 | +0.000000000 | no | yes | retained authoritative aggregate; ordinal fitting skipped |
| Final test Multinomial Logistic Regression — macro_f1 | 0.329968974 | 0.329968974 | +0.000000000 | yes | yes | fresh Python final evaluation |
| Final test Multinomial Logistic Regression — balanced_accuracy | 0.326132311 | 0.326132311 | +0.000000000 | yes | yes | fresh Python final evaluation |
| Final test Multinomial Logistic Regression — accuracy | 0.436793321 | 0.436793321 | +0.000000000 | yes | yes | fresh Python final evaluation |
| Final test Multinomial Logistic Regression — quadratic_weighted_kappa | 0.461397272 | 0.461397272 | +0.000000000 | yes | yes | fresh Python final evaluation |
| Final test Multinomial Logistic Regression — mean_absolute_class_error | 0.665658691 | 0.665658691 | +0.000000000 | yes | yes | fresh Python final evaluation |
| Final test Multinomial Logistic Regression — ranked_probability_score | 0.115520789 | 0.115520789 | +0.000000000 | yes | yes | fresh Python final evaluation |
| Final test Random Forest — macro_f1 | 0.334083782 | 0.334076494 | -0.000007289 | yes | no | fresh Python final evaluation |
| Final test Random Forest — balanced_accuracy | 0.320770906 | 0.320764047 | -0.000006859 | yes | no | fresh Python final evaluation |
| Final test Random Forest — accuracy | 0.397569901 | 0.397558945 | -0.000010956 | yes | no | fresh Python final evaluation |
| Final test Random Forest — quadratic_weighted_kappa | 0.417652911 | 0.417654875 | +0.000001964 | yes | no | fresh Python final evaluation |
| Final test Random Forest — mean_absolute_class_error | 0.752980103 | 0.752991060 | +0.000010956 | yes | no | fresh Python final evaluation |
| Final test Random Forest — ranked_probability_score | 0.124476721 | 0.124476721 | +0.000000000 | yes | yes | fresh Python final evaluation |
| Final test LightGBM — macro_f1 | 0.361296305 | 0.361296305 | +0.000000000 | yes | yes | fresh Python final evaluation |
| Final test LightGBM — balanced_accuracy | 0.347528130 | 0.347528130 | +0.000000000 | yes | yes | fresh Python final evaluation |
| Final test LightGBM — accuracy | 0.444112104 | 0.444112104 | +0.000000000 | yes | yes | fresh Python final evaluation |
| Final test LightGBM — quadratic_weighted_kappa | 0.488229207 | 0.488229207 | +0.000000000 | yes | yes | fresh Python final evaluation |
| Final test LightGBM — mean_absolute_class_error | 0.659304058 | 0.659304058 | +0.000000000 | yes | yes | fresh Python final evaluation |
| Final test LightGBM — ranked_probability_score | 0.112972754 | 0.112972754 | +0.000000000 | yes | yes | fresh Python final evaluation |
| Final test Ordered Forest — macro_f1 | 0.353387268 | 0.353387268 | +0.000000000 | no | yes | stored official ORF prediction aggregate; no ORF fit |
| Final test Ordered Forest — balanced_accuracy | 0.340169034 | 0.340169034 | +0.000000000 | no | yes | stored official ORF prediction aggregate; no ORF fit |
| Final test Ordered Forest — accuracy | 0.430000438 | 0.430000438 | +0.000000000 | no | yes | stored official ORF prediction aggregate; no ORF fit |
| Final test Ordered Forest — quadratic_weighted_kappa | 0.464920384 | 0.464920384 | +0.000000000 | no | yes | stored official ORF prediction aggregate; no ORF fit |
| Final test Ordered Forest — mean_absolute_class_error | 0.687582172 | 0.687582172 | +0.000000000 | no | yes | stored official ORF prediction aggregate; no ORF fit |
| Final test Ordered Forest — ranked_probability_score | 0.115048570 | 0.115048570 | +0.000000000 | no | yes | stored official ORF prediction aggregate; no ORF fit |
| Global SHAP — _AGEG5YR | 0.098368432 | 0.098368415 | -0.000000017 | yes | yes | fresh all-test SHAP Method A aggregation |
| Global SHAP — SEXVAR | 0.053909821 | 0.053909796 | -0.000000025 | yes | yes | fresh all-test SHAP Method A aggregation |
| Global SHAP — _IMPRACE | 0.077109043 | 0.077108890 | -0.000000153 | yes | yes | fresh all-test SHAP Method A aggregation |
| Global SHAP — MARITAL | 0.041258884 | 0.041258857 | -0.000000027 | yes | yes | fresh all-test SHAP Method A aggregation |
| Global SHAP — EDUCA | 0.121029992 | 0.121029514 | -0.000000478 | yes | yes | fresh all-test SHAP Method A aggregation |
| Global SHAP — INCOME3 | 0.187099981 | 0.187099551 | -0.000000430 | yes | yes | fresh all-test SHAP Method A aggregation |
| Global SHAP — EMPLOY1 | 0.222366674 | 0.222367851 | +0.000001176 | yes | no | fresh all-test SHAP Method A aggregation |
| Global SHAP — _RFSMOK3 | 0.037403162 | 0.037403143 | -0.000000019 | yes | yes | fresh all-test SHAP Method A aggregation |
| Global SHAP — _RFDRHV9 | 0.009361145 | 0.009361155 | +0.000000010 | yes | yes | fresh all-test SHAP Method A aggregation |
| Global SHAP — EXERANY2 | 0.203882083 | 0.203882797 | +0.000000715 | yes | yes | fresh all-test SHAP Method A aggregation |
| Global SHAP — _BMI5CAT | 0.184508145 | 0.184507830 | -0.000000315 | yes | yes | fresh all-test SHAP Method A aggregation |
| Global SHAP — DIABETE4 | 0.185673111 | 0.185673706 | +0.000000595 | yes | yes | fresh all-test SHAP Method A aggregation |
| Global SHAP — CVDINFR4 | 0.056785098 | 0.056785025 | -0.000000073 | yes | yes | fresh all-test SHAP Method A aggregation |
| Global SHAP — CVDSTRK3 | 0.036436126 | 0.036436153 | +0.000000027 | yes | yes | fresh all-test SHAP Method A aggregation |
| Global SHAP — CHCOCNC1 | 0.090757302 | 0.090757665 | +0.000000363 | yes | yes | fresh all-test SHAP Method A aggregation |
| Global SHAP — MENTHLTH | 0.276275737 | 0.276277584 | +0.000001847 | yes | no | fresh all-test SHAP Method A aggregation |
| Global SHAP — ADDEPEV3 | 0.085697857 | 0.085698041 | +0.000000184 | yes | yes | fresh all-test SHAP Method A aggregation |
| Global SHAP — _HLTHPL2 | 0.018825633 | 0.018825621 | -0.000000013 | yes | yes | fresh all-test SHAP Method A aggregation |
| Global SHAP — PERSDOC3 | 0.144701177 | 0.144701326 | +0.000000149 | yes | yes | fresh all-test SHAP Method A aggregation |
| Global SHAP — CHECKUP1 | 0.028292216 | 0.028292274 | +0.000000058 | yes | yes | fresh all-test SHAP Method A aggregation |
| Posthoc bootstrap_confidence_intervals.csv: model=LightGBM — test_n | 91272.000000000 | 91272.000000000 | +0.000000000 | yes | yes | fresh paired 1,000-resample bootstrap |
| Posthoc bootstrap_confidence_intervals.csv: model=LightGBM — macro_f1 | 0.361296305 | 0.361296305 | +0.000000000 | yes | yes | fresh paired 1,000-resample bootstrap |
| Posthoc bootstrap_confidence_intervals.csv: model=LightGBM — macro_f1_ci_lower | 0.357025138 | 0.357025138 | +0.000000000 | yes | yes | fresh paired 1,000-resample bootstrap |
| Posthoc bootstrap_confidence_intervals.csv: model=LightGBM — macro_f1_ci_upper | 0.365294262 | 0.365294262 | +0.000000000 | yes | yes | fresh paired 1,000-resample bootstrap |
| Posthoc bootstrap_confidence_intervals.csv: model=LightGBM — qwk | 0.488229207 | 0.488229207 | +0.000000000 | yes | yes | fresh paired 1,000-resample bootstrap |
| Posthoc bootstrap_confidence_intervals.csv: model=LightGBM — qwk_ci_lower | 0.483466279 | 0.483466279 | +0.000000000 | yes | yes | fresh paired 1,000-resample bootstrap |
| Posthoc bootstrap_confidence_intervals.csv: model=LightGBM — qwk_ci_upper | 0.492950740 | 0.492950740 | +0.000000000 | yes | yes | fresh paired 1,000-resample bootstrap |
| Posthoc bootstrap_confidence_intervals.csv: model=LightGBM — bootstrap_resamples | 1000.000000000 | 1000.000000000 | +0.000000000 | yes | yes | fresh paired 1,000-resample bootstrap |
| Posthoc bootstrap_confidence_intervals.csv: model=LightGBM — bootstrap_seed | 42.000000000 | 42.000000000 | +0.000000000 | yes | yes | fresh paired 1,000-resample bootstrap |
| Posthoc bootstrap_confidence_intervals.csv: model=Ordered Forest — test_n | 91272.000000000 | 91272.000000000 | +0.000000000 | yes | yes | fresh paired 1,000-resample bootstrap |
| Posthoc bootstrap_confidence_intervals.csv: model=Ordered Forest — macro_f1 | 0.353387268 | 0.353387268 | +0.000000000 | yes | yes | fresh paired 1,000-resample bootstrap |
| Posthoc bootstrap_confidence_intervals.csv: model=Ordered Forest — macro_f1_ci_lower | 0.349210241 | 0.349210241 | +0.000000000 | yes | yes | fresh paired 1,000-resample bootstrap |
| Posthoc bootstrap_confidence_intervals.csv: model=Ordered Forest — macro_f1_ci_upper | 0.357328454 | 0.357328454 | +0.000000000 | yes | yes | fresh paired 1,000-resample bootstrap |
| Posthoc bootstrap_confidence_intervals.csv: model=Ordered Forest — qwk | 0.464920384 | 0.464920384 | +0.000000000 | yes | yes | fresh paired 1,000-resample bootstrap |
| Posthoc bootstrap_confidence_intervals.csv: model=Ordered Forest — qwk_ci_lower | 0.459996209 | 0.459996209 | +0.000000000 | yes | yes | fresh paired 1,000-resample bootstrap |
| Posthoc bootstrap_confidence_intervals.csv: model=Ordered Forest — qwk_ci_upper | 0.470082242 | 0.470082242 | +0.000000000 | yes | yes | fresh paired 1,000-resample bootstrap |
| Posthoc bootstrap_confidence_intervals.csv: model=Ordered Forest — bootstrap_resamples | 1000.000000000 | 1000.000000000 | +0.000000000 | yes | yes | fresh paired 1,000-resample bootstrap |
| Posthoc bootstrap_confidence_intervals.csv: model=Ordered Forest — bootstrap_seed | 42.000000000 | 42.000000000 | +0.000000000 | yes | yes | fresh paired 1,000-resample bootstrap |
| Posthoc bootstrap_differences.csv: comparison=LightGBM − Ordered Forest, metric=macro_f1 — point_difference | 0.007909037 | 0.007909037 | +0.000000000 | yes | yes | fresh paired 1,000-resample bootstrap |
| Posthoc bootstrap_differences.csv: comparison=LightGBM − Ordered Forest, metric=macro_f1 — ci_lower | 0.004444323 | 0.004444323 | +0.000000000 | yes | yes | fresh paired 1,000-resample bootstrap |
| Posthoc bootstrap_differences.csv: comparison=LightGBM − Ordered Forest, metric=macro_f1 — ci_upper | 0.011315387 | 0.011315387 | +0.000000000 | yes | yes | fresh paired 1,000-resample bootstrap |
| Posthoc bootstrap_differences.csv: comparison=LightGBM − Ordered Forest, metric=macro_f1 — bootstrap_resamples | 1000.000000000 | 1000.000000000 | +0.000000000 | yes | yes | fresh paired 1,000-resample bootstrap |
| Posthoc bootstrap_differences.csv: comparison=LightGBM − Ordered Forest, metric=macro_f1 — bootstrap_seed | 42.000000000 | 42.000000000 | +0.000000000 | yes | yes | fresh paired 1,000-resample bootstrap |
| Posthoc bootstrap_differences.csv: comparison=LightGBM − Ordered Forest, metric=qwk — point_difference | 0.023308823 | 0.023308823 | +0.000000000 | yes | yes | fresh paired 1,000-resample bootstrap |
| Posthoc bootstrap_differences.csv: comparison=LightGBM − Ordered Forest, metric=qwk — ci_lower | 0.019873304 | 0.019873304 | +0.000000000 | yes | yes | fresh paired 1,000-resample bootstrap |
| Posthoc bootstrap_differences.csv: comparison=LightGBM − Ordered Forest, metric=qwk — ci_upper | 0.026712822 | 0.026712822 | +0.000000000 | yes | yes | fresh paired 1,000-resample bootstrap |
| Posthoc bootstrap_differences.csv: comparison=LightGBM − Ordered Forest, metric=qwk — bootstrap_resamples | 1000.000000000 | 1000.000000000 | +0.000000000 | yes | yes | fresh paired 1,000-resample bootstrap |
| Posthoc bootstrap_differences.csv: comparison=LightGBM − Ordered Forest, metric=qwk — bootstrap_seed | 42.000000000 | 42.000000000 | +0.000000000 | yes | yes | fresh paired 1,000-resample bootstrap |

Six-decimal matches: **90**; mismatches: **10**.

## Differences exceeding 0.000001

The Random Forest differences are consistent with small platform/thread-level nondeterminism in parallel tree fitting despite the fixed seed. The small SHAP differences occur with identical LightGBM test metrics and are consistent with floating-point accumulation/order in the SHAP/LightGBM stack; they do not alter rounded thesis values or rankings.

- `CV Random Forest | Unweighted — macro_f1`: +0.000002558
- `CV Random Forest | Unweighted — balanced_accuracy`: +0.000002081
- `CV Random Forest | Unweighted — quadratic_weighted_kappa`: +0.000002189
- `Final test Random Forest — macro_f1`: -0.000007289
- `Final test Random Forest — balanced_accuracy`: -0.000006859
- `Final test Random Forest — accuracy`: -0.000010956
- `Final test Random Forest — quadratic_weighted_kappa`: +0.000001964
- `Final test Random Forest — mean_absolute_class_error`: +0.000010956
- `Global SHAP — EMPLOY1`: +0.000001176
- `Global SHAP — MENTHLTH`: +0.000001847

## Execution scope

Freshly run: data, baseline CV (MLR/RF/LightGBM; unweighted and balanced), Python final evaluation, SHAP, post-hoc bootstrap/subgroups, and figures. Not run: LightGBM tuning, Ordered Logistic Regression, every Ordered Forest fit, and robustness refits.

## Recorded runtimes

| stage | seconds | freshly computed |
|---|---:|:---:|
| data | 19.1 | yes |
| cv | 206.6 | yes |
| final | 59.9 | yes |
| shap | 162.1 | yes |
| posthoc | 71.6 | yes |
| figures | 2.3 | yes |
| verify | 0.0 | yes |

## Section 4.8 base-rate checks

- Income, <$35,000: Excellent 8.957952%; Poor 10.780883% (n = 19,145).
- Income, ≥$75,000: Excellent 18.680815%; Poor 1.666565% (n = 32,702).
- Age, 65+: Excellent 10.517766%; Poor 6.051924% (n = 33,857).
- Age, 18–44: Excellent 18.044546%; Poor 2.410244% (n = 27,881).

## Readability refactor check

Only comments and formatting were changed in `thesis_pipeline.py` and
`ordered_forest.R`; no model setting, seed, operation order, or output schema was
intentionally changed. Black 24.10.0 was applied to Python with line length 100.
Python compilation and R parsing both passed, and neither file contains executable
semicolon statement chaining.

The light stages were rerun after the refactor: data, baseline CV without Ordered
Forest, final Python models, SHAP, the fresh 1,000-resample post-hoc bootstrap, and
Figures 1–6. Outputs were compared with a snapshot taken immediately before the
refactor.

| Output class | Result |
|---|---|
| Reporting/output tables | 14 of 15 byte-identical |
| `cv_fold_metrics.csv` | Not identical; differences confined to unweighted Random Forest folds 2–4 |
| Other CSV values | Byte-identical; therefore also identical within `1e-9` |
| Figures 1–6 (PNG pixel arrays) | 6 of 6 pixel-identical |

The largest Random Forest CV difference was 0.001760338 percentage point for the
adjacent/distant error shares. Across Macro F1, balanced accuracy, accuracy, QWK,
and class MAE, the largest absolute difference was 0.000050181. The final-test
Random Forest Macro F1 differed from the immediately preceding run by
0.000000170. MLR, both LightGBM conditions, SHAP outputs, bootstrap outputs,
subgroup outputs, and all figures reproduced exactly.

These small Random Forest differences are consistent with the previously observed
platform/thread-level nondeterminism of parallel `RandomForestClassifier` fitting
with `n_jobs=-1`. No code was altered to force agreement, because doing so would
change the stored model specification or execution behavior. The differences do
not affect any rounded thesis value or conclusion. Accordingly, the refactor check
passes for code-path and presentation invariance, but strict `1e-9` numerical
identity cannot honestly be claimed for the parallel unweighted Random Forest.
