# Issues and limitations found during consolidation

No existing analytical file was changed and no issue below was silently corrected.

1. **Ordered Forest CV versus final `mtry` notation.** The authoritative training-CV R script used `mtry=NULL`; `orf` resolved this to eight for the historical 64-feature representation. The final and complete-case scripts explicitly used `mtry=8`. The consolidated R bridge preserves this distinction. The effective primary-analysis value is the same, but the calls are not textually identical.
2. **Historical Ordered Logistic Regression dependency version.** The analysis requires statsmodels, but its executed version was not recorded. `requirements.txt` therefore does not invent an exact pin.
3. **Other unverified Python utility versions.** Exact historical versions of PyArrow, lxml, and Matplotlib were not recorded. Exact binary reproduction can depend on platform and package versions.
4. **Development chronology.** LightGBM final-test evaluation and SHAP preceded the ordinal extension. The consolidated `final` stage can now produce all final models together for reproduction, but this must not be read as the historical development order; the README preserves the actual chronology.
5. **Reporting versus analytical reproduction.** The lightweight `figures` stage stages the already validated aggregate tables and rendered figures. It does not rerun models. Analytical-value reproduction requires the preceding heavy stages; exact historical Word formatting is outside this code pipeline.
6. **Complete clean-room execution not demonstrated.** The consolidated source passed syntax and lightweight aggregate checks, but the full `all` chain was not run because it includes hundreds of model fits, multiple official Ordered Forest fits, and full-test SHAP.
7. **Post-hoc scope.** Bootstrap inference is intentionally limited to LightGBM and Ordered Forest because those were the stored fixed predictions available when the post-hoc analysis was added. This is not extended to MLR or Random Forest.
8. **Cache privacy.** `pipeline/cache/` may contain respondent-level derived records and predictions. It must remain excluded from publication.
