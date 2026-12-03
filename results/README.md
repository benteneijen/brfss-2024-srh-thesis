# Stored aggregate results

Aggregate results from the original analysis runs. They contain no respondent-level data.

- `reporting/`, `final_test/`: cross-validation and final-test summaries, used by `thesis_pipeline.py` for Figure 2 and the `verify` stage.
- `shap/`: global and class-specific SHAP importances, used as reference in the `verify` stage.
- `posthoc/`: bootstrap results of the original post-hoc run, used as reference in the `verify` stage.
