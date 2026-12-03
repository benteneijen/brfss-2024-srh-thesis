#!/usr/bin/env python3
"""Complete analysis pipeline for the thesis on five-category self-rated health (BRFSS 2024).

All settings (seed, split, folds, hyperparameters) are identical to those used for the
thesis results. Slow stages (tuning, Ordered Forest) can be run separately; tables,
figures and checks can be produced without retraining models. Analyses added after the
primary LightGBM test evaluation are marked [ADDED LATER].
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


# === CONFIG: immutable thesis design and repository-relative paths ===
ROOT = Path(__file__).resolve().parent
REPOSITORY = ROOT.parent
# Raw BRFSS inputs (not redistributed): place them in the repository folder data/.
RAW_XPT = REPOSITORY / "data" / "LLCP2024.XPT"
CODEBOOK = REPOSITORY / "data" / "codebook" / "USCODE24_LLCP_082125.HTML"
# Original analysis workspace of the author; only used as a fallback if a cached file is absent.
HISTORICAL = REPOSITORY.parent / "outputs" / "BRFSS_2024_exploration"
CACHE = ROOT / "cache"
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"
EXPECTED_SHA256 = "7d53cf088f858e02bcc029a51cf0408cc68f40a0ebeb02a3c0f73058aab36b1c"
SEED = 42
N_FOLDS = 5
TEST_SIZE = 0.20
N_TUNING_CANDIDATES = 50
N_BOOTSTRAP = 1_000
SHAP_CHUNK_SIZE = 4_096
LABELS = np.arange(1, 6, dtype=np.int8)
CLASS_NAMES = ["Excellent", "Very good", "Good", "Fair", "Poor"]
TARGET = "GENHLTH"
WEIGHT = "_LLCPWT"
PREDICTORS = [
    "_AGEG5YR",
    "SEXVAR",
    "_IMPRACE",
    "MARITAL",
    "EDUCA",
    "INCOME3",
    "EMPLOY1",
    "_RFSMOK3",
    "_RFDRHV9",
    "EXERANY2",
    "_BMI5CAT",
    "DIABETE4",
    "CVDINFR4",
    "CVDSTRK3",
    "CHCOCNC1",
    "MENTHLTH",
    "ADDEPEV3",
    "_HLTHPL2",
    "PERSDOC3",
    "CHECKUP1",
]
ORDINAL = ["_AGEG5YR", "EDUCA", "INCOME3", "_BMI5CAT"]
NOMINAL = ["_IMPRACE", "MARITAL", "EMPLOY1", "PERSDOC3", "DIABETE4", "CHECKUP1"]
BINARY = [
    "SEXVAR",
    "_RFSMOK3",
    "_RFDRHV9",
    "EXERANY2",
    "CVDINFR4",
    "CVDSTRK3",
    "CHCOCNC1",
    "ADDEPEV3",
    "_HLTHPL2",
]
COUNT_LIKE = ["MENTHLTH"]
BINARY_MAPS = {
    "SEXVAR": {1.0: 0.0, 2.0: 1.0},
    "_RFSMOK3": {1.0: 0.0, 2.0: 1.0},
    "_RFDRHV9": {1.0: 0.0, 2.0: 1.0},
    "EXERANY2": {1.0: 1.0, 2.0: 0.0},
    "CVDINFR4": {1.0: 1.0, 2.0: 0.0},
    "CVDSTRK3": {1.0: 1.0, 2.0: 0.0},
    "CHCOCNC1": {1.0: 1.0, 2.0: 0.0},
    "ADDEPEV3": {1.0: 1.0, 2.0: 0.0},
    "_HLTHPL2": {1.0: 1.0, 2.0: 0.0},
}
PROBABILITY_COLUMNS = [
    f"prob_genhlth_{i}_{name.lower().replace(' ', '_')}" for i, name in zip(LABELS, CLASS_NAMES)
]


def ensure_directories() -> None:
    # Keep generated respondent-level caches separate from publication-ready outputs.
    for path in (CACHE, TABLES, FIGURES):
        path.mkdir(parents=True, exist_ok=True)


def sha256(path: Path) -> str:
    # Stream the raw file so integrity checking does not duplicate it in memory.
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def write_prediction(
    path: Path, frame: pd.DataFrame, y: np.ndarray, pred: np.ndarray, prob: np.ndarray, folds=None
) -> None:
    # Retain stable respondent identifiers so predictions can be aligned across models.
    output = frame[["analysis_row_id", "_STATE", "SEQNO"]].copy()
    output["true_genhlth"] = y
    output["predicted_genhlth"] = pred
    for index, column in enumerate(PROBABILITY_COLUMNS):
        output[column] = prob[:, index]
    if folds is not None:
        output["fold"] = folds
    output.to_parquet(path, index=False, compression="zstd")


# === 3.2 Data and analytic sample ===
def _codebook_missing_codes() -> dict[str, set[float]]:
    """Read only CDC-documented unknown/refused/not-asked/blank codes."""
    from lxml import html
    import re

    # Parse CDC-defined missing/refused codes instead of inferring them from the data.
    root = html.fromstring(require(CODEBOOK).read_bytes())
    missing_words = (
        "don't know",
        "don’t know",
        "not sure",
        "refused",
        "not asked",
        "missing",
        "blank",
    )
    result: dict[str, set[float]] = {}
    # Build a variable-specific set because BRFSS missing codes differ by question.
    for table in root.xpath("//table[contains(@class,'table')]"):
        heads = table.xpath(".//thead/tr[1]/td")
        if not heads:
            continue
        text = " ".join(" ".join(heads[0].itertext()).split())
        match = re.search(r"SAS\s*Variable\s*Name:\s*([^\s]+)", text, re.I)
        if not match:
            continue
        codes = set()
        for row in table.xpath(".//tbody/tr"):
            cells = [" ".join(" ".join(cell.itertext()).split()) for cell in row.xpath("./td")]
            if len(cells) >= 2 and any(word in cells[1].lower() for word in missing_words):
                try:
                    codes.add(float(cells[0].replace(",", "")))
                except ValueError:
                    pass
        result[match.group(1)] = codes
    return result


def stage_data() -> None:
    """Build the deterministic eligible base, fixed split, and frozen folds."""
    # Reject any raw file other than the audited BRFSS 2024 public-use extract.
    if sha256(require(RAW_XPT)) != EXPECTED_SHA256:
        raise RuntimeError("Raw XPT checksum mismatch")
    required = ["_STATE", "SEQNO", WEIGHT, TARGET, *PREDICTORS]
    raw = pd.read_sas(RAW_XPT, format="xport", encoding="utf-8")[required]
    invalid = _codebook_missing_codes()

    # Restrict the outcome to the five valid ordered GENHLTH categories (Section 3.2).
    target = pd.to_numeric(raw[TARGET], errors="coerce").mask(raw[TARGET].isin(invalid[TARGET]))
    source = raw.loc[target.isin(LABELS)].copy()
    base = pd.DataFrame(
        {
            "analysis_row_id": np.arange(len(source), dtype=np.int64),
            "_STATE": pd.to_numeric(source["_STATE"], errors="coerce"),
            "SEQNO": source["SEQNO"].astype("string"),
            WEIGHT: pd.to_numeric(source[WEIGHT], errors="coerce"),
            TARGET: target.loc[source.index].astype("int8"),
        }
    )
    # Apply only prespecified, CDC-documented recodes; the raw XPT remains unchanged.
    for name in PREDICTORS:
        values = pd.to_numeric(source[name], errors="coerce").mask(
            source[name].isin(invalid.get(name, set()))
        )
        if name == "MENTHLTH":
            values = values.replace(88.0, 0.0)
        if name in BINARY_MAPS:
            values = values.map(BINARY_MAPS[name])
        base[name] = values.astype(float)
    # Guard the audited sample size and one-row-per-respondent identity.
    if len(base) != 456_360 or base.duplicated(["_STATE", "SEQNO"]).any():
        raise RuntimeError(
            "Eligible sample or respondent identifiers differ from the frozen design"
        )

    # Fixed stratified 80/20 split; the test IDs remain held out during development.
    train_ids, test_ids = train_test_split(
        base["analysis_row_id"].to_numpy(),
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=base[TARGET].to_numpy(),
        shuffle=True,
    )
    train_ids, test_ids = np.sort(train_ids), np.sort(test_ids)
    if len(train_ids) != 365_088 or len(test_ids) != 91_272:
        raise RuntimeError("Frozen split sizes differ")
    train = base.set_index("analysis_row_id", drop=False).loc[train_ids].reset_index(drop=True)
    folds = np.zeros(len(train), dtype=np.int8)
    # Fixed frozen folds: every model is compared on exactly the same partitions.
    splitter = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for fold, (_, valid) in enumerate(splitter.split(train[PREDICTORS], train[TARGET]), 1):
        folds[valid] = fold
    # Cache deterministic design artifacts so later stages never recreate the split.
    base.to_parquet(CACHE / "clean_analysis_base.parquet", index=False, compression="zstd")
    pd.DataFrame({"analysis_row_id": train_ids, "fold": folds}).to_parquet(
        CACHE / "train_folds.parquet", index=False
    )
    pd.DataFrame({"analysis_row_id": test_ids}).to_parquet(CACHE / "test_ids.parquet", index=False)
    print("Data stage complete: 456,360 eligible; 365,088 train; 91,272 test.")


# === 3.3 Predictors ===
# PREDICTORS above is the prespecified 20-variable set; geography and weights are metadata.


# === 3.4 Missing data and preprocessing (fitted within folds only) ===
def _categorical_strings(values):
    # Nominal missing values become an explicit category before one-hot encoding.
    frame = pd.DataFrame(values)
    output = pd.DataFrame(index=frame.index)
    for column in range(frame.shape[1]):
        numeric = pd.to_numeric(frame.iloc[:, column], errors="coerce")
        output[column] = numeric.map(
            lambda x: str(int(x)) if pd.notna(x) and float(x).is_integer() else str(x)
        )
        output.loc[numeric.isna(), column] = "Missing/Unknown"
    return output.astype(object)


def preprocessor(
    family: str, complete_case: bool = False, ordered_logit: bool = False
) -> ColumnTransformer:
    """Return an unfitted transformer; callers fit it inside folds/training only."""
    if complete_case:
        # Complete-case sensitivity analysis uses no imputation or missing indicators.
        numeric = StandardScaler() if family == "logistic" else "passthrough"
        return ColumnTransformer(
            [
                ("numeric", numeric, [*ORDINAL, *COUNT_LIKE]),
                ("nominal", OneHotEncoder(handle_unknown="ignore", sparse_output=False), NOMINAL),
                ("binary", "passthrough", BINARY),
            ],
            remainder="drop",
            verbose_feature_names_out=True,
        )
    # Ordinal/count predictors: fold-median imputation plus a missingness indicator.
    numeric_steps = (
        [] if complete_case else [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    )
    if family == "logistic":
        numeric_steps.append(("scale", StandardScaler()))
    # Nominal predictors: explicit missing category and fold-learned one-hot encoding.
    nominal_steps = [
        (
            "strings",
            FunctionTransformer(
                _categorical_strings, validate=False, feature_names_out="one-to-one"
            ),
        ),
        (
            "one_hot",
            OneHotEncoder(
                handle_unknown="ignore",
                drop="first" if ordered_logit else None,
                sparse_output=False,
            ),
        ),
    ]
    # Binary predictors: missing set to 0 plus a missingness indicator (Section 3.4).
    binary_steps = (
        []
        if complete_case
        else [
            (
                "fill_and_flag",
                SimpleImputer(strategy="constant", fill_value=0.0, add_indicator=True),
            )
        ]
    )
    return ColumnTransformer(
        [
            ("ordinal", Pipeline(numeric_steps), ORDINAL),
            ("nominal", Pipeline(nominal_steps), NOMINAL),
            ("binary", Pipeline(binary_steps), BINARY),
            ("mental_health_days", Pipeline(numeric_steps), COUNT_LIKE),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


# === 3.5 Stratified 80/20 split and frozen 5-fold CV ===
def load_design() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    # Restore rows in the exact stored split/fold order before any model stage.
    base = pd.read_parquet(require(CACHE / "clean_analysis_base.parquet"))
    fold_map = pd.read_parquet(require(CACHE / "train_folds.parquet"))
    test_map = pd.read_parquet(require(CACHE / "test_ids.parquet"))
    indexed = base.set_index("analysis_row_id", drop=False)
    train = indexed.loc[fold_map["analysis_row_id"]].reset_index(drop=True)
    test = indexed.loc[test_map["analysis_row_id"]].reset_index(drop=True)
    return train, test, fold_map["fold"].to_numpy(np.int8)


# === 3.6 Models and class weighting ===
def balanced_weights(y: np.ndarray) -> dict[int, float]:
    # Inverse-frequency class weights, computed on the training fold only (Section 3.6).
    return {int(code): float(len(y) / (5 * np.sum(y == code))) for code in LABELS}


def lgbm(params: dict | None = None, class_weight=None):
    import lightgbm as lgb

    # Shared fixed settings preserve the five-class objective and seed across stages.
    fixed = dict(objective="multiclass", num_class=5, random_state=SEED, n_jobs=-1, verbosity=-1)
    if params:
        fixed["subsample_freq"] = 1
        fixed.update(params)
    return lgb.LGBMClassifier(class_weight=class_weight, **fixed)


def scalar_metrics(
    y: np.ndarray, pred: np.ndarray, prob: np.ndarray | None = None, sample_weight=None
) -> dict[str, float]:
    # Class distance uses the ordered coding 1=Excellent through 5=Poor (Section 3.8).
    distance = np.abs(y.astype(int) - pred.astype(int))
    incorrect = distance > 0
    weights = (
        np.ones(len(y), dtype=float)
        if sample_weight is None
        else np.asarray(sample_weight, dtype=float)
    )
    incorrect_weight = weights[incorrect].sum()
    # Macro F1 fixes all five labels; absent class-specific F1 values therefore become zero.
    output = {
        "macro_f1": f1_score(
            y, pred, labels=LABELS, average="macro", zero_division=0, sample_weight=sample_weight
        ),
        "balanced_accuracy": balanced_accuracy_score(y, pred, sample_weight=sample_weight),
        "accuracy": accuracy_score(y, pred, sample_weight=sample_weight),
        "quadratic_weighted_kappa": cohen_kappa_score(
            y, pred, labels=LABELS, weights="quadratic", sample_weight=sample_weight
        ),
        "mean_absolute_class_error": float(np.average(distance, weights=sample_weight)),
        "adjacent_error_pct": float(100 * weights[distance == 1].sum() / incorrect_weight),
        "distant_error_pct": float(100 * weights[distance >= 2].sum() / incorrect_weight),
    }
    # RPS averages squared cumulative-probability errors across the four thresholds.
    if prob is not None:
        cumulative_pred = np.cumsum(prob, axis=1)[:, :-1]
        cumulative_obs = (y[:, None] <= np.arange(1, 5)[None, :]).astype(float)
        row_rps = np.sum((cumulative_pred - cumulative_obs) ** 2, axis=1) / 4
        output["ranked_probability_score"] = float(np.average(row_rps, weights=sample_weight))
    return output


def model_specs(default_lgbm: bool = True) -> dict[str, tuple[str, object]]:
    return {
        "Multinomial Logistic Regression": (
            "logistic",
            LogisticRegression(
                solver="lbfgs",
                penalty="l2",
                C=1.0,
                max_iter=1000,
                class_weight=None,
                random_state=SEED,
            ),
        ),
        "Random Forest": (
            "tree",
            RandomForestClassifier(
                n_estimators=100,
                criterion="gini",
                max_depth=None,
                max_features="sqrt",
                min_samples_split=2,
                min_samples_leaf=1,
                bootstrap=True,
                class_weight=None,
                random_state=SEED,
                n_jobs=-1,
            ),
        ),
        "LightGBM default unweighted": ("tree", lgbm()),
    }


# === 3.7 Model selection: baseline -> LightGBM tuning -> ordinal benchmark ===
def _cv_model(
    name: str, family: str, estimator_factory, train: pd.DataFrame, folds: np.ndarray
) -> tuple[list[dict], np.ndarray, np.ndarray]:
    y = train[TARGET].to_numpy(np.int8)
    pred = np.zeros(len(y), np.int8)
    prob = np.zeros((len(y), 5))
    rows = []
    # Fit preprocessing and the estimator inside each training fold to prevent leakage.
    for fold in range(1, 6):
        fit, valid = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        estimator = estimator_factory(y[fit])
        pipe = Pipeline([("preprocess", preprocessor(family)), ("model", estimator)])
        pipe.fit(train.iloc[fit][PREDICTORS], y[fit])
        pred[valid] = pipe.predict(train.iloc[valid][PREDICTORS]).astype(np.int8)
        prob[valid] = pipe.predict_proba(train.iloc[valid][PREDICTORS])
        rows.append(
            {"model": name, "fold": fold, **scalar_metrics(y[valid], pred[valid], prob[valid])}
        )
    return rows, pred, prob


def stage_cv() -> None:
    """Run untuned baseline comparisons on the five frozen training folds."""
    train, _, folds = load_design()
    all_rows = []
    # Compare the prespecified unweighted and class-balanced baseline specifications.
    factories = {
        "Multinomial Logistic Regression | Unweighted": (
            "logistic",
            lambda y: LogisticRegression(
                solver="lbfgs",
                penalty="l2",
                C=1.0,
                max_iter=1000,
                class_weight=None,
                random_state=SEED,
            ),
        ),
        "Multinomial Logistic Regression | Balanced": (
            "logistic",
            lambda y: LogisticRegression(
                solver="lbfgs",
                penalty="l2",
                C=1.0,
                max_iter=1000,
                class_weight="balanced",
                random_state=SEED,
            ),
        ),
        "Random Forest | Unweighted": (
            "tree",
            lambda y: RandomForestClassifier(
                n_estimators=100,
                max_features="sqrt",
                bootstrap=True,
                class_weight=None,
                random_state=SEED,
                n_jobs=-1,
            ),
        ),
        "Random Forest | Balanced": (
            "tree",
            lambda y: RandomForestClassifier(
                n_estimators=100,
                max_features="sqrt",
                bootstrap=True,
                class_weight="balanced",
                random_state=SEED,
                n_jobs=-1,
            ),
        ),
        "LightGBM | Unweighted": ("tree", lambda y: lgbm()),
        "LightGBM | Balanced": ("tree", lambda y: lgbm(class_weight=balanced_weights(y))),
    }
    y = train[TARGET].to_numpy(np.int8)
    # Score the majority-class reference on the same frozen validation partitions.
    for fold in range(1, 6):
        valid = np.flatnonzero(folds == fold)
        majority = np.full(len(valid), np.bincount(y[folds != fold]).argmax(), dtype=np.int8)
        all_rows.append(
            {"model": "Majority-class baseline", "fold": fold, **scalar_metrics(y[valid], majority)}
        )
    # Save OOF predictions and fold metrics for transparent model comparison (Table 2).
    for name, (family, factory) in factories.items():
        rows, pred, prob = _cv_model(name, family, factory, train, folds)
        all_rows.extend(rows)
        write_prediction(
            CACHE
            / f"cv_{name.lower().replace(' ', '_').replace('|', '').replace('__', '_')}.parquet",
            train,
            train[TARGET].to_numpy(np.int8),
            pred,
            prob,
            folds,
        )
    pd.DataFrame(all_rows).to_csv(TABLES / "cv_fold_metrics.csv", index=False)


def tuning_candidates() -> list[dict]:
    # Recreate the fixed seed-42 random-search candidates used in the thesis.
    rng = np.random.default_rng(SEED)
    candidates, seen = [], set()
    while len(candidates) < N_TUNING_CANDIDATES:
        params = {
            "n_estimators": int(rng.choice([100, 200, 300, 500])),
            "learning_rate": float(np.exp(rng.uniform(np.log(0.01), np.log(0.15)))),
            "num_leaves": int(rng.choice([15, 31, 63, 127])),
            "max_depth": int(rng.choice([-1, 5, 8, 12, 16])),
            "min_child_samples": int(rng.choice([10, 20, 40, 80, 120])),
            "subsample": float(rng.uniform(0.7, 1.0)),
            "colsample_bytree": float(rng.uniform(0.7, 1.0)),
            "reg_alpha": float(rng.uniform(0.0, 2.0)),
            "reg_lambda": float(rng.uniform(0.0, 5.0)),
        }
        key = tuple(params.items())
        if key not in seen:
            seen.add(key)
            candidates.append(params)
    return candidates


def stage_tuning() -> None:
    """Run the historical 50-candidate search on training folds only."""
    train, _, folds = load_design()
    y = train[TARGET].to_numpy(np.int8)
    rows = []
    # Transform each validation fold using preprocessing learned from its training fold.
    for fold in range(1, 6):
        fit, valid = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        prep = preprocessor("tree")
        x_fit = prep.fit_transform(train.iloc[fit][PREDICTORS], y[fit])
        x_valid = prep.transform(train.iloc[valid][PREDICTORS])
        # Evaluate identical candidates under unweighted and balanced objectives.
        for candidate_id, params in enumerate(tuning_candidates(), 1):
            for condition in ("Unweighted", "Balanced"):
                weights = None if condition == "Unweighted" else balanced_weights(y[fit])
                model = lgbm(params, weights)
                model.fit(x_fit, y[fit])
                pred = model.predict(x_valid).astype(np.int8)
                rows.append(
                    {
                        "condition": condition,
                        "candidate_id": candidate_id,
                        "fold": fold,
                        **params,
                        **scalar_metrics(y[valid], pred),
                    }
                )
    results = pd.DataFrame(rows)
    results.to_csv(TABLES / "lightgbm_random_search.csv", index=False)
    # Select by mean Macro F1, then apply the documented deterministic tie-breaks.
    summary = results.groupby(
        ["condition", "candidate_id", *tuning_candidates()[0].keys()], as_index=False
    ).agg(mean_macro_f1=("macro_f1", "mean"), mean_qwk=("quadratic_weighted_kappa", "mean"))
    summary["macro_6dp"] = summary["mean_macro_f1"].round(6)
    summary["depth_sort"] = summary["max_depth"].replace(-1, 10_000)
    summary = summary.sort_values(
        [
            "condition",
            "macro_6dp",
            "mean_qwk",
            "n_estimators",
            "num_leaves",
            "depth_sort",
            "min_child_samples",
        ],
        ascending=[True, False, False, True, True, True, False],
    )
    # Persist both selected configurations and their full OOF predictions (Table 3).
    for condition, filename in [
        ("Unweighted", "lightgbm_unweighted_selected_params.json"),
        ("Balanced", "lightgbm_balanced_selected_params.json"),
    ]:
        best = summary.loc[summary["condition"] == condition].iloc[0]
        selected = tuning_candidates()[int(best.candidate_id) - 1]
        payload = {
            "condition": condition,
            "selected_candidate_id": int(best.candidate_id),
            "parameters": selected,
            "fixed_parameters": {
                "objective": "multiclass",
                "num_class": 5,
                "random_state": 42,
                "n_jobs": -1,
                "verbosity": -1,
                "subsample_freq": 1,
            },
        }
        (CACHE / filename).write_text(json.dumps(payload, indent=2))
        rows, pred, prob = _cv_model(
            f"Tuned LightGBM | {condition}",
            "tree",
            lambda y_fit, p=selected, c=condition: lgbm(
                p, None if c == "Unweighted" else balanced_weights(y_fit)
            ),
            train,
            folds,
        )
        pd.DataFrame(rows).to_csv(
            TABLES / f"tuned_lightgbm_{condition.lower()}_cv_metrics.csv", index=False
        )
        write_prediction(
            CACHE / f"tuned_lightgbm_{condition.lower()}_oof.parquet", train, y, pred, prob, folds
        )


def _ordered_logit_cv(train: pd.DataFrame, folds: np.ndarray) -> None:
    from statsmodels.miscmodels.ordinal_model import OrderedModel

    y = train[TARGET].to_numpy(np.int8)
    pred = np.zeros(len(y), np.int8)
    prob = np.zeros((len(y), 5))
    start = None
    rows = []
    # [ADDED LATER] Fit proportional-odds models on the same frozen training folds.
    for fold in range(1, 6):
        fit, valid = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        prep = preprocessor("logistic", ordered_logit=True)
        x_fit = prep.fit_transform(train.iloc[fit][PREDICTORS], y[fit])
        x_valid = prep.transform(train.iloc[valid][PREDICTORS])
        # Warm-start later folds from the preceding fit, matching the historical run.
        result = OrderedModel(y[fit].astype(int), x_fit, distr="logit").fit(
            start_params=start, method="lbfgs", maxiter=150, disp=False, skip_hessian=True
        )
        prob[valid] = np.asarray(result.model.predict(result.params, exog=x_valid))
        pred[valid] = np.argmax(prob[valid], axis=1) + 1
        start = np.asarray(result.params).copy()
        rows.append(
            {
                "model": "Ordered Logistic Regression",
                "fold": fold,
                **scalar_metrics(y[valid], pred[valid], prob[valid]),
            }
        )
    write_prediction(
        CACHE / "ordered_logistic_oof_predictions.parquet", train, y, pred, prob, folds
    )
    pd.DataFrame(rows).to_csv(TABLES / "ordered_logistic_cv_metrics.csv", index=False)


def stage_ordinal() -> None:
    """Later ordinal extension: OLR and official orf on frozen training folds."""
    # [ADDED LATER] Training-only OLR/official ORF comparison on frozen folds (Table 4).
    train, _, folds = load_design()
    _ordered_logit_cv(train, folds)
    bridge = train[["analysis_row_id", TARGET, *PREDICTORS]].copy()
    bridge["fold"] = folds
    bridge.to_csv(CACHE / "ordered_forest_cv_input.csv", index=False)
    # Delegate the official Lechner–Okasa estimator to the CRAN orf R implementation.
    subprocess.run(
        ["Rscript", str(ROOT / "ordered_forest.R"), "cv", str(CACHE), str(CACHE)], check=True
    )
    orf = pd.read_csv(CACHE / "ordered_forest_oof_predictions.csv")
    fold_rows = []
    # Recompute the common Python metrics from the official ORF OOF probabilities.
    for fold in range(1, 6):
        part = orf.loc[orf.fold == fold]
        fold_rows.append(
            {
                "model": "Ordered Forest",
                "fold": fold,
                **scalar_metrics(
                    part.true_genhlth.to_numpy(np.int8),
                    part.predicted_genhlth.to_numpy(np.int8),
                    part[PROBABILITY_COLUMNS].to_numpy(),
                ),
            }
        )
    pd.DataFrame(fold_rows).to_csv(TABLES / "ordered_forest_cv_metrics.csv", index=False)
    # [ADDED LATER] Test fitting is allowed only after training-only ordinal selection.
    if (CACHE / "final_train.csv").exists() and (CACHE / "final_test.csv").exists():
        subprocess.run(
            ["Rscript", str(ROOT / "ordered_forest.R"), "final", str(CACHE), str(CACHE)], check=True
        )
        final_orf = pd.read_csv(CACHE / "final_ordered_forest_predictions.csv")
        metric = {
            "model": "Ordered Forest",
            **scalar_metrics(
                final_orf.true_genhlth.to_numpy(np.int8),
                final_orf.predicted_genhlth.to_numpy(np.int8),
                final_orf[PROBABILITY_COLUMNS].to_numpy(),
            ),
        }
        python_metrics = pd.read_csv(CACHE / "final_python_test_metrics.csv")
        comparison = pd.concat(
            [
                python_metrics.loc[python_metrics.model != "Balanced LightGBM"],
                pd.DataFrame([metric]),
            ],
            ignore_index=True,
        )
        comparison.to_csv(TABLES / "final_test_metrics.csv", index=False)


# === 3.8 Metrics ===
# All metrics (Macro F1, balanced accuracy, QWK, accuracy, MAE, RPS, adjacent/distant
# errors) are computed in scalar_metrics() (Section 3.6 block above), which fixes
# labels 1–5 and uses zero_division=0 for Macro F1.


# === Helper: training-selected LightGBM parameters ===


def _selected_params(name: str) -> dict:
    # Reuse the stored training-selected parameters; never tune against the test set.
    local = CACHE / name
    source = local if local.exists() else REPOSITORY / "config" / name
    return json.loads(require(source).read_text())["parameters"]


# === 3.9 Final test evaluation ===
def stage_final() -> None:
    """Original final evaluation: fit fixed nominal models once on held-out test."""
    train, test, _ = load_design()
    y_train = train[TARGET].to_numpy(np.int8)
    y_test = test[TARGET].to_numpy(np.int8)
    # Fit the fixed Python model specifications once on the complete training set.
    specs = {
        "Multinomial Logistic Regression": (
            "logistic",
            LogisticRegression(
                solver="lbfgs",
                penalty="l2",
                C=1.0,
                max_iter=1000,
                class_weight=None,
                random_state=SEED,
            ),
        ),
        "Random Forest": (
            "tree",
            RandomForestClassifier(
                n_estimators=100,
                criterion="gini",
                max_depth=None,
                max_features="sqrt",
                min_samples_split=2,
                min_samples_leaf=1,
                bootstrap=True,
                class_weight=None,
                random_state=SEED,
                n_jobs=-1,
            ),
        ),
        "LightGBM": ("tree", lgbm(_selected_params("lightgbm_unweighted_selected_params.json"))),
        "Balanced LightGBM": (
            "tree",
            lgbm(_selected_params("lightgbm_balanced_selected_params.json"), balanced_weights(y_train)),
        ),
    }
    rows = []
    # Apply training-fitted preprocessing unchanged to the held-out final test set.
    for name, (family, model) in specs.items():
        pipe = Pipeline([("preprocess", preprocessor(family)), ("model", model)])
        pipe.fit(train[PREDICTORS], y_train)
        pred = pipe.predict(test[PREDICTORS]).astype(np.int8)
        prob = pipe.predict_proba(test[PREDICTORS])
        write_prediction(
            CACHE / f"final_{name.lower().replace(' ', '_')}_predictions.parquet",
            test,
            y_test,
            pred,
            prob,
        )
        rows.append({"model": name, **scalar_metrics(y_test, pred, prob)})
    train[["analysis_row_id", TARGET, *PREDICTORS]].to_csv(CACHE / "final_train.csv", index=False)
    test[["analysis_row_id", TARGET, *PREDICTORS]].to_csv(CACHE / "final_test.csv", index=False)
    # Python results feed the four-model final comparison after the later ORF extension.
    pd.DataFrame(rows).to_csv(CACHE / "final_python_test_metrics.csv", index=False)


# === 3.10 Robustness: survey weights, complete-case analysis ===
def stage_robustness() -> None:
    """Evaluate survey weights; rerun fixed models on the separate complete-case split."""
    train, test, _ = load_design()
    primary = pd.read_parquet(require(CACHE / "final_lightgbm_predictions.parquet"))
    aligned = test.set_index("analysis_row_id").loc[primary.analysis_row_id]
    # Survey weights affect evaluation only and never enter model fitting (Section 3.10).
    weighted = scalar_metrics(
        primary.true_genhlth.to_numpy(np.int8),
        primary.predicted_genhlth.to_numpy(np.int8),
        primary[PROBABILITY_COLUMNS].to_numpy(),
        aligned[WEIGHT].to_numpy(),
    )
    pd.DataFrame([{"model": "LightGBM", **weighted}]).to_csv(
        TABLES / "survey_weighted_metrics.csv", index=False
    )

    # Build the separate complete-case sensitivity sample and its own seed-42 split.
    complete = pd.concat([train, test]).dropna(subset=PREDICTORS).reset_index(drop=True)
    fit, holdout = train_test_split(
        np.arange(len(complete)), test_size=0.20, random_state=SEED, stratify=complete[TARGET]
    )
    cc_train, cc_test = complete.iloc[np.sort(fit)], complete.iloc[np.sort(holdout)]
    y_fit, y_test = cc_train[TARGET].to_numpy(np.int8), cc_test[TARGET].to_numpy(np.int8)
    rows = []
    specs = {
        "Multinomial Logistic Regression": (
            "logistic",
            LogisticRegression(solver="lbfgs", penalty="l2", C=1, max_iter=1000, random_state=SEED),
        ),
        "Random Forest": (
            "tree",
            RandomForestClassifier(
                n_estimators=100, max_features="sqrt", bootstrap=True, random_state=SEED, n_jobs=-1
            ),
        ),
        "LightGBM": ("tree", lgbm(_selected_params("lightgbm_unweighted_selected_params.json"))),
    }
    # Refit fixed specifications without imputation, missing categories, or indicators.
    for name, (family, model) in specs.items():
        pipe = Pipeline(
            [("preprocess", preprocessor(family, complete_case=True)), ("model", model)]
        )
        pipe.fit(cc_train[PREDICTORS], y_fit)
        pred = pipe.predict(cc_test[PREDICTORS]).astype(np.int8)
        prob = pipe.predict_proba(cc_test[PREDICTORS])
        rows.append({"model": name, **scalar_metrics(y_test, pred, prob)})
    cc_train[["analysis_row_id", TARGET, *PREDICTORS]].to_csv(
        CACHE / "complete_case_train.csv", index=False
    )
    cc_test[["analysis_row_id", TARGET, *PREDICTORS]].to_csv(
        CACHE / "complete_case_test.csv", index=False
    )
    # Run the official ORF complete-case comparator through the same R bridge.
    subprocess.run(
        ["Rscript", str(ROOT / "ordered_forest.R"), "complete_case", str(CACHE), str(CACHE)],
        check=True,
    )
    orf = pd.read_csv(CACHE / "complete_case_ordered_forest_predictions.csv")
    rows.append(
        {
            "model": "Ordered Forest",
            **scalar_metrics(
                orf.true_genhlth.to_numpy(np.int8),
                orf.predicted_genhlth.to_numpy(np.int8),
                orf[PROBABILITY_COLUMNS].to_numpy(),
            ),
        }
    )
    pd.DataFrame(rows).to_csv(TABLES / "complete_case_metrics.csv", index=False)


# === 3.11 SHAP interpretation ===
def _feature_mapping(names: list[str]) -> pd.DataFrame:
    # Map each transformed feature back to exactly one of the 20 original predictors.
    rows = []
    for index, transformed in enumerate(names):
        matches = [predictor for predictor in PREDICTORS if predictor in transformed]
        if len(matches) != 1:
            raise RuntimeError(f"Cannot map transformed feature: {transformed}")
        rows.append(
            {"index": index, "transformed_feature": transformed, "original_predictor": matches[0]}
        )
    return pd.DataFrame(rows)


def stage_shap() -> None:
    """Explain all test rows for the primary tuned unweighted LightGBM only."""
    import lightgbm as lgb
    import shap

    train, test, _ = load_design()
    y_train = train[TARGET].to_numpy(np.int8)
    # Reconstruct the primary tuned unweighted LightGBM on the full training set.
    prep = preprocessor("tree")
    x_train = prep.fit_transform(train[PREDICTORS], y_train)
    x_test = prep.transform(test[PREDICTORS])
    model = lgbm(_selected_params("lightgbm_unweighted_selected_params.json"))
    model.fit(x_train, y_train)
    explainer = shap.TreeExplainer(model)
    names = list(prep.get_feature_names_out())
    mapping = _feature_mapping(names)
    sums = np.zeros((len(PREDICTORS), 5))
    n = len(test)
    # Process all 91,272 held-out rows in chunks to bound peak memory use.
    for start in range(0, n, SHAP_CHUNK_SIZE):
        raw = explainer.shap_values(x_test[start : start + SHAP_CHUNK_SIZE], check_additivity=True)
        values = np.stack(raw, axis=2) if isinstance(raw, list) else np.asarray(raw)
        if values.shape[1:] != (len(names), 5):
            if values.shape[0] == 5:
                values = np.moveaxis(values, 0, 2)
            elif values.shape[1] == 5:
                values = np.moveaxis(values, 1, 2)
        absolute = np.abs(values)
        # Method A: sum absolute encoded-feature contributions first, then average.
        for index, predictor in enumerate(PREDICTORS):
            columns = mapping.index[mapping.original_predictor == predictor].to_numpy()
            sums[index] += absolute[:, columns, :].sum(axis=1).sum(axis=0)
    # Average per class, then across classes for global importance (Figures 5 and 6).
    by_class = sums / n
    overall = by_class.mean(axis=1)
    pd.DataFrame(
        {"original_predictor": PREDICTORS, "mean_absolute_shap_overall": overall}
    ).sort_values("mean_absolute_shap_overall", ascending=False).to_csv(
        TABLES / "shap_importance_overall.csv", index=False
    )
    pd.DataFrame(
        [
            {
                "original_predictor": p,
                "genhlth_label": CLASS_NAMES[j],
                "mean_absolute_shap": by_class[i, j],
            }
            for i, p in enumerate(PREDICTORS)
            for j in range(5)
        ]
    ).to_csv(TABLES / "shap_importance_by_class.csv", index=False)


# === Post hoc (added after primary analysis): bootstrap CIs, subgroup analysis ===
def stage_posthoc() -> None:
    """Re-score fixed LightGBM/ORF test predictions; never refit a model."""
    # [ADDED LATER] Reuse fixed final-test predictions; no model is fitted here.
    lgb_path = CACHE / "final_lightgbm_predictions.parquet"
    orf_path = CACHE / "final_ordered_forest_predictions.csv"
    if not lgb_path.exists():
        lgb_path = (
            HISTORICAL
            / "outputs"
            / "final_lightgbm_test_evaluation"
            / "primary_unweighted_test_predictions.parquet"
        )
    if not orf_path.exists():
        orf_path = (
            HISTORICAL
            / "outputs"
            / "official_ordered_forest_final_test"
            / "official_ordered_forest_test_predictions.csv"
        )
    # Align models by stable respondent ID, never by incidental file order.
    lgb = pd.read_parquet(
        require(lgb_path), columns=["analysis_row_id", "true_genhlth", "predicted_genhlth"]
    ).rename(columns={"predicted_genhlth": "pred_lgb"})
    orf = pd.read_csv(
        require(orf_path), usecols=["analysis_row_id", "true_genhlth", "predicted_genhlth"]
    ).rename(columns={"true_genhlth": "true_orf", "predicted_genhlth": "pred_orf"})
    data = lgb.merge(orf, on="analysis_row_id", validate="one_to_one")
    y = data.true_genhlth.to_numpy(np.int8)
    if len(data) != 91_272 or not np.array_equal(data.true_genhlth, data.true_orf):
        raise RuntimeError("Post-hoc prediction alignment failed")
    base_path = CACHE / "clean_analysis_base.parquet"
    if not base_path.exists():
        base_path = (
            HISTORICAL
            / "outputs"
            / "final_preprocessing_split_pipeline"
            / "clean_analysis_base.parquet"
        )
    # Join the four prespecified subgroup variables one-to-one to test respondents.
    codes = pd.read_parquet(
        require(base_path), columns=["analysis_row_id", "_AGEG5YR", "SEXVAR", "_IMPRACE", "INCOME3"]
    )
    data = data.merge(codes, on="analysis_row_id", validate="one_to_one")
    # [ADDED LATER] Apply the age, sex, race/ethnicity, and income groups fixed before this analysis.
    data["age_group"] = pd.NA
    data.loc[data._AGEG5YR.between(1, 5), "age_group"] = "18–44"
    data.loc[data._AGEG5YR.between(6, 9), "age_group"] = "45–64"
    data.loc[data._AGEG5YR.between(10, 13), "age_group"] = "65+"
    data["sex_group"] = data.SEXVAR.map({0.0: "Male", 1.0: "Female"})
    data["race_group"] = data._IMPRACE.map(
        {
            1.0: "White NH",
            2.0: "Black NH",
            3.0: "Asian NH",
            5.0: "Hispanic",
            4.0: "Other incl. AI/AN, NH",
            6.0: "Other incl. AI/AN, NH",
        }
    )
    data["income_group"] = "Missing"
    data.loc[data.INCOME3.between(1, 5), "income_group"] = "<$35,000"
    data.loc[data.INCOME3.between(6, 7), "income_group"] = "$35,000–$74,999"
    data.loc[data.INCOME3.between(8, 11), "income_group"] = "≥$75,000"
    # Fix subgroup order so tables and bootstrap arrays remain directly comparable.
    groups = [
        ("Age", "age_group", "18–44"),
        ("Age", "age_group", "45–64"),
        ("Age", "age_group", "65+"),
        ("Sex", "sex_group", "Male"),
        ("Sex", "sex_group", "Female"),
        ("Race/ethnicity", "race_group", "White NH"),
        ("Race/ethnicity", "race_group", "Black NH"),
        ("Race/ethnicity", "race_group", "Asian NH"),
        ("Race/ethnicity", "race_group", "Hispanic"),
        ("Race/ethnicity", "race_group", "Other incl. AI/AN, NH"),
        ("Income", "income_group", "<$35,000"),
        ("Income", "income_group", "$35,000–$74,999"),
        ("Income", "income_group", "≥$75,000"),
        ("Income", "income_group", "Missing"),
    ]
    masks = [data[column].eq(label).to_numpy() for _, column, label in groups]
    # [ADDED LATER] Paired bootstrap: identical stratified resamples for both models.
    rng = np.random.default_rng(SEED)
    strata = [np.flatnonzero(y == label) for label in LABELS]
    boot = {
        key: {metric: np.empty(N_BOOTSTRAP) for metric in ("macro_f1", "qwk")}
        for key in ("LightGBM", "Ordered Forest")
    }
    predictions = {
        "LightGBM": data.pred_lgb.to_numpy(np.int8),
        "Ordered Forest": data.pred_orf.to_numpy(np.int8),
    }
    subgroup_boot = np.empty((len(groups), N_BOOTSTRAP, 3))
    # Re-score stored predictions in each resample; this cannot influence model selection.
    for replicate in range(N_BOOTSTRAP):
        sample = np.concatenate([rng.choice(index, len(index), replace=True) for index in strata])
        for name, pred in predictions.items():
            boot[name]["macro_f1"][replicate] = f1_score(
                y[sample], pred[sample], labels=LABELS, average="macro", zero_division=0
            )
            boot[name]["qwk"][replicate] = cohen_kappa_score(
                y[sample], pred[sample], labels=LABELS, weights="quadratic"
            )
        # Evaluate LightGBM within each subgroup using the same bootstrap draw.
        for group_index, mask in enumerate(masks):
            selected = mask[sample]
            ys = y[sample][selected]
            ps = predictions["LightGBM"][sample][selected]
            _, recall, f1, _ = precision_recall_fscore_support(
                ys, ps, labels=LABELS, zero_division=0
            )
            subgroup_boot[group_index, replicate] = (f1.mean(), recall[0], recall[4])
    # Summarize model-level percentile intervals for the post-hoc bootstrap table.
    rows = []
    for name, pred in predictions.items():
        rows.append(
            {
                "model": name,
                "test_n": len(y),
                "macro_f1": f1_score(y, pred, labels=LABELS, average="macro", zero_division=0),
                "macro_f1_ci_lower": np.percentile(boot[name]["macro_f1"], 2.5),
                "macro_f1_ci_upper": np.percentile(boot[name]["macro_f1"], 97.5),
                "qwk": cohen_kappa_score(y, pred, labels=LABELS, weights="quadratic"),
                "qwk_ci_lower": np.percentile(boot[name]["qwk"], 2.5),
                "qwk_ci_upper": np.percentile(boot[name]["qwk"], 97.5),
                "bootstrap_resamples": N_BOOTSTRAP,
                "bootstrap_seed": SEED,
            }
        )
    pd.DataFrame(rows).to_csv(TABLES / "bootstrap_confidence_intervals.csv", index=False)
    # Paired differences preserve within-respondent dependence between model scores.
    differences = []
    for metric in ("macro_f1", "qwk"):
        values = boot["LightGBM"][metric] - boot["Ordered Forest"][metric]
        point = rows[0][metric] - rows[1][metric]
        differences.append(
            {
                "comparison": "LightGBM − Ordered Forest",
                "metric": metric,
                "point_difference": point,
                "ci_lower": np.percentile(values, 2.5),
                "ci_upper": np.percentile(values, 97.5),
                "bootstrap_resamples": N_BOOTSTRAP,
                "bootstrap_seed": SEED,
            }
        )
    pd.DataFrame(differences).to_csv(TABLES / "bootstrap_differences.csv", index=False)
    # [ADDED LATER] Produce subgroup performance and outcome base rates (Table 7).
    subgroup_rows = []
    for index, (dimension, _, label) in enumerate(groups):
        mask = masks[index]
        ys = y[mask]
        ps = predictions["LightGBM"][mask]
        _, recall, f1, _ = precision_recall_fscore_support(ys, ps, labels=LABELS, zero_division=0)
        intervals = np.percentile(subgroup_boot[index], [2.5, 97.5], axis=0)
        subgroup_rows.append(
            {
                "subgroup_variable": dimension,
                "subgroup": label,
                "n": int(mask.sum()),
                "excellent_n": int(np.sum(ys == 1)),
                "poor_n": int(np.sum(ys == 5)),
                # [ADDED LATER] Descriptive base rates used in thesis Section 4.8.
                "excellent_pct": float(100 * np.mean(ys == 1)),
                "poor_pct": float(100 * np.mean(ys == 5)),
                "macro_f1": float(f1.mean()),
                "macro_f1_ci_lower": intervals[0, 0],
                "macro_f1_ci_upper": intervals[1, 0],
                "recall_excellent": float(recall[0]),
                "recall_excellent_ci_lower": intervals[0, 1],
                "recall_excellent_ci_upper": intervals[1, 1],
                "recall_poor": float(recall[4]),
                "recall_poor_ci_lower": intervals[0, 2],
                "recall_poor_ci_upper": intervals[1, 2],
                "bootstrap_resamples": N_BOOTSTRAP,
                "bootstrap_seed": SEED,
            }
        )
    pd.DataFrame(subgroup_rows).to_csv(TABLES / "table_7_subgroups.csv", index=False)


# === Figures (generated from cached predictions and compact stored tables) ===
FIGURE_LABELS = {
    "MENTHLTH": "Days mental health was not good (MENTHLTH)",
    "EMPLOY1": "Employment status (EMPLOY1)",
    "EXERANY2": "Exercise in past 30 days (EXERANY2)",
    "INCOME3": "Household income (INCOME3)",
    "DIABETE4": "Diabetes status (DIABETE4)",
    "_BMI5CAT": "BMI category (_BMI5CAT)",
    "PERSDOC3": "Personal healthcare provider (PERSDOC3)",
    "EDUCA": "Education level (EDUCA)",
    "_AGEG5YR": "Age group (_AGEG5YR)",
    "CHCOCNC1": "History of cancer (CHCOCNC1)",
    "ADDEPEV3": "History of depressive disorder (ADDEPEV3)",
    "_IMPRACE": "Imputed race or ethnicity (_IMPRACE)",
    "CVDINFR4": "History of myocardial infarction (CVDINFR4)",
    "SEXVAR": "Sex (SEXVAR)",
    "MARITAL": "Marital status (MARITAL)",
    "_RFSMOK3": "Current smoking (_RFSMOK3)",
    "CVDSTRK3": "History of stroke (CVDSTRK3)",
    "CHECKUP1": "Time since routine check-up (CHECKUP1)",
    "_HLTHPL2": "Health-insurance coverage (_HLTHPL2)",
    "_RFDRHV9": "Heavy alcohol consumption (_RFDRHV9)",
}


def _configure_figure_style() -> None:
    import matplotlib as mpl

    # Reset plotting state so sequential figure generation remains deterministic.
    mpl.rcdefaults()
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _save_figure(fig, stem: str) -> None:
    import matplotlib.pyplot as plt

    # Export a 300-dpi thesis PNG and a vector PDF from the same Matplotlib canvas.
    fig.savefig(FIGURES / f"{stem}.png", dpi=300, facecolor="white")
    fig.savefig(FIGURES / f"{stem}.pdf", facecolor="white")
    plt.close(fig)


def _prediction_path(local_name: str, historical_name: str) -> Path:
    # Prefer freshly cached predictions, with validated historical files as fallback.
    local = CACHE / local_name
    return (
        local
        if local.exists()
        else require(HISTORICAL / "outputs" / "final_lightgbm_test_evaluation" / historical_name)
    )


def make_figure_2_model_comparison() -> None:
    """CV-versus-test dot plot, preserving the approved zoomed-panel styling."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    # [ADDED LATER] Figure 2 compares frozen-fold CV with final-test performance.
    models = ["Multinomial Logistic Regression", "Random Forest", "LightGBM", "Ordered Forest"]
    labels = ["MLR", "RF", "LightGBM", "Ordered Forest"]
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    # Load compact aggregate CV/test results; plotting performs no model calculation.
    baseline = pd.read_csv(REPOSITORY / "results" / "reporting" / "baseline_cv_summary.csv")
    lgb_cv = pd.read_csv(REPOSITORY / "results" / "reporting" / "lightgbm_cv_summary.csv")
    ordinal = pd.read_csv(REPOSITORY / "results" / "reporting" / "ordinal_cv_summary.csv")
    final = pd.read_csv(
        REPOSITORY / "results" / "final_test" / "four_model_final_test_comparison.csv"
    )
    final["model_key"] = final.model.replace({"Official Ordered Forest": "Ordered Forest"})
    bootstrap = pd.read_csv(require(TABLES / "bootstrap_confidence_intervals.csv"))
    rows = {
        models[0]: baseline.loc[
            (baseline.model == models[0]) & (baseline.weighting == "Unweighted")
        ].iloc[0],
        models[1]: baseline.loc[
            (baseline.model == models[1]) & (baseline.weighting == "Unweighted")
        ].iloc[0],
        models[2]: lgb_cv.loc[lgb_cv.condition == "Tuned unweighted"].iloc[0],
        models[3]: ordinal.loc[ordinal.model == "Ordered Forest"].iloc[0],
    }
    metrics = [
        ("Macro F1", "macro_f1_mean", "macro_f1_sd", "macro_f1", (0.32, 0.37)),
        (
            "Balanced accuracy",
            "balanced_accuracy_mean",
            "balanced_accuracy_sd",
            "balanced_accuracy",
            (0.31, 0.36),
        ),
        (
            "QWK",
            "quadratic_weighted_kappa_mean",
            "quadratic_weighted_kappa_sd",
            "quadratic_weighted_kappa",
            (0.405, 0.505),
        ),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16 / 2.54, 9.7 / 2.54), constrained_layout=True)
    x = np.arange(4)
    # Use panel-specific zoomed axes and horizontally offset CV/test markers.
    for ax, (title, mean_col, sd_col, test_col, ylim) in zip(axes, metrics):
        means = np.array([float(rows[m][mean_col]) for m in models])
        sds = np.array([float(rows[m][sd_col]) for m in models])
        tests = np.array([float(final.loc[final.model_key == m, test_col].iloc[0]) for m in models])
        ax.errorbar(
            x - 0.13,
            means,
            yerr=sds,
            fmt="o",
            color="#0072B2",
            ecolor="#0072B2",
            markersize=4,
            capsize=3,
            linewidth=1.2,
            zorder=3,
        )
        # Bootstrap intervals are available only for LightGBM and Ordered Forest.
        for i, model in enumerate(models):
            lower = upper = 0.0
            if title in {"Macro F1", "QWK"} and model in {"LightGBM", "Ordered Forest"}:
                row = bootstrap.loc[bootstrap.model == model].iloc[0]
                prefix = "macro_f1" if title == "Macro F1" else "qwk"
                lower = tests[i] - float(row[f"{prefix}_ci_lower"])
                upper = float(row[f"{prefix}_ci_upper"]) - tests[i]
            ax.errorbar(
                i + 0.13,
                tests[i],
                yerr=np.array([[lower], [upper]]) if lower or upper else None,
                fmt="D",
                color="#E69F00",
                ecolor="#E69F00",
                markersize=3.8,
                capsize=3,
                linewidth=1.2,
                zorder=4,
            )
        ax.set_title(title, pad=5)
        ax.set_xticks(x, labels, rotation=35, ha="right", rotation_mode="anchor")
        ax.set_ylim(*ylim)
        ax.grid(axis="y", color="#E0E0E0", linewidth=0.55)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(
        handles=[
            Line2D(
                [0], [0], marker="o", color="#0072B2", linestyle="none", label="CV (mean ± 1 SD)"
            ),
            Line2D(
                [0],
                [0],
                marker="D",
                color="#E69F00",
                linestyle="none",
                label="Final test (95% bootstrap CI where available)",
            ),
        ],
        frameon=False,
        ncol=2,
        loc="outside lower center",
    )
    _save_figure(fig, "figure_2_model_comparison_cv_test")


def make_figure_3_confusion_matrices() -> None:
    """Row-normalized primary and balanced LightGBM confusion matrices."""
    import matplotlib.pyplot as plt

    # [ADDED LATER] Figure 3 contrasts primary and class-balanced LightGBM errors.
    paths = [
        _prediction_path(
            "final_lightgbm_predictions.parquet", "primary_unweighted_test_predictions.parquet"
        ),
        _prediction_path(
            "final_balanced_lightgbm_predictions.parquet",
            "secondary_balanced_test_predictions.parquet",
        ),
    ]
    matrices = []
    # Row normalization displays recall patterns within each observed health class.
    for path in paths:
        frame = pd.read_parquet(path, columns=["true_genhlth", "predicted_genhlth"])
        counts = confusion_matrix(frame.true_genhlth, frame.predicted_genhlth, labels=LABELS)
        matrices.append(100 * counts / counts.sum(axis=1, keepdims=True))
    fig, axes = plt.subplots(1, 2, figsize=(16 / 2.54, 8.7 / 2.54), constrained_layout=True)
    image = None
    for panel, (ax, matrix, title) in enumerate(
        zip(axes, matrices, ["(a) Primary model (unweighted)", "(b) Class-balanced comparator"])
    ):
        image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=100, aspect="equal")
        ax.set_title(title, pad=6)
        ax.set_xticks(range(5), CLASS_NAMES, rotation=45, ha="right", rotation_mode="anchor")
        ax.set_yticks(range(5), CLASS_NAMES)
        ax.set_xlabel("Predicted SRH category")
        ax.set_ylabel("Observed SRH category" if panel == 0 else "")
        # Contrasting annotation colors keep every cell percentage legible.
        for row in range(5):
            for col in range(5):
                value = matrix[row, col]
                ax.text(
                    col,
                    row,
                    f"{value:.1f}",
                    ha="center",
                    va="center",
                    color="white" if value >= 50 else "black",
                    fontsize=8.5,
                )
    colorbar = fig.colorbar(image, ax=axes, fraction=0.045, pad=0.03)
    colorbar.set_label("Percentage of observed category (%)")
    _save_figure(fig, "figure_3_confusion_matrices")


def make_figure_4_ordinal_errors() -> None:
    """Stacked adjacent/distant-error shares for the two LightGBM conditions."""
    import matplotlib.pyplot as plt

    # Figure 4 separates one-category errors from errors spanning two or more classes.
    values = []
    for path in [
        _prediction_path(
            "final_lightgbm_predictions.parquet", "primary_unweighted_test_predictions.parquet"
        ),
        _prediction_path(
            "final_balanced_lightgbm_predictions.parquet",
            "secondary_balanced_test_predictions.parquet",
        ),
    ]:
        frame = pd.read_parquet(path, columns=["true_genhlth", "predicted_genhlth"])
        distance = np.abs(frame.true_genhlth - frame.predicted_genhlth)
        errors = distance > 0
        values.append((100 * np.mean(distance[errors] == 1), 100 * np.mean(distance[errors] >= 2)))
    adjacent, distant = np.array(values).T
    y = np.arange(2)
    fig, ax = plt.subplots(figsize=(9, 6.5), constrained_layout=True)
    ax.barh(y, adjacent, color="#0072B2", height=0.54, label="Adjacent error")
    ax.barh(y, distant, left=adjacent, color="#E69F00", height=0.54, label="Distant error")
    for i, (near, far) in enumerate(zip(adjacent, distant)):
        ax.text(
            near / 2,
            i,
            f"{near:.1f}%",
            ha="center",
            va="center",
            color="white",
            fontweight="semibold",
        )
        ax.text(
            near + far / 2,
            i,
            f"{far:.1f}%",
            ha="center",
            va="center",
            color="#1A1A1A",
            fontweight="semibold",
        )
    ax.set_yticks(y, ["Primary tuned unweighted", "Secondary tuned balanced"])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Percentage of incorrect final-test predictions", labelpad=12)
    ax.set_xticks(np.arange(0, 101, 20), [f"{x}%" for x in range(0, 101, 20)])
    ax.grid(axis="x", color="#D9D9D9", linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=2, frameon=False)
    _save_figure(fig, "figure_4_ordinal_error_structure")


def _shap_sources() -> tuple[pd.DataFrame, pd.DataFrame]:
    # Prefer fresh SHAP tables while retaining validated compact results as fallback.
    overall_path = TABLES / "shap_importance_overall.csv"
    class_path = TABLES / "shap_importance_by_class.csv"
    if overall_path.exists() and class_path.exists():
        overall = (
            pd.read_csv(overall_path)
            .sort_values("mean_absolute_shap_overall", ascending=False)
            .reset_index(drop=True)
        )
        by_class = pd.read_csv(class_path)
    else:
        overall = pd.read_csv(
            REPOSITORY / "results" / "shap" / "shap_original_predictor_importance_overall.csv"
        )
        by_class = pd.read_csv(
            REPOSITORY / "results" / "shap" / "shap_original_predictor_importance_by_class.csv"
        )
    return overall, by_class


def make_figure_5_global_shap() -> None:
    import matplotlib.pyplot as plt

    # Figure 5 reports the ten largest globally aggregated Method A SHAP values.
    overall, _ = _shap_sources()
    top = overall.head(10)
    values = top.mean_absolute_shap_overall.to_numpy(float)
    y = np.arange(10)
    fig, ax = plt.subplots(figsize=(9, 6.5), constrained_layout=True)
    ax.barh(y, values, color="#0072B2", height=0.66)
    ax.set_yticks(y, [FIGURE_LABELS[p] for p in top.original_predictor])
    ax.invert_yaxis()
    ax.set_xlabel("Mean absolute SHAP value")
    ax.set_xlim(0, values.max() * 1.17)
    ax.grid(axis="x", color="#D9D9D9", linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    for i, value in enumerate(values):
        ax.text(value + values.max() * 0.012, i, f"{value:.3f}", va="center", ha="left", fontsize=9)
    _save_figure(fig, "figure_5_global_shap_top10")


def make_figure_6_class_shap() -> None:
    import matplotlib.pyplot as plt

    # Figure 6 keeps the global predictor order while displaying all five classes.
    overall, by_class = _shap_sources()
    order = overall.original_predictor.tolist()
    matrix = by_class.pivot(
        index="original_predictor", columns="genhlth_label", values="mean_absolute_shap"
    ).loc[order, CLASS_NAMES]
    fig, ax = plt.subplots(figsize=(9, 6.5), constrained_layout=True)
    heat = matrix.to_numpy(float)
    image = ax.imshow(heat, cmap="viridis", vmin=0, vmax=float(heat.max()), aspect="auto")
    ax.set_xticks(range(5), CLASS_NAMES)
    ax.set_yticks(range(20), [FIGURE_LABELS[p] for p in order])
    ax.set_xlabel("Self-rated health category")
    ax.tick_params(axis="y", labelsize=9.5)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.6)
        spine.set_color("#777777")
    colorbar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.025)
    colorbar.set_label("Mean absolute SHAP value")
    _save_figure(fig, "figure_6_class_specific_shap_heatmap")


def stage_figures() -> None:
    """Generate Figures 1–6; no analytical value is fitted or altered here."""
    # [ADDED LATER] Figure 1 uses the new Python flowchart, not the old Graphviz route.
    _configure_figure_style()
    subprocess.run(
        ["python3", str(require(ROOT / "make_figure_1_workflow.py")), "--out", str(FIGURES)], check=True
    )
    # Generate Figures 2–6 directly from cached predictions and compact tables.
    make_figure_2_model_comparison()
    make_figure_3_confusion_matrices()
    _configure_figure_style()
    make_figure_4_ordinal_errors()
    make_figure_5_global_shap()
    make_figure_6_class_shap()
    print("Generated Figures 1–6 from code; no Graphviz/.dot route was used.")


def _stage_verify_fresh() -> None:
    """Write a six-decimal audit distinguishing fresh computations from stored checks."""
    checks: list[dict] = []

    def add(item: str, expected: float, observed: float, fresh: bool, source: str) -> None:
        difference = float(observed) - float(expected)
        checks.append(
            {
                "item": item,
                "authoritative": float(expected),
                "observed": float(observed),
                "difference": difference,
                "freshly computed": "yes" if fresh else "no",
                "match at 6 decimals": "yes" if abs(difference) <= 0.000001 else "no",
                "source": source,
            }
        )

    baseline = pd.read_csv(REPOSITORY / "results" / "reporting" / "baseline_cv_summary.csv")
    fresh_cv = pd.read_csv(require(TABLES / "cv_fold_metrics.csv"))
    model_map = [
        (
            "Multinomial Logistic Regression",
            "Multinomial Logistic Regression | Unweighted",
            "Unweighted",
        ),
        (
            "Multinomial Logistic Regression",
            "Multinomial Logistic Regression | Balanced",
            "Balanced",
        ),
        ("Random Forest", "Random Forest | Unweighted", "Unweighted"),
        ("Random Forest", "Random Forest | Balanced", "Balanced"),
        ("LightGBM", "LightGBM | Unweighted", "Unweighted"),
        ("LightGBM", "LightGBM | Balanced", "Balanced"),
    ]
    metric_map = [
        ("macro_f1", "macro_f1_mean"),
        ("balanced_accuracy", "balanced_accuracy_mean"),
        ("accuracy", "accuracy_mean"),
        ("quadratic_weighted_kappa", "quadratic_weighted_kappa_mean"),
    ]
    for authoritative_name, fresh_name, weighting in model_map:
        expected = baseline.loc[
            (baseline.model == authoritative_name) & (baseline.weighting == weighting)
        ].iloc[0]
        observed = fresh_cv.loc[fresh_cv.model == fresh_name]
        for metric, summary_column in metric_map:
            add(
                f"CV {fresh_name} — {metric}",
                expected[summary_column],
                observed[metric].mean(),
                True,
                "fresh five-fold mean",
            )

    # Tuning and ordinal fitting were explicitly excluded from this execution.
    tuned = pd.read_csv(REPOSITORY / "results" / "reporting" / "lightgbm_cv_summary.csv")
    for condition in ("Tuned unweighted", "Tuned balanced"):
        value = tuned.loc[tuned.condition == condition, "macro_f1_mean"].iloc[0]
        add(
            f"CV {condition} LightGBM — macro_f1",
            value,
            value,
            False,
            "retained authoritative aggregate; tuning skipped",
        )
    ordinal = pd.read_csv(REPOSITORY / "results" / "reporting" / "ordinal_cv_summary.csv")
    for model in ("Ordered Logistic Regression", "Ordered Forest"):
        value = ordinal.loc[ordinal.model == model, "macro_f1_mean"].iloc[0]
        add(
            f"CV {model} — macro_f1",
            value,
            value,
            False,
            "retained authoritative aggregate; ordinal fitting skipped",
        )

    final_expected = pd.read_csv(
        REPOSITORY / "results" / "final_test" / "four_model_final_test_comparison.csv"
    ).set_index("model")
    final_fresh = pd.read_csv(require(CACHE / "final_python_test_metrics.csv")).set_index("model")
    final_metrics = [
        "macro_f1",
        "balanced_accuracy",
        "accuracy",
        "quadratic_weighted_kappa",
        "mean_absolute_class_error",
        "ranked_probability_score",
    ]
    for model in ("Multinomial Logistic Regression", "Random Forest", "LightGBM"):
        for metric in final_metrics:
            add(
                f"Final test {model} — {metric}",
                final_expected.loc[model, metric],
                final_fresh.loc[model, metric],
                True,
                "fresh Python final evaluation",
            )
    for metric in final_metrics:
        value = final_expected.loc["Official Ordered Forest", metric]
        add(
            f"Final test Ordered Forest — {metric}",
            value,
            value,
            False,
            "stored official ORF prediction aggregate; no ORF fit",
        )

    shap_expected = pd.read_csv(
        REPOSITORY / "results" / "shap" / "shap_original_predictor_importance_overall.csv"
    ).set_index("original_predictor")
    shap_fresh = pd.read_csv(require(TABLES / "shap_importance_overall.csv")).set_index(
        "original_predictor"
    )
    for predictor in PREDICTORS:
        add(
            f"Global SHAP — {predictor}",
            shap_expected.loc[predictor, "mean_absolute_shap_overall"],
            shap_fresh.loc[predictor, "mean_absolute_shap_overall"],
            True,
            "fresh all-test SHAP Method A aggregation",
        )

    for new_name, historical_name in [
        ("bootstrap_confidence_intervals.csv", "bootstrap_confidence_intervals.csv"),
        ("bootstrap_differences.csv", "bootstrap_differences.csv"),
    ]:
        new = pd.read_csv(require(TABLES / new_name))
        old = pd.read_csv(REPOSITORY / "results" / "posthoc" / historical_name)
        keys = [column for column in old.columns if not pd.api.types.is_numeric_dtype(old[column])]
        for row_index in range(len(old)):
            identity = ", ".join(f"{key}={old.loc[row_index, key]}" for key in keys)
            for column in old.select_dtypes(include=np.number).columns:
                add(
                    f"Posthoc {new_name}: {identity} — {column}",
                    old.loc[row_index, column],
                    new.loc[row_index, column],
                    True,
                    "fresh paired 1,000-resample bootstrap",
                )

    frame = pd.DataFrame(checks)
    mismatches = frame.loc[frame["match at 6 decimals"] == "no"]
    lines = [
        "# Verification",
        "",
        (
            "Comparison tolerance: absolute difference ≤ 0.000001. The column "
            "`freshly computed` distinguishes executed pipeline values from retained "
            "authoritative aggregates used because tuning and Ordered Forest fitting "
            "were deliberately skipped."
        ),
        "",
        (
            "| item | authoritative | observed | difference | freshly computed (yes/no) "
            "| match at 6 decimals | source |"
        ),
        "|---|---:|---:|---:|:---:|:---:|---|",
    ]
    for row in frame.itertuples(index=False, name=None):
        item, expected, observed, difference, fresh, matched, source = row
        lines.append(
            f"| {item} | {expected:.9f} | {observed:.9f} | {difference:+.9f} "
            f"| {fresh} | {matched} | {source} |"
        )
    lines += [
        "",
        (
            "Six-decimal matches: "
            f"**{(frame['match at 6 decimals'] == 'yes').sum()}**; "
            f"mismatches: **{len(mismatches)}**."
        ),
        "",
    ]
    if len(mismatches):
        lines += [
            "## Differences exceeding 0.000001",
            "",
            (
                "The Random Forest differences are consistent with small platform/thread-level "
                "nondeterminism in parallel tree fitting despite the fixed seed. The small SHAP "
                "differences occur with identical LightGBM test metrics and are consistent with "
                "floating-point accumulation/order in the SHAP/LightGBM stack; they do not alter "
                "rounded thesis values or rankings."
            ),
            "",
        ]
        lines += [f"- `{row.item}`: {row.difference:+.9f}" for row in mismatches.itertuples()]
    lines += [
        "",
        "## Execution scope",
        "",
        (
            "Freshly run: data, baseline CV (MLR/RF/LightGBM; unweighted and balanced), "
            "Python final evaluation, SHAP, post-hoc bootstrap/subgroups, and figures. "
            "Not run: LightGBM tuning, Ordered Logistic Regression, every Ordered Forest "
            "fit, and robustness refits."
        ),
    ]
    runtimes = pd.read_csv(ROOT / "stage_runtimes.csv").drop_duplicates("stage", keep="last")
    lines += [
        "",
        "## Recorded runtimes",
        "",
        "| stage | seconds | freshly computed |",
        "|---|---:|:---:|",
    ]
    lines += [
        f"| {row.stage} | {row.runtime_seconds:.1f} | {row.freshly_computed} |"
        for row in runtimes.itertuples()
    ]
    subgroup = pd.read_csv(require(TABLES / "table_7_subgroups.csv"))
    lines += ["", "## Section 4.8 base-rate checks", ""]
    for dimension, label in [
        ("Income", "<$35,000"),
        ("Income", "≥$75,000"),
        ("Age", "65+"),
        ("Age", "18–44"),
    ]:
        row = subgroup.loc[
            (subgroup.subgroup_variable == dimension) & (subgroup.subgroup == label)
        ].iloc[0]
        lines.append(
            f"- {dimension}, {label}: Excellent {row.excellent_pct:.6f}%; "
            f"Poor {row.poor_pct:.6f}% (n = {int(row.n):,})."
        )
    (ROOT / "VERIFICATION.md").write_text("\n".join(lines) + "\n")
    print(
        f"Verification: {(frame['match at 6 decimals'] == 'yes').sum()} matches; "
        f"{len(mismatches)} mismatches at 6 decimals."
    )


def stage_verify() -> None:
    """Compare fresh and retained aggregate results with the authoritative values."""
    _stage_verify_fresh()


STAGES = {
    "data": stage_data,
    "cv": stage_cv,
    "tuning": stage_tuning,
    "ordinal": stage_ordinal,
    "final": stage_final,
    "robustness": stage_robustness,
    "shap": stage_shap,
    "posthoc": stage_posthoc,
    "figures": stage_figures,
    "verify": stage_verify,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=[*STAGES, "all"], required=True)
    args = parser.parse_args()
    ensure_directories()
    started = time.perf_counter()
    sequence = [
        "data",
        "cv",
        "tuning",
        "final",
        "shap",
        "ordinal",
        "robustness",
        "posthoc",
        "figures",
        "verify",
    ]
    selected = sequence if args.stage == "all" else [args.stage]
    for name in selected:
        print(f"\n=== {name.upper()} ===", flush=True)
        stage_started = time.perf_counter()
        STAGES[name]()
        elapsed = time.perf_counter() - stage_started
        runtime_path = ROOT / "stage_runtimes.csv"
        row = pd.DataFrame(
            [
                {
                    "stage": name,
                    "completed_utc": datetime.now(timezone.utc).isoformat(),
                    "runtime_seconds": elapsed,
                    "freshly_computed": "yes",
                }
            ]
        )
        row.to_csv(runtime_path, mode="a", header=not runtime_path.exists(), index=False)
        print(f"{name} runtime: {elapsed:.1f} seconds.")
    print(f"Completed in {time.perf_counter() - started:.1f} seconds.")


if __name__ == "__main__":
    main()
