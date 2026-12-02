"""Leakage-safe train/test splitting, preprocessing pipelines, and treatment comparison."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

from src.audit import INTERNET_ADDON_COLS, METRICS_DIR, load_raw_data

RANDOM_STATE = 42
TEST_SIZE = 0.20

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_COLS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]


def clean_schema_stateless(
    df: pd.DataFrame,
    consolidate_service_categories: bool = True,
) -> tuple[pd.DataFrame, pd.Series]:
    """Apply strictly stateless, row-level schema cleaning before train/test splitting.

    No dataset-level statistics (means, medians, scalers, encoders) are computed here.
    """
    cleaned = df.copy()

    # Drop non-predictive unique identifier
    if "customerID" in cleaned.columns:
        cleaned = cleaned.drop(columns=["customerID"])

    # Coerce whitespace-only TotalCharges entries to NaN (handled downstream without leakage)
    cleaned["TotalCharges"] = pd.to_numeric(
        cleaned["TotalCharges"].astype(str).str.strip(), errors="coerce"
    )

    # Harmonize SeniorCitizen binary coding (0/1 -> No/Yes) to match other binary flags
    cleaned["SeniorCitizen"] = cleaned["SeniorCitizen"].map({0: "No", 1: "Yes"})

    # Optional: collapse redundant "No internet service" / "No phone service" levels into "No"
    if consolidate_service_categories:
        for col in INTERNET_ADDON_COLS:
            cleaned[col] = cleaned[col].replace({"No internet service": "No"})
        cleaned["MultipleLines"] = cleaned["MultipleLines"].replace({"No phone service": "No"})

    y = cleaned["Churn"].map({"No": 0, "Yes": 1}).astype(int)
    X = cleaned.drop(columns=["Churn"])
    return X, y


def get_train_test_split(
    df: pd.DataFrame | None = None,
    consolidate_service_categories: bool = True,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Return a reproducible stratified train/test split before any learned preprocessing."""
    raw_df = load_raw_data() if df is None else df
    X, y = clean_schema_stateless(
        raw_df, consolidate_service_categories=consolidate_service_categories
    )
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def build_preprocessor(
    imputation: str = "domain_zero",
    scaler: str = "standard",
) -> ColumnTransformer:
    """Build a leakage-safe ColumnTransformer fit exclusively on training data.

    Parameters
    ----------
    imputation : {"domain_zero", "median"}
        - "domain_zero": fills missing TotalCharges (all tenure == 0) with 0.0.
        - "median": fits SimpleImputer(strategy="median") strictly on training fold.
    scaler : {"standard", "robust", "none"}
        Scaling transformation applied to numeric features.
    """
    if imputation == "domain_zero":
        imputer = SimpleImputer(strategy="constant", fill_value=0.0)
    elif imputation == "median":
        imputer = SimpleImputer(strategy="median")
    else:
        raise ValueError(f"Unsupported imputation strategy: {imputation}")

    num_steps: list[tuple[str, Any]] = [("imputer", imputer)]
    if scaler == "standard":
        num_steps.append(("scaler", StandardScaler()))
    elif scaler == "robust":
        num_steps.append(("scaler", RobustScaler()))
    elif scaler == "none":
        pass
    else:
        raise ValueError(f"Unsupported scaler: {scaler}")

    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=num_steps), NUMERIC_COLS),
            ("cat", cat_pipeline, CATEGORICAL_COLS),
        ],
        remainder="drop",
    )


def compare_preprocessing_strategies(
    output_dir: Path = METRICS_DIR,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compare defensible preprocessing alternatives strictly via 5-fold CV on X_train.

    The 20% held-out test set is deliberately untouched during preprocessing comparison
    to avoid any model-selection leakage.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_df = load_raw_data()

    strategies = [
        {
            "strategy_id": "A_domain_zero_standard_consolidated",
            "label": "Domain Zero-Fill + Consolidated Categories + StandardScaler",
            "consolidate_categories": True,
            "drop_missing_rows": False,
            "imputation": "domain_zero",
            "scaler": "standard",
        },
        {
            "strategy_id": "B_median_robust_consolidated",
            "label": "Train-Median Impute + Consolidated Categories + RobustScaler",
            "consolidate_categories": True,
            "drop_missing_rows": False,
            "imputation": "median",
            "scaler": "robust",
        },
        {
            "strategy_id": "C_drop_missing_standard_raw_cats",
            "label": "Drop Missing Rows + Raw Categories + StandardScaler",
            "consolidate_categories": False,
            "drop_missing_rows": True,
            "imputation": "domain_zero",
            "scaler": "standard",
        },
        {
            "strategy_id": "D_domain_zero_unscaled_consolidated",
            "label": "Domain Zero-Fill + Consolidated Categories + No Scaling (Control)",
            "consolidate_categories": True,
            "drop_missing_rows": False,
            "imputation": "domain_zero",
            "scaler": "none",
        },
    ]

    baseline_models = {
        "LogisticRegression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "KNN_k15": KNeighborsClassifier(n_neighbors=15),
    }

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # Capture split metadata from the canonical stratified split
    X_train_ref, X_test_ref, y_train_ref, y_test_ref = get_train_test_split(raw_df, True)
    split_metadata = {
        "total_rows": int(len(raw_df)),
        "train_rows": int(len(X_train_ref)),
        "test_rows": int(len(X_test_ref)),
        "train_churn_rate_pct": round(float(y_train_ref.mean() * 100), 2),
        "test_churn_rate_pct": round(float(y_test_ref.mean() * 100), 2),
        "train_missing_total_charges": int(X_train_ref["TotalCharges"].isna().sum()),
        "test_missing_total_charges": int(X_test_ref["TotalCharges"].isna().sum()),
    }

    results: list[dict[str, Any]] = []
    for cfg in strategies:
        X_train, _, y_train, _ = get_train_test_split(
            raw_df, consolidate_service_categories=cfg["consolidate_categories"]
        )
        if cfg["drop_missing_rows"]:
            keep_mask = X_train["TotalCharges"].notna()
            X_train = X_train.loc[keep_mask].reset_index(drop=True)
            y_train = y_train.loc[keep_mask].reset_index(drop=True)

        preprocessor = build_preprocessor(
            imputation=cfg["imputation"],
            scaler=cfg["scaler"],
        )
        # Inspect resulting feature dimensionality on training split only
        n_encoded_features = int(preprocessor.fit_transform(X_train).shape[1])

        for model_name, estimator in baseline_models.items():
            pipe = Pipeline(
                steps=[
                    ("preprocess", build_preprocessor(cfg["imputation"], cfg["scaler"])),
                    ("model", estimator),
                ]
            )
            with warnings.catch_warnings(record=True) as caught_warnings:
                warnings.simplefilter("always", ConvergenceWarning)
                cv_scores = cross_validate(
                    pipe,
                    X_train,
                    y_train,
                    cv=cv,
                    scoring=scoring,
                    n_jobs=1,
                )
            n_conv_warnings = sum(
                1 for w in caught_warnings if issubclass(w.category, ConvergenceWarning)
            )
            row: dict[str, Any] = {
                "strategy_id": cfg["strategy_id"],
                "strategy_label": cfg["label"],
                "model": model_name,
                "train_rows_used": int(len(X_train)),
                "encoded_features": n_encoded_features,
                "convergence_warnings": int(n_conv_warnings),
            }
            for metric_key in scoring:
                vals = cv_scores[f"test_{metric_key}"]
                row[f"cv_{metric_key}_mean"] = round(float(np.mean(vals)), 4)
                row[f"cv_{metric_key}_std"] = round(float(np.std(vals)), 4)
            results.append(row)

    results_df = pd.DataFrame(results)
    csv_path = output_dir / "preprocessing_comparison.csv"
    json_path = output_dir / "preprocessing_comparison.json"

    results_df.to_csv(csv_path, index=False)
    payload = {
        "split_metadata": split_metadata,
        "cv_protocol": "5-fold StratifiedKFold on 80% training split only (test set untouched)",
        "comparison": results,
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"Saved preprocessing comparison CSV to {csv_path}")
    print(f"Saved preprocessing comparison JSON to {json_path}")
    return results_df, payload


if __name__ == "__main__":
    df_res, info = compare_preprocessing_strategies()
    print("\nSplit Metadata:", json.dumps(info["split_metadata"], indent=2))
    print("\n5-Fold Training CV Comparison:")
    cols = [
        "strategy_id",
        "model",
        "train_rows_used",
        "encoded_features",
        "convergence_warnings",
        "cv_accuracy_mean",
        "cv_precision_mean",
        "cv_recall_mean",
        "cv_f1_mean",
        "cv_roc_auc_mean",
    ]
    print(df_res[cols].to_string(index=False))
