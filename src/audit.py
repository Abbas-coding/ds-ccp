"""Data quality audit and data dictionary generation for IBM Telco Customer Churn."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "telco_customer_churn.csv"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"

INTERNET_ADDON_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

COLUMN_DESCRIPTIONS = {
    "customerID": ("Identifier", "Unique customer account ID (excluded from modeling)"),
    "gender": ("Categorical (Nominal)", "Customer gender (Female, Male)"),
    "SeniorCitizen": (
        "Categorical (Binary, int-encoded)",
        "Whether the customer is a senior citizen (0 = No, 1 = Yes); inconsistent encoding vs Yes/No columns",
    ),
    "Partner": ("Categorical (Binary)", "Whether the customer has a partner (Yes, No)"),
    "Dependents": ("Categorical (Binary)", "Whether the customer has dependents (Yes, No)"),
    "tenure": ("Numerical (Discrete)", "Number of months the customer has stayed with the company"),
    "PhoneService": ("Categorical (Binary)", "Whether the customer has phone service (Yes, No)"),
    "MultipleLines": (
        "Categorical (Nominal)",
        "Multiple phone lines status (Yes, No, No phone service)",
    ),
    "InternetService": (
        "Categorical (Nominal)",
        "Internet service provider type (DSL, Fiber optic, No)",
    ),
    "OnlineSecurity": (
        "Categorical (Nominal)",
        "Online security add-on (Yes, No, No internet service)",
    ),
    "OnlineBackup": (
        "Categorical (Nominal)",
        "Online backup add-on (Yes, No, No internet service)",
    ),
    "DeviceProtection": (
        "Categorical (Nominal)",
        "Device protection add-on (Yes, No, No internet service)",
    ),
    "TechSupport": (
        "Categorical (Nominal)",
        "Technical support add-on (Yes, No, No internet service)",
    ),
    "StreamingTV": (
        "Categorical (Nominal)",
        "Streaming TV add-on (Yes, No, No internet service)",
    ),
    "StreamingMovies": (
        "Categorical (Nominal)",
        "Streaming movies add-on (Yes, No, No internet service)",
    ),
    "Contract": (
        "Categorical (Ordinal)",
        "Contract term length (Month-to-month, One year, Two year)",
    ),
    "PaperlessBilling": (
        "Categorical (Binary)",
        "Whether the customer uses paperless billing (Yes, No)",
    ),
    "PaymentMethod": (
        "Categorical (Nominal)",
        "Payment method (Electronic check, Mailed check, Bank transfer, Credit card)",
    ),
    "MonthlyCharges": ("Numerical (Continuous)", "Amount charged to the customer monthly (USD)"),
    "TotalCharges": (
        "Numerical (Continuous, string-encoded)",
        "Total amount charged to the customer (USD); stored as string due to 11 blank whitespace entries",
    ),
    "Churn": ("Target (Binary)", "Whether the customer churned within the last month (Yes, No)"),
}


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw telecom churn CSV without altering types."""
    if not path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {path}. Run `python src/fetch_data.py` first."
        )
    return pd.read_csv(path)


def build_data_dictionary(df: pd.DataFrame) -> pd.DataFrame:
    """Create a column-level data dictionary and quality audit table."""
    rows: list[dict[str, Any]] = []
    for col in df.columns:
        series = df[col]
        is_string_like = pd.api.types.is_string_dtype(series) or series.dtype == object
        blank_count = int(series.astype(str).str.strip().eq("").sum()) if is_string_like else 0
        explicit_nulls = int(series.isna().sum())
        nunique = int(series.nunique(dropna=True))

        if nunique <= 5:
            sample_vals = ", ".join(str(v) for v in sorted(series.dropna().unique().tolist()))
        else:
            sample_vals = ", ".join(str(v) for v in series.dropna().head(4).tolist()) + ", ..."

        semantic_type, description = COLUMN_DESCRIPTIONS.get(col, ("Unknown", ""))
        rows.append(
            {
                "column": col,
                "raw_dtype": str(series.dtype),
                "semantic_type": semantic_type,
                "explicit_nulls": explicit_nulls,
                "blank_strings": blank_count,
                "unique_values": nunique,
                "sample_or_levels": sample_vals,
                "notes": description,
            }
        )
    return pd.DataFrame(rows)


def run_data_audit(df: pd.DataFrame) -> dict[str, Any]:
    """Run comprehensive data quality checks and return a structured audit report."""
    blank_counts: dict[str, int] = {}
    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]) or df[col].dtype == object:
            count = int(df[col].astype(str).str.strip().eq("").sum())
            if count > 0:
                blank_counts[col] = count

    blank_tc_mask = df["TotalCharges"].astype(str).str.strip().eq("")
    blank_tc_rows = df.loc[blank_tc_mask, ["customerID", "tenure", "MonthlyCharges", "Churn"]]

    # Category consistency & redundancy verification
    no_internet_mask = df["InternetService"] == "No"
    internet_mismatches = {
        col: int((no_internet_mask != (df[col] == "No internet service")).sum())
        for col in INTERNET_ADDON_COLS
    }
    phone_mismatch = int(
        ((df["PhoneService"] == "No") != (df["MultipleLines"] == "No phone service")).sum()
    )

    # Numeric summary & Tukey IQR outlier check (coercing TotalCharges to numeric)
    tc_numeric = pd.to_numeric(df["TotalCharges"], errors="coerce")
    numeric_frame = pd.DataFrame(
        {
            "tenure": df["tenure"].astype(float),
            "MonthlyCharges": df["MonthlyCharges"].astype(float),
            "TotalCharges": tc_numeric,
        }
    )
    numeric_summary: dict[str, dict[str, float | int]] = {}
    for col in numeric_frame.columns:
        s = numeric_frame[col].dropna()
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        iqr_outliers = int(((s < lower) | (s > upper)).sum())
        numeric_summary[col] = {
            "non_null_count": int(s.count()),
            "min": round(float(s.min()), 2),
            "q1": round(q1, 2),
            "median": round(float(s.median()), 2),
            "mean": round(float(s.mean()), 2),
            "q3": round(q3, 2),
            "max": round(float(s.max()), 2),
            "std": round(float(s.std()), 2),
            "skewness": round(float(s.skew()), 3),
            "iqr_outlier_count": iqr_outliers,
        }

    # Billing consistency check: TotalCharges vs tenure * MonthlyCharges
    valid_mask = tc_numeric.notna() & (df["tenure"] > 0)
    billing_diff = (tc_numeric[valid_mask] - df.loc[valid_mask, "tenure"] * df.loc[valid_mask, "MonthlyCharges"]).abs()

    churn_counts = df["Churn"].value_counts().to_dict()
    churn_rates = (df["Churn"].value_counts(normalize=True) * 100).round(2).to_dict()

    audit_report: dict[str, Any] = {
        "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "duplicates": {
            "exact_row_duplicates": int(df.duplicated().sum()),
            "duplicate_customer_ids": int(df["customerID"].duplicated().sum()),
            "duplicate_profiles_excluding_id": int(df.drop(columns=["customerID"]).duplicated().sum()),
            "duplicate_feature_profiles_excluding_id_and_churn": int(
                df.drop(columns=["customerID", "Churn"]).duplicated().sum()
            ),
        },
        "missing_values": {
            "explicit_nulls_total": int(df.isna().sum().sum()),
            "hidden_blank_strings_by_column": blank_counts,
            "tenure_zero_count": int((df["tenure"] == 0).sum()),
            "all_blank_total_charges_have_tenure_zero": bool(
                (blank_tc_rows["tenure"] == 0).all()
                and len(blank_tc_rows) == int((df["tenure"] == 0).sum())
            ),
            "blank_total_charges_churn_distribution": blank_tc_rows["Churn"].value_counts().to_dict(),
        },
        "type_and_encoding_issues": {
            "TotalCharges_raw_dtype": str(df["TotalCharges"].dtype),
            "SeniorCitizen_raw_dtype": str(df["SeniorCitizen"].dtype),
            "SeniorCitizen_values": sorted(int(v) for v in df["SeniorCitizen"].unique()),
        },
        "category_consistency": {
            "internet_addon_mismatches_vs_InternetService_No": internet_mismatches,
            "multiple_lines_mismatch_vs_PhoneService_No": phone_mismatch,
            "redundant_service_columns_count": len(INTERNET_ADDON_COLS) + 1,
        },
        "target_distribution": {
            "counts": {str(k): int(v) for k, v in churn_counts.items()},
            "percentages": {str(k): float(v) for k, v in churn_rates.items()},
            "majority_to_minority_ratio": round(
                churn_counts["No"] / churn_counts["Yes"], 2
            ),
        },
        "numeric_summary": numeric_summary,
        "billing_consistency_check": {
            "median_abs_diff_total_vs_tenure_x_monthly": round(float(billing_diff.median()), 2),
            "max_abs_diff_total_vs_tenure_x_monthly": round(float(billing_diff.max()), 2),
            "pct_within_100_usd": round(float((billing_diff <= 100.0).mean() * 100), 2),
        },
    }
    return audit_report


def save_audit_outputs(
    output_dir: Path = METRICS_DIR,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run the audit and persist data dictionary CSV and audit summary JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    df = load_raw_data()
    data_dict = build_data_dictionary(df)
    audit_report = run_data_audit(df)

    dict_path = output_dir / "data_dictionary.csv"
    audit_path = output_dir / "data_audit_summary.json"
    data_dict.to_csv(dict_path, index=False)
    audit_path.write_text(json.dumps(audit_report, indent=2) + "\n", encoding="utf-8")

    print(f"Saved data dictionary to {dict_path}")
    print(f"Saved audit summary to {audit_path}")
    return data_dict, audit_report


if __name__ == "__main__":
    _, report = save_audit_outputs()
    print(json.dumps(report, indent=2))
