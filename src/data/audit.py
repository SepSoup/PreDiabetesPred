import numpy as np
import pandas as pd
from src.config import BINARY_CATEGORICAL, MULTICLASS_CATEGORICAL


def audit_dataset(dataset_name, df, X, y):
    report = {
        "Dataset": dataset_name,
        "N_participants": len(df),
        "N_predictors": X.shape[1],
        "Outcome_missing": int(y.isna().sum()),
        "N_class_0": int((y == 0).sum()),
        "N_class_1": int((y == 1).sum()),
        "Class_1_percent": round(100 * (y == 1).mean(), 2) if len(y) > 0 else np.nan,
        "Total_missing_values": int(X.isna().sum().sum()),
        "Features_with_missing": int((X.isna().sum() > 0).sum()),
        "Features_missing_gt_5pct": int((X.isna().mean() > 0.05).sum()),
        "Duplicate_rows": int(df.duplicated().sum()),
    }
    return report


def generate_audit_summary(raw_datasets):
    audit_reports = [
        audit_dataset(dataset_name, data["df"], data["X"], data["y"])
        for dataset_name, data in raw_datasets.items()
    ]
    return pd.DataFrame(audit_reports)


def missingness_table(dataset_name, X):
    missing_n = X.isna().sum()
    missing_pct = X.isna().mean() * 100

    table = pd.DataFrame({
        "Dataset": dataset_name,
        "Feature": X.columns,
        "Missing_N": missing_n.values,
        "Missing_Percent": missing_pct.values,
    })
    table["Above_5_Percent"] = table["Missing_Percent"] > 5

    return table.sort_values("Missing_Percent", ascending=False)


def generate_missing_report(raw_datasets):
    missing_tables = [
        missingness_table(dataset_name, data["X"])
        for dataset_name, data in raw_datasets.items()
    ]
    missing_report = pd.concat(missing_tables, ignore_index=True)

    features_with_missing = (
        missing_report[missing_report["Missing_N"] > 0]
        .sort_values(["Dataset", "Missing_Percent"], ascending=[True, False])
    )
    return features_with_missing


def inspect_categorical_values(raw_datasets):
    categorical_columns = BINARY_CATEGORICAL + MULTICLASS_CATEGORICAL
    for column in categorical_columns:
        values = sorted(
            raw_datasets["Metabolic_only"]["X"][column]
            .dropna()
            .unique()
            .tolist()
        )
        print(f"{column:30s} -> {values}")
