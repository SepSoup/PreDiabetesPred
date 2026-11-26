import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from src.config import SEED, COMPARISON_DEFINITIONS


def add_repeat_and_fold_ids(predictions):
    df = predictions.copy()
    df["Repeat"] = ((df["Outer_Fold"] - 1) // 5) + 1
    df["Fold"] = ((df["Outer_Fold"] - 1) % 5) + 1
    return df


def calculate_repeat_performance(predictions):
    """
    Calculate ROC-AUC and Average Precision separately for each repeated outer-CV round.
    """
    results = []
    grouped = predictions.groupby(["Dataset", "Model", "Repeat"])

    for (dataset_name, model_name, repeat), group in grouped:
        roc_auc = roc_auc_score(group["y_true"], group["y_prob"])
        average_precision = average_precision_score(group["y_true"], group["y_prob"])

        results.append(
            {
                "Dataset": dataset_name,
                "Model": model_name,
                "Repeat": repeat,
                "ROC_AUC": roc_auc,
                "Average_Precision": average_precision,
            }
        )

    return pd.DataFrame(results)


def calculate_incremental_performance(
    repeat_performance,
    baseline_dataset,
    combined_dataset,
    comparison_name,
):
    """
    Calculate paired performance differences between a combined dietary-metabolic
    feature set and the metabolic-only baseline.
    """
    baseline = repeat_performance[
        repeat_performance["Dataset"] == baseline_dataset
    ].copy()
    combined = repeat_performance[
        repeat_performance["Dataset"] == combined_dataset
    ].copy()

    paired = baseline.merge(
        combined,
        on=["Model", "Repeat"],
        suffixes=("_Baseline", "_Combined"),
        validate="one_to_one",
    )

    paired["Comparison"] = comparison_name
    paired["Delta_ROC_AUC"] = paired["ROC_AUC_Combined"] - paired["ROC_AUC_Baseline"]
    paired["Delta_AP"] = (
        paired["Average_Precision_Combined"] - paired["Average_Precision_Baseline"]
    )

    return paired


def evaluate_all_incremental_performance(repeat_performance):
    food_increment = calculate_incremental_performance(
        repeat_performance=repeat_performance,
        baseline_dataset="Metabolic_only",
        combined_dataset="Food_Metabolic",
        comparison_name="Food + Metabolic vs Metabolic",
    )

    nutrient_increment = calculate_incremental_performance(
        repeat_performance=repeat_performance,
        baseline_dataset="Metabolic_only",
        combined_dataset="Nutrients_Metabolic",
        comparison_name="Nutrients + Metabolic vs Metabolic",
    )

    incremental_results = pd.concat(
        [food_increment, nutrient_increment],
        ignore_index=True,
    )

    incremental_summary = (
        incremental_results.groupby(["Comparison", "Model"])
        .agg(
            Delta_ROC_AUC_Mean=("Delta_ROC_AUC", "mean"),
            Delta_ROC_AUC_SD=("Delta_ROC_AUC", "std"),
            Delta_AP_Mean=("Delta_AP", "mean"),
            Delta_AP_SD=("Delta_AP", "std"),
        )
        .reset_index()
    )

    return incremental_results, incremental_summary


def paired_bootstrap_difference(
    baseline,
    combined,
    n_bootstrap=2000,
    random_state=SEED,
):
    """
    Estimate paired bootstrap confidence intervals for differences in ROC-AUC and Average Precision.
    """
    merged = baseline.merge(
        combined,
        on=["Row_Index", "Repeat"],
        suffixes=("_Baseline", "_Combined"),
        validate="one_to_one",
    )

    if not np.array_equal(
        merged["y_true_Baseline"].to_numpy(),
        merged["y_true_Combined"].to_numpy(),
    ):
        raise ValueError("Outcome mismatch between paired predictions.")

    y_true = merged["y_true_Baseline"].to_numpy()
    prob_baseline = merged["y_prob_Baseline"].to_numpy()
    prob_combined = merged["y_prob_Combined"].to_numpy()

    rng = np.random.default_rng(random_state)
    delta_auc = []
    delta_ap = []
    n = len(y_true)

    for _ in range(n_bootstrap):
        sample_idx = rng.integers(0, n, size=n)
        y_sample = y_true[sample_idx]

        if np.unique(y_sample).size < 2:
            continue

        baseline_sample = prob_baseline[sample_idx]
        combined_sample = prob_combined[sample_idx]

        baseline_auc = roc_auc_score(y_sample, baseline_sample)
        combined_auc = roc_auc_score(y_sample, combined_sample)

        baseline_ap = average_precision_score(y_sample, baseline_sample)
        combined_ap = average_precision_score(y_sample, combined_sample)

        delta_auc.append(combined_auc - baseline_auc)
        delta_ap.append(combined_ap - baseline_ap)

    return {
        "Delta_ROC_AUC_Mean": np.mean(delta_auc),
        "Delta_ROC_AUC_CI_Lower": np.percentile(delta_auc, 2.5),
        "Delta_ROC_AUC_CI_Upper": np.percentile(delta_auc, 97.5),
        "Delta_AP_Mean": np.mean(delta_ap),
        "Delta_AP_CI_Lower": np.percentile(delta_ap, 2.5),
        "Delta_AP_CI_Upper": np.percentile(delta_ap, 97.5),
    }


def run_all_paired_bootstrap(nested_cv_predictions, model_names, n_bootstrap=2000):
    bootstrap_results = []

    for comparison_name, combined_dataset in COMPARISON_DEFINITIONS:
        for model_name in model_names:
            for repeat in [1, 2, 3]:
                baseline = nested_cv_predictions[
                    (nested_cv_predictions["Dataset"] == "Metabolic_only")
                    & (nested_cv_predictions["Model"] == model_name)
                    & (nested_cv_predictions["Repeat"] == repeat)
                ][["Row_Index", "Repeat", "y_true", "y_prob"]]

                combined = nested_cv_predictions[
                    (nested_cv_predictions["Dataset"] == combined_dataset)
                    & (nested_cv_predictions["Model"] == model_name)
                    & (nested_cv_predictions["Repeat"] == repeat)
                ][["Row_Index", "Repeat", "y_true", "y_prob"]]

                result = paired_bootstrap_difference(
                    baseline=baseline,
                    combined=combined,
                    n_bootstrap=n_bootstrap,
                    random_state=SEED + repeat,
                )
                result.update(
                    {
                        "Comparison": comparison_name,
                        "Model": model_name,
                        "Repeat": repeat,
                    }
                )
                bootstrap_results.append(result)

    return pd.DataFrame(bootstrap_results)
