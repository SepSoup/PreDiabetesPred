import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.config import COMPARISON_DEFINITIONS


def aggregate_oof_predictions(nested_cv_predictions):
    oof_aggregated = (
        nested_cv_predictions.groupby(["Dataset", "Model", "Row_Index"])
        .agg(
            y_true=("y_true", "first"),
            y_prob=("y_prob", "mean"),
            n_predictions=("y_prob", "size"),
            y_unique=("y_true", "nunique"),
        )
        .reset_index()
    )

    assert (oof_aggregated["n_predictions"] == 3).all()
    assert (oof_aggregated["y_unique"] == 1).all()

    oof_aggregated = oof_aggregated.drop(columns="y_unique")
    print(oof_aggregated.shape)
    print(oof_aggregated.groupby(["Dataset", "Model"]).size().value_counts())

    return oof_aggregated


def calculate_net_benefit(y_true, y_prob, threshold):
    """
    Calculate model net benefit at a given risk threshold.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    predicted_positive = y_prob >= threshold
    tp = np.sum((predicted_positive == 1) & (y_true == 1))
    fp = np.sum((predicted_positive == 1) & (y_true == 0))
    n = len(y_true)

    return (tp / n) - (fp / n) * (threshold / (1 - threshold))


def calculate_treat_all_net_benefit(y_true, threshold):
    """
    Calculate net benefit of treating everyone.
    """
    prevalence = np.mean(y_true)
    return prevalence - (1 - prevalence) * (threshold / (1 - threshold))


def calculate_decision_curves(oof_aggregated, thresholds=None):
    if thresholds is None:
        thresholds = np.arange(0.05, 0.401, 0.01)

    dca_results = []
    for (dataset_name, model_name), group in oof_aggregated.groupby(["Dataset", "Model"]):
        y_true = group["y_true"].to_numpy()
        y_prob = group["y_prob"].to_numpy()

        for threshold in thresholds:
            model_nb = calculate_net_benefit(y_true=y_true, y_prob=y_prob, threshold=threshold)
            treat_all_nb = calculate_treat_all_net_benefit(y_true=y_true, threshold=threshold)

            dca_results.append(
                {
                    "Dataset": dataset_name,
                    "Model": model_name,
                    "Threshold": threshold,
                    "Model_Net_Benefit": model_nb,
                    "Treat_All_Net_Benefit": treat_all_nb,
                    "Treat_None_Net_Benefit": 0.0,
                }
            )

    return pd.DataFrame(dca_results)


def calculate_incremental_dca(dca_results):
    dca_comparisons = []

    for comparison_name, combined_dataset in COMPARISON_DEFINITIONS:
        baseline = dca_results[dca_results["Dataset"] == "Metabolic_only"][
            ["Model", "Threshold", "Model_Net_Benefit"]
        ].rename(columns={"Model_Net_Benefit": "Baseline_Net_Benefit"})

        combined = dca_results[dca_results["Dataset"] == combined_dataset][
            ["Model", "Threshold", "Model_Net_Benefit"]
        ].rename(columns={"Model_Net_Benefit": "Combined_Net_Benefit"})

        paired = baseline.merge(
            combined,
            on=["Model", "Threshold"],
            validate="one_to_one",
        )
        paired["Comparison"] = comparison_name
        paired["Delta_Net_Benefit"] = (
            paired["Combined_Net_Benefit"] - paired["Baseline_Net_Benefit"]
        )
        dca_comparisons.append(paired)

    return pd.concat(dca_comparisons, ignore_index=True)


def get_selected_threshold_dca(dca_results, selected_thresholds=None):
    if selected_thresholds is None:
        selected_thresholds = [0.10, 0.15, 0.20, 0.25, 0.30]

    selected_dca = dca_results[
        dca_results["Threshold"].round(2).isin(selected_thresholds)
    ].copy()

    selected_dca = selected_dca[
        selected_dca["Dataset"].isin(
            ["Metabolic_only", "Food_Metabolic", "Nutrients_Metabolic"]
        )
    ]

    selected_dca = selected_dca[
        [
            "Dataset",
            "Model",
            "Threshold",
            "Model_Net_Benefit",
            "Treat_All_Net_Benefit",
            "Treat_None_Net_Benefit",
        ]
    ]

    return selected_dca.sort_values(["Model", "Threshold", "Dataset"])


def get_model_incremental_dca(dca_incremental, model_name="RandomForest", selected_thresholds=None):
    if selected_thresholds is None:
        selected_thresholds = [0.10, 0.15, 0.20, 0.25, 0.30]

    return dca_incremental[
        (dca_incremental["Model"] == model_name)
        & (dca_incremental["Threshold"].round(2).isin(selected_thresholds))
    ]


def plot_decision_curve(dca_results, model_to_plot="RandomForest"):
    plot_data = dca_results[
        (dca_results["Model"] == model_to_plot)
        & (
            dca_results["Dataset"].isin(
                ["Metabolic_only", "Food_Metabolic", "Nutrients_Metabolic"]
            )
        )
    ]

    plt.figure(figsize=(9, 6))
    for dataset_name, group in plot_data.groupby("Dataset"):
        plt.plot(
            group["Threshold"],
            group["Model_Net_Benefit"],
            label=dataset_name,
            linewidth=2,
        )

    reference = plot_data[plot_data["Dataset"] == "Metabolic_only"]
    plt.plot(
        reference["Threshold"],
        reference["Treat_All_Net_Benefit"],
        linestyle="--",
        label="Treat All",
    )
    plt.axhline(y=0, linestyle=":", label="Treat None")

    plt.xlabel("Threshold Probability")
    plt.ylabel("Net Benefit")
    plt.title(f"Decision Curve Analysis — {model_to_plot}")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.show()
