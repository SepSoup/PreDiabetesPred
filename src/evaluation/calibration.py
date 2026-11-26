import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss
from sklearn.linear_model import LogisticRegression
from scipy.special import logit


def calculate_calibration_metrics(y_true, y_prob):
    """
    Calculate Brier score, calibration intercept, and calibration slope.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    brier = brier_score_loss(y_true, y_prob)

    epsilon = 1e-6
    clipped_prob = np.clip(y_prob, epsilon, 1 - epsilon)
    prediction_logit = logit(clipped_prob).reshape(-1, 1)

    calibration_model = LogisticRegression(
        penalty=None,
        solver="lbfgs",
        max_iter=5000,
    )
    calibration_model.fit(prediction_logit, y_true)

    return {
        "Brier_Score": brier,
        "Calibration_Intercept": calibration_model.intercept_[0],
        "Calibration_Slope": calibration_model.coef_[0][0],
    }


def evaluate_oof_calibration(nested_cv_predictions):
    calibration_results = []

    for (dataset_name, model_name, repeat), group in nested_cv_predictions.groupby(
        ["Dataset", "Model", "Repeat"]
    ):
        metrics = calculate_calibration_metrics(group["y_true"], group["y_prob"])
        metrics.update(
            {
                "Dataset": dataset_name,
                "Model": model_name,
                "Repeat": repeat,
            }
        )
        calibration_results.append(metrics)

    calibration_results = pd.DataFrame(calibration_results)

    calibration_summary = (
        calibration_results.groupby(["Dataset", "Model"])
        .agg(
            Brier_Mean=("Brier_Score", "mean"),
            Brier_SD=("Brier_Score", "std"),
            Calibration_Intercept_Mean=("Calibration_Intercept", "mean"),
            Calibration_Intercept_SD=("Calibration_Intercept", "std"),
            Calibration_Slope_Mean=("Calibration_Slope", "mean"),
            Calibration_Slope_SD=("Calibration_Slope", "std"),
        )
        .reset_index()
    )

    return calibration_results, calibration_summary
