import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold, RandomizedSearchCV
from sklearn.metrics import roc_auc_score, average_precision_score
from src.config import (
    SEED,
    DATASETS,
    N_ITER_SEARCH,
    SEARCH_SCORING,
    MODEL_REQUIRES_SCALING,
    MODEL_SEARCH_ITERATIONS,
)
from src.models.registry import get_base_models, get_param_grids


def get_cv_splitters():
    inner_cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED,
    )
    outer_cv = RepeatedStratifiedKFold(
        n_splits=5,
        n_repeats=3,
        random_state=SEED,
    )
    return inner_cv, outer_cv


def build_model_pipeline(
    dataset_name,
    model_name,
    tree_preprocessors,
    scaled_preprocessors,
    models,
):
    """
    Build a preprocessing and classification pipeline.
    """
    if MODEL_REQUIRES_SCALING[model_name]:
        preprocessor = clone(scaled_preprocessors[dataset_name])
    else:
        preprocessor = clone(tree_preprocessors[dataset_name])

    model = clone(models[model_name])

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


def run_nested_cv(
    dataset_name,
    model_name,
    X,
    y,
    outer_cv,
    inner_cv,
    tree_preprocessors,
    scaled_preprocessors,
    models,
    param_grids,
    n_iter=N_ITER_SEARCH,
    scoring=SEARCH_SCORING,
):
    """
    Run nested cross-validation on the development dataset.
    """
    fold_results = []
    prediction_results = []
    best_parameter_results = []

    for outer_fold, (train_idx, valid_idx) in enumerate(
        outer_cv.split(X, y),
        start=1,
    ):
        print(f"{dataset_name} | {model_name} | Outer fold {outer_fold}")

        X_train = X.iloc[train_idx].copy()
        X_valid = X.iloc[valid_idx].copy()
        y_train = y.iloc[train_idx].copy()
        y_valid = y.iloc[valid_idx].copy()

        pipeline = build_model_pipeline(
            dataset_name=dataset_name,
            model_name=model_name,
            tree_preprocessors=tree_preprocessors,
            scaled_preprocessors=scaled_preprocessors,
            models=models,
        )

        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=param_grids[model_name],
            n_iter=n_iter,
            scoring=scoring,
            cv=inner_cv,
            random_state=SEED,
            n_jobs=-1,
            refit=True,
            return_train_score=False,
        )

        search.fit(X_train, y_train)
        best_model = search.best_estimator_
        y_prob = best_model.predict_proba(X_valid)[:, 1]

        roc_auc = roc_auc_score(y_valid, y_prob)
        pr_auc = average_precision_score(y_valid, y_prob)

        fold_results.append(
            {
                "Dataset": dataset_name,
                "Model": model_name,
                "Outer_Fold": outer_fold,
                "ROC_AUC": roc_auc,
                "PR_AUC": pr_auc,
                "Best_Inner_PR_AUC": search.best_score_,
            }
        )

        best_parameter_results.append(
            {
                "Dataset": dataset_name,
                "Model": model_name,
                "Outer_Fold": outer_fold,
                "Best_Params": search.best_params_,
            }
        )

        for row_index, true_value, probability in zip(valid_idx, y_valid, y_prob):
            prediction_results.append(
                {
                    "Dataset": dataset_name,
                    "Model": model_name,
                    "Outer_Fold": outer_fold,
                    "Row_Index": int(row_index),
                    "y_true": int(true_value),
                    "y_prob": float(probability),
                }
            )

    return (
        pd.DataFrame(fold_results),
        pd.DataFrame(prediction_results),
        pd.DataFrame(best_parameter_results),
    )


def run_all_nested_cv(split_datasets, tree_preprocessors, scaled_preprocessors):
    inner_cv, outer_cv = get_cv_splitters()
    models = get_base_models()
    param_grids = get_param_grids()

    all_fold_results = []
    all_predictions = []
    all_best_params = []

    for dataset_name in DATASETS:
        X_dev = split_datasets[dataset_name]["X_dev"].reset_index(drop=True)
        y_dev = split_datasets[dataset_name]["y_dev"].reset_index(drop=True)

        for model_name in models:
            print()
            print("=" * 80)
            print(f"Dataset: {dataset_name} | Model: {model_name}")
            print("=" * 80)

            fold_results, predictions, best_params = run_nested_cv(
                dataset_name=dataset_name,
                model_name=model_name,
                X=X_dev,
                y=y_dev,
                outer_cv=outer_cv,
                inner_cv=inner_cv,
                tree_preprocessors=tree_preprocessors,
                scaled_preprocessors=scaled_preprocessors,
                models=models,
                param_grids=param_grids,
                n_iter=MODEL_SEARCH_ITERATIONS[model_name],
            )

            all_fold_results.append(fold_results)
            all_predictions.append(predictions)
            all_best_params.append(best_params)

    nested_cv_results = pd.concat(all_fold_results, ignore_index=True)
    nested_cv_predictions = pd.concat(all_predictions, ignore_index=True)
    nested_cv_best_params = pd.concat(all_best_params, ignore_index=True)

    return nested_cv_results, nested_cv_predictions, nested_cv_best_params


def summarize_cv_performance(fold_results):
    """
    Summarize outer-fold performance for each dataset-model combination.
    """
    return (
        fold_results.groupby(["Dataset", "Model"])
        .agg(
            ROC_AUC_Mean=("ROC_AUC", "mean"),
            ROC_AUC_SD=("ROC_AUC", "std"),
            PR_AUC_Mean=("PR_AUC", "mean"),
            PR_AUC_SD=("PR_AUC", "std"),
            N_Outer_Evaluations=("Outer_Fold", "count"),
        )
        .reset_index()
    )
