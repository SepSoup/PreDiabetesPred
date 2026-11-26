from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from imblearn.ensemble import BalancedRandomForestClassifier, EasyEnsembleClassifier
from imbens.ensemble import OverBoostClassifier
from src.config import SEED


def get_base_models():
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=5000,
            random_state=SEED,
        ),
        "RandomForest": RandomForestClassifier(
            random_state=SEED,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            random_state=SEED,
            n_jobs=-1,
            eval_metric="logloss",
        ),
        "BalancedRandomForest": BalancedRandomForestClassifier(
            random_state=SEED,
            n_jobs=-1,
        ),
        "EasyEnsemble": EasyEnsembleClassifier(
            random_state=SEED,
            n_jobs=-1,
        ),
        "OverBoost": OverBoostClassifier(
            random_state=SEED,
        ),
    }


def get_param_grids():
    logistic_param_grid = {
        "model__C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
        "model__class_weight": [None, "balanced"],
    }

    rf_param_grid = {
        "model__n_estimators": [300, 500, 800],
        "model__max_depth": [None, 5, 10, 20],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 5],
        "model__max_features": ["sqrt", "log2", 0.5],
        "model__class_weight": [None, "balanced"],
    }

    xgb_param_grid = {
        "model__n_estimators": [200, 400, 600],
        "model__max_depth": [2, 3, 5],
        "model__learning_rate": [0.01, 0.05, 0.1],
        "model__subsample": [0.7, 0.85, 1.0],
        "model__colsample_bytree": [0.7, 0.85, 1.0],
        "model__min_child_weight": [1, 3, 5],
        "model__reg_alpha": [0.0, 0.1, 1.0],
        "model__reg_lambda": [1.0, 5.0, 10.0],
    }

    brf_param_grid = {
        "model__n_estimators": [300, 500, 800],
        "model__max_depth": [None, 5, 10, 20],
        "model__min_samples_leaf": [1, 2, 5],
        "model__max_features": ["sqrt", "log2", 0.5],
        "model__sampling_strategy": ["all"],
        "model__replacement": [False, True],
    }

    easyensemble_param_grid = {
        "model__n_estimators": [10, 25, 50],
        "model__sampling_strategy": ["auto"],
        "model__replacement": [False, True],
    }

    overboost_param_grid = {
        "model__n_estimators": [50, 100, 200, 400],
        "model__learning_rate": [0.01, 0.05, 0.1, 0.5, 1.0],
    }

    return {
        "LogisticRegression": logistic_param_grid,
        "RandomForest": rf_param_grid,
        "XGBoost": xgb_param_grid,
        "BalancedRandomForest": brf_param_grid,
        "EasyEnsemble": easyensemble_param_grid,
        "OverBoost": overboost_param_grid,
    }
