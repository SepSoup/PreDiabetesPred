from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src.config import BINARY_CATEGORICAL, MULTICLASS_CATEGORICAL, GENDER_MAPPING


def standardize_categorical_codes(X):
    """
    Standardize categorical coding using fixed deterministic mappings.
    GenderID_16: Original coding 1, 2 -> Standardized coding 0, 1.
    Safe to run multiple times.
    """
    X = X.copy()
    if "GenderID_16" in X.columns:
        observed_values = set(X["GenderID_16"].dropna().unique().tolist())
        if observed_values.issubset({1, 2}):
            X["GenderID_16"] = X["GenderID_16"].map(GENDER_MAPPING)
        elif observed_values.issubset({0, 1}):
            pass
        else:
            raise ValueError(
                f"Unexpected values detected in GenderID_16: {sorted(observed_values)}"
            )
    return X


def standardize_all_datasets(raw_datasets):
    for dataset_name in raw_datasets:
        raw_datasets[dataset_name]["X"] = standardize_categorical_codes(
            raw_datasets[dataset_name]["X"]
        )

    for dataset_name in ["Metabolic_only", "Food_Metabolic", "Nutrients_Metabolic"]:
        if dataset_name in raw_datasets:
            values = sorted(
                raw_datasets[dataset_name]["X"]["GenderID_16"]
                .dropna()
                .unique()
                .tolist()
            )
            print(f"{dataset_name:25s} -> {values}")

    return raw_datasets


def get_feature_types(X):
    """
    Identify continuous, binary categorical, and multiclass categorical predictors.
    """
    binary_cols = [col for col in BINARY_CATEGORICAL if col in X.columns]
    multiclass_cols = [col for col in MULTICLASS_CATEGORICAL if col in X.columns]
    categorical_cols = binary_cols + multiclass_cols
    continuous_cols = [col for col in X.columns if col not in categorical_cols]

    return {
        "continuous": continuous_cols,
        "binary": binary_cols,
        "multiclass": multiclass_cols,
    }


def build_preprocessor(X, scale_continuous=False):
    """
    Build a leakage-safe preprocessing transformer.
    """
    types = get_feature_types(X)
    continuous_cols = types["continuous"]
    binary_cols = types["binary"]
    multiclass_cols = types["multiclass"]

    if scale_continuous:
        continuous_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
    else:
        continuous_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
            ]
        )

    binary_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )

    multiclass_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    drop=None,
                    sparse_output=False,
                ),
            ),
        ]
    )

    transformers = []
    if continuous_cols:
        transformers.append(("continuous", continuous_pipeline, continuous_cols))
    if binary_cols:
        transformers.append(("binary", binary_pipeline, binary_cols))
    if multiclass_cols:
        transformers.append(("multiclass", multiclass_pipeline, multiclass_cols))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_all_preprocessors(raw_datasets):
    tree_preprocessors = {}
    scaled_preprocessors = {}

    for dataset_name, data in raw_datasets.items():
        X = data["X"]
        tree_preprocessors[dataset_name] = build_preprocessor(X, scale_continuous=False)
        scaled_preprocessors[dataset_name] = build_preprocessor(X, scale_continuous=True)

    return tree_preprocessors, scaled_preprocessors
