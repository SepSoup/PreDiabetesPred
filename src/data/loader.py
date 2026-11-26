import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from src.config import DATA_DIR, TARGET, DATASETS, ID_COLUMN, SEED, TEST_SIZE


def load_raw_dataset(dataset_name):
    """
    Only reads the dataset.
    No imputation, scaling, encoding, or feature selection.
    """
    if dataset_name not in DATASETS:
        raise ValueError(
            f"Unknown dataset: {dataset_name}\n"
            f"Available datasets: {list(DATASETS.keys())}"
        )

    file_path = DATA_DIR / DATASETS[dataset_name]

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    df = pd.read_excel(file_path)

    if TARGET not in df.columns:
        raise ValueError(
            f"Target column '{TARGET}' not found in {dataset_name}"
        )

    y = df[TARGET].copy()
    drop_cols = [TARGET]

    if ID_COLUMN is not None and ID_COLUMN in df.columns:
        drop_cols.append(ID_COLUMN)

    X = df.drop(columns=drop_cols).copy()

    print("=" * 70)
    print(f"Dataset: {dataset_name}")
    print(f"File: {file_path}")
    print(f"Participants: {len(df)}")
    print(f"Predictors: {X.shape[1]}")
    print("Outcome distribution:")
    print(y.value_counts(dropna=False).sort_index())
    print("=" * 70)

    return df, X, y


def load_all_datasets():
    raw_datasets = {}
    for dataset_name in DATASETS:
        df, X, y = load_raw_dataset(dataset_name)
        raw_datasets[dataset_name] = {
            "df": df,
            "X": X,
            "y": y,
        }
    return raw_datasets


def create_shared_split(raw_datasets):
    np.random.seed(SEED)
    reference_y = raw_datasets["Metabolic_only"]["y"].reset_index(drop=True)
    all_indices = np.arange(len(reference_y))

    development_indices, test_indices = train_test_split(
        all_indices,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=reference_y,
    )

    print("Total participants:", len(all_indices))
    print("Development participants:", len(development_indices))
    print("Test participants:", len(test_indices))

    split_datasets = {}
    for dataset_name, data in raw_datasets.items():
        X = data["X"].reset_index(drop=True)
        y = data["y"].reset_index(drop=True)

        split_datasets[dataset_name] = {
            "X_dev": X.iloc[development_indices].copy(),
            "X_test": X.iloc[test_indices].copy(),
            "y_dev": y.iloc[development_indices].copy(),
            "y_test": y.iloc[test_indices].copy(),
        }

    for dataset_name, data in split_datasets.items():
        print("=" * 70)
        print(dataset_name)
        print("Development:")
        print(data["y_dev"].value_counts().sort_index())
        print("Test:")
        print(data["y_test"].value_counts().sort_index())

    return split_datasets, development_indices, test_indices
