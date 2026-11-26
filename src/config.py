from pathlib import Path

DATA_DIR = Path("./Dataset")
OUTPUT_DIR = Path("./outputs")

TARGET = "IFG21_Outcome"
ID_COLUMN = None

DATASETS = {
    "Metabolic_only": "D_Metabolic.xlsx",
    "Nutrients_only": "D_Nutrients-only.xlsx",
    "Food_only": "D_food-only.xlsx",
    "Food_Metabolic": "D_food-metabolic.xlsx",
    "Nutrients_Metabolic": "D_Nutrients-metabolic.xlsx",
}

BINARY_CATEGORICAL = [
    "GenderID_16",
    "AcademicDegree",
    "HasAJobValid",
    "SmokeCigaretteTypeID_16",
    "OpiumUser",
    "CKD_CKDEPI21_16",
    "Hyperlipidemia_16",
    "Hypertension_16",
    "CardiacDisease_16",
    "ThyroidDisease_16",
    "PregnancyDiabetes_16",
    "FH1_Diabetes_16",
    "FH2_Diabetes_16",
    "UseContraceptiveDrug_16",
    "IsMenopause_16",
]

MULTICLASS_CATEGORICAL = [
    "MaritalStatusID_16",
]

GENDER_MAPPING = {
    1: 0,
    2: 1,
}

SEED = 42
TEST_SIZE = 0.20

N_ITER_SEARCH = 30
SEARCH_SCORING = "average_precision"

MODEL_REQUIRES_SCALING = {
    "LogisticRegression": True,
    "RandomForest": False,
    "XGBoost": False,
    "BalancedRandomForest": False,
    "EasyEnsemble": False,
    "OverBoost": False,
}

MODEL_SEARCH_ITERATIONS = {
    "LogisticRegression": 12,
    "RandomForest": 30,
    "XGBoost": 30,
    "BalancedRandomForest": 30,
    "EasyEnsemble": 6,
    "OverBoost": 20,
}

COMPARISON_DEFINITIONS = [
    ("Food + Metabolic vs Metabolic", "Food_Metabolic"),
    ("Nutrients + Metabolic vs Metabolic", "Nutrients_Metabolic"),
]
