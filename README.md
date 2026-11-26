# Does Dietary Information Improve the Prediction of Incident Impaired Fasting Glucose Beyond Conventional Risk Factors?

This repository contains the reproducible machine learning pipeline for the longitudinal study evaluating whether detailed food-item and nutrient intake data improve 5-year incident Impaired Fasting Glucose (IFG) prediction beyond standard demographic, clinical, and metabolic risk factors in the **Fasa Adults Cohort Study (FACS)** ($n = 2,219$).

## Key Findings

* **No Clear Incremental Gain:** Adding 124 food-item features or 66 estimated nutrient features to 26 conventional metabolic/clinical predictors did not meaningfully improve out-of-sample discrimination, calibration, or clinical net benefit.
* **Dominant Predictors:** Baseline fasting blood sugar (FBS), BMI, ALT, waist circumference, hypertension, and TG/HDL-C ratio accounted for nearly all predictive signal.
* **Parsimonious Risk Stratification:** Routine metabolic and clinical predictors alone provide a simpler, equally effective baseline for 5-year IFG risk assessment.

## Project Structure

```text
ifg_prediction_project/
├── main.ipynb                      # Orchestrates data audit, nested CV, and evaluation
├── Dataset/                        # Input directory for the 5 cohort .xlsx files
├── outputs/                        # Generated CSV metrics and summaries
└── src/
    ├── config.py                   # Paths, feature lists, seeds, and CV configurations
    ├── data/
    │   ├── loader.py               # Excel data loading and stratified 80/20 dev/test split
    │   └── audit.py                # Cohort summary statistics and missingness checks
    ├── features/
    │   └── preprocessing.py        # Categorical standardization and leakage-safe pipelines
    ├── models/
    │   ├── registry.py             # 6 candidate classifiers and hyperparameter search spaces
    │   └── nested_cv.py            # Repeated nested CV loop (3x5 outer, 5-fold inner)
    └── evaluation/
        ├── performance.py          # ROC-AUC, Average Precision, and paired bootstrap CIs
        ├── calibration.py          # Brier score, calibration intercept, and slope
        └── dca.py                  # Decision-curve analysis (net benefit) and plots
```

## Methodology Overview

* **Predictor Configurations (5):**
  1. `Metabolic_only` (26 clinical, demographic, and laboratory features)
  2. `Food_only` (124 FFQ food items)
  3. `Nutrients_only` (66 estimated macro- and micronutrients)
  4. `Food_Metabolic` (150 combined features)
  5. `Nutrients_Metabolic` (92 combined features)

* **Algorithms Evaluated (6):** Logistic Regression, Random Forest, XGBoost, Balanced Random Forest, EasyEnsemble, and OverBoost.

* **Validation & Evaluation:**
  * Stratified 80/20 development ($n = 1,775$) and held-out test ($n = 444$) split (`seed = 42`).
  * Repeated nested stratified cross-validation ($3 \times 5$ outer folds, $5$-fold inner randomized search optimizing Average Precision).
  * Leakage-safe imputation, encoding, and scaling fitted strictly within training folds.
  * Paired bootstrap resampling ($2,000$ iterations), calibration metrics, and decision-curve analysis across risk thresholds ($0.05\text{–}0.40$).

## Data Availability

Due to institutional data-sharing policies, the cohort datasets are not publicly hosted in this repository.

## Citation
> Bazmi S, Bazmi S, Eftekhari M, Farjam M. *Does Dietary Information Improve the Prediction of Incident Impaired Fasting Glucose Beyond Conventional Risk Factors? A Longitudinal Machine Learning Study.*
