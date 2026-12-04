# PCOS-PREDICT

Investigate whether PCOS can be screened for using non-invasive clinical and patient-reported features, without requiring hormonal blood tests or ultrasound measurements as model inputs.

Reasearch question: _How effectively can machine-learning models identify patients with PCOS using non-invasive features available during an initial clinical assessment?_

## Authors
- **Eleonoora Kõrge** — Team leader, primary model training, recall optimization
- **Tuuli-Mia Haas (Mia)** — Poster design, data visualization, diagram design
- **Ursula Raie** — Data cleaning, validation/testing, evaluation review

## Motivation and Goal
Early detection of PCOS during initial clinical screening supports timely follow-up, yet cases can be missed in routine review before hormone labs or pelvic ultrasound workups are ordered. Our goal is to build and evaluate an end-to-end, reproducible classification workflow using non-invasive screening features that flags potential PCOS risk while keeping model behavior transparent and easy to inspect.

## Key Results & Limitations
- On our held-out test set using non-invasive screening features, **Logistic Regression** outperformed both the majority-class baseline (`DummyClassifier`) and `RandomForestClassifier`, achieving **0.853 accuracy**, **0.833 precision**, **0.694 recall**, **0.758 F1**, and **0.850 ROC AUC**[cite: 1].
- **Limitations:** Because the dataset has 541 records from a specific clinical source and default-threshold recall is **0.694**[cite: 1], this model is an introductory screening prototype—not a standalone medical diagnosis—and generalization to broader populations should be treated with caution.

## Repository Structure
- `PCOS_data_without_infertility.csv` — Primary semicolon-delimited patient dataset (541 rows, clinical/anthropometric/symptom/lab/ultrasound columns, and `PCOS (Y/N)` target)
- Data preparation & cleaning notebooks/scripts — Standardizes columns and types, cleans invalid/missing tokens (`#NAME?`, etc.), derives ratios/metrics where needed, selects non-invasive screening features, and performs a stratified 80/20 train/test split
- Modeling & evaluation notebooks/scripts — Fits preprocessing (`SimpleImputer` and `StandardScaler`) on training data only, compares baseline, Logistic Regression, and Random Forest models, and generates evaluation metrics and plots
- Poster & figures — Screening charts and final project poster PDF for *LTAT.02.002 Introduction to Data Science* (Autumn 2026)

## How to Reproduce the Analysis
1. Clone `https://github.com/EleonooraK/PCOS-PREDICT`.
2. Install Python and required data science packages (`pandas`, `numpy`, `scikit-learn`, `matplotlib`, and any additional libraries used in the notebooks).
3. Place `PCOS_data_without_infertility.csv` in the expected data path and run the notebooks/scripts in order: data cleaning and stratified train/test splitting first, followed by model training, test evaluation, and figure generation.
