# PCOS-PREDICT

According to the [World Health Organization (WHO)](https://www.who.int/news-room/fact-sheets/detail/polycystic-ovary-syndrome), **PCOS affects an estimated 10–13% of women of reproductive age worldwide, and up to 70% of affected women remain undiagnosed.**

Investigate whether PCOS can be screened for using non-invasive clinical and patient-reported features, without requiring hormonal blood tests or ultrasound measurements as model inputs.

Research question: _How effectively can machine-learning models identify patients with PCOS using non-invasive features available during an initial clinical assessment?_

## Authors
- **Eleonoora Kõrge** — Team leader, primary model training, recall optimization
- **Tuuli-Mia Haas (Mia)** — Poster design, data visualization, diagram design
- **Ursula Raie** — Data cleaning, preprocessing, evaluation review

## Motivation and Goal
Early detection of potential PCOS cases during initial clinical screening supports timely follow-up, yet cases can be missed in routine review before hormone labs or pelvic ultrasound workups are ordered. Our goal is to build and evaluate an end-to-end, reproducible classification workflow using non-invasive screening features that flags potential PCOS risk while keeping model behavior transparent and easy to inspect.

## Key Results & Limitations

- On the held-out test set using non-invasive screening features, **Logistic Regression** achieved **0.835 accuracy, 0.737 precision, 0.778 recall, 0.757 F1-score, and 0.866 ROC-AUC**.
- **Random Forest** achieved **0.835 accuracy, 0.781 precision, 0.694 recall, 0.735 F1-score, and 0.869 ROC-AUC**.
- Both models performed better than the majority-class baseline. Logistic Regression achieved higher recall and F1-score, while Random Forest achieved slightly higher precision and ROC-AUC.
- Logistic Regression was selected as the preferred candidate for further screening-model investigation because of its higher recall, meaning it identified a greater proportion of PCOS-positive cases at the selected classification threshold.

**Limitations:** The dataset contains 541 records from a specific clinical source. The held-out test set contains 109 records, so performance estimates are subject to uncertainty. Logistic Regression's recall of 0.778 means that some PCOS-positive cases were still missed. The model is an introductory screening prototype, not a standalone medical diagnostic tool. Its generalizability to broader populations requires independent external validation.

## Repository Structure
- `scripts/` — Contains Python scripts for data cleaning, model training, evaluation, and figure generation.
- `PCOS_data_without_infertility.csv` — Original semicolon-delimited dataset containing 541 patient records and the PCOS target variable.
- `PCOS_data_cleaned.csv` — Dataset after initial data cleaning and standardization.
- `PCOS_data_screening.csv` — Processed dataset containing the selected non-invasive features used for model development.
- `figures/` — Contains the generated model evaluation visualizations:
  - `roc_curves.png` — ROC curves comparing Logistic Regression and Random Forest.
  - `confusion_matrix.png` — Logistic Regression confusion matrix.
  - `lr_feature_weights.png` — Visualization of the largest Logistic Regression feature coefficients.
  - `model_metrics.png` — Comparison of model performance metrics.
- `README.md` — Project overview, research question, methodology, results, limitations, and reproduction instructions.

## How to Reproduce the Analysis
1. Clone `https://github.com/EleonooraK/PCOS-PREDICT`.
2. Install Python and required data science packages (`pandas`, `numpy`, `scikit-learn`, `matplotlib`, and any additional libraries used in the notebooks).
3. Place `PCOS_data_without_infertility.csv` in the expected data path and run `main.py` or other raw data file with the same keys as the `PCOS_data_without_infertility.csv`.
