# This main script runs data preparation, model training, evaluation and figures

import pandas as pd
import cleaning
import model_training
import model_usage
import figure_creation

# Columns excluded from the non-invasive screening dataset
cols_to_drop = [
    # Ultrasound workup
    "Follicle No. (L)", "Follicle No. (R)",
    "Avg. F size (L) (mm)", "Avg. F size (R) (mm)",
    "Endometrium (mm)",

    # Blood and hormone lab workup
    "Hb(g/dl)", "I   beta-HCG(mIU/mL)",
    "II    beta-HCG(mIU/mL)", "FSH(mIU/mL)",
    "LH(mIU/mL)", "FSH/LH", "TSH (mIU/L)",
    "AMH(ng/mL)", "PRL(ng/mL)", "Vit D3 (ng/mL)",
    "PRG(ng/mL)", "RBS(mg/dl)",

    # IDs and other excluded columns
    "Sl. No", "Patient File No.", "Blood Group",
    "Pulse rate(bpm)", "RR (breaths/min)",
    "Marraige Status (Yrs)", "Pregnant(Y/N)",
    "No. of aborptions",

    # Lifestyle and symptom columns excluded from this version
    "Fast food (Y/N)", "Reg.Exercise(Y/N)"
]

# Dataset paths
cleaned_file = "../PCOS_data_cleaned.csv"
screening_file = "../PCOS_data_screening.csv"
uncleaned_file = "../PCOS_data_without_infertility.csv"

# Run this if the cleaning rules or excluded columns change
cleaning.clean_data(
     uncleaned_file, cleaned_file, screening_file, cols_to_drop
)

# Load screening dataset
df_screening = pd.read_csv(screening_file)

# Split data into training and test sets
X_tr, X_te, y_train, y_test = cleaning.split_data(df_screening)

# Cross-validation on training data
model_training.cross_validate_models(X_tr, y_train)

# Final model training and test evaluation
model_outputs = model_training.train_and_evaluate(
    X_tr, X_te, y_train, y_test
)

results_df = model_outputs["results_df"]

print("\n--- Model Evaluation Results ---")
print(results_df.to_string(index=False))

# Summarize prediction errors
lr_summary, lr_details = model_usage.summarize_errors(
    y_test,
    model_outputs["lr_pred"],
    prob=model_outputs["lr_prob"],
    model_name="Logistic Regression",
)

rf_summary, rf_details = model_usage.summarize_errors(
    y_test,
    model_outputs["rf_pred"],
    prob=model_outputs["rf_prob"],
    model_name="Random Forest",
)

print("\n--- Error Breakdown ---")
print(pd.DataFrame([lr_summary, rf_summary]).to_string(index=False))

# Plot model performance
figure_creation.plot_model_metrics(
    results_df,
    output_path="../figures/model_metrics.png",
)

# Plot Logistic Regression feature coefficients
feature_cols = [
    col for col in df_screening.columns
    if col != "PCOS (Y/N)"
]

figure_creation.plot_lr_feature_importance(
    model_outputs["lr_model"],
    feature_cols,
    top_n=12,
    output_path="../figures/lr_feature_weights.png",
)

# Plot ROC curves
figure_creation.plot_roc_curves(
    y_test,
    {
        "Logistic Regression": model_outputs["lr_prob"],
        "Random Forest": model_outputs["rf_prob"],
    },
    output_path="../figures/roc_curves.png",
)

# Plot Logistic Regression confusion matrix
figure_creation.plot_confusion_matrix(
    y_test,
    model_outputs["lr_pred"],
    model_name="Logistic Regression",
    output_path="../figures/confusion_matrix.png",
)

print("\nFigures saved in the figures folder.")
print("\n--- Run Complete ---")
