# This file is for figure design
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

# Strong choice for poster
def plot_roc_curves(y_true, probs_by_model,
                    output_path="figures/roc_curves.png"):
  """Plot ROC curves for probability-based models."""
  y_arr = np.asarray(y_true, dtype=int)

  if len(np.unique(y_arr)) != 2:
    raise ValueError("ROC curves require both classes in y_true.")

  fig, ax = plt.subplots(figsize=(7.5, 5.5))

  for name, prob in probs_by_model.items():
    if prob is None:
      continue

    prob_arr = np.asarray(prob, dtype=float)

    if len(prob_arr) != len(y_arr):
      raise ValueError(f"Prediction length mismatch for {name}.")

    fpr, tpr, _ = roc_curve(y_arr, prob_arr)
    auc_val = roc_auc_score(y_arr, prob_arr)

    ax.plot(fpr, tpr, linewidth=2,
            label=f"{name} (AUC = {auc_val:.3f})")

  ax.plot([0, 1], [0, 1], "--", color="gray",
          linewidth=1, label="Random Chance")

  ax.set_title("ROC Curves on Held-Out Test Set")
  ax.set_xlabel("False Positive Rate (1 - Specificity)")
  ax.set_ylabel("True Positive Rate (Sensitivity)")
  ax.set_xlim(0, 1)
  ax.set_ylim(0, 1.03)
  ax.legend(loc="lower right")
  ax.grid(True, linestyle="--", alpha=0.4)

  plt.tight_layout()
  out_file = Path(output_path)
  out_file.parent.mkdir(parents=True, exist_ok=True)
  plt.savefig(out_file, dpi=300, bbox_inches="tight")
  plt.close(fig)

  return str(out_file)

# Strong choice for poster
def plot_confusion_matrix(y_true, pred,
                          model_name="Logistic Regression",
                          output_path="figures/confusion_matrix.png"):
  """Plot a confusion matrix for model evaluation."""
  from sklearn.metrics import confusion_matrix

  if len(y_true) != len(pred):
    raise ValueError("y_true and pred must have the same length.")

  cm = confusion_matrix(y_true, pred, labels=[0, 1])

  fig, ax = plt.subplots(figsize=(6, 5))
  image = ax.imshow(cm, cmap="Blues")
  fig.colorbar(image, ax=ax, label="Number of records")

  ax.set_xticks([0, 1])
  ax.set_yticks([0, 1])
  ax.set_xticklabels(["No PCOS", "PCOS"])
  ax.set_yticklabels(["No PCOS", "PCOS"])
  ax.set_xlabel("Predicted class")
  ax.set_ylabel("Actual class")
  ax.set_title(f"Confusion Matrix - {model_name}")

  for i in range(2):
    for j in range(2):
      ax.text(j, i, str(cm[i, j]),
              ha="center", va="center", color="black")

  plt.tight_layout()
  out_file = Path(output_path)
  out_file.parent.mkdir(parents=True, exist_ok=True)
  plt.savefig(out_file, dpi=300, bbox_inches="tight")
  plt.close(fig)

  return str(out_file)


# Optional figure
def plot_lr_feature_importance(
    lr_model,
    feature_names,
    top_n=12,
    output_path="figures/lr_feature_weights.png",
):
  """Plot top standardized Logistic Regression coefficients by magnitude."""
  if not hasattr(lr_model.named_steps["model"], "coef_"):
    raise ValueError("The pipeline must contain a fitted Logistic Regression model.")

  coefs = pd.Series(
    np.asarray(lr_model.named_steps["model"].coef_[0], dtype=float),
    index=list(feature_names)
  )
  top_coefs = coefs.reindex(coefs.abs().sort_values(ascending=False).head(top_n).index)
  top_coefs = top_coefs.sort_values()  # smallest at bottom, largest at top

  colors = ["#c0392b" if val > 0 else "#2980b9" for val in top_coefs.values]

  fig, ax = plt.subplots(figsize=(8.5, 5.5))
  ax.barh(top_coefs.index, top_coefs.values, color=colors)
  ax.axvline(0, color="black", linewidth=1)

  ax.set_title(
    f"Features with Largest Logistic Regression Coefficients"
  )
  ax.set_xlabel("Standardized Logistic Regression Coefficient")
  ax.grid(axis="x", linestyle="--", alpha=0.4)

  for idx, val in enumerate(top_coefs.values):
    offset = 0.02 if val >= 0 else -0.02
    ha = "left" if val >= 0 else "right"
    ax.text(val + offset, idx, f"{val:+.2f}", va="center", ha=ha, fontsize=8.5)

  plt.tight_layout()
  out_file = Path(output_path)
  out_file.parent.mkdir(parents=True, exist_ok=True)
  plt.savefig(out_file, dpi=300, bbox_inches="tight")
  plt.close(fig)
  return str(out_file)

# Supporting figure
def plot_model_metrics(results_df, output_path="figures/model_metrics.png"):
  """Plot test-set metrics across models."""
  metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]
  available_metrics = [
    m for m in metrics
    if m in results_df.columns and results_df[m].notna().any()
  ]

  plot_df = results_df.set_index("Model")[available_metrics]

  fig, ax = plt.subplots(figsize=(8, 5))
  plot_df.plot(kind="bar", ax=ax)

  ax.set_title("Model Performance on Test Set")
  ax.set_ylabel("Score")
  ax.set_xlabel("")
  ax.set_ylim(0, 1)
  ax.tick_params(axis="x", rotation=0)
  ax.legend(title="Metric")
  ax.grid(axis="y", linestyle="--", alpha=0.4)

  plt.tight_layout()
  out_file = Path(output_path)
  out_file.parent.mkdir(parents=True, exist_ok=True)
  plt.savefig(out_file, dpi=300, bbox_inches="tight")
  plt.close(fig)

  return str(out_file)
