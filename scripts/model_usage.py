# This script evaluates and analyzes predictions and errors

import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def summarize_errors(y_true, pred, prob=None,  model_name="Model"):
    """Count TP, TN, FP and FN and return prediction details."""
    y_arr = np.asarray(y_true, dtype=int)
    pred_arr = np.asarray(pred, dtype=int)

    if len(y_arr) != len(pred_arr):
        raise ValueError("y_true and pred must have the same length.")

    tn, fp, fn, tp = confusion_matrix(y_arr, pred_arr, labels=[0, 1]).ravel()
    summary = {
        "Model": model_name,
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "Precision": round(float(precision_score(y_arr, pred_arr, zero_division=0)), 3),
        "Recall": round(float(recall_score(y_arr, pred_arr, zero_division=0)), 3),
        "F1": round(float(f1_score(y_arr, pred_arr, zero_division=0)), 3),
    }

    fp_mask = (y_arr == 0) & (pred_arr == 1)
    fn_mask = (y_arr == 1) & (pred_arr == 0)

    error_type = np.where(
        fp_mask, "false_positive", np.where(fn_mask, "false_negative", "correct")
    )

    details = pd.DataFrame({
        "y_true": y_arr,
        "pred": pred_arr,
        "error_type": error_type,
    })
    if prob is not None:
        prob_arr = np.asarray(prob, dtype=float).round(4)

        if len(prob_arr) != len(y_arr):
            raise ValueError("prob and y_true must have the same length.")

        details["prob"] = prob_arr.round(4)

    return summary, details


def evaluate_thresholds(y_true, prob, thresholds=(0.3, 0.4, 0.5, 0.6, 0.7)):
    """Compares classification metrics at different probability thresholds."""
    y_arr = np.asarray(y_true, dtype=int)
    prob_arr = np.asarray(prob, dtype=float)

    if len(y_arr) != len(prob_arr):
        raise ValueError("y_true and prob must have the same length.")

    rows = []

    for t in thresholds:
        pred_t = (prob_arr >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_arr, pred_t, labels=[0, 1]).ravel()
        rows.append({
            "Threshold": round(float(t), 2),
            "Precision": round(float(precision_score(y_arr, pred_t, zero_division=0)), 3),
            "Recall": round(float(recall_score(y_arr, pred_t, zero_division=0)), 3),
            "F1": round(float(f1_score(y_arr, pred_t, zero_division=0)), 3),
            "FP": int(fp),
            "FN": int(fn),
        })

    return pd.DataFrame(rows)

def select_threshold_for_recall(
    y_true, prob, min_recall=0.80, thresholds=None
):
  """Select the highest threshold that reaches the requested recall."""
  y_arr = np.asarray(y_true, dtype=int)
  prob_arr = np.asarray(prob, dtype=float)

  if len(y_arr) != len(prob_arr):
      raise ValueError("y_true and prob must have the same length.")

  if thresholds is None:
      thresholds = np.linspace(0.05, 0.90, 171)

  candidates = []
  all_rows = []

  for t in thresholds:
      pred_t = (prob_arr >= t).astype(int)

      tn, fp, fn, tp = confusion_matrix(
          y_arr, pred_t, labels=[0, 1]
      ).ravel()

      rec = float(recall_score(y_arr, pred_t, zero_division=0))
      prec = float(precision_score(y_arr, pred_t, zero_division=0))
      f1 = float(f1_score(y_arr, pred_t, zero_division=0))

      row = {
          "Threshold": round(float(t), 3),
          "Precision": round(prec, 3),
          "Recall": round(rec, 3),
          "F1": round(f1, 3),
          "FP": int(fp),
          "FN": int(fn),
      }

      all_rows.append(row)

      if rec >= min_recall:
          candidates.append(row)

  if candidates:
      best = max(
          candidates,
          key=lambda r: (r["Threshold"], r["F1"])
      )
  else:
      best = max(
          all_rows,
          key=lambda r: (r["Recall"], r["F1"])
      )

  return best, pd.DataFrame(all_rows)
