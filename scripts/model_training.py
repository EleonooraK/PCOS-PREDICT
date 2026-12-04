# This script trains the models and computes evaluation metrics
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_validate

def compute_metrics(y_true, pred, prob=None):
  """Compute standard classification metrics for a single set of predictions."""

  roc_auc = (
      roc_auc_score(y_true, prob)
      if prob is not None and len(np.unique(y_true)) == 2
      else np.nan
  )

  return {
      "Accuracy": round(float(accuracy_score(y_true, pred)), 3),
      "Precision": round(float(precision_score(y_true, pred, zero_division=0)), 3),
      "Recall": round(float(recall_score(y_true, pred, zero_division=0)), 3),
      "F1": round(float(f1_score(y_true, pred, zero_division=0)), 3),
      "ROC_AUC": round(float(roc_auc), 3) if not np.isnan(roc_auc) else np.nan,
  }


def train_and_evaluate(X_tr, X_te, y_train, y_test, random_state=42):
  """Fit baseline, Logistic Regression, and Random Forest once and return models and results."""

  estimators = {
      "Majority Baseline": DummyClassifier(strategy="most_frequent"),

      "Logistic Regression": create_model_pipeline(
          LogisticRegression(
              max_iter=1000,
              random_state=random_state,
              class_weight="balanced"
          )
      ),

      "Random Forest": create_model_pipeline(
          RandomForestClassifier(
              n_estimators=200,
              random_state=random_state,
              class_weight="balanced"
          )
      )
  }

  fitted_models = {}
  predictions = {}
  rows = []

  for name, clf in estimators.items():
    clf.fit(X_tr, y_train)

    pred = clf.predict(X_te)
    prob = clf.predict_proba(X_te)[:, 1] if hasattr(clf, "predict_proba") else None

    fitted_models[name] = clf
    predictions[name] = {"pred": pred, "prob": prob}

    metrics = compute_metrics(y_test, pred, prob)
    rows.append({"Model": name, **metrics})

  results_df = pd.DataFrame(rows)

  return {
      "models": fitted_models,
      "predictions": predictions,
      "results_df": results_df,
      "lr_model": fitted_models["Logistic Regression"],
      "rf_model": fitted_models["Random Forest"],
      "base_pred": predictions["Majority Baseline"]["pred"],
      "lr_pred": predictions["Logistic Regression"]["pred"],
      "lr_prob": predictions["Logistic Regression"]["prob"],
      "rf_pred": predictions["Random Forest"]["pred"],
      "rf_prob": predictions["Random Forest"]["prob"],
  }

def create_model_pipeline(model):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", model)
    ])

def cross_validate_models(X_train, y_train, random_state=42):
    estimators = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=random_state,
            class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=random_state,
            class_weight="balanced"
        )
    }

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=random_state
    )

    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]

    for name, model in estimators.items():
        pipeline = create_model_pipeline(model)

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring
        )

        # Print individual fold recall scores
        print("\nRecall scores:", scores["test_recall"])
        print(f"{name} - 5-Fold Cross-Validation")

        for metric in scoring:
            values = scores[f"test_{metric}"]
            print(
                f"{metric}: {values.mean():.3f} "
                f"(+/- {values.std():.3f})"
            )