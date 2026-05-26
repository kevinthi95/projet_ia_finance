from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
)

from src.config import FIGURES_DIR, POSITIVE_CLASS, TOP_FEATURES_DISPLAY
from src.variable_dictionary import describe_feature


def evaluate_model(model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
    else:
        y_proba = y_pred

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_bankrupt": precision_score(y_test, y_pred, pos_label=POSITIVE_CLASS, zero_division=0),
        "recall_bankrupt": recall_score(y_test, y_pred, pos_label=POSITIVE_CLASS, zero_division=0),
        "f1_bankrupt": f1_score(y_test, y_pred, pos_label=POSITIVE_CLASS, zero_division=0),
        "auc": roc_auc_score(y_test, y_proba),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
    }


def save_confusion_matrix(model, X_test, y_test, horizon: str, model_name: str) -> str:
    y_pred = model.predict(X_test)
    display = ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        display_labels=["Non faillite", "Faillite"],
        values_format="d",
    )
    display.ax_.set_title(f"Matrice de confusion - {horizon} - {model_name}")
    output_path = FIGURES_DIR / f"confusion_matrix_{horizon}_{model_name}.png"
    plt.tight_layout()
    plt.savefig(output_path, dpi=140)
    plt.close()
    return str(output_path)


def save_roc_curve(model, X_test, y_test, horizon: str, model_name: str) -> str:
    RocCurveDisplay.from_estimator(model, X_test, y_test)
    plt.title(f"Courbe ROC - {horizon} - {model_name}")
    output_path = FIGURES_DIR / f"roc_curve_{horizon}_{model_name}.png"
    plt.tight_layout()
    plt.savefig(output_path, dpi=140)
    plt.close()
    return str(output_path)


def save_feature_importance(importances: pd.DataFrame, horizon: str) -> str:
    top = importances.head(TOP_FEATURES_DISPLAY).copy()
    top["label"] = top["feature"].apply(describe_feature)

    plt.figure(figsize=(10, 5))
    plt.barh(top["label"][::-1], top["importance"][::-1])
    plt.title(f"Top {TOP_FEATURES_DISPLAY} variables importantes - {horizon}")
    plt.xlabel("Importance")
    plt.tight_layout()

    output_path = FIGURES_DIR / f"feature_importance_{horizon}.png"
    plt.savefig(output_path, dpi=140)
    plt.close()
    return str(output_path)


def save_model_comparison(metrics_df: pd.DataFrame) -> str:
    summary = metrics_df.copy()
    summary["label"] = summary["horizon"] + " - " + summary["model"]
    summary = summary.sort_values("f1_bankrupt", ascending=True)

    plt.figure(figsize=(12, max(5, len(summary) * 0.35)))
    plt.barh(summary["label"], summary["f1_bankrupt"])
    plt.title("Comparaison des modeles - F1-score classe faillite")
    plt.xlabel("F1-score faillite")
    plt.tight_layout()

    output_path = FIGURES_DIR / "model_comparison_f1.png"
    plt.savefig(output_path, dpi=140)
    plt.close()
    return str(output_path)
