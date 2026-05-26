from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import (
    MODELS_DIR,
    REPORTS_DIR,
    MODEL_SELECTION_METRIC,
    TOP_FEATURES_DISPLAY,
)
from src.data_loader import load_all_datasets, merge_datasets, save_processed_dataset, save_sample_companies
from src.preprocessing import split_features_target, train_test_split_stratified
from src.feature_selection import select_features_with_random_forest
from src.train import build_models, fit_model
from src.evaluate import (
    evaluate_model,
    save_confusion_matrix,
    save_roc_curve,
    save_feature_importance,
    save_model_comparison,
)
from src.variable_dictionary import describe_feature


def train_horizon(horizon: str, df: pd.DataFrame) -> list[dict]:
    print(f"\n===== Entrainement horizon : {horizon} =====")
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split_stratified(X, y)

    selection = select_features_with_random_forest(X_train, y_train)
    selected_features = selection.selected_features
    X_train_selected = X_train[selected_features]
    X_test_selected = X_test[selected_features]

    save_feature_importance(selection.importances, horizon)

    # ==========================================
    # GENERATION DU GRAPHIQUE DE PARETO (STYLE CLIPART)
    # ==========================================
    plt.figure(figsize=(10, 6))
    sns.set_style("white")

    # On prend le top 20 pour bien voir la chute
    top_n = min(20, len(selection.importances))
    df_plot = selection.importances.head(top_n)

    # Couleurs : Rouge uni pour le Top 5, Gris clair pour le reste (Esthétique Clipart)
    couleurs = ['#e74c3c'] * min(5, top_n) + ['#bdc3c7'] * max(0, top_n - 5)

    plt.bar(df_plot['feature'], df_plot['importance'], 
            color=couleurs, edgecolor='black', linewidth=1.5)

    plt.title(f"Chute de l'Importance des Ratios ({horizon})", 
              fontsize=16, fontweight='bold', pad=20)
    plt.xticks(rotation=45, ha='right', fontsize=11)
    plt.ylabel("Pouvoir de décision (Gini)", fontsize=12, fontweight='bold')

    # Ligne de démarcation
    if top_n > 5:
        plt.axvline(x=4.5, color='black', linestyle='--', linewidth=2.5)
        plt.text(5.2, df_plot['importance'].max() * 0.8, 
                 "← Le Top 5 capte l'essentiel du signal\n(Variables conservées pour le Radar)", 
                 fontsize=12, color='black', fontweight='bold',
                 bbox=dict(facecolor='white', edgecolor='black', boxstyle='round,pad=0.5'))

    sns.despine()
    plt.tight_layout()
    pareto_path = REPORTS_DIR / f"pareto_clipart_{horizon}.png"
    plt.savefig(pareto_path, dpi=300, transparent=True)
    plt.close()
    print(f"Graphique Pareto genere : {pareto_path}")
    # ==========================================

    print(f"Variables selectionnees : {len(selected_features)}")
    print("Top variables :")
    for feature in selection.importances.head(TOP_FEATURES_DISPLAY)["feature"]:
        print(f"- {describe_feature(feature)}")

    models = build_models()
    metrics_rows = []
    trained_models = {}

    for model_name, model in models.items():
        print(f"Entrainement modele : {model_name}")
        trained_model = fit_model(model, X_train_selected, y_train)
        trained_models[model_name] = trained_model

        metrics = evaluate_model(trained_model, X_test_selected, y_test)
        save_confusion_matrix(trained_model, X_test_selected, y_test, horizon, model_name)
        save_roc_curve(trained_model, X_test_selected, y_test, horizon, model_name)

        row = {
            "horizon": horizon,
            "model": model_name,
            "accuracy": metrics["accuracy"],
            "precision_bankrupt": metrics["precision_bankrupt"],
            "recall_bankrupt": metrics["recall_bankrupt"],
            "f1_bankrupt": metrics["f1_bankrupt"],
            "auc": metrics["auc"],
        }
        metrics_rows.append(row)
        print(
            f"{model_name} | F1 faillite={row['f1_bankrupt']:.3f} | "
            f"Recall faillite={row['recall_bankrupt']:.3f} | AUC={row['auc']:.3f}"
        )

    metrics_df = pd.DataFrame(metrics_rows)
    best_row = metrics_df.sort_values(
        by=[MODEL_SELECTION_METRIC, "recall_bankrupt", "auc"], ascending=False
    ).iloc[0]
    best_model_name = best_row["model"]
    best_model = trained_models[best_model_name]

    bundle = {
        "horizon": horizon,
        "model_name": best_model_name,
        "model": best_model,
        "selected_features": selected_features,
        "feature_importances": selection.importances,
        "metrics": best_row.to_dict(),
    }

    model_path = MODELS_DIR / f"best_model_{horizon}.pkl"
    joblib.dump(bundle, model_path)
    print(f"Meilleur modele {horizon} : {best_model_name} sauvegarde dans {model_path}")

    features_path = REPORTS_DIR / f"selected_features_{horizon}.json"
    features_path.write_text(json.dumps(selected_features, indent=2), encoding="utf-8")

    return metrics_rows


def main():
    print("Chargement des donnees...")
    datasets = load_all_datasets()
    merged = merge_datasets(datasets)
    processed_path = save_processed_dataset(merged)
    sample_path = save_sample_companies(merged)

    print(f"Dataset fusionne sauvegarde : {processed_path}")
    print(f"Exemples de prediction sauvegardes : {sample_path}")
    print(f"Nombre total de lignes : {len(merged)}")
    print(f"Nombre total de variables : {len([c for c in merged.columns if c.startswith('Attr')])}")

    all_metrics = []
    for horizon, df in datasets.items():
        all_metrics.extend(train_horizon(horizon, df))

    metrics_df = pd.DataFrame(all_metrics)
    metrics_path = REPORTS_DIR / "metrics_summary.csv"
    metrics_df.to_csv(metrics_path, index=False)
    save_model_comparison(metrics_df)

    print("\n===== Entrainement termine =====")
    print(f"Metrics sauvegardees : {metrics_path}")
    print("Prediction exemple : python predict_cli.py")


if __name__ == "__main__":
    main()