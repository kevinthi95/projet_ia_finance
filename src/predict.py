from __future__ import annotations

from pathlib import Path
from typing import Dict, Any

import joblib
import pandas as pd

from src.config import MODELS_DIR
from src.risk_scoring import risk_label, risk_comment
from src.variable_dictionary import describe_feature


def load_model_bundle(horizon: str) -> Dict[str, Any]:
    path = MODELS_DIR / f"best_model_{horizon}.pkl"
    if not path.exists():
        raise FileNotFoundError(
            f"Modele introuvable : {path}. Lancez d'abord python main.py"
        )
    return joblib.load(path)


def predict_one_horizon(bundle: Dict[str, Any], X: pd.DataFrame) -> pd.DataFrame:
    model = bundle["model"]
    selected_features = bundle["selected_features"]
    horizon = bundle["horizon"]
    model_name = bundle["model_name"]

    missing_features = [col for col in selected_features if col not in X.columns]
    if missing_features:
        raise ValueError(f"Variables manquantes pour la prediction : {missing_features}")

    X_selected = X[selected_features]
    probabilities = model.predict_proba(X_selected)[:, 1]
    predictions = model.predict(X_selected)

    return pd.DataFrame(
        {
            "input_row": list(X.index),
            "horizon": horizon,
            "model": model_name,
            "risk_probability": probabilities,
            "risk_percent": probabilities * 100,
            "prediction": predictions,
            "risk_level": [risk_label(p) for p in probabilities],
            "comment": [risk_comment(p) for p in probabilities],
        }
    )


def predict_all_horizons(X: pd.DataFrame) -> pd.DataFrame:
    results = []
    for horizon in ["1year", "2year", "3year", "4year", "5year"]:
        bundle = load_model_bundle(horizon)
        results.append(predict_one_horizon(bundle, X))
    return pd.concat(results, ignore_index=True)


def get_top_features_for_horizon(horizon: str, top_n: int = 5) -> pd.DataFrame:
    bundle = load_model_bundle(horizon)
    importances = bundle["feature_importances"].head(top_n).copy()
    importances["description"] = importances["feature"].apply(describe_feature)
    return importances
