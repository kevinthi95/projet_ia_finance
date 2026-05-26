from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from src.config import RANDOM_STATE


def build_models() -> Dict[str, Pipeline]:
    """Create the supervised models used in the project."""
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        solver="lbfgs",
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=140,
                        max_depth=8,
                        min_samples_leaf=2,
                        class_weight="balanced_subsample",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "neural_network": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    MLPClassifier(
                        hidden_layer_sizes=(16, 8),
                        activation="relu",
                        solver="adam",
                        alpha=0.0005,
                        learning_rate_init=0.001,
                        max_iter=120,
                        early_stopping=True,
                        n_iter_no_change=10,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def fit_model(model: Pipeline, X_train, y_train):
    """Fit a model. On retire sample_weight pour le MLPClassifier car il ne le supporte pas."""
    # On entraîne le modèle normalement, sans lui passer de sample_weight
    model.fit(X_train, y_train)
    return model