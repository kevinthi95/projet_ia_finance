from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src.config import FEATURE_SELECTION_TOP_N, RANDOM_STATE


@dataclass
class FeatureSelectionResult:
    selected_features: list[str]
    importances: pd.DataFrame


def select_features_with_random_forest(X_train: pd.DataFrame, y_train: pd.Series) -> FeatureSelectionResult:
    """Select the most relevant financial ratios using a Random Forest."""
    selector_model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=90,
                    max_depth=7,
                    random_state=RANDOM_STATE,
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                ),
            ),
        ]
    )
    selector_model.fit(X_train, y_train)

    classifier = selector_model.named_steps["classifier"]
    importances = pd.DataFrame(
        {
            "feature": X_train.columns,
            "importance": classifier.feature_importances_,
        }
    ).sort_values("importance", ascending=False)

    selected = importances.head(FEATURE_SELECTION_TOP_N)["feature"].tolist()
    return FeatureSelectionResult(selected_features=selected, importances=importances)
