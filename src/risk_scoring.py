from __future__ import annotations

from src.config import RISK_THRESHOLDS


def risk_label(probability: float) -> str:
    if probability < RISK_THRESHOLDS["low"]:
        return "Faible risque"
    if probability < RISK_THRESHOLDS["medium"]:
        return "Risque moyen"
    return "Risque eleve"


def risk_comment(probability: float) -> str:
    label = risk_label(probability)
    percentage = probability * 100
    if label == "Faible risque":
        return f"{percentage:.1f}% - profil globalement stable selon le modele."
    if label == "Risque moyen":
        return f"{percentage:.1f}% - entreprise a surveiller, analyse complementaire recommandee."
    return f"{percentage:.1f}% - profil fragile, vigilance forte recommandee."
