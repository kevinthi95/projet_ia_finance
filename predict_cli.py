from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.config import PROCESSED_DATA_DIR, REPORTS_DIR
from src.predict import predict_all_horizons
from src.preprocessing import get_feature_columns


def load_input_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Fichier CSV introuvable : {path}")

    df = pd.read_csv(path)
    feature_cols = get_feature_columns(df)
    if not feature_cols:
        raise ValueError("Le fichier CSV doit contenir des colonnes Attr1, Attr2, ..., Attr64.")

    return df[feature_cols]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predire le risque de faillite a 1, 2, 3, 4 et 5 ans a partir d'un fichier CSV."
    )
    parser.add_argument(
        "--input",
        type=str,
        default=str(PROCESSED_DATA_DIR / "sample_companies.csv"),
        help="Chemin vers un CSV contenant les colonnes Attr1 a Attr64. Par defaut : data/processed/sample_companies.csv",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(REPORTS_DIR / "predictions.csv"),
        help="Chemin de sortie du fichier de predictions.",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=5,
        help="Nombre de lignes a afficher dans le terminal.",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    X = load_input_csv(input_path)
    predictions = predict_all_horizons(X)
    predictions.to_csv(output_path, index=False)

    print("\n===== Predictions terminees =====")
    print(f"Fichier d'entree : {input_path}")
    print(f"Nombre d'entreprises analysees : {len(X)}")
    print(f"Resultats sauvegardes : {output_path}")
    print("\nApercu :")
    print(predictions.head(args.rows).to_string(index=False))


if __name__ == "__main__":
    main()
