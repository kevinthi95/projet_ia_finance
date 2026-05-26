import pandas as pd
import joblib
import os
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

print("🚀 Lancement de l'entraînement Streamlit (Dynamique par Horizon)...")

# 1. Charger les données historiques
df = pd.read_csv("data/processed/bankruptcy_all.csv")

# 2. Définition du Top 5 exact pour chaque horizon (tiré de ton main.py)
top_features_per_horizon = {
    "1year": ['Attr27', 'Attr24', 'Attr13', 'Attr46', 'Attr26'],
    "2year": ['Attr27', 'Attr24', 'Attr46', 'Attr16', 'Attr5'],
    "3year": ['Attr24', 'Attr27', 'Attr16', 'Attr26', 'Attr46'],
    "4year": ['Attr24', 'Attr27', 'Attr46', 'Attr35', 'Attr13'],
    "5year": ['Attr35', 'Attr39', 'Attr41', 'Attr13', 'Attr42']
}

os.makedirs("models", exist_ok=True)

# 3. Boucle d'entraînement pour chaque horizon
for horizon, features in top_features_per_horizon.items():
    print(f"\n--- Entraînement pour {horizon} sur {features} ---")
    
    X = df[features]
    y = df['class']
    
    # Modèle Supervisé (Random Forest)
    pipeline_rf = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(n_estimators=100, max_depth=8, class_weight="balanced_subsample", random_state=42, n_jobs=-1))
    ])
    
    # Modèle Non-Supervisé (Isolation Forest)
    pipeline_if = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("anomaly_detector", IsolationForest(n_estimators=100, contamination=0.05, random_state=42, n_jobs=-1))
    ])
    
    pipeline_rf.fit(X, y)
    pipeline_if.fit(X)
    
    # Sauvegarde des modèles spécifiques
    joblib.dump(pipeline_rf, f"models/streamlit_rf_{horizon}.pkl")
    joblib.dump(pipeline_if, f"models/streamlit_if_{horizon}.pkl")

print("\n✅ Terminé ! 10 modèles hybrides ont été créés et sauvegardés.")