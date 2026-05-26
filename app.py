import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import joblib

st.set_page_config(page_title="Radar à Faillites IA", page_icon="📉", layout="wide")

st.title("📉 Radar à Faillites - Mode Credit Scoring")
st.markdown("Évaluation de la position de l'entreprise par rapport à l'historique du marché polonais.")

# ==========================================
# 0. DICTIONNAIRE DES VARIABLES (Info-bulles + Limites UX Métier)
# ==========================================
FEATURE_DICT = {
    'Attr5': {'name': 'Attr5 - Liquidité globale', 'help': 'Formule : [(Trésorerie + Créances - Dettes CT) / (Dépenses d\'exploitation - Amortissements)] * 365. Exprimé en jours.', 'ux_min': -200.0, 'ux_max': 365.0},
    'Attr13': {'name': 'Attr13 - Marge brute', 'help': 'Formule : (Bénéfice brut + Amortissements) / Ventes.', 'ux_min': -2.0, 'ux_max': 2.0},
    'Attr16': {'name': 'Attr16 - Solvabilité brute', 'help': 'Formule : (Bénéfice brut + Amortissements) / Total des dettes.', 'ux_min': -5.0, 'ux_max': 10.0},
    'Attr24': {'name': 'Attr24 - Rentabilité sur 3 ans', 'help': 'Formule : Bénéfice brut sur 3 ans / Total des actifs.', 'ux_min': -3.0, 'ux_max': 3.0},
    'Attr26': {'name': 'Attr26 - Solvabilité nette', 'help': 'Formule : (Bénéfice net + Amortissements) / Total des dettes.', 'ux_min': -5.0, 'ux_max': 10.0},
    'Attr27': {'name': 'Attr27 - Couverture des charges', 'help': 'Formule : Résultat d\'exploitation / Charges financières.', 'ux_min': -10.0, 'ux_max': 50.0},
    'Attr35': {'name': 'Attr35 - Rendement des actifs (ROA)', 'help': 'Formule : Résultat d\'exploitation / Total des actifs.', 'ux_min': -2.0, 'ux_max': 2.0},
    'Attr39': {'name': 'Attr39 - Rentabilité des ventes', 'help': 'Formule : Bénéfice sur les ventes / Ventes.', 'ux_min': -2.0, 'ux_max': 2.0},
    'Attr41': {'name': 'Attr41 - Poids de la dette', 'help': 'Formule : Total des dettes / Cash-flow opérationnel annuel.', 'ux_min': -2.0, 'ux_max': 20.0},
    'Attr42': {'name': 'Attr42 - Marge opérationnelle', 'help': 'Formule : Résultat d\'exploitation / Ventes.', 'ux_min': -2.0, 'ux_max': 2.0},
    'Attr46': {'name': 'Attr46 - Ratio de trésorerie (Quick Ratio)', 'help': 'Formule : (Actifs circulants - Stocks) / Dettes à court terme.', 'ux_min': 0.0, 'ux_max': 20.0}
}

TOP_FEATURES_MAP = {
    "1year": ['Attr27', 'Attr24', 'Attr13', 'Attr46', 'Attr26'],
    "2year": ['Attr27', 'Attr24', 'Attr46', 'Attr16', 'Attr5'],
    "3year": ['Attr24', 'Attr27', 'Attr16', 'Attr26', 'Attr46'],
    "4year": ['Attr24', 'Attr27', 'Attr46', 'Attr35', 'Attr13'],
    "5year": ['Attr35', 'Attr39', 'Attr41', 'Attr13', 'Attr42']
}

@st.cache_data
def load_data():
    try: 
        return pd.read_csv("data/processed/bankruptcy_all.csv")
    except: 
        return None

df_market = load_data()

# ==========================================
# 1. SÉLECTION HORIZON & CHARGEMENT
# ==========================================
horizon = st.selectbox("Choisir l'horizon de prévision :", ["1year", "2year", "3year", "4year", "5year"])
current_features = TOP_FEATURES_MAP[horizon]

try:
    model_rf = joblib.load(f"models/streamlit_rf_{horizon}.pkl")
    model_if = joblib.load(f"models/streamlit_if_{horizon}.pkl")
except Exception as e:
    st.error(f"Modèles introuvables pour {horizon}. Lance python train_streamlit.py")
    st.stop()

# ==========================================
# 2. GÉNÉRATION DES CURSEURS (SÉCURISÉE)
# ==========================================
st.sidebar.header(f"Ratios (Horizon {horizon})")
user_inputs = {}

for attr in current_features:
    config = FEATURE_DICT.get(attr, {})
    display_name = config.get('name', attr)
    help_text = config.get('help', "Ratio financier.")
    
    # Limites de sécurité métier
    ux_min = config.get('ux_min', -10.0)
    ux_max = config.get('ux_max', 10.0)

    if df_market is not None and attr in df_market.columns:
        # Recherche des extrêmes historiques (1% et 99%)
        val_min_data = float(df_market[attr].quantile(0.01))
        val_max_data = float(df_market[attr].quantile(0.99))
        
        # Clipping intelligent : bloquer les valeurs absurdes sans brider la réalité
        min_val = max(val_min_data, ux_min)
        max_val = min(val_max_data, ux_max)
        mean_val = float(df_market[attr].median())
        
        # Sécurisation de la valeur par défaut pour qu'elle reste dans les bornes
        mean_val = max(min_val, min(max_val, mean_val))
    else:
        min_val, max_val, mean_val = ux_min, ux_max, 0.0
        
    step_val = (max_val - min_val) / 100
    
    user_inputs[attr] = st.sidebar.slider(
        display_name, 
        min_value=float(np.round(min_val, 2)), 
        max_value=float(np.round(max_val, 2)), 
        value=float(np.round(mean_val, 2)), 
        step=float(np.round(step_val, 3)),
        help=help_text
    )

X_new = pd.DataFrame([user_inputs])

# ==========================================
# 3. CALCUL DU PERCENTILE (LE CLASSEMENT)
# ==========================================
user_score_brut = model_rf.predict_proba(X_new)[0][1]
is_anomaly = model_if.predict(X_new)[0]

# Scoring global de tout le marché historique pour créer le classement
@st.cache_data
def get_historical_scores(horizon_name, _model, _df, features):
    if _df is not None:
        return _model.predict_proba(_df[features])[:, 1]
    return np.array([0.5])

historique = get_historical_scores(horizon, model_rf, df_market, current_features)

# Le Percentile : Pourcentage d'entreprises historiques ayant un score de risque inférieur au profil utilisateur
percentile_risque = (historique < user_score_brut).mean() * 100

# ==========================================
# 4. AFFICHAGE (CREDIT SCORING)
# ==========================================
if is_anomaly == -1:
    st.error("⚠️ **ALERTE ISOLATION FOREST :** Profil financier atypique. Cette entreprise s'éloigne drastiquement des normes comptables polonaises.")
else:
    st.success("✅ **CONFORMITÉ :** Structure de bilan standardisée.")

st.subheader(f"Positionnement du Risque ({horizon})")

if percentile_risque < 50: couleur, statut = "green", "Risque Faible (Top 50%)"
elif percentile_risque < 85: couleur, statut = "orange", "Risque Élevé (Sous surveillance)"
else: couleur, statut = "red", "Danger Critique (Pire 15%)"

col1, col2 = st.columns([1, 2])

with col1:
    st.markdown(f"### Diagnostic : **:{couleur}[{statut}]**")
    
    st.info(f"**Ce profil a un risque de faillite supérieur à {percentile_risque:.1f}% des entreprises polonaises.**")
    
    st.write("*Ce score représente le centile de risque (Percentile Rank). Plus il s'approche de 100%, plus la probabilité de défaut est imminente par rapport à l'historique du marché.*")

with col2:
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = percentile_risque,
        title = {'text': "Centile de Risque"},
        number = {'suffix': "%"},
        gauge = {
            'axis': {'range': [0, 100]},
            'bar': {'color': couleur},
            'steps': [
                {'range': [0, 50], 'color': "rgba(0, 255, 0, 0.1)"},
                {'range': [50, 85], 'color': "rgba(255, 165, 0, 0.1)"},
                {'range': [85, 100], 'color': "rgba(255, 0, 0, 0.1)"}],
            'threshold': {
                'line': {'color': "black", 'width': 3},
                'thickness': 0.75,
                'value': 85 # Ligne noire symbolisant la zone critique
            }
        }
    ))
    fig.update_layout(height=280, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig, use_container_width=True)