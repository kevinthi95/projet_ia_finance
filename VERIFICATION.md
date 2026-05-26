# Verification globale

Verification effectuee sur cette version sans interface graphique.

## Commandes testees

```bash
python main.py
python predict_cli.py
python -m compileall -q src main.py predict_cli.py
```

## Resultats

- Entrainement complet termine sur les 5 horizons : 1year, 2year, 3year, 4year, 5year.
- Les 3 modeles supervises sont entraines pour chaque horizon : regression logistique, Random Forest, reseau de neurones simple.
- Les meilleurs modeles sont sauvegardes dans `models/`.
- Les metriques sont sauvegardees dans `outputs/reports/metrics_summary.csv`.
- Les graphiques sont sauvegardes dans `outputs/figures/`.
- La prediction exemple fonctionne avec `python predict_cli.py`.
- Les predictions sont sauvegardees dans `outputs/reports/predictions.csv`.
- Aucun fichier Streamlit n'est present dans cette version.

## Meilleur modele observe

Sur les 5 horizons, le meilleur modele sauvegarde est Random Forest.
