# Prediction du risque de faillite d'entreprise

Projet etudiant d'IA / Machine Learning applique a la finance.

## Objectif

Repondre a la question :

> Peut-on predire si une entreprise risque de faire faillite a partir de ses ratios financiers ?

Le projet utilise le dataset **Polish Companies Bankruptcy** avec 5 horizons temporels :

- `1year.arff` : prediction a 1 an
- `2year.arff` : prediction a 2 ans
- `3year.arff` : prediction a 3 ans
- `4year.arff` : prediction a 4 ans
- `5year.arff` : prediction a 5 ans

La sortie finale donne :

- une prediction faillite / non-faillite ;
- un score de risque en pourcentage ;
- un niveau de risque : faible, moyen ou eleve ;
- les variables financieres les plus importantes ;
- des metriques et graphiques d'evaluation.

## Modeles utilises

Trois modeles supervises sont entraines pour chaque horizon :

1. Regression logistique
2. Random Forest
3. Reseau de neurones simple avec `MLPClassifier`

Le meilleur modele est selectionne selon le F1-score de la classe faillite, avec le recall et l'AUC comme criteres complementaires.

## Pourquoi du supervise ?

Le dataset contient deja la variable cible :

- `0` : entreprise non faillie
- `1` : entreprise faillie

Le probleme est donc une classification supervisee. Le non-supervise pourra etre ajoute plus tard comme complement pour detecter des entreprises atypiques, mais il n'est pas inclus dans cette version.

## Structure du projet

```text
bankruptcy_ai_project_supervised_clean/
|
|-- data/
|   |-- raw/                 # fichiers ARFF d'origine
|   |-- processed/           # dataset fusionne et exemples CSV
|
|-- models/                  # meilleurs modeles sauvegardes par horizon
|
|-- outputs/
|   |-- figures/             # matrices, courbes ROC, importances
|   |-- reports/             # metriques, variables selectionnees, predictions
|
|-- src/
|   |-- config.py
|   |-- data_loader.py
|   |-- preprocessing.py
|   |-- feature_selection.py
|   |-- train.py
|   |-- evaluate.py
|   |-- predict.py
|   |-- risk_scoring.py
|   |-- variable_dictionary.py
|
|-- main.py                  # entraine tous les modeles
|-- predict_cli.py           # lance une prediction depuis un CSV
|-- requirements.txt
|-- README.md
```

## Installation

### 1. Creer un environnement virtuel

Windows :

```bash
py -3.11 -m venv .venv
.venv\Scripts\activate
```

Mac / Linux :

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### 2. Installer les dependances

```bash
pip install -r requirements.txt
```

## Lancer l'entrainement complet

```bash
python main.py
```

Cette commande :

- charge les fichiers ARFF ;
- fusionne les donnees ;
- nettoie les valeurs manquantes par mediane ;
- selectionne les variables importantes avec Random Forest ;
- entraine les 3 modeles supervises ;
- calcule les metriques ;
- sauvegarde les meilleurs modeles ;
- genere les graphiques.

## Lancer une prediction exemple

```bash
python predict_cli.py
```

Par defaut, cette commande utilise :

```text
data/processed/sample_companies.csv
```

et sauvegarde les resultats dans :

```text
outputs/reports/predictions.csv
```

## Lancer une prediction sur un autre CSV

Le fichier CSV doit contenir les colonnes `Attr1` a `Attr64`.

```bash
python predict_cli.py --input chemin/vers/fichier.csv --output outputs/reports/mes_predictions.csv
```

## Metriques calculees

Pour chaque modele et chaque horizon :

- accuracy ;
- precision sur la classe faillite ;
- recall sur la classe faillite ;
- F1-score sur la classe faillite ;
- AUC ;
- matrice de confusion ;
- courbe ROC.

## Point important sur l'accuracy

Le dataset est desequilibre : il contient beaucoup plus d'entreprises non faillies que faillies.

Donc l'accuracy seule ne suffit pas. Le projet privilegie surtout :

- le recall de la classe faillite ;
- le F1-score de la classe faillite.

## Resultats generes

Apres `python main.py`, les principaux fichiers sont :

```text
models/best_model_1year.pkl
models/best_model_2year.pkl
models/best_model_3year.pkl
models/best_model_4year.pkl
models/best_model_5year.pkl
outputs/reports/metrics_summary.csv
outputs/figures/model_comparison_f1.png
outputs/figures/confusion_matrix_*.png
outputs/figures/roc_curve_*.png
outputs/figures/feature_importance_*.png
```

## Limites

Ce projet est un prototype etudiant.

Limites principales :

- donnees polonaises uniquement ;
- donnees historiques ;
- pas de prise en compte du secteur, de la conjoncture ou du management ;
- prediction basee uniquement sur les ratios financiers.

Le modele doit etre vu comme un outil d'aide a l'analyse, pas comme une decision automatique.
