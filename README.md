# Projet Data Science & Cybersécurité : détection de domaines suspects (DGA)

Classification de noms de domaine **normaux / suspects** (générés automatiquement par des malwares, type DGA)
avec un **arbre de décision codé from scratch** (entropie de Shannon + gain d'information).
**Aucun scikit-learn** : seulement `numpy` et `pandas`.

## Contenu des trois premiers chapitres

| Chapitre | Notebook | Contenu |
|---|---|---|
| 1. Données | `notebooks/01_donnees_exploration.ipynb` | Génération du jeu de données, exploration Pandas |
| 2. Entropie | `notebooks/02_entropie.ipynb` | Entropie de Shannon, caractéristiques lexicales |
| 3. Arbre de décision | `notebooks/03_arbre_decision.ipynb` | Arbre from scratch, évaluation, sur-apprentissage |

## Installation et exécution

```bash
python -m venv .venv
.venv\Scripts\activate              # Windows (PowerShell)
source .venv/bin/activate           # macOS / Linux
pip install -r requirements.txt

python src/generate_data.py         # 1. génère data/raw/domains.csv
python src/explore_data.py          # 2. exploration + entropie -> data/processed/features.csv
python src/decision_tree.py         # 3. entraîne et évalue l'arbre
python -m pytest -q                 # tests unitaires
```

## Structure

```
data/raw/          données brutes générées (jamais modifiées)
data/processed/    caractéristiques, prédictions, arbre (JSON), métriques, figure
notebooks/         les trois chapitres (exécutés)
src/               config · generate_data · features · explore_data · decision_tree
tests/             tests unitaires
requirements.txt   dépendances          .gitignore   exclut .venv/
```

## Méthode

- **Entropie** : `H(S) = -Σ p_i · log2(p_i)`
- **Gain d'information** : `H(parent) - (n_g/n)·H(gauche) - (n_d/n)·H(droite)`
- **Arbre** : à chaque nœud, test de chaque variable et de chaque seuil ; arrêt si nœud pur ou `max_depth` atteint.
- **Variables** : longueur, entropie du nom, proportion de chiffres, proportion de voyelles, tirets,
  plus longue suite de consonnes, extension courante ou non.

## Résultats (graine 42, `max_depth = 5`, test sur 240 domaines jamais vus)

| | Train | Test |
|---|---|---|
| Exactitude | 0,958 | 0,938 |
| Précision | 0,943 | 0,942 |
| Rappel | 0,957 | 0,915 |
| F1 | 0,950 | 0,928 |

Le rappel compte particulièrement en cybersécurité : un domaine malveillant non détecté est plus grave qu'une fausse alerte.

## Reproductibilité

Graine fixe (`SEED = 42`), chemins relatifs (`pathlib`), dépendances dans `requirements.txt`, `.venv/` non versionné.
