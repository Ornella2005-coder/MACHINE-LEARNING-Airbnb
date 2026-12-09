# Machine Learning sur les annonces Airbnb à Paris

Projet de modélisation statistique appliqué au marché de la location courte durée à Paris. À partir d'un jeu de données de plus de 38 000 annonces Airbnb, le projet cherche à répondre à deux questions :

1. **Qu'est-ce qui détermine le prix d'une nuit Airbnb à Paris ?** (régression linéaire)
2. **Qu'est-ce qui fait qu'un hôte obtient le statut de superhost ?** (régression logistique)

Le travail suit une démarche progressive : exploration des données, modèle de référence simple, enrichissement du modèle, sélection de variables, diagnostic des résidus, puis passage à un problème de classification.

---

## Sommaire

- [Structure du dépôt](#structure-du-dépôt)
- [Jeu de données](#jeu-de-données)
- [Démarche](#démarche)
- [Principaux résultats](#principaux-résultats)
- [Installation et exécution](#installation-et-exécution)
- [Technologies utilisées](#technologies-utilisées)
- [Limites et pistes d'amélioration](#limites-et-pistes-damélioration)
- [Auteur](#auteur)

---

## Structure du dépôt

```
MACHINE-LEARNING-Airbnb/
├── airbnb_paris.csv                    Jeu de données (38 131 annonces, 15 colonnes)
├── TP_1_regression_simple.ipynb        Exploration et régression linéaire simple
├── TP_2_regression_multiple.ipynb      Régression linéaire multiple et sélection de variables
├── TP_3_regression_logistique.ipynb    Classification : prédiction du statut superhost
├── requirements.txt                    Dépendances Python
└── README.md
```

---

## Jeu de données

Le fichier `airbnb_paris.csv` contient **38 131 annonces** décrites par **15 variables**.

| Variable | Description |
|---|---|
| `id`, `host_id` | Identifiants de l'annonce et de l'hôte |
| `neighbourhood` | Arrondissement (20 modalités, ex. Louvre, Observatoire, Popincourt) |
| `accommodates` | Nombre de voyageurs accueillis |
| `bedrooms`, `beds`, `bathrooms` | Nombre de chambres, de lits et de salles de bain |
| `price` | Prix d'une nuit en euros (variable cible de la régression) |
| `minimum_nights` | Nombre minimum de nuits imposé |
| `number_of_reviews_ltm` | Nombre d'avis sur les 12 derniers mois |
| `review_scores_rating` | Note globale moyenne (sur 5) |
| `review_scores_value` | Note du rapport qualité-prix (sur 5) |
| `calculated_host_listings_count` | Nombre d'annonces gérées par l'hôte |
| `host_is_superhost` | Statut superhost (`t` / `f`, variable cible de la classification) |
| `host_identity_verified` | Identité de l'hôte vérifiée (`t` / `f`) |

**Points notables issus de l'exploration :**

- Le prix est fortement asymétrique : médiane de 226 €, moyenne de 343 €, maximum supérieur à 100 000 €.
- 6 425 annonces n'ont pas de note : elles n'ont reçu aucun avis sur les 12 derniers mois. Ces valeurs manquantes ne sont donc pas aléatoires.
- 574 annonces dépassent 1 500 € la nuit et 2 sont sous les 20 €.
- 99,4 % des hôtes ont une identité vérifiée, ce qui rend cette variable quasi constante.

---

## Démarche

### TP 1 : exploration et régression linéaire simple

- Analyse des types de variables, des valeurs manquantes et de la distribution du prix.
- Identification et traitement des prix extrêmes (conservation des annonces entre 20 € et 1 500 €).
- Modèle `prix ~ nombre de voyageurs`, découpage train / test 75 % / 25 %.
- Évaluation par MAE, RMSE et R², puis analyse des résidus.

### TP 2 : régression linéaire multiple

- **Hypothèse** : la taille du logement, la qualité perçue, l'activité de l'annonce, le profil de l'hôte et le quartier expliquent le prix.
- **Périmètre** : restriction aux annonces de 7 nuits minimum ou moins, afin de rester sur la location touristique (31 367 annonces).
- **Préparation** : suppression des lignes incomplètes sur la taille du logement, création d'un indicateur `sans_avis`, imputation des notes par la médiane, encodage one-hot des arrondissements (référence : Ménilmontant).
- **Analyse bivariée** : corrélations avec le prix et matrice de corrélation.
- **Sélection de variables** : comparaison des modèles en validation croisée à 5 plis, calcul du VIF pour détecter la multicolinéarité.
- **Ajustements** : standardisation, transformation logarithmique, distance de Cook, cible log(prix), régularisation Ridge et Lasso.

### TP 3 : régression logistique

- Nouvelle cible : l'annonce appartient-elle à un superhost ?
- Modèle de régression logistique sur variables standardisées, découpage stratifié.
- Évaluation : matrice de confusion, accuracy comparée à une baseline, précision, rappel, F1, ajustement du seuil de décision, courbe ROC et AUC.
- Étude des fuites d'information : par la note globale (qui entre dans la définition du statut superhost) et par l'hôte (découpage par groupe avec `GroupShuffleSplit`).

---

## Principaux résultats

### Régression linéaire simple (TP 1)

Modèle `prix ~ nombre de voyageurs`, évalué sur le jeu de test.

| | Données brutes | Données filtrées (20 € à 1 500 €) |
|---|---|---|
| Coefficient (€ par voyageur) | 109,99 | 72,76 |
| Ordonnée à l'origine | −52,33 € | 37,49 € |
| MAE | 194,89 € | 124,94 € |
| RMSE | 1 233,42 € | 184,84 € |
| R² | 0,03 | 0,33 |

Le filtrage des valeurs extrêmes fait chuter la RMSE de 1 233 € à 185 €, ce qui montre l'influence considérable de quelques annonces aberrantes. Même après filtrage, le nombre de voyageurs n'explique qu'un tiers de la variance du prix, et le modèle sous-estime le prix de la majorité des annonces (63 % de résidus négatifs, médiane des résidus à −40 €).

### Régression linéaire multiple (TP 2)

Corrélations les plus fortes avec le prix : nombre de voyageurs (0,57), de chambres (0,56), de salles de bain (0,55) et de lits (0,51).

| Modèle | MAE | RMSE | R² test | R² validation croisée |
|---|---|---|---|---|
| Voyageurs seuls | 130,21 € | 192,37 € | 0,324 | 0,325 |
| Modèle 1 : hypothèse complète (11 variables + arrondissements) | 107,38 € | 163,15 € | 0,514 | 0,505 |
| Modèle 2 : sans variables redondantes | 107,38 € | 163,15 € | 0,514 | 0,505 |

Le passage au modèle multiple réduit l'erreur moyenne d'environ 23 € et fait passer le R² de 0,32 à 0,51. La sélection de variables (identité vérifiée, nombre de lits, note qualité-prix) simplifie le modèle sans perte de performance, ces variables étant soit quasi constantes, soit fortement corrélées à d'autres (VIF compris entre 3 et 4,7). À caractéristiques égales, une annonce située dans le quartier du Louvre coûte en moyenne environ 206 € de plus par nuit qu'une annonce à Ménilmontant.

### Régression logistique (TP 3)

30,6 % des annonces appartiennent à un superhost : les classes sont déséquilibrées, ce qui impose de comparer l'accuracy à une baseline et de s'appuyer sur la précision, le rappel et l'AUC.

---

## Installation et exécution

**Prérequis :** Python 3.10 ou supérieur.

```bash
# Cloner le dépôt
git clone https://github.com/Ornella2005-coder/MACHINE-LEARNING-Airbnb.git
cd MACHINE-LEARNING-Airbnb

# Créer et activer un environnement virtuel
python -m venv .env
source .env/bin/activate        # Windows : .env\Scripts\activate

# Installer les dépendances
pip install -r requirements.txt

# Lancer Jupyter
jupyter notebook
```

Les notebooks sont conçus pour être exécutés dans l'ordre (TP 1, puis TP 2, puis TP 3). Le fichier `airbnb_paris.csv` doit se trouver à la racine du dépôt.

---

## Technologies utilisées

- **Python**
- **pandas** et **NumPy** : manipulation et préparation des données
- **Matplotlib** : visualisation
- **SciPy** : statistiques (asymétrie, QQ-plot)
- **scikit-learn** : régression linéaire, Ridge, Lasso, régression logistique, validation croisée, métriques
- **Jupyter Notebook**

---

## Limites et pistes d'amélioration

- Le meilleur modèle linéaire explique environ la moitié de la variance du prix : des facteurs absents du jeu de données (équipements, standing, photos, saisonnalité, localisation précise) jouent probablement un rôle important.
- Les résidus restent asymétriques : le modèle se trompe davantage sur les annonces haut de gamme.
- Les variables catégorielles sont limitées à l'arrondissement ; des coordonnées géographiques ou la distance aux lieux touristiques pourraient affiner les prédictions.
- Des modèles non linéaires (forêts aléatoires, gradient boosting) constituent une suite naturelle pour capter les interactions entre variables.

---

## Auteur

**Ornella** — [github.com/Ornella2005-coder](https://github.com/Ornella2005-coder)

Projet réalisé dans le cadre d'une formation en machine learning.
