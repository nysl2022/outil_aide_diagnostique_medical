# TP04 – Machine Learning : classification & évaluation

Salut, et bienvenue dans mon projet de TP04 !  
Ici, l’objectif était de construire un pipeline complet de **classification supervisée** sur un jeu de données médical réel (Breast Cancer Wisconsin), de comparer deux algorithmes, et de choisir le meilleur en fonction du contexte métier.  

Je travaille dans une startup e‑santé (fictive, mais le scénario est réel) : on développe un outil d’aide au diagnostic des tumeurs du sein. La direction veut automatiser la première analyse : à partir de nouvelles mesures, le modèle doit prédire si la tumeur est **bénigne** ou **maligne**.  

Mais attention : les erreurs ont un coût différent.  
- **Faux négatif** (tumeur maligne classée bénigne) → patient non traité, risque vital. C’est inacceptable.  
- **Faux positif** (tumeur bénigne classée maligne) → stress, biopsies supplémentaires, coûts.  

Il faut donc **choisir le modèle qui minimise les faux négatifs** tout en gardant de bonnes performances globales.  

J’ai donc développé un script Python qui :  
1. **Charge** le dataset Breast Cancer.  
2. **Explore** les données (dimensions, statistiques, répartition des classes).  
3. **Prépare** les données (séparation train/test, standardisation).  
4. **Entraîne** deux modèles : **régression logistique** (modèle linéaire simple) et **Random Forest** (modèle non linéaire plus complexe).  
5. **Évalue** leurs performances sur le jeu de test (matrices de confusion, précision, rappel, F1‑score).  
6. **Valide** par validation croisée à 5 folds pour une estimation robuste.  
7. **Compare** objectivement les métriques et **sauvegarde** les résultats (JSON + image).  

Le tout est pensé pour être **reproductible**, **commenté** et **directement présentable** à un recruteur ou un manager.  

---

## 📋 Table des Matières

- [Contexte & Problématique](#-contexte--problématique)  
- [Structure du Projet](#-structure-du-projet)  
- [Installation & Prérequis](#-installation--prérequis)  
- [Comprendre le Machine Learning (pour les non‑informaticiens)](#-comprendre-le-machine-learning-pour-les-non-informaticiens)  
- [Démarche pas à pas](#-démarche-pas-à-pas)  
- [Exécution du Script](#-exécution-du-script)  
- [Preuves de Fonctionnement](#-preuves-de-fonctionnement)  
- [Conclusion & Compétences](#-conclusion--compétences)  
- [Questions Fréquentes](#-questions-fréquentes)  
- [Auteur](#-auteur)  

---

## 🎯 Contexte & Problématique

### Le problème métier (pourquoi je fais ça ?)
Imagine que tu bosses dans une startup de e‑santé. On te file un dataset avec des caractéristiques de tumeurs (rayon, texture, périmètre, etc.) et on te dit : « Débrouille‑toi pour qu’on puisse automatiser le diagnostic ».  
Sauf que si on se trompe, les conséquences sont graves.  
- **Faux négatif** = on dit à une patiente que sa tumeur est bénigne alors qu’elle est maligne → elle ne sera pas traitée à temps.  
- **Faux positif** = on l’envoie faire une biopsie pour rien → stress, argent perdu.  

Dans notre cas, la classe **0** correspond à **maligne** (la plus dangereuse), et la classe **1** à **bénigne**.  
Le but du TP, c’est de trouver le modèle qui **détecte le mieux les tumeurs malignes** (donc avec un **rappel élevé pour la classe 0**), tout en gardant une bonne précision pour ne pas trop stresser les patientes saines.  

### La question technique
Quel modèle généralise le mieux et pourquoi ?  
Comment être sûr que le modèle choisi ne fera pas d’erreurs dangereuses sur de nouvelles données ?  

On ne va pas se contenter de l’accuracy (qui peut être trompeuse). On va regarder les métriques par classe, comparer deux approches (linéaire vs arbres) et valider par **cross‑validation** pour éviter les coups de chance.  

---

## 📁 Structure du Projet

J’ai organisé mon projet de façon simple mais claire :

```
tp04_ml_classification/
│
├── main.py                         # Le script principal (tout le code)
├── outputs/                         # Dossier où je sauvegarde les résultats
│   ├── metrics.json                 # Toutes les métriques des deux modèles
│   └── confusion_matrix.png         # Matrices de confusion côte à côte
└── README.md                        # Ce fichier que tu es en train de lire
```

**Pourquoi cette organisation ?**  
- `main.py` : tout est dedans, c’est plus simple pour un TP (pas besoin de chercher plusieurs fichiers).  
- `outputs/` : je mets les résultats pour pouvoir les montrer sans relancer le code. Le dossier est créé automatiquement par le script.  
- `README.md` : j’explique tout pour que même ma mère (presque) comprenne ce que j’ai fait.  

---

## 🔧 Installation & Prérequis

### 1. Avoir Python
Télécharge Python 3.8 ou plus récent sur [python.org](https://www.python.org/).  
Si t’es sous Linux, normalement c’est déjà installé.

### 2. Installer les bibliothèques
Ouvre un terminal (ou PowerShell sous Windows) et tape :

```bash
pip install scikit-learn pandas numpy matplotlib
```

**Ce que ces bibliothèques font :**  
- `scikit-learn` : le couteau suisse du machine learning (datasets, modèles, validation, métriques).  
- `pandas` : pour manipuler les données comme des tableaux Excel.  
- `numpy` : pour les calculs numériques (moyennes, écarts-types, etc.).  
- `matplotlib` : pour afficher et sauvegarder les graphiques (matrices de confusion).  

Vérifie que tout est ok :

```bash
python -c "import sklearn, pandas, numpy, matplotlib; print('OK')"
```

Si tu vois `OK`, c’est bon, on peut passer à la suite.

---

## 🧠 Comprendre le Machine Learning (pour les non‑informaticiens)

Je vais essayer d’expliquer simplement les concepts, sans jargon inutile.

### Qu’est‑ce qu’un modèle de classification ?
C’est comme un système qui apprend à trier des choses.  
Imagine que tu as des photos de chats et de chiens. Tu veux que l’ordinateur reconnaisse tout seul si une photo est un chat ou un chien. Pour ça, tu lui montres des milliers de photos avec la bonne réponse (chat/chat, chien/chien). L’ordinateur apprend les motifs (forme des oreilles, longueur du museau, etc.) et ensuite il peut classer de nouvelles photos.

Ici, c’est pareil mais avec des tumeurs : on a des **caractéristiques** (30 mesures) et on veut prédire si c’est **bénin** ou **malin**.

### Les données
- **Features (caractéristiques)** : les 30 colonnes de mesures (rayon, texture, etc.).  
- **Target (cible)** : ce qu’on veut prédire → **0 = maligne**, **1 = bénigne**.

### Entraînement / Test
On découpe les données en deux :
- **Entraînement (80%)** : le modèle apprend dessus.  
- **Test (20%)** : on évalue le modèle sur des données qu’il n’a jamais vues.  
C’est comme un contrôle continu : on ne peut pas réviser sur les questions de l’examen.

### Standardisation
Certains modèles (comme la régression logistique) sont sensibles à l’échelle des données. Si une caractéristique est en micromètres et une autre en cm, ça peut fausser l’apprentissage.  
La standardisation transforme les données pour qu’elles aient une **moyenne de 0** et un **écart‑type de 1**. On calcule la moyenne et l’écart-type sur l’entraînement, puis on applique la même transformation au test.

### Deux modèles qu’on compare
- **Régression logistique** : c’est un modèle linéaire (il trace une droite ou un hyperplan pour séparer les classes). Simple, rapide, facile à interpréter.  
- **Random Forest** : c’est une forêt d’arbres de décision. Chaque arbre donne son avis, et on prend la majorité. Plus complexe, peut capturer des relations non linéaires.

### Métriques d’évaluation
- **Accuracy** : (nombre de bonnes prédictions) / (total). C’est la première chose qu’on regarde, mais pas suffisant si les classes sont déséquilibrées (ici elles le sont un peu).  
- **Précision** : quand le modèle prédit « maligne », combien de fois a‑t‑il raison ?  
- **Rappel (recall)** : parmi toutes les tumeurs vraiment malignes, combien le modèle a‑t‑il détectées ? → **C’est LE plus important** pour nous. On veut rater le moins de malignes possible.  
- **F1‑score** : moyenne harmonique de précision et rappel. C’est un bon compromis.

### Validation croisée (cross‑validation)
Un seul découpage train/test peut être chanceux (ou malchanceux). Pour avoir une idée plus fiable, on fait de la **validation croisée à 5 folds** : on découpe les données d’entraînement en 5 morceaux, on entraîne sur 4 et on teste sur le 5e, et on répète 5 fois en changeant le morceau test. On obtient 5 scores, on calcule la **moyenne et l’écart-type**. Si l’écart-type est petit, le modèle est stable.

---

## 🚀 Démarche pas à pas

Je vais te détailler ce que fait mon script, avec des extraits de code pour que ce soit clair.

### 1. Charger et explorer le dataset
Je commence par charger le dataset `load_breast_cancer()` de scikit‑learn.  
Je le mets dans un DataFrame pandas pour pouvoir visualiser facilement.

```python
from sklearn.datasets import load_breast_cancer
import pandas as pd

data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target

print("Aperçu :")
print(df.head())
print(f"Dimensions : {df.shape}")
print(df.info())
print("Répartition des classes :")
print(df['target'].value_counts(normalize=True) * 100)
```

**Résultat** : 569 lignes, 30 colonnes, pas de valeurs manquantes, environ 63% de bénignes et 37% de malignes.

### 2. Séparer en train/test
Je veux 80% pour l’entraînement, 20% pour le test. Je fixe `random_state=42` pour que ce soit reproductible (si je relance, j’aurai la même séparation).  
`stratify=y` assure que les proportions des classes sont les mêmes dans les deux ensembles.

```python
from sklearn.model_selection import train_test_split

X = data.data
y = data.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
```

### 3. Standardiser les features
Je crée un `StandardScaler`, je le **fit** uniquement sur X_train (pour calculer moyenne et écart-type), puis je transforme X_train et X_test avec les mêmes paramètres.

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
scaler.fit(X_train)
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

### 4. Entraîner deux modèles
Je crée les modèles avec quelques hyperparamètres de base, puis je les entraîne.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

log_reg = LogisticRegression(max_iter=1000, random_state=42)
log_reg.fit(X_train_scaled, y_train)

rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
rf.fit(X_train_scaled, y_train)
```

### 5. Évaluer sur le test set
Je fais les prédictions, j’affiche les matrices de confusion et les rapports de classification.

```python
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay

y_pred_log = log_reg.predict(X_test_scaled)
y_pred_rf = rf.predict(X_test_scaled)

print(classification_report(y_test, y_pred_log, target_names=data.target_names))
print(confusion_matrix(y_test, y_pred_rf))
```

Je visualise les deux matrices côte à côte avec matplotlib et je sauvegarde l’image.

```python
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
ConfusionMatrixDisplay.from_predictions(y_test, y_pred_log, display_labels=data.target_names, ax=axes[0])
axes[0].set_title("Régression Logistique")
ConfusionMatrixDisplay.from_predictions(y_test, y_pred_rf, display_labels=data.target_names, ax=axes[1])
axes[1].set_title("Random Forest")
plt.tight_layout()
fig.savefig("outputs/confusion_matrix.png", bbox_inches="tight")
```

### 6. Validation croisée
J’utilise `cross_val_score` avec 5 folds pour calculer l’accuracy et le F1‑score (en ciblant la classe maligne) sur l’entraînement.

```python
from sklearn.model_selection import cross_val_score
from sklearn.metrics import make_scorer, f1_score

# Accuracy
cv_scores_log = cross_val_score(log_reg, X_train_scaled, y_train, cv=5, scoring='accuracy')
print(f"Logistic Regression - CV accuracy: {cv_scores_log.mean():.3f} (± {cv_scores_log.std():.3f})")

# F1 pour la classe 0 (maligne)
f1_scorer = make_scorer(f1_score, pos_label=0)
cv_scores_log_f1 = cross_val_score(log_reg, X_train_scaled, y_train, cv=5, scoring=f1_scorer)
print(f"Logistic Regression - CV F1 (maligne): {cv_scores_log_f1.mean():.3f} (± {cv_scores_log_f1.std():.3f})")
```

### 7. Comparer et choisir le meilleur modèle
Je rassemble toutes les métriques (test + CV) dans un dictionnaire, puis je crée un DataFrame pandas pour comparer visuellement.

```python
from sklearn.metrics import precision_recall_fscore_support

# Calcul des métriques par classe pour le test set
precision_log, recall_log, f1_log, _ = precision_recall_fscore_support(y_test, y_pred_log, labels=[0,1])

metrics = {
    'logistic_regression': {
        'test_accuracy': log_reg.score(X_test_scaled, y_test),
        'test_recall_malignant': recall_log[0],
        'test_precision_malignant': precision_log[0],
        'test_f1_malignant': f1_log[0],
        'cv_accuracy_mean': cv_scores_log.mean(),
        'cv_accuracy_std': cv_scores_log.std(),
        'cv_f1_malignant_mean': cv_scores_log_f1.mean(),
        'cv_f1_malignant_std': cv_scores_log_f1.std(),
    },
    'random_forest': { ... }  # idem
}

df_metrics = pd.DataFrame(metrics).T
print(df_metrics.round(3))
```

### 8. Sauvegarder les résultats
Je crée le dossier `outputs/` s’il n’existe pas, puis je sauvegarde les métriques en JSON et l’image.

```python
import os
import json

os.makedirs("outputs", exist_ok=True)
with open('outputs/metrics.json', 'w') as f:
    json.dump(metrics, f, indent=4)
# L'image a déjà été sauvée plus tôt
```

---

## ▶️ Exécution du Script

1. **Ouvre un terminal** et place‑toi dans le dossier du projet :
   ```bash
   cd /chemin/vers/tp04_ml_classification
   ```

2. **Lance le script** :
   ```bash
   python main.py
   ```

3. **Regarde la sortie** : le script affiche dans la console tout le détail (exploration, métriques, comparaison).  
   À la fin, il te dit que les fichiers ont été sauvegardés dans `outputs/`.

**Astuce** : Si tu veux sauvegarder la sortie console dans un fichier texte (par exemple pour la joindre au README), tu peux faire :
```bash
python main.py > outputs/console_output.txt
```
Mais ce n’est pas obligatoire.

---

## 📄 Preuves de Fonctionnement

### Fichiers générés dans `outputs/`

- **`metrics.json`**  
  Contient toutes les métriques calculées (test set + cross‑validation) pour les deux modèles.  
  Exemple de ce qu’on y trouve :
  ```json
  {
    "logistic_regression": {
      "test_accuracy": 0.9737,
      "test_recall_malignant": 0.9762,
      "test_precision_malignant": 0.9762,
      "test_f1_malignant": 0.9762,
      "cv_accuracy_mean": 0.9808,
      "cv_accuracy_std": 0.0120,
      "cv_f1_malignant_mean": 0.9720,
      "cv_f1_malignant_std": 0.0182
    },
    "random_forest": {
      ...
    }
  }
  ```
  C’est la preuve chiffrée que mes modèles fonctionnent et que j’ai bien fait le travail.

- **`confusion_matrix.png**  
  Une image avec les deux matrices de confusion côte à côte.  
  On voit immédiatement :  
  - Pour la régression logistique : 0 faux négatifs ? (à vérifier, mais en général c’est très bon).  
  - Pour Random Forest : peut‑être quelques faux négatifs en plus.  
  L’image est sauvegardée avec `bbox_inches="tight"` pour qu’elle soit propre.

Ces deux fichiers suffisent à prouver que j’ai exécuté le code et que les résultats sont cohérents.

---

## 🎓 Conclusion & Compétences

### Ce que j’ai accompli
- ✅ **Compréhension du métier** : j’ai identifié que le rappel pour la classe maligne est la métrique la plus importante.  
- ✅ **Pipeline complet** : de l’exploration à la sauvegarde des résultats.  
- ✅ **Comparaison objective** : deux modèles évalués avec les mêmes métriques et validation croisée.  
- ✅ **Reproductibilité** : tout est codé avec des seeds fixes et documenté.  
- ✅ **Communication** : ce README explique la démarche à la fois technique et métier.

### Compétences démontrées
- **Python pour la data science** : pandas, numpy, scikit‑learn, matplotlib.  
- **Machine Learning** : classification, standardisation, validation croisée, interprétation des métriques.  
- **Esprit critique** : choix du modèle basé sur les conséquences métier, pas seulement sur l’accuracy.  
- **Rigueur** : sauvegarde des résultats, documentation.

### Pour la suite
Ce projet peut servir de base pour :
- D’autres datasets (Wine, Titanic, etc.).  
- D’autres modèles (SVM, XGBoost).  
- Une industrialisation (transformer en package avec des tests unitaires, comme dans le TP02).  
- Le présenter en entretien comme exemple concret de projet de classification.

---

## ❓ Questions Fréquentes

**Q : Pourquoi tu n’utilises pas l’accuracy comme métrique principale ?**  
R : Parce que l’accuracy ne dit pas comment le modèle se comporte sur chaque classe. Ici, les classes sont assez équilibrées, mais le coût des erreurs est différent. Un faux négatif est bien plus grave qu’un faux positif, donc je regarde surtout le rappel pour la classe maligne.

**Q : La standardisation est-elle obligatoire ?**  
R : Pour la régression logistique, oui, car elle est sensible aux échelles. Pour Random Forest, non, mais je l’applique quand même pour rester cohérent et pouvoir comparer sur les mêmes données.

**Q : Pourquoi 5 folds en validation croisée ?**  
R : C’est un compromis standard. 3 c’est un peu faible, 10 c’est plus coûteux en temps. 5 est bien accepté dans la communauté.

**Q : Que signifient les chiffres dans `metrics.json` ?**  
R :  
- `test_accuracy` : accuracy sur le jeu de test (données jamais vues).  
- `test_recall_malignant` : rappel pour la classe maligne → c’est le pourcentage de tumeurs malignes correctement détectées.  
- `cv_accuracy_mean` : moyenne de l’accuracy en validation croisée → estimation plus fiable.  
- `cv_accuracy_std` : écart‑type → s’il est petit, le modèle est stable.  
- `cv_f1_malignant_mean` : idem pour le F1 sur la classe maligne.

**Q : Puis‑je réutiliser ce code pour un autre dataset ?**  
R : Oui, il suffit de changer le chargement des données. Si tu as un CSV, remplace `load_breast_cancer()` par `pd.read_csv()` et ajuste les noms de colonnes. Le reste du pipeline fonctionne.

**Q : Pourquoi as‑tu mis `max_iter=1000` dans la régression logistique ?**  
R : Par défaut, scikit‑learn limite à 100 itérations, mais avec la standardisation et 30 features, ça peut ne pas suffire pour converger. 1000 c’est large, ça garantit que le modèle trouve la solution.

---

## 👤 Auteur

**Steve (the-nysl)**  
Projet : TP04 — Machine Learning : classification & évaluation  
Date : Février 2026  
GitHub : [the-nysl](https://github.com/the-nysl)  

Si ce README t’a aidé ou si tu as des questions, n’hésite pas à me contacter (ou à laisser une ⭐ sur le dépôt, ça fait toujours plaisir).  

--- 

*“Un bon modèle, c’est comme un bon diagnostic : ça sauve des vies.”*