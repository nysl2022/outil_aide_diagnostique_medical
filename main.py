#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Feb 24 11:01:53 2026

@author: the-nysl
"""

#Importer la fonction qui charge le dataset Breast Cancer
from sklearn.datasets import load_breast_cancer
#pandas pour manipuler les donnees sous forme de tableau(dataframe)
import pandas as pd
#numpy pour les calculs numeriques
import numpy as np
#matplotlib.pyplot pour les graphiques
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_score
import numpy as np
import os

# Créer le dossier outputs s'il n'existe pas (pour les sauvegardes)
os.makedirs("outputs", exist_ok=True)


#1.Charger les donnees
data = load_breast_cancer()

#2.Convertir en DataFrame pour faciliter l'exploration
df = pd.DataFrame(data.data, columns=data.feature_names)

#3.Creer la variable a predir ou colonne cible (target) et lui affecter les valeurs de data dans le dataframe
df['target'] = data.target

#4.Afficher les premieres lignes pour voir la tete du dataset
print("Apercu des donnees :")
print(df.head())

#5.Dimensions
print(f"\nDimensions : {df.shape[0]} lignes, {df.shape[1]} colonnes")#df.shape est un attribut du dataframe qui renvoie un tuple dans notre cas df.shape[0] le nbre de lignes et df.shape[1] le nbre de colonnes
 
#6.Informations sur les types et valeurs manquantes(nombre de ligne, nom de chaque colonne, nombre de valeur non nulles,...)
print("\nInfo :")
print(df.info())

#7.Statistiques descriptives
print("\nStatistiques  descriptives :")
print(df.describe())

#8.Repartition des classes
print("\nRepartition des classes :")
print(df["target"].value_counts())#Compte combien de fois chaque categorie apparait avec la methode .value_counts() qui compte le nombre d'occurences unique
#On,peut aussi l'afficher en pourcentage
print(df["target"].value_counts(normalize=True) * 100)#normalize=True transforme les effectifs en proportions(entre 0 et 1)


#Separer en train/test
#On separe les features (X) et la cible(y)
X = data.data #l'ensembles des observation
y = data.target

#Division : 80 pour train et 20 pour test en utilisant la fonction train_test_split de scikit_learn
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
"""
"random_state=42" fixe la graine aleatoire pour que le split ou les nombres aléatoires générés seront les mêmes à chaque exécution du code (important pour la reproductibilité).
"stratify=y" garantit que les proportions de chaque classes sont les meme dans les deux ensembles.
"""
#Verification des tailles
print(f"\n\nTaille de X_train : {X_train.shape}")
print(f"Taille de X_test : {X_test.shape}")
print(f"Repartition dans y_train : {pd.Series(y_train).value_counts()}")
print(f"Repartition dans y_test : {pd.Series(y_test).value_counts()}")


#Standardiser les features
# Initialiser le scaler
scaler = StandardScaler()

# 1. Calculer la moyenne et l'écart-type sur l'ensemble d'entraînement
scaler.fit(X_train)

# 2. Transformer l'entraînement (centrer-réduire)
X_train_scaled = scaler.transform(X_train)

# 3. Transformer le test (avec les mêmes paramètres)
X_test_scaled = scaler.transform(X_test)

# Vérification rapide : moyenne proche de 0, écart-type proche de 1 sur train
print("Moyenne des features standardisées (train) :", X_train_scaled.mean(axis=0).round(2))
print("Écart-type des features standardisées (train) :", X_train_scaled.std(axis=0).round(2))


#Entraîner deux modèles
# 1. Régression logistique
# On augmente le nombre d'itérations max pour garantir la convergence
log_reg = LogisticRegression(max_iter=1000, random_state=42)
log_reg.fit(X_train_scaled, y_train)

# 2. Random Forest
# On limite la profondeur des arbres pour éviter le sur-apprentissage
# n_estimators = nombre d'arbres dans la forêt
rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
rf.fit(X_train_scaled, y_train)

# Vérification rapide : accuracy sur l'entraînement (attention, ça peut être trop optimiste)
train_acc_log = log_reg.score(X_train_scaled, y_train)
train_acc_rf = rf.score(X_train_scaled, y_train)
print(f"Accuracy (train) - Régression logistique : {train_acc_log:.3f}")
print(f"Accuracy (train) - Random Forest : {train_acc_rf:.3f}")


# Évaluer sur le test set
# Prédictions
y_pred_log = log_reg.predict(X_test_scaled)
y_pred_rf = rf.predict(X_test_scaled)

# Matrices de confusion
cm_log = confusion_matrix(y_test, y_pred_log)
cm_rf = confusion_matrix(y_test, y_pred_rf)

# Affichage des rapports
print("=== Régression Logistique ===")
print(classification_report(y_test, y_pred_log, target_names=data.target_names))
print("Matrice de confusion :")
print(cm_log)

print("\n=== Random Forest ===")
print(classification_report(y_test, y_pred_rf, target_names=data.target_names))
print("Matrice de confusion :")
print(cm_rf)

# Visualisation
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
ConfusionMatrixDisplay(cm_log, display_labels=data.target_names).plot(ax=axes[0])
axes[0].set_title("Régression Logistique")
ConfusionMatrixDisplay(cm_rf, display_labels=data.target_names).plot(ax=axes[1])
axes[1].set_title("Random Forest")
plt.tight_layout()
# La sauvegarde est faite plus tard après création du dossier outputs (déjà créé au début)
# plt.savefig("outputs/confusion_matrix.png")  # supprimée pour éviter la double écriture

#Valider avec cross-validation
# Validation croisée pour la régression logistique
cv_scores_log = cross_val_score(log_reg, X_train_scaled, y_train, cv=5, scoring='accuracy')
print("Régression Logistique - Accuracy par fold :", cv_scores_log)
print("Moyenne : {:.3f} (± {:.3f})".format(cv_scores_log.mean(), cv_scores_log.std()))

# Validation croisée pour le random forest
cv_scores_rf = cross_val_score(rf, X_train_scaled, y_train, cv=5, scoring='accuracy')
print("\nRandom Forest - Accuracy par fold :", cv_scores_rf)
print("Moyenne : {:.3f} (± {:.3f})".format(cv_scores_rf.mean(), cv_scores_rf.std()))

# Option : si on veut le F1 pour la classe maligne (0)
from sklearn.metrics import f1_score, make_scorer

# Créer un scorer personnalisé pour F1 sur la classe 0
f1_scorer = make_scorer(f1_score, pos_label=0)

cv_scores_log_f1 = cross_val_score(log_reg, X_train_scaled, y_train, cv=5, scoring=f1_scorer)
print("\nRégression Logistique - F1 (classe maligne) par fold :", cv_scores_log_f1)
print("Moyenne : {:.3f} (± {:.3f})".format(cv_scores_log_f1.mean(), cv_scores_log_f1.std()))

cv_scores_rf_f1 = cross_val_score(rf, X_train_scaled, y_train, cv=5, scoring=f1_scorer)
print("Random Forest - F1 (classe maligne) par fold :", cv_scores_rf_f1)
print("Moyenne : {:.3f} (± {:.3f})".format(cv_scores_rf_f1.mean(), cv_scores_rf_f1.std()))
    

#Comparer et choisir le meilleur modèle
# On récupère les métriques du test set (déjà calculées)
from sklearn.metrics import precision_recall_fscore_support

# Pour chaque modèle, on calcule les métriques par classe
# On veut surtout le recall pour la classe 0 (maligne)
metrics = {}

# Régression logistique
precision_log, recall_log, f1_log, support_log = precision_recall_fscore_support(
    y_test, y_pred_log, labels=[0, 1]
)
metrics['logistic_regression'] = {
    'test_accuracy': log_reg.score(X_test_scaled, y_test),
    'test_recall_malignant': recall_log[0],  # classe 0
    'test_precision_malignant': precision_log[0],
    'test_f1_malignant': f1_log[0],
    'test_recall_benign': recall_log[1],
    'test_precision_benign': precision_log[1],
    'test_f1_benign': f1_log[1],
    'cv_accuracy_mean': cv_scores_log.mean(),
    'cv_accuracy_std': cv_scores_log.std(),
    'cv_f1_malignant_mean': cv_scores_log_f1.mean(),
    'cv_f1_malignant_std': cv_scores_log_f1.std(),
}

# Random Forest
precision_rf, recall_rf, f1_rf, support_rf = precision_recall_fscore_support(
    y_test, y_pred_rf, labels=[0, 1]
)
metrics['random_forest'] = {
    'test_accuracy': rf.score(X_test_scaled, y_test),
    'test_recall_malignant': recall_rf[0],
    'test_precision_malignant': precision_rf[0],
    'test_f1_malignant': f1_rf[0],
    'test_recall_benign': recall_rf[1],
    'test_precision_benign': precision_rf[1],
    'test_f1_benign': f1_rf[1],
    'cv_accuracy_mean': cv_scores_rf.mean(),
    'cv_accuracy_std': cv_scores_rf.std(),
    'cv_f1_malignant_mean': cv_scores_rf_f1.mean(),
    'cv_f1_malignant_std': cv_scores_rf_f1.std(),
}

# Affichage comparatif sous forme de tableau (avec pandas)
import pandas as pd
df_metrics = pd.DataFrame(metrics).T  # Transpose pour avoir les modèles en lignes
print("=== Comparaison des modèles ===")
print(df_metrics.round(3))

# Sauvegarder les métriques dans un fichier JSON (dossier outputs déjà créé)
import json
with open('outputs/metrics.json', 'w') as f:
    json.dump(metrics, f, indent=4)
    

# Sauvegarde de l'image (le dossier outputs existe déjà)
fig.savefig("outputs/confusion_matrix.png", bbox_inches="tight")
print("\n✅ Fichiers sauvegardés dans le dossier outputs/ :")
print("   - outputs/metrics.json")
print("   - outputs/confusion_matrix.png")

# Affichage (optionnel, tu peux le garder ou le commenter)
plt.show()