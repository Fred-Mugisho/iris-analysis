# Analyse de données avec Pandas et visualisation avec Matplotlib
# Auteur: MUGISHO Frederick

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# ----------------------------
# Task 1: Load and Explore the Dataset
# ----------------------------

try:
    # Charger le dataset Iris depuis sklearn
    iris_data = load_iris()
    df = pd.DataFrame(iris_data.data, columns=iris_data.feature_names)
    df['species'] = pd.Categorical.from_codes(iris_data.target, iris_data.target_names)

    # Afficher les premières lignes
    print("Premières lignes du dataset:")
    print(df.head(), "\n")

    # Structure du dataset
    print("Informations du dataset:")
    print(df.info(), "\n")

    # Vérifier les valeurs manquantes
    print("Valeurs manquantes par colonne:")
    print(df.isnull().sum(), "\n")

except Exception as e:
    print(f"Erreur lors du chargement du dataset: {e}")

# ----------------------------
# Task 2: Basic Data Analysis
# ----------------------------

# Statistiques descriptives
print("Statistiques descriptives:")
print(df.describe(), "\n")

# Moyenne des mesures par espèce
print("Moyenne des caractéristiques par espèce:")
grouped = df.groupby('species').mean()
print(grouped, "\n")

# Observations intéressantes
print("Observation: Les pétales varient beaucoup plus entre espèces que les sépales.\n")

# ----------------------------
# Task 3: Data Visualization
# ----------------------------

sns.set(style="whitegrid")  # Style seaborn pour des graphiques plus jolis

# 1️⃣ Line chart (moyenne des sépales par espèce)
grouped['sepal length (cm)'].plot(kind='line', marker='o', title="Longueur moyenne des sépales par espèce")
plt.xlabel("Espèce")
plt.ylabel("Longueur des sépales (cm)")
plt.xticks(range(len(grouped)), grouped.index)
plt.show()

# 2️⃣ Bar chart (moyenne des pétales par espèce)
grouped['petal length (cm)'].plot(kind='bar', color='skyblue', title="Longueur moyenne des pétales par espèce")
plt.xlabel("Espèce")
plt.ylabel("Longueur des pétales (cm)")
plt.show()

# 3️⃣ Histogram (distribution des longueurs de pétales)
plt.hist(df['petal length (cm)'], bins=15, color='salmon', edgecolor='black')
plt.title("Distribution des longueurs de pétales")
plt.xlabel("Longueur des pétales (cm)")
plt.ylabel("Fréquence")
plt.show()

# 4️⃣ Scatter plot (relation sepal length vs petal length)
plt.scatter(df['sepal length (cm)'], df['petal length (cm)'], c=df['species'].cat.codes, cmap='viridis')
plt.title("Relation Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.colorbar(ticks=[0,1,2], label='Espèce')
plt.show()

sns.pairplot(df, hue='species', markers=["o", "s", "D"])
plt.show()