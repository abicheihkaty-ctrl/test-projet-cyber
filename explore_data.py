"""Exploration des données (Pandas), calcul d'entropie et extraction de caractéristiques.

Lit data/raw/domains.csv, écrit data/processed/features.csv et une figure.
Usage : python src/explore_data.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import FEATURES_PATH, FIGURE_PATH, RAW_PATH
from features import build_features


def main():
    df = pd.read_csv(RAW_PATH)
    print("Aperçu :\n", df.head(), "\n")
    print("Dimensions :", df.shape, "| valeurs manquantes :", int(df.isna().sum().sum()),
          "| doublons :", int(df.duplicated().sum()))
    print("\nRépartition des classes :\n", df["label"].value_counts().to_string())

    labels = df["label"].values
    _, counts = np.unique(labels, return_counts=True)
    p = counts / len(labels)
    print(f"\nEntropie des étiquettes H(S) = {-np.sum(p * np.log2(p)):.4f} bit")

    data = build_features(df).drop_duplicates(subset="domain").dropna()
    print("\nMoyennes par classe :\n", data.groupby("label").mean(numeric_only=True).round(3))

    FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(FEATURES_PATH, index=False)
    print(f"\nCaractéristiques sauvegardées : {data.shape} -> {FEATURES_PATH}")

    fig, ax = plt.subplots(figsize=(6, 4))
    for lab, name, color in ((0, "normal", "tab:blue"), (1, "suspect", "tab:red")):
        ax.hist(data.loc[data["label"] == lab, "entropy"], bins=25, alpha=0.6,
                label=name, color=color)
    ax.set_xlabel("Entropie de Shannon du nom (bits)")
    ax.set_ylabel("Nombre de domaines")
    ax.set_title("Entropie par classe")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURE_PATH, dpi=120)
    print(f"Figure : {FIGURE_PATH}")


if __name__ == "__main__":
    main()
