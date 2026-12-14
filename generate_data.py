"""Génération d'un jeu de données synthétique de noms de domaine.

label = 0 : domaine normal      label = 1 : domaine suspect (type DGA)

Trois familles de domaines suspects, de difficulté croissante :
  1. chaînes alphanumériques aléatoires (DGA classique)
  2. chaînes de lettres aléatoires
  3. DGA « dictionnaire » (mots collés) : ressemble à un domaine normal,
     ce qui rend la classification non triviale.

Usage : python src/generate_data.py
"""
import string

import numpy as np
import pandas as pd

from config import RAW_PATH, SEED

WORDS = [
    "shop", "bank", "cloud", "news", "mail", "game", "photo", "music", "travel", "sport",
    "health", "school", "market", "tech", "media", "food", "book", "radio", "video", "store",
    "home", "garden", "auto", "city", "world", "green", "blue", "smart", "web", "data",
    "paper", "light", "river", "mountain", "ocean", "stone", "forest", "design", "studio", "team",
    "livre", "maison", "voyage", "cuisine", "santé", "ecole", "jeux", "banque", "ciel", "monde",
]
WORDS = [w.replace("é", "e") for w in WORDS]
CONSONANTS, VOWELS = "bcdfghjklmnprstvz", "aeiou"
COMMON_TLDS = ["com", "org", "net", "fr", "io"]
RARE_TLDS = ["xyz", "top", "tk", "ml", "cc", "ru", "info"]


def _words_name(rng):
    k = rng.integers(1, 3)
    parts = [str(rng.choice(WORDS)) for _ in range(k)]
    sep = "-" if (k == 2 and rng.random() < 0.15) else ""
    return sep.join(parts)


def _brand_name(rng):
    """Nom inventé mais prononçable (consonne + voyelle)."""
    return "".join(str(rng.choice(list(CONSONANTS))) + str(rng.choice(list(VOWELS)))
                   for _ in range(rng.integers(2, 5)))


def _normal_name(rng):
    r = rng.random()
    if r < 0.60:
        return _words_name(rng)
    if r < 0.85:
        return _brand_name(rng)
    return _words_name(rng) + str(rng.integers(1, 100))     # ex. shop24


def _suspicious_name(rng):
    r = rng.random()
    if r < 0.50:
        alphabet = list(string.ascii_lowercase + string.digits)
        return "".join(rng.choice(alphabet, size=rng.integers(10, 25)))
    if r < 0.75:
        return "".join(rng.choice(list(string.ascii_lowercase), size=rng.integers(8, 19)))
    k = rng.integers(2, 4)
    return "".join(str(rng.choice(WORDS)) for _ in range(k)) + \
        (str(rng.integers(1, 1000)) if rng.random() < 0.4 else "")


def _tld(rng, suspicious):
    p_rare = 0.70 if suspicious else 0.12
    pool = RARE_TLDS if rng.random() < p_rare else COMMON_TLDS
    return str(rng.choice(pool))


def generate(n_normal=700, n_suspicious=500, seed=SEED):
    """Retourne un DataFrame (domain, label) sans doublon, mélangé."""
    rng = np.random.default_rng(seed)
    rows, seen = [], set()
    for label, n, make in ((0, n_normal, _normal_name), (1, n_suspicious, _suspicious_name)):
        count = 0
        while count < n:
            domain = f"{make(rng)}.{_tld(rng, bool(label))}"
            if domain not in seen:
                seen.add(domain)
                rows.append((domain, label))
                count += 1
    df = pd.DataFrame(rows, columns=["domain", "label"])
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


def main():
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = generate()
    df.to_csv(RAW_PATH, index=False)
    print(f"Jeu de données généré : {df.shape} -> {RAW_PATH}")
    print(df["label"].value_counts().rename({0: "normal", 1: "suspect"}).to_string())


if __name__ == "__main__":
    main()
