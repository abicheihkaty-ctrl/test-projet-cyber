"""Entropie de Shannon et caractéristiques lexicales d'un nom de domaine."""
import numpy as np
import pandas as pd

VOWELS = set("aeiou")
COMMON_TLDS = {"com", "org", "net", "fr", "io"}


def shannon_entropy(text):
    """H = -sum(p_i * log2(p_i)) sur la fréquence des caractères de `text`."""
    if len(text) == 0:
        return 0.0
    _, counts = np.unique(list(text), return_counts=True)
    p = counts / len(text)
    return float(-np.sum(p * np.log2(p)))


def max_consonant_run(text):
    """Longueur de la plus longue suite de consonnes (lettres uniquement)."""
    best = run = 0
    for ch in text:
        if ch.isalpha() and ch not in VOWELS:
            run += 1
            best = max(best, run)
        else:
            run = 0
    return best


def extract_features(domain):
    """Caractéristiques calculées sur le nom (sans extension) + l'extension."""
    name, _, tld = domain.rpartition(".")
    letters = [c for c in name if c.isalpha()]
    n = len(name)
    return {
        "length": n,
        "entropy": shannon_entropy(name),
        "digit_ratio": sum(c.isdigit() for c in name) / n,
        "vowel_ratio": (sum(c in VOWELS for c in letters) / len(letters)) if letters else 0.0,
        "n_hyphens": name.count("-"),
        "max_consonant_run": max_consonant_run(name),
        "tld_common": int(tld in COMMON_TLDS),
    }


def build_features(df):
    """DataFrame (domain, label) -> DataFrame (domain, caractéristiques..., label)."""
    feats = pd.DataFrame([extract_features(d) for d in df["domain"]])
    return pd.concat([df[["domain"]].reset_index(drop=True), feats,
                      df[["label"]].reset_index(drop=True)], axis=1)
