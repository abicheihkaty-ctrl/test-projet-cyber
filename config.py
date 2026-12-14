"""Chemins relatifs au projet et graine aléatoire (reproductibilité)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "domains.csv"
FEATURES_PATH = ROOT / "data" / "processed" / "features.csv"
PREDICTIONS_PATH = ROOT / "data" / "processed" / "predictions.csv"
TREE_PATH = ROOT / "data" / "processed" / "tree.json"
METRICS_PATH = ROOT / "data" / "processed" / "metrics.json"
FIGURE_PATH = ROOT / "data" / "processed" / "entropie_par_classe.png"

SEED = 42
