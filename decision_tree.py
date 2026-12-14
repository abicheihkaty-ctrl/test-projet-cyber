"""Arbre de décision (Entropie + Gain d'information) implémenté from scratch.

Aucun import de scikit-learn : seulement numpy (et pandas pour lire le CSV).
Usage : python src/decision_tree.py
"""
import json

import numpy as np
import pandas as pd

from config import FEATURES_PATH, METRICS_PATH, PREDICTIONS_PATH, SEED, TREE_PATH


class DecisionTreeScratch:
    def __init__(self, max_depth=5, min_samples_split=2, min_gain=1e-7):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_gain = min_gain
        self.tree = None
        self.feature_names = None
        self.importances_ = None

    # ---- Entropie de Shannon : H(S) = -sum(p_i * log2(p_i)) ----
    @staticmethod
    def _entropy(y):
        if len(y) == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        probs = counts / len(y)
        probs = probs[probs > 0]                      # évite log2(0)
        return float(-np.sum(probs * np.log2(probs)))

    # ---- Gain = H(parent) - (n_g/n)*H(gauche) - (n_d/n)*H(droite) ----
    def _information_gain(self, y, y_left, y_right):
        n = len(y)
        w_left, w_right = len(y_left) / n, len(y_right) / n
        return self._entropy(y) - (w_left * self._entropy(y_left) + w_right * self._entropy(y_right))

    # ---- Meilleure coupure : chaque attribut, chaque seuil ----
    def _best_split(self, X, y):
        best_f, best_t, best_gain = None, None, 0.0
        for f in range(X.shape[1]):
            values = np.unique(X[:, f])
            if len(values) < 2:
                continue
            for t in (values[:-1] + values[1:]) / 2:  # milieux entre valeurs distinctes
                mask = X[:, f] <= t
                gain = self._information_gain(y, y[mask], y[~mask])
                if gain > best_gain:
                    best_f, best_t, best_gain = f, float(t), gain
        return best_f, best_t, best_gain

    @staticmethod
    def _leaf(y):
        values, counts = np.unique(y, return_counts=True)
        return {"leaf": True, "class": int(values[np.argmax(counts)]),
                "n": int(len(y)), "proba": float(counts.max() / len(y))}

    # ---- Construction récursive ----
    def _build_tree(self, X, y, depth=0):
        if (self._entropy(y) == 0.0 or depth >= self.max_depth
                or len(y) < self.min_samples_split):
            return self._leaf(y)
        f, t, gain = self._best_split(X, y)
        if f is None or gain < self.min_gain:
            return self._leaf(y)
        mask = X[:, f] <= t
        self.importances_[f] += len(y) * gain
        return {"leaf": False, "feature": int(f), "threshold": t, "gain": float(gain),
                "n": int(len(y)),
                "left": self._build_tree(X[mask], y[mask], depth + 1),
                "right": self._build_tree(X[~mask], y[~mask], depth + 1)}

    def fit(self, X, y, feature_names=None):
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        self.feature_names = list(feature_names) if feature_names is not None \
            else [f"x{i}" for i in range(X.shape[1])]
        self.importances_ = np.zeros(X.shape[1])
        self.tree = self._build_tree(X, y)
        total = self.importances_.sum()
        if total > 0:
            self.importances_ = self.importances_ / total
        return self

    # ---- Prédiction ----
    @staticmethod
    def _predict_one(x, node):
        while not node["leaf"]:
            node = node["left"] if x[node["feature"]] <= node["threshold"] else node["right"]
        return node["class"]

    def predict(self, X):
        if self.tree is None:
            raise RuntimeError("Appeler fit() avant predict().")
        return np.array([self._predict_one(x, self.tree) for x in np.asarray(X, dtype=float)])

    # ---- Outils ----
    def depth(self, node=None):
        node = self.tree if node is None else node
        return 0 if node["leaf"] else 1 + max(self.depth(node["left"]), self.depth(node["right"]))

    def export_text(self, node=None, indent=""):
        node = self.tree if node is None else node
        if node["leaf"]:
            lab = "SUSPECT" if node["class"] == 1 else "normal"
            return f"{indent}-> {lab} (n={node['n']}, confiance={node['proba']:.0%})\n"
        name = self.feature_names[node["feature"]]
        return (f"{indent}si {name} <= {node['threshold']:.3f} :\n"
                + self.export_text(node["left"], indent + "    ")
                + f"{indent}sinon :\n"
                + self.export_text(node["right"], indent + "    "))

    def save(self, path):
        data = {"max_depth": self.max_depth, "feature_names": self.feature_names,
                "importances": self.importances_.tolist(), "tree": self.tree}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        model = cls(max_depth=data["max_depth"])
        model.feature_names = data["feature_names"]
        model.importances_ = np.array(data["importances"])
        model.tree = data["tree"]
        return model


# ---------------- Évaluation (sans bibliothèque ML) ----------------
def train_test_split(X, y, test_size=0.2, seed=SEED):
    idx = np.random.default_rng(seed).permutation(len(y))
    cut = int((1 - test_size) * len(y))
    return idx[:cut], idx[cut:]


def metrics(y_true, y_pred):
    """Classe positive = suspect (1). Retourne accuracy, precision, recall, F1, confusion."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    div = lambda a, b: a / b if b else 0.0
    precision, recall = div(tp, tp + fp), div(tp, tp + fn)
    return {"accuracy": div(tp + tn, len(y_true)), "precision": precision, "recall": recall,
            "f1": div(2 * precision * recall, precision + recall),
            "tn": tn, "fp": fp, "fn": fn, "tp": tp}


def main(max_depth=5):
    df = pd.read_csv(FEATURES_PATH)
    features = [c for c in df.columns if c not in ("domain", "label")]
    X, y = df[features].values, df["label"].values
    tr, te = train_test_split(X, y)

    clf = DecisionTreeScratch(max_depth=max_depth).fit(X[tr], y[tr], feature_names=features)
    m_train, m_test = metrics(y[tr], clf.predict(X[tr])), metrics(y[te], clf.predict(X[te]))

    print(f"Entraînement : {len(tr)} domaines | Test : {len(te)} domaines (jamais vus)")
    print(f"Accuracy train = {m_train['accuracy']:.4f} | test = {m_test['accuracy']:.4f}")
    print(f"Test -> précision {m_test['precision']:.4f} | rappel {m_test['recall']:.4f} "
          f"| F1 {m_test['f1']:.4f}")
    print(f"Matrice de confusion test [[TN, FP], [FN, TP]] = "
          f"[[{m_test['tn']}, {m_test['fp']}], [{m_test['fn']}, {m_test['tp']}]]")
    print("\nRègles apprises :\n" + clf.export_text())

    out = df.iloc[te][["domain", "label"]].copy()
    out["prediction"] = clf.predict(X[te])
    out.to_csv(PREDICTIONS_PATH, index=False)
    clf.save(TREE_PATH)
    METRICS_PATH.write_text(json.dumps({"train": m_train, "test": m_test,
                                        "max_depth": max_depth}, indent=2), encoding="utf-8")
    print(f"Résultats sauvegardés dans {PREDICTIONS_PATH.parent}")


if __name__ == "__main__":
    main()
