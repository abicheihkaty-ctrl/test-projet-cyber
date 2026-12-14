import numpy as np
from decision_tree import DecisionTreeScratch, metrics
from features import extract_features, shannon_entropy


def test_shannon_entropy():
    assert shannon_entropy("aaaa") == 0.0
    assert abs(shannon_entropy("abab") - 1.0) < 1e-9
    assert shannon_entropy("xk3j9qz2v") > shannon_entropy("google")


def test_features():
    f = extract_features("shop24.com")
    assert f["length"] == 6 and f["tld_common"] == 1 and abs(f["digit_ratio"] - 2 / 6) < 1e-9


def test_information_gain_perfect_split():
    t = DecisionTreeScratch()
    y = np.array([0, 0, 1, 1])
    assert abs(t._information_gain(y, y[:2], y[2:]) - 1.0) < 1e-9


def test_tree_learns_threshold_and_depth():
    X = np.array([[1], [2], [3], [10], [11], [12]], dtype=float)
    y = np.array([0, 0, 0, 1, 1, 1])
    clf = DecisionTreeScratch(max_depth=2).fit(X, y)
    assert (clf.predict(X) == y).all() and 3 < clf.tree["threshold"] < 10
    rng = np.random.default_rng(0)
    deep = DecisionTreeScratch(max_depth=3).fit(rng.random((80, 3)), rng.integers(0, 2, 80))
    assert deep.depth() <= 3


def test_metrics():
    r = metrics([1, 1, 0, 0], [1, 0, 0, 1])
    assert (r["tp"], r["fn"], r["fp"], r["tn"]) == (1, 1, 1, 1) and r["accuracy"] == 0.5


def test_no_sklearn():
    import pathlib
    for p in pathlib.Path("src").glob("*.py"):
        code = p.read_text(encoding="utf-8")
        assert "import sklearn" not in code and "from sklearn" not in code
