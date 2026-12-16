"""metrics.py testleri. Çalıştırma: python -m pytest tests/  (ya da: python tests/test_metrics.py)"""
import os
import sys
import tempfile

import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score, f1_score,
                             mean_absolute_error, roc_auc_score)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from metrics import compute_metrics, summarize_results  # noqa: E402

LABELS = [0, 1, 2, 3]
REQUIRED = ("accuracy", "balanced_acc", "macro_f1", "f1_per_class")


def _random_probs(rng, n, k=4):
    p = rng.random((n, k)).astype(np.float32)
    return p / p.sum(1, keepdims=True)


def test_matches_sklearn():
    rng = np.random.default_rng(0)
    for _ in range(20):
        y = rng.integers(0, 4, 585)
        p = _random_probs(rng, 585)
        pred = p.argmax(1)
        m = compute_metrics(y, p)
        assert np.isclose(m["accuracy"], accuracy_score(y, pred))
        assert np.isclose(m["balanced_acc"], balanced_accuracy_score(y, pred))
        assert np.isclose(m["macro_f1"], f1_score(y, pred, labels=LABELS, average="macro", zero_division=0))
        assert np.allclose(m["f1_per_class"], f1_score(y, pred, labels=LABELS, average=None, zero_division=0))
        assert np.isclose(m["qwk"], cohen_kappa_score(y, pred, weights="quadratic"))
        assert np.isclose(m["mae"], mean_absolute_error(y, pred))
        assert np.isclose(m["roc_auc_macro"], roc_auc_score(y, p, multi_class="ovr", average="macro", labels=LABELS))


def test_required_keys_and_types():
    rng = np.random.default_rng(1)
    m = compute_metrics(rng.integers(0, 4, 50), _random_probs(rng, 50))
    for key in REQUIRED:
        assert key in m
    assert len(m["f1_per_class"]) == 4
    assert all(isinstance(m[k], float) for k in ("accuracy", "balanced_acc", "macro_f1"))


def test_class_never_predicted():
    # Her şeye 2+ diyen model: hata vermemeli, 0/1+/3+ F1'i 0 olmalı.
    y = np.array([0, 1, 2, 2, 3, 3, 1, 2])
    p = np.tile([0.1, 0.2, 0.6, 0.1], (len(y), 1))
    m = compute_metrics(y, p)
    assert m["f1_per_class"][0] == 0 and m["f1_per_class"][1] == 0 and m["f1_per_class"][3] == 0
    assert np.isclose(m["accuracy"], 3 / 8)
    assert np.isclose(m["balanced_acc"], 0.25)
    assert np.isclose(m["qwk"], 0.0)


def test_class_missing_from_ground_truth():
    # Doğrulamada 0 sınıfı yok (küçük --limit koşularında olabilir): AUC makro NaN, diğerleri sayı.
    rng = np.random.default_rng(2)
    y = rng.integers(1, 4, 40)
    p = _random_probs(rng, 40)
    m = compute_metrics(y, p)
    assert np.isnan(m["roc_auc_macro"]) and np.isnan(m["roc_auc_per_class"][0])
    assert np.isclose(m["balanced_acc"], balanced_accuracy_score(y, p.argmax(1)))
    assert not np.isnan(m["macro_f1"])


def test_single_class_and_perfect():
    y = np.full(10, 2)
    p = np.tile([0, 0, 1, 0], (10, 1)).astype(float)
    m = compute_metrics(y, p)
    assert m["accuracy"] == 1.0 and m["balanced_acc"] == 1.0
    assert np.isnan(m["qwk"])  # tek sınıfta kappa tanımsız
    y = np.array([0, 1, 2, 3])
    m = compute_metrics(y, np.eye(4))
    assert m["macro_f1"] == 1.0 and m["qwk"] == 1.0 and m["mae"] == 0.0 and m["roc_auc_macro"] == 1.0


def test_float16_probs():
    # AMP ile gelen olasılıklar toplamı tam 1 olmayabilir.
    rng = np.random.default_rng(3)
    y = rng.integers(0, 4, 100)
    p = _random_probs(rng, 100).astype(np.float16)
    m = compute_metrics(y, p)
    assert not np.isnan(m["roc_auc_macro"])


def test_summarize_results():
    rows = [
        "exp,run,model,seed,val_macro_f1,val_balanced_acc,val_accuracy,test_macro_f1,test_balanced_acc",
        "E1,dw_cnn_42,dw_cnn,42,0.85,0.80,0.88,,",
        "E1,dw_cnn_43,dw_cnn,43,0.86,0.81,0.89,,",
        "E1,dw_cnn_44,dw_cnn,44,0.87,0.82,0.90,,",
        "E1,plain_cnn_42,plain_cnn,42,0.80,0.75,0.85,,",
        "E2,dw_cnn_he_42,dw_cnn,42,0.70,0.65,0.75,,",
    ]
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
        f.write("\n".join(rows) + "\n")
        path = f.name
    s = summarize_results(path)
    os.unlink(path)
    dw = s[(s.exp == "E1") & (s.config == "dw_cnn")].iloc[0]
    assert dw.n_seeds == 3
    assert np.isclose(dw.val_macro_f1_mean, 0.86) and np.isclose(dw.val_macro_f1_std, 0.01)
    assert dw.val_macro_f1 == "0.860 ± 0.010"
    assert "test_macro_f1" not in s.columns  # tamamen boş sütun atlanır
    assert set(s.config) == {"dw_cnn", "plain_cnn", "dw_cnn_he"}


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
