"""Metrik modülü (Kişi 2, G1).

İki iş yapar:

1. ``compute_metrics(y_true, y_prob)``: train.py her epoch doğrulamada bunu çağırır.
   Girdi: ``y_true`` (N,) int etiket (0, 1, 2, 3 = 0, 1+, 2+, 3+), ``y_prob`` (N, 4) softmax olasılığı.
   Çıktı: sözlük. Zorunlu anahtarlar (train.py okur): ``accuracy``, ``balanced_acc``, ``macro_f1``, ``f1_per_class``.
   Ek anahtarlar: ``weighted_f1``, ``precision_per_class``, ``recall_per_class``, ``support_per_class``,
   ``roc_auc_macro``, ``roc_auc_per_class``, ``qwk``, ``mae``, ``confusion_matrix``.
   Bir sınıf hiç tahmin edilmediğinde ya da doğrulamada hiç bulunmadığında hata vermez: o sınıfın F1/kesinlik/duyarlılığı 0
   olur, hesaplanamayan ROC-AUC NaN olur.

2. ``summarize_results(csv_path)``: results.csv'yi okur, her deney ayarı için tohumlar (42, 43, 44) üzerinden
   ortalama ± std tablosu üretir. Komut satırından da çalışır:

       python src/metrics.py --results /content/drive/MyDrive/bci-her2-classification/results.csv --exp E1
"""

import argparse
import re

import numpy as np

NUM_CLASSES = 4
LABELS = list(range(NUM_CLASSES))


# ---------------------------------------------------------------------------
# 1) Epoch başına metrikler
# ---------------------------------------------------------------------------

def _safe_div(num, den):
    """num / den; payda 0 ise 0 (sklearn'deki zero_division=0 ile aynı davranış)."""
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    out = np.zeros_like(num)
    np.divide(num, den, out=out, where=den > 0)
    return out


def _confusion(y_true, y_pred, k):
    """Satır = gerçek sınıf, sütun = tahmin. np.bincount ile hızlı."""
    return np.bincount(y_true * k + y_pred, minlength=k * k).reshape(k, k)


def _quadratic_kappa(cm):
    """Karesel ağırlıklı Cohen kappa (QWK), karışıklık matrisinden.

    sklearn.metrics.cohen_kappa_score(weights="quadratic") ile aynı sonucu verir. Tanımsız olduğunda
    (örn. tüm gerçek ve tahminler tek sınıfta) NaN döner.
    """
    k = cm.shape[0]
    n = cm.sum()
    if n == 0:
        return float("nan")
    idx = np.arange(k)
    w = (idx[:, None] - idx[None, :]) ** 2 / (k - 1) ** 2
    expected = np.outer(cm.sum(1), cm.sum(0)) / n
    den = (w * expected).sum()
    if den == 0:
        return float("nan")
    return float(1.0 - (w * cm).sum() / den)


def _roc_auc_ovr(y_true, y_prob, k):
    """Sınıf başına one-vs-rest ROC-AUC. Doğrulamada pozitif ya da negatif örneği olmayan sınıf NaN."""
    from sklearn.metrics import roc_auc_score

    aucs = []
    for c in range(k):
        pos = y_true == c
        if pos.all() or not pos.any():
            aucs.append(float("nan"))
            continue
        try:
            aucs.append(float(roc_auc_score(pos.astype(int), y_prob[:, c])))
        except ValueError:
            aucs.append(float("nan"))
    return aucs


def compute_metrics(y_true, y_prob, num_classes=NUM_CLASSES, with_auc=True):
    """Sınıflandırma metrikleri.

    Args:
        y_true: (N,) int gerçek etiketler (0..num_classes-1).
        y_prob: (N, num_classes) sınıf olasılıkları (softmax). Tahmin = argmax.
        num_classes: sınıf sayısı (varsayılan 4).
        with_auc: False verilirse ROC-AUC hesaplanmaz (NaN yazılır); çok sık çağrılan yerlerde hız için.

    Returns:
        dict. Skaler değerler Python float, listeler Python list (JSON/CSV'ye doğrudan yazılabilir).
    """
    y_true = np.asarray(y_true).astype(np.int64).ravel()
    y_prob = np.asarray(y_prob, dtype=np.float64)
    if y_prob.ndim != 2 or y_prob.shape[1] != num_classes:
        raise ValueError(f"y_prob (N, {num_classes}) olmalı, gelen: {y_prob.shape}")
    if y_prob.shape[0] != y_true.shape[0]:
        raise ValueError(f"y_true ({y_true.shape[0]}) ve y_prob ({y_prob.shape[0]}) uzunlukları farklı")
    k = num_classes
    y_pred = y_prob.argmax(1)

    cm = _confusion(y_true, y_pred, k)
    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(1)          # gerçekte o sınıftan kaç örnek
    predicted = cm.sum(0)        # o sınıfa kaç tahmin
    n = int(cm.sum())

    precision = _safe_div(tp, predicted)
    recall = _safe_div(tp, support)
    f1 = _safe_div(2 * precision * recall, precision + recall)

    # Dengeli doğruluk: doğrulamada bulunan sınıfların duyarlılık ortalaması (sklearn balanced_accuracy_score ile aynı).
    present = support > 0
    balanced_acc = float(recall[present].mean()) if present.any() else 0.0

    if with_auc and n > 0:
        auc_per_class = _roc_auc_ovr(y_true, y_prob, k)
        valid = [a for a in auc_per_class if not np.isnan(a)]
        # Bir sınıf eksikse makro ortalama tanımsız sayılır (sınıflar arası adil karşılaştırma için).
        roc_auc_macro = float(np.mean(valid)) if len(valid) == k else float("nan")
    else:
        auc_per_class = [float("nan")] * k
        roc_auc_macro = float("nan")

    return {
        "accuracy": float(tp.sum() / n) if n else 0.0,
        "balanced_acc": balanced_acc,
        "macro_f1": float(f1.mean()),
        "weighted_f1": float((f1 * support).sum() / n) if n else 0.0,
        "f1_per_class": f1.tolist(),
        "precision_per_class": precision.tolist(),
        "recall_per_class": recall.tolist(),
        "support_per_class": support.astype(int).tolist(),
        "roc_auc_macro": roc_auc_macro,
        "roc_auc_per_class": auc_per_class,
        "qwk": _quadratic_kappa(cm),
        # Sıralı hata: |gerçek - tahmin| ortalaması (sınıf adımı cinsinden; 0 -> 3+ hatası 3 sayılır).
        "mae": float(np.abs(y_true - y_pred).mean()) if n else float("nan"),
        "confusion_matrix": cm.astype(int).tolist(),
    }


# ---------------------------------------------------------------------------
# 2) results.csv özeti: tohumlar üzerinden ortalama ± std
# ---------------------------------------------------------------------------

DEFAULT_SUMMARY_METRICS = ("val_macro_f1", "val_balanced_acc", "val_accuracy",
                           "test_macro_f1", "test_balanced_acc")


def _config_name(run, seed):
    """'dw_cnn_lr3e-4_42' -> 'dw_cnn_lr3e-4' (run adının sonundaki _<tohum> atılır)."""
    run = str(run)
    seed_str = str(seed).split(".")[0]
    return re.sub(rf"_{re.escape(seed_str)}$", "", run)


def summarize_results(csv_path, metrics=DEFAULT_SUMMARY_METRICS, exp=None, ddof=1, decimals=3):
    """results.csv'den deney ayarı başına ortalama ± std tablosu.

    Ayar = (exp, run adından tohum çıkarılmış hali). train.py run adını ``<model>[_<tag>]_<tohum>`` diye yazdığı için
    aynı ayarın farklı tohumları aynı gruba düşer. Aynı ayar aynı tohumla birden fazla kez koşulduysa son satır alınır.

    Args:
        csv_path: results.csv yolu.
        metrics: özetlenecek sütunlar (CSV'de olmayan ya da tamamen boş olanlar atlanır).
        exp: yalnızca bu deney(ler) (str ya da liste). None = hepsi.
        ddof: std için serbestlik derecesi düzeltmesi (1 = örneklem std, pandas varsayılanı).
        decimals: "ortalama ± std" metnindeki ondalık hane.

    Returns:
        pandas.DataFrame: her satır bir ayar. Sütunlar: exp, config, model, n_seeds, seeds, her metrik için
        <metrik>_mean, <metrik>_std ve okunur <metrik> ("0.861 ± 0.011") sütunu.
    """
    import pandas as pd

    df = pd.read_csv(csv_path)
    if df.empty:
        return pd.DataFrame()
    if exp is not None:
        exps = [exp] if isinstance(exp, str) else list(exp)
        df = df[df["exp"].astype(str).isin(exps)]
    df = df.copy()
    df["config"] = [_config_name(r, s) for r, s in zip(df["run"], df["seed"])]
    df = df.drop_duplicates(subset=["exp", "config", "seed"], keep="last")

    metrics = [m for m in metrics if m in df.columns]
    for m in metrics:
        df[m] = pd.to_numeric(df[m], errors="coerce")
    metrics = [m for m in metrics if df[m].notna().any()]

    rows = []
    for (e, cfg), g in df.groupby(["exp", "config"], sort=False):
        row = {"exp": e, "config": cfg,
               "model": g["model"].iloc[0] if "model" in g else "",
               "n_seeds": int(g["seed"].nunique()),
               "seeds": ",".join(str(s) for s in sorted(g["seed"].unique()))}
        for m in metrics:
            vals = g[m].dropna()
            mean = float(vals.mean()) if len(vals) else float("nan")
            std = float(vals.std(ddof=ddof)) if len(vals) > ddof else float("nan")
            row[f"{m}_mean"] = mean
            row[f"{m}_std"] = std
            if np.isnan(mean):
                row[m] = ""
            elif np.isnan(std):
                row[m] = f"{mean:.{decimals}f}"
            else:
                row[m] = f"{mean:.{decimals}f} ± {std:.{decimals}f}"
        rows.append(row)
    return pd.DataFrame(rows)


def _main():
    p = argparse.ArgumentParser(description="results.csv -> tohumlar üzerinden ortalama ± std tablosu")
    p.add_argument("--results", required=True, help="results.csv yolu")
    p.add_argument("--exp", nargs="*", default=None, help="yalnızca bu deneyler (örn. E1 E2)")
    p.add_argument("--metrics", nargs="*", default=list(DEFAULT_SUMMARY_METRICS))
    p.add_argument("--decimals", type=int, default=3)
    p.add_argument("--out", default=None, help="özeti CSV olarak da kaydet")
    args = p.parse_args()

    summary = summarize_results(args.results, args.metrics, args.exp, decimals=args.decimals)
    if summary.empty:
        print("Özetlenecek satır yok.")
        return
    shown = [m for m in args.metrics if m in summary.columns]
    table = summary[["exp", "config", "n_seeds"] + shown]
    try:
        print(table.to_markdown(index=False))
    except ImportError:  # tabulate kurulu değilse
        print(table.to_string(index=False))
    if args.out:
        summary.to_csv(args.out, index=False)
        print(f"Kaydedildi: {args.out}")


if __name__ == "__main__":
    _main()
