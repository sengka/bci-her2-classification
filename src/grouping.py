"""Gruplu eğitim/doğrulama bölmesi (E6): yaklaşık hasta/slayt sızıntısını ölçmek için.

Sorun: BCI'nin resmi bölmesi rastgele ve yama (patch) düzeyinde. Aynı hastanın/slaydın birbirine çok benzeyen
yamaları hem eğitime hem doğrulamaya düşebilir, bu yüzden doğrulama skoru iyimser çıkar. Veride hasta ya da
slayt numarası YOK, o yüzden gruplar yaklaşık olarak bulunur:

    1. Her yamadan basit renk özellikleri çıkar (kanal ortalaması, standart sapması, 12 aralıklı histogram).
       Aynı slaydın yamaları boya/renk bakımından birbirine benzer.
    2. Özellikleri standartlaştırıp KMeans ile `n_clusters` kümeye ayır. Küme = grup.
    3. Aynı grubu tek tarafa koy (StratifiedGroupKFold), sınıf oranlarını olabildiğince koru.

Gruplama için varsayılan olarak H&E görüntüleri kullanılır: H&E rengi slayta/boyama partisine bağlıdır,
IHC rengi ise HER2 skoruna (kahverengi yoğunluk) bağlıdır, yani IHC'den kümelemek grupları sınıfla karıştırırdı.
H&E ve IHC dosya adları aynı olduğu için gruplar dosya adıyla eşlenir.

SINIRLAR (raporda açıkça yazılmalı): Bu kümeler gerçek hasta kimliği değildir, yaklaşıktır. Aynı hastanın
farklı renkteki yamaları farklı kümeye düşebilir. Bu bölme sızıntıyı tamamen kaldırmaz, sadece azaltır.
Gruplu bölmede skor düşüyorsa, rastgele bölmenin iyimser olduğuna kanıttır. Düşmüyorsa sızıntının bu yolla
ölçülebilir olmadığı anlamına gelir, sızıntı olmadığı anlamına gelmez.

Komut satırı (eğitim yapmadan bölmeyi inceler):
    python src/grouping.py --cache /content/cache
"""
import argparse
import os

import numpy as np
from sklearn.cluster import KMeans
from sklearn.model_selection import StratifiedGroupKFold

HIST_BINS = 12
CHUNK = 256


def color_features(images, stride=4):
    """(N,H,W,3) uint8 -> (N, 3*2 + 3*HIST_BINS) float32. Hız için her 4. piksele bakılır."""
    feats = []
    for start in range(0, len(images), CHUNK):
        x = images[start:start + CHUNK][:, ::stride, ::stride, :].astype(np.float32)
        n = x.shape[0]
        mean = x.mean(axis=(1, 2))
        std = x.std(axis=(1, 2))
        bins = np.minimum((x * HIST_BINS / 256.0).astype(np.int64), HIST_BINS - 1)
        hist = np.zeros((n, 3, HIST_BINS), dtype=np.float32)
        for c in range(3):
            flat = bins[:, :, :, c].reshape(n, -1)
            for b in range(HIST_BINS):
                hist[:, c, b] = (flat == b).mean(axis=1)
        feats.append(np.concatenate([mean, std, hist.reshape(n, -1)], axis=1))
    return np.concatenate(feats, axis=0)


def compute_groups(images, n_clusters=60, seed=42):
    """Renk özelliklerinden KMeans ile grup numaraları (N,) int."""
    f = color_features(images)
    f = (f - f.mean(0)) / (f.std(0) + 1e-6)
    km = KMeans(n_clusters=n_clusters, n_init=3, random_state=seed)
    return km.fit_predict(f).astype(np.int64)


def load_or_make_groups(cache_dir, size, names, group_modality="HE", n_clusters=60, seed=42):
    """`names` (eğitim önbelleğindeki dosya adları, sırayla) için grup dizisi döndürür.

    İlk çağrıda hesaplanıp `cache_dir/groups_<mod>_<boyut>_k<küme>_s<tohum>.npz` olarak saklanır.
    """
    path = os.path.join(cache_dir, f"groups_{group_modality}_{size}_k{n_clusters}_s{seed}.npz")
    if os.path.exists(path):
        data = np.load(path)
        g_names, g = [str(x) for x in data["names"]], data["groups"]
    else:
        src = np.load(os.path.join(cache_dir, f"{group_modality}_train_{size}.npz"))
        g_names = [str(x) for x in src["names"]]
        g = compute_groups(src["images"], n_clusters, seed)
        np.savez(path, names=np.array(g_names), groups=g)
    mapping = dict(zip(g_names, g.tolist()))
    missing = [n for n in names if n not in mapping]
    if missing:
        raise ValueError(f"{len(missing)} dosya adı gruplama önbelleğinde yok (ör. {missing[0]}). "
                         f"H&E ve IHC önbellekleri aynı dosyalardan üretilmiş olmalı.")
    return np.array([mapping[n] for n in names], dtype=np.int64)


def _fold_scores(labels, folds, val_fraction):
    """Her fold için denge puanı (düşük = iyi): boyutun hedeften sapması + sınıf oranlarının genelden sapması."""
    labels = np.asarray(labels)
    k = int(labels.max()) + 1
    overall = np.bincount(labels, minlength=k) / len(labels)
    scores = []
    for _, va in folds:
        p = np.bincount(labels[va], minlength=k) / max(len(va), 1)
        size_err = abs(len(va) / len(labels) - val_fraction) / val_fraction
        class_err = float(np.sum(np.abs(p - overall) / overall))
        scores.append(size_err + class_err)
    return scores


def grouped_folds(labels, groups, val_fraction=0.15, seed=42):
    """StratifiedGroupKFold'un tüm fold'ları: [(train_idx, val_idx), ...] (numpy dizileri)."""
    labels, groups = np.asarray(labels), np.asarray(groups)
    n_splits = max(2, round(1.0 / val_fraction))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(sgkf.split(np.zeros(len(labels)), labels, groups))


def grouped_train_val_indices(labels, groups, val_fraction=0.15, seed=42, fold=None):
    """Aynı grup tek tarafa düşer. -> (train_idx, val_idx) sıralı listeler.

    Gruplar eşit büyüklükte olmadığı için fold'lar dengesiz çıkabilir (doğrulamada çok az örnek ya da
    bir sınıf neredeyse hiç yok). `fold=None` ise boyutu ve sınıf oranları en dengeli fold otomatik seçilir
    (deterministik). Belirli bir fold için 0..n_splits-1 verilir.
    """
    folds = grouped_folds(labels, groups, val_fraction, seed)
    if fold is None:
        scores = _fold_scores(np.asarray(labels), folds, val_fraction)
        fold = int(np.argmin(scores))
    tr, va = folds[fold]
    return sorted(int(i) for i in tr), sorted(int(i) for i in va)


def _main():
    from bci_data import CLASS_NAMES, CachedBCIDataset, stratified_train_val_indices

    ap = argparse.ArgumentParser(description="Gruplu bölmeyi incele (eğitim yapmaz).")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--modality", default="IHC", choices=["IHC", "HE"], help="eğitimde kullanılacak modalite")
    ap.add_argument("--group-modality", default="HE", choices=["IHC", "HE"])
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--n-clusters", type=int, default=60)
    ap.add_argument("--val-fraction", type=float, default=0.15)
    ap.add_argument("--split-seed", type=int, default=42)
    args = ap.parse_args()

    ds = CachedBCIDataset(os.path.join(args.cache, f"{args.modality}_train_{args.size}.npz"))
    groups = load_or_make_groups(args.cache, args.size, ds.files, args.group_modality,
                                 args.n_clusters, args.split_seed)
    sizes = np.bincount(groups)
    print(f"{len(sizes)} grup, boyutlar: en küçük {sizes.min()}, ortanca {int(np.median(sizes))}, "
          f"en büyük {sizes.max()}")

    def counts(idx):
        c = np.bincount([ds.labels[i] for i in idx], minlength=len(CLASS_NAMES))
        return {n: int(v) for n, v in zip(CLASS_NAMES, c)}

    tr_r, va_r = stratified_train_val_indices(ds.labels, args.val_fraction, args.split_seed)
    print(f"rastgele bölme: eğitim={len(tr_r)} doğrulama={len(va_r)} {counts(va_r)}")
    folds = grouped_folds(ds.labels, groups, args.val_fraction, args.split_seed)
    scores = _fold_scores(np.asarray(ds.labels), folds, args.val_fraction)
    best = int(np.argmin(scores))
    print("gruplu bölme, tüm fold'lar (puan düşük = dengeli):")
    for i, (tr, va) in enumerate(folds):
        mark = "  <- otomatik seçilen" if i == best else ""
        print(f"  fold {i}: doğrulama={len(va)} {counts(va)} puan={scores[i]:.2f}{mark}")
    tr_g, va_g = grouped_train_val_indices(ds.labels, groups, args.val_fraction, args.split_seed)
    shared = set(groups[tr_g]) & set(groups[va_g])
    print(f"seçilen fold'da hem eğitimde hem doğrulamada bulunan grup sayısı: {len(shared)} (0 olmalı)")
    shared_r = set(groups[tr_r]) & set(groups[va_r])
    print(f"rastgele bölmede ortak grup sayısı: {len(shared_r)} / {len(sizes)}")


if __name__ == "__main__":
    _main()
