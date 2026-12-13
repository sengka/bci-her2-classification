"""BCI veri seti: dosya adından sınıf çıkaran Dataset ve eğitim/doğrulama bölmesi.

Her görüntünün HER2 sınıfı dosya adından okunur:
    00004_train_1+.png  ->  sınıf "1+"  ->  hedef etiket 1

Sınıf adı -> hedef etiket eşlemesi:
    0 -> 0,  1+ -> 1,  2+ -> 2,  3+ -> 3

Ortak sözleşme (yol haritası, bölüm 4):
    BCIDataset(root, transform)  ->  her örnek (görüntü, etiket, dosya_adı)
"""
import os
import random
import re
from collections import Counter

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

# Sınıf adlarının sırası, hedef etiketin sırasıdır: CLASS_NAMES[etiket] = sınıf adı
CLASS_NAMES = ["0", "1+", "2+", "3+"]
CLASS_TO_LABEL = {name: i for i, name in enumerate(CLASS_NAMES)}

# <sıra_no>_<train|test>_<sınıf>.png
_FILENAME_RE = re.compile(
    r"^(?P<index>\d+)_(?P<split>train|test)_(?P<cls>0|1\+|2\+|3\+)\.png$",
    re.IGNORECASE,
)


def parse_filename(filename):
    """Dosya adından (sıra_no, bölme, sınıf_adı, etiket) çıkarır.

    Dosya adı beklenen biçimde değilse ValueError verir.
    """
    match = _FILENAME_RE.match(os.path.basename(filename))
    if match is None:
        raise ValueError(f"Dosya adı beklenen biçimde değil: {filename!r}")
    cls_name = match.group("cls")
    return (
        int(match.group("index")),
        match.group("split").lower(),
        cls_name,
        CLASS_TO_LABEL[cls_name],
    )


class BCIDataset(Dataset):
    """Bir klasördeki BCI görüntülerini okur, sınıfı dosya adından çıkarır.

    Parametreler
    ------------
    root : str
        PNG dosyalarının bulunduğu klasör (ör. ".../IHC/train").
    transform : callable, isteğe bağlı
        Görüntüye uygulanacak dönüşüm (yeniden boyutlandırma, tensöre çevirme vb.).
    indices : list[int], isteğe bağlı
        Klasördeki sıralı dosya listesinin hangi elemanlarının kullanılacağı.
        Eğitim/doğrulama ayrımında aynı klasörü farklı dönüşümlerle iki kez
        açmak için kullanılır.

    Her örnek (görüntü, etiket, dosya_adı) üçlüsüdür; etiket 0-3 arası tam sayıdır.
    """

    def __init__(self, root, transform=None, indices=None):
        self.root = root
        self.transform = transform

        all_files = sorted(f for f in os.listdir(root) if f.lower().endswith(".png"))
        if not all_files:
            raise FileNotFoundError(f"{root!r} klasöründe .png dosyası bulunamadı.")

        bad = [f for f in all_files if _FILENAME_RE.match(f) is None]
        if bad:
            raise ValueError(
                f"{len(bad)} dosyanın adı beklenen biçimde değil, ilk örnekler: {bad[:5]}"
            )

        if indices is not None:
            all_files = [all_files[i] for i in indices]

        self.files = all_files
        self.labels = [parse_filename(f)[3] for f in all_files]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = os.path.join(self.root, self.files[idx])
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, self.labels[idx], self.files[idx]

    def class_counts(self):
        """Sınıf adına göre örnek sayıları, ör. {'0': 120, '1+': 300, ...}."""
        counts = Counter(self.labels)
        return {name: counts.get(i, 0) for i, name in enumerate(CLASS_NAMES)}


class CachedBCIDataset(Dataset):
    """`cache_images.py`'nin ürettiği .npz dosyasından okur (disk okuması yok, çok hızlı).

    BCIDataset ile aynı sözleşme: her örnek (görüntü, etiket, dosya_adı). Görüntü, `transform`
    verilmezse PIL görüntüsü olarak döner. Böylece aynı torchvision dönüşümleri iki sınıfta da çalışır.
    `indices` ile eğitim/doğrulama alt kümesi seçilir.
    """

    def __init__(self, npz_path, transform=None, indices=None):
        data = np.load(npz_path)
        images, labels, names = data["images"], data["labels"], data["names"]
        if indices is not None:
            images, labels, names = images[indices], labels[indices], names[indices]
        self.images = images
        self.labels = [int(x) for x in labels]
        self.files = [str(x) for x in names]
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        image = Image.fromarray(self.images[idx])
        if self.transform is not None:
            image = self.transform(image)
        return image, self.labels[idx], self.files[idx]

    def class_counts(self):
        counts = Counter(self.labels)
        return {name: counts.get(i, 0) for i, name in enumerate(CLASS_NAMES)}


def stratified_train_val_indices(labels, val_fraction=0.15, seed=42):
    """Etiket listesini sınıf oranlarını koruyarak eğitim ve doğrulama indekslerine böler.

    Her sınıf kendi içinde karıştırılır ve ayrı ayrı bölünür. Aynı `seed` her zaman
    aynı bölmeyi verir. Döndürülen listeler sıralıdır.
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction 0 ile 1 arasında olmalı.")

    rng = random.Random(seed)
    by_class = {}
    for idx, lab in enumerate(labels):
        by_class.setdefault(lab, []).append(idx)

    train_idx, val_idx = [], []
    for lab in sorted(by_class):
        members = by_class[lab][:]
        rng.shuffle(members)
        # Her sınıftan en az 1 örnek doğrulamaya girsin (sınıf çok küçükse bile)
        n_val = max(1, round(len(members) * val_fraction))
        if n_val >= len(members):
            raise ValueError(f"Sınıf {lab} için yeterli örnek yok ({len(members)}).")
        val_idx.extend(members[:n_val])
        train_idx.extend(members[n_val:])

    return sorted(train_idx), sorted(val_idx)


if __name__ == "__main__":
    # Hızlı kontrol: python bci_data.py /yol/BCI_dataset/IHC/train
    import sys

    root = sys.argv[1]
    full = BCIDataset(root)
    print(f"{root}: {len(full)} görüntü, sınıf sayıları = {full.class_counts()}")
    tr, va = stratified_train_val_indices(full.labels)
    print(f"eğitim = {len(tr)}, doğrulama = {len(va)}")
    print("doğrulama sınıf sayıları =", BCIDataset(root, indices=va).class_counts())
