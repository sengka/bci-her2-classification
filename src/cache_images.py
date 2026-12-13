"""BCI görüntülerini bir kere küçültüp .npz dosyasına kaydeder.

1024x1024'lük PNG'leri her epoch'ta diskten okumak eğitimi çok yavaşlatır. Bu betik
her (girdi türü, bölme) için tüm görüntüleri `size` x `size`'a küçültür ve tek dosyaya yazar:

    <out>/<TUR>_<bolme>_<size>.npz     ör. cache/IHC_train_224.npz
        images : (N, size, size, 3) uint8
        labels : (N,) int64, 0-3
        names  : (N,) dosya adları

Kullanım (Colab):
    python src/cache_images.py --root /content/bci/BCI_dataset --out /content/cache --size 224

`--size` değişince (128, 224, 384 ...) çözünürlük ablasyonu (E4) için ayrı dosya üretir.
"""
import argparse
import os
import time

import numpy as np
from PIL import Image

from bci_data import CLASS_NAMES, _FILENAME_RE, parse_filename

MODALITIES = ["IHC", "HE"]
SPLITS = ["train", "test"]


def cache_folder(folder, size):
    files = sorted(f for f in os.listdir(folder) if f.lower().endswith(".png"))
    if not files:
        raise FileNotFoundError(f"{folder!r} klasöründe .png dosyası bulunamadı.")
    bad = [f for f in files if _FILENAME_RE.match(f) is None]
    if bad:
        raise ValueError(f"{len(bad)} dosya adı beklenen biçimde değil, ilk örnekler: {bad[:5]}")

    images = np.empty((len(files), size, size, 3), dtype=np.uint8)
    labels = np.empty(len(files), dtype=np.int64)
    for i, name in enumerate(files):
        with Image.open(os.path.join(folder, name)) as im:
            im = im.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
            images[i] = np.asarray(im)
        labels[i] = parse_filename(name)[3]
    return images, labels, np.array(files)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="BCI_dataset klasörü (içinde HE/ ve IHC/ var)")
    ap.add_argument("--out", required=True, help="önbellek dosyalarının yazılacağı klasör")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--modalities", nargs="+", default=MODALITIES, choices=MODALITIES)
    ap.add_argument("--splits", nargs="+", default=SPLITS, choices=SPLITS)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    for mod in args.modalities:
        for split in args.splits:
            path = os.path.join(args.out, f"{mod}_{split}_{args.size}.npz")
            if os.path.exists(path):
                print(f"{path} zaten var, atlanıyor.")
                continue
            t0 = time.time()
            images, labels, names = cache_folder(os.path.join(args.root, mod, split), args.size)
            np.savez(path, images=images, labels=labels, names=names)
            counts = {CLASS_NAMES[i]: int((labels == i).sum()) for i in range(len(CLASS_NAMES))}
            print(f"{path}: {len(labels)} görüntü, sınıflar = {counts}, "
                  f"{images.nbytes / 1e6:.0f} MB, {time.time() - t0:.0f} sn")


if __name__ == "__main__":
    main()
