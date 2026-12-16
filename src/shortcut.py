"""E7: kontrollü kısa yol (shortcut) deneyi. train.py'ye dokunmadan çalışır.

Fikir: Eğitim görüntülerine sınıfla ilişkili küçük renkli bir kare (işaretçi) gömeriz. Model HER2'yi öğrenmek
yerine kareye bakmayı öğrenirse, işaretçi kaldırıldığında ya da yanlış sınıfın rengine çevrildiğinde başarısı düşer.
Grad-CAM ile ısının ne kadarının kareye düştüğünü de ölçeriz.

İşaretçi: sınıf başına bir renk (0: camgöbeği, 1+: eflatun, 2+: sarı, 3+: yeşil), kenarı görüntünün `frac`'ı kadar
bir kare. `--position fixed` sol üst köşe, `random` her görüntüde rastgele yer.
`--p`: işaretçinin gerçek sınıfla eşleşme olasılığı (1.0 = her zaman doğru renk; 0.8 = %20'sinde başka bir sınıfın
rengi). Yani p küçüldükçe kısa yol zayıflar.

1) İşaretçili önbellek üret (sadece eğitim dosyası değişir; doğrulama da bu dosyadan bölündüğü için o da işaretli olur):
    python src/shortcut.py make --cache /content/cache --out /content/cache_e7_p100 --p 1.0
   Sonra train.py'yi bu klasörle, hiçbir değişiklik yapmadan koş:
    python src/train.py --cache /content/cache_e7_p100 --exp E7 --model dw_cnn --tag p100 ...
   (train.py'nin yazdığı val_macro_f1 = işaretli doğrulamadaki başarı.)

2) Eğitilen modeli üç koşulda değerlendir (aynı doğrulama görüntüleri, split-seed 42):
    python src/shortcut.py eval --cache /content/cache --weights <koşu>/best.pt --model dw_cnn \
        --run dw_cnn_p100_42 --out-csv <Drive>/e7_eval.csv --fig-dir <Drive>/e7_gradcam/p100_42
   clean    : işaretçisiz (orijinal) görüntü
   marked   : gerçek sınıfın renginde işaretçi
   shuffled : rastgele YANLIŞ bir sınıfın renginde işaretçi
   Raporlanan: her koşulda makro-F1, ΔF1 = marked - clean ve marked - shuffled, shuffled'da modelin tahmininin
   işaretçi rengini izleme oranı (follow_rate), Grad-CAM ısısının işaretçi kutusuna düşen oranı (heat_ratio)
   ve bunun karşılaştırma değeri (kutunun alan oranı; ısı her yere eşit dağılsaydı oran bu olurdu), ayrıca
   heat_lift = heat_ratio / alan oranı (1 = eşit dağılım, 5 = kutuya alanının 5 katı ısı düşüyor).
"""
import argparse
import csv
import os
import shutil

import numpy as np

CLASS_COLORS = np.array([(0, 255, 255), (255, 0, 255), (255, 255, 0), (0, 255, 0)], dtype=np.uint8)
NUM_CLASSES = len(CLASS_COLORS)


# ---------------------------------------------------------------------------
# İşaretçi
# ---------------------------------------------------------------------------

def marker_side(size, frac):
    return max(2, int(round(size * frac)))


def marker_boxes(n, size, frac=0.08, position="fixed", rng=None):
    """(n, 2) kutu sol üst köşeleri (y0, x0). fixed: hepsi sol üstte (kenardan 2 piksel içeride)."""
    s = marker_side(size, frac)
    if position == "fixed":
        return np.full((n, 2), 2, dtype=np.int64)
    if position == "random":
        rng = rng or np.random.default_rng(0)
        return rng.integers(0, size - s + 1, size=(n, 2))
    raise ValueError("position 'fixed' ya da 'random' olmalı.")


def marker_classes(labels, p, rng):
    """Her görüntü için işaretçi sınıfı: p olasılıkla gerçek sınıf, yoksa rastgele başka bir sınıf."""
    labels = np.asarray(labels, dtype=np.int64)
    other = (labels + rng.integers(1, NUM_CLASSES, size=len(labels))) % NUM_CLASSES
    keep = rng.random(len(labels)) < p
    return np.where(keep, labels, other)


def wrong_classes(labels, rng):
    """Her görüntü için gerçek sınıftan farklı, rastgele bir sınıf."""
    return marker_classes(labels, 0.0, rng)


def stamp(images, classes, boxes, side):
    """images (N,H,W,3) uint8 kopyasına işaretçileri çizer."""
    out = images.copy()
    for i, (c, (y0, x0)) in enumerate(zip(classes, boxes)):
        out[i, y0:y0 + side, x0:x0 + side] = CLASS_COLORS[c]
    return out


def box_mask(shape_hw, box, side):
    m = np.zeros(shape_hw, dtype=bool)
    y0, x0 = box
    m[y0:y0 + side, x0:x0 + side] = True
    return m


# ---------------------------------------------------------------------------
# 1) İşaretçili önbellek
# ---------------------------------------------------------------------------

def make_cache(args):
    src = os.path.join(args.cache, f"{args.modality}_train_{args.size}.npz")
    data = np.load(src)
    images, labels, names = data["images"], data["labels"], data["names"]
    rng = np.random.default_rng(args.seed)
    side = marker_side(args.size, args.frac)
    classes = marker_classes(labels, args.p, rng)
    boxes = marker_boxes(len(labels), args.size, args.frac, args.position, rng)
    marked = stamp(images, classes, boxes, side)

    os.makedirs(args.out, exist_ok=True)
    dst = os.path.join(args.out, f"{args.modality}_train_{args.size}.npz")
    np.savez(dst, images=marked, labels=labels, names=names)
    np.savez(os.path.join(args.out, f"{args.modality}_train_{args.size}_markers.npz"),
             marker_class=classes, boxes=boxes, side=side, p=args.p, position=args.position, frac=args.frac)
    # Test dosyası temiz haliyle kopyalanır (E7'de test kullanılmıyor; --eval-test hata vermesin diye).
    test_src = os.path.join(args.cache, f"{args.modality}_test_{args.size}.npz")
    test_dst = os.path.join(args.out, f"{args.modality}_test_{args.size}.npz")
    if os.path.exists(test_src) and not os.path.exists(test_dst):
        shutil.copy(test_src, test_dst)
    match = float((classes == labels).mean())
    print(f"{dst}: {len(labels)} görüntü, işaretçi {side}x{side} px ({args.position}), "
          f"gerçek sınıfla eşleşme oranı {match:.3f} (p={args.p})")
    return dst


# ---------------------------------------------------------------------------
# 2) Değerlendirme
# ---------------------------------------------------------------------------

def _predict(model, images, device, batch_size=64):
    import torch

    from augment import build_transforms
    from PIL import Image

    tf = build_transforms(False)
    probs = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(images), batch_size):
            x = torch.stack([tf(Image.fromarray(im)) for im in images[i:i + batch_size]]).to(device)
            probs.append(torch.softmax(model(x).float(), 1).cpu().numpy())
    return np.concatenate(probs)


def _cams(model, images, device, method, batch_size=32):
    import torch

    from augment import build_transforms
    from gradcam import GradCAM
    from PIL import Image

    tf = build_transforms(False)
    engine = GradCAM(model)
    out = []
    for i in range(0, len(images), batch_size):
        x = torch.stack([tf(Image.fromarray(im)) for im in images[i:i + batch_size]]).to(device)
        heat, _ = engine(x, target=None, method=method)
        out.append(heat)
    return np.concatenate(out)


def evaluate_shortcut(model, images, labels, device, frac=0.08, position="fixed", seed=0,
                      method="gradcam", with_cam=True):
    """Üç koşulda (clean, marked, shuffled) metrikler ve ısı oranı. Sözlük döndürür."""
    from metrics import compute_metrics

    labels = np.asarray(labels, dtype=np.int64)
    n, size = len(labels), images.shape[1]
    rng = np.random.default_rng(seed)
    side = marker_side(size, frac)
    boxes = marker_boxes(n, size, frac, position, rng)
    wrong = wrong_classes(labels, rng)
    sets = {"clean": images,
            "marked": stamp(images, labels, boxes, side),
            "shuffled": stamp(images, wrong, boxes, side)}

    res = {"n": n, "marker_px": side, "position": position}
    preds = {}
    for k, ims in sets.items():
        prob = _predict(model, ims, device)
        m = compute_metrics(labels, prob)
        preds[k] = prob.argmax(1)
        for key in ("macro_f1", "balanced_acc", "accuracy"):
            res[f"{k}_{key}"] = round(float(m[key]), 4)
    res["delta_f1_marked_minus_clean"] = round(res["marked_macro_f1"] - res["clean_macro_f1"], 4)
    res["delta_f1_marked_minus_shuffled"] = round(res["marked_macro_f1"] - res["shuffled_macro_f1"], 4)
    res["follow_rate_shuffled"] = round(float((preds["shuffled"] == wrong).mean()), 4)

    if with_cam:
        masks = np.stack([box_mask((size, size), b, side) for b in boxes])
        res["box_area_frac"] = round(float(masks[0].mean()), 4)
        from gradcam import heat_mass_ratio

        for k in ("marked", "clean"):
            cams = _cams(model, sets[k], device, method)
            res[f"heat_ratio_{k}"] = round(float(np.nanmean(
                [heat_mass_ratio(c, mk) for c, mk in zip(cams, masks)])), 4)
        # Kat (lift): ısı kutuya alanından kaç kat fazla düşüyor (1 = eşit dağılım). dw_cnn'in ısı haritası 224'te
        # 7x7 olduğu için küçük bir kutuya düşen oran mutlak olarak küçük kalır; karşılaştırmayı kat üzerinden yap.
        for k in ("marked", "clean"):
            res[f"heat_lift_{k}"] = round(res[f"heat_ratio_{k}"] / res["box_area_frac"], 2)
    return res, sets, boxes, side


def _append_row(path, row):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    rows = []
    if os.path.exists(path):
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    fields = list(rows[0].keys()) if rows else []
    fields += [k for k in row if k not in fields]
    rows.append(row)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows)


def _save_figure(model, sets, labels, boxes, side, device, method, out_dir, per_class=2, seed=0):
    """Her sınıftan birkaç doğrulama görüntüsü: temiz / işaretli / işaretli + Grad-CAM."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from bci_data import CLASS_NAMES
    from gradcam import overlay

    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    picks = [int(i) for c in range(NUM_CLASSES)
             for i in rng.permutation(np.flatnonzero(labels == c))[:per_class]]
    marked = sets["marked"][picks]
    cams = _cams(model, marked, device, method)
    pred = _predict(model, marked, device).argmax(1)
    fig, axes = plt.subplots(len(picks), 3, figsize=(7.5, 2.5 * len(picks)))
    for r, i in enumerate(picks):
        panels = [sets["clean"][i], marked[r], overlay(marked[r], cams[r])]
        titles = [f"gerçek {CLASS_NAMES[labels[i]]}", "işaretli", f"Grad-CAM, tahmin {CLASS_NAMES[pred[r]]}"]
        for c in range(3):
            axes[r, c].imshow(panels[c])
            axes[r, c].set_title(titles[c], fontsize=9)
            axes[r, c].axis("off")
    fig.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "e7_gradcam_grid.png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def eval_main(args):
    import torch

    from bci_data import CachedBCIDataset, stratified_train_val_indices
    from models import build_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.model, width=args.width, depth=args.depth, dropout=args.dropout,
                        use_bn=not args.no_bn, use_skip=not args.no_skip)
    try:
        model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    except RuntimeError as e:
        raise SystemExit(f"Ağırlıklar modele uymadı. Model ayarları eğitimdekiyle aynı mı?\n{e}")
    model.to(device).eval()

    npz = os.path.join(args.cache, f"{args.modality}_train_{args.size}.npz")
    full = CachedBCIDataset(npz)
    _, va_idx = stratified_train_val_indices(full.labels, args.val_fraction, args.split_seed)
    images = full.images[va_idx]
    labels = np.asarray(full.labels)[va_idx]
    del full

    res, sets, boxes, side = evaluate_shortcut(model, images, labels, device, args.frac, args.position,
                                               args.seed, args.method, with_cam=not args.no_cam)
    row = {"run": args.run or os.path.basename(os.path.dirname(os.path.abspath(args.weights))),
           "weights": args.weights, "method": args.method, **res}
    for k, v in row.items():
        print(f"{k:32s} {v}")
    if args.out_csv:
        _append_row(args.out_csv, row)
        print("Satır eklendi:", args.out_csv)
    if args.fig_dir:
        print("Şekil:", _save_figure(model, sets, labels, boxes, side, device, args.method, args.fig_dir))
    return row


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--cache", required=True, help="TEMİZ önbellek klasörü (cache_images.py çıktısı)")
        p.add_argument("--modality", default="IHC", choices=["IHC", "HE"])
        p.add_argument("--size", type=int, default=224)
        p.add_argument("--frac", type=float, default=0.08, help="işaretçi kenarı / görüntü kenarı")
        p.add_argument("--position", default="fixed", choices=["fixed", "random"])

    mk = sub.add_parser("make", help="işaretçili eğitim önbelleği üret")
    common(mk)
    mk.add_argument("--out", required=True, help="işaretçili önbelleğin yazılacağı klasör")
    mk.add_argument("--p", type=float, default=1.0, help="işaretçinin gerçek sınıfla eşleşme olasılığı")
    mk.add_argument("--seed", type=int, default=0)

    ev = sub.add_parser("eval", help="eğitilmiş modeli temiz / işaretli / karışık işaretli doğrulamada ölç")
    common(ev)
    ev.add_argument("--weights", required=True)
    ev.add_argument("--model", default="dw_cnn")
    ev.add_argument("--width", type=int, default=32)
    ev.add_argument("--depth", type=int, default=None)
    ev.add_argument("--dropout", type=float, default=0.3)
    ev.add_argument("--no-bn", action="store_true")
    ev.add_argument("--no-skip", action="store_true")
    ev.add_argument("--split-seed", type=int, default=42, help="train.py ile aynı olmalı")
    ev.add_argument("--val-fraction", type=float, default=0.15)
    ev.add_argument("--seed", type=int, default=1, help="değerlendirmedeki yanlış renk / rastgele yer tohumu")
    ev.add_argument("--method", default="gradcam", choices=["gradcam", "gradcampp"])
    ev.add_argument("--no-cam", action="store_true", help="Grad-CAM ısı oranını hesaplama (hızlı)")
    ev.add_argument("--run", default="", help="CSV'deki koşu adı (varsayılan: best.pt'nin klasör adı)")
    ev.add_argument("--out-csv", default=None, help="sonuç satırının ekleneceği CSV")
    ev.add_argument("--fig-dir", default=None, help="örnek Grad-CAM şeklinin kaydedileceği klasör")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    return make_cache(args) if args.cmd == "make" else eval_main(args)


if __name__ == "__main__":
    main()
