"""Eğitim döngüsü: TensorBoard kaydı, erken durdurma, en iyi model ve sonuç CSV'si.

Örnek (Colab):
    python src/train.py --cache /content/cache --exp E1 --model mini_resnet --seed 42

Hızlı deneme (iki epoch, 256 örnek):
    python src/train.py --cache /content/cache --exp deneme --model plain_cnn --epochs 2 --limit 256

Akış:
    1. Eğitim önbelleğini yükle, sınıf oranlarını koruyarak %15'ini doğrulamaya ayır (sabit bölme tohumu).
       `--split-mode grouped` ile yaklaşık slayt gruplarına göre ayrılır (src/grouping.py, E6).
    2. Her epoch: eğitim, doğrulama, metrikler, TensorBoard.
    3. Doğrulama makro-F1'i en yüksek epoch'un ağırlıkları `best.pt` olarak saklanır.
       `--patience` epoch boyunca iyileşme olmazsa eğitim durur.
    4. `--eval-test` verilirse test kümesi SADECE en sonda, en iyi ağırlıklarla bir kere değerlendirilir.
       Deney sırasında test kümesine bakmıyoruz.
    5. Sonuç `results/results.csv` dosyasına bir satır olarak eklenir.

TensorBoard klasörü: <out>/<exp>/<model>[_<tag>]_<tohum>   (varsayılan out = runs)
"""
import argparse
import csv
import os
import random
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from augment import AUGMENT_MODES, build_transforms
from bci_data import CLASS_NAMES, CachedBCIDataset, stratified_train_val_indices
from grouping import grouped_train_val_indices, load_or_make_groups
from losses import LOSS_NAMES, build_loss, logits_to_probs, make_weighted_sampler, num_outputs_for
from models import MODEL_NAMES, build_model, count_parameters

# Kişi 2'nin metrik modülü (src/metrics.py) varsa onu kullanırız; yoksa aşağıdaki sade sürüm devreye girer.
# Sözleşme: compute_metrics(y_true, y_prob) -> sözlük; en az "macro_f1", "balanced_acc", "accuracy" anahtarları.
_METRICS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "metrics.py")
if os.path.exists(_METRICS_FILE):
    from metrics import compute_metrics
else:
    compute_metrics = None

LABELS = list(range(len(CLASS_NAMES)))


def basic_metrics(y_true, y_prob):
    """Sade metrikler (Kişi 2'nin metrics.py'si gelene kadar)."""
    y_pred = y_prob.argmax(1)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "f1_per_class": f1_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0).tolist(),
    }


def get_metrics(y_true, y_prob):
    return (compute_metrics or basic_metrics)(y_true, y_prob)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def class_weights(labels, num_classes, device):
    """Ters frekans ağırlığı: az örnekli sınıf daha çok cezalandırılır. Ortalaması 1."""
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    w = counts.sum() / (num_classes * np.maximum(counts, 1))
    return torch.tensor(w / w.mean(), dtype=torch.float32, device=device)


def run_epoch_train(model, loader, loss_fn, optimizer, scaler, device, use_amp):
    model.train()
    total_loss, n = 0.0, 0
    for x, y, _ in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            loss = loss_fn(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * x.size(0)
        n += x.size(0)
    return total_loss / n


@torch.no_grad()
def evaluate(model, loader, loss_fn, device, use_amp, ordinal=False):
    model.eval()
    total_loss, n = 0.0, 0
    ys, probs = [], []
    for x, y, _ in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x)
            loss = loss_fn(logits, y)
        total_loss += loss.item() * x.size(0)
        n += x.size(0)
        ys.append(y.cpu().numpy())
        probs.append(logits_to_probs(logits, ordinal).cpu().numpy())  # sıralı kipte 3 logit -> 4 sınıf
    return total_loss / n, np.concatenate(ys), np.concatenate(probs)


def confusion_figure(y_true, y_prob, title):
    cm = confusion_matrix(y_true, y_prob.argmax(1), labels=LABELS)
    fig, ax = plt.subplots(figsize=(4.2, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(LABELS, CLASS_NAMES)
    ax.set_yticks(LABELS, CLASS_NAMES)
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gerçek")
    ax.set_title(title)
    for i in LABELS:
        for j in LABELS:
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    return fig


def append_result_row(path, row):
    """Sonuç satırını CSV'ye ekler. Yeni sütun gelirse eski satırlar korunur, başlık genişletilir."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    rows = []
    if os.path.exists(path):
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    fieldnames = list(rows[0].keys()) if rows else []
    fieldnames += [k for k in row if k not in fieldnames]
    rows.append(row)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(rows)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True, help="cache_images.py'nin yazdığı klasör")
    ap.add_argument("--exp", required=True, help="deney kodu, ör. E1")
    ap.add_argument("--model", default="mini_resnet", choices=MODEL_NAMES)
    ap.add_argument("--modality", default="IHC", choices=["IHC", "HE"])
    ap.add_argument("--size", type=int, default=224, help="önbellek boyutu")
    # Mimari ve ablasyon düğmeleri (models.py)
    ap.add_argument("--width", type=int, default=32, help="ilk katmandaki kanal sayısı")
    ap.add_argument("--depth", type=int, default=None, help="blok sayısı (mini_resnet'te aşama başına)")
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--no-bn", action="store_true", help="BatchNorm'u kapat (ablasyon)")
    ap.add_argument("--no-skip", action="store_true", help="atlama bağlantısını kapat (mini_resnet ablasyonu)")
    ap.add_argument("--augment", default="flip_rot", choices=AUGMENT_MODES)
    ap.add_argument("--loss", default="ce", choices=LOSS_NAMES,
                    help="ce, weighted_ce, focal (E3) ya da ordinal (E5, 3 çıkış + BCE)")
    ap.add_argument("--focal-gamma", type=float, default=2.0, help="--loss focal için gamma")
    ap.add_argument("--sampler", default="none", choices=["none", "weighted"],
                    help="weighted: sınıfları eşit sıklıkla örnekleyen WeightedRandomSampler (E3)")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=7)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split-seed", type=int, default=42, help="eğitim/doğrulama bölmesi tohumu (sabit kalır)")
    ap.add_argument("--val-fraction", type=float, default=0.15)
    ap.add_argument("--split-mode", default="random", choices=["random", "grouped"],
                    help="random: yama düzeyinde rastgele (varsayılan). grouped: yaklaşık slayt gruplarına göre (E6)")
    ap.add_argument("--n-clusters", type=int, default=60, help="gruplu bölmede küme sayısı")
    ap.add_argument("--group-modality", default="HE", choices=["IHC", "HE"],
                    help="grupları hangi modaliteden kümele (varsayılan H&E)")
    ap.add_argument("--limit", type=int, default=None, help="hızlı deneme: eğitimde en çok bu kadar örnek")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True, help="karma hassasiyet (GPU)")
    ap.add_argument("--eval-test", action="store_true", help="en sonda test kümesini bir kere değerlendir")
    ap.add_argument("--tag", default="", help="klasör adına eklenen etiket (aynı deneyde farklı ayarlar için)")
    ap.add_argument("--out", default="runs", help="TensorBoard ve en iyi model klasörü")
    ap.add_argument("--results", default="results/results.csv")
    return ap.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = args.amp and device.type == "cuda"
    lr = args.lr

    run_name = f"{args.model}{'_' + args.tag if args.tag else ''}_{args.seed}"
    run_dir = os.path.join(args.out, args.exp, run_name)
    os.makedirs(run_dir, exist_ok=True)

    # --- veri ---
    train_npz = os.path.join(args.cache, f"{args.modality}_train_{args.size}.npz")
    full = CachedBCIDataset(train_npz)
    if args.split_mode == "grouped":
        groups = load_or_make_groups(args.cache, args.size, full.files, args.group_modality,
                                     args.n_clusters, args.split_seed)
        tr_idx, va_idx = grouped_train_val_indices(full.labels, groups, args.val_fraction, args.split_seed)
    else:
        tr_idx, va_idx = stratified_train_val_indices(full.labels, args.val_fraction, args.split_seed)
    if args.limit is not None:
        tr_idx = sorted(random.Random(args.split_seed).sample(tr_idx, min(args.limit, len(tr_idx))))
        va_idx = va_idx[: max(args.limit // 4, 8)]
    train_ds = CachedBCIDataset(train_npz, build_transforms(True, args.augment), tr_idx)
    val_ds = CachedBCIDataset(train_npz, build_transforms(False), va_idx)
    del full
    loader_kw = dict(num_workers=args.workers, pin_memory=device.type == "cuda")
    sampler = (make_weighted_sampler(train_ds.labels, len(CLASS_NAMES), generator=torch.Generator().manual_seed(args.seed))
               if args.sampler == "weighted" else None)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=sampler is None, sampler=sampler,
                              drop_last=True, **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False, **loader_kw)
    print(f"eğitim={len(train_ds)} {train_ds.class_counts()}  doğrulama={len(val_ds)} {val_ds.class_counts()}")

    # --- model, kayıp, eniyileyici ---
    ordinal = args.loss == "ordinal"
    model = build_model(args.model, num_outputs=num_outputs_for(args.loss, len(CLASS_NAMES)), width=args.width, depth=args.depth, dropout=args.dropout,
                        use_bn=not args.no_bn, use_skip=not args.no_skip).to(device)
    total_p, train_p = count_parameters(model)
    print(f"{run_name}: toplam={total_p / 1e6:.2f} M  eğitilebilir={train_p / 1e6:.2f} M  cihaz={device}  lr={lr}")
    loss_fn = build_loss(args.loss, train_ds.labels, len(CLASS_NAMES), gamma=args.focal_gamma, device=device)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                                 lr=lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    writer = SummaryWriter(run_dir)
    writer.add_text("ayarlar", "\n".join(f"{k}: {v}" for k, v in sorted(vars(args).items())))

    # --- eğitim ---
    best_f1, best_epoch, best_metrics, wait = -1.0, 0, {}, 0
    last_metrics = {}
    best_path = os.path.join(run_dir, "best.pt")
    t0 = time.time()
    epochs_run = 0
    for epoch in range(1, args.epochs + 1):
        epochs_run = epoch
        train_loss = run_epoch_train(model, train_loader, loss_fn, optimizer, scaler, device, use_amp)
        val_loss, y_true, y_prob = evaluate(model, val_loader, loss_fn, device, use_amp, ordinal)
        m = get_metrics(y_true, y_prob)
        scheduler.step()
        last_metrics = m

        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/val", val_loss, epoch)
        writer.add_scalar("val/macro_f1", m["macro_f1"], epoch)
        writer.add_scalar("val/balanced_acc", m["balanced_acc"], epoch)
        writer.add_scalar("val/accuracy", m["accuracy"], epoch)
        writer.add_scalar("lr", optimizer.param_groups[0]["lr"], epoch)
        if epoch % 5 == 0 or epoch == 1:
            fig = confusion_figure(y_true, y_prob, f"Doğrulama, epoch {epoch}")
            writer.add_figure("val/confusion_matrix", fig, epoch)
            plt.close(fig)

        improved = m["macro_f1"] > best_f1
        if improved:
            best_f1, best_epoch, best_metrics, wait = m["macro_f1"], epoch, m, 0
            torch.save(model.state_dict(), best_path)
        else:
            wait += 1
        print(f"epoch {epoch:3d}  kayıp {train_loss:.4f}/{val_loss:.4f}  makro-F1 {m['macro_f1']:.4f}  "
              f"dengeli-doğ {m['balanced_acc']:.4f}  {'*' if improved else ''}")
        if wait >= args.patience:
            print(f"{args.patience} epoch iyileşme yok, durduruldu.")
            break
    train_time = time.time() - t0

    # --- en iyi ağırlıklarla son değerlendirme ---
    model.load_state_dict(torch.load(best_path, map_location=device))
    _, y_true, y_prob = evaluate(model, val_loader, loss_fn, device, use_amp, ordinal)
    fig = confusion_figure(y_true, y_prob, f"Doğrulama, en iyi epoch ({best_epoch})")
    writer.add_figure("val/confusion_matrix_best", fig, best_epoch)
    plt.close(fig)

    test_metrics = {}
    if args.eval_test:
        test_ds = CachedBCIDataset(os.path.join(args.cache, f"{args.modality}_test_{args.size}.npz"),
                                   build_transforms(False))
        test_loader = DataLoader(test_ds, batch_size=args.batch_size * 2, shuffle=False, **loader_kw)
        _, yt, yp = evaluate(model, test_loader, loss_fn, device, use_amp, ordinal)
        test_metrics = get_metrics(yt, yp)
        fig = confusion_figure(yt, yp, "Test")
        writer.add_figure("test/confusion_matrix", fig, best_epoch)
        plt.close(fig)
        print(f"TEST  makro-F1 {test_metrics['macro_f1']:.4f}  dengeli-doğ {test_metrics['balanced_acc']:.4f}")

    hparams = {"model": args.model, "modality": args.modality, "width": args.width,
               "depth": args.depth if args.depth is not None else -1, "dropout": args.dropout,
               "use_bn": not args.no_bn, "use_skip": not args.no_skip, "augment": args.augment,
               "loss": args.loss, "sampler": args.sampler, "lr": lr, "batch_size": args.batch_size, "size": args.size,
               "seed": args.seed, "split_mode": args.split_mode}
    writer.add_hparams(hparams, {"hparam/val_macro_f1": best_f1})
    writer.close()

    row = {
        "exp": args.exp, "run": run_name, "model": args.model, "modality": args.modality,
        "size": args.size, "width": args.width, "depth": args.depth if args.depth is not None else "",
        "dropout": args.dropout, "use_bn": not args.no_bn, "use_skip": not args.no_skip,
        "augment": args.augment, "loss": args.loss, "sampler": args.sampler, "lr": lr, "batch_size": args.batch_size,
        "split_mode": args.split_mode, "seed": args.seed, "epochs_run": epochs_run, "best_epoch": best_epoch,
        "val_macro_f1": round(best_metrics["macro_f1"], 4),
        "val_balanced_acc": round(best_metrics["balanced_acc"], 4),
        "val_accuracy": round(best_metrics["accuracy"], 4),
        "val_macro_f1_last": round(last_metrics["macro_f1"], 4),
        "val_qwk": round(best_metrics["qwk"], 4) if "qwk" in best_metrics else "",
        "val_mae": round(best_metrics["mae"], 4) if "mae" in best_metrics else "",
        "test_macro_f1": round(test_metrics["macro_f1"], 4) if test_metrics else "",
        "test_balanced_acc": round(test_metrics["balanced_acc"], 4) if test_metrics else "",
        "train_time_s": round(train_time),
    }
    append_result_row(args.results, row)
    print(f"bitti: en iyi doğrulama makro-F1 {best_f1:.4f} (epoch {best_epoch}), {train_time:.0f} sn. "
          f"Sonuç: {args.results}, kayıtlar: {run_dir}")


if __name__ == "__main__":
    main()
