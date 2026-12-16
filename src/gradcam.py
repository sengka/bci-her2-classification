"""Grad-CAM ve Grad-CAM++: modelin görüntünün neresine bakarak karar verdiğini gösteren ısı haritaları.

Hazır kütüphane (pytorch-grad-cam vb.) kullanılmaz, iki yöntem de burada sıfırdan yazıldı.

Fikir (Selvaraju vd. 2017, Grad-CAM):
    A_k  : son evrişim katmanının k. kanalının çıktısı (h x w), `model.gradcam_layer()` bu katmanı verir.
    y_c  : c sınıfının skoru (softmax'tan ÖNCEKİ logit).
    g_k  = dy_c / dA_k  (aynı boyutta gradyan haritası)
    Grad-CAM   : w_k = g_k'nin uzamsal ortalaması,              ısı = ReLU(sum_k w_k * A_k)
    Grad-CAM++ : (Chattopadhyay vd. 2018) her piksele ayrı ağırlık
                 alpha = g^2 / (2 g^2 + sum_xy(A_k) * g^3),
                 w_k = sum_xy(alpha * ReLU(g_k)),               ısı = ReLU(sum_k w_k * A_k)
    Isı haritası girdi boyutuna büyütülür (bilinear) ve her görüntü için [0, 1] aralığına ölçeklenir.

Kanca (hook): `gradcam_layer()` modülüne bir ileri kanca takılır, katmanın çıktısı (A) yakalanır.
Gradyan, `torch.autograd.grad` ile doğrudan A'ya göre alınır (geri kancanın yaptığı işin aynısı; modelin
parametrelerinde .grad biriktirmez). Kanca her çağrıdan sonra sökülür.

Python'dan kullanım:
    from gradcam import gradcam, overlay, denormalize
    cam = gradcam(model, x, target=None, method="gradcam")   # x: (3,H,W) ya da (1,3,H,W) -> cam: (H,W), [0,1]
    cam = gradcam(model, xb, method="gradcampp")             # xb: (B,3,H,W) -> (B,H,W)
    img = denormalize(x)                                     # normalize edilmiş tensör -> (H,W,3) uint8
    vis = overlay(img, cam)                                  # ısı haritası bindirilmiş (H,W,3) uint8

    target=None : modelin tahmin ettiği sınıf. Bir sayı (0-3) ya da her örnek için bir liste da verilebilir.

Komut satırı (eğitilmiş bir modelin best.pt dosyasıyla), doğrulama kümesinden her sınıftan 2 görüntü:
    python src/gradcam.py --cache /content/cache --model dw_cnn --weights <koşu_klasörü>/best.pt --out <klasör>
Model ayarları (--model --width --depth --dropout --no-bn --no-skip --modality --size) eğitimdekiyle aynı olmalı.
Çıktılar: <out>/gradcam_grid.png (tüm örnekler tek şekilde), <out>/ornekler/*.png (her görüntü ayrı) ve
TensorBoard'da "gradcam/..." görselleri (varsayılan olarak best.pt'nin klasörüne, yani eğitim koşusunun yanına).
"""
import argparse
import os
import random

import numpy as np
import torch
import torch.nn.functional as F

METHODS = ("gradcam", "gradcampp")
METHOD_TITLES = {"gradcam": "Grad-CAM", "gradcampp": "Grad-CAM++"}

# augment.py ile aynı değerler (orada normalize ediliyor, burada geri çeviriyoruz)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ----------------------------------------------------------------------------------------------
# Çekirdek: ısı haritası hesabı
# ----------------------------------------------------------------------------------------------
def cam_from_activations(acts, grads, method="gradcam"):
    """Aktivasyon ve gradyandan ham (ölçeklenmemiş) ısı haritası. acts, grads: (B,K,h,w) -> (B,h,w)."""
    if method == "gradcam":
        weights = grads.mean(dim=(2, 3), keepdim=True)                     # (B,K,1,1)
    elif method == "gradcampp":
        g2, g3 = grads.pow(2), grads.pow(3)
        sum_a = acts.sum(dim=(2, 3), keepdim=True)                         # (B,K,1,1)
        denom = 2 * g2 + sum_a * g3
        denom = torch.where(denom != 0, denom, torch.ones_like(denom))     # 0/0 durumunda alpha = 0
        alpha = g2 / denom
        weights = (alpha * F.relu(grads)).sum(dim=(2, 3), keepdim=True)    # (B,K,1,1)
    else:
        raise ValueError(f"method {METHODS} içinden biri olmalı, gelen: {method!r}")
    return F.relu((weights * acts).sum(dim=1))                             # (B,h,w)


def _normalize01(cam, eps=1e-8):
    """Her görüntünün ısı haritasını ayrı ayrı [0, 1] aralığına ölçekler. Düz harita -> sıfır."""
    flat = cam.flatten(1)
    lo, hi = flat.min(1, keepdim=True)[0], flat.max(1, keepdim=True)[0]
    rng = hi - lo
    out = torch.where(rng > eps, (flat - lo) / rng.clamp_min(eps), torch.zeros_like(flat))
    return out.view_as(cam)


class GradCAM:
    """Bir modele bağlı Grad-CAM hesaplayıcı.

        cam = GradCAM(model)                       # katman verilmezse model.gradcam_layer()
        heat, logits = cam(x, target=None, method="gradcam")
        heat   : (B, H, W) numpy float32, [0, 1], girdi boyutunda
        logits : (B, num_classes) tensör (tahmini ve olasılığı göstermek için)
    """

    def __init__(self, model, layer=None):
        self.model = model
        self.layer = layer if layer is not None else model.gradcam_layer()

    def __call__(self, x, target=None, method="gradcam"):
        if method not in METHODS:
            raise ValueError(f"method {METHODS} içinden biri olmalı, gelen: {method!r}")
        if x.dim() == 3:
            x = x.unsqueeze(0)
        device = next(self.model.parameters()).device
        x = x.to(device=device, dtype=torch.float32).detach().requires_grad_(True)

        store = {}

        def forward_hook(module, inputs, output):
            store["acts"] = output

        was_training = self.model.training
        self.model.eval()                     # BatchNorm/Dropout değerlendirme kipinde olmalı
        handle = self.layer.register_forward_hook(forward_hook)
        try:
            with torch.enable_grad():
                logits = self.model(x)
                acts = store["acts"]
                tgt = self._targets(logits, target)
                score = logits.gather(1, tgt.view(-1, 1)).sum()  # örnekler birbirinden bağımsız (eval kipi)
                grads = torch.autograd.grad(score, acts)[0]
            with torch.no_grad():
                cam = cam_from_activations(acts.detach(), grads.detach(), method)
                cam = F.interpolate(cam.unsqueeze(1), size=x.shape[-2:], mode="bilinear",
                                    align_corners=False).squeeze(1)
                cam = _normalize01(cam)
        finally:
            handle.remove()
            self.model.train(was_training)
        return cam.cpu().numpy().astype(np.float32), logits.detach()

    @staticmethod
    def _targets(logits, target):
        n = logits.shape[0]
        if target is None:
            return logits.argmax(1)
        t = torch.as_tensor(target, dtype=torch.long, device=logits.device).flatten()
        if t.numel() == 1:
            t = t.expand(n)
        if t.numel() != n:
            raise ValueError(f"target sayısı ({t.numel()}) örnek sayısıyla ({n}) aynı olmalı.")
        return t


def gradcam(model, x, target=None, method="gradcam"):
    """Kısa yol. x (3,H,W) ya da (1,3,H,W) ise (H,W); (B,3,H,W) ise (B,H,W) ısı haritası, [0, 1]."""
    heat, _ = GradCAM(model)(x, target=target, method=method)
    return heat[0] if (x.dim() == 3 or x.shape[0] == 1) else heat


# ----------------------------------------------------------------------------------------------
# Görselleştirme
# ----------------------------------------------------------------------------------------------
def denormalize(x):
    """Normalize edilmiş (3,H,W) tensörü ekranda gösterilecek (H,W,3) uint8 görüntüye çevirir."""
    x = x.detach().cpu().float()
    if x.dim() == 4:
        x = x[0]
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img = (x * std + mean).clamp(0, 1)
    return (img.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)


def heatmap_rgb(cam, cmap="jet"):
    """(H,W) [0,1] ısı haritası -> (H,W,3) uint8 renkli görüntü."""
    import matplotlib

    colors = matplotlib.colormaps[cmap](np.clip(cam, 0, 1))[..., :3]
    return (colors * 255).round().astype(np.uint8)


def overlay(image, cam, alpha=0.45, cmap="jet"):
    """Isı haritasını görüntünün üzerine bindirir. image: (H,W,3) uint8, cam: (H,W) [0,1] -> (H,W,3) uint8."""
    if image.shape[:2] != cam.shape:
        raise ValueError(f"görüntü {image.shape[:2]} ve ısı haritası {cam.shape} aynı boyutta olmalı.")
    mixed = (1 - alpha) * image.astype(np.float32) + alpha * heatmap_rgb(cam, cmap).astype(np.float32)
    return mixed.round().clip(0, 255).astype(np.uint8)


def heat_mass_ratio(cam, mask):
    """Isının ne kadarı maskenin içine düşüyor (E7: işaretçi bölgesi). cam (H,W) [0,1], mask (H,W) bool -> [0,1].

    Karşılaştırma için: ısı her yere eşit dağılsaydı oran, maskenin alan oranı (mask.mean()) olurdu.
    """
    cam = np.asarray(cam, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    total = cam.sum()
    return float(cam[mask].sum() / total) if total > 0 else float("nan")


def grid_figure(rows, methods, class_names):
    """rows: [{'image', 'cams': {method: cam}, 'true', 'pred', 'prob', 'name'}] -> matplotlib şekli."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ncol = 1 + len(methods)
    fig, axes = plt.subplots(len(rows), ncol, figsize=(2.6 * ncol, 2.7 * len(rows)), squeeze=False)
    for r, row in enumerate(rows):
        ok = "doğru" if row["true"] == row["pred"] else "YANLIŞ"
        axes[r, 0].imshow(row["image"])
        axes[r, 0].set_title(f"gerçek {class_names[row['true']]}, tahmin {class_names[row['pred']]}\n"
                             f"(p={row['prob']:.2f}, {ok})", fontsize=8)
        for c, m in enumerate(methods, start=1):
            axes[r, c].imshow(overlay(row["image"], row["cams"][m]))
            axes[r, c].set_title(METHOD_TITLES[m], fontsize=8)
        for ax in axes[r]:
            ax.axis("off")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------------------------
# Komut satırı
# ----------------------------------------------------------------------------------------------
def pick_indices(labels, per_class, seed):
    """Her sınıftan `per_class` örnek (sabit tohumla, tekrar üretilebilir). labels: liste -> konum listesi."""
    rng = random.Random(seed)
    chosen = []
    for c in sorted(set(labels)):
        members = [i for i, y in enumerate(labels) if y == c]
        rng.shuffle(members)
        chosen.extend(sorted(members[:per_class]))
    return chosen


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True, help="cache_images.py'nin yazdığı klasör")
    ap.add_argument("--weights", required=True, help="train.py'nin kaydettiği best.pt")
    ap.add_argument("--model", default="dw_cnn")
    ap.add_argument("--modality", default="IHC", choices=["IHC", "HE"])
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--depth", type=int, default=None)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--no-bn", action="store_true")
    ap.add_argument("--no-skip", action="store_true")
    ap.add_argument("--split", default="val", choices=["val", "test"],
                    help="val: train.py'nin doğrulama kümesi (varsayılan). test: sadece en sonda, rapor için.")
    ap.add_argument("--split-seed", type=int, default=42, help="train.py ile aynı olmalı")
    ap.add_argument("--val-fraction", type=float, default=0.15)
    ap.add_argument("--per-class", type=int, default=2, help="her sınıftan kaç görüntü")
    ap.add_argument("--seed", type=int, default=0, help="görüntü seçimi tohumu")
    ap.add_argument("--method", default="both", choices=["gradcam", "gradcampp", "both"])
    ap.add_argument("--target", default="pred", choices=["pred", "true"],
                    help="ısı haritası hangi sınıf için: modelin tahmini (pred) ya da gerçek etiket (true)")
    ap.add_argument("--out", required=True, help="PNG'lerin yazılacağı klasör")
    ap.add_argument("--tb", default=None, help="TensorBoard klasörü (varsayılan: best.pt'nin klasörü)")
    ap.add_argument("--no-tb", action="store_true", help="TensorBoard'a yazma")
    return ap.parse_args(argv)


def main(argv=None):
    from PIL import Image

    from augment import build_transforms
    from bci_data import CLASS_NAMES, CachedBCIDataset, stratified_train_val_indices
    from models import build_model

    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    methods = list(METHODS) if args.method == "both" else [args.method]

    # --- model ---
    model = build_model(args.model, width=args.width, depth=args.depth, dropout=args.dropout,
                        use_bn=not args.no_bn, use_skip=not args.no_skip)
    try:
        model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    except RuntimeError as e:
        raise SystemExit(f"Ağırlıklar modele uymadı. --model, --width, --depth, --no-bn, --no-skip eğitimdekiyle "
                         f"aynı mı?\n{e}")
    model.to(device).eval()

    # --- veri: train.py ile aynı doğrulama bölmesi ---
    tf = build_transforms(False)
    if args.split == "val":
        npz = os.path.join(args.cache, f"{args.modality}_train_{args.size}.npz")
        full = CachedBCIDataset(npz)
        _, va_idx = stratified_train_val_indices(full.labels, args.val_fraction, args.split_seed)
        del full
        ds = CachedBCIDataset(npz, tf, va_idx)
    else:
        ds = CachedBCIDataset(os.path.join(args.cache, f"{args.modality}_test_{args.size}.npz"), tf)
    picks = pick_indices(ds.labels, args.per_class, args.seed)

    # --- ısı haritaları ---
    engine = GradCAM(model)
    rows = []
    for i in picks:
        x, y, name = ds[i]
        row = {"image": denormalize(x), "true": y, "name": name, "cams": {}}
        for m in methods:
            heat, logits = engine(x, target=y if args.target == "true" else None, method=m)
            row["cams"][m] = heat[0]
        prob = torch.softmax(logits.float(), 1)[0]
        row["pred"] = int(prob.argmax())
        row["prob"] = float(prob[row["pred"]])
        rows.append(row)

    # --- PNG ---
    os.makedirs(os.path.join(args.out, "ornekler"), exist_ok=True)
    for row in rows:
        stem = os.path.splitext(row["name"])[0]
        panels = [row["image"]] + [overlay(row["image"], row["cams"][m]) for m in methods]
        Image.fromarray(np.concatenate(panels, axis=1)).save(
            os.path.join(args.out, "ornekler", f"{stem}_tahmin{CLASS_NAMES[row['pred']]}.png"))
    fig = grid_figure(rows, methods, CLASS_NAMES)
    grid_path = os.path.join(args.out, "gradcam_grid.png")
    fig.savefig(grid_path, dpi=120)

    # --- TensorBoard ---
    if not args.no_tb:
        from torch.utils.tensorboard import SummaryWriter

        tb_dir = args.tb or os.path.dirname(os.path.abspath(args.weights))
        writer = SummaryWriter(tb_dir)
        writer.add_figure(f"gradcam/{args.split}_grid", fig, 0)
        for row in rows:
            panels = [row["image"]] + [overlay(row["image"], row["cams"][m]) for m in methods]
            writer.add_image(f"gradcam/{args.split}/{row['name']}", np.concatenate(panels, axis=1), 0,
                             dataformats="HWC")
        writer.close()
        print(f"TensorBoard: {tb_dir}")

    import matplotlib.pyplot as plt

    plt.close(fig)
    n_ok = sum(r["true"] == r["pred"] for r in rows)
    print(f"{len(rows)} görüntü ({n_ok} doğru tahmin), yöntem: {', '.join(methods)}. Şekil: {grid_path}")
    return rows


if __name__ == "__main__":
    main()
