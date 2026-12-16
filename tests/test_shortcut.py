"""shortcut.py (E7) testleri. Çalıştırma: python -m pytest tests/  (ya da: python tests/test_shortcut.py)"""
import os
import sys
import tempfile

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from augment import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from bci_data import CachedBCIDataset, stratified_train_val_indices  # noqa: E402
from models import build_model  # noqa: E402
from shortcut import (CLASS_COLORS, evaluate_shortcut, main, marker_boxes, marker_classes,  # noqa: E402
                      marker_side, stamp)


def _fake_npz(folder, n_per_class=20, size=64, seed=0):
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(4), n_per_class)
    names = np.array([f"{i:05d}_train_{['0', '1+', '2+', '3+'][c]}.png" for i, c in enumerate(labels)])
    # Arka plan grimsi doku: işaretçi renklerinin (doygun) hiçbiri değil
    images = rng.integers(90, 170, size=(len(labels), size, size, 3), dtype=np.uint8)
    for split in ("train", "test"):
        np.savez(os.path.join(folder, f"IHC_{split}_{size}.npz"), images=images, labels=labels, names=names)
    return images, labels


def test_marker_classes_probability():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 20000)
    assert np.array_equal(marker_classes(y, 1.0, rng), y)
    assert not np.any(marker_classes(y, 0.0, rng) == y)
    assert abs((marker_classes(y, 0.8, rng) == y).mean() - 0.8) < 0.01


def test_stamp_only_changes_box():
    imgs = np.full((2, 32, 32, 3), 128, np.uint8)
    side = marker_side(32, 0.1)
    boxes = marker_boxes(2, 32, 0.1, "random", np.random.default_rng(0))
    out = stamp(imgs, [1, 3], boxes, side)
    for i, c in enumerate([1, 3]):
        y0, x0 = boxes[i]
        assert np.all(out[i, y0:y0 + side, x0:x0 + side] == CLASS_COLORS[c])
        assert (out[i] != 128).any(axis=2).sum() == side * side
    assert np.all(imgs == 128)  # girdi değişmemeli
    assert np.all((boxes >= 0) & (boxes <= 32 - side))


def test_make_cache_keeps_labels_and_split():
    with tempfile.TemporaryDirectory() as d:
        clean, out = os.path.join(d, "clean"), os.path.join(d, "e7")
        os.makedirs(clean)
        images, labels = _fake_npz(clean)
        main(["make", "--cache", clean, "--out", out, "--size", "64", "--p", "1.0"])
        a = CachedBCIDataset(os.path.join(clean, "IHC_train_64.npz"))
        b = CachedBCIDataset(os.path.join(out, "IHC_train_64.npz"))
        assert a.labels == b.labels and a.files == b.files
        assert stratified_train_val_indices(a.labels) == stratified_train_val_indices(b.labels)
        side = marker_side(64, 0.08)
        for i, c in enumerate(labels):
            assert np.all(b.images[i, 2:2 + side, 2:2 + side] == CLASS_COLORS[c])
        assert os.path.exists(os.path.join(out, "IHC_test_64.npz"))
        meta = np.load(os.path.join(out, "IHC_train_64_markers.npz"))
        assert np.array_equal(meta["marker_class"], labels)


class CornerCheater(nn.Module):
    """Sadece sol üstteki işaretçi kutusunun rengine bakan 'hileci' model (test için)."""

    def __init__(self, side):
        super().__init__()
        mean, std = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        colors = torch.tensor(CLASS_COLORS, dtype=torch.float32).view(4, 3, 1, 1) / 255
        self.register_buffer("colors", ((colors - mean.squeeze(0)) / std.squeeze(0)))
        self.side = side
        self.feat = nn.Identity()

    def gradcam_layer(self):
        return self.feat

    def forward(self, x):
        f = self.feat(x)[:, :, 2:2 + self.side, 2:2 + self.side]
        d = ((f.unsqueeze(1) - self.colors.unsqueeze(0)) ** 2).sum(2).mean((2, 3))
        return -d


def test_evaluate_detects_cheating_model():
    images, labels = _fake_npz(tempfile.mkdtemp(), n_per_class=15)
    model = CornerCheater(marker_side(64, 0.08))
    res, *_ = evaluate_shortcut(model, images, labels, torch.device("cpu"), with_cam=False)
    assert res["marked_macro_f1"] == 1.0
    assert res["shuffled_macro_f1"] == 0.0
    assert res["follow_rate_shuffled"] == 1.0
    assert res["delta_f1_marked_minus_shuffled"] == 1.0
    assert res["clean_macro_f1"] < 0.6


def test_evaluate_with_cam_runs_on_real_model():
    images, labels = _fake_npz(tempfile.mkdtemp(), n_per_class=4)
    torch.manual_seed(0)
    model = build_model("dw_cnn").eval()
    for pos in ("fixed", "random"):
        res, *_ = evaluate_shortcut(model, images, labels, torch.device("cpu"), position=pos)
        assert abs(res["box_area_frac"] - marker_side(64, 0.08) ** 2 / 64 ** 2) < 1e-3
        for k in ("heat_ratio_marked", "heat_ratio_clean"):
            assert np.isnan(res[k]) or 0.0 <= res[k] <= 1.0


def test_eval_cli_writes_csv_and_figure():
    with tempfile.TemporaryDirectory() as d:
        _fake_npz(d, n_per_class=20)
        torch.manual_seed(0)
        model = build_model("dw_cnn")
        w = os.path.join(d, "run", "best.pt")
        os.makedirs(os.path.dirname(w))
        torch.save(model.state_dict(), w)
        csv_path, fig_dir = os.path.join(d, "e7.csv"), os.path.join(d, "fig")
        for _ in range(2):
            main(["eval", "--cache", d, "--size", "64", "--weights", w, "--out-csv", csv_path, "--fig-dir", fig_dir])
        import pandas as pd

        df = pd.read_csv(csv_path)
        assert len(df) == 2 and df["run"].iloc[0] == "run"
        assert os.path.exists(os.path.join(fig_dir, "e7_gradcam_grid.png"))


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
