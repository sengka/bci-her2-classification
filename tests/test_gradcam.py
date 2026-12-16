"""gradcam.py testleri. Çalıştırma: python -m pytest tests/  (ya da: python tests/test_gradcam.py)"""
import os
import sys
import tempfile

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from gradcam import GradCAM, denormalize, gradcam, heat_mass_ratio, main, overlay  # noqa: E402
from models import build_model  # noqa: E402

VARIANTS = [("plain_cnn", {}), ("plain_cnn", {"use_bn": False}), ("mini_resnet", {}),
            ("mini_resnet", {"use_skip": False, "depth": 2}), ("dw_cnn", {}), ("dw_cnn", {"use_bn": False})]


def _model(name="dw_cnn", **kw):
    torch.manual_seed(0)
    return build_model(name, width=8, **kw).eval()


def test_shape_range_all_models():
    x = torch.randn(3, 64, 64)
    for name, kw in VARIANTS:
        model = _model(name, **kw)
        for method in ("gradcam", "gradcampp"):
            cam = gradcam(model, x, method=method)
            assert cam.shape == (64, 64), (name, kw, method)
            assert np.isfinite(cam).all()
            assert cam.min() >= 0 and cam.max() <= 1
        assert len(model.gradcam_layer()._forward_hooks) == 0, "kanca sökülmemiş"


def test_gradcam_equals_cam_for_gap_linear_head():
    """dw_cnn ve mini_resnet'te gradcam_layer'dan sonra sadece GAP + Linear var. Bu durumda gradyan kanal başına
    sabittir (W_ck / hw) ve Grad-CAM, sınıflandırıcı ağırlıklarıyla hesaplanan klasik CAM'e (Zhou vd. 2016) eşit
    olmalı. Bu, ağırlık ve gradyanın doğru katmandan alındığını bağımsız olarak doğrular."""
    for name in ("dw_cnn", "mini_resnet"):
        model = _model(name)
        x = torch.randn(1, 3, 64, 64)
        acts = {}
        h = model.gradcam_layer().register_forward_hook(lambda m, i, o: acts.update(a=o.detach().clone()))
        with torch.no_grad():
            target = int(model(x).argmax())
        h.remove()
        w = model.classifier[-1].weight[target].detach()                     # (K,)
        cam = torch.relu((w.view(1, -1, 1, 1) * acts["a"]).sum(1, keepdim=True))
        cam = torch.nn.functional.interpolate(cam, size=(64, 64), mode="bilinear", align_corners=False)[0, 0]
        cam = ((cam - cam.min()) / (cam.max() - cam.min())).numpy()
        ours = gradcam(model, x, target=target, method="gradcam")
        np.testing.assert_allclose(ours, cam, atol=1e-5)


class _RedDetector(nn.Module):
    """Elle kurulmuş ağ: 1. kanal kırmızılık, 2. kanal yeşillik. Sınıf 0 = 'kırmızı var', sınıf 1 = 'yeşil var'."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 2, 1, bias=False)
        with torch.no_grad():
            self.conv.weight.copy_(torch.tensor([[1., -.5, -.5], [-.5, 1., -.5]]).view(2, 3, 1, 1))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.fc.weight.copy_(torch.eye(2))

    def forward(self, x):
        return self.fc(self.pool(torch.relu(self.conv(x))).flatten(1))

    def gradcam_layer(self):
        return self.conv


def test_localizes_known_region():
    """Sol üstte kırmızı, sağ altta yeşil kare: sınıf 0'ın ısısı sol üstte, sınıf 1'inki sağ altta olmalı."""
    model = _RedDetector().eval()
    x = torch.zeros(1, 3, 32, 32)
    x[0, 0, 2:10, 2:10] = 1.0
    x[0, 1, 20:30, 20:30] = 1.0
    red, green = np.zeros((32, 32), bool), np.zeros((32, 32), bool)
    red[2:10, 2:10] = True
    green[20:30, 20:30] = True
    for method in ("gradcam", "gradcampp"):
        c0 = gradcam(model, x, target=0, method=method)
        c1 = gradcam(model, x, target=1, method=method)
        assert heat_mass_ratio(c0, red) > 0.8, method
        assert heat_mass_ratio(c1, green) > 0.8, method


def test_batch_matches_single_and_target():
    model = _model("mini_resnet")
    xb = torch.randn(4, 3, 48, 48)
    for method in ("gradcam", "gradcampp"):
        batch = gradcam(model, xb, method=method)
        assert batch.shape == (4, 48, 48)
        for i in range(4):
            np.testing.assert_allclose(batch[i], gradcam(model, xb[i], method=method), atol=1e-5)
    heat, logits = GradCAM(model)(xb, target=[0, 1, 2, 3])
    assert heat.shape == (4, 48, 48) and logits.shape == (4, 4)
    a = gradcam(model, xb[:1], target=0)
    b = gradcam(model, xb[:1], target=3)
    assert not np.allclose(a, b), "farklı sınıflar için ısı haritası aynı çıkmamalı"


def test_model_state_untouched():
    model = _model("plain_cnn").train()
    gradcam(model, torch.randn(1, 3, 32, 32))
    assert model.training, "modelin eğitim/değerlendirme kipi geri yüklenmeli"
    assert all(p.grad is None for p in model.parameters()), "parametrelerde gradyan birikmemeli"


def test_overlay_and_denormalize():
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    img = torch.rand(3, 20, 30)
    back = denormalize((img - mean) / std)
    assert back.shape == (20, 30, 3) and back.dtype == np.uint8
    np.testing.assert_allclose(back / 255.0, img.permute(1, 2, 0).numpy(), atol=1 / 255)
    vis = overlay(back, np.random.rand(20, 30).astype(np.float32))
    assert vis.shape == (20, 30, 3) and vis.dtype == np.uint8


def test_heat_mass_ratio():
    cam = np.zeros((10, 10))
    cam[:5] = 1.0
    mask = np.zeros((10, 10), bool)
    mask[:5, :5] = True
    assert abs(heat_mass_ratio(cam, mask) - 0.5) < 1e-9
    assert np.isnan(heat_mass_ratio(np.zeros((4, 4)), np.ones((4, 4), bool)))


def test_command_line_end_to_end():
    """Sahte önbellek + rastgele ağırlıklarla komut satırı: PNG'ler ve TensorBoard kaydı oluşmalı."""
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        cache = os.path.join(tmp, "cache")
        os.makedirs(cache)
        labels = np.repeat(np.arange(4), 15).astype(np.int64)
        names = np.array([f"{i:05d}_train_{['0', '1+', '2+', '3+'][y]}.png" for i, y in enumerate(labels)])
        images = rng.integers(0, 256, (len(labels), 64, 64, 3), dtype=np.uint8)
        np.savez(os.path.join(cache, "IHC_train_64.npz"), images=images, labels=labels, names=names)
        run = os.path.join(tmp, "run")
        os.makedirs(run)
        torch.save(_model("dw_cnn").state_dict(), os.path.join(run, "best.pt"))
        out = os.path.join(tmp, "out")
        rows = main(["--cache", cache, "--size", "64", "--model", "dw_cnn", "--width", "8",
                     "--weights", os.path.join(run, "best.pt"), "--out", out])
        assert len(rows) == 8
        assert os.path.exists(os.path.join(out, "gradcam_grid.png"))
        assert len(os.listdir(os.path.join(out, "ornekler"))) == 8
        assert any(f.startswith("events.out.tfevents") for f in os.listdir(run))


if __name__ == "__main__":
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print("geçti:", _name)
