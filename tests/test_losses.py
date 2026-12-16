"""losses.py testleri. Çalıştırma: python -m pytest tests/  (ya da: python tests/test_losses.py)"""
import os
import sys
from collections import Counter

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from losses import (FocalLoss, OrdinalBCELoss, build_loss, class_weights, logits_to_probs,  # noqa: E402
                    make_weighted_sampler, num_outputs_for, ordinal_targets, ordinal_to_class_probs)
from models import build_model  # noqa: E402

# Eğitim kümesindeki gerçek dağılıma yakın (0: 172, 1+: 781, 2+: 1442, 3+: 916)
TRAIN_LIKE = np.repeat([0, 1, 2, 3], [172, 781, 1442, 916])


def test_focal_gamma0_equals_ce():
    torch.manual_seed(0)
    logits, y = torch.randn(64, 4), torch.randint(0, 4, (64,))
    assert torch.allclose(FocalLoss(gamma=0)(logits, y), nn.CrossEntropyLoss()(logits, y), atol=1e-6)
    w = class_weights(TRAIN_LIKE, 4)
    assert torch.allclose(FocalLoss(gamma=0, weight=w)(logits, y),
                          nn.CrossEntropyLoss(weight=w)(logits, y), atol=1e-6)


def test_focal_downweights_easy_examples():
    y = torch.tensor([0, 0])
    easy, hard = torch.tensor([[5.0, 0, 0, 0]]), torch.tensor([[0.2, 0, 0, 0]])
    ce, fl = nn.CrossEntropyLoss(), FocalLoss(gamma=2)
    # Kolay örnekte focal/ce oranı, zor örnektekinden çok daha küçük olmalı
    r_easy = fl(easy, y[:1]) / ce(easy, y[:1])
    r_hard = fl(hard, y[:1]) / ce(hard, y[:1])
    assert r_easy < 0.01 and r_hard > 0.3
    assert torch.isfinite(fl(torch.tensor([[50.0, -50, -50, -50]]), y[:1]))


def test_focal_backward():
    logits = torch.randn(8, 4, requires_grad=True)
    FocalLoss(gamma=2)(logits, torch.randint(0, 4, (8,))).backward()
    assert torch.isfinite(logits.grad).all()


def test_weighted_sampler_balances_classes():
    g = torch.Generator().manual_seed(0)
    sampler = make_weighted_sampler(TRAIN_LIKE, generator=g)
    assert len(sampler) == len(TRAIN_LIKE)
    counts = Counter(TRAIN_LIKE[i] for i in sampler)
    frac = np.array([counts[c] for c in range(4)]) / len(TRAIN_LIKE)
    assert np.all(np.abs(frac - 0.25) < 0.03), frac


def test_class_weights_match_train_py_formula():
    w = class_weights(TRAIN_LIKE, 4)
    assert abs(float(w.mean()) - 1.0) < 1e-6
    assert w[0] > w[1] > w[3] > w[2]  # az örnekli sınıf daha ağır


def test_ordinal_targets():
    t = ordinal_targets(torch.tensor([0, 1, 2, 3]))
    assert t.tolist() == [[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1]]


def test_ordinal_probs_valid_and_consistent():
    torch.manual_seed(0)
    logits = torch.randn(500, 3) * 3
    p = ordinal_to_class_probs(logits)
    assert p.shape == (500, 4)
    assert torch.all(p >= 0) and torch.allclose(p.sum(1), torch.ones(500), atol=1e-5)
    # Monoton olmayan eşikler düzeltiliyor: q = [0.2, 0.9, 0.1] -> kümülatif min [0.2, 0.2, 0.1]
    p2 = ordinal_to_class_probs(torch.logit(torch.tensor([[0.2, 0.9, 0.1]])))
    assert torch.allclose(p2, torch.tensor([[0.8, 0.0, 0.1, 0.1]]), atol=1e-5)
    # Kesin tahminler
    big = torch.tensor([[-9.0, -9, -9], [9, -9, -9], [9, 9, -9], [9, 9, 9]])
    assert ordinal_to_class_probs(big).argmax(1).tolist() == [0, 1, 2, 3]


def test_ordinal_loss_trains_a_toy_problem():
    """Tek boyutlu sıralı problem: x ~ y + gürültü. Küçük bir doğrusal model 3 eşiği öğrenebilmeli."""
    torch.manual_seed(0)
    y = torch.randint(0, 4, (800,))
    x = (y.float() + 0.25 * torch.randn(800)).unsqueeze(1)
    model = nn.Linear(1, 3)
    loss_fn = OrdinalBCELoss()
    opt = torch.optim.Adam(model.parameters(), lr=0.1)
    for _ in range(300):
        opt.zero_grad()
        loss_fn(model(x), y).backward()
        opt.step()
    acc = (logits_to_probs(model(x), ordinal=True).argmax(1) == y).float().mean()
    assert acc > 0.9, acc


def test_ordinal_loss_rejects_wrong_width():
    try:
        OrdinalBCELoss()(torch.randn(4, 4), torch.tensor([0, 1, 2, 3]))
    except ValueError:
        return
    raise AssertionError("4 logit ile hata vermeliydi")


def test_build_loss_and_models():
    for name in ["ce", "weighted_ce", "focal", "ordinal"]:
        k = num_outputs_for(name)
        for arch in ["plain_cnn", "mini_resnet", "dw_cnn"]:
            model = build_model(arch, num_outputs=k).eval()
            out = model(torch.randn(2, 3, 64, 64))
            assert out.shape == (2, k)
            loss = build_loss(name, train_labels=TRAIN_LIKE)(out, torch.tensor([0, 3]))
            assert torch.isfinite(loss)
            p = logits_to_probs(out, ordinal=name == "ordinal")
            assert p.shape == (2, 4) and torch.allclose(p.sum(1), torch.ones(2), atol=1e-5)


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
