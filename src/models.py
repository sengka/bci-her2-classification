"""Dört model ve üç dondurma stratejisi.

    build_model(name, pretrained=True, freeze="full", num_outputs=4)

name:
    "scratch_cnn"   : 4 bloklu sıfırdan CNN (yaklaşık 0,4 M parametre)
    "resnet18"      : ResNet-18
    "mobilenet_v2"  : MobileNetV2
    "efficientnet_b0": EfficientNet-B0

pretrained: True ise ImageNet-1K ağırlıkları indirilir (internet gerekir), False ise rastgele başlar.
            "scratch_cnn" için yok sayılır.

freeze (sadece hazır ağırlıklı modellerde anlamlı):
    "full"       : hiçbir katman dondurulmaz, tüm ağ ince ayar edilir
    "last_block" : son blok ve sınıflandırıcı eğitilir, geri kalanı dondurulur
    "head_only"  : sadece sınıflandırıcı (son katman) eğitilir

num_outputs: 4 sınıf için 4 logit. Sıralı kayıpta (E5) 3 verilir.

Not: Dondurulan katmanlardaki BatchNorm'un çalışma istatistikleri, model train() kipindeyken
yine güncellenir (ağırlıklar dondurulur ama ortalama/varyans kayıtları değişir). Bu bilinçli bir
sadeleştirme, raporda not edilir.
"""
import torch
import torch.nn as nn
from torchvision import models as tvm

MODEL_NAMES = ["scratch_cnn", "resnet18", "mobilenet_v2", "efficientnet_b0"]
FREEZE_MODES = ["full", "last_block", "head_only"]


class ScratchCNN(nn.Module):
    """4 bloklu küçük CNN: [Conv3x3 - BatchNorm - ReLU - MaxPool] x 4, global ortalama, dropout, doğrusal."""

    def __init__(self, num_outputs=4, channels=(32, 64, 128, 256), dropout=0.3):
        super().__init__()
        blocks, in_ch = [], 3
        for out_ch in channels:
            blocks += [
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
            in_ch = out_ch
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_ch, num_outputs))

    def forward(self, x):
        x = self.pool(self.features(x)).flatten(1)
        return self.classifier(x)


def _set_requires_grad(module, flag):
    for p in module.parameters():
        p.requires_grad = flag


def _apply_freeze(model, name, freeze, head, last_blocks):
    """Dondurma stratejisini uygular. `head` sınıflandırıcı modül, `last_blocks` son blok(lar)."""
    if freeze == "full":
        return
    _set_requires_grad(model, False)
    _set_requires_grad(head, True)
    if freeze == "last_block":
        for block in last_blocks:
            _set_requires_grad(block, True)


def build_model(name, pretrained=True, freeze="full", num_outputs=4):
    if name not in MODEL_NAMES:
        raise ValueError(f"name {MODEL_NAMES} içinden biri olmalı, gelen: {name!r}")
    if freeze not in FREEZE_MODES:
        raise ValueError(f"freeze {FREEZE_MODES} içinden biri olmalı, gelen: {freeze!r}")

    if name == "scratch_cnn":
        return ScratchCNN(num_outputs)

    if name == "resnet18":
        weights = tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = tvm.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_outputs)
        _apply_freeze(model, name, freeze, head=model.fc, last_blocks=[model.layer4])

    elif name == "mobilenet_v2":
        weights = tvm.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        model = tvm.mobilenet_v2(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_outputs)
        _apply_freeze(model, name, freeze, head=model.classifier, last_blocks=[model.features[17:]])

    else:  # efficientnet_b0
        weights = tvm.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = tvm.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_outputs)
        _apply_freeze(model, name, freeze, head=model.classifier, last_blocks=[model.features[7:]])

    return model


def count_parameters(model):
    """(toplam, eğitilebilir) parametre sayısı."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


if __name__ == "__main__":
    # Hızlı kontrol: her model ve dondurma stratejisi için parametre sayısı ve çıkış boyutu.
    # python src/models.py            -> hazır ağırlıkları indirmeden (pretrained=False)
    # python src/models.py --pretrained
    import sys

    pretrained = "--pretrained" in sys.argv
    x = torch.randn(2, 3, 224, 224)
    for name in MODEL_NAMES:
        for freeze in (["full"] if name == "scratch_cnn" else FREEZE_MODES):
            model = build_model(name, pretrained=pretrained, freeze=freeze)
            model.eval()
            with torch.no_grad():
                out = model(x)
            total, trainable = count_parameters(model)
            print(f"{name:16s} freeze={freeze:10s} toplam={total / 1e6:6.2f} M  "
                  f"eğitilebilir={trainable / 1e6:6.2f} M  çıkış={tuple(out.shape)}")
