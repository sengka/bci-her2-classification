"""Kendi yazdığımız üç CNN mimarisi. Hazır model ve hazır ağırlık kullanılmaz, hepsi sıfırdan eğitilir.

    build_model(name, num_outputs=4, width=32, depth=None, dropout=0.3, use_bn=True, use_skip=True)

name:
    "plain_cnn"   : Düz CNN. [Conv3x3 - BatchNorm - ReLU - MaxPool] bloklarının art arda dizilmesi.
    "mini_resnet" : Küçük ResNet. Artık (residual) bloklarla; atlama bağlantısı `use_skip` ile kapatılabilir.
    "dw_cnn"      : Derinlemesine ayrılabilir evrişimlerle (depthwise separable) hafif CNN.

Ablasyon düğmeleri (aynı mimaride bir parçayı çıkarıp farkı ölçmek için):
    width    : ilk katmandaki kanal sayısı (sonraki katmanlarda katlanarak artar)
    depth    : plain_cnn ve dw_cnn için blok sayısı (varsayılan 4); mini_resnet için aşama başına
               artık blok sayısı (varsayılan 1)
    dropout  : sınıflandırıcıdan önceki dropout oranı
    use_bn   : BatchNorm var mı
    use_skip : sadece mini_resnet, atlama bağlantısı var mı

Sözleşme (Grad-CAM için): her modelin `features` adlı evrişim gövdesi, `classifier` adlı son katmanı
ve en son evrişim çıktısını veren `gradcam_layer()` metodu vardır.
"""
import torch
import torch.nn as nn

MODEL_NAMES = ["plain_cnn", "mini_resnet", "dw_cnn"]


def _norm(channels, use_bn):
    return nn.BatchNorm2d(channels) if use_bn else nn.Identity()


def conv_block(in_ch, out_ch, use_bn, stride=1):
    """Conv3x3 - (BatchNorm) - ReLU."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=not use_bn),
        _norm(out_ch, use_bn),
        nn.ReLU(inplace=True),
    )


class _GlobalHead(nn.Module):
    """Global ortalama havuzlama, dropout, doğrusal katman. Üç modelde de aynı."""

    def __init__(self, in_ch, num_outputs, dropout):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_ch, num_outputs))

    def forward(self, x):
        return self.classifier(self.pool(x).flatten(1))


class _Net(nn.Module):
    """Üç modelin ortak tabanı: `classifier`, `head` içindeki son katmandır (Grad-CAM sözleşmesi)."""

    @property
    def classifier(self):
        return self.head.classifier


class PlainCNN(_Net):
    def __init__(self, num_outputs=4, width=32, depth=4, dropout=0.3, use_bn=True):
        super().__init__()
        blocks, in_ch = [], 3
        for i in range(depth):
            out_ch = width * 2 ** i
            blocks.append(nn.Sequential(conv_block(in_ch, out_ch, use_bn), nn.MaxPool2d(2)))
            in_ch = out_ch
        self.features = nn.Sequential(*blocks)
        self.head = _GlobalHead(in_ch, num_outputs, dropout)

    def forward(self, x):
        return self.head(self.features(x))

    def gradcam_layer(self):
        return self.features[-1][0]  # son bloğun evrişim çıktısı (MaxPool'dan önce)


class ResBlock(nn.Module):
    """İki Conv3x3 ve bir atlama bağlantısı: çıkış = ReLU(F(x) + kısayol(x)).

    Boyut veya kanal sayısı değişiyorsa kısayol 1x1 evrişimle uyarlanır.
    `use_skip=False` ise atlama bağlantısı yoktur, blok sıradan iki evrişim olur.
    """

    def __init__(self, in_ch, out_ch, stride, use_bn, use_skip):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=not use_bn)
        self.norm1 = _norm(out_ch, use_bn)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=not use_bn)
        self.norm2 = _norm(out_ch, use_bn)
        self.relu = nn.ReLU(inplace=True)
        self.use_skip = use_skip
        if use_skip and (stride != 1 or in_ch != out_ch):
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=not use_bn), _norm(out_ch, use_bn))
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = self.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        if self.use_skip:
            out = out + self.shortcut(x)
        return self.relu(out)


class MiniResNet(_Net):
    """Giriş evrişimi + 4 aşama (kanallar width, 2w, 4w, 8w; ilk aşamadan sonra boyut yarıya iner)."""

    def __init__(self, num_outputs=4, width=32, depth=1, dropout=0.3, use_bn=True, use_skip=True):
        super().__init__()
        stem = conv_block(3, width, use_bn, stride=2)
        stages, in_ch = [], width
        for i in range(4):
            out_ch = width * 2 ** i
            blocks = []
            for j in range(depth):
                stride = 2 if (i > 0 and j == 0) else 1
                blocks.append(ResBlock(in_ch, out_ch, stride, use_bn, use_skip))
                in_ch = out_ch
            stages.append(nn.Sequential(*blocks))
        self.features = nn.Sequential(stem, *stages)
        self.head = _GlobalHead(in_ch, num_outputs, dropout)

    def forward(self, x):
        return self.head(self.features(x))

    def gradcam_layer(self):
        return self.features[-1]  # son aşamanın çıktısı


def dw_block(in_ch, out_ch, use_bn, stride=1):
    """Depthwise 3x3 (her kanala ayrı filtre) + pointwise 1x1 (kanalları karıştırır)."""
    return nn.Sequential(
        nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch, bias=not use_bn),
        _norm(in_ch, use_bn),
        nn.ReLU(inplace=True),
        nn.Conv2d(in_ch, out_ch, 1, bias=not use_bn),
        _norm(out_ch, use_bn),
        nn.ReLU(inplace=True),
    )


class DepthwiseCNN(_Net):
    def __init__(self, num_outputs=4, width=32, depth=4, dropout=0.3, use_bn=True):
        super().__init__()
        layers = [conv_block(3, width, use_bn, stride=2)]
        in_ch = width
        for i in range(depth):
            out_ch = width * 2 ** (i + 1)
            layers.append(dw_block(in_ch, out_ch, use_bn, stride=2))
            in_ch = out_ch
        self.features = nn.Sequential(*layers)
        self.head = _GlobalHead(in_ch, num_outputs, dropout)

    def forward(self, x):
        return self.head(self.features(x))

    def gradcam_layer(self):
        return self.features[-1]


def build_model(name, num_outputs=4, width=32, depth=None, dropout=0.3, use_bn=True, use_skip=True):
    if name not in MODEL_NAMES:
        raise ValueError(f"name {MODEL_NAMES} içinden biri olmalı, gelen: {name!r}")
    if name == "plain_cnn":
        return PlainCNN(num_outputs, width, 4 if depth is None else depth, dropout, use_bn)
    if name == "mini_resnet":
        return MiniResNet(num_outputs, width, 1 if depth is None else depth, dropout, use_bn, use_skip)
    return DepthwiseCNN(num_outputs, width, 4 if depth is None else depth, dropout, use_bn)


def count_parameters(model):
    """(toplam, eğitilebilir) parametre sayısı."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


if __name__ == "__main__":
    # Hızlı kontrol: python src/models.py
    # Her model ve ablasyon varyantı için parametre sayısı, çıkış boyutu ve Grad-CAM katmanının çıktı boyutu.
    variants = [
        ("plain_cnn", {}), ("plain_cnn", {"use_bn": False}), ("plain_cnn", {"width": 16}),
        ("plain_cnn", {"depth": 3}), ("mini_resnet", {}), ("mini_resnet", {"use_skip": False}),
        ("mini_resnet", {"use_bn": False}), ("mini_resnet", {"depth": 2}), ("dw_cnn", {}),
    ]
    x = torch.randn(2, 3, 224, 224)
    for name, kw in variants:
        model = build_model(name, **kw).eval()
        cam = {}
        handle = model.gradcam_layer().register_forward_hook(lambda m, i, o: cam.update(shape=tuple(o.shape)))
        with torch.no_grad():
            out = model(x)
        handle.remove()
        total, _ = count_parameters(model)
        print(f"{name:12s} {str(kw):22s} parametre={total / 1e6:5.2f} M  çıkış={tuple(out.shape)}  "
              f"gradcam={cam['shape']}")
