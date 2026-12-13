"""Görüntü dönüşümleri (augmentation) ve normalizasyon.

Girdi: `CachedBCIDataset`'in verdiği PIL görüntüsü (224x224, RGB).
Çıktı: normalize edilmiş float tensör (3, H, W).

E6 deneyindeki augmentation karşılaştırması için üç kip var:
    "none"           : sadece tensöre çevirme ve normalizasyon
    "flip_rot"       : rastgele yatay/dikey çevirme + rastgele 90 derecenin katı döndürme
    "flip_rot_color" : yukarıdakiler + hafif renk oynatma (boya farklılıklarına dayanıklılık)

Doku görüntülerinin bir "yukarısı" yoktur, bu yüzden çevirme ve 90 derece döndürme etiketi
değiştirmez. Doğrulama ve test kümesine augmentation uygulanmaz.
"""
import random

from torchvision import transforms

# ImageNet istatistikleri: hazır ağırlıklı modeller bunlarla eğitildi, sıfırdan CNN'de de kullanıyoruz
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

AUGMENT_MODES = ["none", "flip_rot", "flip_rot_color"]


class RandomRot90:
    """Görüntüyü 0, 90, 180 veya 270 derece döndürür (aralarda enterpolasyon olmaz)."""

    def __call__(self, img):
        return img.rotate(90 * random.randint(0, 3))

    def __repr__(self):
        return "RandomRot90()"


def build_transforms(train, augment="flip_rot", size=None):
    """Eğitim veya değerlendirme dönüşümünü döndürür.

    train   : True ise `augment` kipi uygulanır, False ise sadece normalizasyon.
    augment : "none", "flip_rot" veya "flip_rot_color".
    size    : verilirse görüntü bu boyuta yeniden boyutlandırılır (önbellek boyutundan
              farklı bir boyut istenirse). None ise olduğu gibi bırakılır.
    """
    if augment not in AUGMENT_MODES:
        raise ValueError(f"augment {AUGMENT_MODES} içinden biri olmalı, gelen: {augment!r}")

    steps = []
    if size is not None:
        steps.append(transforms.Resize((size, size), antialias=True))
    if train and augment in ("flip_rot", "flip_rot_color"):
        steps += [transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(), RandomRot90()]
    if train and augment == "flip_rot_color":
        steps.append(transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02))
    steps += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(steps)
