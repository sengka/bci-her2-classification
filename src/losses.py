"""E3 (sınıf dengesizliği) ve E5 (sıralı etiket) için kayıplar ve örnekleyici.

train.py'den bağımsız yazıldı; train.py'ye sadece birkaç satırlık bağlantı gerekir (bkz. build_loss ve
logits_to_probs).

E3:
    FocalLoss(gamma, weight)       : kolay örneklerin kaybını (1 - p_t)^gamma ile kısar, zor/az örnekli
                                     sınıflara odaklanır (Lin vd., 2017). gamma=0 -> düz çapraz entropi.
    make_weighted_sampler(labels)  : her sınıfın bir epoch'ta yaklaşık eşit sıklıkla görülmesi için
                                     WeightedRandomSampler (yerine koyarak örnekleme).
E5 (sıralı / ordinal):
    Etiket y ∈ {0,1,2,3} -> 3 ikili hedef [y>0, y>1, y>2]. Model 3 logit üretir (num_outputs=3),
    her biri BCE ile eğitilir (OrdinalBCELoss). Değerlendirmede 3 olasılık 4 sınıf olasılığına çevrilir
    (ordinal_to_class_probs), böylece compute_metrics, karışıklık matrisi vb. hiç değişmeden çalışır.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import WeightedRandomSampler

LOSS_NAMES = ["ce", "weighted_ce", "focal", "ordinal"]


def class_weights(labels, num_classes):
    """Ters frekans ağırlığı (ortalaması 1). train.py'deki class_weights ile aynı formül."""
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes).astype(np.float64)
    w = counts.sum() / (num_classes * np.maximum(counts, 1))
    return torch.tensor(w / w.mean(), dtype=torch.float32)


# ---------------------------------------------------------------------------
# E3: focal loss ve ağırlıklı örnekleme
# ---------------------------------------------------------------------------

class FocalLoss(nn.Module):
    """Çok sınıflı focal loss: FL = -alpha_y * (1 - p_y)^gamma * log p_y, ortalama.

    weight: sınıf ağırlıkları (alpha), None ise hepsi 1. Ağırlık verilirse ortalama, CrossEntropyLoss'taki gibi
    ağırlıkların toplamına bölünerek alınır (gamma=0'da nn.CrossEntropyLoss(weight=...) ile birebir aynı).
    """

    def __init__(self, gamma=2.0, weight=None):
        super().__init__()
        if gamma < 0:
            raise ValueError("gamma negatif olamaz.")
        self.gamma = float(gamma)
        self.register_buffer("weight", None if weight is None else torch.as_tensor(weight, dtype=torch.float32))

    def forward(self, logits, target):
        logp = F.log_softmax(logits.float(), dim=1)
        logp_t = logp.gather(1, target.long().unsqueeze(1)).squeeze(1)
        p_t = logp_t.exp()
        loss = -((1.0 - p_t).clamp(min=0.0) ** self.gamma) * logp_t
        if self.weight is None:
            return loss.mean()
        w = self.weight.to(logits.device)[target.long()]
        return (w * loss).sum() / w.sum()


def make_weighted_sampler(labels, num_classes=4, num_samples=None, generator=None):
    """Her örneğe 1 / (sınıfının örnek sayısı) ağırlığı veren WeightedRandomSampler.

    Beklentide her sınıf bir epoch'ta eşit sayıda görülür. Azınlık sınıfı (0) tekrar tekrar, çoğunluk
    sınıfı (2+) seyrek görülür. DataLoader'da `shuffle` yerine `sampler=` ile kullanılır.
    """
    labels = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    per_sample = 1.0 / np.maximum(counts[labels], 1)
    return WeightedRandomSampler(torch.as_tensor(per_sample, dtype=torch.double),
                                 num_samples=len(labels) if num_samples is None else num_samples,
                                 replacement=True, generator=generator)


# ---------------------------------------------------------------------------
# E5: sıralı (ordinal) etiket
# ---------------------------------------------------------------------------

def ordinal_targets(y, num_classes=4):
    """(N,) tam sayı etiket -> (N, K-1) ikili hedef. Örnek: 2 -> [1, 1, 0]."""
    y = torch.as_tensor(y).long()
    thresholds = torch.arange(num_classes - 1, device=y.device)
    return (y.unsqueeze(1) > thresholds).float()


class OrdinalBCELoss(nn.Module):
    """3 logit + BCE. Hedef olarak düz sınıf etiketi (0-3) alır, ikili hedefleri kendisi üretir.

    Böylece train.py'deki `loss_fn(model(x), y)` çağrıları değişmeden çalışır.
    pos_weight: (K-1,) her eşik için pozitif örnek ağırlığı (isteğe bağlı, dengesizlik için).
    """

    def __init__(self, num_classes=4, pos_weight=None):
        super().__init__()
        self.num_classes = num_classes
        self.register_buffer("pos_weight",
                             None if pos_weight is None else torch.as_tensor(pos_weight, dtype=torch.float32))

    def forward(self, logits, target):
        if logits.shape[1] != self.num_classes - 1:
            raise ValueError(f"Sıralı kayıp {self.num_classes - 1} logit bekliyor, gelen {logits.shape[1]}. "
                             f"Modeli num_outputs={self.num_classes - 1} ile kur.")
        t = ordinal_targets(target, self.num_classes).to(logits.device)
        pw = None if self.pos_weight is None else self.pos_weight.to(logits.device)
        return F.binary_cross_entropy_with_logits(logits.float(), t, pos_weight=pw)


def ordinal_to_class_probs(logits):
    """(N, K-1) sıralı logit -> (N, K) sınıf olasılığı (satır toplamı 1).

    q_k = P(y > k) = sigmoid(logit_k). Eşikler bağımsız eğitildiği için q bazen artabilir (q_1 > q_0 gibi);
    bunu düzeltmek için kümülatif minimum alınır, sonra P(y=0)=1-q_0, P(y=k)=q_{k-1}-q_k, P(y=K-1)=q_{K-2}.
    Not: argmax(P) ile "kaç eşik 0.5'i geçti" kuralı çoğu zaman aynı sınıfı verir ama her zaman değil
    (ör. q = [0.6, 0.45, 0.0] -> argmax 2+, eşik sayısı 1+). Metrikler argmax ile hesaplanır.
    """
    q = torch.sigmoid(logits.float())
    q = torch.cummin(q, dim=1).values
    ones = torch.ones_like(q[:, :1])
    zeros = torch.zeros_like(q[:, :1])
    upper = torch.cat([ones, q], dim=1)      # P(y > k-1), k = 0..K-1
    lower = torch.cat([q, zeros], dim=1)     # P(y > k)
    probs = (upper - lower).clamp(min=0.0)
    return probs / probs.sum(dim=1, keepdim=True).clamp(min=1e-12)


def logits_to_probs(logits, ordinal=False):
    """train.py'nin evaluate'indeki softmax'ın yerine geçer: sıralı kipte ordinal_to_class_probs, değilse softmax."""
    return ordinal_to_class_probs(logits) if ordinal else torch.softmax(logits.float(), dim=1)


def num_outputs_for(loss_name, num_classes=4):
    """Modelin çıkış sayısı: sıralı kayıpta K-1, diğerlerinde K."""
    return num_classes - 1 if loss_name == "ordinal" else num_classes


def build_loss(name, train_labels=None, num_classes=4, gamma=2.0, device=None):
    """Kayıp adına göre kayıp nesnesi. train.py'de tek satırla kullanılmak için.

    ce          : nn.CrossEntropyLoss()
    weighted_ce : ters frekans ağırlıklı CrossEntropyLoss (train.py'deki mevcut davranışla aynı)
    focal       : FocalLoss(gamma), ağırlıksız (ağırlığı örnekleyici ya da weighted_ce ile ayrı denemek için)
    ordinal     : OrdinalBCELoss (model num_outputs=3 olmalı)
    """
    if name == "ce":
        loss = nn.CrossEntropyLoss()
    elif name == "weighted_ce":
        if train_labels is None:
            raise ValueError("weighted_ce için train_labels gerekli.")
        loss = nn.CrossEntropyLoss(weight=class_weights(train_labels, num_classes))
    elif name == "focal":
        loss = FocalLoss(gamma=gamma)
    elif name == "ordinal":
        loss = OrdinalBCELoss(num_classes=num_classes)
    else:
        raise ValueError(f"Kayıp {LOSS_NAMES} içinden biri olmalı, gelen: {name!r}")
    return loss if device is None else loss.to(device)
