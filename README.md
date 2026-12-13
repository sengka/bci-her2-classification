# BCI Veri Setinde HER2 Sınıflandırması

YZM393 Yapay Sinir Ağları dönem projesi. BCI veri setindeki doku görüntülerinden HER2 düzeyini
(0, 1+, 2+, 3+) tahmin eden modelleri karşılaştırıyoruz (ablasyon çalışması) ve Grad-CAM ile
modelin neye baktığını inceliyoruz.

Proje tanımı, görev paylaşımı ve haftalık plan: [docs/YZM393_Proje_Yol_Haritasi.pdf](docs/YZM393_Proje_Yol_Haritasi.pdf)

## Klasörler

| Klasör | İçerik |
|---|---|
| `src/` | Kod (veri hattı, modeller, eğitim, metrikler, Grad-CAM) |
| `results/` | Deney sonuçları, her koşu bir CSV satırı |
| `docs/` | Yol haritası ve rapor dosyaları |

Veri (`BCI`) ve `runs/` (TensorBoard kayıtları) repoya girmez. BCI lisansı gereği veriyi paylaşmıyoruz,
herkes kendi Colab hesabına indirir.

## Ortak sözleşme

- `BCIDataset(root, transform)` her örnek için `(görüntü, etiket, dosya_adı)` döndürür. Etiket 0-3.
- `build_model(ad, num_outputs, width, depth, dropout, use_bn, use_skip)` bir `nn.Module` döndürür. Modeller (`plain_cnn`, `mini_resnet`, `dw_cnn`) bize ait, hazır model ve ağırlık kullanılmaz. Çıkış 4 logit (sıralı kayıpta 3). Her modelde `features`, `classifier` ve `gradcam_layer()` bulunur.
- `compute_metrics(y_true, y_prob)` bir sözlük döndürür: makro-F1, dengeli doğruluk, sınıf bazlı değerler, ROC-AUC, QWK, MAE.
- TensorBoard klasörü: `runs/{deney}/{model}_{tohum}`.

## Çalışma düzeni

1. `main`'e doğrudan yazmayız. Herkes kendi dalında çalışır: `kisi1/<konu>`, `kisi2/<konu>`.
2. İş bitince Pull Request açılır, diğer kişi bakıp onaylayınca birleştirilir.
3. Her deney sonucu `results/` altına CSV olarak girer.

## Colab'da çalıştırma

```python
from google.colab import drive
drive.mount('/content/drive')
!git clone https://github.com/sengka/bci-her2-classification.git
%cd bci-her2-classification
!python src/bci_data.py /content/bci/<...>/IHC/train
```
