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

BCI verisini https://bupt-ai-cz.github.io/BCI sayfasındaki formla isteyin (veri repoya konmaz).
Zip'i Drive'a koyup Colab'ın yerel diskine açın:

```python
from google.colab import drive
drive.mount('/content/drive')
!cp /content/drive/MyDrive/BCI_dataset.zip /content/
!unzip -q /content/BCI_dataset.zip -d /content/bci
!git clone https://github.com/sengka/bci-her2-classification.git
```

1. Veri kontrolü (görüntü sayısı ve sınıf dağılımı):
```python
!python /content/bci-her2-classification/src/bci_data.py /content/bci/BCI_dataset/IHC/train
```
2. Görüntüleri bir kere 224x224'e küçültüp önbelleğe al (yaklaşık 4 dakika):
```python
!python /content/bci-her2-classification/src/cache_images.py --root /content/bci/BCI_dataset --out /content/cache --size 224
```
3. Modellerin parametre sayısı ve çıkış boyutları:
```python
!python /content/bci-her2-classification/src/models.py
```
4. Hızlı deneme (2 epoch, 256 örnek):
```python
!python /content/bci-her2-classification/src/train.py --cache /content/cache --exp deneme --model plain_cnn --epochs 2 --limit 256 --out /content/runs --results /content/deneme.csv
```
5. Gerçek eğitim (sonuçlar ortak Drive klasörüne yazılır):
```python
!python /content/bci-her2-classification/src/train.py --cache /content/cache --exp E1 --model mini_resnet --seed 42 --out /content/drive/MyDrive/bci-her2-classification/runs --results /content/drive/MyDrive/bci-her2-classification/results.csv
```
6. TensorBoard:
```python
%load_ext tensorboard
%tensorboard --logdir /content/drive/MyDrive/bci-her2-classification/runs
```

`train.py` seçenekleri: `--model` (plain_cnn, mini_resnet, dw_cnn), `--modality` (IHC, HE), `--size`,
`--augment` (none, flip_rot, flip_rot_color), `--loss` (ce, weighted_ce), `--width`, `--depth`, `--dropout`,
`--no-bn`, `--no-skip`, `--seed`, `--eval-test` (test kümesini en sonda bir kere değerlendirir).

`--split-mode grouped` doğrulamayı rastgele yama yerine yaklaşık slayt gruplarına göre ayırır (`src/grouping.py`, E6).
Gruplar H&E renk özelliklerinden KMeans ile bulunur, gerçek hasta kimliği değildir. Bölmeyi eğitimsiz incelemek için:
```python
!python /content/bci-her2-classification/src/grouping.py --cache /content/cache
```
Gruplu bölmeyle eğitim (`--tag grouped` ile, tohum 42, 43, 44):
```python
!python /content/bci-her2-classification/src/train.py --cache /content/cache --exp E6 --model dw_cnn --split-mode grouped --tag grouped --patience 40 --seed 42 --out /content/drive/MyDrive/bci-her2-classification/runs --results /content/drive/MyDrive/bci-her2-classification/results.csv
```
