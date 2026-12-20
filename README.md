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

## Sonuçlar

`results/results.csv`: tüm koşular (her koşu bir satır; `kaynak` sütunu koşuyu kimin çalıştırdığını gösterir).
`results/ozet.csv`: ayar başına 3 tohumun ortalaması ± örneklem standart sapması (n−1), doğrulama kümesi.
`results/e7_eval.csv`: E7 kısayol değerlendirmesi (temiz / doğru renkli kare / yanlış renkli kare, Grad-CAM ısı oranı).

Notlar: E1 `dw_cnn` koşuları ile E2 `dw_cnn_ihc` koşuları aynı ayardır (aynı tohumlarda aynı sonuç, tekrarlanabilirlik).
Erken durdurmayla (patience 7) kesilen ilk `plain_cnn` denemesi ile 10 epoch'luk pilot koşu tabloya alınmadı.
E7 satırlarındaki doğrulama skoru işaretli (kareli) doğrulama kümesindendir, bu yüzden 1,0'a yakındır.

## Deneyleri yeniden üretme (E2–E7 ve test)

Hepsi aynı hazırlığı kullanır (`--patience 40 --seed 42/43/44`, `--out` ve `--results` Drive'a).
Aşağıda `S` = `/content/bci-her2-classification/src`, `C` = `/content/cache`.

```python
# E2: girdi türü (IHC taban çizgisi E1 dw_cnn ile aynıdır)
!python S/train.py --cache C --exp E2 --model dw_cnn --modality HE --tag he --patience 40 --seed 42 ...

# E3: sınıf dengesizliği (--loss ce | weighted_ce | focal, ya da --sampler weighted)
!python S/train.py --cache C --exp E3 --model dw_cnn --loss weighted_ce --tag wce --patience 40 --seed 42 ...
!python S/train.py --cache C --exp E3 --model dw_cnn --loss focal --tag focal --patience 40 --seed 42 ...
!python S/train.py --cache C --exp E3 --model dw_cnn --sampler weighted --tag sampler --patience 40 --seed 42 ...

# E4: çözünürlük (önce cache_images.py --size 128 ve --size 384 ile önbellekleri üret)
!python S/cache_images.py --root /content/bci/BCI_dataset --out C --size 384
!python S/train.py --cache C --exp E4 --model dw_cnn --size 384 --tag size384 --patience 40 --seed 42 ...

# E5: sıralı etiket
!python S/train.py --cache C --exp E5 --model dw_cnn --loss ordinal --tag ordinal --patience 40 --seed 42 ...

# E7: kontrollü kısayol (işaretçili önbellek üret, eğit, sonra shortcut.py eval ile üç koşulda değerlendir)
!python S/shortcut.py make --cache C --out /content/cache_e7_p100 --p 1.0
!python S/train.py --cache /content/cache_e7_p100 --exp E7 --model dw_cnn --tag p100 --patience 40 --seed 42 ...
!python S/shortcut.py eval --cache C --weights <koşu>/best.pt --model dw_cnn --run dw_cnn_p100_42 --out-csv results/e7_eval.csv

# Test: seçilen ayar (dw_cnn, IHC, 384) test kümesinde bir kere
!python S/train.py --cache C --exp TEST --model dw_cnn --size 384 --tag final --eval-test --patience 40 --seed 42 ...
```

`...` yerine `--out` ve `--results` yollarını yazın (yukarıdaki E1 komutundaki gibi). Tam komut satırları
yukarıdaki E1/E6 örnekleriyle aynı biçimdedir; etiketler (`--tag`) `results.csv`'deki `run` adlarından okunabilir.
Veri bölme ve tohumlar için `docs/` altındaki yol haritasına bakın.
