# YZM393 Dönem Projesi: BCI Veri Setinde HER2 Sınıflandırması (Proje Brifi)

Bu belge, projeye sonradan katılan kişinin (Kişi 2) ve onun kullandığı yapay zeka asistanının projeyi sıfırdan
anlayabilmesi için yazıldı. Önce "Proje" ve "Kurallar" bölümlerini okuyun, sonra kendi görevlerinize ("Kişi 2'nin
görevleri") bakın. Kod: https://github.com/sengka/bci-her2-classification (Kişi 1 = repo sahibi).

## 1. Proje

- **Ders:** YZM393 Yapay Sinir Ağları, Samsun Üniversitesi. 2 kişilik ekip.
- **Amaç:** Doku görüntüsünden HER2 düzeyini 4 sınıftan biri olarak tahmin etmek: **0, 1+, 2+, 3+**. Farklı mimarileri ve
  ayarları aynı koşullarda karşılaştırmak (ablasyon çalışması), modelin görüntünün neresine baktığını Grad-CAM ile incelemek.
- **Hocanın açık istekleri:** (1) Dataset sınıfı sınıfı **dosya adından** çıkarsın. (2) TensorBoard. (3) Metrikler.
  (4) Ablasyon çalışması. (5) Farklı modellerle farklı şeyler denensin.
- **ÖNEMLİ KURAL:** Hoca **hazır model ve hazır ağırlık kullanmamamızı** söyledi. Mimarileri biz yazıyoruz, sıfırdan
  eğitiyoruz. Yani `torchvision.models`, `timm`, ImageNet ağırlığı, transfer öğrenme **yasak**. (Teslim edilen öneri
  formunda hâlâ ResNet-18/MobileNetV2/EfficientNet-B0 ve transfer öğrenme yazıyor. Bu eski plandı, geçersiz.)
- **Test kümesi kuralı:** Model ve ayar seçimi yalnızca doğrulama kümesine göre yapılır. Test kümesi en sonda, en iyi
  ayarla, **bir kere** değerlendirilir (`--eval-test`).

## 2. Veri

- **BCI** (Breast Cancer Immunohistochemical): 4.873 H&E–IHC görüntü çifti, 1024x1024 PNG. Lisans: akademik, ticari olmayan
  kullanım için ücretsiz. **Veriyi repoya koymayın, paylaşmayın.** İndirme: https://bupt-ai-cz.github.io/BCI
- **Klasör yapısı:** `BCI_dataset/{HE,IHC}/{train,test}/`. HE ve IHC'de dosya adları birebir aynı, yani aynı etiketle eşleşir.
- **Dosya adı:** `00004_train_1+.png` -> sıra no, bölme, sınıf. Regex: `^(\d+)_(train|test)_(0|1\+|2\+|3\+)\.png$`.
  Etiket eşlemesi: 0->0, 1+->1, 2+->2, 3+->3.
- **Sayılar:** train 3.896 (0: 202, 1+: 919, 2+: 1.697, 3+: 1.078), test 977 (0: 38, 1+: 235, 2+: 446, 3+: 258).
  Sınıflar dengesiz. Her şeye "2+" diyen bir model %44 doğruluk alır, bu yüzden **ana metrik makro-F1**.
- **Dikkat (etiket gürültüsü ve sızıntı):** HER2 etiketleri **slayt (WSI) düzeyinde**; 3+ etiketli bir slaytın tümör olmayan
  bir bölgesi de 3+ etiketi alır (örn. gri/boyasız IHC görüntüsü 3+ olabilir). Dosya adında hasta/slayt numarası yok ve resmî
  bölme görüntü düzeyinde rastgele, yani aynı hastanın komşu görüntüleri hem eğitimde hem doğrulamada olabilir. Bu yüzden
  **doğrulama/test makro-F1'i iyimser** çıkar. E6 deneyi (gruplanmış bölme) bunu ölçecek.

## 3. Repo yapısı ve ortak sözleşme

```
src/bci_data.py       parse_filename, BCIDataset, CachedBCIDataset, stratified_train_val_indices
src/cache_images.py   PNG'leri küçültüp .npz önbelleğe yazar
src/augment.py        build_transforms(train, augment, size)
src/models.py         build_model(...), count_parameters(...)
src/train.py          eğitim döngüsü + TensorBoard + results.csv
src/metrics.py        (Kişi 2 yazacak) compute_metrics
src/gradcam.py        (Kişi 2 yazacak)
results/              sonuç tabloları
docs/                 yol haritası PDF'i, bu brif
```

- **Önbellek:** `python src/cache_images.py --root <BCI_dataset> --out /content/cache --size 224` ->
  `<out>/<IHC|HE>_<train|test>_<size>.npz` (anahtarlar: `images` (N,size,size,3 uint8), `labels` int64, `names`).
- **Dataset:** `CachedBCIDataset(npz_path, transform=None, indices=None)` her örnek için `(görüntü, etiket:int, dosya_adı:str)`
  döndürür. `transform=None` ise görüntü PIL olarak gelir. `BCIDataset` (PNG'den okur) aynı sözleşmeye sahip.
- **Bölme:** `stratified_train_val_indices(labels, val_fraction=0.15, seed=42)` -> (train_idx, val_idx). Eğitim 3.311, doğrulama 585.
  Bölme tohumu (`--split-seed 42`) **sabit kalır**, böylece tüm modeller aynı doğrulama kümesini görür.
- **Dönüşümler:** `build_transforms(train, augment="flip_rot", size=None)`; augment: `none | flip_rot | flip_rot_color`.
  ImageNet ortalama/std ile normalize edilir (ağırlık kullanmıyoruz, sadece girdi ölçeği için).
- **Modeller:** `build_model(name, num_outputs=4, width=32, depth=None, dropout=0.3, use_bn=True, use_skip=True)`.
  `name`: `plain_cnn` (0,39 M parametre), `mini_resnet` (1,23 M; artık bloklar, `use_skip=False` atlama bağlantısını kapatır),
  `dw_cnn` (derinlemesine ayrılabilir evrişimler). Her modelde: `.features` (evrişim gövdesi), `.classifier` (son katman),
  `.gradcam_layer()` (Grad-CAM için son evrişim çıktısını veren modül). Girdi boyutu esnek (global ortalama havuzlama var).
- **Eğitim:** `python src/train.py --cache /content/cache --exp E1 --model mini_resnet --seed 42 --out <runs_klasörü> --results <results.csv>`
  Seçenekler: `--model --modality {IHC,HE} --size --augment --loss {ce,weighted_ce} --width --depth --dropout --no-bn --no-skip
  --epochs 40 --batch-size 32 --lr 1e-3 --weight-decay 1e-4 --patience 7 --seed --split-seed --limit N (hızlı deneme)
  --eval-test --tag`. Optimizer Adam, cosine LR, AMP (GPU), en iyi epoch doğrulama makro-F1'e göre `best.pt`.
- **TensorBoard klasörü:** `<out>/<exp>/<model>[_<tag>]_<tohum>`. Kaydedilenler: `loss/train`, `loss/val`, `val/macro_f1`,
  `val/balanced_acc`, `val/accuracy`, `lr`, `val/confusion_matrix`, hparams.
- **results.csv sütunları:** exp, run, model, modality, size, width, depth, dropout, use_bn, use_skip, augment, loss, lr,
  batch_size, seed, epochs_run, best_epoch, val_macro_f1, val_balanced_acc, val_accuracy, test_macro_f1, test_balanced_acc,
  train_time_s.
- **Metrik modülü sözleşmesi:** `train.py`, `src/metrics.py` varsa `from metrics import compute_metrics` ile onu kullanır.
  `compute_metrics(y_true, y_prob)` girdi: `y_true` (N,) int, `y_prob` (N,4) softmax olasılığı. Çıktı: sözlük; **en az**
  `accuracy`, `balanced_acc`, `macro_f1` (float) ve `f1_per_class` (4 elemanlı liste) anahtarları zorunlu (train.py bunları okur).
  Her epoch çağrıldığı için hızlı olmalı ve bir sınıf doğrulamada hiç tahmin edilmediğinde bile hata vermemeli.

## 4. Deneyler

Her deneyde **bir şey değişir**, diğer her şey sabit. Final tablolarında 3 tohum (42, 43, 44) için ortalama ± std.

| Kod | Deney | Soru |
|---|---|---|
| E1 | Model karşılaştırması + mimari ablasyonu | plain_cnn / mini_resnet / dw_cnn; BatchNorm, atlama bağlantısı, genişlik, derinlik, dropout çıkarılınca ne olur |
| E2 | Girdi türü | H&E mi IHC mi HER2'yi daha iyi tahmin ediyor |
| E3 | Sınıf dengesizliği | ce, weighted_ce, ağırlıklı örnekleme, focal loss |
| E4 | Çözünürlük | 128 / 224 / 384 |
| E5 | Sıralı etiket | 3 ikili hedef (y>0, y>1, y>2) + BCE; QWK ve MAE de raporlanır |
| E6 | Bölme / augmentation / renk | resmî bölme vs gruplanmış bölme (sızıntı), augmentation kipleri |
| E7 | Kontrollü kısa yol | görüntüye yapay işaretçi ekle, ΔF1 ve Grad-CAM ısı kütlesi oranı, önlemler |

E2–E7, E1'in kazanan modeli üzerinde çalışır.

## 5. Mevcut durum

- Biten: veri hattı, önbellek, 3 model, `train.py`, TensorBoard. Hepsi Colab'da gerçek veriyle çalıştı.
- Pilot (`mini_resnet`, 10 epoch, IHC, tohum 42): doğrulama makro-F1 **0,74**, 79 sn. Dengeli doğruluk 0,71. Hataların
  yaklaşık %80'i komşu sınıflar arasında (1+↔2+, 2+↔3+). 0 sınıfı en zayıf (doğrulamada 30 örnek). Bu sayı iyimser
  (bölme sızıntısı, bkz. bölüm 2), rapora girmez.
- Şu an Kişi 1'de çalışıyor: E1 (3 mimari, tohum 42).

## 6. Kişi 2'nin görevleri

1. **`src/metrics.py` (G1).** Bölüm 3'teki sözleşmeye uy. Önerilen ek anahtarlar: `precision_per_class`, `recall_per_class`,
   `roc_auc_macro` (one-vs-rest, hata olursa NaN), `qwk` (sklearn `cohen_kappa_score(weights="quadratic")`), `mae` (sıralı
   etiket farkı), `confusion_matrix`. Ayrıca `results.csv`'yi okuyup deney bazında 3 tohum ortalama ± std tablosu üreten
   bir fonksiyon.
2. **`src/gradcam.py` (G2).** Grad-CAM ve Grad-CAM++ **kendimiz yazacağız** (hazır kütüphane yok). `model.gradcam_layer()`
   çıktısına ileri ve geri kanca (hook) takın. Örnek arayüz: `gradcam(model, x, target=None, method="gradcam") -> ısı haritası
   (H,W), [0,1]` ve bindirme (overlay) görseli. Ağırlıklar: `model.load_state_dict(torch.load(".../best.pt"))`. Görselleri
   TensorBoard'a (`add_image`) ve PNG olarak kaydedin.
3. **E2 ve E4 (G3).** E1'den sonra kazanan model için: `--modality HE` ve `--modality IHC` karşılaştır. Çözünürlük için önce
   `cache_images.py --size 128` ve `--size 384` ile önbellek üret, sonra `train.py --size ...`.
4. **E3 ve E5 (G4).** `weighted_ce` hazır. Eklenecekler: ağırlıklı örnekleme (`WeightedRandomSampler`), focal loss, sıralı
   kayıp. Sıralı kayıpta `num_outputs=3` ve BCE gerekir; `train.py`'nin `evaluate` fonksiyonu şu an 4 sınıflı softmax varsayıyor,
   sıralı çıktıyı 4 sınıf olasılığına çeviren küçük bir dönüşüm eklenmeli. `train.py`'yi değiştirirken mevcut komut satırı
   seçeneklerini bozmayın.
5. **E7 (G5).** Eğitim görüntülerine sınıfla ilişkilendirilmiş küçük bir işaretçi (örn. köşeye bir damga) ekleyen bir dönüşüm
   (`augment.py` içinde veya ayrı bir dosyada); doğrulamada işaretçiyi kaldırıp/rastgeleleştirip ΔF1'i ölç; Grad-CAM ısısının
   işaretçiye düşen oranını hesapla; önlemleri (augmentation, işaretçiyi rastgele yerleştirme vb.) dene.
6. **Rapor (G6).** Bulgular, Tartışma, Sonuç bölümleri. Deneylerin yorumunu kendi koşturduğun deneyler için yaz.

## 7. Çalışma kuralları

- `main`'e doğrudan yazılmaz. Dal adı: `kisi2/<konu>` (örn. `kisi2/metrikler`). İş bitince Pull Request aç, diğer kişi
  bakıp onaylayınca birleştirilir. Commit mesajları Türkçe ve açıklayıcı.
- `data/`, `bci/`, `runs/`, `*.pt`, `*.npz`, `*.zip` repoya girmez (`.gitignore`'da).
- Her koşu `results.csv`'ye bir satır ekler. Eğitim kayıtları ve `results.csv` ortak Drive klasöründe:
  `MyDrive/bci-her2-classification/`. Colab'da `/content` geçici disktir, kalıcı olması gereken her şey Drive'a yazılmalı.
- Colab adımları için repodaki `README.md`'ye bakın (veri indirme, önbellek, hızlı deneme, gerçek eğitim, TensorBoard).
- Kod değişikliklerinden önce Kişi 1'e haber verin, aynı dosyayı aynı anda düzenlemeyin (özellikle `train.py`).
- Emin olmadığınız sayıyı, sonucu ya da kaynağı uydurmayın. Ölçülmemiş bir şeyi "ölçüldü" diye yazmayın.
