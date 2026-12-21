# VM06 — Kargo Teslimat Gecikmesi Tahmini

**Ders:** YVM301 Veri Madenciliği (2026–2027 Güz)
**Öğrenci:** Havin Karagöz — 240291019 — karagozhavin21@gmail.com

Bir Olist siparişinin geç teslim edilip edilmeyeceğini, **sipariş verildiği anda** bilinen bilgilerle (mesafe, eyaletler, ürün, kargo ücreti, tahmini teslim süresi, ödeme) tahmin eden dengesiz bir ikili sınıflandırma çalışması. Ana modeller klasik makine öğrenmesi modelleridir (LogisticRegression, RandomForest, HistGradientBoosting); derin öğrenme yalnızca karşılaştırma için bir ek deneyde kullanılır. Veri tarihe göre bölünür, bütün ön işleme sızıntısız bir scikit-learn Pipeline'ı içinde yapılır.

## Veri seti

- **Ad:** Brazilian E-Commerce Public Dataset by Olist
- **Bağlantı:** https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
- **Lisans:** CC BY-NC-SA 4.0 (atıf, ticari olmayan kullanım, aynı lisansla paylaşım)
- Ham veri bu klasöre ve teslim zip'ine **dahil değildir**.

**İndirme (iki yoldan biri):**
1. Kaggle sayfasından zip'i indirip içindeki 9 CSV dosyasını `data/raw/` klasörüne koyun.
2. Ya da hiçbir şey yapmayın: `data/raw/` boşsa 01 numaralı not defteri veriyi `kagglehub` ile kendisi indirir:
   ```python
   import kagglehub
   kagglehub.dataset_download("olistbr/brazilian-ecommerce")
   ```

## Kurulum

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

TensorFlow yalnızca `04_ek_deneyler` için, imbalanced-learn yalnızca `07_smotenc` için gereklidir; 01–03 onlarsız çalışır. Disk alanı azsa `requirements.txt` dosyasındaki `tensorflow` satırını kaldırabilirsiniz.

## Çalıştırma sırası

Not defterleri `notebooks/` klasöründen, sırayla çalıştırılır:

| Sıra | Not defteri | Ne yapar | Ana çıktılar |
|---|---|---|---|
| 1 | `01_veri_hazirlama.ipynb` | Okuma, filtreleme, hedef, birleştirme, özellikler, veri sözlüğü | `data/processed/siparisler_temiz.parquet`, `veri_akisi.csv`, `veri_sozlugu.csv` |
| 2 | `02_eda.ipynb` | 7 grafik ve ki-kare testi (eğitim kümesinde) | `outputs/figures/01–07*.png` |
| 3 | `03_modelleme.ipynb` | Baseline'lar, 3 model, doğrulamada seçim, tek test, özellik önemi, bölge analizi, hata analizi | `model_karsilastirma.csv`, `models/en_iyi_model.joblib`, `08–10*.png` |
| 4 | `04_ek_deneyler.ipynb` | Rastgele vs kronolojik bölme, ablasyon, 1D CNN + MLP, soft voting, bootstrap | `ek_*.csv`, `11–12*.png` |
| 5 | `05_iyilestirme_denemesi.ipynb` | **Test sonrası** deneme: `ay`'sız model, satıcı geçmişi ve platform yoğunluğu özellikleri (seçim doğrulamada; ana sonuç değildir) | `iyilestirme_denemesi.csv`, `13*.png` |
| 6 | `06_kayan_pencere_ve_bolge_guven.ipynb` | Ana modelin altı ardışık dönemde istikrarı (kayan pencere) ve bölge sonuçlarına bootstrap güven aralıkları | `kayan_pencere*.csv`, `bolge_guven_araliklari.csv`, `14–15*.png` |
| 7 | `07_smotenc.ipynb` | **Test sonrası** ek deney: SMOTENC ile yapay örnekleme (yalnızca eğitimde), `class_weight` ile karşılaştırma | `smotenc_*.csv`, `16*.png` |

**Arayüz (isteğe bağlı, sunum için):** 01 ve 03 çalıştırıldıktan sonra proje klasöründe:
```bash
streamlit run app.py
```

## Tahmin (çıkarım) komutu

01 ve 03 çalıştırıldıktan sonra kayıtlı model (`models/en_iyi_model.joblib`) komut satırından kullanılabilir. Eşik doğrulamada seçilmiştir; bu komut hiçbir eğitim veya seçim yapmaz.

```bash
python tahmin.py --ornek 5                          # test kümesinden rastgele 5 sipariş (seed 42), gerçek sonuçla birlikte
python tahmin.py --siparis 324687cda932c3d68b91cb0fb2ea653e   # tek bir sipariş
python tahmin.py --csv ornek_siparisler.csv         # yeni siparişler: 20 özellik sütunlu CSV
python tahmin.py --csv ornek_siparisler.csv --cikti tahminler.csv
```

Örnek çıktı (`--ornek 5`):

```
Model: LogisticRegression · karar eşiği: 0.553 (doğrulamada seçildi)

                        order_id satici_eyalet musteri_eyalet  mesafe_km  tahmini_sure_gun  gec_olasiligi    tahmin    gercek
7638719ed77aa57687d32db4173ace35            SP             PR      365.0                22          0.266 zamanında zamanında
bd6c3e07e22039cf9560d3369ea396ee            SP             SP       96.0                 4          0.291 zamanında zamanında
b4767da9668302c3be3309b51f5600db            BA             SP     1185.0                31          0.201 zamanında zamanında
40b2dd4813a685a119ff6fd2d213ca88            SP             RJ      602.0                17          0.679       GEÇ zamanında
abe67a843827a36b5f5c1b9e141b5531            SP             PE     2153.0                23          0.571       GEÇ zamanında
```

`ornek_siparisler.csv`, yeni bir sipariş dosyasının biçimini gösteren 3 satırlık bir örnektir (sütunlar ve anlamları `outputs/tables/veri_sozlugu.csv` dosyasında).

Veri kaynağı, lisans, sınıflar, sayılar, bölme ve tekrarlı/bozuk kayıtların özeti: `VERI_ENVANTERI.md`.

## Tekrar üretilebilirlik

- Bütün rastgele işlemlerde `random_state=42` (TensorFlow için `tf.keras.utils.set_random_seed(42)`). CNN/MLP sonuçları farklı donanımlarda (özellikle GPU'da) küçük farklarla değişebilir.
- Geliştirme ortamı: Python 3.13, Linux. Kullanılan sürümler: pandas 3.0.5, numpy 2.5.3, scikit-learn 1.9.1, scipy 1.18.1, matplotlib 3.11.2, seaborn 0.13.2, pyarrow 26.0.1, joblib 1.6.0, tensorflow-cpu 2.22.0, imbalanced-learn 0.14.2, streamlit 1.68.0.
- Dönem ve bölme sınırları, özellik listeleri ve bölgeler tek bir yerde tanımlıdır: `src/ayarlar.py`.

## Sızıntı önlemleri (özet)

- Teslimat sonrası bilgiler (gerçek teslim tarihi, kargoya veriliş tarihi, onay tarihi, yorumlar) ve kimlik sütunları modele girmez.
- Veri sipariş tarihine göre bölünür: eğitim Ocak 2017 – Mart 2018, doğrulama Nisan – Mayıs 2018, test Haziran – Ağustos 2018.
- Doldurma, log dönüşümü, ölçekleme ve one-hot kodlama Pipeline içinde, yalnızca eğitim verisine fit edilir.
- Hiperparametre, karar eşiği ve model seçimi doğrulama kümesinde yapılır; test kümesine bir kez bakılır.

## Klasör yapısı

```
Kargo_Teslimat_Gecikmesi_Tahmini/
├── data/
│   ├── raw/                 ← indirilen CSV'ler (zip'e konmaz)
│   └── processed/           ← temiz sipariş tablosu (zip'e konmaz)
├── notebooks/               ← 01–07 not defterleri
├── src/
│   ├── ayarlar.py           ← sabitler, sütun listeleri, tarih sınırları
│   ├── veri.py              ← okuma, filtreleme, hedef
│   ├── ozellikler.py        ← birleştirme, özellikler, Haversine, bölge
│   ├── model.py             ← bölme, ön işleme, modeller, eşik, seçim
│   ├── gecmis.py            ← satıcı geçmişi ve yoğunluk özellikleri (05 için)
│   └── degerlendir.py       ← metrikler, bölge analizi, bootstrap
├── models/                  ← seçilen en iyi Pipeline ve eşik
├── outputs/
│   ├── figures/             ← grafikler
│   └── tables/              ← tablolar (CSV)
├── app.py                   ← Streamlit demo arayüzü
├── tahmin.py                ← komut satırından tahmin (çıkarım)
├── ornek_siparisler.csv     ← tahmin.py için örnek girdi
├── VERI_ENVANTERI.md        ← veri envanteri
├── requirements.txt
└── README.md
```
