# Veri Envanteri — VM06 Kargo Teslimat Gecikmesi Tahmini

## Kaynak ve lisans

| Bilgi | Değer |
|---|---|
| Veri seti | Brazilian E-Commerce Public Dataset by Olist |
| Kaynak URL | https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce |
| Lisans | CC BY-NC-SA 4.0 (atıf, ticari olmayan kullanım, aynı lisansla paylaşım) |
| Kapsam | Brezilya, Eylül 2016 – Ekim 2018, 9 ilişkili tablo |
| Kişisel veri | Kayıtlar Olist tarafından anonimleştirilmiştir; müşteri adı, adres veya iletişim bilgisi yoktur |
| Ham verinin paylaşımı | Teslim paketine ve depoya eklenmedi; `data/raw/` klasörüne Kaggle'dan indirilir (README) |

## Ham tablolar

| Tablo | Satır | Sütun |
|---|---:|---:|
| olist_orders_dataset | 99.441 | 8 |
| olist_order_items_dataset | 112.650 | 7 |
| olist_products_dataset | 32.951 | 9 |
| olist_customers_dataset | 99.441 | 5 |
| olist_sellers_dataset | 3.095 | 4 |
| olist_geolocation_dataset | 1.000.163 | 5 |
| olist_order_payments_dataset | 103.886 | 5 |
| olist_order_reviews_dataset | 99.224 | 7 |
| product_category_name_translation | 71 | 2 |

## Örnekleme birimi, hedef ve sınıflar

- **Örnekleme birimi:** sipariş (her satır bir sipariş).
- **Hedef:** `is_late` — siparişin teslim edildiği **gün**, tahmini teslim **gününden** sonraysa 1, değilse 0. Tahmini teslim tarihi yalnızca gün bilgisi taşıdığı için hedef gün bazında tanımlandı; zaman damgasıyla tanımlansaydı tahmini gün içinde teslim edilenler yanlışlıkla geç sayılırdı (geç oranı %8,11 yerine %6,77; `hedef_tanimlari.csv`).

| Sınıf | Ad | Sipariş | Oran |
|---|---|---:|---:|
| 0 | zamanında | 88.407 | %93,13 |
| 1 | geç | 6.518 | %6,87 |
| | **Toplam** | **94.925** | |

## Temizleme adımları (`veri_akisi.csv`)

| Adım | Kalan | Çıkarılan | Neden |
|---|---:|---:|---|
| Ham sipariş | 99.441 | – | |
| Teslim edilmiş ve teslim tarihi dolu | 96.470 | 2.971 | Teslim edilmeyen siparişin hedefi tanımsız |
| Ocak 2017 – Ağustos 2018 | 96.203 | 267 | 2016 çok seyrek; Eylül 2018 sonrası tamamlanmamış |
| Tutarsız tarihler (teslim veya tahmini tarih sipariş tarihinden önce) | 96.203 | 0 | Etiket denetimi: böyle kayıt bulunmadı |
| Tek satıcılı siparişler | 94.931 | 1.272 | Çok satıcılı siparişte tek bir mesafe hesaplanamaz |
| Ağırlığı 0 g olan ürün içerenler | 94.925 | 6 | Fiziksel olarak hatalı kayıt |

## Tekrarlı, bozuk ve eksik kayıtlar

| Kontrol | Sonuç | Kaynak |
|---|---|---|
| Tekrarlı sipariş (ham / temiz) | 0 / 0 | `tekrarli_kayitlar.csv` |
| Birden fazla siparişi olan müşteri | 2.674 | `tekrarli_kayitlar.csv` |
| Hem eğitimde hem testte görünen müşteri | 302 | Müşteri kimliği modele girmediği için sızıntı oluşturmaz |
| Tutarsız tarihli kayıt | 0 | `veri_akisi.csv` |
| Sıfır ağırlıklı ürün (hatalı kayıt) | 6 sipariş, çıkarıldı | `veri_akisi.csv` |
| Brezilya sınırları dışındaki koordinatlar | çıkarıldı | `01_veri_hazirlama.ipynb` |
| Eksik kategori | 1.341 sipariş (%1,41) → "bilinmiyor" | `eksik_degerler.csv` |
| Eksik fotoğraf sayısı | 1.330 sipariş (%1,40) → eğitim medyanı | `eksik_degerler.csv` |
| Eksik ağırlık / hacim | 16 sipariş (%0,02) → eğitim medyanı | `eksik_degerler.csv` |
| Aykırı değerler (IQR dışı) | %7,7–14,3; gerçek siparişler, silinmedi, log(1+x) | `aykiri_degerler.csv` |

## Eğitim / doğrulama / test ayrımı (kronolojik)

| Küme | Tarih aralığı (sipariş tarihi) | Sipariş | Geç | Geç oranı |
|---|---|---:|---:|---:|
| Eğitim | 05.01.2017 – 31.03.2018 | 63.333 | 5.098 | %8,05 |
| Doğrulama | 01.04.2018 – 31.05.2018 | 13.311 | 748 | %5,62 |
| Test | 01.06.2018 – 29.08.2018 | 18.281 | 672 | %3,68 |

Veri rastgele değil tarih sırasıyla bölündü; doldurma, ölçekleme ve kodlama yalnızca eğitim kümesinde öğrenildi (Pipeline). Hiperparametreler ve karar eşiği doğrulama kümesinde seçildi; test kümesi ana sonuç için bir kez kullanıldı.

## Model girdileri (20 özellik, sipariş anında bilinen)

| Grup | Özellikler |
|---|---|
| Zaman (4) | tahmini_sure_gun, ay, haftanin_gunu, saat |
| Coğrafya (5) | mesafe_km, ayni_eyalet, ayni_sehir, musteri_eyalet, satici_eyalet |
| Ürün (6) | urun_sayisi, toplam_agirlik_g, max_agirlik_g, toplam_hacim_cm3, kategori, foto_ort |
| Fiyat ve ödeme (5) | toplam_fiyat, toplam_kargo, kargo_orani, odeme_turu, taksit |

Modele **girmeyenler:** gerçek teslim tarihi (yalnızca hedef için), kargoya veriliş ve onay tarihleri, müşteri yorumları, kimlik sütunları. Ayrıntılı tanımlar: `outputs/tables/veri_sozlugu.csv`.
