from pathlib import Path

# Projenin kök klasörü; dosya yollarını not defteri nereden çalışırsa çalışsın doğru kurmak için
KOK = Path(__file__).resolve().parents[1]

# Sık kullanılan klasörler
HAM_VERI = KOK / "data" / "raw"
ISLENMIS_VERI = KOK / "data" / "processed"
TABLOLAR = KOK / "outputs" / "tables"
GRAFIKLER = KOK / "outputs" / "figures"
MODELLER = KOK / "models"

# Temiz sipariş tablosunun yolu
TEMIZ_TABLO = ISLENMIS_VERI / "siparisler_temiz.parquet"

# Tüm rastgele işlemler aynı sonucu versin diye sabit bir tohum kullanıyoruz
RANDOM_STATE = 42

# Kullanılacak dönem: 2016 çok seyrek, Eylül 2018 sonrası teslim edilmemiş siparişler içeriyor
BASLANGIC = "2017-01-01"
BITIS = "2018-09-01"  # bu tarih dahil değil

# Kronolojik bölme sınırları (sipariş tarihine göre)
DOGRULAMA_BASLANGIC = "2018-04-01"
TEST_BASLANGIC = "2018-06-01"

# Log dönüşümü uygulanacak çarpık sayısal sütunlar
LOG_SAYISAL = ["toplam_fiyat", "toplam_kargo", "toplam_agirlik_g",
               "max_agirlik_g", "toplam_hacim_cm3", "mesafe_km"]

# Log uygulanmadan sadece ölçeklenecek sayısal sütunlar
DUZ_SAYISAL = ["tahmini_sure_gun", "saat", "urun_sayisi", "foto_ort",
               "taksit", "kargo_orani", "ayni_eyalet", "ayni_sehir"]

# One-hot kodlanacak kategorik sütunlar
KATEGORIK = ["musteri_eyalet", "satici_eyalet", "kategori",
             "odeme_turu", "ay", "haftanin_gunu"]

# Modelin göreceği bütün özellikler (bölge, kimlikler ve teslimat sonrası sütunlar bilerek yok)
OZELLIKLER = LOG_SAYISAL + DUZ_SAYISAL + KATEGORIK

# Hedef değişkenin adı
HEDEF = "is_late"

# Brezilya eyaletlerinin bağlı olduğu bölgeler (bölge bazında performans raporu için)
BOLGELER = {
    "Norte": ["AC", "AP", "AM", "PA", "RO", "RR", "TO"],
    "Nordeste": ["AL", "BA", "CE", "MA", "PB", "PE", "PI", "RN", "SE"],
    "Centro-Oeste": ["DF", "GO", "MT", "MS"],
    "Sudeste": ["ES", "MG", "RJ", "SP"],
    "Sul": ["PR", "RS", "SC"],
}

# Özellik grupları (ablasyon deneyi ve raporda gruplu anlatım için)
GRUPLAR = {
    "Zaman": ["tahmini_sure_gun", "ay", "haftanin_gunu", "saat"],
    "Coğrafya": ["mesafe_km", "ayni_eyalet", "ayni_sehir", "musteri_eyalet", "satici_eyalet"],
    "Ürün": ["urun_sayisi", "toplam_agirlik_g", "max_agirlik_g", "toplam_hacim_cm3", "kategori", "foto_ort"],
    "Fiyat ve ödeme": ["toplam_fiyat", "toplam_kargo", "kargo_orani", "odeme_turu", "taksit"],
}
