from pathlib import Path
import pandas as pd

from src import ayarlar as A


# Ham verinin bulunduğu klasörü döndürür.
# Önce data/raw klasörüne bakıyoruz; CSV'ler orada yoksa Kaggle'dan indiriyoruz.
def veri_klasoru():
    if (A.HAM_VERI / "olist_orders_dataset.csv").exists():
        return A.HAM_VERI
    # kagglehub'ı sadece gerektiğinde içe aktarıyoruz; veri elle indirildiyse kurulu olması gerekmez
    import kagglehub
    return Path(kagglehub.dataset_download("olistbr/brazilian-ecommerce"))


# Verilen klasördeki bir CSV dosyasını adıyla okur.
# utf-8-sig: çeviri tablosunun başında görünmez bir BOM karakteri var; bu kodlama onu temizler
def oku(klasor, ad):
    return pd.read_csv(Path(klasor) / f"{ad}.csv", encoding="utf-8-sig")


# Sipariş tablosunu okur, tarihleri çevirir, filtreler ve hedef değişkeni oluşturur.
# akis: her adımda kaç sipariş kaldığını yazdığımız liste (raporda veri akışı tablosu olacak)
def siparisleri_hazirla(klasor, baslangic, bitis, akis):
    orders = oku(klasor, "olist_orders_dataset")
    akis.append(("Ham sipariş", len(orders)))

    # Tarih karşılaştırması yapabilmek için metin sütunlarını tarih tipine çeviriyoruz
    tarih_sutunlari = ["order_purchase_timestamp", "order_approved_at",
                       "order_delivered_carrier_date", "order_delivered_customer_date",
                       "order_estimated_delivery_date"]
    for s in tarih_sutunlari:
        orders[s] = pd.to_datetime(orders[s])

    # Sadece teslim edilmiş ve teslim tarihi dolu siparişler hedef üretmeye uygundur
    orders = orders[(orders["order_status"] == "delivered") &
                    (orders["order_delivered_customer_date"].notna())].copy()
    akis.append(("Teslim edilmiş ve teslim tarihi dolu", len(orders)))

    # Karşılaştırma için eski (zaman damgası) tanımı da hesaplıyoruz; raporda iki oran verilecek
    orders["is_late_zaman_damgasi"] = (orders["order_delivered_customer_date"] >
                                       orders["order_estimated_delivery_date"]).astype(int)

    # Asıl hedef: teslim günü tahmini günden sonraysa geç (aynı gün içinde teslim zamanında sayılır)
    teslim_gunu = orders["order_delivered_customer_date"].dt.normalize()
    orders["is_late"] = (teslim_gunu > orders["order_estimated_delivery_date"]).astype(int)

    # Seyrek 2016 dönemini ve teslimatı tamamlanmamış son ayları dışarıda bırakıyoruz
    orders = orders[(orders["order_purchase_timestamp"] >= baslangic) &
                    (orders["order_purchase_timestamp"] < bitis)]
    akis.append(("Ocak 2017 – Ağustos 2018", len(orders)))

    # Mantıksız kayıtlar: teslim veya tahmini tarih, sipariş tarihinden önce olamaz
    tutarli = ((orders["order_delivered_customer_date"] >= orders["order_purchase_timestamp"]) &
               (orders["order_estimated_delivery_date"] >= orders["order_purchase_timestamp"].dt.normalize()))
    orders = orders[tutarli]
    akis.append(("Tutarsız tarihler çıkarıldı", len(orders)))

    return orders
