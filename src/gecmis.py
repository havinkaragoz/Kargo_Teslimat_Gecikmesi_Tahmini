"""Sipariş anında bilinen 'geçmiş' özellikleri (05 numaralı iyileştirme denemesi için).

En önemli kural: Bir siparişin özelliği, yalnızca o siparişin VERİLDİĞİ ANDA bilinen
bilgilerle hesaplanır. Örneğin geçmiş bir siparişin geç kalıp kalmadığı, ancak o sipariş
teslim edildiğinde öğrenilir. Bu yüzden satıcının gecikme oranına sadece, şimdiki siparişten
ÖNCE TESLİM EDİLMİŞ siparişler girer.
"""
import numpy as np
import pandas as pd


# Her sorgu anı için, aynı satıcının o andan KESİNLİKLE ÖNCE gerçekleşmiş olaylarının
# sayısını ve değer toplamını döndürür (eşit zamanlı olay sayılmaz).
def _onceki_olaylar(sorgu_satici, sorgu_zaman, olay_satici, olay_zaman, olay_deger):
    sorgu = pd.DataFrame({"satici": sorgu_satici, "t": sorgu_zaman, "tur": 0,
                          "n": 0.0, "deger": 0.0, "sira": np.arange(len(sorgu_satici))})
    olay = pd.DataFrame({"satici": olay_satici, "t": olay_zaman, "tur": 1,
                         "n": 1.0, "deger": olay_deger, "sira": -1})
    # Aynı anda gelen olay ve sorguda sorgu önce sıralanır; böylece eşit zamanlı olay "önceden bilinen" sayılmaz
    hepsi = pd.concat([sorgu, olay], ignore_index=True).sort_values(["satici", "t", "tur"], kind="mergesort")
    # Satıcı bazında birikimli toplam: bir sorgu satırına kadar gelen olaylar tam olarak "önceki" olaylardır
    hepsi["n_birikimli"] = hepsi.groupby("satici")["n"].cumsum()
    hepsi["deger_birikimli"] = hepsi.groupby("satici")["deger"].cumsum()
    s = hepsi[hepsi["tur"] == 0].sort_values("sira")
    return s["n_birikimli"].to_numpy(), s["deger_birikimli"].to_numpy()


# Temiz sipariş tablosuna satıcı geçmişi ve platform yoğunluğu özelliklerini ekler.
# ham_orders: ham sipariş tablosu (kargoya veriliş tarihi ve tüm siparişlerin zamanı için)
# onsel_oran: geçmişi az olan satıcılar için kullanılacak genel gecikme oranı (SADECE eğitimden hesaplanır)
def gecmis_ozellikleri_ekle(df, ham_orders, onsel_oran, onsel_agirlik=10):
    df = df.copy()
    zaman = df["order_purchase_timestamp"]

    # 1) Satıcının geçmiş gecikme oranı: sadece şu andan önce TESLİM EDİLMİŞ siparişler
    n_teslim, n_gec = _onceki_olaylar(df["seller_id"], zaman, df["seller_id"],
                                      df["order_delivered_customer_date"], df["is_late"].astype(float))
    df["satici_gecmis_teslim"] = n_teslim
    # Az geçmişi olan satıcının oranı oynak olur; genel orana doğru çekiyoruz (Bayesçi yumuşatma)
    df["satici_gecmis_gecikme"] = (n_gec + onsel_oran * onsel_agirlik) / (n_teslim + onsel_agirlik)

    # 2) Satıcının geçmiş hazırlık süresi: siparişten kargoya verilişe kadar geçen gün.
    # Bu bilgi kargoya veriliş anında öğrenilir; sadece şu andan önce kargoya verilmiş siparişler girer
    kargo = df[["order_id", "seller_id", "order_purchase_timestamp"]].merge(
        ham_orders[["order_id", "order_delivered_carrier_date"]], on="order_id", how="left")
    kargo["order_delivered_carrier_date"] = pd.to_datetime(kargo["order_delivered_carrier_date"])
    kargo = kargo.dropna(subset=["order_delivered_carrier_date"])
    # Hatalı (negatif) ve aşırı uç süreleri 0–60 gün arasına sınırlıyoruz
    hazirlik = ((kargo["order_delivered_carrier_date"] - kargo["order_purchase_timestamp"])
                .dt.total_seconds() / 86400).clip(0, 60)
    n_kargo, toplam_gun = _onceki_olaylar(df["seller_id"], zaman, kargo["seller_id"],
                                          kargo["order_delivered_carrier_date"], hazirlik)
    # Geçmişi olmayan satıcıda NaN kalır; Pipeline eğitim medyanıyla doldurur
    df["satici_gecmis_hazirlik_gun"] = np.where(n_kargo > 0, toplam_gun / np.maximum(n_kargo, 1), np.nan)

    # 3) Platform yoğunluğu: son 7 günde platformda verilen sipariş sayısı (tüm durumlar dahil)
    tum_zamanlar = np.sort(pd.to_datetime(ham_orders["order_purchase_timestamp"]).to_numpy())
    simdi = zaman.to_numpy()
    df["yogunluk_7g"] = (np.searchsorted(tum_zamanlar, simdi, side="left")
                         - np.searchsorted(tum_zamanlar, simdi - np.timedelta64(7, "D"), side="left"))
    return df
