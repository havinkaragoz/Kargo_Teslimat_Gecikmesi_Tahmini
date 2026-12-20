import numpy as np
import pandas as pd


# İki koordinat arasındaki yeryüzü mesafesini kilometre cinsinden hesaplar (Haversine formülü)
def haversine_km(lat1, lon1, lat2, lon2):
    # Dünya'nın ortalama yarıçapı (km)
    R = 6371.0
    # Trigonometrik fonksiyonlar radyan istediği için dereceleri radyana çeviriyoruz
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


# Posta kodu ve eyalet bazında ortalama koordinat tabloları hazırlar
def koordinat_tablolari(geo):
    # Brezilya sınırları dışına düşen hatalı koordinatları atıyoruz
    geo = geo[(geo["geolocation_lat"].between(-35, 6)) &
              (geo["geolocation_lng"].between(-75, -34))]
    # Aynı posta kodu birçok kez geçtiği için ortalama koordinatı alıyoruz
    zip_koord = geo.groupby("geolocation_zip_code_prefix")[["geolocation_lat", "geolocation_lng"]].mean()
    # Koordinatı olmayan posta kodları için eyaletin ortalama koordinatını yedek olarak kullanacağız
    eyalet_koord = geo.groupby("geolocation_state")[["geolocation_lat", "geolocation_lng"]].mean()
    return zip_koord, eyalet_koord


# Bir tabloya posta kodundan (yoksa eyaletten) enlem-boylam ekler
def koordinat_ekle(df, zip_sutunu, eyalet_sutunu, onek, zip_koord, eyalet_koord):
    df = df.merge(zip_koord, left_on=zip_sutunu, right_index=True, how="left")
    # Posta kodunun koordinatı yoksa eyaletin ortalama koordinatını kullanıyoruz
    df["geolocation_lat"] = df["geolocation_lat"].fillna(df[eyalet_sutunu].map(eyalet_koord["geolocation_lat"]))
    df["geolocation_lng"] = df["geolocation_lng"].fillna(df[eyalet_sutunu].map(eyalet_koord["geolocation_lng"]))
    return df.rename(columns={"geolocation_lat": f"{onek}_lat", "geolocation_lng": f"{onek}_lng"})


# Sipariş kalemlerini ürün bilgileriyle birleştirip sipariş düzeyine toplar
def kalemleri_topla(items, products, ceviri):
    # Kategori adlarını İngilizceye çeviriyoruz; raporda okunabilir olsun
    products = products.merge(ceviri, on="product_category_name", how="left")
    # Çeviri tablosunda karşılığı olmayan birkaç kategori var; onlara Portekizce adını veriyoruz
    products["product_category_name_english"] = products["product_category_name_english"].fillna(
        products["product_category_name"])
    it = items.merge(products, on="product_id", how="left")

    # Ürün hacmini üç boyutun çarpımıyla hesaplıyoruz
    it["hacim_cm3"] = it["product_length_cm"] * it["product_height_cm"] * it["product_width_cm"]

    # min_count=1: tüm değerler eksikse toplam 0 değil NaN kalsın, sonra Pipeline'da medyanla doldurulsun
    toplam = lambda s: s.sum(min_count=1)
    agg = it.groupby("order_id").agg(
        urun_sayisi=("order_item_id", "count"),
        toplam_fiyat=("price", "sum"),
        toplam_kargo=("freight_value", "sum"),
        toplam_agirlik_g=("product_weight_g", toplam),
        max_agirlik_g=("product_weight_g", "max"),
        min_agirlik_g=("product_weight_g", "min"),
        toplam_hacim_cm3=("hacim_cm3", toplam),
        foto_ort=("product_photos_qty", "mean"),
        seller_id=("seller_id", "first"),
    )

    # Çok ürünlü siparişlerde kategori olarak en pahalı ürünün kategorisini alıyoruz
    en_pahali = it.loc[it.groupby("order_id")["price"].idxmax(),
                       ["order_id", "product_category_name_english"]]
    en_pahali = en_pahali.set_index("order_id").rename(
        columns={"product_category_name_english": "kategori"})
    return agg.join(en_pahali)


# Ödemeleri sipariş düzeyine indirir: ana ödeme türü ve en fazla taksit
def odemeleri_topla(payments):
    # En yüksek tutarlı ödemenin türünü siparişin ödeme türü sayıyoruz
    ana = payments.loc[payments.groupby("order_id")["payment_value"].idxmax(),
                       ["order_id", "payment_type"]].set_index("order_id")
    taksit = payments.groupby("order_id")["payment_installments"].max()
    return ana.rename(columns={"payment_type": "odeme_turu"}).join(taksit.rename("taksit"))


# Müşteri eyaletini bölge adına çevirir (sadece bölge bazında raporlama için; modele girmez)
def bolge_ekle(df, bolgeler):
    eyalet_bolge = {e: b for b, liste in bolgeler.items() for e in liste}
    df["bolge"] = df["musteri_eyalet"].map(eyalet_bolge)
    return df
