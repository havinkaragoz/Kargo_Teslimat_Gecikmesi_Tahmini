# Kargo gecikmesi tahmini — demo arayüzü
# Çalıştırma: proje klasöründe "streamlit run app.py" (önce 01 ve 03 numaralı not defterleri çalıştırılmış olmalı)
# Not: Arayüz sadece sunum içindir; test kümesi 03'te zaten bir kez değerlendirildi, burada hiçbir karar verilmez.

import joblib
import pandas as pd
import streamlit as st

from src import ayarlar as A


# Modeli ve test siparişlerini bir kez yükleyip önbellekte tutuyoruz; her tıklamada yeniden yüklenmesin
@st.cache_resource
def yukle():
    paket = joblib.load(A.MODELLER / "en_iyi_model.joblib")
    df = pd.read_parquet(A.TEMIZ_TABLO)
    test = df[df["order_purchase_timestamp"] >= A.TEST_BASLANGIC].reset_index(drop=True)
    # Her test siparişinin modelin verdiği olasılığını önceden hesaplıyoruz (filtreleme için)
    test["olasilik"] = paket["pipe"].predict_proba(test[A.OZELLIKLER])[:, 1]
    return paket, test


paket, test = yukle()
esik = paket["esik"]

st.set_page_config(page_title="Kargo Gecikmesi Tahmini", layout="wide")
st.title("Kargo Gecikmesi Tahmini — VM06")
st.caption(f"Model: {paket['ad']} · Karar eşiği (doğrulamada seçildi): {esik:.3f} · "
           f"Test kümesi: Haziran–Ağustos 2018, {len(test):,} sipariş")

# Kenar çubuğu: hangi tür siparişlerin listeleneceğini seçiyoruz
st.sidebar.header("Sipariş seç")
tahmin = (test["olasilik"] >= esik).astype(int)
durumlar = {
    "Hepsi": pd.Series(True, index=test.index),
    "Doğru yakalanan gecikmeler": (test[A.HEDEF] == 1) & (tahmin == 1),
    "Kaçırılan gecikmeler": (test[A.HEDEF] == 1) & (tahmin == 0),
    "Yanlış alarmlar": (test[A.HEDEF] == 0) & (tahmin == 1),
    "Doğru 'zamanında'": (test[A.HEDEF] == 0) & (tahmin == 0),
}
secim = st.sidebar.radio("Sipariş türü", list(durumlar))
aday = test[durumlar[secim]]
st.sidebar.write(f"{len(aday):,} sipariş")
sira = st.sidebar.number_input("Listede sıra", 0, max(len(aday) - 1, 0), 0)
siparis = aday.iloc[[sira]].copy()

# Kullanıcı birkaç alanı değiştirip olasılığın nasıl değiştiğini görebilsin
st.sidebar.header("Ne olurdu?")
mevcut_sure = int(siparis["tahmini_sure_gun"].iloc[0])
# Üst sınırı veriden alıyoruz; sabit bir sınır, daha uzun süreli siparişlerde hata verir
yeni_sure = st.sidebar.slider("Tahmini teslim süresi (gün)", 1, int(test["tahmini_sure_gun"].max()), mevcut_sure)
eyaletler = sorted(test["satici_eyalet"].dropna().unique())
mevcut_eyalet = siparis["satici_eyalet"].iloc[0]
yeni_eyalet = st.sidebar.selectbox("Satıcı eyaleti", eyaletler, index=eyaletler.index(mevcut_eyalet))

degisen = siparis[A.OZELLIKLER].copy()
degisen["tahmini_sure_gun"] = yeni_sure
degisen["satici_eyalet"] = yeni_eyalet
# Eyalet değişince "aynı eyalet" bilgisi de değişir; tutarlı kalsın diye yeniden hesaplıyoruz.
# (Mesafe posta kodundan hesaplandığı için değiştirilmiyor; sadece eyalet etkisi gösteriliyor.)
degisen["ayni_eyalet"] = int(degisen["musteri_eyalet"].iloc[0] == yeni_eyalet)

# Olasılıkları hesaplayıp doğrulamada seçilmiş eşikle karara çeviriyoruz
p_asil = float(siparis["olasilik"].iloc[0])
p_yeni = float(paket["pipe"].predict_proba(degisen)[0, 1])
gercek = "GEÇ" if siparis[A.HEDEF].iloc[0] == 1 else "ZAMANINDA"

sol, orta, sag = st.columns(3)
sol.metric("Gecikme olasılığı", f"%{100 * p_asil:.1f}")
orta.metric("Model kararı", "GEÇ" if p_asil >= esik else "ZAMANINDA")
sag.metric("Gerçek sonuç", gercek)

# Kullanıcı bir alanı değiştirdiyse yeni olasılığı gösteriyoruz
if yeni_sure != mevcut_sure or yeni_eyalet != mevcut_eyalet:
    st.info(f"Değiştirilmiş siparişte gecikme olasılığı: %{100 * p_yeni:.1f} "
            f"({'GEÇ' if p_yeni >= esik else 'ZAMANINDA'}); fark: {100 * (p_yeni - p_asil):+.1f} puan")

st.subheader("Sipariş bilgileri")
gosterim = siparis[["order_id", "order_purchase_timestamp", "order_estimated_delivery_date",
                    "bolge"] + A.OZELLIKLER].T
gosterim.columns = ["Değer"]
st.dataframe(gosterim.astype(str), width="stretch")
