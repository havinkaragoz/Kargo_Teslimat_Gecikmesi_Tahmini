# Kargo gecikmesi tahmini — komut satırından çıkarım (inference)
#
# Kayıtlı en iyi modeli (models/en_iyi_model.joblib) yükler ve siparişler için
# "geç gelme olasılığı" ile "geç / zamanında" kararını verir. Karar eşiği doğrulama
# kümesinde seçilmiştir; burada hiçbir eğitim veya seçim yapılmaz.
#
# Kullanım (proje klasöründe, önce 01 ve 03 numaralı not defterleri çalıştırılmış olmalı):
#   python tahmin.py --ornek 5                        test kümesinden rastgele 5 sipariş (seed 42)
#   python tahmin.py --siparis <order_id>             tek bir siparişin tahmini
#   python tahmin.py --csv ornek_siparisler.csv       yeni siparişler (20 özellik sütunu)
#   python tahmin.py --csv ornek_siparisler.csv --cikti tahminler.csv

import argparse
import sys

import joblib
import pandas as pd

from src import ayarlar as A


def yukle():
    paket = joblib.load(A.MODELLER / "en_iyi_model.joblib")
    return paket["pipe"], paket["esik"], paket["ad"]


def tahmin_et(pipe, esik, X):
    eksik = [s for s in A.OZELLIKLER if s not in X.columns]
    if eksik:
        sys.exit(f"Eksik özellik sütunları: {', '.join(eksik)}")
    olasilik = pipe.predict_proba(X[A.OZELLIKLER])[:, 1]
    return pd.DataFrame({"gec_olasiligi": olasilik.round(3),
                         "tahmin": ["GEÇ" if p >= esik else "zamanında" for p in olasilik]},
                        index=X.index)


def test_kumesi():
    df = pd.read_parquet(A.TEMIZ_TABLO)
    return df[df["order_purchase_timestamp"] >= A.TEST_BASLANGIC]


def main():
    ap = argparse.ArgumentParser(description="Kargo gecikmesi tahmini (kayıtlı modelle çıkarım)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--ornek", type=int, help="test kümesinden rastgele N sipariş")
    g.add_argument("--siparis", help="tek bir order_id")
    g.add_argument("--csv", help="20 özellik sütunu içeren CSV dosyası")
    ap.add_argument("--cikti", help="sonuçların yazılacağı CSV dosyası (isteğe bağlı)")
    args = ap.parse_args()

    pipe, esik, ad = yukle()
    print(f"Model: {ad} · karar eşiği: {esik:.3f} (doğrulamada seçildi)\n")

    if args.csv:
        X = pd.read_csv(args.csv)
        sonuc = pd.concat([X, tahmin_et(pipe, esik, X)], axis=1)
        goster = ["satici_eyalet", "musteri_eyalet", "mesafe_km", "tahmini_sure_gun",
                  "gec_olasiligi", "tahmin"]
    else:
        test = test_kumesi()
        if args.siparis:
            X = test[test["order_id"] == args.siparis]
            if X.empty:
                sys.exit("Bu order_id test kümesinde bulunamadı.")
        else:
            X = test.sample(args.ornek, random_state=A.RANDOM_STATE)
        sonuc = pd.concat([X, tahmin_et(pipe, esik, X)], axis=1)
        sonuc["gercek"] = sonuc[A.HEDEF].map({1: "GEÇ", 0: "zamanında"})
        goster = ["order_id", "satici_eyalet", "musteri_eyalet", "mesafe_km", "tahmini_sure_gun",
                  "gec_olasiligi", "tahmin", "gercek"]

    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(sonuc[goster].round({"mesafe_km": 0}).to_string(index=False))
    if args.cikti:
        sonuc.to_csv(args.cikti, index=False)
        print(f"\nSonuçlar {args.cikti} dosyasına yazıldı.")


if __name__ == "__main__":
    main()
