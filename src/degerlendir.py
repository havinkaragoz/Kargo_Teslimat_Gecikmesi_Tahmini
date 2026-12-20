import numpy as np
import pandas as pd
from sklearn.metrics import (f1_score, balanced_accuracy_score, precision_score, recall_score,
                             accuracy_score, average_precision_score, roc_auc_score)


# Bir modelin olasılıkları ve eşiğiyle tüm metrikleri hesaplar.
# olasilik_var=False: kural baseline'ı gibi doğrudan 0/1 üreten yöntemler için
def metrikler(y, olasilik, esik, olasilik_var=True):
    olasilik = np.asarray(olasilik)
    tahmin = (olasilik >= esik).astype(int)
    sonuc = {
        "F1": f1_score(y, tahmin, zero_division=0),
        "Balanced Accuracy": balanced_accuracy_score(y, tahmin),
        "Precision": precision_score(y, tahmin, zero_division=0),
        "Recall": recall_score(y, tahmin, zero_division=0),
        # Accuracy ana metrik değil; sadece neden yanıltıcı olduğunu göstermek için tabloda
        "Accuracy": accuracy_score(y, tahmin),
        # Eşikten bağımsız metrikler 0/1 tahminde anlamsız olduğu için boş bırakılır
        "PR-AUC": average_precision_score(y, olasilik) if olasilik_var else np.nan,
        # Rastgele bir modelin PR-AUC değeri, pozitif sınıfın oranına eşittir
        "PR-AUC (rastgele)": float(np.mean(y)),
        "ROC-AUC": roc_auc_score(y, olasilik) if olasilik_var else np.nan,
    }
    return sonuc


# Kural tabanlı baseline: satıcı ve müşteri farklı eyaletteyse "geç" der
def kural_baseline(X):
    return (X["musteri_eyalet"] != X["satici_eyalet"]).astype(int).to_numpy()


# Bölge bazında sipariş sayısı, gecikme oranı, F1, Recall ve Precision (etik risk analizi için)
def bolge_bazinda(bolge, y, tahmin):
    bolge, y, tahmin = np.asarray(bolge), np.asarray(y), np.asarray(tahmin)
    sonuc = []
    for b in sorted(pd.unique(bolge)):
        m = bolge == b
        sonuc.append({
            "Bölge": b,
            "Sipariş": int(m.sum()),
            "Gecikme oranı": float(y[m].mean()),
            "F1": f1_score(y[m], tahmin[m], zero_division=0),
            "Recall": recall_score(y[m], tahmin[m], zero_division=0),
            "Precision": precision_score(y[m], tahmin[m], zero_division=0),
            # Modelin "geç" dediği siparişlerin oranı: uzak bölgeler sistematik olarak mı işaretleniyor?
            "Geç denme oranı": float(tahmin[m].mean()),
        })
    return pd.DataFrame(sonuc)


# Test F1'i için bootstrap ile %95 güven aralığı (modeller arası farkın tesadüf olmadığını göstermek için)
def bootstrap_f1(y, tahmin, n=1000, random_state=42):
    rng = np.random.default_rng(random_state)
    y, tahmin = np.asarray(y), np.asarray(tahmin)
    degerler = []
    for _ in range(n):
        # Aynı büyüklükte, yerine koyarak yeni bir örneklem çekiyoruz
        i = rng.integers(0, len(y), len(y))
        degerler.append(f1_score(y[i], tahmin[i], zero_division=0))
    return np.percentile(degerler, [2.5, 97.5])


# İki modelin test F1 farkı için eşleştirilmiş bootstrap: aynı örneklemde ikisini birlikte ölçeriz
def bootstrap_fark(y, tahmin1, tahmin2, n=1000, random_state=42):
    rng = np.random.default_rng(random_state)
    y, t1, t2 = np.asarray(y), np.asarray(tahmin1), np.asarray(tahmin2)
    farklar = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        farklar.append(f1_score(y[i], t1[i], zero_division=0) - f1_score(y[i], t2[i], zero_division=0))
    return np.percentile(farklar, [2.5, 97.5])
