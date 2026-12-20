import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import FunctionTransformer, StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import ParameterGrid
from sklearn.metrics import precision_recall_curve, f1_score
from sklearn.base import clone

from src import ayarlar as A


# Siparişleri tarihe göre eğitim, doğrulama ve test kümelerine ayırır (rastgele değil!)
def kronolojik_bol(df):
    t = df["order_purchase_timestamp"]
    egitim = df[t < A.DOGRULAMA_BASLANGIC]
    dogrulama = df[(t >= A.DOGRULAMA_BASLANGIC) & (t < A.TEST_BASLANGIC)]
    test = df[t >= A.TEST_BASLANGIC]
    return egitim, dogrulama, test


# Ön işleme: her sütun türüne uygun dönüşümleri tek yapıda topluyoruz
def on_isleme_olustur(log_sayisal, duz_sayisal, kategorik):
    # Çarpık sayısallar: medyanla doldur, log(1+x) ile çarpıklığı azalt, sonra ölçekle
    log_pipe = Pipeline([
        ("doldur", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("olcekle", StandardScaler()),
    ])
    # Diğer sayısallar: medyanla doldur ve ölçekle
    duz_pipe = Pipeline([
        ("doldur", SimpleImputer(strategy="median")),
        ("olcekle", StandardScaler()),
    ])
    # Kategorikler: eksikleri "bilinmiyor" yap, az görülen (50'den az) kategorileri birleştir, one-hot kodla
    kat_pipe = Pipeline([
        ("doldur", SimpleImputer(strategy="constant", fill_value="bilinmiyor")),
        ("kodla", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                min_frequency=50, sparse_output=False)),
    ])
    # Verilen listede olmayan sütunlar (kimlikler, tarihler, bölge vb.) otomatik olarak dışarıda kalır
    return ColumnTransformer([
        ("log", log_pipe, log_sayisal),
        ("duz", duz_pipe, duz_sayisal),
        ("kat", kat_pipe, kategorik),
    ])


# Karşılaştırılacak modeller ve denenecek hiperparametreler
def model_tanimlari(random_state):
    return {
        # Dummy'ler eşik aramadan değerlendirilir (bkz. model_sec içindeki sabit_esik)
        "Dummy (hepsi zamanında)": (DummyClassifier(strategy="prior"), {}),
        "Dummy (hepsi geç)": (DummyClassifier(strategy="constant", constant=1), {}),
        "LogisticRegression": (
            LogisticRegression(class_weight="balanced", max_iter=2000, random_state=random_state),
            {"model__C": [0.01, 0.1, 1, 10]}),
        "RandomForest": (
            RandomForestClassifier(class_weight="balanced", n_estimators=300,
                                   n_jobs=-1, random_state=random_state),
            {"model__max_depth": [10, 20, None], "model__min_samples_leaf": [1, 5, 20]}),
        "HistGradientBoosting": (
            HistGradientBoostingClassifier(class_weight="balanced", max_iter=300,
                                           random_state=random_state),
            {"model__learning_rate": [0.05, 0.1], "model__max_depth": [None, 6]}),
    }


# Doğrulama setinde F1'i en yüksek yapan karar eşiğini bulur
def en_iyi_esik(y, olasilik):
    precision, recall, esikler = precision_recall_curve(y, olasilik)
    # Son precision/recall değerinin karşılık geldiği bir eşik olmadığı için onu dışarıda bırakıyoruz
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    i = int(np.argmax(f1))
    return float(esikler[i]), float(f1[i])


# Bir modeli tüm hiperparametre kombinasyonlarıyla dener, doğrulama F1'ine göre en iyisini seçer.
# Her denemenin sonucu da "denemeler" listesinde döner (raporda ızgara tablosu için)
def model_sec(model, param_grid, on_isleme, X_egitim, y_egitim, X_dogrulama, y_dogrulama,
              sabit_esik=None):
    en_iyi, denemeler = None, []
    for params in ParameterGrid(param_grid or [{}]):
        # Her denemede ön işlemeyi ve modeli sıfırdan kuruyoruz; böylece hiçbir şey taşınmaz
        pipe = Pipeline([("on_isleme", clone(on_isleme)), ("model", clone(model))])
        pipe.set_params(**params)
        # Ön işleme ve model SADECE eğitim verisinden öğrenir
        pipe.fit(X_egitim, y_egitim)
        olasilik = pipe.predict_proba(X_dogrulama)[:, 1]
        # Dummy gibi bilgi taşımayan modellerde eşik aranmaz, verilen sabit eşik kullanılır
        if sabit_esik is not None:
            esik = sabit_esik
            f1 = f1_score(y_dogrulama, (olasilik >= esik).astype(int), zero_division=0)
        else:
            esik, f1 = en_iyi_esik(y_dogrulama, olasilik)
        denemeler.append({**{k.replace("model__", ""): v for k, v in params.items()},
                          "esik": esik, "f1_dogrulama": f1})
        if en_iyi is None or f1 > en_iyi["f1_dogrulama"]:
            en_iyi = {"pipe": pipe, "params": params, "esik": esik, "f1_dogrulama": f1}
    en_iyi["denemeler"] = pd.DataFrame(denemeler)
    return en_iyi
