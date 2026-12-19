"""Kişi bazlı MLP deneylerinde kullanılan veri, tahmin ve değerlendirme işlemleri."""

import pandas as pd
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    recall_score, roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def veriyi_oku(proje):
    veri = pd.read_csv(proje / "veri" / "pd_speech_features.csv", header=1)
    katlar = pd.read_csv(proje / "veri" / "kisi_katlari.csv")
    if katlar["id"].duplicated().any() or set(katlar["id"]) != set(veri["id"]):
        raise ValueError("Kat dosyasında her katılımcı bir kez yer almalı.")
    veri = veri.merge(katlar, on=["id", "class"], how="left", validate="many_to_one")
    if set(veri["test_turu"]) != {1, 2, 3, 4, 5}:
        raise ValueError("Her kaydın kişi kimliği ve etiketi geçerli bir test turuyla eşleşmeli.")

    return veri


def ses_sutunlari(veri):
    return veri.drop(columns=["id", "class", "gender", "test_turu"]).columns


def kisi_tahmini(egitim, sinama, sutunlar, noron, ogrenme_hizi):
    # Hem ölçekleyici hem MLP yalnızca verilen eğitim kayıtlarına uyarlanır.
    model = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(noron,), activation="relu", solver="adam",
                      alpha=0.0001, learning_rate_init=ogrenme_hizi, max_iter=500,
                      early_stopping=False, random_state=42),
    )
    model.fit(egitim.loc[:, sutunlar], egitim["class"])
    kayitlar = sinama[["id", "class"]].copy()
    kayitlar["parkinson_olasiligi"] = model.predict_proba(sinama.loc[:, sutunlar])[:, 1]
    kisiler = kayitlar.groupby("id", as_index=False).agg(
        {"class": "first", "parkinson_olasiligi": "mean"}
    )
    kisiler["tahmin"] = kisiler["parkinson_olasiligi"].ge(0.5).astype(int)
    return kisiler


def kisi_metrikleri(kisiler):
    gercek = kisiler["class"]
    tahmin = kisiler["tahmin"]
    return {
        "dogruluk": accuracy_score(gercek, tahmin),
        "dengeli_dogruluk": balanced_accuracy_score(gercek, tahmin),
        "duyarlilik": recall_score(gercek, tahmin, pos_label=1),
        "ozgulluk": recall_score(gercek, tahmin, pos_label=0),
        "f1": f1_score(gercek, tahmin),
        "roc_auc": roc_auc_score(gercek, kisiler["parkinson_olasiligi"]),
    }


def sonuclari_kaydet(proje, ad, kisi_tahminleri, tur_metrikleri):
    tum_kisiler = pd.concat(kisi_tahminleri, ignore_index=True).sort_values("id")
    genel = kisi_metrikleri(tum_kisiler)
    tn, fp, fn, tp = confusion_matrix(tum_kisiler["class"], tum_kisiler["tahmin"], labels=[0, 1]).ravel()
    print(f"\nBeş turun birleşik sonucu ({len(tum_kisiler)} kişi)")
    print(f"Doğruluk: %{100 * genel['dogruluk']:.1f}")
    print(f"Dengeli doğruluk: %{100 * genel['dengeli_dogruluk']:.1f}")
    print(f"Parkinson grubunda doğru: {tp}/{tp + fn}")
    print(f"Kontrol grubunda doğru: {tn}/{tn + fp}")

    klasor = proje / "sonuclar"
    klasor.mkdir(exist_ok=True)
    tum_kisiler.to_csv(klasor / f"{ad}_kisi_tahminleri.csv", index=False)
    birlesik = {"test_turu": "birlesik", "kisi_sayisi": len(tum_kisiler), **genel}
    pd.DataFrame([*tur_metrikleri, birlesik]).to_csv(klasor / f"{ad}_metrikleri.csv", index=False)
