"""Sabit ayarlı MLP'yi ikinci adımın test gruplarıyla kişi bazında değerlendir."""

from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    recall_score, roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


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


def main():
    proje = Path(__file__).resolve().parent
    veri = pd.read_csv(proje / "veri" / "pd_speech_features.csv", header=1)
    katlar = pd.read_csv(proje / "veri" / "kisi_katlari.csv")
    if katlar["id"].duplicated().any() or set(katlar["id"]) != set(veri["id"]):
        raise ValueError("Kat dosyasında her katılımcı bir kez yer almalı.")
    veri = veri.merge(katlar, on=["id", "class"], how="left", validate="many_to_one")
    if set(veri["test_turu"]) != {1, 2, 3, 4, 5}:
        raise ValueError("Her kaydın kişi kimliği ve etiketi geçerli bir test turuyla eşleşmeli.")

    X = veri.drop(columns=["id", "class", "gender", "test_turu"])
    kisi_tahminleri = []
    tur_metrikleri = []
    for tur in range(1, 6):
        test = veri["test_turu"].eq(tur)
        # Her turda ölçekleyici ve ağ yalnızca o turun eğitim kayıtlarını görür.
        model = make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(32,), activation="relu", solver="adam",
                          alpha=0.0001, learning_rate_init=0.001, max_iter=500,
                          early_stopping=False, random_state=42),
        )
        model.fit(X.loc[~test], veri.loc[~test, "class"])

        kayitlar = veri.loc[test, ["id", "class"]].copy()
        kayitlar["parkinson_olasiligi"] = model.predict_proba(X.loc[test])[:, 1]
        kisiler = kayitlar.groupby("id", as_index=False).agg(
            {"class": "first", "parkinson_olasiligi": "mean"}
        )
        kisiler["tahmin"] = kisiler["parkinson_olasiligi"].ge(0.5).astype(int)
        kisiler["test_turu"] = tur
        kisi_tahminleri.append(kisiler)

        metrikler = kisi_metrikleri(kisiler)
        tur_metrikleri.append({"test_turu": tur, "kisi_sayisi": len(kisiler), **metrikler})
        print(f"Tur {tur}: {len(kisiler)} kişi, dengeli doğruluk %{100 * metrikler['dengeli_dogruluk']:.1f}")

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
    tum_kisiler.to_csv(klasor / "temel_mlp_kisi_tahminleri.csv", index=False)
    tur_metrikleri.append({"test_turu": "birlesik", "kisi_sayisi": len(tum_kisiler), **genel})
    pd.DataFrame(tur_metrikleri).to_csv(klasor / "temel_mlp_metrikleri.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
