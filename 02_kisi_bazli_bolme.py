"""Ses verisini hazırlayıp her katılımcının test edileceği turu kaydet."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold


proje = Path(__file__).resolve().parent
veri = pd.read_csv(proje / "veri" / "pd_speech_features.csv", header=1)

# Bu deneyde modele yalnızca ses kaydından elde edilen ölçümleri vereceğiz.
X = veri.drop(columns=["id", "class", "gender"])
y = veri["class"]
kisi_id = veri["id"]
print(f"Model girdisi: {X.shape[0]} ses kaydı, {X.shape[1]} ses özniteliği")

# Bölmeyi kişi başına tek satır içeren tablo üzerinde yapıyoruz.
kisiler = veri[["id", "class"]].drop_duplicates().sort_values("id").reset_index(drop=True)
if kisiler["id"].isna().any() or kisiler["id"].duplicated().any() or not y.isin([0, 1]).all():
    raise ValueError("Her kişinin bir kimliği ve tek bir geçerli sınıf etiketi olmalı.")

bolucu = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
kisiler["test_turu"] = 0
for tur, (egitim, test) in enumerate(bolucu.split(kisiler["id"], kisiler["class"]), start=1):
    egitim_kisileri = kisiler.iloc[egitim]
    test_kisileri = kisiler.iloc[test]
    egitim_kayitlari = kisi_id.isin(egitim_kisileri["id"])
    test_kayitlari = kisi_id.isin(test_kisileri["id"])

    # Her kayıt bu turda tam bir tarafta olmalı.
    if not (egitim_kayitlari ^ test_kayitlari).all():
        raise ValueError(f"{tur}. turda eğitim ve test ayrımı hatalı.")
    ortak_kisiler = set(kisi_id[egitim_kayitlari]) & set(kisi_id[test_kayitlari])
    if ortak_kisiler:
        raise ValueError(f"{tur}. turda aynı kişi hem eğitimde hem testte.")

    kisiler.loc[test, "test_turu"] = tur
    print(f"Tur {tur}: eğitim {len(egitim_kisileri)} kişi, test {len(test_kisileri)} kişi, "
          f"ortak kişi {len(ortak_kisiler)}")

if kisiler["test_turu"].eq(0).any():
    raise ValueError("Test turu atanmamış katılımcı var.")

# Temel MLP, GA ve PSO deneyleri aynı katılımcılar üzerinde karşılaştırılacak.
dosya = proje / "veri" / "kisi_katlari.csv"
kisiler.to_csv(dosya, index=False)
print(f"{len(kisiler)} kişinin test turu veri/{dosya.name} dosyasına kaydedildi.")
