"""UCI Parkinson's Disease Classification veri setini kişi bazında incele.

Veri: https://archive.ics.uci.edu/dataset/470/parkinson+s+disease+classification
Referans: C. O. Sakar ve ark. (2019), https://doi.org/10.1016/j.asoc.2018.10.022
"""

from pathlib import Path

import pandas as pd


# UCI dosyasının ilk satırı öznitelik gruplarını, ikinci satırı sütun adlarını içerir.
dosya = Path(__file__).resolve().parent / "veri" / "pd_speech_features.csv"
veri = pd.read_csv(dosya, header=1)

if veri["id"].isna().any() or not veri["class"].isin([0, 1]).all():
    raise ValueError("Katılımcı kimliklerini ve sınıf etiketlerini kontrol edin.")

kisiler = veri.groupby("id")
kayit_sayilari = kisiler.size()
if not kayit_sayilari.eq(3).all():
    raise ValueError("Bazı katılımcıların kayıt sayısı üçten farklı.")
if not kisiler["class"].nunique().eq(1).all():
    raise ValueError("Aynı katılımcının kayıtlarında farklı sınıf etiketleri var.")

# Etiketlerin tutarlı olduğunu doğruladık. Artık her kişiyi bir kez sayabiliriz.
kisi_etiketleri = kisiler["class"].first()
print(f"Ses kaydı sayısı: {len(veri)}")
print(f"Katılımcı sayısı: {len(kisi_etiketleri)}")
print(f"Her katılımcının kayıt sayısı: {kayit_sayilari.iloc[0]}")
print(f"Parkinson grubundaki katılımcı: {(kisi_etiketleri == 1).sum()}")
print(f"Kontrol grubundaki katılımcı: {(kisi_etiketleri == 0).sum()}")
print("Her katılımcının üç kaydında da sınıf etiketi aynı.")
