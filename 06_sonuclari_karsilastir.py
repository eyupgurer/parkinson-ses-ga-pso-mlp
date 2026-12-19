"""Beş dış turdaki kişi tahminlerini karşılaştırıp Excel'de açılabilen bir tablo yaz."""

import json
from pathlib import Path

import pandas as pd

from mlp_deneyi import kisi_metrikleri, ses_sutunlari, veriyi_oku


MODELLER = {"temel_mlp": "Temel MLP", "ga_mlp": "GA + MLP", "pso_mlp": "PSO + MLP"}


def karsilastirma_tablosu(proje):
    veri = veriyi_oku(proje)
    kimlik = ["id", "class", "test_turu"]
    katlar = veri[kimlik].drop_duplicates().sort_values("id").reset_index(drop=True)
    sonuc_klasoru = proje / "sonuclar"
    satirlar = []
    for kod, ad in MODELLER.items():
        tahminler = pd.read_csv(sonuc_klasoru / f"{kod}_kisi_tahminleri.csv")
        tahminler = tahminler.sort_values("id").reset_index(drop=True)
        # Karşılaştırılan kişileri, gerçek etiketlerini ve test turlarını doğrula.
        if not tahminler[kimlik].equals(katlar):
            raise ValueError(f"{ad}: kişi tahminleri kayıtlı test turlarıyla eşleşmiyor.")
        puanlar = kisi_metrikleri(tahminler)
        dogru = tahminler["tahmin"].eq(tahminler["class"])
        if kod == "temel_mlp":
            boyutlar = [len(ses_sutunlari(veri))]
        else:
            dosya = sonuc_klasoru / f"{kod}_secimleri.json"
            secimler = json.loads(dosya.read_text(encoding="utf-8"))
            boyutlar = [len(tur["oznitelikler"]) for tur in secimler]

        satirlar.append({
            "Model": ad,
            "Kişi sayısı": len(tahminler),
            "En az öznitelik": min(boyutlar),
            "En çok öznitelik": max(boyutlar),
            "Doğruluk (%)": 100 * puanlar["dogruluk"],
            "Dengeli doğruluk (%)": 100 * puanlar["dengeli_dogruluk"],
            "Duyarlılık (%)": 100 * puanlar["duyarlilik"],
            "Özgüllük (%)": 100 * puanlar["ozgulluk"],
            "F1 (Parkinson)": puanlar["f1"],
            "ROC-AUC": puanlar["roc_auc"],
            "Parkinson grubunda doğru": int(dogru[tahminler["class"].eq(1)].sum()),
            "Kontrol grubunda doğru": int(dogru[tahminler["class"].eq(0)].sum()),
        })
    return pd.DataFrame(satirlar)


if __name__ == "__main__":
    proje = Path(__file__).resolve().parent
    tablo = karsilastirma_tablosu(proje)
    dosya = proje / "sonuclar" / "model_karsilastirmasi.csv"
    tablo.to_csv(dosya, index=False, sep=";", decimal=",", encoding="utf-8-sig", float_format="%.6f")
    print(tablo[["Model", "Doğruluk (%)", "Dengeli doğruluk (%)", "Duyarlılık (%)",
                 "Özgüllük (%)", "F1 (Parkinson)"]].round(3).to_string(index=False))
    print(f"\nTablo sonuclar/{dosya.name} dosyasına kaydedildi.")
