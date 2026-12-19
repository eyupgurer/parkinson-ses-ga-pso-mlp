"""Referans çalışmayla karşılaştırma ölçütlerini, McNemar testini ve
seçilen özniteliklerin ölçüm ailelerine dağılımını hesapla."""

import json
from pathlib import Path

import pandas as pd
from scipy.stats import chi2
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef


MODELLER = {"temel_mlp": "Temel MLP", "ga_mlp": "GA + MLP", "pso_mlp": "PSO + MLP"}


def oznitelik_aileleri(veri_yolu):
    """Veri dosyasının ilk satırındaki grup adlarına göre her özniteliğin ailesini döndür."""
    basliklar = pd.read_csv(veri_yolu, header=None, nrows=2)
    aileler = basliklar.iloc[0].ffill().str.strip()
    return {ad: aile for ad, aile in zip(basliklar.iloc[1], aileler) if ad not in ("id", "gender", "class")}


def aile_secim_oranlari(klasor, aileler):
    """Her ailenin özniteliklerinin beş dış turda ortalama ne oranda seçildiğini hesapla."""
    aile_boyutu = pd.Series(aileler).value_counts()
    satirlar = []
    for kod in ("ga_mlp", "pso_mlp"):
        secimler = json.loads((klasor / f"{kod}_secimleri.json").read_text(encoding="utf-8"))
        sayac = pd.Series([aileler[ad] for s in secimler for ad in s["oznitelikler"]]).value_counts()
        her_turda = pd.Series([ad for s in secimler for ad in s["oznitelikler"]]).value_counts()
        for aile, boyut in aile_boyutu.items():
            satirlar.append({
                "Model": MODELLER[kod],
                "Aile": aile,
                "Öznitelik sayısı": int(boyut),
                "Ortalama seçilme oranı": sayac.get(aile, 0) / (len(secimler) * boyut),
            })
        print(f"{MODELLER[kod]}: beş turun hepsinde seçilen öznitelik sayısı = {int((her_turda == len(secimler)).sum())}")
    return pd.DataFrame(satirlar)


def mcnemar(birinci, ikinci):
    """Süreklilik düzeltmeli McNemar testi. Aynı kişilerin tahminleri karşılaştırılır."""
    birinci_dogru = birinci["tahmin"].eq(birinci["class"])
    ikinci_dogru = ikinci["tahmin"].eq(ikinci["class"])
    e01 = int((~birinci_dogru & ikinci_dogru).sum())
    e10 = int((birinci_dogru & ~ikinci_dogru).sum())
    istatistik = (abs(e01 - e10) - 1) ** 2 / (e01 + e10) if e01 + e10 else 0.0
    return e01, e10, istatistik, float(chi2.sf(istatistik, df=1))


if __name__ == "__main__":
    proje = Path(__file__).resolve().parent
    klasor = proje / "sonuclar"
    tahminler = {
        kod: pd.read_csv(klasor / f"{kod}_kisi_tahminleri.csv").sort_values("id").reset_index(drop=True)
        for kod in MODELLER
    }

    olcutler = []
    for kod, ad in MODELLER.items():
        t = tahminler[kod]
        olcutler.append({
            "Model": ad,
            "Doğruluk": accuracy_score(t["class"], t["tahmin"]),
            "F1 (ağırlıklı)": f1_score(t["class"], t["tahmin"], average="weighted"),
            "MCC": matthews_corrcoef(t["class"], t["tahmin"]),
        })
    olcutler = pd.DataFrame(olcutler)
    print(olcutler.round(3).to_string(index=False))

    temel = tahminler["temel_mlp"]
    testler = []
    for kod in ("ga_mlp", "pso_mlp"):
        if not tahminler[kod]["id"].equals(temel["id"]):
            raise ValueError("Karşılaştırılan modellerin kişileri aynı olmalı.")
        e01, e10, istatistik, p = mcnemar(temel, tahminler[kod])
        testler.append({
            "Karşılaştırma": f"Temel MLP - {MODELLER[kod]}",
            "Temelin yanlış, modelin doğru bildiği": e01,
            "Temelin doğru, modelin yanlış bildiği": e10,
            "Ki-kare": istatistik,
            "p": p,
        })
    testler = pd.DataFrame(testler)
    print("\nMcNemar testi (0,05 düzeyinde eşik 3,84)")
    print(testler.round(3).to_string(index=False))

    olcutler.to_csv(klasor / "referans_karsilastirma_olcutleri.csv", index=False,
                    sep=";", decimal=",", encoding="utf-8-sig", float_format="%.6f")
    testler.to_csv(klasor / "mcnemar_testi.csv", index=False,
                   sep=";", decimal=",", encoding="utf-8-sig", float_format="%.6f")
    print("\nÖznitelik ailelerine göre seçilme oranları")
    aile_oranlari = aile_secim_oranlari(klasor, oznitelik_aileleri(proje / "veri" / "pd_speech_features.csv"))
    print(aile_oranlari.pivot(index="Aile", columns="Model", values="Ortalama seçilme oranı").round(3).to_string())
    aile_oranlari.to_csv(klasor / "oznitelik_aileleri.csv", index=False,
                         sep=";", decimal=",", encoding="utf-8-sig", float_format="%.6f")

    print("\nTablolar sonuclar/ klasörüne kaydedildi.")
