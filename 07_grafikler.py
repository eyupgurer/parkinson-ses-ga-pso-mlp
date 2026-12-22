"""Karşılaştırma şekillerini kayıtlı sonuç dosyalarından üret."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


MODELLER = {"temel_mlp": "Temel MLP", "ga_mlp": "GA + MLP", "pso_mlp": "PSO + MLP"}
RENKLER = {"temel_mlp": "#7f7f7f", "ga_mlp": "#1f77b4", "pso_mlp": "#d62728"}

# IEEE sütun genişliğine (yaklaşık 8,5 cm) uygun boyut ve 8 punto yazı.
plt.rcParams.update({
    "font.family": "Times New Roman", "font.size": 8, "axes.titlesize": 8,
    "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})


def grup_dogrulugu(proje, klasor):
    """Şekil 1: her modelin Parkinson ve kontrol gruplarındaki doğru sınıflandırma oranı."""
    gruplar = {1: "Parkinson (188 kişi)", 0: "Kontrol (64 kişi)"}
    genislik = 0.26
    fig, eksen = plt.subplots(figsize=(3.4, 2.3))
    for sira, (kod, ad) in enumerate(MODELLER.items()):
        tahmin = pd.read_csv(proje / "sonuclar" / f"{kod}_kisi_tahminleri.csv")
        oranlar = [100 * tahmin.loc[tahmin["class"].eq(g), "tahmin"].eq(g).mean() for g in gruplar]
        konumlar = [i + (sira - 1) * genislik for i in range(len(gruplar))]
        cubuklar = eksen.bar(konumlar, oranlar, genislik, label=ad, color=RENKLER[kod])
        etiketler = [f"{oran:.1f}".replace(".", ",") for oran in oranlar]
        eksen.bar_label(cubuklar, labels=etiketler, padding=1, fontsize=6.5)
    eksen.set_xticks(range(len(gruplar)), gruplar.values())
    eksen.set_ylabel("Doğru sınıflandırma oranı (%)")
    eksen.set_ylim(0, 105)
    eksen.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False)
    eksen.spines[["top", "right"]].set_visible(False)
    fig.savefig(klasor / "sekil1_grup_dogrulugu.png")
    plt.close(fig)


def yakinsama(proje, klasor):
    """Şekil 2: GA ve PSO'da en iyi iç doğrulama puanının adımlara göre değişimi."""
    fig, eksen = plt.subplots(figsize=(3.4, 2.2))
    for kod in ("ga_mlp", "pso_mlp"):
        gecmis = pd.read_csv(proje / "sonuclar" / f"{kod}_yakinsama.csv")
        ozet = gecmis.groupby("adim")["en_iyi_ic_puan"].agg(["mean", "min", "max"]) * 100
        eksen.plot(ozet.index, ozet["mean"], color=RENKLER[kod], label=f"{MODELLER[kod]} (5 tur ortalaması)")
        eksen.fill_between(ozet.index, ozet["min"], ozet["max"], color=RENKLER[kod], alpha=0.15, linewidth=0)
    eksen.set_xlabel("Generation / PSO adımı")
    eksen.set_ylabel("En iyi iç balanced accuracy (%)")
    eksen.set_xlim(1, gecmis["adim"].max())
    eksen.legend(loc="lower right", frameon=False)
    eksen.grid(alpha=0.3, linewidth=0.5)
    eksen.spines[["top", "right"]].set_visible(False)
    fig.savefig(klasor / "sekil2_yakinsama.png")
    plt.close(fig)


if __name__ == "__main__":
    proje = Path(__file__).resolve().parent
    klasor = proje / "sonuclar" / "sekiller"
    klasor.mkdir(exist_ok=True)
    grup_dogrulugu(proje, klasor)
    yakinsama(proje, klasor)
    print(f"Şekiller sonuclar/{klasor.name}/ klasörüne kaydedildi.")
