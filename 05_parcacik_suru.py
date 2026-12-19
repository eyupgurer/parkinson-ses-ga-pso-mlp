"""Eşiklenmiş sürekli PSO ile ses özniteliklerini ve MLP ayarlarını seç."""

from pathlib import Path

import numpy as np

from arama_deneyi import (
    NORONLAR, OGRENME_HIZLARI, Degerlendirici, deneyi_calistir, ic_bolmeler, rastgele_aday,
)


PARCACIK_SAYISI = 30
DEGERLENDIRME_TURU = 30
ATALET = 0.7
KISISEL_KATSAYI = 1.5
SURU_KATSAYISI = 1.5
HIZ_SINIRI = 0.25


def adayi_oku(konum, secenek_sayilari):
    # Öznitelik eksenlerinde 0,5 ve üstü seçilir. Son iki eksen MLP ayarlarıdır.
    aday = np.minimum((konum * secenek_sayilari).astype(int), secenek_sayilari - 1)
    if not aday[:-2].any():
        aday[np.argmax(konum[:-2])] = 1
    return aday


def suru_aramasi(egitim, sutunlar, tur):
    rng = np.random.default_rng(42 + tur)
    boyut = len(sutunlar)
    secenek_sayilari = np.full(boyut + 2, 2)
    secenek_sayilari[-2:] = [len(NORONLAR), len(OGRENME_HIZLARI)]

    # Başlangıç adayları GA'nın ilk popülasyonuyla aynıdır. Her adaya kendi aralığında
    # sürekli bir konum verilir.
    ilk_adaylar = np.array([rastgele_aday(boyut, rng) for _ in range(PARCACIK_SAYISI)])
    konumlar = (ilk_adaylar + rng.random(ilk_adaylar.shape)) / secenek_sayilari
    hizlar = rng.uniform(-HIZ_SINIRI, HIZ_SINIRI, size=konumlar.shape)
    kisisel_konumlar = konumlar.copy()
    kisisel_puanlar = [(-np.inf, 0)] * PARCACIK_SAYISI
    denenmis, gecmis = set(), []

    with Degerlendirici(sutunlar, ic_bolmeler(egitim, tur)) as degerlendirici:
        for adim in range(1, DEGERLENDIRME_TURU + 1):
            adaylar = []
            for i in range(PARCACIK_SAYISI):
                aday = adayi_oku(konumlar[i], secenek_sayilari)
                # Aynı maske ve ayarlar tekrar çıkarsa bu parçacığı yeniden başlat.
                while aday.tobytes() in denenmis:
                    aday = rastgele_aday(boyut, rng)
                    konumlar[i] = (aday + rng.random(boyut + 2)) / secenek_sayilari
                    hizlar[i] = rng.uniform(-HIZ_SINIRI, HIZ_SINIRI, size=boyut + 2)
                denenmis.add(aday.tobytes())
                adaylar.append(aday)

            puanlar = degerlendirici.puanla(adaylar)
            for i, (aday, ic_puan) in enumerate(zip(adaylar, puanlar)):
                # GA ile aynı eşitlik kuralı: puanlar eşitse daha az öznitelik tercih edilir.
                oncelik = (ic_puan, -int(aday[:-2].sum()))
                if oncelik > kisisel_puanlar[i]:
                    kisisel_puanlar[i] = oncelik
                    kisisel_konumlar[i] = konumlar[i]

            lider = max(range(PARCACIK_SAYISI), key=kisisel_puanlar.__getitem__)
            en_iyi_konum = kisisel_konumlar[lider].copy()
            en_iyi_puan = kisisel_puanlar[lider][0]
            gecmis.append({
                "adim": adim, "denenen_aday": len(denenmis), "en_iyi_ic_puan": en_iyi_puan,
                "ortalama_ic_puan": float(np.mean(puanlar)),
                "en_iyi_oznitelik_sayisi": -kisisel_puanlar[lider][1],
            })
            print(f"Tur {tur}, PSO adımı {adim}: {len(denenmis)} aday, "
                  f"en iyi iç dengeli doğruluk %{100 * en_iyi_puan:.1f}", flush=True)
            if adim < DEGERLENDIRME_TURU:
                kisisel_yon = rng.random(konumlar.shape) * (kisisel_konumlar - konumlar)
                suru_yonu = rng.random(konumlar.shape) * (en_iyi_konum - konumlar)
                hizlar = np.clip(ATALET * hizlar + KISISEL_KATSAYI * kisisel_yon
                                 + SURU_KATSAYISI * suru_yonu, -HIZ_SINIRI, HIZ_SINIRI)
                konumlar = np.clip(konumlar + hizlar, 0, 1)

    return adayi_oku(en_iyi_konum, secenek_sayilari), en_iyi_puan, len(denenmis), gecmis


if __name__ == "__main__":
    deneyi_calistir(Path(__file__).resolve().parent, "pso_mlp", suru_aramasi)
