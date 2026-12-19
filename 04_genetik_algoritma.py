"""GA ile ses özniteliklerini ve MLP ayarlarını kişi bazlı iç doğrulamada seç."""

from pathlib import Path

import numpy as np

from arama_deneyi import (
    NORONLAR, Degerlendirici, deneyi_calistir, ic_bolmeler, rastgele_aday,
)


POPULASYON = 30
NESIL = 30


def yavru_uret(sirali, rng):
    # İki kişilik turnuvada sıralaması yüksek aday ebeveyn olur.
    anne = sirali[min(rng.choice(len(sirali), size=2, replace=False))]
    baba = sirali[min(rng.choice(len(sirali), size=2, replace=False))]
    yavru = np.where(rng.random(anne.size) < 0.5, anne, baba)

    maske = yavru[:-2]
    maske ^= (rng.random(maske.size) < 4 / maske.size).astype(int)
    if not maske.any():
        maske[rng.integers(maske.size)] = 1
    if rng.random() < 0.2:
        yavru[-2] = (yavru[-2] + rng.integers(1, len(NORONLAR))) % len(NORONLAR)
    if rng.random() < 0.2:
        yavru[-1] = 1 - yavru[-1]
    return yavru


def genetik_arama(egitim, sutunlar, tur):
    rng = np.random.default_rng(42 + tur)
    populasyon = [rastgele_aday(len(sutunlar), rng) for _ in range(POPULASYON)]
    puanlar, gecmis = {}, []
    with Degerlendirici(sutunlar, ic_bolmeler(egitim, tur)) as degerlendirici:
        for nesil in range(1, NESIL + 1):
            yeniler = [a for a in populasyon if a.tobytes() not in puanlar]
            for aday, puan in zip(yeniler, degerlendirici.puanla(yeniler)):
                puanlar[aday.tobytes()] = puan
            # Eşit puanda daha az öznitelik kullanan aday seçilir.
            populasyon.sort(key=lambda a: (-puanlar[a.tobytes()], a[:-2].sum()))
            en_iyi = populasyon[0]
            ic_puan = puanlar[en_iyi.tobytes()]
            gecmis.append({
                "adim": nesil, "denenen_aday": len(puanlar), "en_iyi_ic_puan": ic_puan,
                "ortalama_ic_puan": float(np.mean([puanlar[a.tobytes()] for a in populasyon])),
                "en_iyi_oznitelik_sayisi": int(en_iyi[:-2].sum()),
            })
            print(f"Tur {tur}, nesil {nesil}: {len(puanlar)} aday, "
                  f"en iyi iç dengeli doğruluk %{100 * ic_puan:.1f}", flush=True)
            if nesil == NESIL:
                break
            yeni = [en_iyi]
            gorulen = set(puanlar)
            while len(yeni) < POPULASYON:
                yavru = yavru_uret(populasyon, rng)
                if yavru.tobytes() not in gorulen:
                    yeni.append(yavru)
                    gorulen.add(yavru.tobytes())
            populasyon = yeni
    return en_iyi, ic_puan, len(puanlar), gecmis


if __name__ == "__main__":
    deneyi_calistir(Path(__file__).resolve().parent, "ga_mlp", genetik_arama)
