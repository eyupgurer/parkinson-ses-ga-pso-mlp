"""Öznitelik ve MLP ayarlarını seçen arama yöntemleri için kişi bazlı deney."""

from concurrent.futures import ProcessPoolExecutor
import json
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from mlp_deneyi import (
    kisi_metrikleri, kisi_tahmini, ses_sutunlari, sonuclari_kaydet, veriyi_oku,
)


NORONLAR = (16, 32, 64)
OGRENME_HIZLARI = (0.001, 0.003)
ISCI_SAYISI = os.cpu_count() or 1


def rastgele_aday(boyut, rng):
    # İlk değerler öznitelik maskesi, son iki değer MLP ayarlarının sıra numarasıdır.
    maske = rng.random(boyut) < rng.uniform(0.08, 0.35)
    maske[rng.integers(boyut)] = True
    return np.r_[maske, rng.integers(len(NORONLAR)), rng.integers(len(OGRENME_HIZLARI))].astype(int)


def ayarlari_coz(aday, sutunlar):
    return sutunlar[aday[:-2].astype(bool)], NORONLAR[aday[-2]], OGRENME_HIZLARI[aday[-1]]


def ic_bolmeler(egitim, tur):
    kisiler = egitim[["id", "class"]].drop_duplicates().sort_values("id")
    bolucu = StratifiedKFold(n_splits=3, shuffle=True, random_state=100 + tur)
    bolmeler = []
    for ic_egitim, dogrulama in bolucu.split(kisiler["id"], kisiler["class"]):
        egitim_kayitlari = egitim[egitim["id"].isin(kisiler.iloc[ic_egitim]["id"])]
        dogrulama_kayitlari = egitim[egitim["id"].isin(kisiler.iloc[dogrulama]["id"])]
        bolmeler.append((egitim_kayitlari, dogrulama_kayitlari))
    return bolmeler


def uygunluk(aday, sutunlar, bolmeler):
    secilenler, noron, hiz = ayarlari_coz(aday, sutunlar)
    puanlar = []
    for egitim, dogrulama in bolmeler:
        kisiler = kisi_tahmini(egitim, dogrulama, secilenler, noron, hiz)
        puanlar.append(balanced_accuracy_score(kisiler["class"], kisiler["tahmin"]))
    return float(np.mean(puanlar))


# Her işçi süreci iç bölmeleri bir kez alır, sonra yalnızca adaylar gönderilir.
_ISCI = {}


def _isci_baslat(sutunlar, bolmeler):
    _ISCI["sinir"] = threadpool_limits(limits=1, user_api="blas")
    warnings.simplefilter("ignore", ConvergenceWarning)
    _ISCI["sutunlar"] = sutunlar
    _ISCI["bolmeler"] = bolmeler


def _isci_uygunluk(aday):
    return uygunluk(aday, _ISCI["sutunlar"], _ISCI["bolmeler"])


class Degerlendirici:
    """Bir dış turun adaylarını iç doğrulamada paralel olarak puanlar."""

    def __init__(self, sutunlar, bolmeler):
        self.havuz = ProcessPoolExecutor(
            max_workers=ISCI_SAYISI, initializer=_isci_baslat, initargs=(sutunlar, bolmeler),
        )

    def puanla(self, adaylar):
        return list(self.havuz.map(_isci_uygunluk, adaylar))

    def __enter__(self):
        return self

    def __exit__(self, *hata):
        self.havuz.shutdown()


def deneyi_calistir(proje, ad, arama):
    """Seçimi dış eğitim kişileri içinde yap, seçilen modeli dış testte değerlendir.

    arama(egitim, sutunlar, tur) -> (aday, iç puan, denenen aday sayısı, yakınsama satırları)
    """
    veri = veriyi_oku(proje)
    sutunlar = ses_sutunlari(veri)
    tahminler, metrikler, secimler, yakinsama = [], [], [], []
    for tur in range(1, 6):
        test_maskesi = veri["test_turu"].eq(tur)
        egitim = veri.loc[~test_maskesi]
        aday, ic_puan, aday_sayisi, gecmis = arama(egitim, sutunlar, tur)
        yakinsama.extend({"test_turu": tur, **satir} for satir in gecmis)

        # Arama bitince seçilen ayarlarla dış eğitim kümesinin tamamında yeniden eğit.
        secilenler, noron, hiz = ayarlari_coz(aday, sutunlar)
        kisiler = kisi_tahmini(egitim, veri.loc[test_maskesi], secilenler, noron, hiz)
        kisiler["test_turu"] = tur
        tahminler.append(kisiler)
        skor = kisi_metrikleri(kisiler)
        metrikler.append({"test_turu": tur, "kisi_sayisi": len(kisiler), **skor})
        secimler.append({
            "test_turu": tur, "denenen_aday": aday_sayisi, "ic_dengeli_dogruluk": ic_puan,
            "noron": noron, "ogrenme_hizi": hiz, "oznitelik_sayisi": len(secilenler),
            "oznitelikler": secilenler.tolist(),
        })
        print(f"Tur {tur}: {aday_sayisi} aday, {len(secilenler)} öznitelik, "
              f"dış test dengeli doğruluğu %{100 * skor['dengeli_dogruluk']:.1f}", flush=True)

    sonuclari_kaydet(proje, ad, tahminler, metrikler)
    klasor = proje / "sonuclar"
    yol = klasor / f"{ad}_secimleri.json"
    yol.write_text(json.dumps(secimler, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(yakinsama).to_csv(klasor / f"{ad}_yakinsama.csv", index=False)
