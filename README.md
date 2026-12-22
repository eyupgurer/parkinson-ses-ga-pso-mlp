# Ses Kayıtlarından Parkinson Teşhisi: Genetik Algoritma ve Parçacık Sürü Optimizasyonu ile Öznitelik Seçimi ve Yapay Sinir Ağı

Eyüp Gürer, Utkuhan Bulut
Kocaeli Üniversitesi, Yazılım Mühendisliği

Referans makale: C. O. Sakar ve ark., Applied Soft Computing, c. 74, ss. 255–263, 2019. doi: 10.1016/j.asoc.2018.10.022
Veri seti: UCI Parkinson's Disease Classification (https://archive.ics.uci.edu/dataset/470), `veri/` klasöründe hazır olarak bulunur.

252 kişinin ses kayıtlarından çıkarılmış 752 öznitelikle Parkinson ve kontrol gruplarını ayıran bir MLP eğitilir. Genetik algoritma (GA) ve parçacık sürü optimizasyonu (PSO), hangi özniteliklerin ve ağ ayarlarının kullanılacağını seçer. Bir kişinin üç kaydı her zaman aynı tarafta (eğitim veya test) tutulur.

> Bu proje eğitim amaçlıdır, tıbbi teşhis için kullanılamaz.

## Klasör içeriği

| Dosya / klasör | Açıklama |
|---|---|
| `01_veriyi_tani.py` | Veri setini kişi bazında inceler (252 kişi, 756 kayıt) |
| `02_kisi_bazli_bolme.py` | Kişileri beş dış test grubuna ayırır, `veri/kisi_katlari.csv` dosyasını üretir |
| `03_temel_mlp.py` | 752 özniteliğin tamamını kullanan temel MLP |
| `04_genetik_algoritma.py` | GA ile öznitelik ve MLP ayarı seçimi (popülasyon 30, 30 nesil) |
| `05_parcacik_suru.py` | PSO ile öznitelik ve MLP ayarı seçimi (30 parçacık, 30 adım) |
| `06_sonuclari_karsilastir.py` | Üç modelin karşılaştırma tablosu |
| `07_grafikler.py` | Karşılaştırma ve yakınsama şekilleri |
| `08_istatistik_testi.py` | Doğruluk, ağırlıklı F1, MCC, McNemar testi ve seçilen özniteliklerin ölçüm ailelerine dağılımı |
| `mlp_deneyi.py`, `arama_deneyi.py` | Betiklerin ortak kullandığı işlevler |
| `veri/` | Veri seti ve kişi bazlı test grupları |
| `sonuclar/` | Deney çıktıları (tahminler, ölçütler, seçilen öznitelikler, yakınsama kayıtları, şekiller) |

## Kurulum

Python 3.12 veya üstü gerekir (3.13 ve 3.14 ile test edilmiştir). `requirements.txt` içindeki sürümler Python 3.11 ve öncesinde kurulamaz. Sürümünüzü `python --version` ile görebilirsiniz.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Çalıştırma

Betikler proje klasöründe, numara sırasıyla çalıştırılır:

```bash
python 01_veriyi_tani.py
python 02_kisi_bazli_bolme.py
python 03_temel_mlp.py
python 04_genetik_algoritma.py
python 05_parcacik_suru.py
python 06_sonuclari_karsilastir.py
python 07_grafikler.py
python 08_istatistik_testi.py
```

- `04` ve `05`, adayları tüm işlemci çekirdeklerinde paralel değerlendirir. 8 çekirdekli bir bilgisayarda GA yaklaşık 12, PSO yaklaşık 16 dakika sürmüştür.
- Tüm sonuçlar `sonuclar/` klasöründe hazır olduğundan `06`, `07` ve `08` uzun deneyler yeniden çalıştırılmadan da çalıştırılabilir.
- Rastgelelik tohumları sabit olduğundan aynı ortamda aynı sonuçlar elde edilir. Farklı kütüphane sürümleri veya işlemciler küçük sayısal farklara yol açabilir.

## Sonuçların özeti (252 kişi, kişi bazlı beş katlı çapraz doğrulama)

| Model | Öznitelik sayısı | Doğruluk | Dengeli doğruluk | MCC |
|---|---|---|---|---|
| Temel MLP | 752 | %84,9 | %76,5 | 0,578 |
| GA + MLP | 191–252 | %84,5 | %77,3 | 0,575 |
| PSO + MLP | 169–238 | %84,5 | %78,8 | 0,585 |

GA ve PSO benzer doğruluğa özniteliklerin sırasıyla ortalama %29 ve %25'iyle ulaştı. McNemar testine göre temel modelle aralarındaki fark anlamlı değildir.

![Parkinson ve kontrol gruplarında doğru sınıflandırma oranı](sonuclar/sekiller/sekil1_grup_dogrulugu.png)

![GA ve PSO aramasının yakınsaması](sonuclar/sekiller/sekil2_yakinsama.png)

## Veri seti lisansı

`veri/pd_speech_features.csv`: C. Sakar, G. Serbes, A. Gunduz, H. Nizam ve B. Sakar, "Parkinson's Disease Classification", UCI Machine Learning Repository, 2018. doi: 10.24432/C5MS4X. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) lisansıyla paylaşılmıştır.
