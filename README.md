# Ses Kayıtlarından Parkinson Teşhisi: Genetik Algoritma ve Parçacık Sürü Optimizasyonu ile Öznitelik Seçimi ve Yapay Sinir Ağı

Eyüp Gürer, Utkuhan Bulut
Kocaeli Üniversitesi, Yazılım Mühendisliği

Referans makale: C. O. Sakar ve ark., Applied Soft Computing, c. 74, ss. 255–263, 2019. doi: 10.1016/j.asoc.2018.10.022
Veri seti: UCI Parkinson's Disease Classification (https://archive.ics.uci.edu/dataset/470), `veri/` klasöründe hazır olarak bulunur.

## Klasör içeriği

| Dosya / klasör | Açıklama |
|---|---|
| `01_veriyi_tani.py` | Veri setini kişi bazında inceler (252 kişi, 756 kayıt) |
| `02_kisi_bazli_bolme.py` | Kişileri beş dış test grubuna ayırır, `veri/kisi_katlari.csv` dosyasını üretir |
| `03_temel_mlp.py` | 752 özniteliğin tamamını kullanan temel MLP |
| `04_genetik_algoritma.py` | GA ile öznitelik ve MLP ayarı seçimi (popülasyon 30, 30 nesil) |
| `05_parcacik_suru.py` | PSO ile öznitelik ve MLP ayarı seçimi (30 parçacık, 30 adım) |
| `06_sonuclari_karsilastir.py` | Üç modelin karşılaştırma tablosu (rapordaki Tablo I) |
| `07_grafikler.py` | Rapordaki Şekil 1 ve Şekil 2 |
| `08_istatistik_testi.py` | Doğruluk, ağırlıklı F1, MCC (Tablo II), McNemar testi ve seçilen özniteliklerin ölçüm ailelerine dağılımı |
| `mlp_deneyi.py`, `arama_deneyi.py` | Betiklerin ortak kullandığı işlevler |
| `veri/` | Veri seti ve kişi bazlı test grupları |
| `sonuclar/` | Raporda kullanılan tüm çıktılar (tahminler, ölçütler, seçilen öznitelikler, yakınsama kayıtları, şekiller) |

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
