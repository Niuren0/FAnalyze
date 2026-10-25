# FAnalyze

Süper Lig için Poisson tabanlı maç tahmin modeli. Zamana göre ağırlıklı, ridge düzenlenmiş gol modeli kullanır. Tahminler maçtan önce kaydedilir ve sonuçlar geldikçe skorlanır.

## Kurulum

Python 3.13 önerilir. soccerdata ve pandas, 3.15 ile henüz uyumlu değil.

```
py -3.13 -m venv venv313
venv313\Scripts\activate
python -m pip install -r requirements.txt
```

`python -m pip` kullan. Sadece `pip` yazarsan paketler sistemdeki başka bir Python'a kurulabilir.

CSV dosyalarını `data/` klasörüne koy: `22-23.csv` ... `26-27.csv` (football-data.co.uk).

## Kullanım

Haftalık rutin:

```
python run_weekly.py
```

Önce `26-27.csv`'nin güncel olup olmadığını sorar, sonra FBref'ten fikstürü yeniler, tahminleri kaydeder ve kayıtlı tahminleri skorlar. Maçtan önce ve sonra çalıştırılabilir.

Tek maç tahmini:

```
python predict.py
```

Menüden iki takım seçilir (numara ya da isim). Komut satırından doğrudan da kullanılabilir:

```
python predict.py "Galatasaray" "Besiktas"
```

Bir takımın tüm rakiplere karşı ev sahibi ve deplasman olasılıklarını görmek için takımı tek argüman olarak ver:

```
python predict.py fenerbahce
```

Takım gücü tablosu ve piyasa karşılaştırması:

```
python report.py
```

Ayar taraması (sadece doğrulama pencerelerinde):

```
python tune.py
```

## Yapı

```
fanalyze/
  config.py       ayarlar, dosya yolları, pencereler
  data.py         CSV okuma, oynanmış/oynanmamış ayrımı
  model.py        Poisson modeli (fit, expected_goals, outcome_probs)
  evaluate.py     walk-forward, piyasa olasılıkları, metrikler
  market_norm.py  bahis oranından marj çıkarma (orantılı, power, Shin)
  tuning.py       ayar taraması
  predict.py      Monte Carlo simülasyonu (tek maç)
  fbref.py        FBref fikstür ve skor (soccerdata)
  names.py        FBref takım adlarını CSV adlarına çevirme
  logbook.py      tahmin kaydı ve skorlama
  weekly.py       haftalık rutinin adımları
predict.py        tek maç ve takım-rakip tahmini (menü)
report.py         takım gücü, geriye dönük model-piyasa karşılaştırması
run_weekly.py     haftalık rutin
tune.py           ayar taraması
data/             CSV'ler, fixtures.csv, predictions_log.csv
```

## Kurallar

- Ayar seçimi yalnızca `TUNE_WINDOWS` üzerinde yapılır. `TEST_FROM` sonrası veri ayar için kullanılmaz.
- `predictions_log.csv` içindeki kayıtlar değiştirilmez. Zaman damgası, tahminin maçtan önce yapıldığını gösterir.
- Model değişikliği, yalnızca doğrulama pencerelerinde iki pencerede de güven aralığı sıfırın altında kalacak bir iyileşme gösterirse kabul edilir.
- Yeni takım adı eşleşmesi gerekirse `names.py` içindeki `NAME_MAP`'e ekle.
- Her hafta `predictions_log.csv` dosyasının yedeğini al.