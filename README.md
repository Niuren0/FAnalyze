# FAnalyze

Süper Lig için Poisson tabanlı maç tahmin modeli. Zamana göre ağırlıklı ve ridge düzenlenmiş gol modeli kullanır, ileriye dönük tahmin kaydı tutar.

## Kurulum

```
py -3.13 -m venv venv313
venv313\Scripts\activate
pip install -r requirements.txt
```

Python 3.10 ile 3.14 arasında çalışır. 3.15 desteklenmiyor (soccerdata henüz desteklemiyor).

CSV dosyalarını `data/` klasörüne koy: `22-23.csv` ... `26-27.csv` (football-data.co.uk).

## Kullanım

Haftalık rutin:

```
python run_weekly.py
```

Script önce 26-27.csv'nin güncel olup olmadığını sorar, sonra fikstürü yeniler, tahminleri kaydeder ve kayıtlı tahminleri skorlar.

Ayar taraması (sadece doğrulama pencerelerinde):

```
python tune.py
```

Takım gücü tablosu ve geriye dönük karşılaştırma:

```
python report.py
```

## Yapı

```
fanalyze/
  config.py     ayarlar, dosya yolları, pencereler
  data.py       CSV okuma, oynanmış/oynanmamış ayrımı
  model.py      Poisson modeli (fit, expected_goals, outcome_probs)
  evaluate.py   walk-forward, piyasa karşılaştırması, metrikler
  tuning.py     ayar taraması
  predict.py    Monte Carlo tahmin ve metin çıktısı
  fbref.py      FBref fikstür ve skor (soccerdata)
  names.py      FBref takım adlarını CSV adlarına çevirme
  logbook.py    tahmin kaydı ve skorlama
  weekly.py     haftalık rutinin adımları
data/           CSV'ler, fixtures.csv, predictions_log.csv
```

## Kurallar

- Ayar seçimi yalnızca `TUNE_WINDOWS` üzerinde yapılır. `TEST_FROM` sonrası veri ayar için kullanılmaz.
- `predictions_log.csv` içindeki kayıtlar değiştirilmez. Zaman damgası, tahminin maçtan önce yapıldığını gösterir.
- Yeni takım adı eşleşmesi gerekirse `names.py` içindeki `NAME_MAP`'e ekle.
- Haftalık olarak `predictions_log.csv` dosyasını yedekle.
