"""Proje ayarları: dosya yolları, model parametreleri, pencereler."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

SEASON_FILES = ["22-23.csv", "23-24.csv", "24-25.csv", "25-26.csv", "26-27.csv"]
CURRENT_SEASON_FILE = "26-27.csv"
FIXTURES_PATH = DATA_DIR / "fixtures.csv"
LOG_PATH = DATA_DIR / "predictions_log.csv"

FBREF_LEAGUE = "TUR-Süper Lig"
FBREF_SEASON = "2026-2027"

# Model parametreleri (ayar taraması sonucu, tune.py ile bul)
DECAY_XI = 0.005
RIDGE = 3.5
MIN_TRAIN_MATCHES = 60
N_SIMULATIONS = 50_000
RANDOM_SEED = 1229

# Piyasa referansı: ortalama kapanış oranları
MARKET_COLS = ("AvgCH", "AvgCD", "AvgCA")

# Ayar taraması: sadece bu pencerelerde seçim yapılır
TUNE_WINDOWS = [("2023-08-01", "2024-08-01"), ("2024-08-01", "2025-08-01")]
XI_GRID = [0.003, 0.005, 0.007]
RIDGE_GRID = [0.001, 0.1, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]

# Geriye dönük rapor başlangıcı. Ayar seçiminde KULLANILMAZ.
TEST_FROM = "2025-08-01"


def data_files() -> list[Path]:
    return [DATA_DIR / name for name in SEASON_FILES]
