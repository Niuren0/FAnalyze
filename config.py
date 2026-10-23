from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_FILES = [
    BASE_DIR / "22-23.csv",
    BASE_DIR / "23-24.csv",
    BASE_DIR / "24-25.csv",
    BASE_DIR / "25-26.csv",
    BASE_DIR / "26-27.csv",
]

DECAY_XI = 0.005          # Zaman azalma katsayısı (gün başına). Eski maçların ağırlığı düşer.
RIDGE = 3.5               # L2 düzenlileştirme gücü. Katsayıları 0'a çeker, aşırı uyumu engeller.
N_SIMULATIONS = 50_000
RANDOM_SEED = 42
TEST_FROM = "2025-08-01"  # Walk-forward testinin başlangıcı.
MIN_TRAIN_MATCHES = 60

# Piyasa referansı: Avg kapanış oranları.
MARKET_COLS = ("AvgCH", "AvgCD", "AvgCA")
