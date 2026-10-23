from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from config import DATA_FILES
from data import all_teams, load_matches, split_played_upcoming
from evaluate import compare, paired_bootstrap, walk_forward_predictions

# 1. Doğrulama Penceresi (Örn: 2023-2024 Sezonu)
VAL1_FROM = "2023-08-01"
VAL1_TO = "2024-08-01"

# 2. Doğrulama Penceresi (Örn: 2024-2025 Sezonu)
VAL2_FROM = "2024-08-01"
VAL2_TO = "2025-08-01"

# Gerçek Test Dönemi
TEST_FROM = "2025-08-01"

# Sınır uyarısını çözmek için genişletilmiş yeni grid
XI_GRID = [0.003, 0.005, 0.007]
RIDGE_GRID = [0.001, 0.1, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]


def model_logloss(preds: pd.DataFrame) -> float:
    y = preds["y"].to_numpy(dtype=int)
    p_true = preds[["m0", "m1", "m2"]].to_numpy()[np.arange(len(y)), y]
    return float(-np.mean(np.log(np.clip(p_true, 1e-12, None))))


def main() -> None:
    matches = load_matches(DATA_FILES)
    played, _ = split_played_upcoming(matches)
    teams = all_teams(matches)

    # İki ayrı doğrulama veri seti ayırımı (Gelecek veriye sızıntı yok)
    val1_played = played[played["Date"] < pd.Timestamp(VAL1_TO)]
    val2_played = played[played["Date"] < pd.Timestamp(VAL2_TO)]

    rows = []
    for xi, ridge in itertools.product(XI_GRID, RIDGE_GRID):
        # 1. ve 2. Pencere Tahminleri ve Skoru
        preds1 = walk_forward_predictions(val1_played, teams, xi, ridge, VAL1_FROM)
        preds2 = walk_forward_predictions(val2_played, teams, xi, ridge, VAL2_FROM)

        if len(preds1) == 0 or len(preds2) == 0:
            raise ValueError("Doğrulama penceresinde tahmin üretilemedi. DATA_FILES'ı kontrol et.")
        ll1 = model_logloss(preds1)
        ll2 = model_logloss(preds2)

        # İki dönemin maç sayısına göre ağırlıklı Log Loss ortalaması
        n_total = len(preds1) + len(preds2)
        avg_ll = (ll1 * len(preds1) + ll2 * len(preds2)) / n_total if n_total > 0 else 0.0

        rows.append({
            "xi": xi,
            "ridge": ridge,
            "val1_ll": ll1,
            "val2_ll": ll2,
            "avg_ll": avg_ll,
            "n_total": n_total
        })

    grid = pd.DataFrame(rows).sort_values("avg_ll").reset_index(drop=True)
    print("İkili Doğrulama (23/24 ve 24/25) Sonuçları - En İyi 10:")
    print(grid.head(10).round(5).to_string(index=False))

    best = grid.iloc[0]
    xi, ridge = float(best["xi"]), float(best["ridge"])
    print(f"\nSeçilen (Ortalamaya göre en iyi): DECAY_XI={xi}  RIDGE={ridge}")
    
    if xi in (XI_GRID[0], XI_GRID[-1]) or ridge in (RIDGE_GRID[0], RIDGE_GRID[-1]):
        print("UYARI: Seçilen değer genişletilmiş grid'in yine kenarında! Aralığı tekrar kaydırmanız gerekebilir.")

    # Seçilen parametrelerle nihai Test Dönemi Değerlendirmesi
    print(f"\n--- Test ({TEST_FROM} →), seçilen ayarla ---")
    preds = walk_forward_predictions(played, teams, xi, ridge, TEST_FROM)
    result = compare(played, preds)
    print(f"  maç sayısı: {result['matches']}")
    for name in ("model", "baseline", "market"):
        m = result[name]
        print(f"  {name:9s} log_loss={m['log_loss']:.4f}  brier={m['brier']:.4f}")

    ll = result["per_match_ll"]
    diff, (lo, hi) = paired_bootstrap(ll["model"], ll["market"])
    print(f"  model - market log loss farkı: {diff:+.4f}  %95 CI [{lo:+.4f}, {hi:+.4f}]")


if __name__ == "__main__":
    main()