from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from config import DATA_FILES
from data import all_teams, load_matches, split_played_upcoming
from evaluate import walk_forward_predictions

# Doğrulama pencereleri. Test penceresi bu dosyada yok, seçim yalnızca buna göre yapılır.
VAL1_FROM = "2023-08-01"
VAL1_TO = "2024-08-01"
VAL2_FROM = "2024-08-01"
VAL2_TO = "2025-08-01"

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

    val1_played = played[played["Date"] < pd.Timestamp(VAL1_TO)]
    val2_played = played[played["Date"] < pd.Timestamp(VAL2_TO)]

    rows = []
    for xi, ridge in itertools.product(XI_GRID, RIDGE_GRID):
        preds1 = walk_forward_predictions(val1_played, teams, xi, ridge, VAL1_FROM)
        preds2 = walk_forward_predictions(val2_played, teams, xi, ridge, VAL2_FROM)

        if len(preds1) == 0 or len(preds2) == 0:
            raise ValueError("Doğrulama penceresinde tahmin üretilemedi. DATA_FILES'ı kontrol et.")

        ll1 = model_logloss(preds1)
        ll2 = model_logloss(preds2)
        n_total = len(preds1) + len(preds2)
        avg_ll = (ll1 * len(preds1) + ll2 * len(preds2)) / n_total

        rows.append({
            "xi": xi,
            "ridge": ridge,
            "val1_ll": ll1,
            "val2_ll": ll2,
            "avg_ll": avg_ll,
            "n_total": n_total,
        })

    grid = pd.DataFrame(rows).sort_values("avg_ll").reset_index(drop=True)
    print("İkili doğrulama sonuçları, en iyi 10:")
    print(grid.head(10).round(5).to_string(index=False))

    best = grid.iloc[0]
    xi, ridge = float(best["xi"]), float(best["ridge"])
    print(f"\nSeçilen: DECAY_XI={xi}  RIDGE={ridge}")
    print("Config'e elle yaz; test sonucu bu dosyada hesaplanmıyor.")

    if xi in (XI_GRID[0], XI_GRID[-1]) or ridge in (RIDGE_GRID[0], RIDGE_GRID[-1]):
        print("UYARI: seçilen değer grid'in kenarında.")


if __name__ == "__main__":
    main()