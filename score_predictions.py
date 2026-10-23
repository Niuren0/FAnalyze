from __future__ import annotations

import re

import numpy as np
import pandas as pd
import soccerdata as sd

from config import BASE_DIR
from fetch_fixtures import NAME_MAP, SEASON

LOG_PATH = BASE_DIR / "predictions_log.csv"
KEY = ["Date", "HomeTeam", "AwayTeam"]


def fetch_results() -> pd.DataFrame:
    """FBref'ten oynanmış maçların skorlarını çeker. Takım adları CSV'deki adlara çevrilir."""
    fb = sd.FBref("TUR-Süper Lig", seasons=SEASON)
    schedule = fb.read_schedule().reset_index()
    played = schedule.dropna(subset=["score"]).copy()

    def parse_score(s: str) -> tuple[int, int] | None:
        m = re.match(r"\s*(\d+)\D+(\d+)", str(s))
        return (int(m.group(1)), int(m.group(2))) if m else None

    scores = played["score"].map(parse_score)
    played = played[scores.notna()].copy()
    played["FTHG"] = scores[scores.notna()].map(lambda t: t[0]).to_numpy()
    played["FTAG"] = scores[scores.notna()].map(lambda t: t[1]).to_numpy()

    return pd.DataFrame({
        "Date": pd.to_datetime(played["date"]).dt.strftime("%Y-%m-%d").to_numpy(),
        "HomeTeam": played["home_team"].map(lambda n: NAME_MAP.get(n, n)).to_numpy(),
        "AwayTeam": played["away_team"].map(lambda n: NAME_MAP.get(n, n)).to_numpy(),
        "FTHG": played["FTHG"].to_numpy(),
        "FTAG": played["FTAG"].to_numpy(),
    })


def logloss(probs: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, None))))


def main() -> None:
    if not LOG_PATH.exists():
        print("predictions_log.csv yok. Önce log_predictions.py çalıştır.")
        return

    log = pd.read_csv(LOG_PATH)
    results = fetch_results()

    merged = log.merge(results, on=KEY, how="inner")
    if merged.empty:
        print("Kayıtlı tahminlerle eşleşen oynanmış maç yok.")
        return

    y = np.where(merged["FTHG"] > merged["FTAG"], 0,
                np.where(merged["FTHG"] == merged["FTAG"], 1, 2))
    model_p = merged[["p_home", "p_draw", "p_away"]].to_numpy()
    base_p = merged[["b_home", "b_draw", "b_away"]].to_numpy()

    print(f"Skorlanan maç: {len(merged)}")
    print(f"  model    log_loss={logloss(model_p, y):.4f}")
    print(f"  baseline log_loss={logloss(base_p, y):.4f}")

    cols = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "p_home", "p_draw", "p_away"]
    print("\n", merged[cols].to_string(index=False))


if __name__ == "__main__":
    main()