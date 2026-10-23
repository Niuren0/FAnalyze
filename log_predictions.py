from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from config import BASE_DIR, DATA_FILES, DECAY_XI, RIDGE
from data import all_teams, load_matches, split_played_upcoming
from model import fit, outcome_probs

FIXTURES_PATH = BASE_DIR / "fixtures.csv"
LOG_PATH = BASE_DIR / "predictions_log.csv"
KEY = ["Date", "HomeTeam", "AwayTeam"]


def baseline_probs(played: pd.DataFrame) -> tuple[float, float, float]:
    y = np.where(played["FTHG"] > played["FTAG"], 0,
                np.where(played["FTHG"] == played["FTAG"], 1, 2))
    freq = np.bincount(y, minlength=3) / len(y)
    return float(freq[0]), float(freq[1]), float(freq[2])


def main() -> None:
    matches = load_matches(DATA_FILES)
    played, _ = split_played_upcoming(matches)
    teams = all_teams(matches)

    model = fit(played, teams, DECAY_XI, RIDGE)
    b_home, b_draw, b_away = baseline_probs(played)

    fixtures = pd.read_csv(FIXTURES_PATH)
    fixtures["Date"] = pd.to_datetime(fixtures["Date"], dayfirst=True)

    # Sadece bugün ve sonrasındaki maçlar: geçmiş maçın tahmini artık kayıt sayılmaz
    today = pd.Timestamp(datetime.now().date())
    fixtures = fixtures[fixtures["Date"] >= today].copy()
    fixtures["Date"] = fixtures["Date"].dt.strftime("%Y-%m-%d")

    if LOG_PATH.exists():
        log = pd.read_csv(LOG_PATH)
        existing = set(map(tuple, log[KEY].astype(str).to_numpy()))
    else:
        log = pd.DataFrame()
        existing = set()

    logged_at = datetime.now().isoformat(timespec="seconds")
    rows = []
    skipped_unknown = []

    for row in fixtures.itertuples(index=False):
        if (row.Date, row.HomeTeam, row.AwayTeam) in existing:
            continue
        try:
            lam_h, lam_a = model.expected_goals(row.HomeTeam, row.AwayTeam)
        except ValueError:
            skipped_unknown.append((row.HomeTeam, row.AwayTeam))
            continue

        p_home, p_draw, p_away = outcome_probs(lam_h, lam_a)
        rows.append({
            "logged_at": logged_at,
            "Date": row.Date,
            "HomeTeam": row.HomeTeam,
            "AwayTeam": row.AwayTeam,
            "exp_home": round(lam_h, 4),
            "exp_away": round(lam_a, 4),
            "p_home": round(p_home, 4),
            "p_draw": round(p_draw, 4),
            "p_away": round(p_away, 4),
            "b_home": round(b_home, 4),
            "b_draw": round(b_draw, 4),
            "b_away": round(b_away, 4),
            "decay_xi": DECAY_XI,
            "ridge": RIDGE,
        })

    if skipped_unknown:
        print("Model takım listesinde olmayan maçlar atlandı:", skipped_unknown)

    if not rows:
        print("Yeni kaydedilecek maç yok.")
        return

    new = pd.DataFrame(rows)
    out = pd.concat([log, new], ignore_index=True) if not log.empty else new
    out.to_csv(LOG_PATH, index=False, encoding="utf-8")
    print(f"{len(new)} tahmin kaydedildi -> {LOG_PATH}")


if __name__ == "__main__":
    main()