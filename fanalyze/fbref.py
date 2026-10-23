"""FBref'ten fikstür ve skor çekme. Sadece burada soccerdata kullanılır."""
from __future__ import annotations

import re

import pandas as pd

from .config import FBREF_LEAGUE, FBREF_SEASON
from .names import to_csv_name

_SCORE_RE = re.compile(r"\s*(\d+)\D+(\d+)")


def load_schedule(refresh: bool = True) -> pd.DataFrame:
    """Sezon fikstürü ve skorları. refresh=False ise önbellekten okur (Chrome yine açılır)."""
    import soccerdata as sd  # ağır bağımlılık, sadece gerektiğinde yüklenir

    fb = sd.FBref(FBREF_LEAGUE, seasons=FBREF_SEASON)
    return fb.read_schedule(force_cache=not refresh).reset_index()


def _parse_score(value) -> tuple[int, int] | None:
    if not isinstance(value, str):
        return None
    m = _SCORE_RE.match(value)
    return (int(m.group(1)), int(m.group(2))) if m else None


def split_schedule(schedule: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(fikstür, sonuçlar) döndürür. Takım adları CSV'deki adlara çevrilmiş olur.

    fikstür: Date, HomeTeam, AwayTeam (oynanmamış maçlar)
    sonuçlar: Date, HomeTeam, AwayTeam, FTHG, FTAG (oynanmış maçlar)
    """
    scores = schedule["score"].map(_parse_score)
    played_mask = scores.notna()

    base = pd.DataFrame({
        "Date": pd.to_datetime(schedule["date"]).dt.strftime("%Y-%m-%d"),
        "HomeTeam": schedule["home_team"].map(to_csv_name),
        "AwayTeam": schedule["away_team"].map(to_csv_name),
    })

    fixtures = base[~played_mask].reset_index(drop=True)

    results = base[played_mask].reset_index(drop=True)
    played_scores = scores[played_mask].reset_index(drop=True)
    results["FTHG"] = [s[0] for s in played_scores]
    results["FTAG"] = [s[1] for s in played_scores]

    return fixtures, results
