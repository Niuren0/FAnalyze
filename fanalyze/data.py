"""CSV verisini yükleme ve oynanmış/oynanmamış maç ayrımı."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import MARKET_COLS, data_files

KEEP_COLUMNS = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", *MARKET_COLS]


def _read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, encoding="utf-8", usecols=lambda c: c in KEEP_COLUMNS)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1", usecols=lambda c: c in KEEP_COLUMNS)


def load_matches(paths: list[Path] | None = None) -> pd.DataFrame:
    """Tüm sezonları tek tabloda, tarihe göre sıralı döndürür. Sezon adı dosya adından gelir."""
    frames = []
    for path in paths or data_files():
        df = _read_csv(path)
        df["Season"] = path.stem
        frames.append(df)

    matches = pd.concat(frames, ignore_index=True)
    matches["Date"] = pd.to_datetime(matches["Date"], dayfirst=True)
    return matches.sort_values("Date").reset_index(drop=True)


def split_played(matches: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    played = matches.dropna(subset=["FTHG", "FTAG"]).copy()
    played[["FTHG", "FTAG"]] = played[["FTHG", "FTAG"]].astype(int)
    upcoming = matches[matches["FTHG"].isna()].copy()
    return played, upcoming


def all_teams(matches: pd.DataFrame) -> list[str]:
    return sorted(set(matches["HomeTeam"]) | set(matches["AwayTeam"]))
