"""İleriye dönük tahmin kaydı.

Kural: bir maçın ilk kaydı asla değiştirilmez. Zaman damgası, tahminin maçtan
önce yapıldığını gösterir. Aynı maç ikinci kez kaydedilmez.
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from .config import LOG_PATH
from .evaluate import brier, log_loss
from .model import PoissonModel, outcome_probs

KEY = ["Date", "HomeTeam", "AwayTeam"]
LOG_COLUMNS = [
    "logged_at", "Date", "HomeTeam", "AwayTeam",
    "exp_home", "exp_away", "p_home", "p_draw", "p_away",
    "b_home", "b_draw", "b_away",
]


def read_log() -> pd.DataFrame:
    if LOG_PATH.exists():
        return pd.read_csv(LOG_PATH, dtype={"Date": str})
    return pd.DataFrame(columns=LOG_COLUMNS)


def record_predictions(
    model: PoissonModel,
    fixtures: pd.DataFrame,
    base: np.ndarray,
    today: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, list[tuple[str, str]]]:
    """Bugün ve sonrasındaki, kaydı olmayan maçların tahminini yazar.

    Dönüş: (yeni eklenen satırlar, modelin tanımadığı takım çiftleri)
    """
    log = read_log()
    existing = set(map(tuple, log[KEY].astype(str).to_numpy())) if not log.empty else set()

    today = today or pd.Timestamp(datetime.now().date())
    upcoming = fixtures[pd.to_datetime(fixtures["Date"]) >= today]

    logged_at = datetime.now().isoformat(timespec="seconds")
    rows, unknown = [], []

    for row in upcoming.itertuples(index=False):
        if (row.Date, row.HomeTeam, row.AwayTeam) in existing:
            continue
        try:
            lam_h, lam_a = model.expected_goals(row.HomeTeam, row.AwayTeam)
        except ValueError:
            unknown.append((row.HomeTeam, row.AwayTeam))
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
            "b_home": round(float(base[0]), 4),
            "b_draw": round(float(base[1]), 4),
            "b_away": round(float(base[2]), 4),
        })

    new = pd.DataFrame(rows, columns=LOG_COLUMNS)
    if not new.empty:
        out = pd.concat([log, new], ignore_index=True) if not log.empty else new
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(LOG_PATH, index=False, encoding="utf-8")
    return new, unknown


def score_logged(results: pd.DataFrame) -> dict | None:
    """Kayıtlı tahminleri oynanmış maç sonuçlarıyla eşleştirip metrik üretir."""
    log = read_log()
    if log.empty or results.empty:
        return None

    merged = log.merge(results[KEY + ["FTHG", "FTAG"]], on=KEY, how="inner")
    if merged.empty:
        return None

    y = np.where(merged["FTHG"] > merged["FTAG"], 0,
                 np.where(merged["FTHG"] == merged["FTAG"], 1, 2))
    model_p = merged[["p_home", "p_draw", "p_away"]].to_numpy()
    base_p = merged[["b_home", "b_draw", "b_away"]].to_numpy()

    return {
        "matches": merged,
        "y": y,
        "model_logloss": log_loss(model_p, y),
        "model_brier": brier(model_p, y),
        "baseline_logloss": log_loss(base_p, y),
        "baseline_brier": brier(base_p, y),
    }
