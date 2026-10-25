"""Walk-forward tahmin, piyasa karşılaştırması ve metrikler.

Walk-forward: her test günü için model, o günden ÖNCE oynanan maçlarla eğitilir.
Gelecek veri sızıntısı olmaz.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import MARKET_COLS, MIN_TRAIN_MATCHES
from .market_norm import shin
from .model import fit, outcome_probs

PRED_COLUMNS = ["idx", "y", "m0", "m1", "m2", "b0", "b1", "b2"]


def outcome_array(df: pd.DataFrame) -> np.ndarray:
    """0 = ev sahibi, 1 = beraberlik, 2 = deplasman."""
    return np.where(df["FTHG"] > df["FTAG"], 0,
                    np.where(df["FTHG"] == df["FTAG"], 1, 2))


def base_rates(played: pd.DataFrame) -> np.ndarray:
    """Sadece lig geneli sonuç oranları (naif referans)."""
    return np.bincount(outcome_array(played), minlength=3) / len(played)


def walk_forward(
    played: pd.DataFrame,
    teams: list[str],
    xi: float,
    ridge: float,
    start: str,
    end: str | None = None,
) -> pd.DataFrame:
    """[start, end) aralığındaki her maç için model ve baseline olasılıklarını döndürür.

    end None ise start'tan sonraki tüm maçlar. end verilirse veri de end'den önce kesilir.
    """
    pool = played if end is None else played[played["Date"] < pd.Timestamp(end)]
    test = pool[pool["Date"] >= pd.Timestamp(start)]
    rows = []

    for day in sorted(test["Date"].unique()):
        train = pool[pool["Date"] < day]
        if len(train) < MIN_TRAIN_MATCHES:
            continue

        model = fit(train, teams, xi, ridge)
        base = base_rates(train)

        for idx, row in test[test["Date"] == day].iterrows():
            lam_h, lam_a = model.expected_goals(row.HomeTeam, row.AwayTeam)
            p = outcome_probs(lam_h, lam_a)
            rows.append({
                "idx": idx,
                "y": int(outcome_array(pd.DataFrame([row]))[0]),
                "m0": p[0], "m1": p[1], "m2": p[2],
                "b0": base[0], "b1": base[1], "b2": base[2],
            })

    return pd.DataFrame(rows, columns=PRED_COLUMNS).set_index("idx")


def market_probs(df: pd.DataFrame) -> np.ndarray:
    """Kapanış oranlarından marjı (Shin yöntemiyle) çıkarılmış olasılıklar."""
    return shin(df[list(MARKET_COLS)].to_numpy(dtype=float))


def join_market(preds: pd.DataFrame, played: pd.DataFrame) -> pd.DataFrame:
    """Tahminleri piyasa oranı olan maçlarla eşleştirir."""
    return (
        preds.join(played[list(MARKET_COLS)], how="inner")
        .dropna(subset=list(MARKET_COLS))
    )


def log_loss(probs: np.ndarray, y: np.ndarray) -> float:
    p_true = probs[np.arange(len(y)), y]
    return float(-np.mean(np.log(np.clip(p_true, 1e-12, None))))


def per_match_logloss(probs: np.ndarray, y: np.ndarray) -> np.ndarray:
    p_true = probs[np.arange(len(y)), y]
    return -np.log(np.clip(p_true, 1e-12, None))


def brier(probs: np.ndarray, y: np.ndarray) -> float:
    onehot = np.eye(3)[y]
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def paired_bootstrap(
    a: np.ndarray, b: np.ndarray, n_boot: int = 10_000, seed: int = 42
) -> tuple[float, tuple[float, float]]:
    """mean(a - b) ve %95 güven aralığı. Aralık 0'ı içermiyorsa fark anlamlı."""
    rng = np.random.default_rng(seed)
    diff = a - b
    n = len(diff)
    means = np.array([diff[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), (float(lo), float(hi))