from __future__ import annotations

import numpy as np
import pandas as pd

from config import MARKET_COLS, MIN_TRAIN_MATCHES
from model import fit, outcome_probs


def _outcome(fthg: int, ftag: int) -> int:
    """0 = ev sahibi, 1 = beraberlik, 2 = deplasman."""
    return 0 if fthg > ftag else (1 if fthg == ftag else 2)


def market_probs(df: pd.DataFrame) -> np.ndarray:
    """Kapanış oranlarından marjı çıkarılmış (oranların ters toplamına göre normalize) olasılıklar."""
    inv = 1.0 / df[list(MARKET_COLS)].to_numpy(dtype=float)
    return inv / inv.sum(axis=1, keepdims=True)


def walk_forward_predictions(
    played: pd.DataFrame,
    teams: list[str],
    xi: float,
    ridge: float,
    test_from: str,
) -> pd.DataFrame:
    """Her maç için model ve baseline olasılıklarını, o maçtan ÖNCEKİ verilerle üretir."""
    test = played[played["Date"] >= pd.Timestamp(test_from)]
    rows = []

    for day in sorted(test["Date"].unique()):
        train = played[played["Date"] < day]
        if len(train) < MIN_TRAIN_MATCHES:
            continue

        model = fit(train, teams, xi, ridge)
        base = np.bincount(
            [_outcome(h, a) for h, a in zip(train["FTHG"], train["FTAG"])], minlength=3
        ) / len(train)

        for idx, row in test[test["Date"] == day].iterrows():
            lam_h, lam_a = model.expected_goals(row.HomeTeam, row.AwayTeam)
            p = outcome_probs(lam_h, lam_a)
            rows.append({
                "idx": idx,
                "y": _outcome(row.FTHG, row.FTAG),
                "m0": p[0], "m1": p[1], "m2": p[2],
                "b0": base[0], "b1": base[1], "b2": base[2],
            })

    return pd.DataFrame(rows).set_index("idx")


def _metrics(probs: np.ndarray, y: np.ndarray) -> dict[str, float]:
    p_true = probs[np.arange(len(y)), y]
    onehot = np.eye(3)[y]
    return {
        "log_loss": float(-np.mean(np.log(np.clip(p_true, 1e-12, None)))),
        "brier": float(np.mean(np.sum((probs - onehot) ** 2, axis=1))),
    }


def compare(played: pd.DataFrame, preds: pd.DataFrame) -> dict:
    """Model, baseline ve piyasayı aynı maç kümesinde karşılaştırır (piyasa oranı olan maçlar)."""
    joined = (
        preds.join(played[list(MARKET_COLS)], how="inner")
        .dropna(subset=list(MARKET_COLS))
    )
    y = joined["y"].to_numpy(dtype=int)
    idx = np.arange(len(y))

    model_p = joined[["m0", "m1", "m2"]].to_numpy()
    base_p = joined[["b0", "b1", "b2"]].to_numpy()
    market_p = market_probs(joined)

    return {
        "matches": len(joined),
        "model": _metrics(model_p, y),
        "baseline": _metrics(base_p, y),
        "market": _metrics(market_p, y),
        "per_match_ll": {
            "model": -np.log(np.clip(model_p[idx, y], 1e-12, None)),
            "market": -np.log(np.clip(market_p[idx, y], 1e-12, None)),
        },
    }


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
