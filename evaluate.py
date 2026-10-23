from __future__ import annotations

import numpy as np
import pandas as pd

from config import MIN_TRAIN_MATCHES
from model import fit, outcome_probs


def _outcomes(df: pd.DataFrame) -> np.ndarray:
    """0 = ev sahibi, 1 = beraberlik, 2 = deplasman."""
    return np.where(df["FTHG"] > df["FTAG"], 0,
                    np.where(df["FTHG"] == df["FTAG"], 1, 2))


def walk_forward(
    played: pd.DataFrame,
    teams: list[str],
    xi: float,
    ridge: float,
    test_from: str,
) -> dict[str, float]:
    """
    Her test günü için, o günden ÖNCE oynanan maçlarla model eğitir ve
    o günkü maçları tahmin eder. Gelecek veri sızıntısı olmaz.
    """
    test = played[played["Date"] >= pd.Timestamp(test_from)]

    model_ll, base_ll = [], []
    model_bs, base_bs = [], []

    for day in sorted(test["Date"].unique()):
        train = played[played["Date"] < day]
        if len(train) < MIN_TRAIN_MATCHES:
            continue
        todays = test[test["Date"] == day]

        model = fit(train, teams, xi, ridge)
        base_freq = np.bincount(_outcomes(train), minlength=3) / len(train)

        for row in todays.itertuples(index=False):
            lam_h, lam_a = model.expected_goals(row.HomeTeam, row.AwayTeam)
            p = np.array(outcome_probs(lam_h, lam_a))

            y = _outcomes(pd.DataFrame([{"FTHG": row.FTHG, "FTAG": row.FTAG}]))[0]
            onehot = np.eye(3)[y]

            model_ll.append(-np.log(max(p[y], 1e-12)))
            base_ll.append(-np.log(base_freq[y]))
            model_bs.append(np.sum((p - onehot) ** 2))
            base_bs.append(np.sum((base_freq - onehot) ** 2))

    n = len(model_ll)
    if n == 0:
        raise ValueError(f"{test_from} tarihinden sonra değerlendirilecek maç yok.")

    return {
        "matches": n,
        "log_loss_model": float(np.mean(model_ll)),
        "log_loss_baseline": float(np.mean(base_ll)),
        "brier_model": float(np.mean(model_bs)),
        "brier_baseline": float(np.mean(base_bs)),
    }