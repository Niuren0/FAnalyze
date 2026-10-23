from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from model import PoissonModel


@dataclass(frozen=True)
class MatchPrediction:
    home: str
    away: str
    exp_home: float
    exp_away: float
    p_home: float
    p_draw: float
    p_away: float
    p_over_25: float
    top_scores: list[tuple[str, float]]


def predict_match(
    model: PoissonModel,
    home: str,
    away: str,
    n_sims: int,
    seed: int,
    top_k: int = 5,
) -> MatchPrediction:
    lam_home, lam_away = model.expected_goals(home, away)

    rng = np.random.default_rng(seed)
    goals_home = rng.poisson(lam_home, n_sims)
    goals_away = rng.poisson(lam_away, n_sims)

    p_home = np.mean(goals_home > goals_away)
    p_draw = np.mean(goals_home == goals_away)
    p_away = np.mean(goals_home < goals_away)
    p_over = np.mean(goals_home + goals_away > 2)

    encoded = goals_home * 100 + goals_away
    values, counts = np.unique(encoded, return_counts=True)
    order = np.argsort(counts)[::-1][:top_k]
    top_scores = [
        (f"{v // 100}-{v % 100}", c / n_sims)
        for v, c in zip(values[order], counts[order])
    ]

    return MatchPrediction(
        home=home,
        away=away,
        exp_home=lam_home,
        exp_away=lam_away,
        p_home=float(p_home),
        p_draw=float(p_draw),
        p_away=float(p_away),
        p_over_25=float(p_over),
        top_scores=top_scores,
    )