"""Maç tahmini: Monte Carlo simülasyonu (skor dağılımı ve en olası skorlar için)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import N_SIMULATIONS, RANDOM_SEED
from .model import PoissonModel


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


def simulate_match(
    model: PoissonModel,
    home: str,
    away: str,
    n_sims: int = N_SIMULATIONS,
    seed: int = RANDOM_SEED,
    top_k: int = 5,
) -> MatchPrediction:
    lam_home, lam_away = model.expected_goals(home, away)

    rng = np.random.default_rng(seed)
    goals_home = rng.poisson(lam_home, n_sims)
    goals_away = rng.poisson(lam_away, n_sims)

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
        p_home=float(np.mean(goals_home > goals_away)),
        p_draw=float(np.mean(goals_home == goals_away)),
        p_away=float(np.mean(goals_home < goals_away)),
        p_over_25=float(np.mean(goals_home + goals_away > 2)),
        top_scores=top_scores,
    )


def format_prediction(pred: MatchPrediction) -> str:
    scores = ", ".join(f"{s} ({p:.1%})" for s, p in pred.top_scores)
    return (
        f"{pred.home} - {pred.away}\n"
        f"  Beklenen gol: {pred.exp_home:.2f} - {pred.exp_away:.2f}\n"
        f"  Ev {pred.p_home:.1%} | Ber {pred.p_draw:.1%} | Dep {pred.p_away:.1%}\n"
        f"  2.5 üstü: {pred.p_over_25:.1%}\n"
        f"  En olası skorlar: {scores}"
    )
