from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson


@dataclass(frozen=True)
class PoissonModel:
    """
    log(λ_home) = baseline + home_adv + attack[home] - defence[away]
    log(λ_away) = baseline + attack[away] - defence[home]

    attack > 0  → takım hücumda güçlü, daha çok gol atar.
    defence > 0 → takım savunmada güçlü, rakibin gol beklentisini düşürür.
    """
    teams: tuple[str, ...]
    attack: np.ndarray
    defence: np.ndarray
    baseline: float
    home_adv: float

    def expected_goals(self, home: str, away: str) -> tuple[float, float]:
        i = self.teams.index(home)
        j = self.teams.index(away)
        lam_home = np.exp(self.baseline + self.home_adv + self.attack[i] - self.defence[j])
        lam_away = np.exp(self.baseline + self.attack[j] - self.defence[i])
        return float(lam_home), float(lam_away)


def _time_weights(dates: pd.Series, xi: float) -> np.ndarray:
    days_ago = (dates.max() - dates).dt.days.to_numpy()
    return np.exp(-xi * days_ago)


def fit(matches: pd.DataFrame, teams: list[str], xi: float, ridge: float) -> PoissonModel:
    if matches.empty:
        raise ValueError("Eğitim verisi boş.")

    idx = {team: k for k, team in enumerate(teams)}
    n = len(teams)

    h = matches["HomeTeam"].map(idx).to_numpy()
    a = matches["AwayTeam"].map(idx).to_numpy()
    y_home = matches["FTHG"].to_numpy(dtype=float)
    y_away = matches["FTAG"].to_numpy(dtype=float)
    w = _time_weights(matches["Date"], xi)

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        att = theta[:n]
        dfn = theta[n:2 * n]
        mu = theta[2 * n]
        home = theta[2 * n + 1]

        eta_h = mu + home + att[h] - dfn[a]
        eta_a = mu + att[a] - dfn[h]
        lam_h = np.exp(eta_h)
        lam_a = np.exp(eta_a)

        nll = np.sum(w * ((lam_h - y_home * eta_h) + (lam_a - y_away * eta_a)))
        loss = nll + ridge * (np.sum(att ** 2) + np.sum(dfn ** 2))

        gh = w * (lam_h - y_home)
        ga = w * (lam_a - y_away)

        g_att = np.zeros(n)
        g_def = np.zeros(n)
        np.add.at(g_att, h, gh)
        np.add.at(g_att, a, ga)
        np.add.at(g_def, a, -gh)
        np.add.at(g_def, h, -ga)
        g_att += 2 * ridge * att
        g_def += 2 * ridge * dfn

        g_mu = gh.sum() + ga.sum()
        g_home = gh.sum()

        grad = np.concatenate([g_att, g_def, [g_mu, g_home]])
        return loss, grad

    mean_goals = max(np.mean(np.concatenate([y_home, y_away])), 0.1)
    theta0 = np.zeros(2 * n + 2)
    theta0[2 * n] = np.log(mean_goals)

    result = minimize(objective, theta0, jac=True, method="L-BFGS-B")
    if not result.success:
        warnings.warn(f"Optimizasyon tam yakınsamadı: {result.message}")

    theta = result.x
    return PoissonModel(
        teams=tuple(teams),
        attack=theta[:n].copy(),
        defence=theta[n:2 * n].copy(),
        baseline=float(theta[2 * n]),
        home_adv=float(theta[2 * n + 1]),
    )


def outcome_probs(lam_home: float, lam_away: float, max_goals: int = 10) -> tuple[float, float, float]:
    """Analitik 1X2 olasılıkları: (ev sahibi kazanır, beraberlik, deplasman kazanır)."""
    k = np.arange(max_goals + 1)
    grid = np.outer(poisson.pmf(k, lam_home), poisson.pmf(k, lam_away))
    p_home = np.tril(grid, -1).sum()
    p_draw = np.trace(grid)
    p_away = np.triu(grid, 1).sum()
    return float(p_home), float(p_draw), float(p_away)