"""Güncel takım gücü tablosu ve geriye dönük karşılaştırma: python report.py

Not: geriye dönük sonuç, ayar seçiminde kullanılmış bir dönemi içerir.
Bunu performans kanıtı olarak değil, durum özeti olarak oku.
"""
from __future__ import annotations

import pandas as pd

from fanalyze.config import DECAY_XI, MARKET_COLS, RIDGE, TEST_FROM
from fanalyze.data import all_teams, load_matches, split_played
from fanalyze.evaluate import (
    brier,
    join_market,
    log_loss,
    market_probs,
    paired_bootstrap,
    per_match_logloss,
    walk_forward,
)
from fanalyze.model import fit


def print_ratings(model) -> None:
    ratings = pd.DataFrame({
        "takim": model.teams,
        "hucum": model.attack,
        "savunma": model.defence,
    })
    ratings["net"] = ratings["hucum"] + ratings["savunma"]
    print(f"Baseline: {model.baseline:.3f}  Ev sahibi avantajı: {model.home_adv:.3f}")
    print(ratings.sort_values("net", ascending=False).round(3).to_string(index=False))


def main() -> None:
    matches = load_matches()
    played, _ = split_played(matches)
    teams = all_teams(matches)

    print(f"Oynanmış maç: {len(played)} | Piyasa: {', '.join(MARKET_COLS)}\n")
    model = fit(played, teams, DECAY_XI, RIDGE)
    print_ratings(model)

    print(f"\n--- Geriye dönük karşılaştırma ({TEST_FROM} →) ---")
    preds = walk_forward(played, teams, DECAY_XI, RIDGE, TEST_FROM)
    joined = join_market(preds, played)
    y = joined["y"].to_numpy(dtype=int)

    model_p = joined[["m0", "m1", "m2"]].to_numpy()
    base_p = joined[["b0", "b1", "b2"]].to_numpy()
    market_p = market_probs(joined)

    print(f"  maç sayısı: {len(joined)}")
    for name, p in (("model", model_p), ("baseline", base_p), ("market", market_p)):
        print(f"  {name:9s} log_loss={log_loss(p, y):.4f}  brier={brier(p, y):.4f}")

    diff, (lo, hi) = paired_bootstrap(
        per_match_logloss(model_p, y), per_match_logloss(market_p, y)
    )
    print(f"  model - market log loss farkı: {diff:+.4f}  %95 CI [{lo:+.4f}, {hi:+.4f}]")


if __name__ == "__main__":
    main()
