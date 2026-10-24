"""Güncel takım gücü tablosu ve geriye dönük piyasa karşılaştırması: python report.py

Not: geriye dönük sonuç, ayar seçiminde kullanılmış bir dönemi içerir.
Bunu performans kanıtı olarak değil, durum özeti olarak oku.
"""
from __future__ import annotations

import pandas as pd
from rich import box
from rich.console import Console
from rich.table import Table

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

console = Console()
TABLE_BOX = box.ROUNDED


def _ratings_table(rows: pd.DataFrame, start_rank: int) -> Table:
    table = Table(box=TABLE_BOX, title_justify="left")
    table.add_column("Sıra", justify="right")
    table.add_column("Takım")
    table.add_column("Hücum", justify="right")
    table.add_column("Savunma", justify="right")
    table.add_column("Net", justify="right")
    for offset, r in enumerate(rows.itertuples(index=False)):
        table.add_row(str(start_rank + offset), r.takim,
                      f"{r.hucum:+.3f}", f"{r.savunma:+.3f}", f"{r.net:+.3f}")
    return table


def ratings_tables(model) -> tuple[Table, Table]:
    ratings = pd.DataFrame({
        "takim": model.teams,
        "hucum": model.attack,
        "savunma": model.defence,
    })
    ratings["net"] = ratings["hucum"] + ratings["savunma"]
    ratings = ratings.sort_values("net", ascending=False).reset_index(drop=True)

    half = (len(ratings) + 1) // 2
    left = _ratings_table(ratings.iloc[:half], 1)
    right = _ratings_table(ratings.iloc[half:], half + 1)
    return left, right


def comparison_table(model_p, base_p, market_p, y, n: int) -> Table:
    table = Table(title=f"Geriye dönük ({TEST_FROM} →), {n} maç",
                  title_justify="left", box=TABLE_BOX)
    table.add_column("Kaynak")
    table.add_column("log_loss", justify="right")
    table.add_column("brier", justify="right")
    for name, p in (("model", model_p), ("baseline", base_p), ("piyasa", market_p)):
        table.add_row(name, f"{log_loss(p, y):.4f}", f"{brier(p, y):.4f}")
    return table


def main() -> None:
    matches = load_matches()
    played, _ = split_played(matches)
    teams = all_teams(matches)

    console.print(f"Oynanmış maç: {len(played)} | Piyasa: {', '.join(MARKET_COLS)}\n")
    model = fit(played, teams, DECAY_XI, RIDGE)
    console.print(f"Baseline: {model.baseline:.3f}  Ev sahibi avantajı: {model.home_adv:.3f}")

    preds = walk_forward(played, teams, DECAY_XI, RIDGE, TEST_FROM)
    joined = join_market(preds, played)
    y = joined["y"].to_numpy(dtype=int)
    model_p = joined[["m0", "m1", "m2"]].to_numpy()
    base_p = joined[["b0", "b1", "b2"]].to_numpy()
    market_p = market_probs(joined)

    left, right = ratings_tables(model)
    comp = comparison_table(model_p, base_p, market_p, y, len(joined))

    layout = Table.grid(padding=(0, 3))
    layout.add_column()
    layout.add_column()
    layout.add_column()
    layout.add_row(left, right, comp)
    console.print(layout)

    diff, (lo, hi) = paired_bootstrap(
        per_match_logloss(model_p, y), per_match_logloss(market_p, y)
    )
    console.print(f"\nModel - piyasa log loss farkı: [bold]{diff:+.4f}[/bold]  "
                  f"%95 CI [{lo:+.4f}, {hi:+.4f}]")


if __name__ == "__main__":
    main()