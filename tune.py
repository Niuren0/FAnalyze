"""Ayar taraması: python tune.py. Sadece doğrulama pencerelerini kullanır."""
from __future__ import annotations

from rich.console import Console

from fanalyze.config import RIDGE_GRID, XI_GRID
from fanalyze.data import all_teams, load_matches, split_played
from fanalyze.tuning import validation_grid

console = Console()


def main() -> None:
    matches = load_matches()
    played, _ = split_played(matches)
    teams = all_teams(matches)

    grid = validation_grid(played, teams)
    console.print("Doğrulama sonuçları, en iyi 10:")
    console.print(grid.head(10).round(5).to_string(index=False))

    best = grid.iloc[0]
    xi, ridge = float(best["xi"]), float(best["ridge"])
    console.print(f"\nSeçilen: DECAY_XI={xi}  RIDGE={ridge}")
    console.print("fanalyze/config.py içindeki değerleri elle güncelle.")

    if xi in (XI_GRID[0], XI_GRID[-1]) or ridge in (RIDGE_GRID[0], RIDGE_GRID[-1]):
        console.print("UYARI: seçilen değer grid'in kenarında, aralığı genişletmeyi düşün.")


if __name__ == "__main__":
    main()