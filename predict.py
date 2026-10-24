"""Maç tahmini: python predict.py

Ev sahibi ve deplasmanı numara veya isimle seç.
Komut satırından doğrudan da kullanılabilir: python predict.py "Galatasaray" "Besiktas"
"""
from __future__ import annotations

import difflib
import sys

from rich import box
from rich.columns import Columns
from rich.console import Console
from rich.prompt import Prompt
from rich.table import Table

from fanalyze.config import DECAY_XI, N_SIMULATIONS, RIDGE
from fanalyze.data import all_teams, load_matches, split_played
from fanalyze.model import fit, outcome_probs
from fanalyze.predict import simulate_match

console = Console()
TABLE_BOX = box.ROUNDED

_TR = str.maketrans("ıİşŞğĞüÜöÖçÇ", "iIsSgGuUoOcC")


def _norm(text: str) -> str:
    return text.translate(_TR).lower().replace(".", "").replace(" ", "")


def _find_team(raw: str, teams: list[str]) -> tuple[str | None, list[str]]:
    """Tek bir takım bulunursa (takım, []) döner; değilse (None, adaylar)."""
    key = _norm(raw)
    exact = [t for t in teams if _norm(t) == key]
    if exact:
        return exact[0], []
    contains = [t for t in teams if key and key in _norm(t)]
    if len(contains) == 1:
        return contains[0], []
    if contains:
        return None, contains
    close = difflib.get_close_matches(key, [_norm(t) for t in teams], n=3, cutoff=0.6)
    return None, [t for t in teams if _norm(t) in close]


def _show_teams(teams: list[str]) -> None:
    items = [f"[cyan]{i:>2}[/cyan] {t}" for i, t in enumerate(teams, start=1)]
    console.print(Columns(items, equal=True, expand=False, column_first=True))


def _pick_team(label: str, teams: list[str]) -> str | None:
    while True:
        raw = Prompt.ask(f"{label} (numara ya da isim, boş = iptal)", console=console).strip()
        if not raw:
            return None
        if raw.isdigit():
            n = int(raw)
            if 1 <= n <= len(teams):
                return teams[n - 1]
            console.print(f"[yellow]1 ile {len(teams)} arasında bir numara yaz.[/yellow]")
            continue
        team, candidates = _find_team(raw, teams)
        if team:
            return team
        if candidates:
            console.print(f"[yellow]Bunlardan birini mi kastettin: {', '.join(candidates)}[/yellow]")
        else:
            console.print("[red]Bulunamadı.[/red]")


def _resolve_arg(name: str, teams: list[str]) -> str | None:
    team, candidates = _find_team(name, teams)
    if team:
        return team
    hint = f" Bunlardan biri mi: {', '.join(candidates)}" if candidates else ""
    console.print(f"[red]'{name}' bulunamadı.{hint}[/red]")
    return None


def _print_prediction(model, home: str, away: str) -> None:
    pred = simulate_match(model, home, away)

    console.rule(style="dim")
    console.print(f"\n[bold]{pred.home}[/bold] - [bold]{pred.away}[/bold]")
    console.print(f"Beklenen gol: {pred.exp_home:.2f} - {pred.exp_away:.2f}   "
                  f"({N_SIMULATIONS:,} simülasyon)\n")

    probs = Table(title="Olasılıklar", title_justify="left", box=TABLE_BOX)
    probs.add_column("Ev", justify="right")
    probs.add_column("Beraberlik", justify="right")
    probs.add_column("Deplasman", justify="right")
    probs.add_column("2.5 üstü", justify="right")
    probs.add_row(f"{pred.p_home:.1%}", f"{pred.p_draw:.1%}",
                  f"{pred.p_away:.1%}", f"{pred.p_over_25:.1%}")

    scores = Table(title="En olası skorlar", title_justify="left", box=TABLE_BOX)
    scores.add_column("Skor")
    for score, _ in pred.top_scores:
        scores.add_column(score, justify="center")
    scores.add_row("Olasılık", *[f"{p:.1%}" for _, p in pred.top_scores])

    side = Table.grid(padding=(0, 4))
    side.add_column()
    side.add_column()
    side.add_row(probs, scores)
    console.print(side)
    console.print()


def _print_vs_all(model, teams: list[str], team: str) -> None:
    """Seçilen takımın her rakibe karşı ev sahibi ve deplasman olasılıkları (analitik)."""
    rows = []
    for opp in teams:
        if opp == team:
            continue
        lam_t, lam_o = model.expected_goals(team, opp)
        h_w, h_d, h_l = outcome_probs(lam_t, lam_o)
        lam_o2, lam_t2 = model.expected_goals(opp, team)
        a_l, a_d, a_w = outcome_probs(lam_o2, lam_t2)
        rows.append((opp, h_w, h_d, h_l, a_w, a_d, a_l))

    rows.sort(key=lambda r: (r[1] + r[4]), reverse=True)

    table = Table(title=f"{team} - tüm rakipler", title_justify="left", box=TABLE_BOX)
    table.add_column("Rakip")
    for col in ("Ev G", "Ev B", "Ev M", "Dep G", "Dep B", "Dep M"):
        table.add_column(col, justify="right")
    for opp, hw, hd, hl, aw, ad, al in rows:
        table.add_row(opp, f"{hw:.1%}", f"{hd:.1%}", f"{hl:.1%}",
                      f"{aw:.1%}", f"{ad:.1%}", f"{al:.1%}")
    console.rule(style="dim")
    console.print(f"\n[bold]{team}[/bold] takımının rakiplerine göre olasılıkları")
    console.print("[dim]Ev G/B/M: takım ev sahibiyken galibiyet/beraberlik/mağlubiyet. "
                  "Dep: takım deplasmandayken.[/dim]\n")
    console.print(table)
    console.print()


def main() -> None:
    matches = load_matches()
    played, _ = split_played(matches)
    teams = all_teams(matches)
    model = fit(played, teams, DECAY_XI, RIDGE)

    args = sys.argv[1:]
    if len(args) == 2:
        home = _resolve_arg(args[0], teams)
        away = _resolve_arg(args[1], teams) if home else None
        if home is None or away is None:
            return
        _print_prediction(model, home, away)
        return
    if len(args) == 1:
        team = _resolve_arg(args[0], teams)
        if team:
            _print_vs_all(model, teams, team)
        return

    console.print("[bold]1[/bold] İki takım tahmini")
    console.print("[bold]2[/bold] Bir takımın tüm rakiplere karşı olasılıkları")
    mode = Prompt.ask("Seçim", choices=["1", "2"], default="1", console=console)
    _show_teams(teams)

    if mode == "2":
        team = _pick_team("Takım", teams)
        if team:
            _print_vs_all(model, teams, team)
        return

    home = _pick_team("Ev sahibi", teams)
    if home is None:
        return
    away = _pick_team("Deplasman", teams)
    if away is None:
        return
    if home == away:
        console.print("[red]İki takım aynı olamaz.[/red]")
        return
    _print_prediction(model, home, away)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        console.print("\n[dim]Çıkıldı.[/dim]")