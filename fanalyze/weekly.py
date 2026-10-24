"""Haftalık rutin: CSV kontrolü, fikstür yenileme, tahmin kaydı, skorlama."""
from __future__ import annotations

import pandas as pd
from rich.console import Console
from rich.prompt import Prompt
from rich.table import Table

from .config import CURRENT_SEASON_FILE, DECAY_XI, FIXTURES_PATH, RIDGE
from .data import all_teams, load_matches, split_played
from .evaluate import base_rates
from .fbref import load_schedule, split_schedule
from .logbook import record_predictions, score_logged
from .model import fit

console = Console()

_YES = {"e", "evet", "y", "yes"}
_NO = {"h", "hayir", "hayır", "n", "no"}


def ask(question: str) -> bool:
    while True:
        answer = Prompt.ask(f"[bold cyan]{question}[/bold cyan] [dim](e/h)[/dim]", console=console)
        answer = answer.strip().lower()
        if answer in _YES:
            return True
        if answer in _NO:
            return False
        console.print("[yellow]Lütfen e veya h yaz.[/yellow]")


def _print_new_predictions(new: pd.DataFrame) -> None:
    if new.empty:
        console.print("  [dim]Yeni kaydedilecek maç yok.[/dim]")
        return
    table = Table(title=f"{len(new)} yeni tahmin", title_justify="left")
    table.add_column("Tarih")
    table.add_column("Ev sahibi")
    table.add_column("Deplasman")
    for col in ("Ev", "Beraberlik", "Deplasman %"):
        table.add_column(col, justify="right")
    for r in new.itertuples(index=False):
        table.add_row(r.Date, r.HomeTeam, r.AwayTeam,
                    f"{r.p_home:.1%}", f"{r.p_draw:.1%}", f"{r.p_away:.1%}")
    console.print(table)


def _print_scores(summary: dict) -> None:
    merged = summary["matches"]

    metrics = Table(title=f"Skorlanan maç: {len(merged)}", title_justify="left")
    metrics.add_column("Model")
    metrics.add_column("log_loss", justify="right")
    metrics.add_column("brier", justify="right")
    metrics.add_row("model", f"{summary['model_logloss']:.4f}", f"{summary['model_brier']:.4f}")
    metrics.add_row("baseline", f"{summary['baseline_logloss']:.4f}", f"{summary['baseline_brier']:.4f}")
    console.print(metrics)

    table = Table(title="Maç sonuçları ve tahminler", title_justify="left")
    table.add_column("Tarih")
    table.add_column("Ev sahibi")
    table.add_column("Skor", justify="center")
    table.add_column("Deplasman")
    for col in ("Ev", "Ber", "Dep"):
        table.add_column(col, justify="right")
    for r in merged.itertuples(index=False):
        table.add_row(r.Date, r.HomeTeam, f"{r.FTHG}-{r.FTAG}", r.AwayTeam,
                    f"{r.p_home:.1%}", f"{r.p_draw:.1%}", f"{r.p_away:.1%}")
    console.print(table)


def main() -> None:
    console.print("=== Haftalık rutin ===\n")

    if not ask(f"{CURRENT_SEASON_FILE} dosyasını football-data.co.uk'dan güncelledin mi?"):
        console.print("Eski veriyle devam etmek, son sonuçları bilmeyen bir modelle tahmin üretir.")
        if not ask("Yine de devam edilsin mi?"):
            console.print("Çıkıldı. CSV'yi güncelleyip tekrar çalıştır.")
            return

    matches = load_matches()
    played, _ = split_played(matches)
    teams = all_teams(matches)
    console.print(f"\nVeri: {len(played)} oynanmış maç, {len(teams)} takım.")

    model = fit(played, teams, DECAY_XI, RIDGE)
    base = base_rates(played)

    console.print("\n[1/3] FBref'ten fikstür ve skorlar alınıyor (Chrome açılabilir)...")
    try:
        schedule = load_schedule(refresh=True)
    except Exception as exc:  # ağ ya da tarayıcı hatası: rutini durdur, sessizce bozma
        console.print(f"FBref'ten veri alınamadı: {exc}")
        console.print("Tahmin kaydı ve skorlama atlandı. Bağlantıyı kontrol edip tekrar çalıştır.")
        return

    fixtures, results = split_schedule(schedule)
    out = fixtures.copy()
    out["Date"] = pd.to_datetime(out["Date"]).dt.strftime("%d/%m/%Y")
    FIXTURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(FIXTURES_PATH, index=False, encoding="utf-8")
    console.print(f"  Fikstür: {len(fixtures)} oynanmamış maç, {len(results)} oynanmış maç bulundu.")

    console.print("\n[2/3] Tahminler kaydediliyor (sadece kaydı olmayan, bugün ve sonrası maçlar)...")
    new, unknown = record_predictions(model, fixtures, base)
    _print_new_predictions(new)
    if unknown:
        console.print("  Model bu takımları tanımıyor, atlandı:", unknown)
        console.print("  names.py içindeki NAME_MAP'e ekle.")

    console.print("\n[3/3] Kayıtlı tahminler skorlanıyor...")
    summary = score_logged(results)
    if summary is None:
        console.print("  Henüz oynanmış ve kayıtlı maç yok.")
    else:
        _print_scores(summary)

    console.print("\n[bold green]Bitti.[/bold green] predictions_log.csv dosyasını yedeklemeyi unutma.")


if __name__ == "__main__":
    main()