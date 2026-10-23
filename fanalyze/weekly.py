"""Haftalık rutin: CSV kontrolü, fikstür yenileme, tahmin kaydı, skorlama."""
from __future__ import annotations

import pandas as pd

from .config import CURRENT_SEASON_FILE, DECAY_XI, FIXTURES_PATH, RIDGE
from .data import all_teams, load_matches, split_played
from .evaluate import base_rates
from .fbref import load_schedule, split_schedule
from .logbook import record_predictions, score_logged
from .model import fit

_YES = {"e", "evet", "y", "yes"}
_NO = {"h", "hayir", "hayır", "n", "no"}


def ask(question: str) -> bool:
    while True:
        answer = input(f"{question} (e/h): ").strip().lower()
        if answer in _YES:
            return True
        if answer in _NO:
            return False
        print("Lütfen e veya h yaz.")


def _print_new_predictions(new: pd.DataFrame) -> None:
    if new.empty:
        print("  Yeni kaydedilecek maç yok.")
        return
    print(f"  {len(new)} maç kaydedildi:")
    for r in new.itertuples(index=False):
        print(f"  {r.Date}  {r.HomeTeam:>14} - {r.AwayTeam:<14} "
            f"Ev {r.p_home:.1%}  Ber {r.p_draw:.1%}  Dep {r.p_away:.1%}")


def _print_scores(summary: dict) -> None:
    merged = summary["matches"]
    print(f"  Skorlanan maç: {len(merged)}")
    print(f"  model    log_loss={summary['model_logloss']:.4f}  brier={summary['model_brier']:.4f}")
    print(f"  baseline log_loss={summary['baseline_logloss']:.4f}  brier={summary['baseline_brier']:.4f}")
    print()
    for r in merged.itertuples(index=False):
        print(f"  {r.Date}  {r.HomeTeam:>14} {r.FTHG}-{r.FTAG} {r.AwayTeam:<14} "
            f"model Ev {r.p_home:.1%} Ber {r.p_draw:.1%} Dep {r.p_away:.1%}")


def main() -> None:
    print("=== Haftalık rutin ===\n")

    if not ask(f"{CURRENT_SEASON_FILE} dosyasını football-data.co.uk'dan güncelledin mi?"):
        print("Eski veriyle devam etmek, son sonuçları bilmeyen bir modelle tahmin üretir.")
        if not ask("Yine de devam edilsin mi?"):
            print("Çıkıldı. CSV'yi güncelleyip tekrar çalıştır.")
            return

    matches = load_matches()
    played, _ = split_played(matches)
    teams = all_teams(matches)
    print(f"\nVeri: {len(played)} oynanmış maç, {len(teams)} takım.")

    model = fit(played, teams, DECAY_XI, RIDGE)
    base = base_rates(played)

    print("\n[1/3] FBref'ten fikstür ve skorlar alınıyor (Chrome açılabilir)...")
    try:
        schedule = load_schedule(refresh=True)
    except Exception as exc:  # ağ ya da tarayıcı hatası: rutini durdur, sessizce bozma
        print(f"FBref'ten veri alınamadı: {exc}")
        print("Tahmin kaydı ve skorlama atlandı. Bağlantıyı kontrol edip tekrar çalıştır.")
        return

    fixtures, results = split_schedule(schedule)
    out = fixtures.copy()
    out["Date"] = pd.to_datetime(out["Date"]).dt.strftime("%d/%m/%Y")
    FIXTURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(FIXTURES_PATH, index=False, encoding="utf-8")
    print(f"  Fikstür: {len(fixtures)} oynanmamış maç, {len(results)} oynanmış maç bulundu.")

    print("\n[2/3] Tahminler kaydediliyor (sadece kaydı olmayan, bugün ve sonrası maçlar)...")
    new, unknown = record_predictions(model, fixtures, base)
    _print_new_predictions(new)
    if unknown:
        print("  Model bu takımları tanımıyor, atlandı:", unknown)
        print("  names.py içindeki NAME_MAP'e ekle.")

    print("\n[3/3] Kayıtlı tahminler skorlanıyor...")
    summary = score_logged(results)
    if summary is None:
        print("  Henüz oynanmış ve kayıtlı maç yok.")
    else:
        _print_scores(summary)

    print("\nBitti. predictions_log.csv dosyasını yedeklemeyi unutma.")


if __name__ == "__main__":
    main()
