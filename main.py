from __future__ import annotations

import pandas as pd

from config import (
    BASE_DIR,
    DATA_FILES,
    DECAY_XI,
    MARKET_COLS,
    N_SIMULATIONS,
    RANDOM_SEED,
    RIDGE,
    TEST_FROM,
)
from data import all_teams, load_matches, split_played_upcoming
from evaluate import compare, paired_bootstrap, walk_forward_predictions
from model import fit
from simulate import predict_match


def print_ratings(model) -> None:
    ratings = pd.DataFrame({
        "takim": model.teams,
        "hucum": model.attack,
        "savunma": model.defence,
    })
    ratings["net"] = ratings["hucum"] + ratings["savunma"]
    print(f"\nBaseline: {model.baseline:.3f}  Ev sahibi avantajı: {model.home_adv:.3f}")
    print(ratings.sort_values("net", ascending=False).round(3).to_string(index=False))


def print_prediction(pred) -> None:
    print(f"\n{pred.home} - {pred.away}")
    print(f"  Beklenen gol: {pred.exp_home:.2f} - {pred.exp_away:.2f}")
    print(f"  Ev {pred.p_home:.1%} | Ber {pred.p_draw:.1%} | Dep {pred.p_away:.1%}")
    print(f"  2.5 üstü: {pred.p_over_25:.1%}")
    print("  En olası skorlar: " + ", ".join(f"{s} ({p:.1%})" for s, p in pred.top_scores))


def print_market_coverage(played: pd.DataFrame) -> None:
    has_odds = played[list(MARKET_COLS)].notna().all(axis=1)
    coverage = pd.DataFrame({
        "oranli": has_odds.groupby(played["Season"]).sum(),
        "toplam": played.groupby("Season").size(),
    })
    print(f"\nPiyasa oranı dolulukları ({', '.join(MARKET_COLS)}):")
    print(coverage.to_string())


def main() -> None:
    matches = load_matches(DATA_FILES)
    played, upcoming = split_played_upcoming(matches)
    teams = all_teams(matches)

    print(f"Toplam maç: {len(matches)} | Oynanan: {len(played)} | Oynanmamış: {len(upcoming)}")
    print_market_coverage(played)

    # 1. Modelin tüm geçmiş verilerle eğitilmesi
    model = fit(played, teams, DECAY_XI, RIDGE)
    print_ratings(model)

    # ==========================================
    # MANUEL MAÇ TAHMİNİ EKLEMESİ
    # ==========================================
    print("\n--- ÖZEL MAÇ TAHMİNİ ---")

    ev_sahibi = "Galatasaray" 
    deplasman = "Fenerbahce"
    
    try:
        ozel_tahmin = predict_match(model, ev_sahibi, deplasman, N_SIMULATIONS, RANDOM_SEED)
        print_prediction(ozel_tahmin)
    except ValueError:
        print(f"HATA: '{ev_sahibi}' veya '{deplasman}' takımı bulunamadı. Lütfen CSV'deki isimleri kontrol edin.")
    # ==========================================

    print("\n--- Yaklaşan maç tahminleri (fixtures.csv) ---")
    fixtures = pd.read_csv(BASE_DIR / "fixtures.csv")
    print(f"Fikstür maç sayısı: {len(fixtures)}")
    for row in fixtures.head(10).itertuples(index=False):
        print(f"\n[{row.Date}]")
        pred = predict_match(model, row.HomeTeam, row.AwayTeam, N_SIMULATIONS, RANDOM_SEED)
        print_prediction(pred)

    print(f"\n--- Geriye dönük karşılaştırma ({TEST_FROM}) ---")
    preds = walk_forward_predictions(played, teams, DECAY_XI, RIDGE, TEST_FROM)
    result = compare(played, preds)
    print(f"  maç sayısı: {result['matches']}")
    for name in ("model", "baseline", "market"):
        m = result[name]
        print(f"  {name:9s} log_loss={m['log_loss']:.4f}  brier={m['brier']:.4f}")

    ll = result["per_match_ll"]
    diff, (lo, hi) = paired_bootstrap(ll["model"], ll["market"])
    print(f"  model - market log loss farkı: {diff:+.4f}  %95 CI [{lo:+.4f}, {hi:+.4f}]")


if __name__ == "__main__":
    main()