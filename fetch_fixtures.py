from __future__ import annotations

import pandas as pd
import soccerdata as sd

from config import BASE_DIR, DATA_FILES
from data import all_teams, load_matches

SEASON = "2026-2027"

# FBref adı -> CSV'deki ad
NAME_MAP = {
    "Başakşehir": "Buyuksehyr",
    "Beşiktaş": "Besiktas",
    "Fenerbahçe": "Fenerbahce",
    "Göztepe": "Goztep",
    "Gençlerbirliği": "Genclerbirligi",
    "Karagümrük": "Karagumruk",
    "Kasımpaşa": "Kasimpasa",
    "Eyüpspor": "Eyupspor",
    "Ankaragücü": "Ankaragucu",
    "Adana Demirspor": "Ad. Demirspor",
    "Erzurum BB": "Erzurumspor",
    "Yeni Çorumspor": "Corum",
}


def main() -> None:
    known = set(all_teams(load_matches(DATA_FILES)))

    fb = sd.FBref("TUR-Süper Lig", seasons=SEASON)
    schedule = fb.read_schedule().reset_index()
    upcoming = schedule[schedule["score"].isna()].copy()
    print(f"Oynanmamış maç: {len(upcoming)}")

    unknown: set[str] = set()

    def map_name(name: str) -> str:
        mapped = NAME_MAP.get(name, name)
        if mapped not in known:
            unknown.add(name)
        return mapped

    out = pd.DataFrame({
        "Date": pd.to_datetime(upcoming["date"]).dt.strftime("%d/%m/%Y"),
        "HomeTeam": upcoming["home_team"].map(map_name),
        "AwayTeam": upcoming["away_team"].map(map_name),
    })

    if unknown:
        print("CSV'de karşılığı olmayan adlar:", sorted(unknown))
    else:
        print("Tüm takım adları eşleşti.")

    out.to_csv(BASE_DIR / "fixtures.csv", index=False, encoding="utf-8")
    print(f"{len(out)} maç fixtures.csv dosyasına yazıldı.")


if __name__ == "__main__":
    main()