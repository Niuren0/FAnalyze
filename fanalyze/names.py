"""FBref takım adlarını football-data CSV'lerindeki adlara çevirir."""
from __future__ import annotations

NAME_MAP: dict[str, str] = {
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


def to_csv_name(name: str) -> str:
    return NAME_MAP.get(name, name)
