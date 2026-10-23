"""Ayar taraması. Seçim YALNIZCA TUNE_WINDOWS üzerinde yapılır, test penceresine bakılmaz."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from .config import RIDGE_GRID, TUNE_WINDOWS, XI_GRID
from .evaluate import log_loss, walk_forward


def validation_grid(played: pd.DataFrame, teams: list[str]) -> pd.DataFrame:
    """Her (xi, ridge) için pencerelerdeki log loss ve maç sayısına göre ağırlıklı ortalama."""
    rows = []
    for xi, ridge in itertools.product(XI_GRID, RIDGE_GRID):
        losses, counts = [], []
        for start, end in TUNE_WINDOWS:
            preds = walk_forward(played, teams, xi, ridge, start, end)
            if preds.empty:
                raise ValueError(f"{start} - {end} penceresinde tahmin üretilemedi.")
            y = preds["y"].to_numpy(dtype=int)
            losses.append(log_loss(preds[["m0", "m1", "m2"]].to_numpy(), y))
            counts.append(len(preds))

        row = {"xi": xi, "ridge": ridge}
        for i, loss in enumerate(losses, start=1):
            row[f"pencere{i}"] = loss
        row["ort"] = float(np.average(losses, weights=counts))
        rows.append(row)

    return pd.DataFrame(rows).sort_values("ort").reset_index(drop=True)
