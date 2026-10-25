"""Bahis oranlarından marjı (overround) çıkarma yöntemleri.

Her fonksiyon (n, 3) boyutunda ondalık oran matrisi alır, (n, 3) olasılık döndürür.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq


def multiplicative(odds: np.ndarray) -> np.ndarray:
    inv = 1.0 / odds
    return inv / inv.sum(axis=1, keepdims=True)


def power(odds: np.ndarray) -> np.ndarray:
    """p_i = pi_i^k, toplam 1 olacak şekilde k bulunur."""
    pi = 1.0 / odds
    out = np.empty_like(pi)
    for r in range(len(pi)):
        f = lambda k, row=pi[r]: np.sum(row ** k) - 1.0
        k = brentq(f, 1.0, 5.0)
        out[r] = pi[r] ** k
    return out


def shin(odds: np.ndarray) -> np.ndarray:
    """Shin (1993): içeriden bilgi oranı z ile düzeltme."""
    pi = 1.0 / odds
    out = np.empty_like(pi)
    for r in range(len(pi)):
        row = pi[r]
        total = row.sum()

        def probs(z: float) -> np.ndarray:
            return (np.sqrt(z * z + 4 * (1 - z) * row * row / total) - z) / (2 * (1 - z))

        z = brentq(lambda z: probs(z).sum() - 1.0, 0.0, 0.5)
        out[r] = probs(z)
    return out


METHODS = {"multiplicative": multiplicative, "power": power, "shin": shin}