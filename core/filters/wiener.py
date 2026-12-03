"""Фильтр Винера.

Методика
--------
Общие формулы — в regularized.py. Фильтр Винера — частный случай фильтра
Тихонова с единичным регуляризатором L = I; параметр обозначается K:

    G    = Hᵀ·(H·Hᵀ + K·I)⁻¹,          y = x·G;
    W(m) = conj(P(m)) / (|P(m)|² + K),   p(m) = 1.

Смысл: K — отношение мощности шума к мощности сигнала (в предположении
белого шума и белого сигнала). Штраф одинаков на всех частотах: гармоники,
где |P(m)|² ≪ K, подавляются, где |P(m)|² ≫ K — инвертируются как в ИФ.
K → 0 — обычный ИФ; K → ∞ — W ∝ conj(P), т. е. согласованный фильтр
(ОСШ стремится к Σs²/σ²).
"""

import numpy as np

from .regularized import RegularizedFilter


class WienerFilter(RegularizedFilter):
    """Фильтр Винера с параметром K по опорному сигналу s."""

    name = "Винер"
    param_name = "K"

    @staticmethod
    def penalty_spectrum(N):
        """p(m) = 1 на всех частотах (L = I)."""
        return np.ones(N)

    @staticmethod
    def penalty_matrix(N):
        """L·Lᵀ = I."""
        return np.eye(N)
