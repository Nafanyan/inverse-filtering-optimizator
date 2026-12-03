"""Фильтр Тихонова.

Методика
--------
Общие формулы — в regularized.py. Фильтр Тихонова отличается только
регуляризатором L — это циклический лапласиан (вторая разность):

    строка L: [2, −1, 0, …, 0, −1]   (то есть (L·v)[n] = 2v[n] − v[n−1] − v[n+1]),
    L — циркулянт, сдвиги этой строки.

Тогда
    G    = Hᵀ·(H·Hᵀ + λ·L·Lᵀ)⁻¹,        y = x·G;
    W(m) = conj(P(m)) / (|P(m)|² + λ·p(m)),
    p(m) = |L(m)|² = (2 − 2·cos(2π·m/N))².

Смысл: штраф растёт с частотой (на m = 0 он равен нулю, на m = N/2 — 16),
поэтому фильтр подавляет высокочастотный шум и почти не трогает
низкочастотную часть. Параметр λ > 0 задаёт силу регуляризации:
λ → 0 — обычный ИФ, большие λ — сильное сглаживание.
"""

import numpy as np

from .regularized import RegularizedFilter


class TikhonovFilter(RegularizedFilter):
    """Фильтр Тихонова с параметром λ по опорному сигналу s."""

    name = "Тихонов"
    param_name = "λ"

    @staticmethod
    def penalty_spectrum(N):
        """p(m) = |L(m)|² = (2 − 2cos(2πm/N))² — спектр мощности лапласиана."""
        m = np.arange(N)
        return (2.0 - 2.0 * np.cos(2.0 * np.pi * m / N)) ** 2

    @staticmethod
    def laplacian(N):
        """Циклический лапласиан L: строка [2, −1, 0, …, 0, −1] и её сдвиги."""
        row = np.zeros(N)
        row[0], row[1], row[-1] = 2.0, -1.0, -1.0
        return np.array([np.roll(row, i) for i in range(N)])

    @classmethod
    def penalty_matrix(cls, N):
        """L·Lᵀ для формулы G = Hᵀ(HHᵀ + λ·LLᵀ)⁻¹."""
        L = cls.laplacian(N)
        return L @ L.T
