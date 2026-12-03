"""Общая часть фильтров Тихонова и Винера (регуляризованная инверсия).

Методика (лист Илья-22-09-26-сравнение.xmcd, переписанный для одномерного
сигнала)
--------
Оба фильтра — это инверсия H со «штрафом», который не даёт фильтру
бесконечно усиливать гармоники, где спектр сигнала мал:

1. Во временной области (матричная запись):
       G = Hᵀ·(H·Hᵀ + λ·L·Lᵀ)⁻¹,    y = x·G,
   L — матрица регуляризатора:
       Тихонов — циклический лапласиан со строкой [−1, 2, −1] (tikhonov.py),
       Винер   — единичная матрица L = I, параметр обозначается K (wiener.py).
   При λ → 0 получается обычный ИФ: G → H⁻¹.

2. В частотной области (H и L — циркулянты, ДПФ их диагонализует):
       W(m) = conj(P(m)) / (|P(m)|² + λ·p(m)),
   P(m) — спектр опорного сигнала, p(m) = |L(m)|² — спектр мощности
   регуляризатора (Тихонов: (2 − 2cos(2πm/N))², Винер: 1).
   Это ровно формула листа W = conj(H)/(|H|² + λ|L|²)·G.
   Связь с матричной записью: y = x·G ⇔ Y(m) = X(m)·W(m)·exp(i2π·m/N),
   где X, Y — ДПФ входа и выхода. Множитель exp(i2πm/N) — циклический
   сдвиг на один отсчёт: из-за вида H (последняя строка — сигнал) импульс
   на выходе стоит на отсчёте N−1, а не 0. Это проверяется в тестах.

3. ОСШ на выходе — по формулам листа:
       ‖W‖²  = (1/N)·Σ_m |W(m)|²            — норма ЧХ фильтра,
       Pш    = σ²·‖W‖²                     — мощность шума на выходе,
       Pс    = s_вых²(N−1)                 — квадрат выхода без шума на
                                             отсчёте N−1 (там стоит импульс),
       q     = Pс / Pш.
   Подставляя W(m), получаем закрытый вид (его и считает snr_curve):
       s_вых(N−1) = (1/N)·Σ_m |P|² / (|P|² + λp),
       ‖W‖²       = (1/N)·Σ_m |P|² / (|P|² + λp)².
   Формула видит только точку N−1 и шум; искажение формы импульса
   (смещение) она не учитывает. Поэтому с ОСШ ИФ/ИФК, у которых смещения
   нет, она напрямую не сравнима.
"""

import numpy as np

from .signal_model import circulant_H, spectrum


def snr_curve(power_spectrum, penalty, sigma, lam):
    """Пункт 3: ОСШ q = s_вых²(N−1) / (σ²·‖W‖²) для одного или многих λ.

    power_spectrum — |P(m)|², penalty — p(m), lam — число или массив.
    Возвращает массив q той же длины, что lam.
    """
    m2 = np.asarray(power_spectrum, dtype=float)
    p = np.asarray(penalty, dtype=float)
    N = len(m2)
    lam = np.atleast_1d(np.asarray(lam, dtype=float))[:, None]
    # знаменатель W(m): |P|² + λ·p
    d = m2[None, :] + lam * p[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        gain = np.where(d > 0, m2[None, :] / d, 0.0)         # |P|²/(|P|²+λp)
        w2 = np.where(d > 0, m2[None, :] / d ** 2, 0.0)      # |W(m)|²
    s_out = np.sum(gain, axis=1) / N            # s_вых(N−1)
    p_noise = sigma ** 2 * np.sum(w2, axis=1) / N   # Pш = σ²·‖W‖²
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(p_noise > 0, s_out ** 2 / p_noise, 0.0)


class RegularizedFilter:
    """Фильтр G = Hᵀ(HHᵀ + λ·LLᵀ)⁻¹ по опорному сигналу s.

    Конкретный регуляризатор задают наследники (TikhonovFilter, WienerFilter)
    двумя методами — в частотной и во временной области:
        penalty_spectrum(N) — p(m) = |L(m)|²,
        penalty_matrix(N)   — L·Lᵀ.
    """

    name = ""          # «Тихонов» / «Винер»
    param_name = ""    # «λ» / «K»

    def __init__(self, s, param):
        self.s = np.asarray(s, dtype=float)
        self.N = len(self.s)
        self.param = float(param)

    # --- регуляризатор (задают наследники) ---

    @staticmethod
    def penalty_spectrum(N):
        raise NotImplementedError

    @staticmethod
    def penalty_matrix(N):
        raise NotImplementedError

    # --- формулы фильтра ---

    def matrix(self):
        """Пункт 1: G = Hᵀ·(H·Hᵀ + λ·L·Lᵀ)⁻¹."""
        H = circulant_H(self.s)
        return H.T @ np.linalg.inv(H @ H.T + self.param * self.penalty_matrix(self.N))

    def output(self, x):
        """Выход фильтра y = x·G."""
        return np.asarray(x, dtype=float) @ self.matrix()

    def frequency_response(self):
        """Пункт 2: W(m) = conj(P(m)) / (|P(m)|² + λ·p(m))."""
        P = spectrum(self.s)
        d = np.abs(P) ** 2 + self.param * self.penalty_spectrum(self.N)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(d > 0, np.conj(P) / d, 0.0)

    def snr(self, sigma):
        """Пункт 3: ОСШ на выходе по формулам листа."""
        return float(self.snr_for(self.s, sigma, self.param)[0])

    @classmethod
    def snr_for(cls, s, sigma, params):
        """ОСШ сразу для массива значений параметра (для подбора λ, K)."""
        power = np.abs(spectrum(s)) ** 2
        return snr_curve(power, cls.penalty_spectrum(len(power)), sigma, params)
