"""Подбор λ (Тихонов) или K (Винер) по максимуму ОСШ.

Инфраструктурная часть: формула ОСШ — в core/filters/regularized.py,
здесь только поиск максимума. Сетка по lg λ с шагом 0.02, затем уточнение
золотым сечением. Оптимум от σ не зависит (σ² входит в q множителем).
"""

from dataclasses import dataclass

import numpy as np

from ..filters.signal_model import db, spectrum

# Плато: параметры с q ≥ q_max·(1 − REG_PLATEAU) считаются одинаково хорошими
REG_PLATEAU = 1e-6


@dataclass
class RegResult:
    name: str = ""
    param_name: str = ""
    param: float = 0.0
    q: float = 0.0
    q_db: float = float("-inf")
    edge: str = ""        # "", "low" или "high" — оптимум на границе поиска


def reg_search_range(s):
    """Диапазон поиска lg λ: от 10⁻¹⁸ до 10⁸ средней мощности спектра."""
    m = np.abs(spectrum(s)) ** 2
    center = np.log10(max(float(np.mean(m)), 1e-300))
    return center - 18.0, center + 8.0


def optimize_reg(s, sigma, filter_cls):
    """filter_cls — TikhonovFilter или WienerFilter. Возвращает RegResult."""
    s = np.asarray(s, dtype=float)
    lo, hi = reg_search_range(s)
    u = np.arange(lo, hi + 1e-9, 0.02)
    q = filter_cls.snr_for(s, sigma, 10.0 ** u)
    i = int(np.argmax(q))
    a, b = u[max(i - 1, 0)], u[min(i + 1, len(u) - 1)]
    f = lambda x: float(filter_cls.snr_for(s, sigma, 10.0 ** x)[0])
    gr = (np.sqrt(5) - 1) / 2
    c, d = b - gr * (b - a), a + gr * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(80):
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = f(d)
    x_opt = (a + b) / 2
    q_max = max(f(x_opt), float(q[i]))
    # на плато (q почти не меняется) берём наименьший параметр, дающий
    # q ≥ q_max·(1 − 1e-6): ОСШ то же, а выход не уходит в масштаб 1/λ
    thr = q_max * (1 - REG_PLATEAU)
    ok = q >= thr
    j = int(np.argmax(ok))
    x = u[j] if ok.any() else x_opt
    if ok.any() and j > 0:
        a, b = u[j - 1], u[j]
        for _ in range(60):
            mid = (a + b) / 2
            if f(mid) >= thr:
                b = mid
            else:
                a = mid
        x = b
    res = RegResult()
    res.name = filter_cls.name
    res.param_name = filter_cls.param_name
    res.param = float(10.0 ** x)
    res.q = f(x)
    res.q_db = db(res.q)
    res.edge = ("high" if q[-1] >= thr else
                "low" if ok.any() and j == 0 else "")
    return res
