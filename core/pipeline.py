"""Сводный расчёт для окна программы: собрать фильтры и пропустить через них вход.

Здесь нет формул — только вызовы классов из core.filters и поиска из
core.search. Все фильтры собираются по опорному сигналу s без шума,
на вход подаётся x (проверочный или опорный сигнал + шум).
"""

from .filters import (CorrectedInverseFilter, InverseFilter, TikhonovFilter,
                      WienerFilter)
from .filters.signal_model import spectrum_zeros
from .search import optimize_ifk

INPUT_NAME = "Вход фильтров (сигнал + шум)"


def run_mode1(s, sigma, k_cor, x, lam, K, progress=None, should_cancel=None):
    """Оптимизация коррекции ИФК по опорному сигналу s; Тихонов и Винер —
    с заданными λ и K. Затем фильтры применяются к входу x.
    None — расчёт отменён."""
    ifk = optimize_ifk(s, sigma, k_cor, progress, should_cancel)
    if ifk is None:
        return None
    out = apply_filters(s, sigma, ifk, lam, K, x)
    out["k_cor"] = k_cor
    return out


def apply_filters(s, sigma, ifk, lam, K, x):
    """Готовые фильтры (по опорному s) применяются к входу x — без
    оптимизации. ОСШ считаются по s и σ, от x не зависят.

    ifk — IFKResult (коррекции [(r_k, β_k)]). Для несуществующего фильтра
    (вырожденная матрица) выход и ОСШ — None.
    """
    f_if = InverseFilter(s)
    f_ifk = None if ifk.singular else CorrectedInverseFilter(s, ifk.corrections)
    if f_ifk is not None and f_ifk.singular:
        f_ifk = None
    f_tik = TikhonovFilter(s, lam)
    f_win = WienerFilter(s, K)

    outputs = {INPUT_NAME: x}
    outputs["ИФ"] = None if f_if.singular else f_if.output(x)
    outputs["ИФК"] = None if f_ifk is None else f_ifk.output(x)
    outputs["Тихонов"] = f_tik.output(x)
    outputs["Винер"] = f_win.output(x)
    return dict(ifk=ifk, outputs=outputs, lam=lam, K=K,
                q_if=None if f_if.singular else f_if.snr(sigma),
                q_ifk=None if f_ifk is None else f_ifk.snr(sigma),
                q_tik=f_tik.snr(sigma),
                q_win=f_win.snr(sigma),
                zeros=spectrum_zeros(s))
