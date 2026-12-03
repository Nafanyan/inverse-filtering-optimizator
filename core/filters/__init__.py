"""Научная часть: формулы фильтров по методике.

    signal_model.py       — сигнал, матрица H, спектр, МЧХ, шум;
    inverse.py            — ИФ (InverseFilter);
    corrected_inverse.py  — ИФК (CorrectedInverseFilter);
    regularized.py        — общие формулы Тихонова и Винера;
    tikhonov.py           — фильтр Тихонова (TikhonovFilter);
    wiener.py             — фильтр Винера (WienerFilter).

Подбор параметров (перебор, оптимизация) — в пакете core.search,
файлы и сводный расчёт — в core.io_files и core.pipeline.
"""

from .corrected_inverse import CorrectedInverseFilter
from .inverse import InverseFilter
from .tikhonov import TikhonovFilter
from .wiener import WienerFilter

__all__ = ["InverseFilter", "CorrectedInverseFilter",
           "TikhonovFilter", "WienerFilter"]
