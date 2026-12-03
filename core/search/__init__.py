"""Подбор параметров фильтров (переборы, оптимизация) — без новых формул.

    ifk_search.py — коррекция ИФК (r_k, β_k) по максимуму ОСШ;
    reg_search.py — λ Тихонова и K Винера по максимуму ОСШ.
"""

from .ifk_search import IFKResult, optimize_ifk
from .reg_search import RegResult, optimize_reg

__all__ = ["IFKResult", "optimize_ifk", "RegResult", "optimize_reg"]
