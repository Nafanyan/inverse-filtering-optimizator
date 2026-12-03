"""Подбор коррекции ИФК (r_k, β_k), k = 0 … Kкор−1, по максимуму ОСШ.

Это вычислительная (инфраструктурная) часть: сами формулы ИФК — в
core/filters/corrected_inverse.py, здесь только поиск лучших параметров.

Критерий. Для ИФК q = N/(σ²·‖H_k⁻¹‖²_F) (см. inverse.py, пункт 6), поэтому
максимум q — то же, что минимум ‖H_k⁻¹‖²_F; σ на положение оптимума не влияет.

Алгоритм. Каждая добавка β в элемент (k, c) — одноранговое изменение H, и
при заданном столбце c оптимальная β находится в закрытом виде (формула
Шермана–Моррисона, _best_for_row), а все N столбцов проверяются за O(N²).
Жадно добавляем коррекции по строкам 0…Kкор−1, затем покоординатно
уточняем — снимаем коррекцию строки k и заново выбираем для неё лучшие
(c, β), пока ОСШ растёт. Чтобы не застрять в локальном оптимуме — несколько
стартов: при малом N^Kкор перебираются все наборы позиций (как полный
перебор в программе Олеси), иначе случайные старты в пределах времени.
Найденный столбец c переводится в частоту r = (N − c) mod N.
"""

from dataclasses import dataclass, field
from itertools import product
import time

import numpy as np

from ..filters.corrected_inverse import CorrectedInverseFilter
from ..filters.signal_model import COND_SINGULAR, circulant_H, db, is_singular

# Ограничение |β|: при |1 − tγ| → 0 оптимальная β уходит в бесконечность
BETA_MAX_REL = 1e6
# Сколько проходов покоординатного уточнения делать
MAX_PASSES = 2000
# Перебор всех наборов позиций, если их не больше стольких (N^Kкор)
EXHAUSTIVE_LIMIT = 5000
# Стартов β на каждый набор позиций при переборе и проходов спуска для них
BETA_STARTS = 3
FIXED_PASSES = 300
# Случайные перезапуски, когда наборов позиций слишком много
MIN_RESTARTS = 3
MAX_RESTARTS = 40
RESTART_BUDGET_S = 20.0
# Диапазон стартовых β (в долях max|s|), как стартовая сетка ±10 у Олеси
BETA_START_RANGE = 10.0


@dataclass
class IFKResult:
    corrections: list = field(default_factory=list)   # [(r_k, β_k)]
    q: float = 0.0
    q_db: float = float("-inf")
    singular: bool = True
    passes: int = 0
    message: str = ""


def optimize_ifk(s, sigma, k_cor, progress=None, should_cancel=None):
    """Оптимальные (r_k, β_k), k = 0…Kкор−1, по максимуму ОСШ ИФК.

    Возвращает IFKResult или None, если расчёт отменён.
    """
    s = np.asarray(s, dtype=float)
    N = len(s)
    if not (1 <= k_cor <= N - 1):
        raise ValueError(f"Kкор должно быть в диапазоне [1, {N - 1}]")
    H = circulant_H(s)
    s_scale = float(np.max(np.abs(s))) or 1.0
    cancelled = lambda: should_cancel is not None and should_cancel()

    best = None  # (‖H_k⁻¹‖², corr, passes)

    def consider(run):
        nonlocal best
        if run is not None and (best is None or run[0] < best[0]):
            best = run

    # 1) жадный старт с β = 0 (при вырожденной H — с затравочными добавками)
    A = H.copy()
    corr = _seed_nonsingular(A, k_cor, s_scale) if is_singular(A) else {}
    if not is_singular(A):
        run = _descent(A, k_cor, corr, s_scale, False, MAX_PASSES, cancelled)
        if run is None:
            return None
        consider(run)

    # 2) несколько стартов: малое N^Kкор — все наборы позиций, β для каждого
    #    из нескольких стартов; иначе — случайные позиции и β в пределах
    #    бюджета времени.
    rng = np.random.default_rng(0)
    exhaustive = N ** k_cor <= EXHAUSTIVE_LIMIT
    if exhaustive:
        starts = [(pos, j) for pos in product(range(N), repeat=k_cor)
                  for j in range(BETA_STARTS)]
    else:
        starts = [(None, j) for j in range(MAX_RESTARTS)]
    total = len(starts)
    t0 = time.perf_counter()
    for i, (pos, _) in enumerate(starts):
        if cancelled():
            return None
        if not exhaustive and i >= MIN_RESTARTS and \
                time.perf_counter() - t0 > RESTART_BUDGET_S:
            break
        cols = (np.array(pos) if pos is not None
                else rng.integers(0, N, size=k_cor))
        betas = rng.uniform(-BETA_START_RANGE, BETA_START_RANGE,
                            size=k_cor) * s_scale
        A = H.copy()
        corr = {}
        for k in range(k_cor):
            A[k, cols[k]] += betas[k]
            corr[k] = (int(cols[k]), float(betas[k]))
        if is_singular(A):
            continue
        run = _descent(A, k_cor, corr, s_scale, exhaustive,
                       FIXED_PASSES if exhaustive else MAX_PASSES, cancelled)
        if run is None:
            return None
        consider(run)
        if progress is not None:
            progress(i + 1, total)

    if best is not None and exhaustive:
        # лучший набор позиций дополнительно уточняем со свободными позициями
        A = H.copy()
        for k, (c, b) in best[1].items():
            A[k, c] += b
        run = _descent(A, k_cor, dict(best[1]), s_scale, False, MAX_PASSES,
                       cancelled)
        if run is None:
            return None
        consider(run)

    if best is None:
        res = IFKResult(singular=True)
        res.message = (f"При Kкор = {k_cor} коррекция строк 0…{k_cor - 1} "
                       "не устраняет вырождение H — увеличьте Kкор.")
        return res
    _, corr, passes = best

    # столбец c → частота коррекции r = (N − c) mod N
    res = IFKResult()
    res.corrections = []
    for k in range(k_cor):
        c, beta = corr.get(k, (N - 1 if N > 1 else 0, 0.0))
        res.corrections.append(((N - c) % N, float(beta)))
    res.passes = passes
    # итоговое ОСШ — по формулам ИФК из filters/corrected_inverse.py
    f = CorrectedInverseFilter(s, res.corrections)
    res.singular = f.singular
    if not res.singular:
        res.q = f.snr(sigma)
        res.q_db = db(res.q)
    return res


# --- шаги поиска --------------------------------------------------------------


def _best_for_row(B, k, s_scale, only_c=None):
    """Лучшая добавка β в строку k по всем столбцам c (или только only_c).

    Матрица A с обратной B получает добавку β·e_k·e_cᵀ. По формуле
    Шермана–Моррисона (A + β e_k e_cᵀ)⁻¹ = B − t·x·yᵀ, x = B[:,k], y = B[c,:],
    t = β/(1 + β·B[c,k]). ‖B − t x yᵀ‖² — квадратичная функция t, её минимум
    t* = xᵀBy/(‖x‖²‖y‖²) находится точно, уменьшение ‖·‖² = (xᵀBy)²/(‖x‖²‖y‖²).
    Возвращает (c, β, уменьшение ‖B‖²_F) или None.
    """
    x = B[:, k]
    xx = float(x @ x)
    if xx == 0:
        return None
    num = B @ (B.T @ x)                   # xᵀ B y_c для всех c сразу
    rn = np.einsum("ij,ij->i", B, B)      # ‖y_c‖²
    with np.errstate(divide="ignore", invalid="ignore"):
        t = num / (xx * rn)
        gain = num ** 2 / (xx * rn)
        denom = 1.0 - t * x                # 1 − t·γ, γ = B[c,k] = x[c]
        beta = t / denom
    beta_max = BETA_MAX_REL * s_scale
    over = ~np.isfinite(beta) | (np.abs(beta) > beta_max)
    if over.any():
        # β ограничиваем, t и выигрыш пересчитываем для ограниченной β
        bc = np.sign(np.where(np.isfinite(beta), beta, t)) * beta_max
        tc = bc / (1.0 + bc * x)
        gc = 2 * tc * num - tc ** 2 * xx * rn
        beta = np.where(over, bc, beta)
        gain = np.where(over, gc, gain)
    gain = np.where(np.isfinite(gain), gain, -np.inf)
    if only_c is not None:
        mask = np.full(len(gain), -np.inf)
        mask[only_c] = gain[only_c]
        gain = mask
    c = int(np.argmax(gain))
    if not np.isfinite(gain[c]) or gain[c] <= 0:
        return None
    return c, float(beta[c]), float(gain[c])


def _seed_nonsingular(A, k_cor, s_scale):
    """Если исходная H вырождена, добавками в строки 0…Kкор−1 делаем её
    невырожденной: строка k может поднять ранг, если у левого нуль-пространства
    есть компонента в k; столбец выбираем по наибольшей компоненте правого
    нуль-пространства. Возвращает словарь {k: (c, β)} затравочных добавок."""
    N = A.shape[0]
    seeds = {}
    for _ in range(k_cor):
        U, S, Vt = np.linalg.svd(A)
        tol = S[0] * N * 1e-12 if S[0] > 0 else 1e-12
        null = S <= max(tol, S[0] / COND_SINGULAR)
        if not null.any():
            break
        U0 = U[:, null]
        V0 = Vt[null, :].T
        rows = np.linalg.norm(U0[:k_cor], axis=1)
        for k in seeds:
            rows[k] = 0
        k = int(np.argmax(rows))
        if rows[k] < 1e-8:
            break
        c = int(np.argmax(np.linalg.norm(V0, axis=1)))
        beta = s_scale
        A[k, c] += beta
        seeds[k] = (c, beta)
    return seeds


def _descent(A, k_cor, corr, s_scale, fix_positions, max_passes, cancelled):
    """Покоординатный спуск по строкам 0…Kкор−1 от невырожденной A.

    Для строки k снимается её добавка и выбираются лучшие (столбец, β) —
    по всем столбцам или (fix_positions) только в прежнем столбце.
    Возвращает (‖A⁻¹‖²_F, corr, число проходов) или None при отмене.
    A и corr изменяются на месте.
    """
    passes = 0
    for passes in range(1, max_passes + 1):
        if cancelled():
            return None
        B = np.linalg.inv(A)  # сбрасываем накопленную ошибку обновлений
        norm_before = float(np.sum(B ** 2))
        for k in range(k_cor):
            if k in corr:
                c_old, b_old = corr[k]
                denom = 1.0 - b_old * B[c_old, k]
                removable = (not fix_positions and abs(denom) > 1e-10
                             and abs(b_old) > 0)
                if removable:
                    # снимаем добавку: (A − b e_k e_cᵀ)⁻¹ по Шерману–Моррисону
                    Bp = B + b_old * np.outer(B[:, k], B[c_old, :]) / denom
                    best = _best_for_row(Bp, k, s_scale)
                    keep_gain = (np.sum(Bp ** 2) - np.sum(B ** 2))
                    if best is not None and best[2] > keep_gain * (1 + 1e-12):
                        A[k, c_old] -= b_old
                        c, beta, _ = best
                        A[k, c] += beta
                        corr[k] = (c, beta)
                        B = _sm_update(Bp, k, c, beta)
                        continue
                # иначе только подстраиваем β в том же столбце
                best = _best_for_row(B, k, s_scale, only_c=c_old)
                if best is not None:
                    c, d_beta, _ = best
                    A[k, c] += d_beta
                    corr[k] = (c, corr[k][1] + d_beta)
                    B = _sm_update(B, k, c, d_beta)
            else:
                best = _best_for_row(B, k, s_scale)
                if best is not None:
                    c, beta, _ = best
                    A[k, c] += beta
                    corr[k] = (c, beta)
                    B = _sm_update(B, k, c, beta)
        norm_after = float(np.sum(np.linalg.inv(A) ** 2))
        if not np.isfinite(norm_after):
            return None if cancelled() else (np.inf, corr, passes)
        if norm_after >= norm_before * (1 - 1e-9):
            break
    return float(np.sum(np.linalg.inv(A) ** 2)), corr, passes


def _sm_update(B, k, c, beta):
    """(A + β e_k e_cᵀ)⁻¹ по известной B = A⁻¹."""
    denom = 1.0 + beta * B[c, k]
    return B - beta * np.outer(B[:, k], B[c, :]) / denom
