"""Общая модель: сигнал, матрица H, спектр, МЧХ, шум.

Это кирпичики, из которых собираются все четыре фильтра (ИФ, ИФК, Тихонов,
Винер). Здесь нет ни оптимизации, ни работы с файлами — только формулы.

Обозначения (как в программе Олеси и в листах Mathcad Саши):

  s      — опорный сигнал, s[0] … s[N−1], вещественный;
  N      — длина сигнала;
  H      — циркулянтная матрица сигнала, формула (1):
               H[n, m] = s((m + N − 1 − n) mod N).
           Последняя строка H (n = N−1) — сам сигнал: H[N−1, m] = s[m].
           В листе Mathcad та же матрица: H[m,n] := conj(s[mod(n + N − m − 1, N)]).
  F      — матрица ДПФ: F[n, m] = exp(−i2π·n·m/N);
  Ω      — МЧХ (матричная частотная характеристика): Ω = H·conj(F),
           т. е. построчное ДПФ матрицы H (как в программе Олеси);
  x      — вход фильтра (строка длины N), y — выход;
           все фильтры работают как y = x·G.

Почему идеальный выход — единичный импульс на отсчёте N−1: строка
e_{N−1} = (0, …, 0, 1) даёт e_{N−1}·H = s, поэтому для фильтра G = H⁻¹
вход x = s даёт y = s·H⁻¹ = e_{N−1}.
"""

import numpy as np

# Число обусловленности, начиная с которого матрица считается вырожденной.
COND_SINGULAR = 1e13

# Порог нуля спектра: гармоника m — ноль, если |P(m)| < ZERO_TOL.
ZERO_TOL = 1e-5


def db(x):
    """Перевод отношения мощностей в децибелы: 10·lg(x)."""
    x = float(x)
    return 10.0 * np.log10(x) if x > 0 else float("-inf")


# --- матрица сигнала и частотная область ---------------------------------------


def circulant_H(s):
    """Формула (1): H[n, m] = s((m + N − 1 − n) mod N).

    Строка n — сигнал, циклически сдвинутый так, что последняя строка
    (n = N−1) совпадает с самим сигналом.
    """
    s = np.asarray(s, dtype=float)
    N = len(s)
    n = np.arange(N)[:, None]      # номер строки
    m = np.arange(N)[None, :]      # номер столбца
    return s[(m + N - 1 - n) % N]


def dft_matrix(N):
    """Матрица ДПФ F[n, m] = exp(−i2π·n·m/N)."""
    n = np.arange(N)
    return np.exp(-2j * np.pi * np.outer(n, n) / N)


def spectrum(s):
    """Спектр сигнала P(m) = Σ_k s[k]·exp(−i2π·k·m/N) (как P[m] в листе Mathcad)."""
    return np.fft.fft(np.asarray(s, dtype=float))


def mchh(H):
    """МЧХ Ω = H·conj(F): к каждой строке H применяется ДПФ со знаком «+»
    в экспоненте (как в программе Олеси)."""
    return H @ np.conj(dft_matrix(H.shape[0]))


def is_singular(A):
    """Матрица считается вырожденной, если её число обусловленности
    бесконечно или больше COND_SINGULAR."""
    c = np.linalg.cond(A)
    return not np.isfinite(c) or c > COND_SINGULAR


# --- нули спектра -----------------------------------------------------------------


def spectrum_zeros(s, tol=ZERO_TOL):
    """Номера гармоник m, где |P(m)| < tol — нули спектра.

    Каждый ноль спектра даёт почти нулевое сингулярное число матрицы H,
    поэтому обычный ИФ при нулях спектра не существует.
    """
    return np.where(np.abs(spectrum(s)) < tol)[0]


def zero_spectrum(s, tol=ZERO_TOL):
    """Сигнал, у которого гармоники с |P(m)| < tol обнулены точно:
    s := ОДПФ(P), где у P малые гармоники заменены на 0."""
    P = spectrum(s)
    P[np.abs(P) < tol] = 0.0
    return np.real(np.fft.ifft(P))


# --- шум (как в листе Mathcad) ------------------------------------------------------


def rnorm(n, mu, sigma, seed):
    """Аналог rnorm(n, μ, σ) из Mathcad: n независимых отсчётов N(μ, σ²).

    Генератор — numpy (зерно seed). Распределение то же, что в Mathcad,
    но сами числа другие: генератор Mathcad закрытый.
    """
    return np.random.default_rng(seed).normal(mu, sigma, n)


def noisy_input(s, sigma, seed, add_noise=True, nois=None):
    """Вход фильтров — как в листе Mathcad «Одиночный сигнал БЕЗ НУЛЕЙ»:

        Nois := rnorm(N, 0, σ)      — белый гауссов шум, среднее 0, СКО σ;
        sN   := s + Nois            — шум прибавляется к сигналу.

    add_noise = False — на вход подаётся сигнал без шума.
    nois — готовая реализация шума (например, Nois из листа Mathcad,
    сохранённая WRITEPRN); тогда σ и seed не используются, sN := s + nois.
    """
    s = np.asarray(s, dtype=float)
    if not add_noise:
        return s.copy()
    if nois is None:
        nois = rnorm(len(s), 0.0, sigma, seed)
    else:
        nois = np.asarray(nois, dtype=float)
        if len(nois) != len(s):
            raise ValueError(f"Длина шума из файла ({len(nois)}) не совпадает "
                             f"с длиной сигнала ({len(s)})")
    return s + nois
