"""ИФК — инверсный фильтр с коррекцией (коррекция базиса).

Методика
--------
ИФК — это тот же ИФ (см. inverse.py), но построенный не по H, а по
скорректированной матрице H_k. Коррекция задаётся набором пар (r_k, β_k)
для строк k = 0 … Kкор−1:

1. Коррекция МЧХ (формула (4) статьи, как в программе Олеси):
       к k-й строке МЧХ Ω добавляется β_k·exp(−i2π·r_k·n/N), n = 0 … N−1:
       Ω_k[k, n] = Ω[k, n] + β_k·exp(−i2π·r_k·n/N).

2. То же самое во временной области. Строка conj(F) с номером c равна
   exp(+i2π·c·n/N), поэтому добавка β·exp(−i2π·r·n/N) к строке k матрицы Ω
   — это добавка β в один элемент H:
       H_k[k, (N − r_k) mod N] = H[k, (N − r_k) mod N] + β_k,
   а Ω_k = H_k·conj(F). Программа хранит коррекцию именно так.

3. Дальше всё как у ИФ:
       Ψ_k = N·Ω_k⁻¹,
       y   = conj(X)ᵀ·Ψ_k / N   (= x·H_k⁻¹),
       q   = 1/(σ²·‖Ψ_k‖²),  ‖Ψ_k‖² = (1/N)·Σ_t (1/N)·Σ_m |ψ_{m,t}|².

4. Почему импульс восстанавливается точно. Корректируются только строки
   0 … Kкор−1, последняя строка (n = N−1, сам сигнал) не трогается, поэтому
   по-прежнему e_{N−1}·H_k = s и s·H_k⁻¹ = e_{N−1}. Отсюда ограничение
   Kкор ≤ N−1 и отсутствие смещения: ОСШ считается так же, как для ИФ.

5. Зачем коррекция. Каждый ноль спектра даёт почти нулевое сингулярное
   число H, и ИФ либо не существует, либо сильно усиливает шум. Добавка в
   одну строку — изменение H ранга 1, поэтому Kкор коррекций могут
   «вылечить» не больше Kкор нулей спектра.

Сами значения (r_k, β_k) подбираются в search/ifk_search.py по максимуму q.
"""

import numpy as np

from .inverse import InverseFilter
from .signal_model import circulant_H


def correction_column(N, r):
    """Столбец H, в который попадает коррекция с частотой r: (N − r) mod N."""
    return (N - int(r)) % N


def corrected_H(H, corrections):
    """Пункт 2: H_k — к строке k добавляется β_k в столбец (N − r_k) mod N.

    corrections — список [(r_0, β_0), (r_1, β_1), …]; номер пары в списке —
    номер корректируемой строки k.
    """
    N = H.shape[0]
    Hk = H.copy()
    for k, (r, beta) in enumerate(corrections):
        Hk[k, correction_column(N, r)] += beta
    return Hk


def check_corrections(N, corrections):
    """Проверка допустимости набора коррекций (пункт 4)."""
    if len(corrections) > N - 1:
        raise ValueError(f"Корректируемых строк не может быть больше N − 1 = {N - 1}"
                         " (последняя строка — сам сигнал)")
    for r, _ in corrections:
        if not (0 <= int(r) < N):
            raise ValueError(f"Позиция r = {r} вне диапазона [0, {N - 1}]")


class CorrectedInverseFilter(InverseFilter):
    """ИФК, собранный по опорному сигналу s и коррекциям [(r_k, β_k)].

    Атрибуты те же, что у InverseFilter, но H, Omega и Psi — уже
    скорректированные (H_k, Ω_k, Ψ_k). Методы output(), snr(), matrix()
    унаследованы: формулы у ИФ и ИФК одинаковые, отличается только матрица.
    """

    name = "ИФК"

    def __init__(self, s, corrections):
        # не вызываем InverseFilter.__init__: матрица другая
        self.s = np.asarray(s, dtype=float)
        self.N = len(self.s)
        self.corrections = [(int(r), float(b)) for r, b in corrections]
        check_corrections(self.N, self.corrections)
        # пункты 1–2: скорректированная матрица системы H_k
        Hk = corrected_H(circulant_H(self.s), self.corrections)
        # пункт 3: Ω_k = H_k·conj(F), Ψ_k = N·Ω_k⁻¹ — как у ИФ
        self._build(Hk)
