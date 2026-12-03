"""Проверки: формулы фильтров по методике, сверка с программой Олеси и
листами Mathcad Саши.

Запуск: python -m pytest tests  (из папки программы)
"""
import importlib.util
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from core import io_files  # noqa: E402
from core.filters import (CorrectedInverseFilter, InverseFilter,  # noqa: E402
                          TikhonovFilter, WienerFilter)
from core.filters import signal_model as sm  # noqa: E402
from core.filters.corrected_inverse import corrected_H  # noqa: E402
from core.search import optimize_ifk, optimize_reg  # noqa: E402

OLESYA = os.path.join(ROOT, "..", "..", "Олеся",
                      "Расчет оптимальных параметров инверсного фильтра")

S7 = [1, 1, 1, -1, 1, -1, -1]


def _olesya_pipeline():
    # у обеих программ пакет называется core — грузим её модуль по пути
    path = os.path.join(OLESYA, "core", "pipeline.py")
    if not os.path.exists(path):
        pytest.skip("нет программы Олеси")
    spec = importlib.util.spec_from_file_location("olesya_pipeline", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --- формулы методики ------------------------------------------------------------


def test_if_formulas():
    """ИФ: Ψ = N·Ω⁻¹ = F·H⁻¹; выход через МЧХ = x·H⁻¹; без шума — импульс
    на N−1; q по (3.2.1)–(3.2.4) = N/(σ²‖H⁻¹‖²_F)."""
    s = np.array(S7, float)
    f = InverseFilter(s)
    N = len(s)
    Hinv = np.linalg.inv(sm.circulant_H(s))
    assert np.allclose(f.Psi, sm.dft_matrix(N) @ Hinv)
    x = s + 0.3 * np.random.default_rng(3).standard_normal(N)
    assert np.allclose(f.output(x), x @ Hinv)
    assert np.allclose(f.output(s), np.eye(N)[-1])
    assert np.isclose(f.snr(0.7), N / (0.49 * np.sum(Hinv ** 2)))


def test_ifk_correction_is_omega_row_correction():
    """Коррекция H_k[k, (N−r) mod N] += β — то же, что добавить
    β·exp(−i2π r n/N) к k-й строке МЧХ Ω (формула (4))."""
    s = np.array(S7, float)
    N = len(s)
    corr = [(2, 0.8), (5, -1.3), (0, 0.4)]
    f = CorrectedInverseFilter(s, corr)
    Omega = sm.mchh(sm.circulant_H(s))
    n = np.arange(N)
    for k, (r, b) in enumerate(corr):
        Omega[k] += b * np.exp(-2j * np.pi * r * n / N)
    assert np.allclose(f.Omega, Omega)
    assert np.allclose(f.Psi, N * np.linalg.inv(Omega))


def test_regularized_formulas():
    """G = Hᵀ(HHᵀ+λLLᵀ)⁻¹ — циркулянт, его ЧХ — W(m) = conj(P)/(|P|²+λp);
    при λ → 0 — ИФ; Винер = Тихонов с L = I."""
    rng = np.random.default_rng(2)
    s = rng.standard_normal(9)
    N = len(s)
    for cls in (TikhonovFilter, WienerFilter):
        f = cls(s, 0.37)
        G = f.matrix()
        # y = x·G ⇔ Y(m) = X(m)·W(m)·exp(i2πm/N) — на случайном входе
        x = rng.standard_normal(N)
        m = np.arange(N)
        y_freq = np.real(np.fft.ifft(np.fft.fft(x) * f.frequency_response()
                                     * np.exp(2j * np.pi * m / N)))
        assert np.allclose(f.output(x), y_freq), cls.name
        assert np.allclose(cls(s, 1e-13).matrix(), np.linalg.inv(sm.circulant_H(s)),
                           atol=1e-6)
    assert np.allclose(WienerFilter.penalty_matrix(N), np.eye(N))
    L = TikhonovFilter.laplacian(N)
    assert np.allclose(np.abs(np.fft.fft(L[0])) ** 2,
                       TikhonovFilter.penalty_spectrum(N))


def test_reg_snr_matches_matrix():
    """q = s_вых²(N−1)/(σ²‖W‖²) в закрытом виде совпадает с матричным G."""
    rng = np.random.default_rng(1)
    s = rng.standard_normal(16)
    sigma = 0.3
    for cls in (TikhonovFilter, WienerFilter):
        for lam in (1e-3, 0.5, 20.0):
            f = cls(s, lam)
            G = f.matrix()
            y = s @ G
            pn = sigma ** 2 * np.mean(np.sum(G ** 2, axis=0))
            assert np.isclose(f.snr(sigma), y[-1] ** 2 / pn, rtol=1e-9)


def test_reg_snr_limits():
    """λ → 0 — ИФ; Винер при K → ∞ — согласованный фильтр, q = Σs²/σ²."""
    s = np.array(S7, float)
    q_if = InverseFilter(s).snr(0.1)
    assert np.isclose(WienerFilter(s, 1e-12).snr(0.1), q_if, rtol=1e-6)
    r = optimize_reg(s, 0.1, WienerFilter)
    assert r.edge == "high" and np.isclose(r.q, np.sum(s ** 2) / 0.01, rtol=2e-6)
    t = optimize_reg(s, 0.1, TikhonovFilter)
    assert t.q >= q_if * (1 - 1e-9)


# --- сверка с программой Олеси ------------------------------------------------------


def test_q_matches_olesya_check():
    p = _olesya_pipeline()
    base = p.compute_base(S7, 0.7)
    corr = [(2, 0.8), (5, -1.3)]
    chk = p.check_correction(base, corr)
    assert np.isclose(CorrectedInverseFilter(S7, corr).snr(0.7), chk.q_ifk,
                      rtol=1e-9)
    assert np.isclose(InverseFilter(S7).snr(0.7), base.q_if, rtol=1e-9)


@pytest.mark.parametrize("s,k", [(S7, 1), (S7, 2), (S7, 3),
                                 ([1, 1, 1, 1, 0, 0, 0, 0], 3)])
def test_optimum_not_worse_than_olesya_scan(s, k):
    p = _olesya_pipeline()
    base = p.compute_base(s, 1.0)
    best = p.scan_combinations(base, k)[0]
    ours = optimize_ifk(s, 1.0, k)
    assert ours.q_db >= best.q_db - 1e-3


def test_output_is_signal_times_psi():
    """Выход ИФК через МЧХ (conj(X)ᵀ·Ψk/N) совпадает с x·H_k⁻¹ и с Олесей."""
    p = _olesya_pipeline()
    corr = [(2, 0.8), (5, -1.3)]
    base = p.compute_base(S7, 1.0)
    chk = p.check_correction(base, corr)
    rng = np.random.default_rng(3)
    x = np.array(S7, float) + 0.3 * rng.standard_normal(7)
    f = CorrectedInverseFilter(S7, corr)
    y = f.output(x)
    Hk = corrected_H(sm.circulant_H(S7), corr)
    assert np.allclose(y, x @ np.linalg.inv(Hk), atol=1e-10)
    X = x @ np.exp(-2j * np.pi * np.outer(np.arange(7), np.arange(7)) / 7)
    assert np.allclose(y, np.real(np.conj(X) @ chk.Psi_k) / 7, atol=1e-10)
    # без шума — единичный импульс на N−1, как restore у Олеси
    assert np.allclose(f.output(S7), np.real(chk.restore))


# --- оптимизация ИФК ------------------------------------------------------------------


def test_ifk_restores_signal_exactly():
    s = np.array(S7, float)
    res = optimize_ifk(s, 1.0, 3)
    y = CorrectedInverseFilter(s, res.corrections).output(s)
    assert np.allclose(y, np.eye(7)[-1], atol=1e-9)


def test_singular_signal_is_fixed():
    s = np.r_[np.ones(4), np.zeros(4)]   # прямоугольник: нули спектра
    assert InverseFilter(s).singular
    res = optimize_ifk(s, 1.0, 3)
    assert not res.singular and res.q > 0


# --- листы Mathcad Саши ---------------------------------------------------------------


def test_mathcad_sheets_of_sasha():
    """Числа из листов Mathcad Саши (папка «От Саши»)."""
    s5 = [1, 1, 1, 0, 0]
    assert abs(sm.db(InverseFilter(s5).snr(0.1)) - 19.128) < 1e-3      # лист 1, ИФ
    assert abs(sm.db(InverseFilter(s5).snr(0.5))
               - 5.1490981560906226) < 1e-9                             # лист 3, ИФ
    corr = [(4, 2.5333333330432839)]                                    # лист 3, максимум
    assert abs(sm.db(CorrectedInverseFilter(s5, corr).snr(0.5))
               - 6.2113680225299515) < 1e-8
    s6 = [1, 1, 1, 0, 0, 0]                                             # лист 2
    for b0, b1, ref in ((-10, -10, 18.973376581028521),
                        (-9, -10, 18.9722479571087)):
        q = CorrectedInverseFilter(s6, [(1, b0), (3, b1)]).snr(0.1)
        assert abs(sm.db(q) - ref) < 1e-8


def test_noisy_input_as_mathcad():
    """sN := s + rnorm(N, 0, σ): аддитивный N(0, σ²), одно зерно — одна реализация."""
    s = np.arange(1000.0)
    x = sm.noisy_input(s, 0.1, 7)
    assert np.allclose(x - s, sm.rnorm(1000, 0.0, 0.1, 7))
    assert np.allclose(x, sm.noisy_input(s, 0.1, 7))
    assert abs((x - s).std() - 0.1) < 0.01 and abs((x - s).mean()) < 0.01
    assert np.allclose(sm.noisy_input(s, 0.1, 7, False), s)
    nois = np.linspace(-1, 1, 1000)               # шум из файла: sN = s + Nois
    assert np.allclose(sm.noisy_input(s, 0.1, 7, True, nois), s + nois)
    with pytest.raises(ValueError):
        sm.noisy_input(s, 0.1, 7, True, nois[:10])


def test_mathcad_noise_from_file():
    """Шум Nois из листа «Одиночный сигнал БЕЗ НУЛЕЙ» (σ1 = 0.1): выход ИФ
    совпадает с ηIF листа; первые и последние значения взяты из листа."""
    path = os.path.join(ROOT, "11 шум Nois из листа Одиночный сигнал БЕЗ НУЛЕЙ (σ=0.1).txt")
    if not os.path.exists(path):
        pytest.skip("нет файла шума")
    nois, _ = io_files.load_signal(path)
    s = np.r_[np.ones(101), np.zeros(155)]
    y = InverseFilter(s).output(sm.noisy_input(s, 0.1, 0, True, nois))
    assert np.allclose(y[:4], [0.47862485287523687, -0.18710829145055552,
                               0.31546939301277832, -0.63653494494856644],
                       atol=1e-10)
    assert y.argmax() == 255 and abs(y[-1] - 1.61264499) < 1e-7


# --- спектр и файлы ----------------------------------------------------------------------


def test_spectrum_zeros():
    s = np.r_[np.ones(4), np.zeros(4)]
    assert list(sm.spectrum_zeros(s)) == [2, 4, 6]
    s2 = s + 1e-7 * np.cos(2 * np.pi * 2 * np.arange(8) / 8)
    assert list(sm.spectrum_zeros(s2)) == [2, 4, 6]
    z = sm.zero_spectrum(s2)
    assert np.all(np.abs(sm.spectrum(z)[[2, 4, 6]]) < 1e-15)


def test_files_roundtrip(tmp_path):
    p = tmp_path / "x.txt"
    io_files.save_columns(p, [np.arange(5.0), np.ones(5)])
    assert len(p.read_text().splitlines()) == 5
    s, note = io_files.load_signal(p)
    assert np.allclose(s, np.arange(5.0)) and note
    q = tmp_path / "p.txt"
    io_files.save_columns(q, [np.array([3, 5]), np.array([0.25, -1.5])])
    assert io_files.load_params(q) == [(3, 0.25), (5, -1.5)]
