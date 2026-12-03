"""Чтение и запись текстовых файлов (формат WRITEPRN / READPRN Mathcad)."""

import numpy as np


def _normalize_text(text):
    """Десятичная запятая допускается, если в файле нет точек; ';' — разделитель."""
    if "." not in text:
        text = text.replace(",", ".")
    else:
        text = text.replace(",", " ")
    return text.replace(";", " ")


def load_signal(path):
    """Читает сигнал из текстового файла (как WRITEPRN Mathcad: столбец чисел).

    Разделители — пробелы, табуляции, переводы строк, ';'. Если в строках
    по несколько чисел (матрица), берётся первый столбец. Возвращает (s, note).
    """
    with open(path, encoding="utf-8-sig", errors="replace") as fh:
        text = _normalize_text(fh.read())
    rows = []
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        try:
            rows.append([float(p) for p in parts])
        except ValueError as e:
            raise ValueError(f"Не удалось разобрать строку «{line.strip()}»: {e}")
    if not rows:
        raise ValueError("Файл не содержит чисел")
    note = ""
    widths = {len(r) for r in rows}
    if widths == {1}:
        s = [r[0] for r in rows]
    elif len(rows) == 1:
        s = rows[0]  # всё в одну строку
    else:
        s = [r[0] for r in rows]
        note = "В файле несколько столбцов — взят первый."
    s = np.asarray(s, dtype=float)
    if len(s) < 2:
        raise ValueError("Сигнал должен содержать минимум 2 отсчёта")
    return s, note


def save_columns(path, columns):
    """Пишет столбцы чисел без заголовка — формат READPRN Mathcad.

    columns — список одномерных массивов одинаковой длины. Один столбец
    читается в Mathcad как вектор, несколько — как матрица.
    """
    data = np.column_stack([np.real(np.asarray(c, dtype=complex))
                            for c in columns])
    with open(path, "w", encoding="ascii", newline="\r\n") as fh:
        for row in data:
            fh.write(" ".join(f"{v:>20.12g}" for v in row) + "\n")


def load_params(path):
    """Параметры коррекции из файла: строки «r β» (или «k r β»)."""
    with open(path, encoding="utf-8-sig", errors="replace") as fh:
        text = _normalize_text(fh.read())
    out = []
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        try:
            nums = [float(p) for p in parts]
        except ValueError:
            continue  # заголовок / комментарий
        if len(nums) == 2:
            r, b = nums
        elif len(nums) >= 3:
            r, b = nums[1], nums[2]
        else:
            raise ValueError(f"В строке «{line.strip()}» нужно 2 числа: r и β")
        if r != int(r):
            raise ValueError(f"Позиция r = {r} должна быть целой")
        out.append((int(r), b))
    if not out:
        raise ValueError("В файле нет параметров коррекции")
    return out
