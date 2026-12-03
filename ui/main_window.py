"""Главное окно: опорный и проверочный сигналы, оптимизация ИФК, выходы фильтров."""

import os

import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from core import io_files
from core.filters.signal_model import (db, noisy_input, spectrum_zeros,
                                       zero_spectrum)
from core.pipeline import apply_filters, run_mode1

EXAMPLE_FILE = "пример_сигнала.txt"


def fmt(x, prec=6):
    if x is None:
        return "—"
    if not np.isfinite(x):
        return "−∞" if x < 0 else "∞"
    return f"{x:.{prec}g}"


class Canvas(FigureCanvasQTAgg):
    def __init__(self):
        self.fig = Figure(figsize=(6, 3.2), tight_layout=True)
        self.ax = self.fig.add_subplot(111)
        super().__init__(self.fig)
        self.setMinimumHeight(260)

    def plot(self, curves, title="", stems=False):
        """stems — отсчёты точками с вертикальными линиями от нуля, как
        графики ηIF в Mathcad."""
        self.ax.clear()
        for name, y in curves.items():
            n = np.arange(len(y))
            if stems:
                self.ax.vlines(n, 0, y, colors="k", lw=0.6)
                self.ax.plot(n, y, "o", color="k", ms=2.5 if len(y) > 64 else 4,
                             label=name)
                self.ax.axhline(0, color="k", lw=0.6)
            else:
                self.ax.plot(n, y, label=name, lw=1.2,
                             marker="." if len(y) <= 64 else None)
        self.ax.set_xlabel("n")
        self.ax.set_title(title)
        self.ax.grid(alpha=0.3)
        if len(curves) > 1:
            self.ax.legend(fontsize=8)
        self.draw_idle()


class PlotStack(QWidget):
    """Графики друг под другом — по одному на каждый выход."""

    def __init__(self):
        super().__init__()
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(0, 0, 0, 0)
        self.canvases = []
        self.last = {}

    def show_all(self, curves, normalize=False):
        """curves: {заголовок: y или {подпись: y}}. normalize — делить
        каждый выход на его максимум (y/max(y), как в листах Mathcad)."""
        self.last = curves
        if normalize:
            curves = {t: (y if isinstance(y, dict) else norm_max(y))
                      for t, y in curves.items()}
        while len(self.canvases) < len(curves):
            c = Canvas()
            c.setMinimumHeight(230)
            self.lay.addWidget(c)
            self.canvases.append(c)
        for c in self.canvases[len(curves):]:
            c.hide()
        for c, (title, y) in zip(self.canvases, curves.items()):
            c.show()
            c.plot(y if isinstance(y, dict) else {title: y}, title, stems=True)


def norm_max(y):
    """y/max(y), как ηIF/max(ηIF) в листах Mathcad; если max(y) ≤ 0 —
    деление на max|y|."""
    y = np.asarray(y, dtype=float)
    m = float(np.max(y))
    if m <= 0:
        m = float(np.max(np.abs(y)))
    return y / m if m > 0 else y


class SciEdit(QLineEdit):
    """Поле для положительного числа в любом масштабе (1e-18 … 1e12)."""

    def __init__(self, value=0.0):
        super().__init__()
        self.setValue(value)

    def setValue(self, v):
        self.setText(f"{v:.6g}")

    def value(self):
        try:
            v = float(self.text().replace(",", "."))
        except ValueError:
            raise ValueError(f"Не число: «{self.text()}»")
        if not np.isfinite(v) or v <= 0:
            raise ValueError(f"Параметр должен быть > 0: «{self.text()}»")
        return v


def readonly_table(headers):
    t = QTableWidget(0, len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.setEditTriggers(QAbstractItemView.NoEditTriggers)
    t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    t.verticalHeader().setVisible(False)
    return t


def fill_table(t, rows):
    t.setRowCount(len(rows))
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            item = QTableWidgetItem(str(v))
            item.setTextAlignment(Qt.AlignCenter)
            t.setItem(i, j, item)


class ColumnsDialog(QDialog):
    """Выбор столбцов для сохранения результата фильтрации."""

    def __init__(self, names, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Что сохранить")
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Столбцы файла (в этом порядке):"))
        self.checks = []
        for n in names:
            c = QCheckBox(n)
            c.setChecked(n != names[0] or len(names) == 1)
            lay.addWidget(c)
            self.checks.append(c)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def chosen(self):
        return [c.text() for c in self.checks if c.isChecked()]


def save_outputs(parent, outputs, default_name):
    """Диалог выбора столбцов и файла, запись в формате READPRN."""
    if not outputs:
        QMessageBox.information(parent, "Нечего сохранять",
                                "Сначала выполните расчёт.")
        return
    names = list(outputs)
    if len(names) > 1:
        dlg = ColumnsDialog(names, parent)
        if dlg.exec() != QDialog.Accepted:
            return
        names = dlg.chosen()
        if not names:
            return
    path, _ = QFileDialog.getSaveFileName(parent, "Сохранить результат",
                                          default_name, "Текст (*.txt)")
    if not path:
        return
    try:
        io_files.save_columns(path, [outputs[n] for n in names])
    except OSError as e:
        QMessageBox.warning(parent, "Ошибка записи", str(e))
        return
    QMessageBox.information(
        parent, "Сохранено",
        f"{os.path.basename(path)}: столбцы — " + ", ".join(names))


class OptimizeWorker(QThread):
    """Оптимизация в фоновом потоке."""

    progressed = Signal(int)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, s, sigma, k_cor, x, lam, K, parent=None):
        super().__init__(parent)
        self.s, self.sigma, self.k_cor, self.x = s, sigma, k_cor, x
        self.lam, self.K = lam, K
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            out = run_mode1(self.s, self.sigma, self.k_cor, self.x,
                            self.lam, self.K,
                            progress=lambda i, t: self.progressed.emit(i),
                            should_cancel=lambda: self._cancel)
        except Exception as e:
            self.failed.emit(str(e))
            return
        self.done.emit(out)


class Mode1Tab(QWidget):
    def __init__(self, main):
        super().__init__()
        self.main = main
        self.outputs = {}
        self.ifk = None
        self.s_opt = None     # опорный сигнал, по которому собран фильтр
        self.worker = None
        self.progress = None
        lay = QVBoxLayout(self)

        box = QGroupBox("Входные данные")
        form = QFormLayout(box)
        self.k_spin = QSpinBox()
        self.k_spin.setRange(1, 1)
        form.addRow("Kкор:", self.k_spin)
        tip = ("Задаётся вручную. После изменения можно нажать "
               "«Пересчитать» — ИФК заново не оптимизируется.")
        self.lam_spin = SciEdit(0.1)
        self.lam_spin.setToolTip(tip)
        form.addRow("λ (Тихонов):", self.lam_spin)
        self.K_spin = SciEdit(0.1)
        self.K_spin.setToolTip(tip)
        form.addRow("K (Винер):", self.K_spin)
        lay.addWidget(box)

        brow = QHBoxLayout()
        run_btn = QPushButton("▶  Оптимизировать")
        run_btn.setMinimumHeight(40)
        run_btn.setStyleSheet(
            "QPushButton {background-color: #1e7e34; color: white; "
            "font-weight: bold; font-size: 14px;}")
        run_btn.setToolTip("Подобрать r_k, β_k ИФК по опорному сигналу "
                           "(без шума) и применить все фильтры.")
        run_btn.clicked.connect(self.run)
        self.recalc_btn = QPushButton("↻  Пересчитать")
        self.recalc_btn.setMinimumHeight(40)
        self.recalc_btn.setToolTip(
            "Применить уже найденные параметры (r_k, β_k и λ, K из полей) к "
            "текущему проверочному сигналу и шуму — без новой оптимизации.")
        self.recalc_btn.setEnabled(False)
        self.recalc_btn.clicked.connect(self.recalc)
        brow.addWidget(run_btn, 2)
        brow.addWidget(self.recalc_btn, 1)
        lay.addLayout(brow)

        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(self.status)

        pbox = QGroupBox("Оптимизированные параметры коррекции")
        pl = QVBoxLayout(pbox)
        self.params_table = readonly_table(["k (строка)", "r_k", "β_k"])
        self.params_table.setMinimumHeight(160)
        pl.addWidget(self.params_table)
        row = QHBoxLayout()
        b1 = QPushButton("Сохранить параметры…")
        b1.clicked.connect(self.save_params)
        row.addWidget(b1)
        row.addStretch(1)
        pl.addLayout(row)
        lay.addWidget(pbox)

        sbox = QGroupBox("ОСШ на выходе фильтров")
        sl = QVBoxLayout(sbox)
        self.snr_table = readonly_table(["Фильтр", "ОСШ, раз", "ОСШ, дБ",
                                         "Параметр"])
        self.snr_table.setMinimumHeight(110)
        sl.addWidget(self.snr_table)
        lay.addWidget(sbox)

        fbox = QGroupBox("Результат фильтрации (проверочный сигнал)")
        fl = QVBoxLayout(fbox)
        self.norm_chk = QCheckBox("Нормировать графики на максимум "
                                  "(y/max(y), все в одном масштабе)")
        self.norm_chk.setChecked(True)
        self.norm_chk.toggled.connect(
            lambda on: self.canvas.show_all(self.canvas.last, on))
        fl.addWidget(self.norm_chk)
        self.canvas = PlotStack()
        fl.addWidget(self.canvas)
        b3 = QPushButton("Сохранить результат фильтрации…")
        b3.clicked.connect(lambda: save_outputs(self, self.outputs,
                                                "результат_фильтрации.txt"))
        fl.addWidget(b3, alignment=Qt.AlignLeft)
        lay.addWidget(fbox)
        lay.addStretch(1)

    def set_N(self, N):
        self.k_spin.setMaximum(max(1, N - 1))

    def run(self):
        if self.worker is not None and self.worker.isRunning():
            return
        try:
            s, sigma, x = self.main.inputs()
        except ValueError as e:
            QMessageBox.warning(self, "Ошибка входных данных", str(e))
            return
        k = self.k_spin.value()
        try:
            lam, K = self.lam_spin.value(), self.K_spin.value()
        except ValueError as e:
            QMessageBox.warning(self, "Ошибка входных данных", str(e))
            return
        self.status.setText("Идёт оптимизация…")
        self.progress = QProgressDialog(
            f"Оптимизация параметров коррекции (Kкор = {k})…", "Отмена",
            0, 0, self)
        self.progress.setWindowTitle("Расчёт")
        self.progress.setWindowModality(Qt.WindowModal)
        self.progress.setMinimumDuration(300)
        self.worker = OptimizeWorker(s, sigma, k, x, lam, K, self)
        self.progress.canceled.connect(self.worker.cancel)
        self.worker.progressed.connect(
            lambda i: self.progress and self.progress.setLabelText(
                f"Оптимизация параметров коррекции (Kкор = {k})…"))
        self.worker.done.connect(self.on_done)
        self.worker.failed.connect(self.on_failed)
        self.worker.start()

    def _close_progress(self):
        if self.progress is not None:
            self.progress.close()
            self.progress = None

    def on_failed(self, msg):
        self._close_progress()
        self.status.setText(f"Ошибка: {msg}")
        QMessageBox.warning(self, "Ошибка расчёта", msg)

    def on_done(self, out):
        self._close_progress()
        if out is None:
            self.status.setText("Оптимизация отменена.")
            return
        self.ifk = out["ifk"]
        self.s_opt = self.worker.s
        self.recalc_btn.setEnabled(True)
        fill_table(self.params_table,
                   [(k, r, fmt(b, 10)) for k, (r, b) in
                    enumerate(self.ifk.corrections)])
        self.show_result(out)

    def recalc(self):
        """Те же фильтры (по опорному сигналу последней оптимизации) —
        на текущий проверочный сигнал с шумом."""
        if self.ifk is None:
            return
        try:
            _, sigma, x = self.main.inputs()
            lam, K = self.lam_spin.value(), self.K_spin.value()
            if len(x) != len(self.s_opt):
                raise ValueError("Длина сигнала не совпадает с опорным, по "
                                 "которому собран фильтр — оптимизируйте "
                                 "заново.")
        except ValueError as e:
            QMessageBox.warning(self, "Ошибка входных данных", str(e))
            return
        out = apply_filters(self.s_opt, sigma, self.ifk, lam, K, x)
        out["k_cor"] = len(self.ifk.corrections)
        self.show_result(out)

    def show_result(self, out):
        ifk = out["ifk"]
        self.outputs = {n: y for n, y in out["outputs"].items()
                        if y is not None}
        rows = []
        if out["q_if"] is None:
            rows.append(("ИФ", "не существует", "—", "H вырождена"))
        else:
            rows.append(("ИФ", fmt(out["q_if"]),
                         fmt(db(out["q_if"]), 5), "—"))
        if out["q_ifk"] is None:
            rows.append(("ИФК", "—", "—", ifk.message or "H_k вырождена"))
        else:
            rows.append(("ИФК", fmt(out["q_ifk"]),
                         fmt(db(out["q_ifk"]), 5),
                         f"Kкор = {len(ifk.corrections)}"))
        for name, q, v, sym in (("Тихонов", out["q_tik"], out["lam"], "λ"),
                                ("Винер", out["q_win"], out["K"], "K")):
            rows.append((name, fmt(q), fmt(db(q), 5),
                         f"{sym} = {fmt(v, 5)}"))
        fill_table(self.snr_table, rows)
        plots = {}
        for name, y in out["outputs"].items():
            if y is None:
                y = {}
                name += " — не существует (матрица вырождена)"
            elif name == "Тихонов":
                name += f" (λ = {fmt(out['lam'], 5)})"
            elif name == "Винер":
                name += f" (K = {fmt(out['K'], 5)})"
            plots[name] = y
        self.canvas.show_all(plots, self.norm_chk.isChecked())
        msg = [ifk.message] if ifk.singular else []
        nz = len(out["zeros"])
        if nz > out["k_cor"]:
            msg.append(f"Нулей спектра опорного сигнала {nz}, а Kкор = "
                       f"{out['k_cor']}: часть нулей не скорректирована.")
        self.status.setText("\n".join(msg))

    def save_params(self):
        if not self.ifk or not self.ifk.corrections:
            QMessageBox.information(self, "Нечего сохранять",
                                    "Сначала выполните оптимизацию.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить параметры", "параметры_коррекции.txt",
            "Текст (*.txt)")
        if not path:
            return
        r = np.array([c[0] for c in self.ifk.corrections], float)
        b = np.array([c[1] for c in self.ifk.corrections], float)
        io_files.save_columns(path, [r, b])
        QMessageBox.information(
            self, "Сохранено",
            "Столбцы: r_k, β_k (строка k — номер строки файла с нуля).")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ИФК, Тихонов, Винер — одномерный сигнал")
        self.resize(1100, 850)
        self.s = None

        top = QGroupBox("Исходные данные")
        form = QFormLayout(top)
        self.c = None   # проверочный сигнал из файла
        tip_ref = ("<b>Опорный сигнал</b> — по нему собирается фильтр: "
                   "строится матрица H, подбираются коэффициенты коррекции "
                   "ИФК, считаются ИФ, Тихонов и Винер.")
        tip_chk = ("<b>Проверочный сигнал</b> — на нём фильтр проверяется: "
                   "к нему добавляется шум и он подаётся на вход фильтров, "
                   "собранных по опорному сигналу. Длина — как у опорного.")
        frow = QHBoxLayout()
        self.path_edit = QLineEdit()
        self.path_edit.setReadOnly(True)
        open_btn = QPushButton("Открыть…")
        open_btn.clicked.connect(self.open_file)
        frow.addWidget(self.path_edit, 1)
        frow.addWidget(open_btn)
        ref_lbl = QLabel("Опорный сигнал ⓘ:")
        for w in (ref_lbl, self.path_edit, open_btn):
            w.setToolTip(tip_ref)
        form.addRow(ref_lbl, frow)
        self.n_lbl = QLabel("—")
        self.n_lbl.setWordWrap(True)
        form.addRow("", self.n_lbl)
        crow = QHBoxLayout()
        self.check_chk = QCheckBox("Проверочный сигнал ⓘ:")
        self.check_chk.toggled.connect(self.on_check_toggled)
        self.check_edit = QLineEdit()
        self.check_edit.setReadOnly(True)
        self.check_edit.setPlaceholderText(
            "выключено — проверка на опорном сигнале")
        self.check_btn = QPushButton("Открыть…")
        self.check_btn.clicked.connect(self.open_check)
        crow.addWidget(self.check_edit, 1)
        crow.addWidget(self.check_btn)
        tip_off = (tip_chk + "<br><br>Галочка снята — и сборка, и проверка "
                   "фильтра идут по опорному сигналу.")
        for w in (self.check_chk, self.check_edit, self.check_btn):
            w.setToolTip(tip_off)
        form.addRow(self.check_chk, crow)
        self.c_lbl = QLabel("")
        form.addRow("", self.c_lbl)
        self.check_edit.setEnabled(False)
        self.check_btn.setEnabled(False)
        self.sigma_spin = QDoubleSpinBox()
        self.sigma_spin.setRange(1e-9, 1e9)
        self.sigma_spin.setDecimals(6)
        self.sigma_spin.setValue(0.1)
        form.addRow("СКО шума σ:", self.sigma_spin)
        nrow = QHBoxLayout()
        self.noise_chk = QCheckBox("добавлять шум к сигналу")
        self.noise_chk.setChecked(True)
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 2 ** 31 - 1)
        self.seed_spin.setPrefix("зерно ГСЧ: ")
        self.noise_chk.setToolTip(
            "Шум как в листе Mathcad: Nois := rnorm(N, 0, σ), sN := s + Nois — "
            "N независимых нормальных отсчётов, среднее 0, СКО σ.")
        self.seed_spin.setToolTip("Зерно генератора: одно зерно — одна и та же "
                                  "реализация шума")
        nrow.addWidget(self.noise_chk)
        nrow.addWidget(self.seed_spin)
        nrow.addStretch(1)
        form.addRow("Вход фильтров:", nrow)
        # шум из файла — та же реализация, что в листе Mathcad
        self.nois = None
        frow2 = QHBoxLayout()
        self.nois_chk = QCheckBox("шум из файла:")
        self.nois_chk.toggled.connect(self.on_nois_toggled)
        self.nois_edit = QLineEdit()
        self.nois_edit.setReadOnly(True)
        self.nois_edit.setPlaceholderText("выключено — шум от ГСЧ")
        self.nois_btn = QPushButton("Открыть…")
        self.nois_btn.clicked.connect(self.open_nois)
        tip_nois = ("Готовая реализация шума Nois (столбец из N чисел). В Mathcad: "
                    "WRITEPRN(\"nois.txt\", Nois). На вход подаётся sN = s + Nois, "
                    "зерно ГСЧ не используется. ОСШ по-прежнему считается по σ из поля.")
        for w in (self.nois_chk, self.nois_edit, self.nois_btn):
            w.setToolTip(tip_nois)
        frow2.addWidget(self.nois_chk)
        frow2.addWidget(self.nois_edit, 1)
        frow2.addWidget(self.nois_btn)
        form.addRow("", frow2)
        self.nois_lbl = QLabel("")
        form.addRow("", self.nois_lbl)
        self.nois_edit.setEnabled(False)
        self.nois_btn.setEnabled(False)
        self.noise_chk.toggled.connect(self.update_nois_enabled)
        self.sig_canvas = Canvas()
        self.sig_canvas.setMinimumHeight(180)

        self.mode1 = Mode1Tab(self)
        self.tabs = self._scroll(self.mode1)

        upper = QWidget()
        ul = QHBoxLayout(upper)
        ul.addWidget(top, 1)
        ul.addWidget(self.sig_canvas, 1)
        split = QSplitter(Qt.Vertical)
        split.addWidget(upper)
        split.addWidget(self.tabs)
        split.setStretchFactor(1, 1)
        split.setSizes([300, 550])
        self.setCentralWidget(split)

        for base in (os.path.dirname(os.path.abspath(__file__)) + "/..",
                     os.getcwd()):
            p = os.path.normpath(os.path.join(base, EXAMPLE_FILE))
            if os.path.exists(p):
                self.load_file(p)
                break

    def _scroll(self, w):
        a = QScrollArea()
        a.setWidgetResizable(True)
        a.setWidget(w)
        return a

    def open_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Сигнал", os.path.dirname(self.path_edit.text()),
            "Текст (*.txt *.prn *.dat);;Все файлы (*)")
        if path:
            self.load_file(path)

    def load_file(self, path):
        try:
            s, note = io_files.load_signal(path)
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, "Ошибка чтения сигнала", str(e))
            return
        z = spectrum_zeros(s)
        self.s = zero_spectrum(s) if len(z) else s
        self.path_edit.setText(path)
        zs = ", ".join(map(str, z[:12])) + (", …" if len(z) > 12 else "")
        self.n_lbl.setText(
            f"N = {len(s)};  нулей спектра (|P| < 1e-5, обнулены): {len(z)}"
            + (f" (гармоники {zs})" if len(z) else "")
            + (f"   ({note})" if note else ""))
        self.mode1.set_N(len(s))
        self.update_check_label()
        self.update_nois_label()
        self.plot_signals()

    def open_check(self):
        start = os.path.dirname(self.check_edit.text() or self.path_edit.text())
        path, _ = QFileDialog.getOpenFileName(
            self, "Проверочный сигнал", start,
            "Текст (*.txt *.prn *.dat);;Все файлы (*)")
        if not path:
            return
        try:
            c, _ = io_files.load_signal(path)
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, "Ошибка чтения сигнала", str(e))
            return
        self.c = c
        self.check_edit.setText(path)
        self.update_check_label()
        self.plot_signals()

    def use_check(self):
        """Проверка идёт по проверочному сигналу?"""
        return self.check_chk.isChecked() and self.c is not None

    def on_check_toggled(self, on):
        self.check_edit.setEnabled(on)
        self.check_btn.setEnabled(on)
        if on and self.c is None:
            self.open_check()
            if self.c is None:
                self.check_chk.setChecked(False)
                return
        self.update_check_label()
        self.plot_signals()

    def update_check_label(self):
        if not self.use_check():
            self.c_lbl.setText("")
        elif self.s is not None and len(self.c) != len(self.s):
            self.c_lbl.setText(f"<span style='color:#c00'>N = {len(self.c)} — "
                               f"длина должна совпадать с опорным "
                               f"({len(self.s)})</span>")
        else:
            self.c_lbl.setText(f"N = {len(self.c)}")

    def plot_signals(self):
        curves = {}
        if self.s is not None:
            curves["опорный"] = self.s
        if self.use_check():
            curves["проверочный"] = self.c
        self.sig_canvas.plot(curves)

    def input_signal(self):
        """Сигнал на входе фильтров без шума: проверочный или опорный."""
        return self.c if self.use_check() else self.s

    def inputs(self):
        """-> (s, σ, x): опорный сигнал, СКО шума, вход фильтров
        (проверочный сигнал + шум)."""
        if self.s is None:
            raise ValueError("Загрузите опорный сигнал из файла")
        c = self.c if self.use_check() else self.s
        if len(c) != len(self.s):
            raise ValueError(f"Длина проверочного сигнала ({len(c)}) не "
                             f"совпадает с длиной опорного ({len(self.s)})")
        sigma = self.sigma_spin.value()
        x = noisy_input(c, sigma, self.seed_spin.value(),
                        self.noise_chk.isChecked(),
                        self.nois if self.use_nois() else None)
        return self.s, sigma, x

    # --- шум из файла ---

    def use_nois(self):
        return (self.noise_chk.isChecked() and self.nois_chk.isChecked()
                and self.nois is not None)

    def update_nois_enabled(self):
        on = self.noise_chk.isChecked()
        self.nois_chk.setEnabled(on)
        self.nois_edit.setEnabled(on and self.nois_chk.isChecked())
        self.nois_btn.setEnabled(on and self.nois_chk.isChecked())
        self.seed_spin.setEnabled(on and not self.use_nois())
        self.update_nois_label()

    def on_nois_toggled(self, on):
        if on and self.nois is None:
            self.open_nois()
            if self.nois is None:
                self.nois_chk.setChecked(False)
                return
        self.update_nois_enabled()

    def open_nois(self):
        start = os.path.dirname(self.nois_edit.text() or self.path_edit.text())
        path, _ = QFileDialog.getOpenFileName(
            self, "Шум Nois", start, "Текст (*.txt *.prn *.dat);;Все файлы (*)")
        if not path:
            return
        try:
            nois, _ = io_files.load_signal(path)
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, "Ошибка чтения шума", str(e))
            return
        self.nois = nois
        self.nois_edit.setText(path)
        self.update_nois_enabled()

    def update_nois_label(self):
        if not self.use_nois():
            self.nois_lbl.setText("")
            return
        n = self.nois
        txt = (f"N = {len(n)}, среднее {n.mean():.4g}, СКО {n.std():.4g} "
               f"(σ для ОСШ берётся из поля)")
        if self.s is not None and len(n) != len(self.s):
            txt = (f"<span style='color:#c00'>N = {len(n)} — длина должна "
                   f"совпадать с опорным ({len(self.s)})</span>")
        self.nois_lbl.setText(txt)
