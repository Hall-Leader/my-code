from __future__ import annotations

import numpy as np
import pytest


def _assert_plot_labels_clear(canvas, fig):
    canvas.draw()
    renderer = canvas.get_renderer()
    previous_xlabel = None
    for ax in fig.axes:
        title = ax.title.get_window_extent(renderer)
        xlabel = ax.xaxis.label.get_window_extent(renderer)
        assert 0 <= title.x0 < title.x1 <= fig.bbox.width
        assert title.y1 <= fig.bbox.height
        assert title.y0 >= ax.bbox.y1
        assert xlabel.y0 >= 0
        if previous_xlabel is not None:
            assert previous_xlabel.y0 >= title.y1
        previous_xlabel = xlabel


@pytest.mark.parametrize("compare", [False, True])
def test_waveform_labels_fit_when_resized(compare):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("PyQt5")
    from PyQt5.QtWidgets import QApplication
    from bfda.gui.main_window import _mpl_canvas, plot_compare, plot_signals

    app = QApplication.instance() or QApplication([])
    canvas, fig = _mpl_canvas()
    signal = np.sin(np.arange(4096) * 0.1)
    try:
        canvas.resize(920, 620)
        canvas.show()
        app.processEvents()
        if compare:
            plot_compare(fig, signal, "sample-a.csv", signal, "sample-b.csv")
        else:
            plot_signals(fig, signal, 12_000, "轴承驱动端振动数据采集记录" * 7 + ".csv")
        for width, height in [(920, 620), (600, 330), (1000, 700)]:
            canvas.resize(width, height)
            app.processEvents()
            _assert_plot_labels_clear(canvas, fig)
    finally:
        canvas.close()


def test_waveform_window_resizes_and_returns_plot_to_page():
    pytest.importorskip("onnxruntime")
    pytest.importorskip("PyQt5")
    from PyQt5.QtWidgets import QApplication
    from bfda.gui.main_window import MainWindow, plot_signals

    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    win.show()
    page = win.signal_page
    win.tabs.setCurrentWidget(page)
    try:
        signal = np.sin(np.arange(4096) * 0.1)
        plot_signals(page.fig, signal, 12_000)
        page.btn_expand_plot.click()
        app.processEvents()
        dialog = page.canvas.window()
        assert dialog is not win and dialog.isVisible()
        dialog.resize(650, 380)
        app.processEvents()
        small = page.canvas.size()
        _assert_plot_labels_clear(page.canvas, page.fig)
        dialog.resize(950, 610)
        app.processEvents()
        assert page.canvas.width() > small.width()
        assert page.canvas.height() > small.height()
        _assert_plot_labels_clear(page.canvas, page.fig)
        dialog.close()
        app.processEvents()
        assert page.canvas.window() is win
        assert page.canvas.isVisible()
        assert len(page.fig.axes) == 3
    finally:
        win.close()
