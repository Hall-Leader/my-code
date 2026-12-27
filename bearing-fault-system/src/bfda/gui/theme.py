"""应用级视觉主题：集中管理颜色、字体、控件尺寸与交互状态。"""

from PyQt5.QtGui import QFont, QPalette, QColor


APP_QSS = r"""
* {
    font-family: "Microsoft YaHei UI", "Source Han Sans SC", sans-serif;
    font-size: 15px;
}
QWidget { color: #1d2a2e; }
QMainWindow, QDialog, QWidget#appShell { background: #f2f5f3; }
QFrame#appHeader {
    background: #123b3a;
    border: 1px solid #123b3a;
    border-radius: 12px;
}
QLabel#appKicker {
    color: #9ed9cd;
    font-family: "Bahnschrift", "Consolas", monospace;
    font-size: 11px;
    font-weight: 600;
}
QLabel#appTitle {
    color: #f7faf8;
    font-family: "Source Han Sans SC", "Microsoft YaHei UI", sans-serif;
    font-size: 24px;
    font-weight: 700;
}
QLabel#appSubtitle { color: #c4d8d3; font-size: 14px; }
QFrame#introCard {
    background: #e8f2ed;
    border: 1px solid #bfd7ce;
    border-left: 4px solid #0f6b63;
    border-radius: 10px;
}
QLabel#introTitle { color: #0c4a45; font-size: 18px; font-weight: 700; }
QLabel#introText { color: #354a48; font-size: 14px; }
QLabel#statStrip {
    padding: 10px 14px;
    color: #3d504d;
    background: #e8f0ec;
    border: 1px solid #d2dfda;
    border-left: 3px solid #0f6b63;
    border-radius: 6px;
}
/* HTML 超链接按钮：QPushButton 在部分窗口管理器上会被拖放过滤器吃掉点击，
   改用 QLabel + 富文本 <a href>，点击由 linkActivated 驱动，行为可验证。 */
QLabel#guideLink {
    padding: 10px 18px;
    background: #20524f;
    border: 1px solid #6e9991;
    border-radius: 8px;
}
QLabel#guideLink:hover { background: #2b6560; border-color: #d5a94e; }
QTabWidget::pane { border: 0; background: transparent; }
QTabBar::tab {
    min-width: 84px;
    min-height: 24px;
    padding: 9px 15px;
    margin: 10px 4px 8px 0;
    color: #526164;
    background: transparent;
    border: 1px solid transparent;
    border-radius: 8px;
}
QTabBar::tab:hover { color: #123b3a; background: #e4ece8; }
QTabBar::tab:selected {
    color: #0c4a45;
    background: #d8eae5;
    border-color: #bdd8d1;
    font-weight: 600;
}
QTabBar::tab:focus { border: 2px solid #0f6b63; }
QPushButton {
    min-height: 40px;
    padding: 0 16px;
    color: #26383b;
    background: #ffffff;
    border: 1px solid #c9d5d1;
    border-radius: 8px;
}
QPushButton:hover { color: #0c4a45; background: #eef6f3; border-color: #76a89e; }
QPushButton:pressed { background: #dcebe6; }
QPushButton:focus { border: 2px solid #0f6b63; }
QPushButton:disabled { color: #899593; background: #e9eeeb; border-color: #d9e0dd; }
QPushButton[primary="true"] {
    color: #ffffff;
    background: #0f6b63;
    border-color: #0f6b63;
    font-weight: 600;
}
QPushButton[primary="true"]:hover { color: #ffffff; background: #0b5953; border-color: #0b5953; }
QPushButton[primary="true"]:pressed { background: #084842; }
QPushButton[danger="true"] { color: #9b342e; }
QPushButton[danger="true"]:hover { background: #fff0ed; border-color: #c98178; }
QComboBox {
    min-height: 40px;
    padding: 0 32px 0 12px;
    color: #26383b;
    background: #ffffff;
    border: 1px solid #c9d5d1;
    border-radius: 8px;
}
QComboBox:hover, QComboBox:focus { border: 2px solid #0f6b63; }
QComboBox:disabled { color: #899593; background: #e9eeeb; }
QComboBox::drop-down { width: 30px; border: 0; }
QComboBox QAbstractItemView {
    color: #26383b;
    background: #ffffff;
    border: 1px solid #b8c8c3;
    selection-color: #0c4a45;
    selection-background-color: #d8eae5;
    padding: 4px;
}
QPlainTextEdit, QTextBrowser, QListWidget, QLineEdit {
    color: #26383b;
    background: #ffffff;
    border: 1px solid #d6e0dc;
    border-radius: 10px;
    padding: 10px;
    selection-color: #ffffff;
    selection-background-color: #0f6b63;
}
QLineEdit { min-height: 24px; padding: 7px 11px; }
QPlainTextEdit:focus, QTextBrowser:focus, QListWidget:focus, QLineEdit:focus {
    border: 2px solid #0f6b63;
}
QPlainTextEdit[readOnly="true"], QTextBrowser[readOnly="true"] { background: #fbfcfb; }
QTableWidget {
    color: #26383b;
    background: #ffffff;
    alternate-background-color: #f3f7f5;
    border: 1px solid #d6e0dc;
    border-radius: 10px;
    gridline-color: #e4ebe8;
    selection-color: #173e3a;
    selection-background-color: #dcece7;
}
QTableWidget::item { padding: 8px; border: 0; }
QTableWidget::item:selected { background: #dcece7; }
QHeaderView::section {
    color: #405154;
    background: #e7eeea;
    padding: 9px 9px;
    border: 0;
    border-right: 1px solid #d6e0dc;
    border-bottom: 1px solid #cbd8d3;
    font-weight: 600;
}
QHeaderView::section:last { border-right: 0; }
QGroupBox {
    color: #314b48;
    background: #ffffff;
    border: 1px solid #d6e0dc;
    border-radius: 10px;
    margin-top: 14px;
    padding-top: 12px;
    font-weight: 600;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
    color: #314b48;
    background: #f2f5f3;
}
QCheckBox { spacing: 9px; min-height: 32px; }
QCheckBox::indicator { width: 18px; height: 18px; }
QCheckBox:focus { outline: none; }
QProgressBar {
    min-height: 16px;
    color: #173e3a;
    background: #e1e9e5;
    border: 0;
    border-radius: 9px;
    text-align: center;
}
QProgressBar::chunk { background: #0f6b63; border-radius: 9px; }
QStatusBar { color: #526360; background: #e7eeea; border-top: 1px solid #d6e0dc; }
QStatusBar::item { border: 0; }
QStatusBar QLabel { padding: 3px 6px; }
QSplitter::handle { background: #dfe7e3; }
QSplitter::handle:vertical { height: 5px; }
QSplitter::handle:horizontal { width: 5px; }
QToolTip {
    color: #f7faf8;
    background: #173e3a;
    border: 1px solid #5d8b82;
    padding: 7px;
}
QScrollBar:vertical { width: 12px; background: #eef2ef; margin: 2px; }
QScrollBar::handle:vertical { min-height: 32px; background: #aebfba; border-radius: 5px; }
QScrollBar::handle:vertical:hover { background: #769c93; }
QScrollBar:horizontal { height: 12px; background: #eef2ef; margin: 2px; }
QScrollBar::handle:horizontal { min-width: 32px; background: #aebfba; border-radius: 5px; }
QScrollBar::handle:horizontal:hover { background: #769c93; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
"""


def apply_theme(app) -> None:
    """应用统一主题；只改变外观，不改变任何业务行为。"""

    app.setStyle("Fusion")
    font = QFont("Microsoft YaHei UI", 10)
    font.setPointSizeF(10.5)
    font.setStyleStrategy(QFont.PreferAntialias)
    app.setFont(font)

    palette = QPalette()
    roles = {
        QPalette.Window: "#f2f5f3",
        QPalette.WindowText: "#1d2a2e",
        QPalette.Base: "#ffffff",
        QPalette.AlternateBase: "#f3f7f5",
        QPalette.Text: "#26383b",
        QPalette.Button: "#ffffff",
        QPalette.ButtonText: "#26383b",
        QPalette.ToolTipBase: "#173e3a",
        QPalette.ToolTipText: "#f7faf8",
        QPalette.Highlight: "#0f6b63",
        QPalette.HighlightedText: "#ffffff",
        QPalette.Link: "#0f6b63",
        QPalette.PlaceholderText: "#788784",
    }
    for role, value in roles.items():
        palette.setColor(role, QColor(value))
    app.setPalette(palette)
    app.setStyleSheet(APP_QSS)
