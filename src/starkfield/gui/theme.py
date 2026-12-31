# SPDX-FileCopyrightText: 2026 McCoy Lim
# SPDX-License-Identifier: GPL-3.0-only
"""The look of the desktop program and of the HTML report: colours by role, type, spacing and sizes.

All of them are here, and this module imports no Qt, so that the report can use it (:mod:`.style`
applies it to the program). The colours were built in OKLCH; a test checks the contrast of every
pair in use (WCAG 2.1). The curve colours were checked for colour-vision deficiency: the first
three are distinct for every pair, the six only for neighbours, so the curves also differ in the
shape of their markers. Only the first two are Okabe-Ito colours.

The typeface is Source Sans 3 (Adobe, SIL Open Font License), in :data:`FONTS`.
"""
from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------- colours

LIGHT = {
    "window": "#F2F4F2", "surface": "#FCFEFD", "raised": "#E5E9E6", "text": "#1B211D",
    "muted": "#525A55", "border": "#CDD2CE", "control": "#818882", "accent": "#1D5E35",
    "on_accent": "#FAFDFA", "select": "#D5E9D8", "warn": "#7A4702", "warn_bg": "#FDEED6",
    "error": "#A32321", "error_bg": "#FDE9E7", "grid": "#DFE2DF",
}
DARK = {
    "window": "#141816", "surface": "#1D221F", "raised": "#282E2A", "text": "#E3E7E4",
    "muted": "#AAB2AB", "border": "#3B423D", "control": "#757D76", "accent": "#79CD91",
    "on_accent": "#0B1A0F", "select": "#2C4432", "warn": "#F2C275", "warn_bg": "#3F301B",
    "error": "#FE9B93", "error_bg": "#482422", "grid": "#323733",
}


def _mix(a: str, b: str, share: float) -> str:
    """The colour a ``share`` of the way from a to b."""
    pairs = ((int(a[i:i + 2], 16), int(b[i:i + 2], 16)) for i in (1, 3, 5))
    return "#" + "".join(f"{round(x + share * (y - x)):02X}" for x, y in pairs)


for _colours in (LIGHT, DARK):              # the filled button under the pointer and pressed
    _colours["accent_hover"] = _mix(_colours["accent"], _colours["text"], 0.2)
    _colours["accent_pressed"] = _mix(_colours["accent"], _colours["text"], 0.4)

#: colours of the data curves, always in this order
SERIES = {"light": ("#0072B2", "#D55E00", "#009A86", "#A87400", "#C2417C", "#6A4CE2"),
          "dark": ("#338CED", "#E76624", "#00A888", "#D28E05", "#E24D8B", "#9887EF")}

#: (text colour, background) pairs that the interface uses; at least 4.8 : 1
TEXT_PAIRS = (
    *((t, b) for t in ("text", "muted") for b in ("window", "surface", "raised", "select")),
    ("on_accent", "accent"), ("on_accent", "accent_hover"), ("on_accent", "accent_pressed"),
    ("accent", "window"), ("accent", "surface"), ("accent", "select"),
    ("warn", "window"), ("warn", "surface"), ("warn", "warn_bg"),
    ("error", "window"), ("error", "surface"), ("error", "error_bg"))
#: (edge of a control or ring of focus, what is beside it); at least 3 : 1. On the window or a
#: surface the edge is "control"; beside a fill of hover or choice it is "muted".
EDGE_PAIRS = (("control", "window"), ("control", "surface"),
              ("muted", "raised"), ("muted", "select"),     # the edge on a hover or a chosen row
              *(("accent", b) for b in ("window", "surface", "raised", "select")))


def contrast(a: str, b: str) -> float:
    """WCAG contrast ratio of two colours "#RRGGBB"."""
    def luminance(colour):
        parts = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in parts]
        return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]
    high, low = sorted((luminance(a), luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def system_scheme() -> str:
    """"dark" if the desktop asks for it, else "light"."""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    hints = QApplication.styleHints()
    scheme = hints.colorScheme() if hasattr(hints, "colorScheme") else None
    return "dark" if scheme == Qt.ColorScheme.Dark else "light"


def colours(name: str) -> dict:
    """The colours of "light", "dark" or "system", with "name" and "series"."""
    name = system_scheme() if name == "system" else name
    return dict(DARK if name == "dark" else LIGHT, name=name,
                series=SERIES["dark" if name == "dark" else "light"])


# ---------------------------------------------------------------- type

FAMILY = "Source Sans 3"
FONTS = Path(__file__).parents[1] / "fonts"
#: weight -> (file for the program, file for the report); no other weight is used
FACES = {400: ("SourceSans3-Regular.ttf", "SourceSans3-Regular.ttf.woff2"),
         600: ("SourceSans3-Semibold.ttf", "SourceSans3-Semibold.ttf.woff2")}

BODY_PT = 11.25                 # 15 px at 96 dots per inch
BODY_PT_MAC = 15.0              # macOS counts 72 dots per inch
SCALE = {"title": 1.6, "section": 1.15, "body": 1.0, "caption": 0.9}
MIN_PX = 13                     # no text is smaller
LINE_HEIGHT = 1.45              # of running text, in em
MEASURE = 80                    # characters of running text in one line, at most


# ---------------------------------------------------------------- spacing and sizes, in pixels

XS, S, M, L, XL, XXL = 4, 8, 12, 16, 24, 32
RADIUS = 4
EDGE = 1                        # border of a control
RING = 2                        # ring of keyboard focus
HEIGHT = 30                     # of a button or field
ROW = 32                        # height of a table row
ICON = 16
CHECK = 16                      # box of a check box
BANNER_INDENT = XXL + XS        # text of a message, beside its icon

WINDOW = (1280, 800)
DIALOG = (1100, 640)              # with its title bar and a taskbar, on a 1280 x 720 screen
DIALOG_MINIMUM = (960, 560)
START = (720, 640)                 # of the dialog that starts a project from what is known
START_MINIMUM = (560, 480)
NAV, NAV_MIN = 232, 220
INSPECTOR, INSPECTOR_MIN = 328, 300
PAGE_MIN = 500                  # height of a page under which the window does not go
FIELD_NARROW = 112              # a field for one number
LABEL = 112                     # the column of labels of a form
LIST_ROWS = 6                   # recipe steps that are seen without scrolling
DIALOG_COLUMNS = (240, 420, 440)    # of the import dialog
COLUMN_MIN = 64
BAR = 8                         # height of the progress bar
SCROLL = 12                     # width of a scroll bar

# plots
AXIS_WIDTH = 72
LEGEND_ROW = 28
LEGEND_MOST = 12                # curves a legend lists; more are told apart in the numbers
BAND_ALPHA = 60                 # of the fill of a band, of 255
DIAGRAM_MIN = 240
PLOT_MIN = 280                  # height of a plot under which the page scrolls instead
TABLE_ROWS = 5                  # rows of a table that stay in view before the page scrolls
LINES_TAB = 700                 # of the plot and the table of the lines under it
EXPORT_WIDTH = 1600
STROKE = 1.8                    # of an icon, on its grid of 24
MARKER, MARKER_SMALL, MARKER_RING = 7, 5, 12
LINE, LINE_MODEL, LINE_STRONG = 1.0, 1.5, 2.0


# ---------------------------------------------------------------- the report

_PAGE = """
body{font:1rem/1.55 "Source Sans 3",system-ui,-apple-system,"Segoe UI",sans-serif;
  max-width:60rem;margin:2rem auto;padding:0 24px;color:var(--text);background:var(--surface)}
p,li,summary{max-width:70ch}
h1,h2,h3{font-weight:600;line-height:1.25}
h1{font-size:1.953rem;margin:0 0 16px}
h2{font-size:1.5625rem;margin:32px 0 8px}
h3{font-size:1.25rem;margin:24px 0 8px}
strong,b,th{font-weight:600}
a{color:var(--accent)}
a:focus-visible,summary:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.scroll{overflow-x:auto;margin:8px 0}
table{border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid var(--grid);padding:4px 16px 4px 0;text-align:left;
  vertical-align:top}
th{border-bottom-color:var(--control)}
th.n,td.n{text-align:right;white-space:nowrap}
.warn{background:var(--warn_bg);color:var(--text);border-radius:4px;padding:8px 16px;margin:16px 0}
.warn h2{color:var(--warn);margin:8px 0}
.state{background:var(--raised);border-radius:4px;padding:8px 16px;margin:16px 0;display:flex;
  gap:12px;align-items:flex-start}
.state-warn{background:var(--warn_bg)}
.state-bad{background:var(--error_bg)}
.state p{margin:0}
.state svg{flex:none;width:1.25rem;height:1.25rem;margin-top:.15em;border-radius:0}
.state-warn svg{color:var(--warn)}
.state-bad svg{color:var(--error)}
pre{background:var(--raised);border-radius:4px;padding:12px;overflow-x:auto;font-size:0.875rem}
details{margin:8px 0}
svg{max-width:100%;height:auto;border-radius:4px}
"""
_PRINT = """
@page{size:A4;margin:15mm}
@media print{
body{font-size:10.5pt;margin:0;padding:0;max-width:none}
h2,h3{break-after:avoid}
tr,svg,.warn,.state{break-inside:avoid}
thead{display:table-header-group}
.scroll{overflow:visible}
table{font-size:0.85em;max-width:100%}
th,td{padding-right:8px}
th.n,td.n{white-space:normal}
a{color:inherit;text-decoration:underline}
pre{white-space:pre-wrap}
}
"""


def _variables(colours: dict) -> str:
    return "".join(f"--{name}:{value};" for name, value in colours.items())


def report_css(faces: dict) -> str:
    """The style sheet of the report. faces: weight -> base64 of the font file in WOFF2."""
    fonts = "".join(
        f'@font-face{{font-family:"{FAMILY}";font-weight:{weight};font-style:normal;'
        f'src:url(data:font/woff2;base64,{data}) format("woff2")}}\n'
        for weight, data in faces.items())
    return (fonts + ":root{color-scheme:light dark;" + _variables(LIGHT) + "}\n"
            + "@media screen and (prefers-color-scheme:dark){:root{" + _variables(DARK) + "}}"
            + _PAGE + _PRINT)


# ---------------------------------------------------------------- the drawings of the icons

#: SVG elements on a 24 x 24 grid, stroked in one colour
SHAPES = {
    "new": '<path d="M6 3h8l4 4v14H6z"/><path d="M14 3v4h4"/><path d="M12 11v6M9 14h6"/>',
    "open": '<path d="M3 6h6l2 2h10v11H3z"/><path d="M3 11h18"/>',
    "save": '<path d="M4 4h13l3 3v13H4z"/><path d="M8 4v5h7V4"/><path d="M8 20v-6h8v6"/>',
    "import": '<path d="M12 3v11M7.5 10L12 14.500000L16.500000 10"/><path d="M4 15v5h16v-5"/>',
    "undo": '<path d="M8 5L4 9l4 4"/><path d="M4 9h10a6 6 0 0 1 0 12h-3"/>',
    "redo": '<path d="M16 5l4 4-4 4"/><path d="M20 9H10a6 6 0 0 0 0 12h3"/>',
    "run": '<path d="M7 4l12 8-12 8z"/>',
    "stop": '<path d="M6 6h12v12H6z"/>',
    "report": '<path d="M5 3h14v18H5z"/><path d="M8 17v-4M12 17V9M16 17v-6"/>',
    "ok": '<circle cx="12" cy="12" r="8"/><path d="M8.500000 12.500000l2.500000 2.500000 4.500000-5"/>',
    "todo": '<circle cx="12" cy="12" r="8" stroke-dasharray="3 3"/>',
    "warn": '<path d="M12 4l9 16H3z"/><path d="M12 10v4M12 17v0.5"/>',
    "busy": '<circle cx="12" cy="12" r="8"/><path d="M12 7v5l3 3"/>',
    "down": '<path d="M7 10l5 5 5-5"/>',
    "up": '<path d="M7 14l5-5 5 5"/>',
    "error": '<circle cx="12" cy="12" r="8"/><path d="M9 9l6 6M15 9l-6 6"/>',
    "info": '<circle cx="12" cy="12" r="8"/><path d="M12 11v5M12 8v0.5"/>',
    "fork": '<path d="M12 21v-7L5.5 7.5V4M12 14l6.5-6.5V4"/><path d="M3 6.5L5.5 4 8 6.5M16 6.5L18.5 4 21 6.5"/>',
    "point": '<circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="2.500000"/>',
}
