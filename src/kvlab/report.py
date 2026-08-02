"""Presentation helpers -- readable, sectioned output for long experiment runs.

A sweep prints hundreds of lines across three models and four strategies. Raw prints and
`DataFrame.to_string()` make it almost impossible to see where one run ends and the next
begins, or which number is the result and which is progress noise. Everything here is
plain text so it renders identically in Colab, a terminal, and a saved .ipynb.

Conventions used throughout:
    banner()   a new model or major phase
    section()  a step within one model
    table()    any set of results with more than one row
    callout()  the finding -- what a reader should take away
    note()     a caveat attached to the number just above it
"""
from __future__ import annotations

WIDTH = 78

# Box-drawing sets. ASCII is the fallback for consoles that mangle UTF-8.
_UNI = dict(tl="╭", tr="╮", bl="╰", br="╯", h="─", v="│", lj="├", rj="┤",
            tj="┬", bj="┴", x="┼", heavy="━")
_ASCII = dict(tl="+", tr="+", bl="+", br="+", h="-", v="|", lj="+", rj="+",
              tj="+", bj="+", x="+", heavy="=")
B = _UNI


def use_ascii(flag: bool = True) -> None:
    """Fall back to ASCII box drawing if the console mangles UTF-8."""
    global B
    B = _ASCII if flag else _UNI


def rule(char: str | None = None, width: int = WIDTH) -> str:
    return (char or B["h"]) * width


def banner(title: str, subtitle: str = "", width: int = WIDTH) -> str:
    """A major section -- one model, or one phase of the study."""
    out = ["", rule(B["heavy"], width), f"  {title}"]
    if subtitle:
        out.append(f"  {subtitle}")
    out.append(rule(B["heavy"], width))
    return "\n".join(out)


def section(title: str, width: int = WIDTH) -> str:
    """A step inside a section."""
    pad = max(3, width - len(title) - 4)
    return f"\n{B['h'] * 2} {title} {B['h'] * pad}"


def kv(pairs: dict, indent: str = "  ", gap: int = 2, width: int = WIDTH) -> str:
    """Aligned key/value block, for run parameters. Long values wrap and stay aligned."""
    if not pairs:
        return ""
    w = max(len(str(k)) for k in pairs)
    avail = max(20, width - len(indent) - w - gap)
    out = []
    for k, v in pairs.items():
        lines = _wrap(str(v), avail)
        out.append(f"{indent}{str(k):<{w + gap}}{lines[0]}")
        out.extend(f"{indent}{'':<{w + gap}}{ln}" for ln in lines[1:])
    return "\n".join(out)


def table(headers: list, rows: list, aligns: str | None = None,
          highlight: int | None = None, indent: str = "  ",
          max_width: int = WIDTH) -> str:
    """Box-drawn table with automatic column widths and wrapping.

    `aligns` is one character per column: 'l' or 'r'. `highlight` marks a row index --
    the row a reader should look at first, flagged rather than colour-coded so it
    survives copy-paste into a document.

    Long prose columns are WRAPPED rather than allowed to run off the page. Without this
    an explanation column pushes the table to 150+ characters, which wraps at whatever
    width the reader's window happens to be and destroys the alignment entirely.
    """
    body = [[("" if c is None else str(c)) for c in r] for r in rows]
    head = [str(h) for h in headers]
    ncol = len(head)
    aligns = (aligns or "l" + "r" * (ncol - 1))[:ncol].ljust(ncol, "r")

    widths = _fit_widths(head, body, ncol, len(MARK), indent, max_width)
    body, remap = _wrap_body(body, widths, len(MARK))
    # Headers go through the same wrapper: a shrunk column overflows just as
    # easily on the header row, and that break is harder to spot by eye.
    head_rows, _ = _wrap_body([head], widths, len(MARK))
    return _draw(head_rows, body, remap, widths, aligns, highlight, indent)


MARK = "> "


def _fit_widths(head, body, ncol, mark_len, indent, max_width) -> list:
    """Natural column widths, then shrink the widest until the table fits the page."""
    widths = [max(len(head[i]), *(len(r[i]) for r in body)) if body else len(head[i])
              for i in range(ncol)]
    widths[0] += mark_len                       # room for the highlight marker
    budget = max_width - len(indent) - (ncol + 1) - 2 * ncol
    for _ in range(400):
        if sum(widths) <= budget:
            break
        widest = widths.index(max(widths))
        if widths[widest] <= 6:
            break
        widths[widest] -= 1
    return widths


def _wrap_body(body, widths, mark_len):
    """Wrap each cell to its column, expanding one logical row into several printed ones.

    `remap[i]` is the original row index for the first printed line of that row, and None
    for continuation lines -- so the highlight marker is drawn once, not on every line.
    """
    # Column 0's width includes the marker, so it must wrap narrower by exactly that much
    # or its content overflows the cell.
    wrap_at = [w - (mark_len if i == 0 else 0) for i, w in enumerate(widths)]
    out, remap = [], []
    for ri, r in enumerate(body):
        cells = [_wrap(c, wrap_at[i]) or [""] for i, c in enumerate(r)]
        for line_no in range(max(len(c) for c in cells)):
            out.append([c[line_no] if line_no < len(c) else "" for c in cells])
            remap.append(ri if line_no == 0 else None)
    return out, remap


def _draw(head_rows, body, remap, widths, aligns, highlight, indent) -> str:
    def edge(l, m, r):
        return indent + l + m.join(B["h"] * (w + 2) for w in widths) + r

    def row(cells, pre=""):
        out = []
        for i, c in enumerate(cells):
            c = (pre + c) if i == 0 else c
            out.append(f" {c:<{widths[i]}} " if aligns[i] == "l"
                       else f" {c:>{widths[i]}} ")
        return indent + B["v"] + B["v"].join(out) + B["v"]

    blank = " " * len(MARK)
    lines = [edge(B["tl"], B["tj"], B["tr"])]
    lines += [row(h) for h in head_rows]
    lines.append(edge(B["lj"], B["x"], B["rj"]))
    lines += [row(r, MARK if remap[i] is not None and remap[i] == highlight else blank)
              for i, r in enumerate(body)]
    lines.append(edge(B["bl"], B["bj"], B["br"]))
    return "\n".join(lines)


def callout(lines, title: str = "FINDING", indent: str = "  ") -> str:
    """The takeaway. Set apart so it is not lost among progress output."""
    if isinstance(lines, str):
        lines = [lines]
    inner = WIDTH - len(indent) - 4
    wrapped = []
    for ln in lines:
        wrapped.extend(_wrap(ln, inner) if len(ln) > inner else [ln])
    top = f"{indent}{B['tl']}{B['h']} {title} " + B["h"] * max(0, inner - len(title) - 1) + B["tr"]
    mid = [f"{indent}{B['v']} {ln:<{inner}} {B['v']}" for ln in wrapped]
    bot = f"{indent}{B['bl']}{B['h'] * (inner + 2)}{B['br']}"
    return "\n".join([top, *mid, bot])


def note(text: str, indent: str = "  ") -> str:
    """A caveat tied to the number immediately above."""
    inner = WIDTH - len(indent) - 6
    return "\n".join(f"{indent}   {ln}" for ln in (_wrap(text, inner)
                                                   if len(text) > inner else [text]))


def _wrap(text: str, width: int) -> list:
    """Wrap on spaces, hard-breaking any single token that is wider than the column.

    The hard break matters: model identifiers like `Phi-3.5-mini-instruct` contain no
    spaces, so a space-only wrapper leaves them at full length and they punch straight
    through the right-hand border of the table.
    """
    if width < 1:
        return [text]
    out, cur = [], ""
    for w in text.split():
        while len(w) > width:                  # unbreakable token: split it
            if cur:
                out.append(cur)
                cur = ""
            out.append(w[:width])
            w = w[width:]
        if len(cur) + len(w) + 1 > width and cur:
            out.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        out.append(cur)
    return out or [""]


def bar(value: float, largest: float, width: int = 24, char: str = "█") -> str:
    """Inline proportional bar, so relative sizes are visible without a plot."""
    if largest <= 0:
        return ""
    n = max(0, min(width, round(value / largest * width)))
    return char * n + "·" * (width - n)


def progress(current: int, total: int, label: str, extra: str = "") -> str:
    pct = current / total * 100 if total else 0
    return f"    {bar(current, total, 20)} {pct:5.1f}%  {current:>9,} {label}  {extra}"


def fmt_bytes(n: float) -> str:
    for unit, div in (("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if abs(n) >= div:
            return f"{n / div:.2f} {unit}"
    return f"{n:.0f} B"


def fmt_precision(nbits: int) -> str:
    return "FP16" if nbits == 16 else f"INT{nbits}"
