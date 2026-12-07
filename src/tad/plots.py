"""Shared chart style: one blue series, recessive grid, the end of the war marked on every year axis."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from . import paths

SERIES = "#2a78d6"        # categorical slot 1 (blue)
SERIES_2 = "#eb6834"      # slot 2 (orange), only when a second series is needed
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
MARKER = "#8a8984"        # the 2009 reference line: neutral, not a data colour
WAR_END_X = 2009.38       # 18 May as a fraction of 2009


def set_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 9, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
        "xtick.color": INK_2, "ytick.color": INK_2, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "lines.linewidth": 2, "font.size": 9, "legend.frameon": False, "legend.fontsize": 8,
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    })


def mark_war_end(ax, label: bool = True) -> None:
    ax.axvline(WAR_END_X, color=MARKER, lw=1, ls=(0, (3, 3)), zorder=0)
    if label:
        ax.annotate("war ends\n18 May 2009", xy=(WAR_END_X, 1), xycoords=("data", "axes fraction"),
                    xytext=(4, -2), textcoords="offset points", va="top", fontsize=7, color=INK_2)


def year_line(ax, s: pd.Series, title: str, ylabel: str = "", band: pd.Series | None = None,
              fmt: str | None = None, partial_years: tuple[int, ...] = (2015,)) -> None:
    """One measure across years. ``band`` (e.g. 1 s.d.) is drawn as a light ribbon.

    Years in ``partial_years`` (incomplete coverage) are drawn as hollow points.
    """
    x = s.index.astype(int)
    if band is not None:
        ax.fill_between(x, s - band, s + band, color=SERIES, alpha=0.12, lw=0)
    ax.plot(x, s.values, color=SERIES, marker="o", ms=4, mec=SURFACE, mew=1)
    for py in partial_years:
        if py in s.index:
            ax.plot([py], [s[py]], marker="o", ms=5, mfc=SURFACE, mec=SERIES, mew=1.5, ls="")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xticks(range(x.min(), x.max() + 1, 2))
    if fmt:
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: format(v, fmt)))
    mark_war_end(ax, label=False)


def year_grid(df: pd.DataFrame, specs: list[tuple[str, str, str]], ncols: int = 3,
              bands: pd.DataFrame | None = None, suptitle: str | None = None, panel_h: float = 2.4):
    """Small multiples: one panel per (column, title, y-label) in ``specs``, each with its own y-axis."""
    nrows = -(-len(specs) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, panel_h * nrows), sharex=True, squeeze=False)
    for ax, (col, title, ylabel) in zip(axes.flat, specs):
        year_line(ax, df[col], title, ylabel, band=None if bands is None else bands[col])
    for ax in axes.flat[len(specs):]:
        ax.set_visible(False)
    mark_war_end(axes.flat[0], label=True)
    if suptitle:
        fig.suptitle(suptitle, x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout()
    return fig


def save(fig, name: str) -> Path:
    path = paths.FIGURES / f"{name}.png"
    fig.savefig(path)
    return path
