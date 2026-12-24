"""Unified publication figure style shared across Part 1 (robogrammar-codesign) plots.

Matches the report-wide Sans-Serif art direction (DejaVu Sans, Type 42 vector fonts,
6.5 in print width, 7.0-8.5 pt typography, thin #333333 spines, subtle grid, and
strictly non-colliding semantic colors aligned with Part 2 and Figure 1).
"""
from __future__ import annotations

import matplotlib as mpl
import numpy as np
import seaborn as sns

# Locked semantic palette for Part 1 (Vermilion #D64933 and Cool Blue #1F6AA5 are
# reserved exclusively for Part 2 Reconfigurable vs. Fixed designs).
PALETTE = {
    "mpc": "#5B4B8A",       # Indigo: Closed-Loop (MPPI-MPC)
    "openloop": "#D9822B",  # Amber: Open-Loop (CMA-ES)
    "ghs": "#2A9D8F",       # Teal: GHS
    "mcts": "#356899",      # Slate Blue: MCTS
    "clone": "#C7CCD1",     # Soft Neutral Grey: Repeated clones (never coral/red)
    "grey": "#7F8C8D",      # Neutral reference / static baseline
    "slate": "#5B7C99",     # Secondary neutral slate (2-Limb + Tail / training seed)
    "ink": "#222222",       # Primary text / head arrow
    "spine": "#333333",     # Axis borders
    "grid": "#CCCCCC",      # Light grid
}

PALETTE_ALGO = {"GHS": PALETTE["ghs"], "MCTS": PALETTE["mcts"]}
PALETTE_CTRL = {
    "Closed-Loop (MPPI-MPC)": PALETTE["mpc"],
    "Open-Loop (CMA-ES)": PALETTE["openloop"],
}
PALETTE_ARCHETYPE = {
    "4-Limb Salamander": PALETTE["ghs"],
    "2-Limb + Tail": PALETTE["slate"],
    "2-Limb Biped": PALETTE["openloop"],
    "0-Limb Snake": "#C5C9CE",
}
PALETTE_TERRAIN = {
    "LowTunnel": "#4E79A7",
    "Wall": "#D9822B",
    "Step": "#2A9D8F",
    "Gap": "#A89B3C",
    "NarrowTrench": "#7D4E7B",
    "Flat": "#6C7A89",
}

TEXTWIDTH_IN = 6.50


def use_paper_style(base_pt: float = 7.5) -> None:
    """Apply the unified Sans-Serif publication style globally."""
    sns.reset_orig()
    mpl.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": base_pt,
        "axes.titlesize": base_pt + 0.8,
        "axes.titleweight": "semibold",
        "axes.titlepad": 4.5,
        "axes.labelsize": base_pt + 0.3,
        "axes.labelweight": "normal",
        "axes.labelpad": 3.0,
        "xtick.labelsize": base_pt - 0.3,
        "ytick.labelsize": base_pt - 0.3,
        "legend.fontsize": base_pt - 0.4,
        "legend.frameon": False,
        "legend.handlelength": 1.5,
        "legend.handletextpad": 0.45,
        "legend.columnspacing": 0.9,
        "legend.borderaxespad": 0.25,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "axes.edgecolor": PALETTE["spine"],
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": PALETTE["grid"],
        "grid.linewidth": 0.5,
        "grid.alpha": 0.22,
        "xtick.color": PALETTE["spine"],
        "ytick.color": PALETTE["spine"],
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.pad": 2.2,
        "ytick.major.pad": 2.2,
    })


def style_axes(axes, grid_axis: str = "y") -> None:
    """Apply consistent despining and light grid to one or more Axes."""
    arr = np.atleast_1d(axes).ravel()
    for ax in arr:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(PALETTE["spine"])
        ax.spines["bottom"].set_color(PALETTE["spine"])
        ax.spines["left"].set_linewidth(0.7)
        ax.spines["bottom"].set_linewidth(0.7)
        if grid_axis == "none":
            ax.grid(False)
        else:
            ax.grid(True, axis=grid_axis, color=PALETTE["grid"], linewidth=0.5, alpha=0.22)
        ax.set_axisbelow(True)
