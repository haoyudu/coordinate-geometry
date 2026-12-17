"""Figures (matplotlib) shared by the notebooks."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .inference import ClusterTest

COLORS = {"polar": "#C2410C", "Cartesian": "#1D4ED8", "shared": "#6B7280", "full": "#111827"}


def timecourses(times: np.ndarray, series: dict[str, np.ndarray], clusters: dict[str, ClusterTest] | None = None,
                ylabel: str = "Unique variance (bias-corrected R²)", ax=None, title: str | None = None):
    """series: label -> (participants, T). Mean ± SEM; significant clusters as bars below zero."""
    ax = ax or plt.subplots(figsize=(8, 4.2))[1]
    lo = 0.0
    for lab, X in series.items():
        m, se = X.mean(0), X.std(0, ddof=1) / np.sqrt(len(X))
        c = COLORS.get(lab, None)
        ax.plot(times, m, color=c, lw=1.6, label=lab)
        ax.fill_between(times, m - se, m + se, color=c, alpha=.18, lw=0)
        lo = min(lo, (m - se).min())
    span = ax.get_ylim()[1] - lo
    for i, (lab, ct) in enumerate((clusters or {}).items()):
        y = lo - span * (0.05 + 0.04 * i)
        for r in ct.significant.itertuples():
            ax.plot([r.start_ms - 10, r.end_ms + 10], [y, y], color=COLORS.get(lab, "k"), lw=3, solid_capstyle="butt")
    ax.axhline(0, color="k", lw=.5)
    ax.axvline(0, color="k", lw=.5, ls="--")
    ax.set(xlabel="Time (ms)", ylabel=ylabel, title=title)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper right")
    return ax
