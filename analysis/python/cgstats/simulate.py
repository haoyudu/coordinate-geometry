"""Synthetic neural RDMs with known structure, for 00_validate."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import TIMES
from .models import Families, model_features, pair_index


def family_composite(loc: pd.DataFrame, pairs: pd.DataFrame, fam: Families, which: str) -> np.ndarray:
    """z-scored equal-weight sum of a family's z-scored model RDMs (pairs,)."""
    ir, ic = pair_index(loc, pairs)
    F = model_features(loc, ir, ic)[:, fam.idx(which)]
    F = (F - F.mean(0)) / F.std(0, ddof=1)
    c = F.sum(1)
    return (c - c.mean()) / c.std(ddof=1)


def ramp(onset_ms: float, rise_ms: float = 80.0, times: np.ndarray = TIMES) -> np.ndarray:
    """0 before onset, rising linearly to 1 over rise_ms, then flat."""
    return np.clip((times - onset_ms) / rise_ms, 0, 1)


def simulate_rdms(n_sub: int, n_pairs: int, rng: np.random.Generator, signal: np.ndarray | None = None,
                  noise_sd: float = 0.04, subject_gain_sd: float = 0.3) -> np.ndarray:
    """(n_sub, T, pairs) accuracies = 0.5 + gain_s * signal(T, pairs) + iid noise."""
    T = len(TIMES)
    out = 0.5 + rng.normal(0, noise_sd, (n_sub, T, n_pairs))
    if signal is not None:
        gains = np.clip(1 + rng.normal(0, subject_gain_sd, n_sub), 0.2, None)
        out += gains[:, None, None] * signal[None]
    return out
