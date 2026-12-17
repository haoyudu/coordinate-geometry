"""Jackknife onset and peak latencies (prereg step 6; edge cases in DECISIONS.md A-014).

Onset = 50% fractional peak (Kiesel et al., 2008), searched backward from the peak
within 0-1000 ms and linearly interpolated. Per-participant values are retrieved from
the N leave-one-out subaverages with Smulders (2010): L_i = N * mean(J) - (N - 1) * J_i.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import TIMES, WIN_LAT

REASON_PEAK = "(a) peak <= 0"
REASON_AT_ZERO = "(b) peak at 0 ms"
REASON_NO_CROSSING = "(c) no sample below 50% of peak between 0 ms and the peak"


@dataclass
class Latency:
    peak_value: float
    peak_ms: float = np.nan
    onset_ms: float = np.nan
    peak_reason: str = ""
    onset_reason: str = ""


def fractional_peak(v: np.ndarray, times: np.ndarray, fraction: float = 0.5) -> Latency:
    """v, times: one curve restricted to the latency window (first sample = 0 ms)."""
    k = int(np.argmax(v))                     # first maximum
    pk = float(v[k])
    if not np.isfinite(pk) or pk <= 0:
        return Latency(pk, peak_reason=REASON_PEAK, onset_reason=REASON_PEAK)
    out = Latency(pk, peak_ms=float(times[k]))
    if k == 0:
        out.onset_reason = REASON_AT_ZERO
        return out
    level = fraction * pk
    below = np.flatnonzero(v[:k] < level)
    if not len(below):
        out.onset_reason = REASON_NO_CROSSING
        return out
    j = below[-1]
    out.onset_ms = float(times[j] + (level - v[j]) / (v[j + 1] - v[j]) * (times[j + 1] - times[j]))
    return out


def smulders(J: np.ndarray) -> np.ndarray:
    n = len(J)
    if np.isnan(J).any():
        return np.full(n, np.nan)
    return n * J.mean() - (n - 1) * J


@dataclass
class Jackknife:
    subaverages: pd.DataFrame     # one row per left-out participant
    peak: np.ndarray              # per-participant (Smulders); all NaN if any undefined
    onset: np.ndarray
    grand: Latency                # the grand-average curve, descriptive

    @property
    def onset_spread_ms(self) -> float:
        """Range of subaverage onsets. Subaverages share N-2 participants, so a large
        spread flags an unstable curve (e.g. competing peaks); Smulders retrieval
        multiplies it by N - 1 in the per-participant values (diagnostic, A-018)."""
        o = self.subaverages.onset_ms.dropna()
        return float(o.max() - o.min()) if len(o) else np.nan

    @property
    def n_distinct_peaks(self) -> int:
        return int(self.subaverages.peak_ms.dropna().nunique())

    @property
    def undefined(self) -> pd.DataFrame:
        s = self.subaverages
        return s[s.peak_reason.ne("") | s.onset_reason.ne("")]


def jackknife(X: np.ndarray, subjects: list[str], times: np.ndarray = TIMES,
              window: np.ndarray = WIN_LAT) -> Jackknife:
    n = X.shape[0]
    subs = (X.sum(axis=0) - X) / (n - 1)
    lats = [fractional_peak(s[window], times[window]) for s in subs]
    tab = pd.DataFrame([vars(l) for l in lats]).assign(left_out=subjects)
    return Jackknife(tab, smulders(tab.peak_ms.to_numpy()), smulders(tab.onset_ms.to_numpy()),
                     fractional_peak(X.mean(axis=0)[window], times[window]))
