"""Cluster sign-flip tests (step 5, MNE), paired tests (steps 6-7, scipy + pingouin), Holm."""
from __future__ import annotations

from dataclasses import dataclass, field

import mne
import numpy as np
import pandas as pd
import pingouin as pg
from scipy import stats

from .config import ALPHA, N_SIGNFLIP

mne.set_log_level("ERROR")


@dataclass
class ClusterTest:
    t_obs: np.ndarray            # over the tested window
    times: np.ndarray
    threshold: float
    tail: int                    # 1 = greater, 0 = two-sided
    clusters: pd.DataFrame       # start_ms, end_ms, mass, p (sorted by start)
    n_patterns: int
    exact: bool

    @property
    def significant(self) -> pd.DataFrame:
        return self.clusters[self.clusters.p < ALPHA]

    @property
    def min_p(self) -> float:
        return float(self.clusters.p.min()) if len(self.clusters) else 1.0

    def to_dict(self) -> dict:
        return {"threshold": self.threshold, "tail": self.tail, "n_patterns": self.n_patterns,
                "exact": self.exact, "min_p": self.min_p, "clusters": self.clusters.to_dict("records")}


def cluster_test(X: np.ndarray, times: np.ndarray, tail: int, rng: np.random.Generator,
                 n_permutations: int = N_SIGNFLIP) -> ClusterTest:
    """Sign-flip cluster test on X (participants, timepoints in the window).

    Cluster-forming threshold: p < .05 on the one-sample t (one-sided if tail=1,
    two-sided if tail=0); cluster statistic: mass (sum of t); null: maximum cluster
    mass per sign pattern (|mass| for two-sided). MNE enumerates all sign patterns
    when 2^N (2^(N-1) two-sided, by symmetry) <= n_permutations. That gives the
    prereg's exact test for Lu (N = 8) and also for Foster2017 (N = 10, 1024
    patterns; A-020). The p-value counts the observed pattern in the null.
    """
    n = X.shape[0]
    thr = stats.t.ppf(1 - ALPHA, n - 1) if tail == 1 else stats.t.ppf(1 - ALPHA / 2, n - 1)
    t_obs, clusters, pvals, H0 = mne.stats.permutation_cluster_1samp_test(
        X, threshold=thr, tail=tail, n_permutations=n_permutations, rng=rng, out_type="indices")
    rows = [{"start_ms": times[c[0][0]], "end_ms": times[c[0][-1]], "mass": float(t_obs[c[0]].sum()),
             "p": float(p)} for c, p in zip(clusters, pvals)]
    df = pd.DataFrame(rows, columns=["start_ms", "end_ms", "mass", "p"]).sort_values("start_ms", ignore_index=True)
    # Count from the design: MNE skips the permutations (empty H0) when no cluster forms.
    exact = 2 ** (n - (tail == 0)) <= n_permutations
    n_patterns = 2 ** (n - (tail == 0)) if exact else n_permutations
    return ClusterTest(t_obs, times, float(thr), tail, df, n_patterns, exact)


@dataclass
class PairedTest:
    n: int
    mean_a: float
    mean_b: float
    diff: float
    ci: tuple[float, float]
    t: float
    df: int
    p: float
    dz: float
    bf10: float = float("nan")
    note: str = ""               # "constant" when every paired difference is identical
    extra: dict = field(default_factory=dict)

    @property
    def defined(self) -> bool:
        return not np.isnan(self.p)


def paired_test(a: np.ndarray, b: np.ndarray, bayes: bool = False) -> PairedTest | None:
    """Two-sided paired t-test with mean-difference 95% CI, d_z and (optionally) the JZS
    BF10 with r = sqrt(2)/2 (Rouder et al., 2009), from pingouin. Returns None if any
    estimate is missing (not estimable, A-014)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.isnan(a).any() or np.isnan(b).any():
        return None
    d = a - b
    n = len(d)
    if np.std(d, ddof=1) < 1e-9:
        # Identical differences (e.g. every jackknife subaverage of both families peaks at
        # the same 20 ms sample): t is undefined, report the difference only (A-018).
        nan = float("nan")
        return PairedTest(n, a.mean(), b.mean(), d.mean(), (nan, nan), nan, n - 1, nan, nan, nan, "constant")
    res = stats.ttest_rel(a, b)
    ci = res.confidence_interval(0.95)
    bf = float(pg.bayesfactor_ttest(res.statistic, n, paired=True, r=0.707)) if bayes else float("nan")
    return PairedTest(n, a.mean(), b.mean(), d.mean(), (float(ci.low), float(ci.high)), float(res.statistic),
                      n - 1, float(res.pvalue), float(d.mean() / d.std(ddof=1)), bf)


def dz(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    return float(x.mean() / x.std(ddof=1))


def holm(p) -> np.ndarray:
    """Holm-Bonferroni across datasets; NaN entries (test not performed) are skipped."""
    p = np.asarray(p, float)
    return pg.multicomp(p, method="holm")[1] if np.isfinite(p).any() else p
