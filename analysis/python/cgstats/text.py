"""Number formatting and sentence builders for the plain-language reports."""
from __future__ import annotations

import math

from .inference import ClusterTest, PairedTest


def fmt(x, d: int = 2) -> str:
    return "NA" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def fmt_p(p) -> str:
    if p is None or math.isnan(p):
        return "p undefined"
    return "p < .001" if p < .001 else "p = " + f"{p:.3f}".lstrip("0")


def fmt_bf(b) -> str:
    if b is None or math.isnan(b):
        return "NA"
    return f"{b:.1e}" if (b >= 100 or b < .01) else f"{b:.2f}"


def fmt_pct(x, d: int = 0) -> str:
    return f"{100 * x:.{d}f}%"


def listing(items) -> str:
    items = list(items)
    if not items:
        return "none"
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def n_of(k: int, noun: str, plural: str | None = None) -> str:
    return f"{k} {noun if k == 1 else (plural or noun + 's')}"


def bf_word(b) -> str:
    if b is None or math.isnan(b):
        return "not computed"
    if b > 3:
        return "moderate or stronger evidence for a difference"
    if b < 1 / 3:
        return "moderate or stronger evidence for no difference"
    return "inconclusive"


def describe_clusters(ct: ClusterTest, what: str) -> str:
    cl, sig = ct.clusters, ct.significant
    if not len(cl):
        return f"No time point exceeded the cluster-forming threshold for {what}."
    if not len(sig):
        return (f"For {what}, {n_of(len(cl), 'candidate cluster')} formed, but none was significant "
                f"(smallest {fmt_p(ct.min_p)}).")
    parts = [f"{r.start_ms:.0f} to {r.end_ms:.0f} ms (mass = {r.mass:.1f}, {fmt_p(r.p)})" for r in sig.itertuples()]
    return f"For {what}, {n_of(len(sig), 'significant cluster')} {'was' if len(sig) == 1 else 'were'} found: " \
           + "; ".join(parts) + "."


def describe_paired(t: PairedTest | None, what: str, unit: str = "ms", d: int = 0, bf: bool = False) -> str:
    if t is None:
        return f"The {what} comparison is **not estimable**: at least one jackknife subaverage had an undefined {what} (A-014)."
    u = f" {unit}" if unit else ""
    head = f"Polar {what} averaged {fmt(t.mean_a, d)}{u} and Cartesian {fmt(t.mean_b, d)}{u}"
    if t.note == "constant":
        return (head + f". Every participant has the same difference (**{fmt(t.diff, d)}{u}**), "
                "so the t-test is undefined.")
    bf_txt = f", BF<sub>10</sub> = {fmt_bf(t.bf10)}, {bf_word(t.bf10)}" if bf else ""
    return (head + f". The difference (polar − Cartesian) was **{fmt(t.diff, d)}{u}** "
            f"(95% CI {fmt(t.ci[0], d)} to {fmt(t.ci[1], d)}; t({t.df}) = {fmt(t.t)}, {fmt_p(t.p)}, "
            f"d<sub>z</sub> = {fmt(t.dz)}{bf_txt}).")
