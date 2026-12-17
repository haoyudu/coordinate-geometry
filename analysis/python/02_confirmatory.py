"""02 · Confirmatory results across datasets: Holm correction, the H2 gate, Bayes factors.

Needs results/py/stats/<dataset>/ from 01_dataset.py for all six datasets.
    python analysis/python/02_confirmatory.py
    marimo export html analysis/python/02_confirmatory.py -o out.html
"""
import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    import sys

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    sys.path.insert(0, str(mo.notebook_dir()))
    from cgstats import config, inference, plots
    from cgstats.text import bf_word, fmt, fmt_bf, fmt_p, listing, n_of
    return bf_word, config, fmt, fmt_bf, fmt_p, inference, json, listing, mo, n_of, np, pd, plots, plt


@app.cell
def _(config, json, mo, np):
    _dir = config.OUT_DIR / "stats"
    _missing = [d for d in config.DATASETS if not (_dir / d / "summary.json").exists()]
    mo.stop(bool(_missing), mo.md(f"**Run 01_dataset.py first for:** {', '.join(_missing)}"))
    S = {d: json.loads((_dir / d / "summary.json").read_text()) for d in config.DATASETS}
    TC = {d: dict(np.load(_dir / d / "timecourses.npz")) for d in config.DATASETS}
    mo.md("# 02 · Confirmatory results across datasets\n\n"
          "All six datasets were analysed separately with identical code (report 01). This report applies the "
          "corrections that span datasets: Holm–Bonferroni within each test family, across the datasets in which "
          "that test is performed. H2 is tested only where both families meet H1. Cluster tests additionally "
          "control the family-wise error rate across time points within each dataset.")
    return S, TC


@app.cell
def _(S, config, pd):
    mc = pd.DataFrame([{"dataset": d, "N": s["n"], "locations": s["n_locations"],
                        "decoding_p": s["tests"]["decoding"]["min_p"], "full_model_p": s["tests"]["full_model"]["min_p"]}
                       for d, s in S.items()])
    mc["both_met"] = (mc.decoding_p < config.ALPHA) & (mc.full_model_p < config.ALPHA)
    return (mc,)


@app.cell
def _(listing, mc, mo):
    _fail = mc.dataset[~mc.both_met].tolist()
    mo.vstack([mo.md(f"""
## Manipulation checks

Location was decodable above chance in **{(mc.decoding_p < .05).sum()} of 6** datasets, and the bias-corrected full
model fitted the neural RDMs in **{(mc.full_model_p < .05).sum()} of 6**.
{"Both checks were met in every dataset." if not _fail else f"Checks were not met in {listing(_fail)}; read results there with that in mind."}
"""), mo.ui.table(mc.round(4), selection=None)])
    return


@app.cell
def _(S, config, inference, pd):
    h1 = pd.DataFrame([{
        "dataset": d,
        "polar_p": s["tests"]["uv_polar"]["min_p"], "cartesian_p": s["tests"]["uv_cartesian"]["min_p"],
        "diff_p": s["tests"]["uv_diff"]["min_p"],
        "polar_dz": inference.dz(s["strength"]["polar"]), "cartesian_dz": inference.dz(s["strength"]["cartesian"]),
        "unique_share_polar": s["collinearity"]["unique_polar"],
        "unique_share_cartesian": s["collinearity"]["unique_cartesian"]} for d, s in S.items()])
    for _f in ("polar", "cartesian", "diff"):
        h1[f"{_f}_p_holm"] = inference.holm(h1[f"{_f}_p"])
    h1["polar_met"] = h1.polar_p_holm < config.ALPHA
    h1["cartesian_met"] = h1.cartesian_p_holm < config.ALPHA
    gated = h1.dataset[h1.polar_met & h1.cartesian_met].tolist()
    return gated, h1


@app.cell
def _(h1, listing, mo):
    _both = h1.polar_met & h1.cartesian_met
    _low = h1.dataset[h1[["unique_share_polar", "unique_share_cartesian"]].min(axis=1) < .3].tolist()
    _cols = ["dataset", "polar_p", "polar_p_holm", "polar_dz", "cartesian_p", "cartesian_p_holm", "cartesian_dz", "diff_p_holm"]
    mo.vstack([mo.md(f"""
## H1: unique variance of each family

The p-value of each dataset is that of its most significant cluster between 0 and 1800 ms; d<sub>z</sub> is for
the mean unique variance over 0–1000 ms against zero. After Holm correction across the six datasets:

- **Polar** unique variance exceeded zero in **{h1.polar_met.sum()} of 6** datasets ({listing(h1.dataset[h1.polar_met])}).
- **Cartesian** unique variance exceeded zero in **{h1.cartesian_met.sum()} of 6** ({listing(h1.dataset[h1.cartesian_met])}).
- **Both** families carried unique variance in {_both.sum()}, **only polar** in {(h1.polar_met & ~h1.cartesian_met).sum()},
  **only Cartesian** in {(~h1.polar_met & h1.cartesian_met).sum()} and **neither** in {(~h1.polar_met & ~h1.cartesian_met).sum()}.
- The **polar − Cartesian difference over time** was significant in {(h1.diff_p_holm < .05).sum()}
  ({listing(h1.dataset[h1.diff_p_holm < .05])}).

**Sensitivity (A-013).** In {listing(_low)}, under 30% of an equal-weight code from one of the families is unique
to it, so a non-significant H1 result there is weak evidence that the code is absent.
"""), mo.ui.table(h1[_cols].round(4), selection=None)])
    return


@app.cell
def _(S, TC, config, plots, plt):
    _fig, _axes = plt.subplots(3, 2, figsize=(10, 9.5), sharex=True)
    for _ax, _d in zip(_axes.flat, config.DATASETS):
        plots.timecourses(TC[_d]["times"], {"polar": TC[_d]["corrected_uv_polar"],
                                            "Cartesian": TC[_d]["corrected_uv_cartesian"]},
                          ax=_ax, title=f"{_d} (N = {S[_d]['n']})", ylabel="")
    _fig.supylabel("Unique variance (bias-corrected R²)")
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(S, gated, inference, pd):
    def _rows(test):
        out = []
        for d in gated:
            t = S[d][test]
            if t is None:
                out.append({"dataset": d, "estimable": False})
            else:
                out.append({"dataset": d, "estimable": True, "polar_ms": t["mean_a"], "cartesian_ms": t["mean_b"],
                            "diff_ms": t["diff"], "ci_low": t["ci"][0], "ci_high": t["ci"][1], "t": t["t"],
                            "df": t["df"], "p": t["p"], "dz": t["dz"], "bf10": t["bf10"], "note": t["note"],
                            "onset_spread_polar": S[d]["jackknife"]["polar"]["onset_spread_ms"],
                            "onset_spread_cartesian": S[d]["jackknife"]["cartesian"]["onset_spread_ms"]})
        df = pd.DataFrame(out, columns=["dataset", "estimable", "polar_ms", "cartesian_ms", "diff_ms", "ci_low", "ci_high",
                                        "t", "df", "p", "dz", "bf10", "note", "onset_spread_polar", "onset_spread_cartesian"])
        # Not estimable / undefined tests are not performed, so they drop out of the Holm family.
        df["p_holm"] = inference.holm(df.p.astype(float)) if len(df) else []
        return df

    h2a, h2b = _rows("h2a"), _rows("h2b")
    return h2a, h2b


@app.cell
def _(bf_word, fmt, fmt_bf, fmt_p, gated, h2a, h2b, listing, mo, n_of):
    def _sent(r, what, bayes):
        if not r.estimable:
            return f"In {r.dataset}, the {what} comparison was **not estimable** (an undefined jackknife subaverage; A-014)."
        if r.note == "constant":
            return (f"In {r.dataset}, every participant had the same {what} difference ({fmt(r.diff_ms, 0)} ms), "
                    f"so the {what} test is undefined.")
        bf = f", BF<sub>10</sub> = {fmt_bf(r.bf10)}, {bf_word(r.bf10)}" if bayes else ""
        return (f"In {r.dataset}, polar {what} was {fmt(r.polar_ms, 0)} ms and Cartesian {fmt(r.cartesian_ms, 0)} ms, "
                f"a difference of **{fmt(r.diff_ms, 0)} ms** (95% CI {fmt(r.ci_low, 0)} to {fmt(r.ci_high, 0)}; "
                f"t({r.df:.0f}) = {fmt(r.t)}, {fmt_p(r.p)}, Holm-corrected {fmt_p(r.p_holm)}, d<sub>z</sub> = {fmt(r.dz)}{bf}).")

    if not gated:
        _txt = ("**No dataset had both families meeting H1 after Holm correction, so H2, including the primary "
                "outcome H2a, was not tested in any dataset**, as preregistered. Latencies in report 01 are descriptive only.")
    else:
        _txt = (f"Both families met H1 in **{n_of(len(gated), 'dataset')}** ({listing(gated)}); H2 is tested there only.\n\n"
                "**H2a, onset (primary outcome).** " + " ".join(_sent(r, "onset", True) for r in h2a.itertuples())
                + " Polar-first was the expected direction; the test is two-sided.\n\n"
                "**H2b, peak latency.** " + " ".join(_sent(r, "peak", True) for r in h2b.itertuples())
                + "\n\nThe onset spread columns give the range of jackknife subaverage onsets (ms). A large spread means "
                "the onset is unstable and the per-participant values are inflated by N − 1 (diagnostic).")
    mo.vstack([mo.md("## H2: latency differences (only where both families meet H1)\n\n" + _txt),
               mo.ui.table(h2a.round(3), selection=None, label="H2a: onset (ms)") if gated else mo.md(""),
               mo.ui.table(h2b.round(3), selection=None, label="H2b: peak (ms)") if gated else mo.md("")])
    return


@app.cell
def _(S, inference, pd):
    h3 = pd.DataFrame([{"dataset": d, "polar": s["h3"]["mean_a"], "cartesian": s["h3"]["mean_b"], "diff": s["h3"]["diff"],
                        "ci_low": s["h3"]["ci"][0], "ci_high": s["h3"]["ci"][1], "t": s["h3"]["t"], "df": s["h3"]["df"],
                        "p": s["h3"]["p"], "dz": s["h3"]["dz"]} for d, s in S.items()])
    h3["p_holm"] = inference.holm(h3.p)
    return (h3,)


@app.cell
def _(fmt, h3, listing, mo):
    _sig = h3[h3.p_holm < .05]
    mo.vstack([mo.md(f"""
## H3: strength (mean unique variance over 0–1000 ms)

After Holm correction, polar and Cartesian strength differed in **{len(_sig)} of 6** datasets: polar was stronger in
{len(_sig[_sig['diff'] > 0])} ({listing(_sig.dataset[_sig['diff'] > 0])}) and Cartesian in {len(_sig[_sig['diff'] < 0])}
({listing(_sig.dataset[_sig['diff'] < 0])}). Across all six datasets the difference (polar − Cartesian) ranged from
{fmt(h3['diff'].min(), 4)} to {fmt(h3['diff'].max(), 4)} (d<sub>z</sub> from {fmt(h3.dz.min())} to {fmt(h3.dz.max())}).
"""), mo.ui.table(h3.round(4), selection=None)])
    return


@app.cell
def _(config, gated, h1, h2a, h2b, h3, mc, mo):
    _out = config.OUT_DIR / "stats" / "confirmatory_summary.json"
    _tables = {"manipulation": mc, "h1": h1, "h2a": h2a, "h2b": h2b, "h3": h3}
    _out.write_text("{\n" + f' "gated": {list(gated)!r},\n'.replace("'", '"')
                    + ",\n".join(f' "{k}": {v.to_json(orient="records")}' for k, v in _tables.items()) + "\n}\n")
    mo.md(f"Saved `{_out.relative_to(config.ROOT)}`.")
    return


if __name__ == "__main__":
    app.run()
