"""10 · Exploratory simulations X-001a, X-002, X-005 (DECISIONS.md section 4). No EEG is used.

X-001a  Does a frame-free code (accuracy depends only on Euclidean distance) create polar or
        Cartesian unique variance, and does the answer depend on the curve's shape?
X-002   How does the pipeline split a pure hemifield code (left/right, upper/lower)?
X-005   How far does the D-001 filter chain shift 50%-of-peak onsets, and does the shift depend
        on how fast the signal rises?
    python analysis/python/10_exploratory_sims.py
    marimo export html analysis/python/10_exploratory_sims.py -o out.html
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
    from scipy import signal

    sys.path.insert(0, str(mo.notebook_dir()))
    from cgstats import config, inference, io, latency, models, partition
    from cgstats.text import fmt, fmt_p, fmt_pct, listing

    def sim_rng(key):
        return config.rng_for("Simulation", "simulation", 0, key)

    mo.md("""
# 10 · Exploratory simulations (X-001a, X-002, X-005)

Post hoc, proposed after the confirmatory results (DECISIONS.md section 4). These simulations use only the real
location layouts and the documented filter settings, **no EEG**. They ask what the preregistered pipeline would
report for codes that have **no coordinate frame**, and whether preprocessing can shift onset latencies.
""")
    return (config, fmt, fmt_p, fmt_pct, inference, io, json, latency, listing, mo, models, np, partition, pd,
            plt, signal, sim_rng)


@app.cell
def _(config, io, models, np, pd):
    # Layouts and the candidate frame-free codes, each a dissimilarity per location pair.
    layouts = {}
    for _d in config.DATASETS:
        _loc, _r = io.load_locations(_d), io.load_rdms(_d)
        _ir, _ic = models.pair_index(_loc, _r.pairs)
        layouts[_d] = {"loc": _loc, "pairs": _r.pairs, "fam": models.families(_loc), "n": _r.n, "ir": _ir, "ic": _ic}

    def codes_for(lay):
        loc, ir, ic = lay["loc"], lay["ir"], lay["ic"]
        x, y = loc.x.to_numpy(), loc.y.to_numpy()
        d = np.hypot(x[ir] - x[ic], y[ir] - y[ic])
        u = d / d.max()
        sx = np.sign(np.round(x, 9))
        sy = np.sign(np.round(y, 9))
        hemi_h = np.abs(sx[ir] - sx[ic]) / 2          # 1 = opposite hemifields, 0.5 = one on the midline
        hemi_v = np.abs(sy[ir] - sy[ic]) / 2
        return {
            "Euclidean, linear": u,
            "Euclidean, saturating": 1 - np.exp(-u / 0.3),
            "Euclidean, sigmoid": 1 / (1 + np.exp(-(u - np.median(u)) / 0.08)),
            "Hemifield, left/right": hemi_h,
            "Hemifield, upper/lower": hemi_v,
            "Quadrant (both)": hemi_h + hemi_v,
        }

    CODES = list(codes_for(layouts["Lu2025"]))
    return CODES, codes_for, layouts


@app.cell
def _(CODES, codes_for, layouts, models, np, partition, pd):
    # Noise-free decomposition: what share of each code's variance the pipeline would call unique polar,
    # unique Cartesian or shared, and what the model cannot fit at all. No permutations are needed
    # because there is no noise to correct for.
    _rows = []
    for _d, _lay in layouts.items():
        _F = models.model_features(_lay["loc"], _lay["ir"], _lay["ic"])
        for _name, _g in codes_for(_lay).items():
            _y = (_g - _g.mean())[:, None]
            _p = partition.partition(_F, _y, (_y ** 2).sum(0), _lay["fam"])[:, 0]
            _rows.append({"dataset": _d, "code": _name, "full": _p[0], "unique_polar": _p[1],
                          "unique_cartesian": _p[2], "shared": _p[0] - _p[1] - _p[2], "unexplained": 1 - _p[0]})
    decomp = pd.DataFrame(_rows)
    decomp["code"] = pd.Categorical(decomp.code, CODES, ordered=True)
    return (decomp,)


@app.cell
def _(config, inference, layouts, partition, codes_for, np, pd, sim_rng):
    # Realistic run of the confirmatory pipeline: each dataset's real N and layout, the code switched on at
    # 60 ms, amplitude set so the code explains ~30% of a participant's RDM variance after onset (similar
    # in size to the observed full-model R² peaks). 200 bias permutations, 2000 sign flips.
    NOISE_SD = 0.04
    AMP = NOISE_SD * np.sqrt(0.3 / 0.7)

    def run_pipeline(d, name, key):
        lay = layouts[d]
        g = codes_for(lay)[name]
        z = (g - g.mean()) / g.std(ddof=1)
        rng = sim_rng(key)
        on = np.clip((config.TIMES - 60) / 80, 0, 1)
        gains = np.clip(1 + rng.normal(0, .3, lay["n"]), .2, None)
        Y = 0.5 + gains[:, None, None] * AMP * on[None, :, None] * z[None, None] \
            + rng.normal(0, NOISE_SD, (lay["n"], len(config.TIMES), len(z)))
        res = [partition.subject_partition(Y[i], lay["loc"], lay["pairs"], lay["fam"], sim_rng(key * 1000 + i), 200)
               for i in range(lay["n"])]
        W, L = config.WIN_TEST, config.WIN_LAT
        out = {"dataset": d, "code": name}
        for j, fam in [(1, "polar"), (2, "cartesian")]:
            X = np.stack([r["corrected"][j] for r in res])
            ct = inference.cluster_test(X[:, W], config.TIMES[W], 1, sim_rng(key * 1000 + 900 + j), 2000)
            out[f"{fam}_uv"] = X[:, L].mean()
            out[f"{fam}_p"] = ct.min_p
        return out

    sim = pd.DataFrame([run_pipeline(d, c, 2000 + 10 * i + k)
                        for i, d in enumerate(layouts) for k, c in enumerate(codes_for(layouts[d]))])
    return AMP, sim


@app.cell
def _(decomp, fmt, fmt_pct, listing, mo, sim):
    def _row(d, c):
        r = decomp[(decomp.dataset == d) & (decomp.code == c)].iloc[0]
        return r

    _lin = {d: _row(d, "Euclidean, linear") for d in decomp.dataset.unique()}

    def _share_txt(d):
        r = _lin[d]
        return (f"{fmt_pct(r.unique_polar, 1)} unique polar, {fmt_pct(r.unique_cartesian, 1)} unique Cartesian, "
                f"{fmt_pct(r.shared, 1)} shared, {fmt_pct(r.unexplained, 1)} not fit")

    mo.md(f"""
## X-001a · A frame-free code

A code with no coordinate frame makes decoding accuracy depend only on the straight-line (Euclidean) distance
between two locations. The table below shows how the pipeline's variance partition splits such a code when there
is no noise, so the numbers are what the pipeline converges to with unlimited data.

**Linear in distance.** Lu2025: {_share_txt("Lu2025")}. Phangwiwat2024: {_share_txt("Phangwiwat2024")}.
Foster rings: {_share_txt("Foster2017_Exp1")} (the other three rings are identical up to rotation and scale).
""")
    return


@app.function
def fmt_p_short(p):
    return "p < .001" if p < .001 else f"p = {p:.3f}".replace("0.", ".")


@app.cell
def _(decomp, mo):
    _t = decomp.copy()
    for _c in ["full", "unique_polar", "unique_cartesian", "shared", "unexplained"]:
        _t[_c] = (100 * _t[_c]).round(1)
    mo.ui.table(_t.sort_values(["code", "dataset"]), selection=None, page_size=40,
                label="Noise-free partition of each code (% of the code's variance)")
    return


@app.cell
def _(decomp, fmt_pct, mo, np, sim):
    _e = decomp[decomp.code.astype(str).str.startswith("Euclidean")]
    _max_up = _e.loc[_e.unique_polar.idxmax()]
    _max_uc = _e.loc[_e.unique_cartesian.idxmax()]
    _es = sim[sim.code.str.startswith("Euclidean")]
    _n_fp_p = int((_es.polar_p < .05).sum())
    _n_fp_c = int((_es.cartesian_p < .05).sum())
    _lines = "\n".join(
        f"| {r.dataset} | {r.code} | {r.polar_uv:.4f} | {fmt_p_short(r.polar_p)} | {r.cartesian_uv:.4f} | {fmt_p_short(r.cartesian_p)} |"
        for r in _es.itertuples())
    mo.md(f"""
**Across shapes.** Over all six layouts and the three curve shapes, a frame-free code produced up to
**{fmt_pct(_max_up.unique_polar, 1)}** unique polar variance ({_max_up.dataset}, {_max_up.code}) and up to
**{fmt_pct(_max_uc.unique_cartesian, 1)}** unique Cartesian variance ({_max_uc.dataset}, {_max_uc.code}), as a share
of the code's variance.

**Through the full pipeline, at realistic N.** With each dataset's real number of participants, and the code
explaining about 30% of each participant's RDM variance, a frame-free code gave a significant polar cluster in
**{_n_fp_p} of {len(_es)}** layout × shape combinations and a significant Cartesian cluster in **{_n_fp_c} of {len(_es)}**.
Every one of these is a false positive for the question "is there a coordinate frame?".

| Dataset | Code | Polar UV (0–1000 ms) | Polar cluster | Cartesian UV | Cartesian cluster |
|---|---|---|---|---|---|
{_lines}
""")
    return


@app.cell
def _(fmt_pct, mo, sim, decomp):
    _h = sim[~sim.code.str.startswith("Euclidean")]
    _hd = decomp[~decomp.code.astype(str).str.startswith("Euclidean")]
    _lines = "\n".join(
        f"| {r.dataset} | {r.code} | {fmt_pct(_hd[(_hd.dataset == r.dataset) & (_hd.code == r.code)].unique_polar.iloc[0], 1)} "
        f"| {fmt_pct(_hd[(_hd.dataset == r.dataset) & (_hd.code == r.code)].unique_cartesian.iloc[0], 1)} "
        f"| {fmt_p_short(r.polar_p)} | {fmt_p_short(r.cartesian_p)} |"
        for r in _h.itertuples())
    _n_c = int((_h.cartesian_p < .05).sum())
    _n_p = int((_h.polar_p < .05).sum())
    mo.md(f"""
## X-002 · A pure hemifield code

A hemifield code only signals whether two locations fall on the same or opposite sides of the vertical meridian
(left/right) or the horizontal meridian (upper/lower). Locations on a meridian count as half-way. This is what
contralateral cortex and calcarine folding could produce in scalp EEG without any coordinate representation.

At realistic N, hemifield codes gave a significant **Cartesian** cluster in **{_n_c} of {len(_h)}** layout × code
combinations and a significant **polar** cluster in **{_n_p} of {len(_h)}**.

| Dataset | Code | Unique polar (noise-free) | Unique Cartesian (noise-free) | Polar cluster | Cartesian cluster |
|---|---|---|---|---|---|
{_lines}
""")
    return


@app.cell
def _(config, latency, np, pd, signal):
    # X-005: the D-001 filter chain applied to a synthetic location signal (the difference between two
    # locations' channel patterns). The chain is linear, so the pattern difference is filtered like any
    # signal; decodability depends on its size, not its sign, so onsets are measured on |s| and s².
    SOURCES = {"Foster2016": (-1.0, 2.5, 250), "Foster2017": (-0.8, 1.8, 250),
               "Phangwiwat2024": (-2.0, 1.996, 250), "Lu2025": (-0.2, 1.8, 50)}   # source epoch and rate (D-001)
    PADS = ["odd", "even", "constant", None]           # padding of sosfiltfilt; D-001 does not document it
    _sos = {250: (signal.butter(2, 0.1, "highpass", fs=250, output="sos"), signal.butter(4, 25, "lowpass", fs=250, output="sos")),
            50: (signal.butter(2, 0.1, "highpass", fs=50, output="sos"), None)}   # Lu: high-pass only

    def chain(x, t0, fs, pad):
        """D-001: zero-phase high-pass 0.1 Hz (order 2); for 250 Hz sources also zero-phase low-pass 25 Hz
        (order 4) and polyphase downsampling by 5; crop to -0.2..1.8 s."""
        hp, lp = _sos[fs]
        y = signal.sosfiltfilt(hp, x, padtype=pad)
        if fs == 250:
            y = signal.resample_poly(signal.sosfiltfilt(lp, y, padtype=pad), 1, 5)
        t = t0 + np.arange(len(y)) / 50
        return y[(t > -0.2 - 1e-9) & (t < 1.8 + 1e-9)]

    def ramp(t, onset, rise, offset):
        return np.clip((t - onset) / rise, 0, 1) * (t < offset)

    _L, _pre = config.WIN_LAT, (config.TIMES >= -200) & (config.TIMES <= -20)
    _rows = []
    for _shape, _off in [("transient, 300 ms", 0.3), ("sustained, 1 s", 1.0), ("sustained to epoch end", 99.0)]:
        for _rise in (0.02, 0.05, 0.1, 0.2):
            for _jit in (0.0, 0.005, 0.010, 0.015):        # true onset relative to the 20 ms sample grid
                _on = 0.06 + _jit
                _ref = ramp(config.TIMES / 1000, _on, _rise, _off)
                for _src, (_t0, _t1, _fs) in SOURCES.items():
                    _t = _t0 + np.arange(round((_t1 - _t0) * _fs) + 1) / _fs
                    for _pad in PADS:
                        _y = chain(ramp(_t, _on, _rise, _off), _t0, _fs, _pad)
                        for _m, _f in [("|s|", np.abs), ("s²", np.square)]:
                            _v, _r = _f(_y), _f(_ref)
                            _lat = latency.fractional_peak(_v[_L], config.TIMES[_L])
                            _rows.append({
                                "source": _src, "padding": str(_pad), "shape": _shape, "rise_ms": 1000 * _rise,
                                "jitter_ms": 1000 * _jit, "measure": _m,
                                "truth_ms": 1000 * (_on + _rise * (0.5 if _m == "|s|" else np.sqrt(.5))),
                                "unfiltered_ms": latency.fractional_peak(_r[_L], config.TIMES[_L]).onset_ms,
                                "filtered_ms": _lat.onset_ms, "undefined": _lat.onset_reason,
                                "prestim_pct_of_peak": 100 * _v[_pre].mean() / _v[_L].max()})
    filt = pd.DataFrame(_rows)
    filt["filter_shift_ms"] = filt.filtered_ms - filt.unfiltered_ms
    return (filt,)


@app.cell
def _(filt, fmt, mo):
    _d = filt[filt.padding == "odd"]                    # scipy's default
    _leak = _d[_d.measure == "|s|"].groupby(["shape", "source"]).prestim_pct_of_peak.mean().unstack()
    _leak_pad = filt[(filt.measure == "|s|") & (filt["shape"] == "sustained, 1 s")].groupby("padding").prestim_pct_of_peak.agg(["min", "max"])
    _undef = _d.groupby("shape").undefined.apply(lambda s: (s != "").mean())
    _ok = _d[_d.undefined == ""]
    _diff = _ok.groupby(["source", "shape", "measure", "jitter_ms"]).filter_shift_ms.agg(lambda s: s.max() - s.min())
    _diff_by_shape = _diff.groupby(level="shape").max()
    _shift = _ok.groupby("rise_ms").filter_shift_ms.median()

    def _row(shape):
        return ", ".join(f"{s} {fmt(v, 0)}%" for s, v in _leak.loc[shape].items())

    mo.md(f"""
## X-005 · What the filter chain does to a location signal

A synthetic location signal (rising linearly over 20–200 ms from 60–75 ms after onset) was passed through the D-001
chain on each source's real epoch length and sampling rate. Three time courses were used: a 300 ms transient, a
signal that lasts 1 s (Phangwiwat's stimulus duration), and one that lasts to the end of the epoch (as for Lu's
1.5 s stimulus or a working-memory delay). Because decodability depends on the size of the pattern difference and
not its sign, everything is measured on |s| and s². Results use scipy's default padding unless stated.

**1. The zero-phase high-pass copies sustained signals into the baseline.** Mean pre-stimulus |s| (−200 to −20 ms),
as a percentage of the post-stimulus peak:

- transient, 300 ms: {_row("transient, 300 ms")};
- sustained, 1 s: {_row("sustained, 1 s")};
- sustained to epoch end: {_row("sustained to epoch end")}.

For the 1 s signal this ranges from {fmt(_leak_pad['min'].min(), 0)}% to {fmt(_leak_pad['max'].max(), 0)}% across
padding methods. A forward-backward high-pass is non-causal: it subtracts a slow average that includes the post-
stimulus response, which leaves an inverted copy of a sustained pattern before onset. That copy is decodable, so it
can produce above-chance pre-stimulus decoding (A-019.2) without any real pre-stimulus information.

**2. Onsets.** The baseline copy can make the 50% criterion fail. The share of runs whose onset was undefined under
A-014 rule (c), with no sample below 50% of the peak before it, was
{", ".join(f"{fmt(100 * v, 0)}% for the {k} signal" for k, v in _undef.items())}. Where onsets were defined, the
median filter shift was {", ".join(f"{fmt(v, 1)} ms ({k:.0f} ms rise)" for k, v in _shift.items())}.

**3. Can filtering create a latency difference?** For one source, time course, measure and onset position, the
shift differed between the fastest and slowest rise by up to
{", ".join(f"{fmt(v, 0)} ms ({k})" for k, v in _diff_by_shape.items())}. Two families whose signals rise at different
speeds or last for different durations can therefore show onset differences of this size from filtering alone.
""")
    return


@app.cell
def _(config, filt, plt):
    _fig, _axes = plt.subplots(1, 2, figsize=(11, 3.8))
    _d = filt[(filt.padding == "odd") & (filt.measure == "|s|") & (filt.jitter_ms == 0)]
    _shapes = ["transient, 300 ms", "sustained, 1 s", "sustained to epoch end"]
    for _i, _src in enumerate(sorted(_d.source.unique())):
        _g = _d[(_d.source == _src) & (_d.rise_ms == 50)].set_index("shape").loc[_shapes]
        _axes[0].bar([k + 0.2 * _i for k in range(3)], _g.prestim_pct_of_peak, width=0.2, label=_src)
        _h = _d[(_d.source == _src) & (_d["shape"] == "sustained, 1 s")]
        _axes[1].plot(_h.rise_ms, _h.filter_shift_ms, marker="o", label=_src)
    _axes[0].set(xticks=[0.3, 1.3, 2.3], xticklabels=_shapes, ylabel="Pre-stimulus |s| (% of peak)",
                 title="Signal copied into the baseline (50 ms rise)")
    _axes[1].set(xlabel="Rise time (ms)", ylabel="Filtered − unfiltered onset (ms)", xscale="log",
                 xticks=[20, 50, 100, 200], xticklabels=["20", "50", "100", "200"], title="Onset shift, 1 s signal")
    _axes[1].axhline(0, color="k", lw=.5)
    for _ax in _axes:
        _ax.spines[["top", "right"]].set_visible(False)
        _ax.legend(frameon=False, fontsize=8)
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(config, decomp, filt, json, mo, sim):
    _out = config.OUT_DIR / "stats" / "exploratory_sims.json"
    _out.parent.mkdir(parents=True, exist_ok=True)
    _out.write_text(json.dumps({"x001a_x002_noise_free": json.loads(decomp.astype({"code": str}).to_json(orient="records")),
                                "x001a_x002_pipeline": json.loads(sim.to_json(orient="records")),
                                "x005_filter": json.loads(filt.to_json(orient="records"))}, indent=1))
    mo.md(f"Saved `{_out.relative_to(config.ROOT)}`.")
    return


if __name__ == "__main__":
    app.run()
