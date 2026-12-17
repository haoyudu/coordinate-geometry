"""00 · Validation of the statistics pipeline on data with known answers.

Every check compares the pipeline with an independent reference: a textbook formula,
another library, an algebraic identity or a planted ground truth.
    python analysis/python/00_validate.py          # writes results/py/stats/validation.json
    marimo export html analysis/python/00_validate.py -o out.html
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
    import statsmodels.api as sm
    from scipy import integrate, stats

    sys.path.insert(0, str(mo.notebook_dir()))
    from cgstats import config, inference, io, latency, models, partition, plots, simulate
    from cgstats.text import fmt, fmt_p, fmt_pct

    def check(name, passed, detail):
        return {"check": name, "passed": bool(passed), "detail": detail}

    def sim_rng(key):
        return config.rng_for("Simulation", "simulation", 0, key)

    mo.md("# 00 · Pipeline validation\n\nEach section tests one part of the pipeline against a reference that does not "
          "share its code. The table at the end lists every check.")
    return (check, config, fmt, fmt_p, fmt_pct, inference, integrate, io, json, latency, mo, models, np, partition,
            pd, plots, plt, sim_rng, simulate, sm, stats)


@app.cell
def _(check, config, io, mo, models, np):
    _rows, _bad = [], []
    for _d in config.DATASETS:
        _loc, _r = io.load_locations(_d), io.load_rdms(_d)
        _L = len(_loc)
        _pairs = {frozenset(p) for p in zip(_r.pairs.row_label, _r.pairs.col_label)}
        _M = models.model_rdms(_loc, _r.pairs)
        _ok = (len(_pairs) == _L * (_L - 1) // 2 == len(_r.pairs)                     # every pair exactly once
               and set().union(*_pairs) == set(_loc.label)
               and ((_r.rdm >= 0) & (_r.rdm <= 1)).all()
               and _M.theta.between(0, 180).all())
        _rows.append(f"{_d}: N = {_r.n}, {_L} locations, {len(_r.pairs)} pairs, accuracy range "
                     f"{_r.rdm.min():.3f}–{_r.rdm.max():.3f}, θ distance range {_M.theta.min():.1f}–{_M.theta.max():.1f}°")
        if not _ok:
            _bad.append(_d)
    chk_inputs = [check("Inputs: every location pair once, accuracies in [0, 1], θ distance in [0°, 180°]",
                        not _bad, "all 6 datasets" if not _bad else f"failed: {_bad}")]
    mo.md("## 1. Inputs\n\n" + "\n".join(f"- {r}" for r in _rows)
          + f"\n\nEvery dataset has each unordered location pair exactly once, accuracies within [0, 1] and circular θ "
          f"distances within [0°, 180°]: **{'yes' if not _bad else 'no'}**.")
    return (chk_inputs,)


@app.cell
def _(check, config, io, mo, models, np, partition, sim_rng, sm):
    # (a) Batched QR R^2 against statsmodels OLS on random designs.
    _rng = sim_rng(1)
    _X = _rng.normal(size=(5, 60, 3))
    _Y = _rng.normal(size=(60, 4)) + _X[0] @ np.array([[1, 0, 0, .3], [0, 1, 0, 0], [.5, 0, 0, 0]])
    _Yc = _Y - _Y.mean(0)
    _mine = partition.r2(_X, _Yc, (_Yc ** 2).sum(0))
    _ref = np.array([[sm.OLS(_Y[:, t], sm.add_constant(_X[b])).fit().rsquared for t in range(4)] for b in range(5)])
    _err_r2 = np.abs(_mine - _ref).max()

    # (b) Relabelling the model RDMs == jointly permuting rows and columns of the neural RDM.
    _d = "Lu2025"
    _loc, _r = io.load_locations(_d), io.load_rdms(_d)
    _fam = models.families(_loc)
    _ir, _ic = models.pair_index(_loc, _r.pairs)
    _L = len(_loc)
    _y = _r.rdm[0][[30, 60]].T                                    # two timepoints, (pairs, 2)
    _sq = np.zeros((2, _L, _L))
    _sq[:, _ir, _ic] = _y.T
    _sq = _sq + _sq.transpose(0, 2, 1)
    _perm = sim_rng(2).permutation(_L)
    _inv = np.argsort(_perm)
    _y_perm = _sq[:, _inv][:, :, _inv][:, _ir, _ic].T             # neural RDM with rows/cols permuted
    _F = models.model_features(_loc, _ir, _ic)
    _Fp = models.model_features(_loc, _ir, _ic, _perm[None])[0]

    def _part(F, y):
        yc = y - y.mean(0)
        return partition.partition(F, yc, (yc ** 2).sum(0), _fam)

    _err_perm = np.abs(_part(_Fp, _y) - _part(_F, _y_perm)).max()
    chk_r2 = [check("R² equals statsmodels OLS", _err_r2 < 1e-10, f"max |difference| = {_err_r2:.1e}"),
              check("Permuting model labels equals permuting the neural RDM", _err_perm < 1e-10,
                    f"max |difference| = {_err_perm:.1e}")]
    mo.md(f"""
## 2. Variance partitioning

**R².** The batched-QR R² matched statsmodels OLS (with intercept) on 5 random designs × 4 outcomes to within
{_err_r2:.0e}.

**Permutation equivalence (A-010).** The bias correction relabels the locations of the *model* RDMs instead of
permuting the neural RDM. On Lu2025 participant 1, the partition computed both ways differed by at most
{_err_perm:.0e}, so the two are the same operation.
""")
    return (chk_r2,)


@app.cell
def _(check, config, fmt, inference, io, mo, models, np, partition, sim_rng, simulate):
    # Pure-noise RDMs on two real layouts: raw UV is positive by construction, corrected UV should be ~0.
    _rows, _ok = [], True
    for _k, _d in enumerate(["Lu2025", "Foster2017_Exp1"]):
        _loc, _pairs = io.load_locations(_d), io.load_rdms(_d).pairs
        _fam = models.families(_loc)
        _Y = simulate.simulate_rdms(20, len(_pairs), sim_rng(10 + _k))
        _res = [partition.subject_partition(_Y[i], _loc, _pairs, _fam, sim_rng(100 + 20 * _k + i), 500) for i in range(20)]
        for _j, _m in [(1, "polar"), (2, "Cartesian")]:
            _raw = np.array([r["observed"][_j].mean() for r in _res])
            _cor = np.array([r["corrected"][_j].mean() for r in _res])
            _t_raw = _raw.mean() / (_raw.std(ddof=1) / np.sqrt(20))
            _t_cor = _cor.mean() / (_cor.std(ddof=1) / np.sqrt(20))
            _ok &= abs(_t_cor) < 3 and _t_raw > 5
            _rows.append(f"| {_d} | {_m} | {fmt(_raw.mean(), 4)} (t = {fmt(_t_raw, 1)}) | {fmt(_cor.mean(), 4)} (t = {fmt(_t_cor, 1)}) |")
    chk_bias = [check("Bias correction removes chance-level unique variance", _ok, "|t| < 3 after, t > 5 before")]
    mo.md("""
## 3. Bias correction on pure noise

Twenty simulated participants with no location signal (500 permutations each). Raw unique variance is positive
whenever a regression has more predictors, so it must be clearly above zero; after subtracting the permutation
null it should be indistinguishable from zero.

| Layout | Family | Raw UV, mean over time | Corrected UV |
|---|---|---|---|
""" + "\n".join(_rows) + f"\n\nThe check is **{'passed' if _ok else 'failed'}**.")
    return (chk_bias,)


@app.cell
def _(check, config, fmt, fmt_pct, inference, mo, np, sim_rng, stats):
    # Family-wise error rate of the cluster test on null data, random and exact sign flips.
    _W = config.WIN_TEST
    _times = config.TIMES[_W]

    def _fwer(n_sub, n_sims, key, tail):
        rng = sim_rng(key)
        hits = 0
        for _ in range(n_sims):
            # Each participant: white noise plus a scaled random walk, i.e. autocorrelated like real
            # time courses. Symmetric around zero, so the true effect is zero at every timepoint.
            e = rng.normal(size=(n_sub, _W.sum()))
            X = e + 0.2 * rng.normal(size=e.shape).cumsum(axis=1)
            hits += inference.cluster_test(X, _times, tail, rng, 500).min_p < .05
        rate = hits / n_sims
        bt = stats.binomtest(hits, n_sims, 0.05)
        return rate, bt.proportion_ci(0.95), bt.pvalue

    _r1, _ci1, _p1 = _fwer(15, 800, 20, 1)
    _r0, _ci0, _p0 = _fwer(15, 800, 21, 0)
    _r8, _ci8, _p8 = _fwer(8, 800, 22, 1)
    # Fails if any rate differs from 5% (binomial test, p < .01), in either direction.
    _ok = min(_p1, _p0, _p8) >= .01
    chk_fwer = [check("Cluster test keeps the family-wise error rate at 5%", _ok,
                      f"one-sided {fmt_pct(_r1, 1)}, two-sided {fmt_pct(_r0, 1)}, exact N = 8 {fmt_pct(_r8, 1)}")]
    mo.md(f"""
## 4. Cluster test under the null

Null time courses (no effect, temporally autocorrelated noise, 91 samples as in 0–1800 ms) were tested with the
same MNE sign-flip cluster test. The share of simulations with any significant cluster estimates the family-wise
error rate, which should be 5% (500 sign flips per test here). The check fails if any rate differs
from 5% in either direction (binomial test, p < .01):

- one-sided, N = 15, 800 simulations: **{fmt_pct(_r1, 1)}** (95% CI {fmt_pct(_ci1.low, 1)}–{fmt_pct(_ci1.high, 1)});
- two-sided, N = 15, 800 simulations: **{fmt_pct(_r0, 1)}** (95% CI {fmt_pct(_ci0.low, 1)}–{fmt_pct(_ci0.high, 1)});
- one-sided, N = 8 with all 256 sign patterns enumerated, 800 simulations: **{fmt_pct(_r8, 1)}**
  (95% CI {fmt_pct(_ci8.low, 1)}–{fmt_pct(_ci8.high, 1)}).
""")
    return (chk_fwer,)


@app.cell
def _(check, config, fmt, inference, integrate, latency, mo, np, sim_rng, stats):
    _t = np.arange(0, 1001, 20.0)
    # (a) Known onset: a linear ramp 0 -> 1 between 100 and 300 ms reaches 50% at exactly 200 ms;
    #     shift by 7 ms so the crossing falls between samples: v(t) = (t - 107) / 200.
    _v = np.clip((_t - 107) / 200, 0, 1)
    _v[-1] = 1.2                                                    # unique peak at 1000 ms
    _lat = latency.fractional_peak(_v, _t)
    _true = 107 + 0.6 * 200                                        # 50% of 1.2
    # (b)-(d) A-014 edge cases.
    _a = latency.fractional_peak(-np.ones_like(_t), _t).onset_reason == latency.REASON_PEAK
    _b = latency.fractional_peak(np.r_[1.0, np.full(len(_t) - 1, .5)], _t).onset_reason == latency.REASON_AT_ZERO
    _c = latency.fractional_peak(np.linspace(.8, 1, len(_t)), _t).onset_reason == latency.REASON_NO_CROSSING
    # (e) Smulders retrieval: the t-test on retrieved values equals the jackknife t of Ulrich & Miller (2001),
    #     t_J = D / SE_J with SE_J = sqrt((N-1)/N * sum((D_i - D)^2)), for any subaverage differences D_i.
    _D = sim_rng(30).normal(12, 9, size=11)
    _n = len(_D)
    _tJ = _D.mean() / np.sqrt((_n - 1) / _n * ((_D - _D.mean()) ** 2).sum())
    _L = latency.smulders(_D)
    _tS = stats.ttest_1samp(_L, 0).statistic
    # (f) BF10 against direct integration of the JZS formula (Rouder et al., 2009, eq. 1), r = sqrt(2)/2.
    def _jzs(t, n, r=np.sqrt(2) / 2):
        v = n - 1
        f = lambda g: ((1 + n * g * r ** 2) ** -.5 * (1 + t ** 2 / ((1 + n * g * r ** 2) * v)) ** (-(v + 1) / 2)
                       * (2 * np.pi) ** -.5 * g ** -1.5 * np.exp(-1 / (2 * g)))
        return integrate.quad(f, 0, np.inf)[0] / (1 + t ** 2 / v) ** (-(v + 1) / 2)
    _x = sim_rng(31).normal(.5, 1, 14)
    _y = _x - sim_rng(32).normal(.6, 1, 14)
    _pt = inference.paired_test(_x, _y, bayes=True)
    _bf_ref = _jzs(_pt.t, 14)
    chk_lat = [
        check("Fractional-peak onset recovers a known crossing", abs(_lat.onset_ms - _true) < 1e-9,
              f"{fmt(_lat.onset_ms, 3)} vs {fmt(_true, 3)} ms"),
        check("A-014 edge cases (a) peak <= 0, (b) peak at 0 ms, (c) no crossing", _a and _b and _c, f"{_a}, {_b}, {_c}"),
        check("Smulders t equals the jackknife t (Ulrich & Miller)", abs(_tS - _tJ) < 1e-9, f"{fmt(_tS, 6)} vs {fmt(_tJ, 6)}"),
        check("BF10 equals direct JZS integration", abs(np.log(_pt.bf10 / _bf_ref)) < .01, f"{fmt(_pt.bf10, 4)} vs {fmt(_bf_ref, 4)}"),
    ]
    mo.md(f"""
## 5. Latency rules, jackknife retrieval and Bayes factors

- A ramp that crosses 50% of its peak between samples gave an onset of **{fmt(_lat.onset_ms, 3)} ms**; the true
  crossing is {fmt(_true, 3)} ms.
- The A-014 edge cases are flagged with the right reason: (a) peak ≤ 0 **{_a}**, (b) peak at 0 ms **{_b}**,
  (c) no sample below 50% before the peak **{_c}**.
- For 11 arbitrary subaverage differences, the one-sample t on Smulders-retrieved values was {fmt(_tS, 6)} and
  the jackknife t of Ulrich & Miller (2001) was {fmt(_tJ, 6)}: retrieval reproduces the jackknife test exactly.
- For a paired sample with t({_pt.df}) = {fmt(_pt.t)}, pingouin gave BF<sub>10</sub> = **{fmt(_pt.bf10, 4)}** and direct
  numerical integration of the JZS Bayes factor gave {fmt(_bf_ref, 4)}.
""")
    return (chk_lat,)


@app.cell
def _(config, inference, io, latency, models, np, partition, sim_rng, simulate):
    def planted(dataset, polar_onset, cart_onset, amp, key, n_sub=20, n_perm=200, n_flip=2000):
        """Simulate a dataset whose neural RDM carries a polar code from polar_onset and a Cartesian code from
        cart_onset (either may be None), then run steps 3-6 exactly as on real data."""
        loc, pairs = io.load_locations(dataset), io.load_rdms(dataset).pairs
        fam = models.families(loc)
        sig = np.zeros((len(config.TIMES), len(pairs)))
        if polar_onset is not None:
            sig += amp * simulate.ramp(polar_onset)[:, None] * simulate.family_composite(loc, pairs, fam, "polar")
        if cart_onset is not None:
            sig += amp * simulate.ramp(cart_onset)[:, None] * simulate.family_composite(loc, pairs, fam, "cartesian")
        Y = simulate.simulate_rdms(n_sub, len(pairs), sim_rng(key), sig)
        res = [partition.subject_partition(Y[i], loc, pairs, fam, sim_rng(key * 100 + i), n_perm) for i in range(n_sub)]
        uvp = np.stack([r["corrected"][1] for r in res])
        uvc = np.stack([r["corrected"][2] for r in res])
        W = config.WIN_TEST
        cp = inference.cluster_test(uvp[:, W], config.TIMES[W], 1, sim_rng(key + 1), n_flip)
        cc = inference.cluster_test(uvc[:, W], config.TIMES[W], 1, sim_rng(key + 2), n_flip)
        subj = [f"sub-{i:02d}" for i in range(n_sub)]
        jp, jc = latency.jackknife(uvp, subj), latency.jackknife(uvc, subj)
        return {"uvp": uvp, "uvc": uvc, "cp": cp, "cc": cc, "jp": jp, "jc": jc,
                "h2a": inference.paired_test(jp.onset, jc.onset, bayes=True)}
    return (planted,)


@app.cell
def _(check, fmt, fmt_p, mo, planted):
    _cases = {"Lu2025 (4 × 4 grid)": planted("Lu2025", 60, 260, 0.02, 40),
              "Phangwiwat2024 (hexagonal)": planted("Phangwiwat2024", 60, 260, 0.02, 50)}
    _lines, chk_planted = [], []
    for _name, _c in _cases.items():
        _det = len(_c["cp"].significant) > 0 and len(_c["cc"].significant) > 0
        _h = _c["h2a"]
        _order = _h is not None and _h.p < .05 and abs(_h.diff - (-200)) < 40   # true difference: -200 ms
        chk_planted += [check(f"Planted codes both detected: {_name}", _det, f"polar {fmt_p(_c['cp'].min_p)}, Cartesian {fmt_p(_c['cc'].min_p)}"),
                        check(f"Planted 200 ms polar lead recovered (within 40 ms, p < .05): {_name}", _order,
                              "not estimable" if _h is None else f"diff {fmt(_h.diff, 0)} ms, {fmt_p(_h.p)}")]
        _lines.append(f"- **{_name}.** Polar unique variance: smallest cluster {fmt_p(_c['cp'].min_p)}; Cartesian: "
                      f"{fmt_p(_c['cc'].min_p)}. "
                      + ("Onsets could not be estimated." if _h is None else
                         f"Jackknife onsets averaged {fmt(_h.mean_a, 0)} ms (polar) and {fmt(_h.mean_b, 0)} ms (Cartesian), "
                         f"a difference of {fmt(_h.diff, 0)} ms (95% CI {fmt(_h.ci[0], 0)} to {fmt(_h.ci[1], 0)}, {fmt_p(_h.p)}). "
                         f"Subaverage onsets spread over {fmt(_c['jp'].onset_spread_ms, 0)} and {fmt(_c['jc'].onset_spread_ms, 0)} ms."))
    planted_cases = _cases
    mo.md("""
## 6. End-to-end recovery of a planted polar-first code

Twenty simulated participants per layout. Each neural RDM is 0.5 + noise plus an equal-weight polar code that
switches on at 60 ms and an equal-weight Cartesian code that switches on at 260 ms (both rise over 80 ms and stay
on). Both run through the full pipeline (200 bias permutations, 2000 sign flips to save time). The true 50%
crossings are at 100 and 300 ms, so the true difference is −200 ms. Estimated onsets come out somewhat later,
because the maximum of a noisy plateau overshoots the plateau and so raises the 50% level; the bias is similar
for both families, so the difference is what the check tests.

""" + "\n".join(_lines))
    return chk_planted, planted_cases


@app.cell
def _(config, planted_cases, plots, plt):
    _fig, _axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for _ax, (_n, _c) in zip(_axes, planted_cases.items()):
        plots.timecourses(config.TIMES, {"polar": _c["uvp"], "Cartesian": _c["uvc"]},
                          {"polar": _c["cp"], "Cartesian": _c["cc"]}, ax=_ax, title=_n)
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(check, fmt_p, mo, planted):
    # Specificity: a pure polar code must not create Cartesian unique variance (and vice versa).
    _pp = planted("Phangwiwat2024", 60, None, 0.02, 60)
    _cc = planted("Phangwiwat2024", None, 60, 0.02, 70)
    _ok = (len(_pp["cp"].significant) > 0 and not len(_pp["cc"].significant)
           and len(_cc["cc"].significant) > 0 and not len(_cc["cp"].significant))
    chk_spec = [check("A pure code of one family creates no unique variance for the other", _ok,
                      f"pure polar → Cartesian {fmt_p(_pp['cc'].min_p)}; pure Cartesian → polar {fmt_p(_cc['cp'].min_p)}")]
    mo.md(f"""
## 7. Specificity

With only a polar code planted (hexagonal layout), polar unique variance was detected ({fmt_p(_pp['cp'].min_p)})
and Cartesian unique variance was not (smallest cluster {fmt_p(_pp['cc'].min_p)}). With only a Cartesian code
planted, Cartesian was detected ({fmt_p(_cc['cc'].min_p)}) and polar was not ({fmt_p(_cc['cp'].min_p)}).
""")
    return (chk_spec,)


@app.cell
def _(config, fmt_p, mo, planted):
    # Informational, not a check: the same codes on the Foster 8-location ring (A-013).
    _ring = {a: planted("Foster2017_Exp1", 60, 260, a, 80 + int(a * 1000)) for a in (0.02, 0.1)}
    mo.md(f"""
## 8. Sensitivity of the 8-location ring (informational, A-013)

The same polar-first simulation on the Foster 8-location ring: at the amplitude used above (0.02) the smallest
cluster p was {fmt_p(_ring[0.02]['cp'].min_p)} (polar) and {fmt_p(_ring[0.02]['cc'].min_p)} (Cartesian); at 5× that
amplitude it was {fmt_p(_ring[0.1]['cp'].min_p)} and {fmt_p(_ring[0.1]['cc'].min_p)}. On a ring, θ and (x, y) model
RDMs are highly collinear, so little of either code is unique to its family.
""")
    return


@app.cell
def _(chk_bias, chk_fwer, chk_inputs, chk_lat, chk_planted, chk_r2, chk_spec, config, json, mo, pd):
    checks = pd.DataFrame(chk_inputs + chk_r2 + chk_bias + chk_fwer + chk_lat + chk_planted + chk_spec)
    _out = config.OUT_DIR / "stats" / "validation.json"
    _out.parent.mkdir(parents=True, exist_ok=True)
    _out.write_text(json.dumps(checks.to_dict("records"), indent=1))
    mo.vstack([mo.md(f"## Summary\n\n**{checks.passed.sum()} of {len(checks)} checks passed.**"),
               mo.ui.table(checks, selection=None, page_size=30)])
    return


if __name__ == "__main__":
    app.run()
