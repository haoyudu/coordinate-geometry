"""01 · Confirmatory analyses for one dataset (prereg steps 2-7, uncorrected).

Runs as a script or renders as a marimo notebook:
    python analysis/python/01_dataset.py --dataset Lu2025
    marimo export html analysis/python/01_dataset.py -o out.html -- --dataset Lu2025
    marimo edit analysis/python/01_dataset.py        # interactive; pick the dataset in the dropdown
Holm correction across datasets and the H2 gate are applied in 02_confirmatory.py.
"""
import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    import sys
    import time

    import marimo as mo
    import numpy as np
    import pandas as pd

    sys.path.insert(0, str(mo.notebook_dir()))
    from cgstats import config, inference, io, latency, models, partition, plots
    from cgstats.text import describe_clusters, describe_paired, fmt, fmt_p, fmt_pct, n_of
    return (config, describe_clusters, describe_paired, fmt, fmt_p, fmt_pct, inference, io, json,
            latency, mo, models, n_of, np, partition, pd, plots, time)


@app.cell
def _(config, mo):
    _args = mo.cli_args()
    picker = mo.ui.dropdown(list(config.DATASETS), value=_args.get("dataset", "Lu2025"), label="Dataset")
    N_PERM = int(_args.get("bias-perm", config.N_BIAS_PERM))
    N_FLIP = int(_args.get("signflip", config.N_SIGNFLIP))
    picker
    return N_FLIP, N_PERM, picker


@app.cell
def _(mo, picker):
    DS = picker.value
    mo.md(f"# 01 · Confirmatory analyses: {DS}\n\nPrereg steps 2–7 within one dataset. "
          "p-values here are **not** corrected across datasets; Holm correction and the H2 gate are in report 02.")
    return (DS,)


@app.cell
def _(DS, io, models):
    loc = io.load_locations(DS)
    rdms = io.load_rdms(DS)
    fam = models.families(loc)
    M = models.model_rdms(loc, rdms.pairs)
    coll = models.collinearity(M, fam)
    return coll, fam, loc, rdms


@app.cell
def _(DS, coll, fam, fmt, fmt_pct, loc, mo, rdms):
    _ecc = ("Eccentricity varies across locations, so the polar family is θ + r"
            if fam.varying_ecc else
            f"Eccentricity is constant ({loc.r.mean():.2f}°), so the polar family is θ alone")
    _vif = ", ".join(f"{k} = {fmt(v)}" for k, v in coll["vif"].items())
    _low = min(coll["unique_polar"], coll["unique_cartesian"]) < 0.3
    mo.md(f"""
## Data and design

{DS} has **{rdms.n} participants**, **{len(loc)} locations** and **{rdms.pairs.shape[0]} location pairs**
per neural RDM. {_ecc}, and the Cartesian family is x + y (prereg *Indices*).

**Collinearity (A-013, descriptive).** Variance inflation factors: {_vif}. Of an equal-weight polar code,
**{fmt_pct(coll['unique_polar'])}** cannot be reproduced by the Cartesian model RDMs; for an equal-weight
Cartesian code the figure is **{fmt_pct(coll['unique_cartesian'])}**. Only these shares can show up as unique
variance{". Sensitivity is limited in this layout: a non-significant unique-variance result here is weak evidence that the code is absent (see 00_validate)" if _low else ""}.
""")
    return


@app.cell
def _(coll, mo):
    mo.ui.table(coll["corr"].round(3).reset_index(names="model RDM"), selection=None, label="Correlations among model RDMs")
    return


@app.cell
def _(DS, N_FLIP, config, inference, rdms):
    W = config.WIN_TEST
    acc = rdms.rdm.mean(axis=2)                                   # (participants, T)
    ct_dec = inference.cluster_test(acc[:, W] - 0.5, config.TIMES[W], 1,
                                    config.rng_for(DS, "signflip", 0, config.TEST_KEYS["decoding"]), N_FLIP)
    return W, acc, ct_dec


@app.cell
def _(acc, config, ct_dec, describe_clusters, mo):
    _m = acc.mean(0)
    _k = _m.argmax()
    mo.md(f"""
## Manipulation check 1: is location decodable?

Mean pairwise decoding accuracy, averaged over all pairs, peaked at **{100 * _m[_k]:.1f}%** at
{config.TIMES[_k]:.0f} ms (chance = 50%); before stimulus onset it averaged {100 * _m[config.TIMES < 0].mean():.1f}%.
{describe_clusters(ct_dec, "accuracy above chance (one-sided)")}
The manipulation check is **{"met" if len(ct_dec.significant) else "not met"}**.
""")
    return


@app.cell
def _(N_PERM, fam, loc, partition, rdms, time):
    _t0 = time.time()
    part = partition.dataset_partition(rdms, loc, fam, n_perm=N_PERM)
    part_secs = time.time() - _t0
    return part, part_secs


@app.cell
def _(DS, N_FLIP, W, config, inference, part):
    def _ct(X, tail, key):
        return inference.cluster_test(X[:, W], config.TIMES[W], tail,
                                      config.rng_for(DS, "signflip", 0, config.TEST_KEYS[key]), N_FLIP)

    uvp, uvc = part.corrected["uv_polar"], part.corrected["uv_cartesian"]
    ct_full = _ct(part.corrected["full"], 1, "full_model")
    ct_p = _ct(uvp, 1, "uv_polar")
    ct_c = _ct(uvc, 1, "uv_cartesian")
    ct_d = _ct(uvp - uvc, 0, "uv_diff")
    return ct_c, ct_d, ct_full, ct_p, uvc, uvp


@app.cell
def _(W, config, ct_full, describe_clusters, fmt, mo, part, part_secs):
    _nm = {k: v[:, W].mean() for k, v in part.null_mean.items()}
    _fm = part.corrected["full"].mean(0)
    mo.md(f"""
## Variance partitioning with bias correction (steps 2–4)

For each participant and timepoint, the neural RDM was regressed on the model RDMs. Unique variance is the
full-model R² minus the R² of the model without that family. From every value, the mean of a
{part.n_perm}-permutation null was subtracted, using one set of location permutations per participant reused
across timepoints (A-010). The nulls averaged **{fmt(_nm['uv_polar'], 4)}** (polar) and
**{fmt(_nm['uv_cartesian'], 4)}** (Cartesian) after onset: that is the unique variance expected by chance alone,
and it was removed. This step took {part_secs:.0f} s.

## Manipulation check 2: does the full model fit?

{describe_clusters(ct_full, "bias-corrected full-model R²")}
The model-fit check is **{"met" if len(ct_full.significant) else "not met"}**. Mean full-model R² peaked at
{fmt(_fm.max(), 3)} at {config.TIMES[_fm.argmax()]:.0f} ms.
""")
    return


@app.cell
def _(config, ct_c, ct_d, ct_p, describe_clusters, fmt, inference, mo, part, uvc, uvp):
    L = config.WIN_LAT
    strength_p, strength_c = uvp[:, L].mean(1), uvc[:, L].mean(1)
    _sh = part.shared.mean(0)
    mo.md(f"""
## H1: does each family carry unique variance? (step 5)

Each family's bias-corrected unique variance was tested against zero from 0 to 1800 ms with a one-sided
cluster sign-flip test ({ct_p.n_patterns:,} sign patterns{", all enumerated" if ct_p.exact else ", drawn at random"};
cluster-forming threshold t > {fmt(ct_p.threshold)}).

- **Polar.** {describe_clusters(ct_p, "polar unique variance")} Mean unique variance over 0–1000 ms was
  {fmt(strength_p.mean(), 4)} (d<sub>z</sub> vs 0 = {fmt(inference.dz(strength_p))}).
- **Cartesian.** {describe_clusters(ct_c, "Cartesian unique variance")} Mean unique variance over 0–1000 ms was
  {fmt(strength_c.mean(), 4)} (d<sub>z</sub> vs 0 = {fmt(inference.dz(strength_c))}).
- **Polar − Cartesian over time (two-sided).** {describe_clusters(ct_d, "the difference")} Positive masses mean
  polar > Cartesian.

Shared variance (descriptive: full R² minus both unique variances) peaked at {fmt(_sh.max(), 3)} at
{config.TIMES[_sh.argmax()]:.0f} ms.
""")
    return L, strength_c, strength_p


@app.cell
def _(DS, config, ct_c, ct_p, part, plots, uvc, uvp):
    _ax = plots.timecourses(config.TIMES, {"polar": uvp, "Cartesian": uvc, "shared": part.shared},
                            {"polar": ct_p, "Cartesian": ct_c},
                            title=f"{DS}: bias-corrected variance (mean ± SEM); bars = significant clusters")
    _ax.figure
    return


@app.cell
def _(inference, latency, rdms, uvc, uvp):
    jk_p = latency.jackknife(uvp, rdms.subjects)
    jk_c = latency.jackknife(uvc, rdms.subjects)
    h2a = inference.paired_test(jk_p.onset, jk_c.onset, bayes=True)
    h2b = inference.paired_test(jk_p.peak, jk_c.peak, bayes=True)
    return h2a, h2b, jk_c, jk_p


@app.cell
def _(ct_c, ct_p, describe_paired, fmt, h2a, h2b, jk_c, jk_p, mo):
    _sig = (len(ct_p.significant) > 0, len(ct_c.significant) > 0)
    _gate = {(True, True): "**both** families had a significant cluster", (True, False): "only the **polar** family had a significant cluster",
             (False, True): "only the **Cartesian** family had a significant cluster", (False, False): "**neither** family had a significant cluster"}[_sig]
    _undef = len(jk_p.undefined) + len(jk_c.undefined)

    def _stab(name, jk):
        return (f"{name}: subaverage onsets spread over {fmt(jk.onset_spread_ms, 0)} ms and the subaverage peak "
                f"fell at {jk.n_distinct_peaks} distinct time(s); the grand-average curve peaks at "
                f"{fmt(jk.grand.peak_ms, 0)} ms with onset {fmt(jk.grand.onset_ms, 0)} ms.")

    mo.md(f"""
## H2: do the families differ in onset and peak latency? (step 6)

The prereg tests latencies only where **both** families meet H1 after Holm correction across datasets (report 02).
Within this dataset, before correction, {_gate}. The estimates below are computed regardless.

- **Onset (H2a, primary outcome).** {describe_paired(h2a, "onset", bf=True)}
- **Peak (H2b).** {describe_paired(h2b, "peak", bf=True)}

**Stability of the jackknife (diagnostic).** {_stab("Polar", jk_p)} {_stab("Cartesian", jk_c)}
Undefined subaverage latencies (A-014): {"none" if not _undef else _undef}.
""")
    return


@app.cell
def _(jk_c, jk_p, mo, pd):
    _t = pd.concat([jk_p.subaverages.assign(family="polar"), jk_c.subaverages.assign(family="Cartesian")])
    mo.accordion({"Jackknife subaverages": mo.ui.table(_t.round(2), selection=None)})
    return


@app.cell
def _(describe_paired, fmt, inference, mo, strength_c, strength_p, uvc, uvp):
    h3 = inference.paired_test(strength_p, strength_c)
    mo.md(f"""
## H3: do the families differ in strength? (step 7)

Strength is each participant's mean bias-corrected unique variance over 0–1000 ms.
{describe_paired(h3, "strength", unit="", d=4)}
Descriptively, the per-participant peak unique variance averaged {fmt(uvp.max(1).mean(), 4)} (polar) and
{fmt(uvc.max(1).mean(), 4)} (Cartesian).
""")
    return (h3,)


@app.cell
def _(DS, acc, coll, config, ct_c, ct_d, ct_dec, ct_full, ct_p, fam, h2a, h2b, h3, jk_c, jk_p, json, loc,
      mo, np, part, rdms, strength_c, strength_p):
    def _test(t):
        return None if t is None else {k: (list(v) if isinstance(v, tuple) else v)
                                       for k, v in vars(t).items() if k != "extra"}

    def _jk(j):
        return {"onset_spread_ms": j.onset_spread_ms, "n_distinct_peaks": j.n_distinct_peaks,
                "n_undefined": int(len(j.undefined)), "grand_peak_ms": j.grand.peak_ms,
                "grand_onset_ms": j.grand.onset_ms, "subaverages": j.subaverages.to_dict("records")}

    out = config.OUT_DIR / "stats" / DS
    out.mkdir(parents=True, exist_ok=True)
    summary = {
        "dataset": DS, "n": rdms.n, "subjects": rdms.subjects, "n_locations": len(loc),
        "n_pairs": int(rdms.pairs.shape[0]), "families": {"polar": fam.polar, "cartesian": fam.cartesian},
        "collinearity": {"vif": coll["vif"].to_dict(), "unique_polar": coll["unique_polar"],
                         "unique_cartesian": coll["unique_cartesian"]},
        "n_bias_perm": part.n_perm,
        "tests": {"decoding": ct_dec.to_dict(), "full_model": ct_full.to_dict(), "uv_polar": ct_p.to_dict(),
                  "uv_cartesian": ct_c.to_dict(), "uv_diff": ct_d.to_dict()},
        "strength": {"polar": strength_p.tolist(), "cartesian": strength_c.tolist()},
        "h2a": _test(h2a), "h2b": _test(h2b), "h3": _test(h3),
        "jackknife": {"polar": _jk(jk_p), "cartesian": _jk(jk_c)},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float, allow_nan=True))
    np.savez_compressed(out / "timecourses.npz", times=config.TIMES, accuracy=acc,
                        **{f"corrected_{k}": v for k, v in part.corrected.items()},
                        **{f"null_{k}": v for k, v in part.null_mean.items()}, shared=part.shared)
    mo.md(f"Saved `{out.relative_to(config.ROOT)}/summary.json` and `timecourses.npz` for report 02.")
    return


if __name__ == "__main__":
    app.run()
