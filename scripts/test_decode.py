"""Tests for scripts/decode.py (prereg step 1). Run before any real decoding.

  python scripts/test_decode.py            # simulated data only
  python scripts/test_decode.py --real     # + shuffled-label control on one real subject

Simulated tests plant a known structure and check that decoding recovers it.
The --real test permutes labels, so its output is chance by construction and
reveals nothing about real location effects (prereg foreknowledge section).
Exit code 1 if any test fails.
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import decode as D  # noqa: E402

FAILS = []


def check(cond, msg):
    print(f"  [{'PASS' if cond else 'FAIL'}] {msg}")
    if not cond:
        FAILS.append(msg)


def make_dataset(root: Path, name="Synth", n_subs=2, n_loc=8, n_per=40, n_ch=17, n_t=20,
                 signal=(8, 14), snr=1.0, imbalance=False, seed=0):
    """Locations on a 4-deg circle. During `signal` timepoints, each trial's pattern is
    snr * (x * w_x + y * w_y) + N(0, 1), i.e. a linear Cartesian code, so pairwise
    separability grows with Euclidean distance. Outside it: pure noise."""
    rng = np.random.default_rng(seed)
    ang = np.arange(n_loc) * 2 * np.pi / n_loc
    xy = 4 * np.c_[np.cos(ang), np.sin(ang)]
    labels = np.arange(1, n_loc + 1)
    (root / name).mkdir(parents=True)
    pd.DataFrame({"label": labels, "x_deg": xy[:, 0], "y_deg": xy[:, 1], "radius_deg": 4.0,
                  "polar_angle_deg": np.degrees(ang)}).to_csv(root / name / "local_info.csv", index=False)
    w = rng.standard_normal((2, n_ch)) / np.sqrt(n_ch)
    for s in range(1, n_subs + 1):
        counts = [n_per if not imbalance or k % 2 else n_per // 3 for k in range(n_loc)]
        y = np.repeat(labels, counts).astype(np.int16)
        rng.shuffle(y)
        X = rng.standard_normal((len(y), n_ch, n_t)).astype(np.float32)
        pat = (xy[y - 1] / 4) @ w                                       # trials x channels
        X[:, :, signal[0]:signal[1]] += snr * pat[:, :, None]
        sd = root / name / f"sub-{s:02d}"
        sd.mkdir()
        np.save(sd / "EEG.npy", X)
        np.save(sd / "labels.npy", y)
    return xy, w


def test_pair_order():
    print("\n1. Pair order (A-008)")
    ii, jj = D.pair_indices(4)
    check(list(zip(ii + 1, jj + 1)) == [(2, 1), (3, 1), (3, 2), (4, 1), (4, 2), (4, 3)],
          "tril k=-1 row-major: (2,1),(3,1),(3,2),(4,1),(4,2),(4,3)")


def test_recovery_and_driver(tmp: Path, n_jobs: int):
    print("\n2. Signal recovery + full driver on simulated data")
    data, out = tmp / "data", tmp / "out"
    snr = 1.5
    xy, w = make_dataset(data, snr=snr)
    t0 = time.time()
    D.main(["--data", str(data), "--out", str(out), "--datasets", "Synth", "--n-jobs", str(n_jobs)])
    print(f"  (driver took {time.time() - t0:.1f} s)")
    rdm = np.load(out / "Synth" / "sub-01" / "rdm.npy")
    pairs = pd.read_csv(out / "Synth" / "sub-01" / "pairs.csv")
    meta = json.loads((out / "Synth" / "sub-01" / "meta.json").read_text())
    check(rdm.shape == (20, 28) and np.isfinite(rdm).all(), f"rdm shape {rdm.shape}, all finite")
    check(len(pairs) == 28 and list(pairs.columns) == ["pair", "row_label", "col_label"], "pairs.csv layout")
    check(meta["complete"] and meta["master_seed"] == D.MASTER_SEED, "meta.json complete + seed recorded")
    noise = rdm[:8].mean()
    sig = rdm[8:14]
    check(0.45 < noise < 0.55, f"noise-only timepoints at chance: mean acc {noise:.3f}")
    # Bayes-optimal accuracy per pair: noise is iid N(0,1) per channel, so the class means are
    # d = snr * ||(xy_a - xy_b)/4 @ w|| apart and the optimal accuracy is Phi(d / 2).
    dpat = ((xy[pairs.row_label - 1] - xy[pairs.col_label - 1]) / 4) @ w
    opt = norm.cdf(snr * np.linalg.norm(dpat, axis=1) / 2)
    obs = sig.mean(0)
    print(f"  per-pair optimal acc {opt.min():.2f}-{opt.max():.2f} (mean {opt.mean():.3f})")
    check(0.9 * opt.mean() < obs.mean() <= opt.mean() + 0.02,
          f"signal timepoints near the Bayes-optimal bound: obs {obs.mean():.3f} vs optimal {opt.mean():.3f}")
    r = np.corrcoef(obs, opt)[0, 1]
    check(r > 0.9, f"per-pair accuracy tracks the optimal bound: r = {r:.2f}")
    eu = np.hypot(*(xy[pairs.row_label - 1] - xy[pairs.col_label - 1]).T)
    rho = spearmanr(obs, eu)[0]
    check(rho > 0.7, f"RDM tracks planted Euclidean geometry: Spearman rho {rho:.2f}")
    return data, out, rdm


def test_determinism(data: Path, out: Path, rdm_ref: np.ndarray, tmp: Path):
    print("\n3. Determinism and resume")
    out2 = tmp / "out_serial"
    D.main(["--data", str(data), "--out", str(out2), "--datasets", "Synth", "--n-jobs", "1"])
    check(np.array_equal(np.load(out2 / "Synth" / "sub-01" / "rdm.npy"), rdm_ref),
          "identical output for n_jobs=1 vs parallel run")
    mtime = (out / "Synth" / "sub-01" / "rdm.npy").stat().st_mtime
    D.main(["--data", str(data), "--out", str(out), "--datasets", "Synth", "--n-jobs", "1"])
    check((out / "Synth" / "sub-01" / "rdm.npy").stat().st_mtime == mtime, "re-run skips finished subjects")
    r1 = np.load(out / "Synth" / "sub-01" / "rdm.npy")
    r2 = np.load(out / "Synth" / "sub-02" / "rdm.npy")
    check(not np.array_equal(r1, r2), "different subjects get different random streams")


def test_balancing(tmp: Path):
    print("\n4. Class balancing with unequal trial counts, no signal")
    data = tmp / "data_imb"
    _ = make_dataset(data, name="Imb", n_subs=1, n_t=6, snr=0.0, imbalance=True, seed=1)
    y = np.load(data / "Imb" / "sub-01" / "labels.npy")
    X = np.load(data / "Imb" / "sub-01" / "EEG.npy")
    print(f"  trial counts per label: {np.unique(y, return_counts=True)[1].tolist()}")
    accs = [D.decode_timepoint(X[:, :, t], y, np.arange(1, 9), D.stream_seed("Imb", "sub-01", 0, t))[0]
            for t in range(6)]
    m = float(np.mean(accs))
    check(0.45 < m < 0.55, f"chance stays 0.5 despite 40-vs-13 imbalance: mean acc {m:.3f}")


def test_real_shuffled(tmp: Path, n_jobs: int):
    print("\n5. Shuffled-label control on one real subject (Foster2017_Exp1 sub-02, 10 timepoints)")
    out = tmp / "real"
    D.main(["--data", str(D.REPO / "data"), "--out", str(out), "--datasets", "Foster2017_Exp1",
            "--subjects", "sub-02", "--timepoints", "40:50", "--shuffle-labels", "--n-jobs", str(n_jobs)])
    rdm = np.load(tmp / "real_shuffled" / "Foster2017_Exp1" / "sub-02" / "rdm.npy")
    vals = rdm[40:50]
    m = float(np.nanmean(vals))
    check(np.isfinite(vals).all() and np.isnan(rdm[:40]).all(), "only requested timepoints computed")
    check(0.47 < m < 0.53, f"shuffled labels give chance: mean acc {m:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=4)
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        test_pair_order()
        data, out, rdm = test_recovery_and_driver(tmp, a.n_jobs)
        test_determinism(data, out, rdm, tmp)
        test_balancing(tmp)
        if a.real:
            test_real_shuffled(tmp, a.n_jobs)
    print(f"\n{'ALL TESTS PASSED' if not FAILS else f'{len(FAILS)} FAILED: ' + '; '.join(FAILS)}")
    sys.exit(1 if FAILS else 0)
