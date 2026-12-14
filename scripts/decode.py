"""Prereg step 1: time-resolved pairwise decoding -> neural RDMs.

For each participant, timepoint and pair of locations, a linear SVM
(sklearn LinearSVC, C=1, L2 penalty) is trained on single-trial 17-channel
voltage patterns with 5x-repeated 5-fold stratified cross-validation. Within
each repetition the location with more trials is randomly subsampled to the
size of the smaller one (chance = 0.5). Features are z-scored per channel
using the training fold's mean/SD. Dissimilarity = mean held-out accuracy over
the 25 folds.

Outputs, per subject, in <out>/<dataset>/<sub>/:
  rdm.npy    float64 [n_timepoints, n_pairs]; pair order per DECISIONS.md A-008
  pairs.csv  pair, row_label, col_label   (pair = 0-based column index in rdm.npy)
  meta.json  seeds, versions, trial counts, convergence warnings, timing

Seeds follow DECISIONS.md A-012 and depend only on (dataset, subject, purpose,
timepoint), so output is identical for any --n-jobs. Finished subjects are
skipped on re-run (resumable); use --overwrite to recompute.

Usage:
  OMP_NUM_THREADS=1 python scripts/decode.py --n-jobs 32
  python scripts/decode.py --datasets Lu2025 --subjects sub-01 --n-jobs 8
  python scripts/decode.py --shuffle-labels ...   # null control, written to <out>_shuffled
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import warnings
import zlib
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC

MASTER_SEED = 20261214  # DECISIONS.md A-012
PURPOSE_DECODE, PURPOSE_SHUFFLE = 0, 1
N_REPS, N_FOLDS, C = 5, 5, 1.0
DATASETS = ["Foster2016_Exp1", "Foster2016_Exp2", "Foster2016_Exp3",
            "Foster2017_Exp1", "Phangwiwat2024", "Lu2025"]
REPO = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- core
def pair_indices(n_locations: int) -> tuple[np.ndarray, np.ndarray]:
    """A-008: lower triangle, row-major, i > j (0-based indices into sorted labels)."""
    return np.tril_indices(n_locations, k=-1)


def stream_seed(dataset: str, subject: str, purpose: int, t: int) -> np.random.SeedSequence:
    """A-012: content-keyed seed, independent of run order / n_jobs."""
    sub_num = int(subject.split("-")[1])
    return np.random.SeedSequence(MASTER_SEED, spawn_key=(zlib.crc32(dataset.encode()), sub_num, purpose, t))


def decode_pair(Xt: np.ndarray, y: np.ndarray, a: int, b: int, rng: np.random.Generator,
                n_reps: int = N_REPS, n_folds: int = N_FOLDS) -> tuple[float, int]:
    """Mean held-out accuracy for locations a vs b at one timepoint.

    Xt: trials x channels. Returns (accuracy, n_convergence_warnings)."""
    ia, ib = np.flatnonzero(y == a), np.flatnonzero(y == b)
    n = min(len(ia), len(ib))
    if n < n_folds:
        raise ValueError(f"locations {a},{b}: only {n} trials in smaller class (< {n_folds} folds)")
    accs, n_warn = [], 0
    for _ in range(n_reps):
        # larger class subsampled to the smaller; the smaller is kept whole (order shuffled, harmless)
        sel = np.concatenate([rng.choice(ia, n, replace=False), rng.choice(ib, n, replace=False)])
        Xs, ys = Xt[sel], y[sel]
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=int(rng.integers(2**31 - 1)))
        for tr, te in skf.split(Xs, ys):
            mu = Xs[tr].mean(axis=0)
            sd = Xs[tr].std(axis=0)
            sd[sd == 0] = 1.0
            clf = LinearSVC(C=C)  # L2 penalty, squared hinge, sklearn defaults otherwise
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always", ConvergenceWarning)
                clf.fit((Xs[tr] - mu) / sd, ys[tr])
            n_warn += sum(issubclass(x.category, ConvergenceWarning) for x in w)
            accs.append(np.mean(clf.predict((Xs[te] - mu) / sd) == ys[te]))
    return float(np.mean(accs)), n_warn


def decode_timepoint(Xt: np.ndarray, y: np.ndarray, labels: np.ndarray, seed: np.random.SeedSequence,
                     shuffle: bool = False) -> tuple[np.ndarray, int]:
    """All pairs at one timepoint -> (accuracy vector in A-008 order, convergence warnings)."""
    rng = np.random.default_rng(seed)
    if shuffle:
        y = rng.permutation(y)
    ii, jj = pair_indices(len(labels))
    out = np.empty(len(ii))
    n_warn = 0
    for p, (i, j) in enumerate(zip(ii, jj)):
        out[p], w = decode_pair(Xt, y, labels[i], labels[j], rng)
        n_warn += w
    return out, n_warn


# --------------------------------------------------------------------------- I/O
def load_labels_order(data: Path, dataset: str) -> np.ndarray:
    """Location order = local_info.csv label order (A-001/A-008)."""
    lab = pd.read_csv(data / dataset / "local_info.csv")["label"].to_numpy().astype(int)
    assert np.array_equal(lab, np.sort(lab)), f"{dataset}: local_info labels not sorted"
    return lab


def subject_dirs(data: Path, dataset: str, only: list[str] | None) -> list[Path]:
    subs = sorted((data / dataset).glob("sub-*"), key=lambda p: int(p.name.split("-")[1]))
    if only:
        subs = [s for s in subs if s.name in only]
    return subs


def versions() -> dict:
    import joblib
    import sklearn
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__, "joblib": joblib.__version__,
            "platform": platform.platform(), "host": platform.node()}


def write_subject(out_dir: Path, rdm: np.ndarray, labels: np.ndarray, meta: dict) -> None:
    """Atomic-ish write: temp files then rename, so a killed run never leaves a partial rdm.npy."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ii, jj = pair_indices(len(labels))
    pd.DataFrame({"pair": np.arange(len(ii)), "row_label": labels[ii], "col_label": labels[jj]}) \
        .to_csv(out_dir / "pairs.csv", index=False)
    (out_dir / "meta.json.tmp").write_text(json.dumps(meta, indent=2))
    np.save(out_dir / "rdm.tmp.npy", rdm)
    os.replace(out_dir / "rdm.tmp.npy", out_dir / "rdm.npy")
    os.replace(out_dir / "meta.json.tmp", out_dir / "meta.json")


# --------------------------------------------------------------------------- driver
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=REPO / "data")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "rdms")
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--subjects", nargs="+", default=None, help="e.g. sub-01 sub-02 (applies to every dataset)")
    ap.add_argument("--timepoints", type=str, default=None,
                    help="testing only: python slice 'start:stop' of timepoint indices; output is then partial")
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--shuffle-labels", action="store_true",
                    help="null control: labels permuted within each timepoint; writes to <out>_shuffled")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)

    from joblib import Parallel, delayed

    if os.environ.get("OMP_NUM_THREADS") != "1" and a.n_jobs > 1:
        print("warning: set OMP_NUM_THREADS=1 to avoid thread oversubscription", file=sys.stderr)
    purpose = PURPOSE_SHUFFLE if a.shuffle_labels else PURPOSE_DECODE
    out_root = a.out.with_name(a.out.name + "_shuffled") if a.shuffle_labels else a.out
    tsel = slice(*[int(x) if x else None for x in a.timepoints.split(":")]) if a.timepoints else slice(None)

    # ---- build job list
    jobs, subj_info = [], {}
    for ds in a.datasets:
        labels = load_labels_order(a.data, ds)
        for sd in subject_dirs(a.data, ds, a.subjects):
            key = (ds, sd.name)
            out_dir = out_root / ds / sd.name
            if (out_dir / "rdm.npy").exists() and not a.overwrite:
                print(f"skip  {ds}/{sd.name} (done)")
                continue
            y = np.load(sd / "labels.npy").astype(int)
            assert set(np.unique(y)) == set(labels), f"{ds}/{sd.name}: labels != local_info"
            n_t = np.load(sd / "EEG.npy", mmap_mode="r").shape[2]
            times = np.arange(n_t)[tsel]
            subj_info[key] = dict(sd=sd, labels=labels, y=y, times=times, out_dir=out_dir,
                                  n_trials={int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))})
            jobs += [(key, int(t)) for t in times]
    if not jobs:
        print("nothing to do")
        return
    n_pairs = {k: len(v["labels"]) * (len(v["labels"]) - 1) // 2 for k, v in subj_info.items()}
    print(f"{len(subj_info)} subjects, {len(jobs)} subject x timepoint jobs, "
          f"{sum(n_pairs[k] for k, _ in jobs)} pair x timepoint cells, n_jobs={a.n_jobs}")

    # ---- run: tasks stream per subject; EEG loaded once per subject in the parent
    def tasks():
        cur_key, X = None, None
        for key, t in jobs:
            if key != cur_key:
                X = np.load(subj_info[key]["sd"] / "EEG.npy")
                cur_key = key
            info = subj_info[key]
            seed = stream_seed(key[0], key[1], purpose, t)
            yield delayed(_job)(key, t, np.ascontiguousarray(X[:, :, t]), info["y"], info["labels"],
                                seed, a.shuffle_labels)

    results = defaultdict(dict)
    remaining = {k: len(v["times"]) for k, v in subj_info.items()}
    t0 = time.time()
    run = Parallel(n_jobs=a.n_jobs, return_as="generator_unordered", pre_dispatch="2*n_jobs")
    for key, t, acc, n_warn, secs in run(tasks()):
        results[key][t] = (acc, n_warn, secs)
        remaining[key] -= 1
        if remaining[key] == 0:
            info = subj_info[key]
            times = info["times"]
            rdm = np.full((np.load(info["sd"] / "EEG.npy", mmap_mode="r").shape[2], n_pairs[key]), np.nan)
            for t in times:
                rdm[t] = results[key][t][0]
            meta = {
                "dataset": key[0], "subject": key[1], "purpose": "shuffled_labels" if a.shuffle_labels else "decode",
                "master_seed": MASTER_SEED, "spawn_key_template": "(crc32(dataset), subject_number, purpose, timepoint)",
                "spawn_key_prefix": [zlib.crc32(key[0].encode()), int(key[1].split("-")[1]), purpose],
                "classifier": f"sklearn.svm.LinearSVC(C={C})", "cv": f"{N_REPS}x repeated {N_FOLDS}-fold StratifiedKFold",
                "balancing": "larger class subsampled to smaller, per repetition",
                "feature_scaling": "per-channel z-score with training-fold mean/SD",
                "labels": info["labels"].tolist(), "n_trials_per_label": info["n_trials"],
                "timepoints_computed": [int(x) for x in times],
                "complete": len(times) == rdm.shape[0],
                "time_ms": (-200 + 20 * np.arange(rdm.shape[0])).tolist(),  # A-002
                "convergence_warnings": int(sum(v[1] for v in results[key].values())),
                "cpu_seconds": round(sum(v[2] for v in results[key].values()), 1),
                "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "versions": versions(), "argv": sys.argv,
            }
            write_subject(info["out_dir"], rdm, info["labels"], meta)
            del results[key]
            done = sum(v == 0 for v in remaining.values())
            print(f"done  {key[0]}/{key[1]}  ({done}/{len(remaining)} subjects, "
                  f"{(time.time() - t0) / 60:.1f} min elapsed, conv. warnings {meta['convergence_warnings']})",
                  flush=True)


def _job(key, t, Xt, y, labels, seed, shuffle):
    s = time.process_time()
    acc, n_warn = decode_timepoint(Xt, y, labels, seed, shuffle)
    return key, t, acc, n_warn, time.process_time() - s


if __name__ == "__main__":
    main()
