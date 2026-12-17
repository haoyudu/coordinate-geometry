"""Variance partitioning (prereg step 3) with permutation bias correction (step 4).

All 1000 permuted designs of a participant are handled as one batch: a batched QR of
the (n_perm, pairs, k) design stack, projected onto every timepoint at once.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .config import N_BIAS_PERM, rng_for, subject_number
from .io import NeuralRDMs
from .models import Families, model_features, pair_index

MEASURES = ("full", "uv_polar", "uv_cartesian")


def r2(X: np.ndarray, Yc: np.ndarray, ssy: np.ndarray) -> np.ndarray:
    """R^2 of every column of Yc (pairs, T; column-centred) on each design X (..., pairs, k),
    with an intercept. Centring X is equivalent to the intercept. z-scoring X and y, as
    the prereg describes, leaves R^2 unchanged, so it is not done."""
    Q, _ = np.linalg.qr(X - X.mean(axis=-2, keepdims=True))
    proj = np.einsum("...pk,pt->...kt", Q, Yc)
    return (proj ** 2).sum(axis=-2) / ssy


def partition(F: np.ndarray, Yc: np.ndarray, ssy: np.ndarray, fam: Families) -> np.ndarray:
    """(..., 3, T): full R^2, UV_polar = full - R^2(cartesian), UV_cartesian = full - R^2(polar)."""
    full = r2(F[..., fam.idx("full")], Yc, ssy)
    return np.stack([full,
                     full - r2(F[..., fam.idx("cartesian")], Yc, ssy),
                     full - r2(F[..., fam.idx("polar")], Yc, ssy)], axis=-2)


def subject_partition(rdm: np.ndarray, loc: pd.DataFrame, pairs: pd.DataFrame, fam: Families,
                      rng: np.random.Generator, n_perm: int = N_BIAS_PERM) -> dict[str, np.ndarray]:
    """One participant. rdm: (T, pairs). Returns observed, null_mean, corrected (3, T)."""
    Y = rdm.T
    Yc = Y - Y.mean(axis=0)
    ssy = (Yc ** 2).sum(axis=0)
    ir, ic = pair_index(loc, pairs)
    F = model_features(loc, ir, ic)
    if np.linalg.matrix_rank(F[:, fam.idx("full")] - F[:, fam.idx("full")].mean(0)) < len(fam.full):
        raise ValueError("full-model design is rank deficient")
    observed = partition(F, Yc, ssy, fam)
    # One set of permutations per participant, reused at every timepoint (A-010).
    perms = rng.permuted(np.tile(np.arange(len(loc)), (n_perm, 1)), axis=1)
    null_mean = partition(model_features(loc, ir, ic, perms), Yc, ssy, fam).mean(axis=0)
    return {"observed": observed, "null_mean": null_mean, "corrected": observed - null_mean}


@dataclass
class DatasetPartition:
    """Arrays are (participants, T)."""
    corrected: dict[str, np.ndarray]
    observed: dict[str, np.ndarray]
    null_mean: dict[str, np.ndarray]
    n_perm: int

    @property
    def shared(self) -> np.ndarray:  # descriptive (prereg Indices)
        c = self.corrected
        return c["full"] - c["uv_polar"] - c["uv_cartesian"]


def dataset_partition(d: NeuralRDMs, loc: pd.DataFrame, fam: Families, n_perm: int = N_BIAS_PERM,
                      n_jobs: int = -1) -> DatasetPartition:
    def one(i):
        rng = rng_for(d.dataset, "bias", subject_number(d.subjects[i]), 0)
        return subject_partition(d.rdm[i], loc, d.pairs, fam, rng, n_perm)

    res = Parallel(n_jobs=n_jobs)(delayed(one)(i) for i in range(d.n))
    pack = {k: {m: np.stack([r[k][j] for r in res]) for j, m in enumerate(MEASURES)}
            for k in ("corrected", "observed", "null_mean")}
    return DatasetPartition(**pack, n_perm=n_perm)
