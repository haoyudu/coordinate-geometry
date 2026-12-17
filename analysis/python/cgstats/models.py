"""Model RDMs (prereg step 2), family definitions (Indices) and collinearity (A-013)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor

FEATURES = ("theta", "r", "x", "y")


@dataclass(frozen=True)
class Families:
    polar: tuple[str, ...]
    cartesian: tuple[str, ...]
    varying_ecc: bool

    @property
    def full(self) -> tuple[str, ...]:
        return self.polar + self.cartesian

    def idx(self, which: str) -> list[int]:
        cols = {"polar": self.polar, "cartesian": self.cartesian, "full": self.full}[which]
        return [FEATURES.index(c) for c in cols]


def families(loc: pd.DataFrame, tol: float = 1e-6) -> Families:
    """Constant eccentricity (SD of radii <= tol deg; the Foster rings carry ~1e-7 float
    noise) drops r from the polar family, as in the prereg Indices section."""
    varying = float(np.std(loc.r, ddof=1)) > tol
    return Families(("theta", "r") if varying else ("theta",), ("x", "y"), varying)


def pair_index(loc: pd.DataFrame, pairs: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    pos = pd.Series(np.arange(len(loc)), index=loc.label)
    return pos[pairs.row_label].to_numpy(), pos[pairs.col_label].to_numpy()


def model_features(loc: pd.DataFrame, ir: np.ndarray, ic: np.ndarray,
                   perms: np.ndarray | None = None) -> np.ndarray:
    """Dissimilarities (..., pairs, 4) in FEATURES order.

    perms (n_perm, n_locations): location k takes the coordinates of location perms[:, k].
    Relabelling the model this way is the same as jointly permuting the neural RDM's
    rows and columns (A-010; checked in 00_validate).
    """
    coords = loc[["theta", "r", "x", "y"]].to_numpy().T          # (4, L)
    if perms is not None:
        coords = coords[:, perms]                                 # (4, n_perm, L)
    a, b = coords[..., ir], coords[..., ic]
    d = np.abs(a - b)
    d[0] = np.minimum(d[0], 360.0 - d[0])                         # circular theta (A-009)
    return np.moveaxis(d, 0, -1)


def model_rdms(loc: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    ir, ic = pair_index(loc, pairs)
    return pd.DataFrame(model_features(loc, ir, ic), columns=FEATURES)


def collinearity(M: pd.DataFrame, fam: Families) -> dict:
    """Correlations and VIFs among the model RDMs used, plus the share of an
    equal-weight composite of each family that the other family cannot reproduce.
    That share bounds how much unique variance a pure code of that family can show."""
    X = M[list(fam.full)]
    Xc = np.column_stack([np.ones(len(X)), X.to_numpy()])
    vif = pd.Series([variance_inflation_factor(Xc, j + 1) for j in range(X.shape[1])], index=X.columns)

    def z(v):
        return (v - v.mean()) / v.std(ddof=1)

    def composite(cols):
        return z(sum(z(M[c]) for c in cols))

    def unexplained(y, cols):
        A = np.column_stack([np.ones(len(M)), M[list(cols)].to_numpy()])
        resid = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
        return float(resid @ resid / ((y - y.mean()) @ (y - y.mean())))

    return {"corr": X.corr(), "vif": vif,
            "unique_polar": unexplained(composite(fam.polar), fam.cartesian),
            "unique_cartesian": unexplained(composite(fam.cartesian), fam.polar)}
