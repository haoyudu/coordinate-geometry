"""Loading location tables and the neural RDMs written by scripts/decode.py."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_DIR, RDM_DIR, TIMES


def load_locations(dataset: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """label, x, y, r, theta (deg). Coordinates come from x_deg/y_deg only (A-001)."""
    li = pd.read_csv(Path(data_dir) / dataset / "local_info.csv")
    loc = pd.DataFrame({"label": li["label"].astype(int), "x": li["x_deg"], "y": li["y_deg"]})
    loc["r"] = np.hypot(loc.x, loc.y)
    loc["theta"] = np.degrees(np.arctan2(loc.y, loc.x)) % 360
    return loc.reset_index(drop=True)


@dataclass
class NeuralRDMs:
    dataset: str
    subjects: list[str]
    rdm: np.ndarray           # (participants, timepoints, pairs), decoding accuracy
    pairs: pd.DataFrame       # pair, row_label, col_label (shared by all participants)
    meta: list[dict]

    @property
    def n(self) -> int:
        return len(self.subjects)


def load_rdms(dataset: str, rdm_dir: Path = RDM_DIR) -> NeuralRDMs:
    dirs = sorted((Path(rdm_dir) / dataset).glob("sub-*"), key=lambda p: int(p.name.split("-")[1]))
    if not dirs:
        raise FileNotFoundError(f"no subjects under {Path(rdm_dir) / dataset}")
    pairs = pd.read_csv(dirs[0] / "pairs.csv")
    rdms, metas = [], []
    for d in dirs:
        if not pd.read_csv(d / "pairs.csv").equals(pairs):
            raise ValueError(f"{d}: pair order differs from {dirs[0]}")
        m = np.load(d / "rdm.npy")
        if m.shape != (len(TIMES), len(pairs)) or not np.isfinite(m).all():
            raise ValueError(f"{d}: bad rdm.npy {m.shape}")
        rdms.append(m)
        metas.append(json.loads((d / "meta.json").read_text()))
    return NeuralRDMs(dataset, [d.name for d in dirs], np.stack(rdms), pairs, metas)
