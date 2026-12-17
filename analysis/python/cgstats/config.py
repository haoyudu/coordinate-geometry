"""Constants, paths and seeding shared by every stage (prereg steps 2-8).

Seeding follows DECISIONS.md A-012, the same scheme as scripts/decode.py:
SeedSequence(MASTER_SEED, spawn_key=(crc32(dataset), subject, purpose, key)).
The fourth slot is the timepoint in decoding. In the statistics it is a test key
(sign flips) or 0 (bias permutations, which are reused across timepoints, A-010).
"""
from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data"
RDM_DIR = ROOT / "results" / "rdms"
OUT_DIR = ROOT / "results" / "py"              # stats/ and reports/ live under here

MASTER_SEED = 20261214                         # A-012
PURPOSE = {"decode": 0, "bias": 2, "signflip": 3, "simulation": 9}

DATASETS = ("Foster2016_Exp1", "Foster2016_Exp2", "Foster2016_Exp3",
            "Foster2017_Exp1", "Phangwiwat2024", "Lu2025")

N_BIAS_PERM = 1000                             # prereg step 4
N_SIGNFLIP = 10_000                            # prereg inference criteria
ALPHA = 0.05

TIMES = -200.0 + 20.0 * np.arange(101)         # ms, 50 Hz (A-002)
WIN_TEST = (TIMES >= 0) & (TIMES <= 1800)      # H1 / manipulation checks
WIN_LAT = (TIMES >= 0) & (TIMES <= 1000)       # latency and strength

# Keys for the sign-flip streams of each test (fourth spawn-key slot).
TEST_KEYS = {"decoding": 1, "full_model": 2, "uv_polar": 3, "uv_cartesian": 4, "uv_diff": 5}


def rng_for(dataset: str, purpose: str, subject: int = 0, key: int = 0) -> np.random.Generator:
    """Independent, content-keyed random stream (A-012)."""
    ss = np.random.SeedSequence(MASTER_SEED, spawn_key=(zlib.crc32(dataset.encode()), subject,
                                                        PURPOSE[purpose], key))
    return np.random.default_rng(ss)


def subject_number(subject: str) -> int:
    return int(subject.split("-")[1])
