"""Apply data actions D-003 and D-004 (see DECISIONS.md).

Idempotent: re-running after a successful run changes nothing. Before any file
is modified, the original is copied to data/_originals/<dataset>/<relpath>
(never overwritten once it exists).

Usage:  python scripts/fix_data.py [--data data] [--dry-run]
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

COMMON_COLS = ["label", "x_deg", "y_deg", "radius_deg", "polar_angle_deg"]


def backup(data: Path, f: Path, dry: bool) -> None:
    dst = data / "_originals" / f.relative_to(data)
    if dst.exists():
        return
    print(f"  backup  {f.relative_to(data)} -> {dst.relative_to(data)}")
    if not dry:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dst)


def d003_lu_labels(data: Path, dry: bool) -> None:
    """D-003: Lu2025 labels float64 -> int16, after checking they are integers in 1..16."""
    print("D-003  Lu2025 labels -> int16")
    for f in sorted((data / "Lu2025").glob("sub-*/labels.npy")):
        y = np.load(f)
        if y.dtype == np.int16:
            print(f"  ok      {f.relative_to(data)} already int16")
            continue
        assert y.ndim == 1, f"{f}: expected 1D, got {y.shape}"
        assert np.all(np.isfinite(y)) and np.all(y == np.round(y)), f"{f}: non-integer labels"
        yi = y.astype(np.int16)
        assert set(np.unique(yi)) == set(range(1, 17)), f"{f}: labels not exactly 1..16"
        assert np.array_equal(yi.astype(y.dtype), y)
        backup(data, f, dry)
        print(f"  write   {f.relative_to(data)} ({y.dtype} -> int16, n={len(yi)})")
        if not dry:
            np.save(f, yi)


def d004_foster2017_local_info(data: Path, dry: bool) -> None:
    """D-004: Foster2017_Exp1 local_info.csv -> common schema with polar_angle_deg."""
    print("D-004  Foster2017_Exp1 local_info.csv -> common schema")
    f = data / "Foster2017_Exp1" / "local_info.csv"
    df = pd.read_csv(f)
    if list(df.columns) == COMMON_COLS:
        print("  ok      already in common schema")
        return
    assert np.allclose(df["eccentricity_deg"], df["radius_deg"]), "eccentricity_deg != radius_deg"
    assert np.allclose(np.hypot(df["x_deg"], df["y_deg"]), df["radius_deg"], atol=1e-5)
    out = df[["label", "x_deg", "y_deg", "radius_deg"]].copy()
    ang = np.degrees(np.arctan2(out["y_deg"], out["x_deg"])) % 360
    out["polar_angle_deg"] = np.where(np.isclose(ang, 360), 0.0, ang)
    backup(data, f, dry)
    print(out.to_string(index=False))
    if not dry:
        out.to_csv(f, index=False, float_format="%.6f")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=Path(__file__).resolve().parents[1] / "data", type=Path)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    d003_lu_labels(a.data, a.dry_run)
    d004_foster2017_local_info(a.data, a.dry_run)
