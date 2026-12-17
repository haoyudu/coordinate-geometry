"""D-005: audit label -> coordinate mappings (read-only; see DECISIONS.md).

For every dataset, check local_info.csv against
  (a) internal consistency: common schema, radius = hypot(x, y),
      polar_angle = atan2(y, x) CCW from +x in [0, 360), unique locations;
  (b) the label set actually present in every subject's labels.npy;
  (c) an independent expectation written from the source documentation
      (source_data_info.txt / original authors' code), transcribed below.

Uses metadata and label arrays only -- no EEG data are read, so the audit adds
no foreknowledge of location effects (prereg "Foreknowledge" section).

Usage:  python scripts/audit_coordinates.py [--data data]   (exit code 1 on any failure)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

COMMON_COLS = ["label", "x_deg", "y_deg", "radius_deg", "polar_angle_deg"]
TOL = 1e-3


def polar_expected(labels, angle_of_label, r):
    """Expected (x, y) from a 'bin k -> CCW-from-+x angle' rule at radius r."""
    a = np.radians([angle_of_label(k) for k in labels])
    return r * np.cos(a), r * np.sin(a)


def exp_foster_cw_from_right(r):
    # source: "0 deg=right; values increase clockwise on screen"; bin k centre = (k-1)*45 CW
    # -> CCW-from-+x angle = -(k-1)*45
    return lambda labels: polar_expected(labels, lambda k: -(k - 1) * 45, r)


def exp_foster_ccw_from_lower(r):
    # source: "0 deg=lower vertical; values increase counterclockwise on screen"
    # -> CCW-from-+x angle = 270 + (k-1)*45
    return lambda labels: polar_expected(labels, lambda k: 270 + (k - 1) * 45, r)


def exp_lu(labels):
    # authors' Generate_hyp_feature_RDMs.ipynb: coordinate = (level - 1.5) * 3 deg with 0-based
    # level, i.e. (level - 2.5) * 3 with 1-based; data_info: label = 4*(h-1) + v
    labels = np.asarray(labels)
    h, v = (labels - 1) // 4 + 1, (labels - 1) % 4 + 1
    return (h - 2.5) * 3.0, (v - 2.5) * 3.0


EXPECTED = {
    "Foster2016_Exp1": ("source_data_info: 0=right, CW; r=4", exp_foster_cw_from_right(4.0)),
    "Foster2016_Exp2": ("source_data_info: 0=right, CW; r=4", exp_foster_cw_from_right(4.0)),
    "Foster2016_Exp3": ("source_data_info: 0=lower vertical, CCW; r=4", exp_foster_ccw_from_lower(4.0)),
    "Foster2017_Exp1": ("source_data_info: 0=right, CW; r=3.8", exp_foster_cw_from_right(3.8)),
    "Lu2025": ("authors' notebook + data_info ID formula", exp_lu),
    "Phangwiwat2024": (None, None),  # no independent label->location source available locally
}


def audit(data: Path) -> bool:
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(f"    [{'PASS' if cond else 'FAIL'}] {msg}")
        ok &= bool(cond)

    for ds, (src, fn) in EXPECTED.items():
        print(f"\n== {ds}")
        df = pd.read_csv(data / ds / "local_info.csv")
        check(list(df.columns) == COMMON_COLS, f"schema {list(df.columns)}")
        if "polar_angle_deg" not in df:
            df["polar_angle_deg"] = np.degrees(np.arctan2(df.y_deg, df.x_deg)) % 360
        lab = df.label.to_numpy()
        check(np.array_equal(lab, np.arange(1, len(lab) + 1)), f"labels 1..{len(lab)} in order")
        check(np.allclose(np.hypot(df.x_deg, df.y_deg), df.radius_deg, atol=TOL), "radius = hypot(x, y)")
        ang = np.degrees(np.arctan2(df.y_deg, df.x_deg)) % 360
        dang = np.abs((ang - df.polar_angle_deg + 180) % 360 - 180)
        check(np.all(dang < TOL) and df.polar_angle_deg.between(0, 360, inclusive="left").all(),
              "polar_angle = atan2(y, x), CCW from +x, in [0, 360)")
        check(len(df[["x_deg", "y_deg"]].round(3).drop_duplicates()) == len(df), "locations unique")

        subs = sorted((data / ds).glob("sub-*/labels.npy"))
        present = [set(np.unique(np.load(f)).astype(int)) for f in subs]
        check(all(p == set(lab) for p in present), f"all {len(subs)} subjects use exactly the CSV labels")

        if fn is None:
            print("    [SKIP] labels assigned during harmonization; coordinates verified against the paper "
                  "and label<->coordinate link confirmed by the harmonizer (DECISIONS.md D-008)")
            continue
        ex, ey = fn(lab)
        err = np.max(np.hypot(df.x_deg - ex, df.y_deg - ey))
        check(err < TOL, f"matches {src} (max error {err:.2e} deg)")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=Path(__file__).resolve().parents[1] / "data", type=Path)
    good = audit(ap.parse_args().data)
    print("\nAUDIT", "PASSED" if good else "FAILED")
    sys.exit(0 if good else 1)
