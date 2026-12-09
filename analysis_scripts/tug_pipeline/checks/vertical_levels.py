"""Level checks for the candidate vertical axes (next_steps.md item 1, step 5): every recording with a TUG
annotation, both camera views (and the single-camera files of patient001-003).

Verticals compared (unit vectors in the colour-camera frame):
  calibration  the world_up_vector stored in the calibration json (one constant for all cameras: the depth
               camera's up axis in the colour frame, i.e. the 6-degree depth-to-colour tilt)
  imu          the recording's mean static accelerometer reading, remapped from the Azure Kinect IMU frame
               (+X backward, +Y left, +Z down) to the colour frame (+X right, +Y down, +Z forward):
               camera = (-acc_y, +acc_z, -acc_x)  [extract_transitions.load_imu_up]
  imu_rot      the imu vector additionally rotated by the depth-to-colour rotation R of the calibration entry
               (R @ imu): what the vector would be if the IMU frame followed the tilted depth camera rather
               than the device body / colour camera
  imu_rotT     the same with R transposed (the other composition order), to make the 6-degree test two-sided

Checks (degrees):
  path_out, path_back  elevation of the net pelvis displacement over walkTUG / walk02TUG against the horizontal
                       plane of the vertical (0 = level path; the room floor is level)
  trunk                angle between the mean standing trunk axis (neck - pelvis, over standing01..04) and the
                       vertical (0 = upright)
The colour-camera up axis (0, -1, 0) is included as a fifth reference ("camera").

Writes manuscript_tex/tables/vertical_levels.json (per-recording rows and group medians) and prints the group
medians. Run with the silvertraj python.
"""
import csv
import glob
import json
import os
import sys

import numpy as np

ROOT = "/path/to/project/XG_hotasTUG"
sys.path.insert(0, os.path.join(ROOT, "transition_align_work"))
import extract_transitions as ex  # noqa: E402

OUT = os.path.join(ROOT, "manuscript_tex", "tables", "vertical_levels.json")
VERTICALS = ("calibration", "imu", "imu_rot", "imu_rotT", "camera")
STANDING = ("standing01", "standing02", "standing03", "standing04")


def unit(v):
    return v / np.linalg.norm(v)


def ang(a, b):
    return float(np.degrees(np.arccos(np.clip(np.dot(unit(a), unit(b)), -1, 1))))


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def load_pose(f):
    P = np.load(f).astype(float)
    return P.reshape(-1, 24, 3) if P.ndim == 2 else P


def elevation(P, a, b, up):
    """Elevation (deg) of the net pelvis displacement between the first and last 5 valid frames of [a, b]."""
    if np.isnan(a) or np.isnan(b):
        return np.nan
    a, b = int(a), int(b)
    if not (b > a and b < len(P)):
        return np.nan
    seg = P[a:b + 1, 0, :]
    seg = seg[~np.isnan(seg).any(1)]
    if len(seg) < 10:
        return np.nan
    v = np.nanmedian(seg[-5:], 0) - np.nanmedian(seg[:5], 0)
    return float(np.degrees(np.arcsin(np.dot(unit(v), unit(up)))))


def trunk_angle(P, row, up):
    fr = []
    for p in STANDING:
        a, b = num(row.get(p + "_start")), num(row.get(p + "_stop"))
        if not (np.isnan(a) or np.isnan(b)) and b > a:
            fr += list(range(int(a), min(int(b) + 1, len(P))))
    if len(fr) < 10:
        return np.nan
    t = np.nanmean(P[fr, 12, :] - P[fr, 0, :], 0)     # neck - pelvis (SMPL-24)
    return ang(t, up)


def verticals_for(calib, imu_up, key):
    cal = unit(np.asarray(calib[key]["world_up_vector"], float))
    imu = imu_up[key]
    R = np.asarray(calib[key]["extrinsic_matrix"], float)[:3, :3]
    return {"calibration": cal, "imu": imu, "imu_rot": unit(R @ imu), "imu_rotT": unit(R.T @ imu),
            "camera": np.array([0.0, -1.0, 0.0])}


def main():
    calib = json.load(open(ex.CALIB))
    imu_up = ex.load_imu_up(calib)
    rows = []

    def do(row, cohort, sess, sessdir, sub, views):
        for view in views:
            for f in sorted(glob.glob(os.path.join(ex.POSE_ROOT, sessdir, f"{sub}_{view}*pose3d_mtx.npy"))):
                toks = os.path.basename(f).split("_")
                key = f"{sess}_{toks[0]}_{toks[1]}" if cohort == "healthy" else f"{toks[0]}_{toks[1]}"
                if key not in calib:
                    print("  no calibration entry for", key)
                    continue
                P = load_pose(f)
                ups = verticals_for(calib, imu_up, key)
                rec = {"cohort": cohort, "session": sess, "subject": sub, "view": view, "key": key,
                       "n_frames": int(len(P)),
                       "angle_imu_vs_calibration": ang(ups["imu"], ups["calibration"]),
                       "angle_imu_rot_vs_calibration": ang(ups["imu_rot"], ups["calibration"]),
                       "angle_imu_vs_camera": ang(ups["imu"], ups["camera"])}
                for name, up in ups.items():
                    rec[f"path_out_{name}"] = elevation(P, num(row["walkTUG_start"]), num(row["walkTUG_stop"]), up)
                    rec[f"path_back_{name}"] = elevation(P, num(row["walk02TUG_start"]), num(row["walk02TUG_stop"]), up)
                    rec[f"trunk_{name}"] = trunk_angle(P, row, up)
                rows.append(rec)

    for r in csv.DictReader(open(ex.GT_CSV_HEALTHY, encoding="utf-8-sig")):
        sess, sub = r["Date"], r["subject###"]
        do(r, "healthy", sess, ex.HEALTHY_SESSIONS[sess], sub, ("adt", "chd"))
    for r in csv.DictReader(open(ex.GT_CSV_STROKE, encoding="utf-8-sig")):
        sub = r["subject###"]
        do(r, "stroke", "stroke", ex.STROKE_DIR, sub, ("adt", "chd", "single001"))

    groups = {}
    for rec in rows:
        g = f"{rec['cohort']} {rec['session']} {rec['view']}" if rec["cohort"] == "healthy" else f"stroke {rec['view']}"
        groups.setdefault(g, []).append(rec)
    summary = {}
    print(f"\n{len(rows)} recordings. Group medians (deg): pelvis-path elevation out / back (0 = level), "
          f"standing trunk vs up (0 = upright)")
    print(f"{'group':26s} {'n':>3s} " + " | ".join(f"{v:>22s}" for v in VERTICALS))
    print(f"{'':26s} {'':>3s} " + " | ".join(f"{'out':>6s} {'back':>6s} {'trunk':>7s}" for _ in VERTICALS))
    for g, recs in groups.items():
        summary[g] = {"n": len(recs)}
        cells = []
        for v in VERTICALS:
            m = {}
            for chk in ("path_out", "path_back", "trunk"):
                vals = np.array([rc[f"{chk}_{v}"] for rc in recs], float)
                vals = vals[np.isfinite(vals)]
                m[chk] = {"median": float(np.median(vals)) if vals.size else None,
                          "q1": float(np.percentile(vals, 25)) if vals.size else None,
                          "q3": float(np.percentile(vals, 75)) if vals.size else None,
                          "median_abs": float(np.median(np.abs(vals))) if vals.size else None,
                          "n": int(vals.size)}
            summary[g][v] = m
            cells.append(f"{m['path_out']['median']:+6.1f} {m['path_back']['median']:+6.1f} {m['trunk']['median']:7.1f}")
        print(f"{g:26s} {len(recs):3d} " + " | ".join(cells))
        a = [rc["angle_imu_vs_calibration"] for rc in recs]
        summary[g]["angle_imu_vs_calibration"] = {"median": float(np.median(a)), "min": float(min(a)), "max": float(max(a))}
        summary[g]["angle_imu_vs_camera"] = {"median": float(np.median([rc["angle_imu_vs_camera"] for rc in recs]))}
    json.dump({"verticals": VERTICALS, "checks": ["path_out", "path_back", "trunk"], "rows": rows, "summary": summary},
              open(OUT, "w"), indent=1)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
