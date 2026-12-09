import json, numpy as np, sys, os
sys.path.insert(0, os.getcwd())
import biomarkers as bm
VIEW = sys.argv[sys.argv.index("--view") + 1] if "--view" in sys.argv else "adt"
VERTICAL = sys.argv[sys.argv.index("--vertical") + 1] if "--vertical" in sys.argv else "calibration"
# --view adt|chd and --vertical calibration|imu select the extraction output (same suffix rule as extract_transitions.py)
SFX = ("" if VIEW == "adt" else f"_{VIEW}") + ("" if VERTICAL == "calibration" else f"_{VERTICAL}")
J = json.load(open(f"transitions_biomarkers{SFX}.json"))
rows = []
for key, s in J["subjects"].items():
    pose = np.load(s["pose_file"]); up = np.array(s["world_up"])
    h = pose[:, 0, :] @ up
    v = bm.moving_average_nan(bm.nan_gradient_1d(bm.moving_average_nan(h), 1/30)) / 1000
    for e in s["results"]["GT"]["events"]:
        if e["cls"] == "turn": continue
        a, b = e["start_f"], e["end_f"]; c = (a + b) / 2
        lo, hi = max(0, a - 120), min(len(v), b + 120)
        seg = v[lo:hi]
        j = lo + (np.nanargmax(seg) if e["cls"] == "sit2stand" else np.nanargmin(seg))
        rows.append((key, s["cohort"], e["gt_name"], a, b, j, j - c, a <= j < b, float(v[j])))
import collections
by = collections.defaultdict(list)
for r in rows: by[r[2]].append(r)
for g, rs in by.items():
    off = np.array([r[6] for r in rs]); inside = np.mean([r[7] for r in rs])
    print(f"{g:14s} n={len(rs):3d} extremum inside GT window: {inside:.2f}  offset(frames) median={np.median(off):+.0f} IQR=({np.percentile(off,25):+.0f},{np.percentile(off,75):+.0f})")
print("\nper-subject mean offset over its sit/stand events (healthy 0328 vs 0522 vs stroke):")
subj = collections.defaultdict(list)
for r in rows: subj[r[0]].append(r[6])
for grp in ("session1", "session2", "stroke"):
    m = [np.median(v) for k, v in subj.items() if k.startswith(grp)]
    print(f"  {grp}: n={len(m)} median of per-subject median offset = {np.median(m):+.0f} frames; per-subject: {[int(x) for x in m]}")

import csv
with open(f"gt_window_offset_check{SFX}.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["subject_key", "cohort", "gt_name", "gt_start_f", "gt_end_f",
                "pelvis_v_extremum_frame_(search +-120f)", "offset_from_gt_centre_frames",
                "extremum_inside_gt_window", "pelvis_v_up_at_extremum_m_s"])
    for r in rows:
        w.writerow([r[0], r[1], r[2], r[3], r[4], int(r[5]), int(r[6]), int(r[7]), round(r[8], 3)])
print(f"wrote gt_window_offset_check{SFX}.csv", len(rows), "rows")
