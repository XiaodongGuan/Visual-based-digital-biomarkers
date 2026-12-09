"""Turn detector of the manuscript (option B of turn_detector_investigation/REPORT.md, user decision 2026-10-14): the
turns are rotations of the participant's shoulder line about the vertical, read from the side-view MeTRAbs 3D pose with
the IMU vertical (the pose and the signal of the turn biomarkers; the pose was estimated inside the manually annotated
participant box). No network runs: the stage reads the stored pose only.

RULE (constants declared in turn_detector_investigation on 2026-10-14 and checked there with a session split):
  heading   unwrapped heading of the shoulder line about the vertical (biomarkers.compute_signals, _shoulder_head_deg),
            smoothed with a centred moving average of SMOOTH_S (one gait cycle: removes the step-to-step sway)
  velocity  its derivative, deg/s
  1. from the fastest frame, a candidate grows while the velocity in its direction stays >= max(REL_THR x its peak,
     FLOOR_DEG_S) (the turn-extent rule of turn_extent.py, here with no interruption tolerated);
  2. a candidate is a turn when it rotates by more than TURN_THR_DEG (the 90 deg of the earlier definition);
  3. a turn is divided at its deepest velocity valley when the valley is below SPLIT_REL x the smaller neighbouring
     peak and each part rotates by more than TURN_THR_DEG (two turns in the same direction with a short walk between);
  4. onset and offset are the frames where the rotation of the turn reaches Q_EDGE and 1 - Q_EDGE of its total.
Output: one json per side-view video (scorer `windows` contract, cls `turn`), keyed by the pipeline video_id, in
packed_clean_localdata/tug_only_scores/raw/<cohort>/turn_rot/, with runtime_s (pose loading, heading and rule, one CPU
process). Frames outside the windows are unpredicted, never `not-turn`.

  python turn_rot.py            (silvertraj python; any cwd)
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
XG = "/path/to/project/XG_hotasTUG"
TA = os.path.join(XG, "transition_align_work")
sys.path.insert(0, os.path.join(XG, "manuscript_tex", "scripts"))
sys.path.insert(0, TA)
import tug_common as tc  # noqa: E402
import biomarkers as bm  # noqa: E402
import events as ev  # noqa: E402
import extract_transitions as ex  # noqa: E402

PREDICTOR = "turn_rot"
FPS = 30.0
SMOOTH_S = 1.0          # s, centred moving average of the heading
REL_THR = 0.25          # turn-extent rule: fraction of the candidate's peak velocity
FLOOR_DEG_S = 15.0      # turn-extent rule: velocity floor, deg/s
TOL_FRAMES = 0          # interruptions below the threshold tolerated inside a candidate
TURN_THR_DEG = 90.0     # a turn rotates by more than this
SPLIT_REL = 0.5         # valley / smaller neighbouring peak below which a turn is divided
Q_EDGE = 0.1            # onset / offset at 10 % / 90 % of the rotation
OUT_ROOT = os.path.join(tc.LOCAL, "tug_only_scores", "raw")


def mean_(x, w):
    return pd.Series(x).rolling(w, center=True, min_periods=1).mean().to_numpy()


def grow(v, anchor, thr, lo, hi, tol=TOL_FRAMES):
    """turn_extent.grow: maximal [s, e] around anchor with v >= thr, tolerating `tol` frames below thr."""
    i, last = anchor, anchor
    while i - 1 >= lo:
        i -= 1
        if np.isfinite(v[i]) and v[i] >= thr:
            last = i
        elif last - i > tol:
            break
    s = last
    i, last = anchor, anchor
    while i + 1 < hi:
        i += 1
        if np.isfinite(v[i]) and v[i] >= thr:
            last = i
        elif i - last > tol:
            break
    return s, last


def split_valleys(th, v, s, e):
    """Divide [s, e] at its deepest valley below SPLIT_REL x the smaller neighbouring peak, if both parts rotate by
    more than TURN_THR_DEG; recursive."""
    if e - s < 6:
        return [(s, e)]
    seg = v[s:e + 1]
    best = None
    for k in range(1, len(seg) - 1):
        if not (np.isfinite(seg[k]) and seg[k] <= seg[k - 1] and seg[k] <= seg[k + 1]):
            continue
        if seg[k] < SPLIT_REL * min(np.nanmax(seg[:k]), np.nanmax(seg[k + 1:])):
            m = s + k
            if abs(th[m] - th[s]) > TURN_THR_DEG and abs(th[e] - th[m]) > TURN_THR_DEG and (best is None or seg[k] < best[1]):
                best = (m, seg[k])
    if best is None:
        return [(s, e)]
    return split_valleys(th, v, s, best[0]) + split_valleys(th, v, best[0], e)


def edges(th, s, e, sgn):
    """Frames where the rotation inside [s, e] first reaches Q_EDGE and 1 - Q_EDGE of its total."""
    r = sgn * (th[s:e + 1] - th[s])
    R = r[-1]
    if not np.isfinite(R) or R <= 0:
        return s, e
    r = np.where(np.isfinite(r), r, -np.inf)
    a = s + int(np.argmax(r >= Q_EDGE * R))
    b = s + int(np.argmax(r >= (1 - Q_EDGE) * R))
    return a, max(a, b)


def detect(head_deg):
    """-> list of turns: dict(start_f, end_f, rotation_deg, peak_velocity_deg_s, direction) (frame = pose index)."""
    th = mean_(np.asarray(head_deg, dtype=float), int(round(SMOOTH_S * FPS)) | 1)
    w = np.gradient(th) * FPS
    w[~np.isfinite(th)] = np.nan
    n = len(w)
    used = np.zeros(n, dtype=bool)
    turns = []
    for p in np.argsort(-np.nan_to_num(np.abs(w), nan=0.0)):
        if not np.isfinite(w[p]) or abs(w[p]) < FLOOR_DEG_S:
            break
        if used[p]:
            continue
        sgn = 1.0 if w[p] > 0 else -1.0
        v = sgn * w
        s, e = grow(v, int(p), max(REL_THR * v[p], FLOOR_DEG_S), 0, n)
        used[s:e + 1] = True
        if not (np.isfinite(th[s]) and np.isfinite(th[e]) and sgn * (th[e] - th[s]) > TURN_THR_DEG):
            continue
        for a, b in split_valleys(th, v, s, e):
            rot = float(sgn * (th[b] - th[a]))
            a2, b2 = edges(th, a, b, sgn)
            turns.append(dict(start_f=int(a2), end_f=int(b2), rotation_deg=round(rot, 1),
                              peak_velocity_deg_s=round(float(np.nanmax(v[a:b + 1])), 1), direction=int(sgn)))
    turns.sort(key=lambda t: t["start_f"])
    merged = []                                    # overlapping or touching turns are merged, as the scorer would
    for t in turns:
        if merged and t["start_f"] <= merged[-1]["end_f"] + 1:
            merged[-1]["end_f"] = max(merged[-1]["end_f"], t["end_f"])
        else:
            merged.append(dict(t))
    return merged


def pose_roster():
    """{video_id prefix: (pose file, world up)} of the side-view pose, IMU vertical (the manuscript setting)."""
    ex.set_view("chd")
    ex.set_vertical("imu")
    gt_h, _ = ev.read_gt_csv(ex.GT_CSV_HEALTHY, ("Date", "subject###"))
    gt_s, _ = ev.read_gt_csv(ex.GT_CSV_STROKE, ("subject###",))
    calib = json.load(open(ex.CALIB))
    out = {}
    for key, cohort, pose_f, _, pred_glob, sess in ex.build_roster(gt_h, gt_s):
        wu, src = ex.world_up_for(calib, pose_f, sess if cohort == "healthy" else None)
        out[pred_glob.replace("*.json", "")] = (pose_f, wu, src)
    return out


def main(only=None):
    """Write the turn windows of every side-view video, or only of the video ids in `only` (after a pose patch, so
    that the other documents, and their run times, stay as they are)."""
    roster = pose_roster()
    summary = {}
    for cohort in tc.COHORTS:
        man = json.load(open(tc.COHORTS[cohort]["manifest"]))
        vids = [v["video_id"] for v in man["videos"] if v["cohort"] == "chd"]
        out_dir = os.path.join(OUT_ROOT, cohort, PREDICTOR)
        os.makedirs(out_dir, exist_ok=True)
        done, missing = 0, []
        for vid in vids:
            if only and vid not in only:
                continue
            hit = [(k, v) for k, v in roster.items() if vid.startswith(k)]
            if len(hit) != 1 or hit[0][1][1] is None:
                missing.append(vid)
                continue
            pose_f, wu, src = hit[0][1]
            t0 = time.perf_counter()
            P = np.load(pose_f).astype(np.float64)
            sig = bm.compute_signals(P, bm.unit_vector(np.asarray(wu)), FPS)
            turns = detect(sig["_shoulder_head_deg"])
            runtime_s = time.perf_counter() - t0
            doc = dict(video=vid, video_id=vid, predictor=PREDICTOR,
                       mode="rotation of the 3D shoulder heading about the vertical (MeTRAbs side view, IMU vertical)",
                       label_space="action_gt CLASSES `turn` (v2 scoreboard)",
                       source=dict(pose_file=os.path.relpath(pose_f, XG), vertical=src, n_pose_frames=int(len(P))),
                       fps=int(FPS),
                       params=dict(smooth_s=SMOOTH_S, rel_thr=REL_THR, floor_deg_s=FLOOR_DEG_S, tol_frames=TOL_FRAMES,
                                   turn_thr_deg=TURN_THR_DEG, split_rel=SPLIT_REL, q_edge=Q_EDGE,
                                   declared="turn_detector_investigation (2026-10-14), REPORT.md section 2"),
                       no_claim="frames outside the emitted windows are unpredicted, never `not-turn`",
                       runtime_s=round(runtime_s, 2),
                       n_windows=len(turns),
                       windows=[dict(start_f=t["start_f"], end_f=t["end_f"], cls="turn") for t in turns],
                       diagnostics=dict(turns=turns))
            with open(os.path.join(out_dir, f"{vid}.json"), "w") as fh:
                json.dump(doc, fh, indent=1)
            done += 1
        summary[cohort] = dict(written=done, missing=missing, out_dir=out_dir)
        print(f"{cohort}: {done} side-view videos -> {out_dir}; no pose: {missing}")
    return summary


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", action="append", default=[], help="video id to run again (repeatable); default: all")
    main(only=set(ap.parse_args().video))
