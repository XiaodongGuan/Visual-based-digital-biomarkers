#!/usr/bin/env python
"""Gait quick check (2026-11-04): the co-author's notebook step detector on our side-view pose, in the two TUG walks,
with manual and automatic walk windows. PROVISIONAL, not manuscript numbers.

Questions. (1) Can the side-view 3D pose (IMU vertical) give step count, cadence, step time, step length, stride length
and walking speed in the TUG walks, and do these separate patients from controls? (2) Do the same measures, read inside
automatic walk windows, give the same answer as inside the manual windows?

Step detector: a port of `analyse_gait_section` in tinetti_kinematic.ipynb (cell 12), constants unchanged:
running median of 5 frames on the foot-separation trace, a minimum gap of max(4, 0.25 s) between steps, a minimum step
of 5 % of the body height (head to foot midpoint along the vertical). A left step is a local maximum of
(left foot - right foot) along the progression axis (the net horizontal pelvis displacement over the window); a right
step is a local minimum. Step length = the separation at that extremum; stride length = the distance the same foot moved
between two of its steps; cadence (notebook) = steps x 60 / window duration. Added here: step time and cadence from the
sorted step events, walking speed from the net pelvis displacement, step-length asymmetry, toe height per step (cell 77).

Windows (frames of the pose):
  manual      walkTUG and walk02TUG of the annotation csv.
  auto_bounds walk out = (end of the fast phase of the NTU sit-to-stand window, start of the first detected turn);
              walk back = (end of the first detected turn, start of the second detected turn). The fast phase ends at
              the last frame after the NTU anchor where the vertical pelvis velocity stays >= 20 % of its peak. The
              NTU window is the one matched to the TUG rise (the pickle's matched_gt, as the manuscript's agreement
              table); the turns are the first two turn_rot intervals after the NTU anchor (no annotation used).
  auto_ntu_end as auto_bounds, but the walk out starts at the end of the NTU window (the window is 2.4 s long and
              reaches into the walk; kept for the record).
  auto_ava    the span of the AVA walk labels (route1 majority) inside auto_bounds, from the first to the last walk
              frame; needs at least MIN_WALK_FRAMES walk frames.
The automatic windows need the Linux box (turn_rot and route1 outputs under packed_clean_localdata); elsewhere the
script runs the manual windows only. Roster: the unified 52 controls + 17 patients (tug_common.EXCLUDED). The pose
patch of session2 subject023 applies. Writes manuscript_tex/tables/gait_quick_check.json and prints a summary.
"""
import csv
import glob
import json
import os
import pickle
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
MT = os.path.abspath(os.path.join(HERE, "..", ".."))
XG = os.path.abspath(os.path.join(MT, ".."))
DATA = os.path.join(XG, "data")
TA = os.path.join(XG, "transition_align_work")
POSE = os.path.join(DATA, "metrabs_pose_data", "pose_data_study_smpl24")
POSE_PATCH = os.path.join(DATA, "pose_patch", "pose_data_study_smpl24")
POSE_PATCHES = {"session2_study/subject023_chd001_patient_pose3d_mtx.npy"}
CALIB = os.path.join(DATA, "metrabs_pose_data", "calibration_data.json")
IMU_NPY = os.path.join(DATA, "metrabs_pose_data", "imu_data_all_mean.npy")
IMU_AXIS_ORDER, IMU_AXIS_SIGN = (1, 2, 0), (-1.0, 1.0, -1.0)      # extract_transitions.py
PKL = os.path.join(TA, "transitions_extracted_chd_imu.pkl")
FPS = 30.0
WALKS = ["walkTUG", "walk02TUG"]
WINDOWS = ["manual", "auto_bounds", "auto_ntu_end", "auto_ava"]
FAST_REL = 0.2                # the fast phase: vertical pelvis velocity >= FAST_REL x its peak, around the anchor
KP = dict(pelvis=0, left_ankle=7, right_ankle=8, left_foot=10, right_foot=11, head=15, left_shoulder=16, right_shoulder=17)
# notebook constants (cell 12)
SMOOTH_W = 5
MIN_STEP_GAP = max(4, int(round(FPS * 0.25)))
MIN_STEP_RATIO_OF_HEIGHT = 0.05
TOE_BASELINE_PCT = 5.0        # cell 77
MIN_WALK_FRAMES = 10          # a window shorter than this gives no measures
METRICS = ["n_steps", "cadence_window", "cadence_events", "step_time_s", "step_freq_hz", "stride_time_s",
           "step_len_mm", "step_len_left_mm", "step_len_right_mm", "stride_len_left_mm", "stride_len_right_mm",
           "step_asym", "speed_steps_m_s", "speed_pelvis_m_s", "net_disp_m", "toe_height_left_mm",
           "toe_height_right_mm", "duration_s", "depth_share"]
ROBUST = ["n_steps", "cadence_events", "step_time_s", "step_len_mm", "speed_steps_m_s", "duration_s"]

sys.path.insert(0, os.path.join(MT, "scripts"))
import tug_common as tc  # noqa: E402  (EXCLUDED, LESION_SIDE, PARETIC_SIDE, COHORTS, LOCAL, densify)

TURN_ROT_DIR = {c: os.path.join(tc.LOCAL, "tug_only_scores", "raw", c, "turn_rot") for c in ("healthy", "stroke")}
AVA_DIR = {c: os.path.join(tc.COHORTS[c]["results"], "route1_preds", "majority") for c in ("healthy", "stroke")}
AUTO_AVAILABLE = all(os.path.isdir(d) for d in list(TURN_ROT_DIR.values()) + list(AVA_DIR.values()))


# ------------------------------------------------------------------ loaders
def fnum(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def clinical():
    out = {}
    for path, cohort in ((tc.GT_CSV_HEALTHY, "healthy"),
                         (os.path.join(DATA, "annotations_patients.csv"), "stroke")):
        for r_ in csv.DictReader(open(path, encoding="utf-8-sig")):
            key = f'{r_["Date"].strip()}_{r_["subject###"].strip()}' if cohort == "healthy" else f'stroke_{r_["subject###"].strip()}'
            d = dict(cohort=cohort, tug=fnum(r_.get("TUG (s)")))
            for p in WALKS + ["sit2standTUG", "stand2sitTUG"]:
                d[p] = (fnum(r_.get(p + "_start")), fnum(r_.get(p + "_stop")))
            out[key] = d
    return out


def pose_file(key, view):
    """Side view 'chd' (patients 1-3: single001) or high-angle 'adt'; the subject023 patch applied."""
    if key.startswith("stroke_"):
        sub = key[len("stroke_"):]
        c = glob.glob(os.path.join(POSE, "session3_study", f"{sub}_{view}_*pose3d_mtx.npy"))
        if not c and view == "chd":
            c = glob.glob(os.path.join(POSE, "session3_study", f"{sub}_single*_pose3d_mtx.npy"))
    else:
        sess, sub = key[:9], key[10:]
        c = glob.glob(os.path.join(POSE, f"{sess}_study", f"{sub}_{view}0*_pose3d_mtx.npy"))
    if not c:
        return None
    f = c[0]
    rel = os.path.relpath(f, POSE)
    if rel in POSE_PATCHES:
        f = os.path.join(POSE_PATCH, rel)
        assert os.path.isfile(f), f
    return f


def calib_key(pose_f):
    toks = os.path.basename(pose_f).split("_")
    sess = os.path.basename(os.path.dirname(pose_f)).replace("_study", "")
    if toks[0].startswith("patient"):
        return f"{toks[0]}_{toks[1]}"
    return f"{sess}_{toks[0]}_{toks[1]}"


def load_imu_up(calib):
    imu = np.load(IMU_NPY, allow_pickle=True)
    keys = list(calib)
    assert len(keys) == len(imu), (len(keys), len(imu))
    out = {}
    for k, rec in zip(keys, imu):
        assert k.endswith(rec["filename"].replace(".mkv", "")), (k, rec["filename"])
        a = np.array([rec["imu_data"]["acc_x"], rec["imu_data"]["acc_y"], rec["imu_data"]["acc_z"]], float)
        u = a[list(IMU_AXIS_ORDER)] * np.asarray(IMU_AXIS_SIGN, float)
        u = u / np.linalg.norm(u)
        stored = np.asarray(calib[k]["world_up_vector"], float)
        stored = stored / np.linalg.norm(stored)
        if float(np.dot(u, stored)) < 0:
            u = -u
        out[k] = u
    return out


def ntu_windows(pkl):
    """key -> {'sit2standTUG': (start, end, anchor_f, fast_end_f), 'stand2sitTUG': (...)} of the NTU windows matched
    to the TUG transitions (the pickle's matched_gt), as the manuscript's agreement table uses them. fast_end_f = the
    last frame after the anchor where |pelvis_v_up| stays >= FAST_REL x its peak (the fast phase)."""
    out = {}
    for lab, subs in pkl["events"]["ntu"].items():
        for key, e in subs.items():
            mg = e.get("matched_gt")
            if mg in ("sit2standTUG", "stand2sitTUG"):
                s0, a = int(e["start_f"]), int(e["anchors"]["pelvis_v_up_peak"])
                v = np.abs(np.asarray(e["signals"]["pelvis_v_up"], float))
                thr = FAST_REL * v[a]
                j = a
                while j + 1 < len(v) and np.isfinite(v[j + 1]) and v[j + 1] >= thr:
                    j += 1
                out.setdefault(key, {})[mg] = (s0, int(e["end_f"]), s0 + a, s0 + j)
    return out


def turn_rot_intervals(cohort, vid):
    f = os.path.join(TURN_ROT_DIR[cohort], f"{vid}.json")
    if not os.path.isfile(f):
        return None
    doc = json.load(open(f))
    return sorted((int(w["start_f"]), int(w["end_f"])) for w in doc.get("windows", []) if w.get("cls") == "turn")


def ava_walk_frames(cohort, vid, n):
    f = os.path.join(AVA_DIR[cohort], f"{vid}.json")
    if not os.path.isfile(f):
        return None
    labels = tc.densify(json.load(open(f)), n, ["walk", "stand", "sit"])
    return np.array([x == "walk" for x in labels], bool)


def auto_windows(cohort, vid, n, ntu, turns, walk_mask):
    """auto_bounds, auto_ntu_end and auto_ava for the two walks; None where a bound is missing. Also returns the
    turns used (the first two turn_rot intervals after the NTU rise anchor)."""
    out = {w: {"auto_bounds": None, "auto_ntu_end": None, "auto_ava": None} for w in WALKS}
    used = {}
    if ntu is None or "sit2standTUG" not in ntu or not turns:
        return out, used
    rise_start, rise_end, rise_anchor, fast_end = ntu["sit2standTUG"]
    after = [t for t in turns if t[0] > rise_anchor]
    if not after:
        return out, used
    t1 = after[0]
    used["turn1"] = t1
    out["walkTUG"]["auto_bounds"] = (fast_end + 1, t1[0] - 1)
    out["walkTUG"]["auto_ntu_end"] = (rise_end + 1, t1[0] - 1)
    nxt = [t for t in after[1:] if t[0] > t1[1]]
    if nxt:
        t2 = nxt[0]
        sit = ntu.get("stand2sitTUG")
        if sit is None or t2[0] <= sit[1]:            # the second turn starts before the NTU sit-down window ends
            used["turn2"] = t2
            out["walk02TUG"]["auto_bounds"] = (t1[1] + 1, t2[0] - 1)
            out["walk02TUG"]["auto_ntu_end"] = (t1[1] + 1, t2[0] - 1)
    if walk_mask is not None:
        for w in WALKS:
            b = out[w]["auto_bounds"]
            if b is None or b[1] - b[0] < 1:
                continue
            idx = np.flatnonzero(walk_mask[b[0]:min(b[1], n - 1) + 1]) + b[0]
            if idx.size >= MIN_WALK_FRAMES:
                out[w]["auto_ava"] = (int(idx[0]), int(idx[-1]))
    return out, used


# ------------------------------------------------------------------ notebook port (cell 12 helpers)
def unit(v):
    v = np.asarray(v, float).reshape(-1)
    n = np.linalg.norm(v)
    assert np.isfinite(n) and n > 0
    return v / n


def normalize_rows(v):
    v = np.asarray(v, float)
    out = np.full_like(v, np.nan)
    n = np.linalg.norm(v, axis=1)
    ok = np.isfinite(n) & (n > 0)
    out[ok] = v[ok] / n[ok, None]
    return out


def project_out(v, axis):
    axis = unit(axis)
    return v - (v @ axis)[:, None] * axis[None, :]


def smooth_median(trace, w=SMOOTH_W):
    trace = np.asarray(trace, float)
    out = np.full_like(trace, np.nan)
    hb, ha = (w - 1) // 2, w // 2
    for i in range(len(trace)):
        vals = trace[max(0, i - hb):min(len(trace), i + ha + 1)]
        vals = vals[np.isfinite(vals)]
        if vals.size:
            out[i] = np.median(vals)
    return out


def local_extrema(trace, polarity, min_dist, min_mag):
    trace = np.asarray(trace, float)
    cand = []
    for i in range(1, len(trace) - 1):
        p, c, n = trace[i - 1], trace[i], trace[i + 1]
        if not np.all(np.isfinite([p, c, n])):
            continue
        if polarity == "max":
            mag, ext = c, (c >= p) and (c > n)
        else:
            mag, ext = -c, (c <= p) and (c < n)
        if ext and mag >= min_mag:
            cand.append(i)
    sel = []
    for i in cand:
        if not sel or i - sel[-1] >= min_dist:
            sel.append(i)
            continue
        pm = trace[sel[-1]] if polarity == "max" else -trace[sel[-1]]
        cm = trace[i] if polarity == "max" else -trace[i]
        if cm > pm:
            sel[-1] = i
    return np.asarray(sel, int)


def foot_points(pose, foot, ankle):
    f = np.asarray(pose[:, foot, :], float).copy()
    a = np.asarray(pose[:, ankle, :], float)
    bad = ~np.all(np.isfinite(f), axis=1)
    f[bad] = a[bad]
    return f


def mean_direction(rows, fallback):
    rows = np.asarray(rows, float)
    ok = np.all(np.isfinite(rows), axis=1)
    if not ok.any():
        return unit(fallback)
    m = np.nanmean(rows[ok], axis=0)
    if not np.all(np.isfinite(m)) or np.linalg.norm(m) <= 0:
        return unit(fallback)
    return unit(m)


def analyse_walk(pose, up):
    """analyse_gait_section of the notebook on one window (pose = its frames), plus the additions."""
    n = pose.shape[0]
    up = unit(up)
    lf = foot_points(pose, KP["left_foot"], KP["left_ankle"])
    rf = foot_points(pose, KP["right_foot"], KP["right_ankle"])
    pelvis = np.asarray(pose[:, KP["pelvis"], :], float)
    head = np.asarray(pose[:, KP["head"], :], float)
    ls, rs = np.asarray(pose[:, KP["left_shoulder"], :], float), np.asarray(pose[:, KP["right_shoulder"], :], float)
    lr_rows = normalize_rows(project_out(rs - ls, up))
    fallback = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(unit(fallback), up)) > 0.95:
        fallback = np.array([0.0, 1.0, 0.0])
    fallback = project_out(fallback[None, :], up)[0]
    mean_lr = mean_direction(lr_rows, fallback)
    frame_lr = lr_rows.copy()
    bad = ~np.all(np.isfinite(frame_lr), axis=1)
    frame_lr[bad] = mean_lr
    flip = np.isfinite(frame_lr @ mean_lr) & ((frame_lr @ mean_lr) < 0)
    frame_lr[flip] = -frame_lr[flip]
    mean_ap = unit(np.cross(up, mean_lr))
    ph = project_out(pelvis, up)
    ok = np.all(np.isfinite(ph), axis=1)
    disp = ph[ok][-1] - ph[ok][0] if ok.sum() >= 2 else np.zeros(3)
    if not np.all(np.isfinite(disp)) or np.linalg.norm(disp) <= 1e-8:
        d = np.diff(ph, axis=0)
        d = d[np.all(np.isfinite(d), axis=1)]
        if len(d):
            disp = np.nanmean(d, axis=0)
    if not np.all(np.isfinite(disp)) or np.linalg.norm(disp) <= 1e-8:
        prog = mean_ap
    else:
        prog = unit(disp)
        if np.dot(prog, mean_ap) < 0:
            prog = -prog
    foot_mid = np.nanmean(np.stack([lf, rf]), axis=0)
    height = (head - foot_mid) @ up
    h_ok = height[np.isfinite(height)]
    height_mean = float(np.mean(h_ok)) if h_ok.size else np.nan
    min_step = max(0.0, MIN_STEP_RATIO_OF_HEIGHT * height_mean) if np.isfinite(height_mean) else 0.0
    lp, rp = lf @ prog, rf @ prog
    sep = lp - rp
    sep_s = smooth_median(sep)
    li = local_extrema(sep_s, "max", MIN_STEP_GAP, min_step)
    ri = local_extrema(sep_s, "min", MIN_STEP_GAP, min_step)
    l_step = sep[li]
    l_step = l_step[np.isfinite(l_step) & (l_step > 0)]
    r_step = -sep[ri]
    r_step = r_step[np.isfinite(r_step) & (r_step > 0)]
    l_stride = np.abs(np.diff(lp[li]))
    l_stride = l_stride[np.isfinite(l_stride) & (l_stride > 0)]
    r_stride = np.abs(np.diff(rp[ri]))
    r_stride = r_stride[np.isfinite(r_stride) & (r_stride > 0)]
    dur = (n - 1) / FPS
    n_steps = int(len(l_step) + len(r_step))
    dist_steps = float(np.nansum(l_step) + np.nansum(r_step))
    cadence_nb = n_steps * 60.0 / dur if dur > 0 else np.nan
    speed_steps = dist_steps / dur if dur > 0 else np.nan
    events = np.sort(np.concatenate([li, ri]))
    step_t = np.diff(events) / FPS if events.size >= 2 else np.array([])
    step_t = step_t[step_t > 0]
    stride_t = np.concatenate([np.diff(li), np.diff(ri)]) / FPS if (li.size >= 2 or ri.size >= 2) else np.array([])
    net_disp = float(np.linalg.norm(disp)) if np.all(np.isfinite(disp)) else np.nan
    speed_pelvis = net_disp / dur if dur > 0 else np.nan

    def toe_heights(foot, idx):
        hgt = foot @ up
        fin = hgt[np.isfinite(hgt)]
        if fin.size == 0 or idx.size == 0:
            return np.array([])
        hgt = hgt - float(np.nanpercentile(fin, TOE_BASELINE_PCT))
        idx = np.sort(idx)
        out = []
        for k, p in enumerate(idx):
            a = 0 if k == 0 else int(np.floor((idx[k - 1] + p) / 2.0))
            b = hgt.size - 1 if k == idx.size - 1 else int(np.ceil((p + idx[k + 1]) / 2.0))
            seg = hgt[a:b + 1]
            if np.any(np.isfinite(seg)):
                out.append(float(np.nanmax(seg)))
        return np.asarray(out)
    l_toe, r_toe = toe_heights(lf, li), toe_heights(rf, ri)
    mean = lambda v: float(np.mean(v)) if len(v) else np.nan  # noqa: E731
    return dict(
        n_frames=int(n), duration_s=dur, height_mm=height_mean,
        n_steps=n_steps, n_left=int(len(l_step)), n_right=int(len(r_step)),
        cadence_window=cadence_nb, step_time_s=mean(step_t), step_freq_hz=(1.0 / mean(step_t)) if len(step_t) else np.nan,
        cadence_events=(60.0 / mean(step_t)) if len(step_t) else np.nan,
        stride_time_s=mean(stride_t),
        step_len_left_mm=mean(l_step), step_len_right_mm=mean(r_step),
        stride_len_left_mm=mean(l_stride), stride_len_right_mm=mean(r_stride),
        step_len_mm=mean(np.concatenate([l_step, r_step])),
        step_asym=((mean(r_step) - mean(l_step)) / mean(np.concatenate([l_step, r_step]))) if (len(l_step) and len(r_step)) else np.nan,
        speed_steps_m_s=speed_steps / 1000.0, speed_pelvis_m_s=speed_pelvis / 1000.0, net_disp_m=net_disp / 1000.0,
        toe_height_left_mm=mean(l_toe), toe_height_right_mm=mean(r_toe),
        prog_axis=[float(x) for x in prog], depth_share=float(prog[2] ** 2),
    )


# ------------------------------------------------------------------ statistics
def r(x, nd=3):
    try:
        return None if x is None or not np.isfinite(x) else round(float(x), nd)
    except TypeError:
        return None


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    u = stats.mannwhitneyu(pos, neg, alternative="two-sided").statistic
    a = u / (len(pos) * len(neg))
    return max(a, 1 - a)


def group_test(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return dict(n_h=int(len(a)), n_s=int(len(b)))
    t, p = stats.ttest_ind(a, b, equal_var=False)
    u = stats.mannwhitneyu(a, b, alternative="two-sided").pvalue
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    g = (b.mean() - a.mean()) / sp * (1 - 3 / (4 * (len(a) + len(b)) - 9)) if sp > 0 else np.nan
    return dict(n_h=int(len(a)), n_s=int(len(b)), mean_h=r(a.mean()), sd_h=r(a.std(ddof=1)), mean_s=r(b.mean()),
                sd_s=r(b.std(ddof=1)), welch_p=r(p, 4), mw_p=r(u, 4), hedges_g=r(g), auroc=r(auroc(b, a)))


def icc21(x, y):
    """ICC(2,1): two-way random, single measures, absolute agreement."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.column_stack([x, y])
    n, k = m.shape
    gm = m.mean()
    ms_r = k * ((m.mean(1) - gm) ** 2).sum() / (n - 1)
    ms_c = n * ((m.mean(0) - gm) ** 2).sum() / (k - 1)
    ms_e = ((m - m.mean(1, keepdims=True) - m.mean(0, keepdims=True) + gm) ** 2).sum() / ((n - 1) * (k - 1))
    return float((ms_r - ms_e) / (ms_r + (k - 1) * ms_e + k * (ms_c - ms_e) / n))


def agreement(xs, ys):
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    ok = np.isfinite(xs) & np.isfinite(ys)
    xs, ys = xs[ok], ys[ok]
    if len(xs) < 3:
        return dict(n=int(len(xs)))
    return dict(n=int(len(xs)), pearson_r=r(np.corrcoef(xs, ys)[0, 1]), icc21=r(icc21(xs, ys)), mean_a=r(xs.mean()),
                mean_b=r(ys.mean()), bias_b_minus_a=r((ys - xs).mean()), sd_diff=r((ys - xs).std(ddof=1)))


def tiou(a, b):
    inter = min(a[1], b[1]) - max(a[0], b[0]) + 1
    union = max(a[1], b[1]) - min(a[0], b[0]) + 1
    return max(0.0, inter) / union if union > 0 else 0.0


# ------------------------------------------------------------------ main
def main():
    clin = clinical()
    calib = json.load(open(CALIB))
    imu_up = load_imu_up(calib)
    pkl = pickle.load(open(PKL, "rb"))
    ntu = ntu_windows(pkl)
    video_of = pkl["video_of"]
    H = sorted(k for k, d in clin.items() if d["cohort"] == "healthy" and k not in tc.EXCLUDED["healthy"])
    S = sorted(k for k, d in clin.items() if d["cohort"] == "stroke")
    print(f"automatic windows available: {AUTO_AVAILABLE}  (turn_rot: {TURN_ROT_DIR['healthy']})")
    rows, win_rows, turn_used = [], [], {}
    for key in H + S:
        cohort = clin[key]["cohort"]
        for view in ("chd", "adt"):
            f = pose_file(key, view)
            if f is None:
                continue
            ck = calib_key(f)
            if ck not in imu_up:
                print(f"  WARN no IMU entry for {ck}")
                continue
            pose = np.load(f).astype(float)
            n = pose.shape[0]
            windows = {w: {wt: None for wt in WINDOWS} for w in WALKS}
            for w in WALKS:
                a, b = clin[key][w]
                if np.isfinite(a) and np.isfinite(b):
                    windows[w]["manual"] = (int(a), min(int(b), n - 1))
            if view == "chd" and AUTO_AVAILABLE:
                vid = video_of.get(key)
                turns = turn_rot_intervals(cohort, vid) if vid else None
                mask = ava_walk_frames(cohort, vid, n) if vid else None
                aw, used = auto_windows(cohort, vid, n, ntu.get(key), turns, mask)
                turn_used[key] = used
                for w in WALKS:
                    windows[w].update(aw[w])
            for w in WALKS:
                for wt in WINDOWS:
                    win = windows[w][wt]
                    if win is None:
                        continue
                    a, b = win
                    b = min(b, n - 1)
                    if b - a + 1 < MIN_WALK_FRAMES:
                        continue
                    res = analyse_walk(pose[a:b + 1], imu_up[ck])
                    res.update(key=key, cohort=cohort, view=view, walk=w, window=wt, start_f=int(a), end_f=int(b),
                               pose_file=os.path.relpath(f, XG), tug=clin[key]["tug"])
                    rows.append(res)
                if view == "chd" and windows[w]["manual"] is not None:
                    m = windows[w]["manual"]
                    wr = dict(key=key, cohort=cohort, walk=w, manual=list(m))
                    for wt in WINDOWS[1:]:
                        wr[wt] = list(windows[w][wt]) if windows[w][wt] else None
                        wr[f"tiou_{wt}"] = r(tiou(m, windows[w][wt])) if windows[w][wt] else None
                    win_rows.append(wr)
    out = dict(note=__doc__.strip(),
               params=dict(fps=FPS, smooth_window=SMOOTH_W, min_step_gap_frames=MIN_STEP_GAP,
                           min_step_ratio_of_height=MIN_STEP_RATIO_OF_HEIGHT, toe_baseline_pct=TOE_BASELINE_PCT,
                           min_walk_frames=MIN_WALK_FRAMES, auto_available=AUTO_AVAILABLE,
                           roster="52 controls (tug_common.EXCLUDED applied) + 17 patients"),
               rows=[{k: (r(v) if isinstance(v, float) else v) for k, v in x.items()} for x in rows],
               windows=win_rows, coverage={}, groups={}, agreement_manual_vs_auto={}, cross_view={}, cases={})
    side = [x for x in rows if x["view"] == "chd"]

    def per_participant(sel, m):
        per = {}
        for x in sel:
            per.setdefault((x["cohort"], x["key"]), []).append(x[m])
        vals = {"healthy": [], "stroke": []}
        for (coh, _), v in per.items():
            v = [u for u in v if np.isfinite(u)]
            if v:
                vals[coh].append(float(np.mean(v)))
        return vals

    # coverage: participants with a window of each type, per walk
    for wt in WINDOWS:
        out["coverage"][wt] = {}
        for w in WALKS:
            out["coverage"][wt][w] = {coh: len({x["key"] for x in side if x["window"] == wt and x["walk"] == w and x["cohort"] == coh})
                                      for coh in ("healthy", "stroke")}
    # group separation per window type (side view), per walk and both walks pooled (mean of the two walks)
    for wt in WINDOWS:
        out["groups"][wt] = {}
        for w in WALKS + ["both"]:
            sel = [x for x in side if x["window"] == wt and (w == "both" or x["walk"] == w)]
            out["groups"][wt][w] = {m: group_test(*[per_participant(sel, m)[c] for c in ("healthy", "stroke")]) for m in METRICS}
    # agreement manual vs automatic: same participant and walk; also window tIoU
    for wt in WINDOWS[1:]:
        out["agreement_manual_vs_auto"][wt] = {}
        pair = {}
        for x in side:
            if x["window"] in ("manual", wt):
                pair.setdefault((x["key"], x["walk"]), {})[x["window"]] = x
        for coh in ("healthy", "stroke", "all"):
            block = {}
            for m in METRICS:
                xs, ys = [], []
                for (key, w), d in pair.items():
                    if "manual" in d and wt in d and (coh == "all" or d["manual"]["cohort"] == coh):
                        xs.append(d["manual"][m])
                        ys.append(d[wt][m])
                block[m] = agreement(xs, ys)
            ti = [wr[f"tiou_{wt}"] for wr in win_rows if wr[f"tiou_{wt}"] is not None and (coh == "all" or wr["cohort"] == coh)]
            block["window_tiou"] = dict(n=len(ti), mean=r(np.mean(ti)) if ti else None, median=r(np.median(ti)) if ti else None,
                                        frac_ge_05=r(np.mean(np.asarray(ti) >= 0.5)) if ti else None)
            out["agreement_manual_vs_auto"][wt][coh] = block
    # cross-view (manual windows): side vs high-angle, same recording and walk
    pair = {}
    for x in rows:
        if x["window"] == "manual":
            pair.setdefault((x["key"], x["walk"]), {})[x["view"]] = x
    for m in METRICS:
        for coh in ("healthy", "stroke", "all"):
            xs, ys = [], []
            for (key, w), d in pair.items():
                if "chd" in d and "adt" in d and (coh == "all" or d["chd"]["cohort"] == coh):
                    xs.append(d["chd"][m])
                    ys.append(d["adt"][m])
            out["cross_view"].setdefault(m, {})[coh] = agreement(xs, ys)
    # the case patients (side view, manual and automatic windows)
    for pat in ("patient004", "patient010", "patient005", "patient014", "patient016", "patient011", "patient013"):
        key = f"stroke_{pat}"
        les = tc.LESION_SIDE.get(pat)
        c = dict(lesion=les, paretic=tc.PARETIC_SIDE.get(les) if les else None, turns_auto=turn_used.get(key), windows={})
        for x in side:
            if x["key"] == key:
                c["windows"][f"{x['walk']}:{x['window']}"] = {k: r(x[k]) for k in ROBUST + ["step_len_left_mm", "step_len_right_mm", "step_asym", "speed_pelvis_m_s"]}
        out["cases"][pat] = c
    json.dump(out, open(os.path.join(MT, "tables", "gait_quick_check.json"), "w"), indent=1)

    # ---------------- summary
    print("\nCOVERAGE (participants with a window; healthy / stroke):")
    for wt in WINDOWS:
        print(f"  {wt:12s} " + "  ".join(f"{w} {out['coverage'][wt][w]['healthy']}/{out['coverage'][wt][w]['stroke']}" for w in WALKS))
    for wt in WINDOWS:
        g = out["groups"][wt]["both"]
        if not any("mean_h" in g[m] for m in METRICS):
            continue
        print(f"\nGROUP, window = {wt}, both walks pooled (mean +- SD; Welch p; Hedges g; AUROC):")
        for m in METRICS:
            x = g[m]
            if "mean_h" in x:
                print(f"  {m:22s} H {x['mean_h']:9.3f} +- {x['sd_h']:7.3f} ({x['n_h']:2d})  S {x['mean_s']:9.3f} +- {x['sd_s']:7.3f} ({x['n_s']:2d})  p {x['welch_p']:.4f}  g {x['hedges_g']:6.2f}  AUROC {x['auroc']}")
    for wt in WINDOWS[1:]:
        blk = out["agreement_manual_vs_auto"][wt].get("all", {})
        if blk.get("window_tiou", {}).get("n"):
            print(f"\nAGREEMENT manual vs {wt} (same participant and walk; all): r / ICC / bias (auto - manual)")
            print(f"  window tIoU: n {blk['window_tiou']['n']} mean {blk['window_tiou']['mean']} median {blk['window_tiou']['median']} frac>=0.5 {blk['window_tiou']['frac_ge_05']}")
            for m in METRICS:
                a = blk[m]
                if a.get("n", 0) >= 3:
                    print(f"  {m:22s} n {a['n']:3d}  r {a['pearson_r']:6.3f}  ICC {a['icc21']:6.3f}  manual {a['mean_a']:9.3f}  auto {a['mean_b']:9.3f}  bias {a['bias_b_minus_a']:8.3f}")
    print("\nCASES (side view; walk:window):")
    for pat, c in out["cases"].items():
        print(f"  {pat} {c['lesion']} paretic {c['paretic']} turns_auto {c['turns_auto']}")
        for w, v in c["windows"].items():
            print(f"     {w:22s} steps {v['n_steps']} cad {v['cadence_events']} stepT {v['step_time_s']} stepL {v['step_len_mm']} L/R {v['step_len_left_mm']}/{v['step_len_right_mm']} dur {v['duration_s']}")
    print("\nwrote tables/gait_quick_check.json")


if __name__ == "__main__":
    main()
