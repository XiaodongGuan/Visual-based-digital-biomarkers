#!/usr/bin/env python
"""Extra analyses of 2026-12-01, task 3a: cadence and leg swing against the Tinetti gait score. EXPLORATORY; nothing
here feeds tables/numbers.tex or any existing table.

Windows: the same walk windows as Supplementary Table 5 (tab_gait.tex), read from tables/gait_quick_check.json
(scripts/checks/gait_quick_check.py): side view (chd) 'manual' and 'auto_bounds'; the high-angle view (adt) 'manual'
serves only as a cross-camera check of each swing measure.

Gait events (Zeni et al. 2008, Gait Posture 27:710, the coordinate method): along the progression axis of the walk
(the net horizontal pelvis displacement, as the step detector), foot contact = a local maximum of (ankle - pelvis),
foot off = a local minimum of (foot - pelvis). SMPL 'ankle' stands in for the heel and 'foot' (ball of the foot) for
the toe. Positions are low-pass filtered (2nd-order Butterworth, 6 Hz, zero lag) on the window plus 0.5 s each side,
extrema need a prominence of 5 % of the body height (the step detector's minimum step) and 0.4 s between events of one
kind; only events inside the window count. The vertical is the camera's IMU vertical (as everywhere in the paper).

Per swing (foot off -> next foot contact of the same foot, both in the window):
  swing time (s); peak swing-foot speed (horizontal speed of the foot joint, m/s); foot lift (maximum of the swing
  foot's height above the other (stance) foot's height, foot joints, cm; relative to the stance foot because the
  absolute height drifts with the monocular depth, see the sanity figure).
Per gait cycle (foot off -> next foot off of the same foot with one contact between, <= 2.5 s):
  swing fraction (% of the cycle).
Per participant: the mean of the two sides (each side: the mean over its swings in the two walks; for the peak speed
the median, since a one-frame pose jump gives a velocity spike, e.g. 84 m/s in one control); asymmetry =
|left - right| / mean of the two sides (swing time, swing fraction), needs both sides.

Statistics: controls (52) against patients (17): mean +- SD, Welch p, AUROC, age-adjusted ratio of geometric means
(make_tables._age_adjusted, manual windows); agreement of the automatic with the manual windows and of the high-angle
with the side camera (per walk, Pearson r and ICC(2,1)); Spearman rho with Fisher-z 95 % CI (make_tables._spearman_ci)
against the Tinetti gait score and its items, in the 17 patients and in all 69 (the controls have Tinetti items in
the annotation sheet); Benjamini-Hochberg q within each family (group tests; patient correlations; all-69
correlations).

Run on the Linux box (silvertraj, MPLBACKEND=Agg) after gait_quick_check.py:
  python scripts/checks/extra_gait_swing.py
Writes reports/extra_gait_swing_2026-12-01.json and reports/extra_2026-12-01/fig_extra_swing_{traces,check}.pdf.
"""
import json
import os
import sys

import numpy as np
from scipy import signal, stats

HERE = os.path.dirname(os.path.abspath(__file__))
MT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(MT, "scripts"))
import gait_quick_check as gq  # noqa: E402  (pose_file, calib_key, load_imu_up, foot_points, unit, project_out, icc21)
import make_tables as mt  # noqa: E402       (_clinical, _rosters, _compare, _age_adjusted, _spearman_ci, read_csv, num)
import tug_common as tc  # noqa: E402

DATE = "2026-12-01"
REP = os.path.join(MT, "reports")
OUTDIR = os.path.join(REP, f"extra_{DATE}")
os.makedirs(OUTDIR, exist_ok=True)
FPS = gq.FPS
KP = dict(pelvis=0, l_ankle=7, r_ankle=8, l_foot=10, r_foot=11, head=15)
LP_HZ, LP_ORDER = 6.0, 2
PAD = int(0.5 * FPS)
MIN_EVENT_GAP = int(round(0.4 * FPS))
PROM_RATIO = gq.MIN_STEP_RATIO_OF_HEIGHT
MAX_CYCLE_S = 2.5
SWING = [("swing_time_s", "Swing time, s", 2, 1.0), ("swing_frac_pct", "Swing, % of gait cycle", 1, 1.0),
         ("peak_swing_speed_m_s", "Peak swing-foot speed, m/s", 2, 1.0), ("foot_lift_cm", "Foot lift, cm", 1, 1.0),
         ("asym_swing_time", "Swing-time asymmetry", 2, 1.0), ("asym_swing_frac", "Swing-fraction asymmetry", 2, 1.0)]
SWING_KEYS = [m for m, *_ in SWING]
# Tinetti gait items of the sheet (make_tables.TINETTI_GAIT): initiation, step length (swing foot passes the stance
# foot, 0-2), foot clearance (0-2), step symmetry, step continuity, path, trunk, walking stance
TIN_ITEMS = [("tin_gait", "Tinetti gait total"), ("Tinetti_gait", "Initiation"), ("Tinetti_stepLH", "Step length"),
             ("Tinetti_footClear", "Foot clearance"), ("Tinetti_stepSym", "Step symmetry"),
             ("Tinetti_stepCont", "Step continuity")]


# ------------------------------------------------------------------ events and measures
def _lowpass(x):
    b, a = signal.butter(LP_ORDER, LP_HZ / (FPS / 2))
    x = np.asarray(x, float).copy()
    for j in range(x.shape[1]):
        c = x[:, j]
        bad = ~np.isfinite(c)
        if bad.any():
            assert (~bad).sum() >= 2
            c[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), c[~bad])
    return signal.filtfilt(b, a, x, axis=0)


def swing_walk(pose, a, b, up, with_trace=False):
    """Gait events and swing measures of one walk window [a, b] (frames, inclusive) of one recording."""
    up = gq.unit(up)
    lo, hi = max(0, a - PAD), min(len(pose) - 1, b + PAD)
    seg = np.asarray(pose[lo:hi + 1], float)
    P = {k: _lowpass(gq.foot_points(seg, KP[k], KP[k.replace("foot", "ankle")]) if "foot" in k else seg[:, KP[k]])
         for k in ("pelvis", "l_ankle", "r_ankle", "l_foot", "r_foot", "head")}
    i0, i1 = a - lo, b - lo
    ph = gq.project_out(P["pelvis"], up)
    disp = ph[i1] - ph[i0]
    prog = gq.unit(disp)
    height = float(np.median(((P["head"] - (P["l_foot"] + P["r_foot"]) / 2) @ up)[i0:i1 + 1]))
    prom = PROM_RATIO * height
    out = dict(prog_axis=prog.tolist(), height_mm=height, depth_share=float(prog[2] ** 2), n_frames=b - a + 1)
    sides, trace = {}, {}
    for s, o in (("L", "R"), ("R", "L")):
        fk, ak = f"{s.lower()}_foot", f"{s.lower()}_ankle"
        heel = (P[ak] - P["pelvis"]) @ prog
        toe = (P[fk] - P["pelvis"]) @ prog
        hs = signal.find_peaks(heel, prominence=prom, distance=MIN_EVENT_GAP)[0]
        to = signal.find_peaks(-toe, prominence=prom, distance=MIN_EVENT_GAP)[0]
        hs = hs[(hs >= i0) & (hs <= i1)]
        to = to[(to >= i0) & (to <= i1)]
        v = np.gradient(P[fk], axis=0) * FPS / 1000.0
        speed = np.linalg.norm(gq.project_out(v, up), axis=1)
        lift = (P[fk] - P[f"{o.lower()}_foot"]) @ up / 10.0
        swings, cycles = [], []
        for k, t in enumerate(to):
            nxt_to = to[k + 1] if k + 1 < len(to) else None
            h = hs[hs > t]
            if not len(h):
                continue
            h = int(h[0])
            if nxt_to is not None and h >= nxt_to:
                continue                                    # no contact before the next foot off: not a swing
            swings.append(dict(to=int(t + lo), hs=int(h + lo), swing_time_s=(h - t) / FPS,
                               peak_swing_speed_m_s=float(speed[t:h + 1].max()),
                               foot_lift_cm=float(lift[t:h + 1].max())))
            if nxt_to is not None and (nxt_to - t) / FPS <= MAX_CYCLE_S:
                cycles.append(dict(to=int(t + lo), hs=int(h + lo), to_next=int(nxt_to + lo), cycle_s=(nxt_to - t) / FPS,
                                   swing_frac_pct=100.0 * (h - t) / (nxt_to - t)))
        sides[s] = dict(n_to=int(len(to)), n_hs=int(len(hs)), swings=swings, cycles=cycles)
        if with_trace:
            trace[s] = dict(heel=heel, toe=toe, speed=speed, lift=lift, hs=hs, to=to)
    out["sides"] = sides
    if with_trace:
        out["trace"] = dict(lo=lo, i0=i0, i1=i1, **trace)
    return out


def _mean(x):
    x = [v for v in x if v is not None and np.isfinite(v)]
    return float(np.mean(x)) if x else None


def _median(x):
    x = [v for v in x if v is not None and np.isfinite(v)]
    return float(np.median(x)) if x else None


def participant_measures(walks):
    """walks: the swing_walk results of one participant (the two walks of one window type and view)."""
    per_side = {}
    for s in ("L", "R"):
        sw = [x for w in walks for x in w["sides"][s]["swings"]]
        cy = [x for w in walks for x in w["sides"][s]["cycles"]]
        per_side[s] = dict(swing_time_s=_mean([x["swing_time_s"] for x in sw]),
                           peak_swing_speed_m_s=_median([x["peak_swing_speed_m_s"] for x in sw]),
                           foot_lift_cm=_mean([x["foot_lift_cm"] for x in sw]),
                           swing_frac_pct=_mean([x["swing_frac_pct"] for x in cy]), n_swings=len(sw), n_cycles=len(cy))
    out = dict(sides=per_side)
    for m in ("swing_time_s", "swing_frac_pct", "peak_swing_speed_m_s", "foot_lift_cm"):
        out[m] = _mean([per_side[s][m] for s in ("L", "R")])
    for m, a in (("swing_time_s", "asym_swing_time"), ("swing_frac_pct", "asym_swing_frac")):
        l, r = per_side["L"][m], per_side["R"][m]
        out[a] = abs(l - r) / ((l + r) / 2) if (l is not None and r is not None) else None
    out["n_swings"] = sum(per_side[s]["n_swings"] for s in ("L", "R"))
    out["n_cycles"] = sum(per_side[s]["n_cycles"] for s in ("L", "R"))
    return out


def walk_value(w, m):
    """One walk's value of a measure (mean of the sides), for the per-walk agreement checks."""
    return participant_measures([w])[m]


# ------------------------------------------------------------------ statistics
def bh(p):
    p = np.asarray(p, float)
    o, m = np.argsort(p), len(p)
    q = np.empty(m)
    q[o] = np.minimum(1, np.minimum.accumulate((p[o] * m / np.arange(1, m + 1))[::-1])[::-1])
    return q


def adjusted(rows):
    """[(is_patient, age, speed, value)] -> OLS of log(value) on group, age and log(walking speed) with HC3 SEs:
    the ratio patients / controls at equal age and speed (does the measure add to slow walking?)."""
    rows = [r for r in rows if None not in r and r[3] > 0 and r[2] > 0]
    X = np.array([[1.0, float(g), a, np.log(v)] for g, a, v, _ in rows])
    y = np.log([r[3] for r in rows])
    XtX = np.linalg.inv(X.T @ X)
    b = XtX @ X.T @ y
    e = y - X @ b
    h = np.einsum("ij,jk,ik->i", X, XtX, X)
    se = np.sqrt(np.diag(XtX @ ((X.T * (e / (1 - h)) ** 2) @ X) @ XtX))
    df = len(y) - X.shape[1]
    q = stats.t.ppf(0.975, df)
    p = 2 * stats.t.sf(np.abs(b / se), df)
    return dict(n=len(rows), gmr=float(np.exp(b[1])), lo=float(np.exp(b[1] - q * se[1])),
                hi=float(np.exp(b[1] + q * se[1])), p=float(p[1]), speed_coef=float(b[3]), p_speed=float(p[3]))


def agree(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 5:
        return dict(n=int(len(x)))
    return dict(n=int(len(x)), r=float(stats.pearsonr(x, y)[0]), rho=float(stats.spearmanr(x, y)[0]),
                icc=gq.icc21(x, y), mean_a=float(x.mean()),
                mean_b=float(y.mean()))


def tinetti_scores(H, S):
    """key -> the Tinetti gait total and items: patients from the patient sheet (tug_common.PX_SHEET), controls from
    the control annotation sheet (make_tables.GT_HEALTHY)."""
    out = {}
    for pid, r in tc.patient_sheet().items():
        k = f"stroke_{pid}"
        out[k] = {c: int(r[c]) for c in mt.TINETTI_GAIT}
    for r in mt.read_csv(mt.GT_HEALTHY):
        k = f'{r["Date"].strip()}_{r["subject###"].strip()}'
        if k in H:
            out[k] = {c: int(mt.num(r[c])) for c in mt.TINETTI_GAIT}
    for k in out:
        out[k]["tin_gait"] = sum(out[k][c] for c in mt.TINETTI_GAIT)
    assert set(out) == set(H) | set(S)
    sc = mt._patient_scores()
    assert all(out[k]["tin_gait"] == sc[k]["tin_gait"] for k in S)
    return out


# ------------------------------------------------------------------ main
def main():
    clin = mt._clinical()
    H, S = mt._rosters(clin)
    H, S = sorted(H), sorted(S)
    G = json.load(open(os.path.join(MT, "tables", "gait_quick_check.json")))
    calib = json.load(open(gq.CALIB))
    up_of = gq.load_imu_up(calib)
    sel = {("chd", "manual"), ("chd", "auto_bounds"), ("adt", "manual")}
    win = [r for r in G["rows"] if (r["view"], r["window"]) in sel and r["key"] in set(H) | set(S)]
    pose_cache, walks = {}, {}
    for r in win:
        f = gq.pose_file(r["key"], r["view"])
        assert f is not None and os.path.relpath(f, gq.XG) == r["pose_file"], (r["key"], r["view"])
        if f not in pose_cache:
            pose_cache.clear()
            pose_cache[f] = np.load(f)
        res = swing_walk(pose_cache[f], r["start_f"], r["end_f"], up_of[gq.calib_key(f)])
        res.update(key=r["key"], view=r["view"], window=r["window"], walk=r["walk"], start_f=r["start_f"],
                   end_f=r["end_f"], cadence_events=r["cadence_events"], n_steps_detector=r["n_steps"])
        walks[r["key"], r["view"], r["window"], r["walk"]] = res
    # per participant
    part = {}
    for (k, v, w, _), res in walks.items():
        part.setdefault((v, w), {}).setdefault(k, []).append(res)
    P = {vw: {k: participant_measures(ws) for k, ws in d.items()} for vw, d in part.items()}
    # cadence of tab_gait (per participant: mean of the two walks)
    side_rows = [r for r in G["rows"] if r["view"] == "chd"]
    cad = {w: mt._gait_per_subject(side_rows, w, "cadence_events") for w in ("manual", "auto_bounds")}
    spd = mt._gait_per_subject(side_rows, "manual", "speed_steps_m_s")
    for w in ("manual", "auto_bounds"):
        for k, d in P["chd", w].items():
            d["cadence"] = cad[w].get(k)
            d["speed"] = spd.get(k) if w == "manual" else None
    # participant values left out (make_tables.EXCLUDED_VALUES, since 2026-12-02): a pose jump in the side-view walk of
    # session2 subject002 (a root depth jump over a few frames) gives an implausible peak swing speed with the
    # 2024-06-02 walk windows (the median of the right side's two swings is 203 m/s); the per-walk agreement keeps it
    for (v, w), d in P.items():
        for k, rec in d.items():
            for m in SWING_KEYS:
                if v == "chd" and (k, m) in mt.EXCLUDED_VALUES:
                    rec[m] = None

    out = dict(note=__doc__.strip(), params=dict(lowpass_hz=LP_HZ, order=LP_ORDER, pad_frames=PAD,
                                                 min_event_gap_frames=MIN_EVENT_GAP, prominence_ratio=PROM_RATIO,
                                                 max_cycle_s=MAX_CYCLE_S, fps=FPS),
               coverage={}, plausibility={}, groups={}, agreement={}, corr_patients={}, corr_all={},
               participants={f"{v}:{w}": d for (v, w), d in P.items()})
    # coverage
    for (v, w), d in P.items():
        out["coverage"][f"{v}:{w}"] = {g: dict(n=sum(k in d for k in ks),
                                               swing=sum(d.get(k, {}).get("swing_time_s") is not None for k in ks),
                                               cycle=sum(d.get(k, {}).get("swing_frac_pct") is not None for k in ks),
                                               both_sides=sum(d.get(k, {}).get("asym_swing_time") is not None for k in ks))
                                       for g, ks in (("H", H), ("S", S))}
    # plausibility: the controls' swing fraction against the healthy-adult range (about 38-40 % of the cycle)
    man = P["chd", "manual"]
    for g, ks in (("H", H), ("S", S)):
        fr = [x["swing_frac_pct"] for w_ in walks.values() if w_["view"] == "chd" and w_["window"] == "manual"
              and w_["key"] in ks for s in ("L", "R") for x in w_["sides"][s]["cycles"]]
        st_ = [x["swing_time_s"] for w_ in walks.values() if w_["view"] == "chd" and w_["window"] == "manual"
               and w_["key"] in ks for s in ("L", "R") for x in w_["sides"][s]["swings"]]
        cy = [x["cycle_s"] for w_ in walks.values() if w_["view"] == "chd" and w_["window"] == "manual"
              and w_["key"] in ks for s in ("L", "R") for x in w_["sides"][s]["cycles"]]
        out["plausibility"][g] = dict(n_cycles=len(fr), swing_frac_median=float(np.median(fr)),
                                      swing_frac_iqr=[float(np.percentile(fr, 25)), float(np.percentile(fr, 75))],
                                      n_swings=len(st_), swing_time_median=float(np.median(st_)),
                                      cycle_median=float(np.median(cy)))
    # group comparisons (and BH within the family of the group tests of the swing measures, both windows)
    gkeys = []
    for w in ("manual", "auto_bounds"):
        d = P["chd", w]
        for m in SWING_KEYS + ["cadence"]:
            c = mt._compare([d[k][m] for k in H if k in d and d[k][m] is not None],
                            [d[k][m] for k in S if k in d and d[k][m] is not None])
            if w == "manual" and m != "cadence":
                a = mt._age_adjusted([(k in S, clin[k]["age"], d[k][m]) for k in H + S
                                      if k in d and d[k][m] is not None])
                c.update(adj_gmr=a["gmr"], adj_gmr_lo=a["gmr_lo"], adj_gmr_hi=a["gmr_hi"], adj_p=a["p"])
            if w == "manual" and m in ("swing_time_s", "peak_swing_speed_m_s", "foot_lift_cm"):
                c["speed_adjusted"] = adjusted([(k in S, clin[k]["age"], spd.get(k), d[k][m]) for k in H + S
                                                if k in d and d[k][m] is not None])
            out["groups"][f"{w}:{m}"] = c
            if m != "cadence":
                gkeys.append(f"{w}:{m}")
    for k, q in zip(gkeys, bh([out["groups"][k]["p"] for k in gkeys])):
        out["groups"][k]["q"] = float(q)
    # agreement per walk: automatic against manual windows (side view), high-angle against side camera (manual)
    for m in SWING_KEYS[:4]:
        pa, pv = [], []
        for (k, v, w, wk), res in walks.items():
            if v == "chd" and w == "manual":
                au = walks.get((k, "chd", "auto_bounds", wk))
                ad = walks.get((k, "adt", "manual", wk))
                if au is not None:
                    pa.append((walk_value(res, m), walk_value(au, m)))
                if ad is not None:
                    pv.append((walk_value(res, m), walk_value(ad, m)))
        f = lambda xs: [np.nan if v is None else v for v in xs]  # noqa: E731
        out["agreement"][f"auto_vs_manual:{m}"] = agree(f([a for a, _ in pa]), f([b for _, b in pa]))
        out["agreement"][f"adt_vs_chd:{m}"] = agree(f([a for a, _ in pv]), f([b for _, b in pv]))
    for m in SWING_KEYS:              # per participant, all measures incl. asymmetry
        dc, da = P["chd", "manual"], P["adt", "manual"]
        ks = [k for k in dc if k in da]
        out["agreement"][f"adt_vs_chd_participant:{m}"] = agree([np.nan if dc[k][m] is None else dc[k][m] for k in ks],
                                                                [np.nan if da[k][m] is None else da[k][m] for k in ks])
    # within-group Spearman of each swing measure with the walking speed (manual windows)
    out["vs_speed"] = {}
    for m in SWING_KEYS:
        for g, ks in (("H", H), ("S", S)):
            ks = [k for k in ks if man[k][m] is not None and spd.get(k) is not None]
            out["vs_speed"][f"{m}:{g}"] = mt._spearman_ci([man[k][m] for k in ks], [spd[k] for k in ks])
    # Spearman against the Tinetti gait score and items (manual windows)
    tin = tinetti_scores(H, S)
    for pop, ks0, store in (("patients", S, out["corr_patients"]), ("all", H + S, out["corr_all"])):
        for m in ["cadence"] + SWING_KEYS:
            for c, _ in TIN_ITEMS:
                ks = [k for k in ks0 if k in man and man[k][m] is not None]
                x, y = [man[k][m] for k in ks], [tin[k][c] for k in ks]
                if len(set(y)) < 2:
                    store[f"{m}:{c}"] = dict(n=len(ks), constant=True)
                    continue
                store[f"{m}:{c}"] = mt._spearman_ci(x, y)
        ck = [k for k, v in store.items() if "rho" in v]
        for k, q in zip(ck, bh([store[k]["p"] for k in ck])):
            store[k]["q"] = float(q)
    # foot lift in the patients who score full marks on the Tinetti foot-clearance item, against the controls
    ctl = np.array([man[k]["foot_lift_cm"] for k in H])
    full = sorted(k for k in S if tin[k]["Tinetti_footClear"] == 2)
    old = [k for k in H if clin[k]["age"] >= 60]
    out["foot_lift_full_clearance"] = dict(
        n_full=len(full), ctrl_min=float(ctl.min()), ctrl_p2_5=float(np.percentile(ctl, 2.5)),
        n_below_ctrl_min=int(sum(man[k]["foot_lift_cm"] < ctl.min() for k in full)),
        patients=[dict(patient=int(k[-3:]), foot_lift_cm=man[k]["foot_lift_cm"], tug=clin[k]["tug"],
                       speed=spd.get(k)) for k in full],
        ctrl_age60_n=len(old), ctrl_age60_min=float(min(man[k]["foot_lift_cm"] for k in old)),
        ctrl_age60_max=float(max(man[k]["foot_lift_cm"] for k in old)))
    out["tinetti_controls"] = {c: np.bincount([tin[k][c] for k in H]).tolist() for c, _ in TIN_ITEMS}
    out["tinetti_patients"] = {c: np.bincount([tin[k][c] for k in S]).tolist() for c, _ in TIN_ITEMS}
    json.dump(mt._jsonable(out), open(os.path.join(REP, f"extra_gait_swing_{DATE}.json"), "w"), indent=1)
    figures(walks, P, H, S, up_of)
    summary(out)


# ------------------------------------------------------------------ figures and print
def figures(walks, P, H, S, up_of):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    ex = [("session1_subject002", "Control (session1 s002)"), ("stroke_patient010", "Patient 10"),
          ("stroke_patient004", "Patient 4")]
    fig, axs = plt.subplots(3, len(ex), figsize=(10, 6.2), sharex="col")
    col = {"L": "#1f77b4", "R": "#d62728"}
    for j, (k, title) in enumerate(ex):
        f = gq.pose_file(k, "chd")
        pose = np.load(f)
        w = walks[k, "chd", "manual", "walkTUG"]
        res = swing_walk(pose, w["start_f"], w["end_f"], up_of[gq.calib_key(f)], with_trace=True)
        tr = res["trace"]
        n = len(tr["L"]["heel"])
        t = (np.arange(n) - tr["i0"]) / FPS
        for s in ("L", "R"):
            d = tr[s]
            axs[0, j].plot(t, d["heel"] / 1000, color=col[s], lw=1, label=f"{s} ankle")
            axs[0, j].plot(t, d["toe"] / 1000, color=col[s], lw=1, ls="--", label=f"{s} foot")
            axs[0, j].plot(t[d["hs"]], d["heel"][d["hs"]] / 1000, "v", color=col[s], ms=4)
            axs[0, j].plot(t[d["to"]], d["toe"][d["to"]] / 1000, "^", color=col[s], ms=4)
            axs[1, j].plot(t, d["speed"], color=col[s], lw=1)
            axs[2, j].plot(t, d["lift"], color=col[s], lw=1)
            for x in res["sides"][s]["swings"]:
                a_, b_ = (x["to"] - tr["lo"] - tr["i0"]) / FPS, (x["hs"] - tr["lo"] - tr["i0"]) / FPS
                for i in range(3):
                    axs[i, j].axvspan(a_, b_, color=col[s], alpha=0.10, lw=0)
        for i in range(3):
            axs[i, j].axvline(0, color="0.4", lw=0.7, ls=":")
            axs[i, j].axvline(tr["i1"] / FPS - tr["i0"] / FPS, color="0.4", lw=0.7, ls=":")
        axs[0, j].set_title(f"{title}, walk out", fontsize=9)
        axs[2, j].set_xlabel("time from the walk start (s)")
    axs[0, 0].set_ylabel("ankle / foot minus pelvis\nalong the walk (m)")
    axs[1, 0].set_ylabel("foot speed,\nhorizontal (m/s)")
    axs[2, 0].set_ylabel("foot height above\nthe other foot (cm)")
    axs[0, 0].legend(fontsize=6, ncol=2, frameon=False)
    fig.suptitle("Foot contact (v, ankle maximum) and foot off (^, foot minimum); shaded: swing. Dotted: manual walk "
                 "window.", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, "fig_extra_swing_traces.pdf"))
    fig.savefig(os.path.join(OUTDIR, "fig_extra_swing_traces.png"), dpi=150)
    plt.close(fig)
    # group distributions (manual windows) with the healthy-adult swing-fraction band
    man = P["chd", "manual"]
    fig, axs = plt.subplots(1, 4, figsize=(10, 2.8))
    rng = np.random.default_rng(0)
    for ax, (m, name, *_) in zip(axs, SWING[:4]):
        for i, (ks, c) in enumerate(((H, "0.45"), (S, "#d62728"))):
            v = [man[k][m] for k in ks if k in man and man[k][m] is not None]
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=10, color=c, alpha=0.8)
            ax.plot([i - 0.25, i + 0.25], [np.median(v)] * 2, color="k", lw=1.2)
        if m == "swing_frac_pct":
            ax.axhspan(38, 40, color="#2ca02c", alpha=0.2, lw=0)
        ax.set_xticks([0, 1], [f"Controls", f"Patients"])
        ax.set_title(name, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, "fig_extra_swing_groups.pdf"))
    fig.savefig(os.path.join(OUTDIR, "fig_extra_swing_groups.png"), dpi=150)
    plt.close(fig)


def summary(o):
    print("coverage", json.dumps(o["coverage"]))
    print("plausibility", json.dumps(o["plausibility"], indent=None))
    for k, c in o["groups"].items():
        if "mean_h" in c:
            print(f"  {k:34s} H {c['mean_h']:.3f}+-{c['sd_h']:.3f} ({c['n_h']}) S {c['mean_s']:.3f}+-{c['sd_s']:.3f} "
                  f"({c['n_s']}) p {c['p']:.4f} q {c.get('q', float('nan')):.4f} AUROC {c['auroc']:.2f} "
                  f"adjGMR {c.get('adj_gmr', float('nan')):.2f} adjp {c.get('adj_p', float('nan')):.4f}"
                  + (f" | speed-adj GMR {c['speed_adjusted']['gmr']:.2f} [{c['speed_adjusted']['lo']:.2f}, "
                     f"{c['speed_adjusted']['hi']:.2f}] p {c['speed_adjusted']['p']:.4f}" if "speed_adjusted" in c else ""))
    for k, c in o["vs_speed"].items():
        print(f"  vs speed {k:30s} rho {c['rho']:+.2f} p {c['p']:.4f} n {c['n']}")
    for k, a in o["agreement"].items():
        print(f"  {k:44s} " + " ".join(f"{x} {v:.3f}" if isinstance(v, float) else f"{x} {v}" for x, v in a.items()))
    for nm in ("corr_patients", "corr_all"):
        print(nm)
        for k, c in o[nm].items():
            if "rho" in c:
                print(f"  {k:40s} rho {c['rho']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}] p {c['p']:.4f} q {c['q']:.3f} n {c['n']}")
            else:
                print(f"  {k:40s} constant")


if __name__ == "__main__":
    main()
