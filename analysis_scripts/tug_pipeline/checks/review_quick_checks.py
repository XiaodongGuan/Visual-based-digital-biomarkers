#!/usr/bin/env python
"""Quick feasibility checks behind adjustment_tips.tex (2026-09-29).

These are NOT manuscript numbers. They answer one question each: "if we ran the analysis a reviewer is likely to ask
for, on the data we already hold, is it feasible and what would it roughly show?". Everything is read from the
side-view IMU pickle (the manuscript's setting), the high-angle IMU pickle (cross-view check only), the two annotation
csvs and the side-view pose files. Paths are relative to the XG_hotasTUG root, so the script runs on either machine.
Writes manuscript_tex/tables/review_quick_checks.json and prints a summary.
"""
import csv
import glob
import json
import os
import pickle

import numpy as np
from scipy import stats
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))
import tug_common as tc  # noqa: E402  (GT_CSV_HEALTHY)

HERE = os.path.dirname(os.path.abspath(__file__))
MT = os.path.abspath(os.path.join(HERE, "..", ".."))
XG = os.path.abspath(os.path.join(MT, ".."))
TA = os.path.join(XG, "transition_align_work")
DATA = os.path.join(XG, "data")
POSE = os.path.join(DATA, "metrabs_pose_data", "pose_data_study_smpl24")
FPS = 30.0
BAD = {("session1_subject017", "stand2sitTUG"), ("session2_subject036", "sit2standTUG")}
TUG_T = ["sit2standTUG", "walkTUG", "turn01TUG", "walk02TUG", "turn02TUG", "stand2sitTUG"]
RNG = np.random.default_rng(20260929)
OUT = {}


def fnum(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def load_pkl(name):
    d = pickle.load(open(os.path.join(TA, name), "rb"))
    coh = d["cohort_of"]
    ev = {src: {lab: {k: e for k, e in subs.items() if (k, e.get("gt_name", e.get("matched_gt"))) not in BAD}
                for lab, subs in groups.items()} for src, groups in d["events"].items()}
    return coh, ev


def clinical():
    out = {}
    for path, cohort in ((tc.GT_CSV_HEALTHY, "healthy"),
                         (os.path.join(DATA, "annotations_patients.csv"), "stroke")):
        for r in csv.DictReader(open(path, encoding="utf-8-sig")):
            key = f'{r["Date"].strip()}_{r["subject###"].strip()}' if cohort == "healthy" else f'stroke_{r["subject###"].strip()}'
            d = dict(cohort=cohort, session=r["Date"].strip(), age=fnum(r.get("Age")), tug=fnum(r.get("TUG (s)")))
            if not d["age"] or d["age"] <= 0:
                d["age"] = np.nan
            for c in r:
                if c.startswith("Tinetti"):
                    d[c] = fnum(r[c])
            for p in TUG_T:
                d[p] = (fnum(r.get(p + "_start")), fnum(r.get(p + "_stop")))
            out[key] = d
    return out


def cliffs(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(((a[:, None] > b[None, :]).sum() - (a[:, None] < b[None, :]).sum()) / (len(a) * len(b)))


def auroc(pos, neg):
    u = stats.mannwhitneyu(pos, neg, alternative="two-sided").statistic
    return float(u / (len(pos) * len(neg)))


def mwu(a, b):
    if len(a) < 3 or len(b) < 3:
        return None
    return float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)


def bh(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(p)
    out[order] = np.minimum(ranked, 1.0)
    return out


def icc21(X):
    """ICC(2,1): two-way random effects, absolute agreement, single measure. X = (n subjects, k measurements)."""
    X = np.asarray(X, float)
    n, k = X.shape
    grand = X.mean()
    rm, cm = X.mean(1), X.mean(0)
    msr = k * ((rm - grand) ** 2).sum() / (n - 1)
    msc = n * ((cm - grand) ** 2).sum() / (k - 1)
    sse = ((X - rm[:, None] - cm[None, :] + grand) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n))


def boot_delta(a, b, n=2000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ds = [cliffs(RNG.choice(a, len(a)), RNG.choice(b, len(b))) for _ in range(n)]
    return [float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))]


def val(e, key):
    v = e["scalars"].get(key)
    if v is None or not np.isfinite(v):
        return np.nan
    return abs(v) if key == "peak_pelvis_v_up" else float(v)


def table(ev, label, key):
    return {k: val(e, key) for k, e in ev["gt"][label].items() if np.isfinite(val(e, key))}


def r3(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 3)


coh, ev = load_pkl("transitions_extracted_chd_imu.pkl")
coh_a, ev_a = load_pkl("transitions_extracted_imu.pkl")
clin = clinical()
H = [k for k, v in coh.items() if v == "healthy"]
S = [k for k, v in coh.items() if v == "stroke"]
BIO = [("sit2stand#2", "duration_s", "rise duration (s)"), ("sit2stand#2", "peak_pelvis_v_up", "rise peak velocity (m/s)"),
       ("sit2stand#2", "min_hip", "rise min hip (deg)"), ("sit2stand#2", "min_knee", "rise min knee (deg)"),
       ("sit2stand#2", "max_leanAP", "rise max forward lean (deg)"),
       ("stand2sit#3", "duration_s", "sit-down duration (s)"), ("stand2sit#3", "peak_pelvis_v_up", "sit-down peak velocity (m/s)"),
       ("stand2sit#3", "min_hip", "sit-down min hip (deg)"), ("stand2sit#3", "min_knee", "sit-down min knee (deg)"),
       ("stand2sit#3", "max_leanAP", "sit-down max forward lean (deg)"),
       ("turn#2", "duration_s", "far turn duration (s)"), ("turn#2", "max_abs_shoulder_headvel", "far turn peak heading velocity (deg/s)"),
       ("turn#2", "total_shoulder_rot", "far turn rotation (deg)"), ("turn#2", "max_leanAP", "far turn max forward lean (deg)"),
       ("turn#3", "duration_s", "near turn duration (s)"), ("turn#3", "max_abs_shoulder_headvel", "near turn peak heading velocity (deg/s)"),
       ("turn#3", "total_shoulder_rot", "near turn rotation (deg)"), ("turn#3", "max_leanAP", "near turn max forward lean (deg)")]
KEYB = [b for b in BIO if b[2] in ("rise duration (s)", "rise peak velocity (m/s)", "sit-down duration (s)",
                                   "sit-down peak velocity (m/s)", "sit-down max forward lean (deg)",
                                   "far turn duration (s)", "far turn peak heading velocity (deg/s)", "near turn duration (s)")]

# ------------------------------------------------------------------ A. age
ages_h = {k: clin[k]["age"] for k in H if np.isfinite(clin[k]["age"])}
ages_s = {k: clin[k]["age"] for k in S if np.isfinite(clin[k]["age"])}
A = dict(n_controls_with_age=len(ages_h), n_patients_with_age=len(ages_s),
         controls_age_ge_60=int(sum(a >= 60 for a in ages_h.values())), controls_age_ge_50=int(sum(a >= 50 for a in ages_h.values())),
         age_controls_median=float(np.median(list(ages_h.values()))), age_patients_median=float(np.median(list(ages_s.values()))),
         rows=[])
old = [k for k, a in ages_h.items() if a >= 60]
for lab, key, name in KEYB:
    t = table(ev, lab, key)
    xa = [(ages_h[k], t[k]) for k in ages_h if k in t]
    rho, p = stats.spearmanr([a for a, _ in xa], [b for _, b in xa])
    ho = [t[k] for k in old if k in t]
    hy = [t[k] for k, a in ages_h.items() if a < 40 and k in t]
    st = [t[k] for k in S if k in t]
    hall = [t[k] for k in H if k in t]
    A["rows"].append(dict(biomarker=name, rho_age_controls=r3(rho), p_age_controls=r3(p), n=len(xa),
                          older_controls_mean=r3(np.mean(ho)), n_older=len(ho), young_controls_mean=r3(np.mean(hy)), n_young=len(hy),
                          all_controls_mean=r3(np.mean(hall)), patients_mean=r3(np.mean(st)), n_patients=len(st),
                          p_all_controls_vs_patients=r3(mwu(hall, st)), p_older_controls_vs_patients=r3(mwu(ho, st)),
                          delta_older_controls_vs_patients=r3(cliffs(st, ho))))
OUT["A_age"] = A

# ------------------------------------------------------------------ B. TUG time and phase decomposition
B = {}
for cohort, keys in (("healthy", H), ("stroke", S)):
    rows = []
    for k in keys:
        c = clin[k]
        a, b = c["sit2standTUG"][0], c["stand2sitTUG"][1]
        durs = [(c[p][1] - c[p][0] + 1) / FPS for p in TUG_T]
        if not (np.isfinite(a) and np.isfinite(b) and b > a and np.isfinite(c["tug"]) and all(np.isfinite(d) and d > 0.1 for d in durs)):
            continue
        rows.append((c["tug"], (b - a + 1) / FPS, durs))
    T = np.array([r[0] for r in rows]); D = np.array([r[1] for r in rows]); P = np.array([r[2] for r in rows])
    B[cohort] = dict(n=len(rows), pearson_r=r3(stats.pearsonr(T, D)[0]), spearman_rho=r3(stats.spearmanr(T, D)[0]),
                     stopwatch_minus_annotated_mean=r3(np.mean(T - D)), stopwatch_minus_annotated_sd=r3(np.std(T - D, ddof=1)),
                     stopwatch_median=r3(np.median(T)), annotated_window_median=r3(np.median(D)),
                     phase_median_s={p: r3(np.median(P[:, i])) for i, p in enumerate(TUG_T)},
                     phase_share_of_window={p: r3(np.median(P[:, i] / P.sum(1))) for i, p in enumerate(TUG_T)})
ph, ps = B["healthy"]["phase_median_s"], B["stroke"]["phase_median_s"]
B["extra_seconds_in_patients_by_phase"] = {p: r3(ps[p] - ph[p]) for p in TUG_T}
OUT["B_tug_time"] = B

# ------------------------------------------------------------------ C. clinical anchors
C = dict(rows=[])
for lab, key, name in KEYB:
    t = table(ev, lab, key)
    row = dict(biomarker=name)
    for tag, keys in (("stroke", S), ("all", H + S)):
        for target in ("tug", "Tinetti_total"):
            xy = [(t[k], clin[k][target]) for k in keys if k in t and np.isfinite(clin[k][target])]
            rho, p = stats.spearmanr([a for a, _ in xy], [b for _, b in xy])
            row[f"rho_{target}_{tag}"] = r3(rho); row[f"p_{target}_{tag}"] = r3(p); row[f"n_{tag}"] = len(xy)
    C["rows"].append(row)
items = [("sit2stand#2", "peak_pelvis_v_up", "Tinetti_riseChair"), ("sit2stand#2", "duration_s", "Tinetti_riseChair"),
         ("stand2sit#3", "duration_s", "Tinetti_sitDown"), ("stand2sit#3", "peak_pelvis_v_up", "Tinetti_sitDown"),
         ("turn#2", "duration_s", "Tinetti_turn"), ("turn#2", "max_abs_shoulder_headvel", "Tinetti_turn")]
C["items_stroke"] = []
for lab, key, item in items:
    t = table(ev, lab, key)
    xy = [(t[k], clin[k][item]) for k in S if k in t and np.isfinite(clin[k][item])]
    rho, p = stats.spearmanr([a for a, _ in xy], [b for _, b in xy])
    C["items_stroke"].append(dict(biomarker=f"{lab} {key}", item=item, rho=r3(rho), p=r3(p), n=len(xy)))
OUT["C_clinical_anchors"] = C

# ------------------------------------------------------------------ D. cross-view agreement (side view vs high-angle, IMU vertical)
D = dict(rows=[])
single = {"stroke_patient001", "stroke_patient002", "stroke_patient003"}
for lab, key, name in BIO:
    if key == "duration_s":
        continue                      # identical by construction (same annotation)
    a = {k: val(e, key) for k, e in ev["gt"][lab].items()}
    b = {k: val(e, key) for k, e in ev_a["gt"][lab].items()}
    ks = [k for k in a if k in b and k not in single and np.isfinite(a[k]) and np.isfinite(b[k])]
    x, y = np.array([a[k] for k in ks]), np.array([b[k] for k in ks])
    D["rows"].append(dict(biomarker=name, n=len(ks), pearson_r=r3(stats.pearsonr(x, y)[0]), icc21=r3(icc21(np.c_[x, y])),
                          bias_side_minus_high=r3(np.mean(x - y)), sd_diff=r3(np.std(x - y, ddof=1)),
                          loa_low=r3(np.mean(x - y) - 1.96 * np.std(x - y, ddof=1)), loa_high=r3(np.mean(x - y) + 1.96 * np.std(x - y, ddof=1))))
OUT["D_cross_view"] = D

# ------------------------------------------------------------------ E. within-session repeatability (side view)
E = dict(rows=[])
for cls, labs, name in (("rise", ["sit2stand#1", "sit2stand#2"], "first rise of the assessment vs TUG rise"),
                        ("sit-down", ["stand2sit#1", "stand2sit#2", "stand2sit#3"], "three sit-downs of the assessment")):
    for key in ("duration_s", "peak_pelvis_v_up", "min_hip", "min_knee", "max_leanAP"):
        tabs = [{k: val(e, key) for k, e in ev["gt"][l].items()} for l in labs]
        ks = [k for k in tabs[0] if all(k in t and np.isfinite(t[k]) for t in tabs)]
        X = np.array([[t[k] for t in tabs] for k in ks])
        E["rows"].append(dict(movement=cls, repetitions=name, scalar=key, n=len(ks), icc21=r3(icc21(X)),
                              means=[r3(m) for m in X.mean(0)],
                              within_subject_sd=r3(np.sqrt(np.mean(np.var(X, axis=1, ddof=1))))))
OUT["E_repeatability"] = E

# ------------------------------------------------------------------ F. session effect inside the controls
F = dict(rows=[])
s1 = [k for k in H if clin[k]["session"] == "session1"]
s2 = [k for k in H if clin[k]["session"] == "session2"]
F["age_median_by_session"] = [r3(np.nanmedian([clin[k]["age"] for k in s1])), r3(np.nanmedian([clin[k]["age"] for k in s2]))]
for lab, key, name in BIO:
    t = table(ev, lab, key)
    a, b = [t[k] for k in s1 if k in t], [t[k] for k in s2 if k in t]
    F["rows"].append(dict(biomarker=name, n1=len(a), n2=len(b), mean_0328=r3(np.mean(a)), mean_0522=r3(np.mean(b)),
                          p=r3(mwu(a, b)), delta=r3(cliffs(b, a))))
OUT["F_session_effect"] = F

# ------------------------------------------------------------------ G. end to end: biomarkers from automatic (NTU) windows
def kin_duration(v, anchor, sign, frac=0.2):
    v = sign * np.asarray(v, float)
    if not (0 <= anchor < len(v)) or not np.isfinite(v[anchor]) or v[anchor] <= 0:
        return np.nan, True
    thr = frac * v[anchor]
    i = j = anchor
    while i - 1 >= 0 and np.isfinite(v[i - 1]) and v[i - 1] >= thr:
        i -= 1
    while j + 1 < len(v) and np.isfinite(v[j + 1]) and v[j + 1] >= thr:
        j += 1
    return (j - i + 1) / FPS, (i == 0 or j == len(v) - 1)


G = dict(rows=[], kinematic_duration=[])
for gt_name, lab, sign, nm in (("sit2standTUG", "sit2stand#2", 1.0, "rise"), ("stand2sitTUG", "stand2sit#3", -1.0, "sit-down")):
    best = {}
    for l, subs in ev["ntu"].items():
        for k, e in subs.items():
            if e.get("matched_gt") == gt_name and (k not in best or e["iou"] > best[k]["iou"]):
                best[k] = e
    for key in ("peak_pelvis_v_up", "min_hip", "min_knee", "max_leanAP"):
        h = [val(best[k], key) for k in H if k in best and np.isfinite(val(best[k], key))]
        s = [val(best[k], key) for k in S if k in best and np.isfinite(val(best[k], key))]
        tm = table(ev, lab, key)
        hm, sm = [tm[k] for k in H if k in tm], [tm[k] for k in S if k in tm]
        G["rows"].append(dict(movement=nm, scalar=key, n_h_auto=len(h), n_s_auto=len(s), auto_h=r3(np.mean(h)), auto_s=r3(np.mean(s)),
                              p_auto=r3(mwu(h, s)), delta_auto=r3(cliffs(s, h)), manual_h=r3(np.mean(hm)), manual_s=r3(np.mean(sm)),
                              p_manual=r3(mwu(hm, sm)), delta_manual=r3(cliffs(sm, hm))))
    # duration defined from the velocity itself (20 % of the peak either side of the anchor)
    man = ev["gt"][lab]
    rows = []
    for k, e in best.items():
        if k not in man:
            continue
        da, clip_a = kin_duration(e["signals"]["pelvis_v_up"], int(e["anchors"]["pelvis_v_up_peak"]), sign)
        dm, clip_m = kin_duration(man[k]["signals"]["pelvis_v_up"], int(man[k]["anchors"]["pelvis_v_up_peak"]), sign)
        rows.append((k, da, dm, man[k]["scalars"]["duration_s"], e["scalars"]["duration_s"], clip_a, clip_m))
    ok = [r for r in rows if np.isfinite(r[1]) and np.isfinite(r[2])]
    da, dm, ann, win = (np.array([r[i] for r in ok]) for i in (1, 2, 3, 4))
    hk = [r[1] for r in ok if coh[r[0]] == "healthy"]; sk = [r[1] for r in ok if coh[r[0]] == "stroke"]
    G["kinematic_duration"].append(dict(movement=nm, n=len(ok), r_auto_vs_manual_window=r3(stats.pearsonr(da, dm)[0]),
                                        bias_auto_minus_manual_window=r3(np.mean(da - dm)),
                                        r_auto_kinematic_vs_annotated_duration=r3(stats.pearsonr(da, ann)[0]),
                                        r_window_length_vs_annotated_duration=r3(stats.pearsonr(win, ann)[0]),
                                        clipped_auto=int(sum(r[5] for r in ok)), clipped_manual=int(sum(r[6] for r in ok)),
                                        auto_h=r3(np.mean(hk)), auto_s=r3(np.mean(sk)), p_group_auto=r3(mwu(hk, sk)),
                                        delta_group_auto=r3(cliffs(sk, hk)), n_h=len(hk), n_s=len(sk)))
OUT["G_automatic_windows"] = G

# ------------------------------------------------------------------ H / I. multiplicity and confidence intervals
rows, ps = [], []
for lab, key, name in BIO:
    t = table(ev, lab, key)
    h, s = [t[k] for k in H if k in t], [t[k] for k in S if k in t]
    p = mwu(h, s)
    rows.append(dict(biomarker=name, n_h=len(h), n_s=len(s), p=p, delta=r3(cliffs(s, h)), delta_ci95=[r3(x) for x in boot_delta(s, h)]))
    ps.append(p)
adj = bh(ps)
for r, q in zip(rows, adj):
    r["p"] = float(f"{r['p']:.4g}"); r["q_bh"] = float(f"{q:.4g}")
OUT["H_multiplicity"] = dict(n_tests=len(rows), n_p_below_05=int(sum(p < 0.05 for p in ps)), n_q_below_05=int(sum(q < 0.05 for q in adj)), rows=rows)

# ------------------------------------------------------------------ J. what a single number already achieves (classifier baselines)
J = dict(majority_class_accuracy_56_vs_14=r3(56 / 70), majority_class_accuracy_56_vs_17=r3(56 / 73), rows=[])
tug_h, tug_s = [clin[k]["tug"] for k in H if np.isfinite(clin[k]["tug"])], [clin[k]["tug"] for k in S if np.isfinite(clin[k]["tug"])]
J["rows"].append(dict(variable="stopwatch TUG time", auroc=r3(auroc(tug_s, tug_h)), n_h=len(tug_h), n_s=len(tug_s)))
J["rows"].append(dict(variable="age (those who disclosed it)", auroc=r3(auroc(list(ages_s.values()), list(ages_h.values()))), n_h=len(ages_h), n_s=len(ages_s)))
for lab, key, name in KEYB:
    t = table(ev, lab, key)
    h, s = [t[k] for k in H if k in t], [t[k] for k in S if k in t]
    a = auroc(s, h)
    J["rows"].append(dict(variable=name, auroc=r3(max(a, 1 - a)), n_h=len(h), n_s=len(s)))
OUT["J_single_variable_baselines"] = J

# ------------------------------------------------------------------ K. metric scale of the monocular pose: walked distance
def pose_file(key):
    if key.startswith("stroke_"):
        sub = key[len("stroke_"):]
        c = glob.glob(os.path.join(POSE, "session3_study", f"{sub}_chd_*pose3d_mtx.npy")) or \
            glob.glob(os.path.join(POSE, "session3_study", f"{sub}_single*_pose3d_mtx.npy"))
    else:
        sess, sub = key[:9], key[10:]
        c = glob.glob(os.path.join(POSE, f"{sess}_study", f"{sub}_chd0*_pose3d_mtx.npy"))
    return c[0] if c else None


K = {}
for cohort, keys in (("healthy", H), ("stroke", S)):
    out_d, back_d, hts = [], [], []
    for k in keys:
        f = pose_file(k)
        c = clin[k]
        if f is None or not all(np.isfinite(v) for p in ("walkTUG", "walk02TUG") for v in c[p]):
            continue
        pose = np.load(f).astype(float)
        pel = pose[:, 0, :]
        for p, acc in (("walkTUG", out_d), ("walk02TUG", back_d)):
            a, b = int(c[p][0]), min(int(c[p][1]), len(pel) - 1)
            if b - a < 10:
                continue
            seg = pel[a:b + 1]
            seg = seg[np.isfinite(seg).all(1)]
            if len(seg) > 10:
                acc.append(float(np.linalg.norm(np.nanmedian(seg[-5:], 0) - np.nanmedian(seg[:5], 0)) / 1000.0))
    K[cohort] = dict(n_out=len(out_d), walk_out_net_displacement_m_median=r3(np.median(out_d)), walk_out_iqr=[r3(np.percentile(out_d, 25)), r3(np.percentile(out_d, 75))],
                     walk_out_cv=r3(np.std(out_d, ddof=1) / np.mean(out_d)), n_back=len(back_d),
                     walk_back_net_displacement_m_median=r3(np.median(back_d)), walk_back_cv=r3(np.std(back_d, ddof=1) / np.mean(back_d)))
OUT["K_walk_distance_scale"] = K

json.dump(OUT, open(os.path.join(MT, "tables", "review_quick_checks.json"), "w"), indent=1)
print(json.dumps(OUT, indent=1))
