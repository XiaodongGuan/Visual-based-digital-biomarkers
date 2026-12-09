#!/usr/bin/env python
"""Generate the LaTeX tables and the number macros for the hotasTUG manuscript (TUG-only, side view, IMU vertical;
the single manuscript setting since 2026-09-21).

Every number in tables/*.tex and tables/numbers.tex is read from the pipeline outputs:
  segmentation, main text : packed_clean_localdata/tug_only_scores/final/<cohort>/T/  (window T = the six
                            TUG-suffixed phases; don't-care-bout filtered predictions; corrected roster)
  segmentation, whole rec.: .../final/<cohort>/W/, only with --whole (dropped from the manuscript 2026-09-21;
                            macros carry the suffix Whole)
  per-component metrics   : tables/tug_per_phase.json (scripts/collect_tug.py)
  substrate               : box_quality.csv / patient_fragmentation.csv / subject_id docs (committed runs),
                            side-view videos only
  kinematics              : transition_align_work/transitions_extracted_chd_imu.pkl (side-view pose, IMU
                            vertical); the roster of every analysis since 2026-10-13: the controls outside
                            tug_common.EXCLUDED (52) and all 17 patients; tug_common.BAD_EVENTS dropped
  vertical-axis test      : tables/vertical_levels.json, vertical_velocity_diag.json, vertical_compare.json
  oracle / keypoint check : tables/gtbox_oracle_T.json, tables/keypoint_box_check.json (optional; Linux box)
  GT csv                  : packed_clean/data/annotations_controls.csv (tug_common.GT_CSV_HEALTHY; 0408 until 2026-12-02), data/annotations_patients.csv
  ages                    : data/age_sheet.csv (co-author's sheet of 2026-11-02; every age of the roster)
  patients                : data/patient_info.csv (tug_common.PX_SHEET, co-author's sheet, corrected on
                            2026-11-13: sex, stroke type, lesion location, NIHSS, MRC grades, Tinetti, MoCA; the
                            patients' ages and stopwatch times, which supersede the age sheet for them)
  gait                    : tables/gait_quick_check.json (scripts/checks/gait_quick_check.py, run before this script)

Run with the silvertraj python:  python make_tables.py                       the manuscript (tab_*.tex, numbers.tex)
                                 python make_tables.py --view adt --vertical calibration
                                      any other setting writes suffixed files (tab_bio_group_adt_calibration.tex,
                                      numbers_adt_calibration.tex, ...); --whole adds the whole-recording tables
"""
import csv
import glob
import json
import os
import pickle
import statistics as st
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tug_common as tc  # noqa: E402

ROOT = "/path/to/project"
XG = os.path.join(ROOT, "XG_hotasTUG")
OUT = os.path.join(XG, "manuscript_tex", "tables")
os.makedirs(OUT, exist_ok=True)

HEALTHY = os.path.join(ROOT, "packed_clean_localdata", "corpus_local", "results", "corpus")
STROKE_SUB = os.path.join(ROOT, "packed_clean_localdata", "patients_run", "remaining_v2_predictions_substrate")
GT_HEALTHY = tc.GT_CSV_HEALTHY   # 2024-06-02 sheet since 2026-12-02 (tug_common; 2024-04-08 before)
GT_STROKE = os.path.join(XG, "data", "annotations_patients.csv")
# participant ages: the co-author's sheet of 2026-11-02 (age_sheet.xlsx, saved as csv without the
# initials column). It holds every age of the roster; the ages of the annotation sheets (0 = not entered) and the
# stopwatch times must agree with it (row_age)
AGE_SHEET = os.path.join(XG, "data", "age_sheet.csv")
# the patient sheet (tug_common.PX_SHEET) supersedes the age sheet for the patients: it keeps every stopwatch time
# and changes two ages (age sheet, patient sheet; the 11-09 sheet had 85 and 63, corrected on 2026-11-13)
PX_AGE_CHANGED = {}   # patientNNN -> (age in the annotation sheet, age in the patient sheet); clinical data, not published
# kinematic setting: the manuscript uses the side-view (chd) pose with the IMU vertical (decided 2026-09-21);
# any other setting writes suffixed outputs (--view adt -> _adt, --vertical calibration -> _calibration)
VIEW, VERTICAL = "chd", "imu"
KIN = {}
# the turn detector of the revised manuscript: turn_rot (scripts/turn_rot.py, rotation of the 3D shoulder heading;
# user decision 2026-10-14, option B of turn_detector_investigation); the archived turn tables (tab_seg_turn*, whole
# recording) keep turn_geom
TURN_DET = "turn_rot"


def configure(view="chd", vertical="imu"):
    """Select the kinematic inputs (extraction naming: transitions_extracted[_chd][_imu].pkl) and the output suffix."""
    global VIEW, VERTICAL, KIN
    assert view in ("adt", "chd") and vertical in ("calibration", "imu"), (view, vertical)
    VIEW, VERTICAL = view, vertical
    ex = ("" if view == "adt" else "_chd") + ("" if vertical == "calibration" else "_imu")
    sfx = ("" if view == "chd" else "_adt") + ("" if vertical == "imu" else "_calibration")
    KIN = dict(pkl=os.path.join(XG, "transition_align_work", f"transitions_extracted{ex}.pkl"),
               offset=os.path.join(XG, "transition_align_work", f"gt_window_offset_check{ex}.csv"),
               turn=os.path.join(OUT, f"turn_extent{sfx}.json"), sfx=sfx, all_stroke=(view == "chd"))


configure()
T_ROOT = {"Healthy": os.path.join(tc.FINAL, "healthy", "T"), "Stroke": os.path.join(tc.FINAL, "stroke", "T")}
W_ROOT = {"Healthy": os.path.join(tc.FINAL, "healthy", "W"), "Stroke": os.path.join(tc.FINAL, "stroke", "W")}
COH_KEY = {"Healthy": "healthy", "Stroke": "stroke"}

FPS = 30.0
MACROS = {}             # numbers<sfx>.tex: every number quoted in the prose
TUG_TRANS = ("sit2standTUG", "stand2sitTUG")


def macro(name, value):
    """Register a \\newcommand. Names must be letters only."""
    assert name.isalpha(), name
    MACROS[name] = value


def fmt(x, nd=3):
    if x is None:
        return "--"
    try:
        if isinstance(x, str):
            return x
        if np.isnan(x):
            return "--"
    except TypeError:
        pass
    return f"{x:.{nd}f}"


def sfmt(x, nd=2):
    """Signed value in math mode with an explicit sign ('$-0.70$', '$+0.12$'); '--' when missing."""
    if x is None:
        return "--"
    return f"${x:+.{nd}f}$"


ERR_HEAD = "\\multicolumn{2}{c}{Onset err (s)} & \\multicolumn{2}{c}{Offset err (s)}"
ERR_SUB = "abs & signed & abs & signed"


def err_cells(e, thr):
    """The four boundary-error cells (abs, signed onset; abs, signed offset) at tIoU thr ('0.3' or '0.5')."""
    k = "" if thr == "0.3" else "05"
    return (f"{fmt(e[f'onset_err{k}'], 2)} & {sfmt(e[f'onset_err{k}_signed'])} & "
            f"{fmt(e[f'offset_err{k}'], 2)} & {sfmt(e[f'offset_err{k}_signed'])}")


def err_macros(prefix, post, e):
    """Macros {prefix}{kind}{post}: On/Off = abs at 0.3 (the table values); OnSigned/OffSigned at 0.3;
    OnFive/OffFive and OnFiveSigned/OffFiveSigned at 0.5; ErrN / ErrNFive = the matched pairs behind them."""
    for k, key in (("On", "onset_err"), ("Off", "offset_err"), ("OnSigned", "onset_err_signed"),
                   ("OffSigned", "offset_err_signed"), ("OnFive", "onset_err05"), ("OffFive", "offset_err05"),
                   ("OnFiveSigned", "onset_err05_signed"), ("OffFiveSigned", "offset_err05_signed")):
        v = e[key]
        macro(f"{prefix}{k}{post}", sfmt(v) if "Signed" in k else fmt(v, 2))
    macro(f"{prefix}ErrN{post}", str(e["n_err"]))
    macro(f"{prefix}ErrNFive{post}", str(e["n_err05"]))


def scores_json():
    return json.load(open(os.path.join(OUT, "tug_scores.json")))["cohorts"]


def pfmt(p):
    """p-value for tables: '<0.001' below 0.0005, else 3 dp."""
    return "$<$0.001" if p < 0.0005 else f"{p:.3f}"


def prel(p):
    """p-value with relation sign for prose inside math: '= 0.002' or '< 0.001'."""
    return "< 0.001" if p < 0.0005 else f"= {p:.3f}"


def pct(x, nd=1):
    return "--" if x is None else f"{100 * x:.{nd}f}"


def in_roster(key):
    """Pickle subject key -> reported? (healthy: the controls outside tug_common.EXCLUDED, the roster of the
    segmentation scores and the phase durations, so that every analysis has the same 52 + 17 (user, 2026-10-13);
    stroke: all 17 in the side view, REPORT_STROKE in the high-angle view)."""
    if key.startswith("stroke_"):
        return KIN["all_stroke"] or key[len("stroke_"):] in tc.REPORT_STROKE
    return key not in tc.EXCLUDED["healthy"]


def event_ok(key, gt_name):
    return (key, gt_name) not in tc.BAD_EVENTS


# --------------------------------------------------------------------------- #
# scoreboard readers
# --------------------------------------------------------------------------- #
def load_agg(path, gt_source="native_chd"):
    """The native aggregate over all scored videos (the block with the most videos) and its constant-stand floor."""
    d = json.load(open(path))
    aggs = [a for a in d["aggregates"] if a["gt_source"] == gt_source]
    agg = max(aggs, key=lambda a: a["n_videos"])
    floor = None
    if "constant_stand_floor" in d:
        fl = [a for a in d["constant_stand_floor"]["aggregates"]
              if a["gt_source"] == gt_source and a["scope"] == agg["scope"]]
        floor = fl[0]["accuracy"] if fl else None
    return agg, floor


def seg(agg, cls):
    return agg["segments"]["per_class"][cls]


def per_video_rows(root):
    """Native per-video rows of a v1 scoreboard json."""
    d = json.load(open(os.path.join(root, "action_scores_v1_route1.json")))
    return [r for r in d["per_video"] if r["gt_source"] == "native_chd"]


# --------------------------------------------------------------------------- #
# 1. cohorts
# --------------------------------------------------------------------------- #
def read_csv(path):
    with open(path, encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def num(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


_AGES = {}


def row_age(r):
    """Age (years) of an annotation-sheet row, from AGE_SHEET; a patient's from the patient sheet (PX_AGE_CHANGED
    lists where the two differ). A non-zero age of the annotation sheet and the stopwatch time must agree with the
    age sheet, and a patient's stopwatch time with the patient sheet."""
    if not _AGES:
        for a in read_csv(AGE_SHEET):
            _AGES[(a["Date"].strip(), a["subject###"].strip())] = (num(a["Age"]), num(a["TUG (s)"]))
    k = (r["Date"].strip(), r["subject###"].strip())
    assert k in _AGES and _AGES[k][0], ("no age in the age sheet", k)
    age, tug = _AGES[k]
    own = num(r.get("Age"))
    assert not own or own == age, ("age differs from the age sheet", k, own, age)
    assert tug == num(r.get("TUG (s)")), ("stopwatch time differs from the age sheet", k)
    if k[1].startswith("patient"):
        px = tc.patient_sheet()[k[1]]
        assert num(px["TUG (s)"]) == tug, ("stopwatch time differs from the patient sheet", k)
        if num(px["Age"]) != age:
            assert PX_AGE_CHANGED.get(k[1]) == (age, num(px["Age"])), ("age differs from the patient sheet", k)
            age = num(px["Age"])
    return age


def cohort_stats(rows):
    ages = [row_age(r) for r in rows]
    tug = [num(r.get("TUG (s)")) for r in rows]
    tug = [a for a in tug if a]
    return ages, tug


def phase_durations(rows, phases):
    out = {}
    for ph in phases:
        d = []
        for r in rows:
            a, b = num(r.get(ph + "_start")), num(r.get(ph + "_stop"))
            if a and b and b > a:
                d.append((b - a + 1) / FPS)
        out[ph] = d
    return out


def manifest_stats(path, view=None, cohort=None):
    """(n videos, total frames, frames per video) of a manifest; view="chd" keeps the side-view videos only; cohort
    drops the subjects of tug_common.EXCLUDED[cohort] (the roster)."""
    m = json.load(open(path))
    vids = m["videos"] if isinstance(m, dict) and "videos" in m else m
    if isinstance(vids, dict):
        vids = list(vids.values())
    if view:
        vids = [v for v in vids if view in v.get("video_id", "")]
    if cohort and tc.EXCLUDED[cohort]:
        vids = [v for v in vids if tc.subject_of(cohort, v) not in tc.EXCLUDED[cohort]]
    n = len(vids)
    frames = [v.get("meta", {}).get("n_frames") or v.get("n_frames") for v in vids]
    frames = [f for f in frames if f]
    return n, sum(frames), frames


def table_cohorts():
    H = read_csv(GT_HEALTHY)
    S = read_csv(GT_STROKE)
    key_h = tc.COHORTS["healthy"]["key"]
    key_s = tc.COHORTS["stroke"]["key"]
    H_roster = [r for r in H if key_h(r) not in tc.EXCLUDED["healthy"]]
    S_roster = [r for r in S if key_s(r) not in tc.EXCLUDED["stroke"]]
    H, S = H_roster, S_roster          # one roster for every count and analysis (52 + 17, user 2026-10-13)
    ah, th = cohort_stats(H)
    as_, ts = cohort_stats(S)
    nh, fh, _ = manifest_stats(os.path.join(HEALTHY, "manifest.json"), cohort="healthy")
    ns, fs, _ = manifest_stats(os.path.join(STROKE_SUB, "manifest.json"), cohort="stroke")
    nhs, fhs, _ = manifest_stats(os.path.join(HEALTHY, "manifest.json"), view="chd", cohort="healthy")
    nss, fss, _ = manifest_stats(os.path.join(STROKE_SUB, "manifest.json"), view="chd", cohort="stroke")
    n_kin_stroke = len(S) if KIN["all_stroke"] else len(tc.REPORT_STROKE)
    # lesion side of the one-sided hemispheric or brainstem lesions (patient sheet, tug_common.PX_SHEET)
    side = {k: tc.LESION[k]["side"] for k in tc.LESION_SIDE if any(key_s(r) == k for r in S)}
    n_right, n_left = sum(v == "right" for v in side.values()), sum(v == "left" for v in side.values())
    sex = [tc.patient_sheet()[key_s(r)]["Sex"] for r in S]
    v1h, _ = load_agg(os.path.join(T_ROOT["Healthy"], "action_scores_v1_route1.json"))
    v1s, _ = load_agg(os.path.join(T_ROOT["Stroke"], "action_scores_v1_route1.json"))
    v2h, _ = load_agg(os.path.join(T_ROOT["Healthy"], "action_scores_v2_turn_geom_full.json"))
    v2s, _ = load_agg(os.path.join(T_ROOT["Stroke"], "action_scores_v2_turn_geom_full.json"))
    w2h, _ = load_agg(os.path.join(W_ROOT["Healthy"], "action_scores_v2_turn_geom_full.json"))
    w2s, _ = load_agg(os.path.join(W_ROOT["Stroke"], "action_scores_v2_turn_geom_full.json"))

    def bouts(agg, cls):
        return seg(agg, cls)["n_gt_bouts"]

    macro("nHealthySubjects", str(len(H)))
    macro("nStrokePatients", str(len(S)))
    macro("nHealthyVideos", str(nh))
    macro("nStrokeVideos", str(ns))
    macro("nHealthyScored", str(v1h["n_videos"]))
    macro("nStrokeScored", str(v1s["n_videos"]))
    macro("nHealthyExcluded", str(len(tc.EXCLUDED["healthy"])))
    macro("nStrokeExcluded", str(len(tc.EXCLUDED["stroke"])))
    macro("nStrokeKinematics", str(len(tc.REPORT_STROKE)))
    macro("nStrokeSingleCamera", str(len(S) - len(tc.REPORT_STROKE)))
    macro("healthyHours", f"{fh / FPS / 3600:.2f}")
    macro("strokeHours", f"{fs / FPS / 3600:.2f}")
    macro("nHealthySideVideos", str(nhs))
    macro("nStrokeSideVideos", str(nss))
    macro("healthyHoursSide", f"{fhs / FPS / 3600:.2f}")
    macro("strokeHoursSide", f"{fss / FPS / 3600:.2f}")
    macro("nStrokeKinematicsReported", str(n_kin_stroke))
    macro("nLesionSide", str(len(side)))
    macro("nLesionRight", str(n_right))
    macro("nLesionLeft", str(n_left))
    macro("nLesionNoSide", str(len(S) - len(side)))
    macro("healthyAgeMean", f"{st.mean(ah):.0f}")
    macro("healthyAgeSD", f"{st.stdev(ah):.0f}")
    macro("healthyAgeN", str(len(ah)))
    macro("healthyAgeMissing", str(len(H) - len(ah)))
    macro("strokeAgeMean", f"{st.mean(as_):.0f}")
    macro("strokeAgeSD", f"{st.stdev(as_):.0f}")
    macro("strokeAgeN", str(len(as_)))
    macro("strokeAgeMissing", str(len(S) - len(as_)))
    macro("healthyTugMedian", f"{st.median(th):.1f}")
    macro("healthyTugMin", f"{min(th):.1f}")
    macro("healthyTugMax", f"{max(th):.1f}")
    macro("strokeTugMedian", f"{st.median(ts):.1f}")
    macro("strokeTugMin", f"{min(ts):.1f}")
    macro("strokeTugMax", f"{max(ts):.1f}")
    macro("tugFramesHealthy", f"{v2h['n_eval_frames']:,}")
    macro("tugFramesStroke", f"{v2s['n_eval_frames']:,}")
    macro("tugSecondsPerVideoHealthy", f"{v2h['n_eval_frames'] / FPS / v2h['n_videos']:.1f}")
    macro("tugSecondsPerVideoStroke", f"{v2s['n_eval_frames'] / FPS / v2s['n_videos']:.1f}")
    for tag, a, w in (("Healthy", v2h, w2h), ("Stroke", v2s, w2s)):
        for cls, cn in (("sit2stand", "SitToStand"), ("stand2sit", "StandToSit"), ("turn", "Turn"), ("walk", "Walk")):
            macro(f"tugBouts{cn}{tag}", str(bouts(a, cls)))
            macro(f"wholeBouts{cn}{tag}", str(bouts(w, cls)))
        macro(f"wholeFrames{tag}", f"{w['n_eval_frames']:,}")

    rows = [
        ("Participants", str(len(H)), str(len(S))),
        ("Age, years (mean $\\pm$ SD; $n$ reporting)",
         f"{st.mean(ah):.0f} $\\pm$ {st.stdev(ah):.0f} ({len(ah)})", f"{st.mean(as_):.0f} $\\pm$ {st.stdev(as_):.0f} ({len(as_)})"),
        ("Sex (men / women)", "--", f"{sex.count('M')} / {sex.count('F')}"),
        ("One-sided hemispheric or brainstem lesion (right / left)", "--", f"{n_right} / {n_left}"),
        ("Stopwatch TUG time, s (median; range)",
         f"{st.median(th):.1f} ({min(th):.1f}--{max(th):.1f})",
         f"{st.median(ts):.1f} ({min(ts):.1f}--{max(ts):.1f})"),
        ("Side-view videos (one per participant)", str(nhs), str(nss)),
        ("Side-view footage, h", f"{fhs / FPS / 3600:.2f}", f"{fss / FPS / 3600:.2f}"),
        ("Side-view videos scored on the TUG window", str(v1h["n_videos"]), str(v1s["n_videos"])),
        ("Videos excluded (annotation defect in the TUG block)", str(len(tc.EXCLUDED["healthy"])),
         str(len(tc.EXCLUDED["stroke"]))),
        ("Reference frames in the TUG window", f"{v2h['n_eval_frames']:,}", f"{v2s['n_eval_frames']:,}"),
        ("Annotated TUG bouts: sit-to-stand / walk / turn / stand-to-sit",
         f"{bouts(v2h, 'sit2stand')} / {bouts(v2h, 'walk')} / {bouts(v2h, 'turn')} / {bouts(v2h, 'stand2sit')}",
         f"{bouts(v2s, 'sit2stand')} / {bouts(v2s, 'walk')} / {bouts(v2s, 'turn')} / {bouts(v2s, 'stand2sit')}"),
        ("Participants in the kinematic analysis (side view)", str(len(H)), str(n_kin_stroke)),
    ]
    ph = ["sit2standTUG", "walkTUG", "turn01TUG", "walk02TUG", "turn02TUG", "stand2sitTUG"]
    names = {"sit2standTUG": "TUG sit-to-stand", "walkTUG": "TUG walk out", "turn01TUG": "TUG first turn",
             "walk02TUG": "TUG walk back", "turn02TUG": "TUG second turn", "stand2sitTUG": "TUG stand-to-sit"}
    dh, ds = phase_durations(H_roster, ph), phase_durations(S_roster, ph)
    for p in ph:
        rows.append((f"{names[p]} duration, s (median; range)",
                     f"{st.median(dh[p]):.2f} ({min(dh[p]):.2f}--{max(dh[p]):.2f})",
                     f"{st.median(ds[p]):.2f} ({min(ds[p]):.2f}--{max(ds[p]):.2f})"))
    for p in ph:
        macro("dur" + p.replace("0", "Zero").replace("1", "One").replace("2", "Two") + "Healthy",
              f"{st.median(dh[p]):.2f}")
        macro("dur" + p.replace("0", "Zero").replace("1", "One").replace("2", "Two") + "Stroke",
              f"{st.median(ds[p]):.2f}")
    tug_dur_h = [sum(x) for x in zip(*[dh[p] for p in ph])] if all(len(dh[p]) == len(dh[ph[0]]) for p in ph) else []
    with open(os.path.join(OUT, "tab_cohorts.tex"), "w") as fh_:
        fh_.write("\\begin{tabular}{lcc}\n\\toprule\n & Healthy controls & Stroke \\\\\n\\midrule\n")
        for r in rows:
            fh_.write(f"{r[0]} & {r[1]} & {r[2]} \\\\\n")
        fh_.write("\\bottomrule\n\\end{tabular}\n")


# --------------------------------------------------------------------------- #
# 2. walk / stand / sit (SlowFast stage)
# --------------------------------------------------------------------------- #
def per_video_spread(root, tag, suffix):
    rows = per_video_rows(root)
    acc = sorted(r["accuracy"] for r in rows)
    macro(f"perVideoN{tag}{suffix}", str(len(acc)))
    macro(f"perVideoMedian{tag}{suffix}", fmt(st.median(acc), 3))
    macro(f"perVideoQone{tag}{suffix}", fmt(acc[len(acc) // 4], 3))
    macro(f"perVideoQthree{tag}{suffix}", fmt(acc[(3 * len(acc)) // 4], 3))
    macro(f"perVideoBelowNinety{tag}{suffix}", str(sum(a < 0.9 for a in acc)))
    macro(f"perVideoBelowHalf{tag}{suffix}", str(sum(a < 0.5 for a in acc)))


def slow_gait(root, tag, suffix):
    """Spearman between the mean walk-bout duration and the walk recall, per video."""
    dur, rec = [], []
    for pv in per_video_rows(root):
        bouts = pv["walk_bout_length"]["bouts"]
        if not bouts or pv["per_class"]["walk"]["recall"] is None:
            continue
        dur.append(np.mean([b["dur_sec"] for b in bouts]))
        rec.append(pv["per_class"]["walk"]["recall"])
    rho, p = stats.spearmanr(dur, rec)
    macro(f"slowGaitRho{tag}{suffix}", f"{rho:.2f}")
    macro(f"slowGaitP{tag}{suffix}", prel(p))
    macro(f"slowGaitN{tag}{suffix}", str(len(dur)))
    macro(f"walkBoutMedianDur{tag}{suffix}", f"{np.median(dur):.1f}")
    return dur, rec


def table_seg_v1_tug():
    """Main text: the SlowFast stage inside the TUG window, where the only reference class is walk."""
    lines = ["\\begin{tabular}{lcccccccc}", "\\toprule",
             "Cohort & Walk frames (GT) & Walk recall & Read as stand & Read as sit & Unpredicted & "
             "Walk bouts (GT) & Mean matched tIoU & Per-video recall, median (IQR) \\\\", "\\midrule"]
    for tag in ("Healthy", "Stroke"):
        agg, _ = load_agg(os.path.join(T_ROOT[tag], "action_scores_v1_route1.json"))
        pc = agg["per_class"]["walk"]
        conf = agg["confusion"]["walk"]
        sg = seg(agg, "walk")
        rows = per_video_rows(T_ROOT[tag])
        acc = sorted(r["per_class"]["walk"]["recall"] for r in rows if r["per_class"]["walk"]["recall"] is not None)
        lines.append(f"{tag} & {pc['gt_frames']:,} & {fmt(pc['recall'])} & {conf.get('stand', 0):,} & {conf.get('sit', 0):,} & "
                     f"{conf.get('UNPREDICTED', 0):,} & {sg['n_gt_bouts']} & {fmt(sg['mean_tiou_matched'])} & "
                     f"{fmt(st.median(acc))} ({fmt(acc[len(acc) // 4])}--{fmt(acc[(3 * len(acc)) // 4])}) \\\\")
        macro(f"acc{tag}", fmt(agg["accuracy"], 3))
        macro(f"macroF{tag}", fmt(agg["macro_f1"], 3))
        macro(f"unpred{tag}", f"{agg['pct_unpredicted']:.1f}")
        macro(f"evalFrames{tag}", f"{agg['n_eval_frames']:,}")
        macro(f"walkR{tag}", fmt(pc["recall"], 3))
        macro(f"walkGtFrames{tag}", f"{pc['gt_frames']:,}")
        macro(f"walkCalledStand{tag}", f"{conf.get('stand', 0):,}")
        macro(f"walkCalledSit{tag}", f"{conf.get('sit', 0):,}")
        macro(f"walkUnpredicted{tag}", f"{conf.get('UNPREDICTED', 0):,}")
        macro(f"walkCalledStandPct{tag}", pct(conf.get("stand", 0) / pc["gt_frames"], 0))
        macro(f"walkBouts{tag}", str(sg["n_gt_bouts"]))
        macro(f"walkTiou{tag}", fmt(sg["mean_tiou_matched"]))
        t = agg["descoped"]["turn"]
        called = t["called_instead"]
        macro(f"turnFrames{tag}", f"{t['gt_frames']:,}")
        macro(f"turnAsStand{tag}", pct(called.get("stand", 0) / t["gt_frames"], 0))
        macro(f"turnAsWalk{tag}", pct(called.get("walk", 0) / t["gt_frames"], 0))
        wb = agg["walk_bout_length"]["groups"]
        macro(f"walkBelowN{tag}", str(wb["below_floor"]["n_bouts"]))
        macro(f"walkAboveN{tag}", str(wb["above_floor"]["n_bouts"]))
        per_video_spread(T_ROOT[tag], tag, "")
        slow_gait(T_ROOT[tag], tag, "")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(OUT, "tab_seg_v1.tex"), "w").write("\n".join(lines) + "\n")


def table_seg_v1_whole():
    """Supplement: the three-class scoreboard on the whole recording (same roster)."""
    suffix = "Whole"
    lines = ["\\begin{tabular}{llcccccc}", "\\toprule",
             "Cohort & Class & GT frames & Precision & Recall & F1 & Bouts (GT) & Mean matched tIoU \\\\",
             "\\midrule"]
    for tag in ("Healthy", "Stroke"):
        agg, floor = load_agg(os.path.join(W_ROOT[tag], "action_scores_v1_route1.json"))
        for i, c in enumerate(("walk", "stand", "sit")):
            pc = agg["per_class"][c]
            sg = seg(agg, c)
            lab = tag if i == 0 else ""
            lines.append(f"{lab} & {c} & {pc['gt_frames']:,} & {fmt(pc['precision'])} & {fmt(pc['recall'])} "
                         f"& {fmt(pc['f1'])} & {sg['n_gt_bouts']} & {fmt(sg['mean_tiou_matched'])} \\\\")
            macro(f"{c}P{tag}{suffix}", fmt(pc["precision"], 3))
            macro(f"{c}R{tag}{suffix}", fmt(pc["recall"], 3))
            macro(f"{c}F{tag}{suffix}", fmt(pc["f1"], 3))
        lines.append(f" & \\textit{{accuracy / macro-F1 / constant-stand floor}} & "
                     f"\\multicolumn{{6}}{{l}}{{{fmt(agg['accuracy'], 4)} / {fmt(agg['macro_f1'], 4)} / "
                     f"{fmt(floor, 4)} \\quad ($n$ = {agg['n_videos']} videos, "
                     f"{agg['n_eval_frames']:,} evaluated frames, {agg['pct_unpredicted']:.1f}\\% unpredicted)}} \\\\")
        if tag == "Healthy":
            lines.append("\\midrule")
        macro(f"acc{tag}{suffix}", fmt(agg["accuracy"], 3))
        macro(f"macroF{tag}{suffix}", fmt(agg["macro_f1"], 3))
        macro(f"floor{tag}{suffix}", fmt(floor, 3))
        macro(f"evalFrames{tag}{suffix}", f"{agg['n_eval_frames']:,}")
        macro(f"nVideos{tag}{suffix}", str(agg["n_videos"]))
        conf = agg["confusion"]
        macro(f"walkCalledStand{tag}{suffix}", f"{conf['walk']['stand']:,}")
        t = agg["descoped"]["turn"]
        macro(f"turnAsStand{tag}{suffix}", pct(t["called_instead"].get("stand", 0) / t["gt_frames"], 0))
        per_video_spread(W_ROOT[tag], tag, suffix)
        slow_gait(W_ROOT[tag], tag, suffix)
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(OUT, "tab_seg_v1_whole.tex"), "w").write("\n".join(lines) + "\n")


# --------------------------------------------------------------------------- #
# 3. transitions and turn (v2, segment view)
# --------------------------------------------------------------------------- #
def table_seg_trans(preds=(("RULE", "trans_rule"), ("NTU", "trans_ntu")), out_name="tab_seg_trans.tex",
                    roots=T_ROOT, suffix="", window="T", thr="0.3", write_macros=True):
    """Transition detectors, segment view. The boundary-error columns (abs and signed, predicted minus
    annotated) come from tables/tug_scores.json over the matches at tIoU >= thr; thr='0.5' writes the
    companion table. Macros are written once (write_macros) and cover both thresholds."""
    sc = scores_json()
    lines = ["\\begin{tabular}{llcccccccccccc}", "\\toprule",
             f" & & & & & & & & & & {ERR_HEAD} \\\\", "\\cmidrule(lr){11-12} \\cmidrule(lr){13-14}",
             "Cohort & Detector & Class & GT bouts & Pred. & R@0.3 & P@0.3 & R@0.5 & P@0.5 & mTIoU & "
             f"{ERR_SUB} \\\\", "\\midrule"]
    for tag in ("Healthy", "Stroke"):
        root = roots[tag]
        first = True
        for pname, pfile in preds:
            agg, _ = load_agg(os.path.join(root, f"action_scores_v2_{pfile}_full.json"))
            scoped, _ = load_agg(os.path.join(root, f"action_scores_v2_{pfile}_scoped.json"))
            classes = ["sit2stand", "stand2sit"] if pname != "AVA" else ["sit2stand"]
            for c in classes:
                sg = seg(agg, c)
                r3 = sg["at_thr"]["0.3"]
                e = sc[COH_KEY[tag]][window]["detectors"][pfile][c]["err"]
                ctag = tag if first else ""
                first = False
                nm = c.replace("sit2stand", "sit-to-stand").replace("stand2sit", "stand-to-sit")
                lines.append(
                    f"{ctag} & {pname} & {nm} & {sg['n_gt_bouts']} & {sg['n_pred_intervals']} & "
                    f"{fmt(r3['recall'])} & {fmt(r3['precision'])} & {fmt(sg['recall_at_thr'])} & "
                    f"{fmt(sg['precision_at_thr'])} & {fmt(sg['mean_tiou_matched'])} & {err_cells(e, thr)} \\\\")
                if not write_macros:
                    continue
                cname = "SitToStand" if c == "sit2stand" else "StandToSit"
                for k, v in (("Rthree", r3["recall"]), ("Pthree", r3["precision"]),
                             ("Rfive", sg["recall_at_thr"]), ("Pfive", sg["precision_at_thr"]),
                             ("Tiou", sg["mean_tiou_matched"])):
                    macro(f"{pname.lower()}{cname}{k}{tag}{suffix}", fmt(v, 3))
                err_macros(f"{pname.lower()}{cname}", f"{tag}{suffix}", e)
                macro(f"{pname.lower()}{cname}PthreeScoped{tag}{suffix}", fmt(seg(scoped, c)["at_thr"]["0.3"]["precision"]))
                macro(f"{pname.lower()}{cname}Pred{tag}{suffix}", str(sg["n_pred_intervals"]))
                macro(f"{pname.lower()}{cname}Hits{tag}{suffix}", str(r3["n_hits"]))
                macro(f"gtBouts{cname}{tag}{suffix}", str(sg["n_gt_bouts"]))
                pc = agg["per_class"][c]
                macro(f"{pname.lower()}{cname}FrameP{tag}{suffix}", fmt(pc["precision"], 3))
                macro(f"{pname.lower()}{cname}FrameR{tag}{suffix}", fmt(pc["recall"], 3))
        if tag == "Healthy":
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(OUT, out_name), "w").write("\n".join(lines) + "\n")


def table_seg_turn_tug(thr="0.3", out_name="tab_seg_turn.tex", write_macros=True):
    """Main text: the geometric turn detector on the two TUG turns (window T), with per-turn frame recall.
    Boundary errors (abs and signed) over the matches at tIoU >= thr, from tables/tug_scores.json."""
    ph = json.load(open(os.path.join(OUT, "tug_per_phase.json")))["cohorts"]
    sc = scores_json()
    lines = ["\\begin{tabular}{lcccccccccccccc}", "\\toprule",
             f" & & & & & & & & & {ERR_HEAD} & & \\\\", "\\cmidrule(lr){10-11} \\cmidrule(lr){12-13}",
             "Cohort & GT bouts & Pred. & R@0.3 & P@0.3 & P@0.3 (turn frames only) & R@0.5 & P@0.5 & mTIoU & "
             f"{ERR_SUB} & Frame recall: first turn & Frame recall: second turn \\\\", "\\midrule"]
    for tag in ("Healthy", "Stroke"):
        full, _ = load_agg(os.path.join(T_ROOT[tag], "action_scores_v2_turn_geom_full.json"))
        scoped, _ = load_agg(os.path.join(T_ROOT[tag], "action_scores_v2_turn_geom_scoped.json"))
        sg, sgs = seg(full, "turn"), seg(scoped, "turn")
        r3 = sg["at_thr"]["0.3"]
        far = ph[COH_KEY[tag]]["T"]["turn_geom:turn01TUG"]
        near = ph[COH_KEY[tag]]["T"]["turn_geom:turn02TUG"]
        e = sc[COH_KEY[tag]]["T"]["detectors"]["turn_geom"]["turn"]["err"]
        lines.append(f"{tag} & {sg['n_gt_bouts']} & {sg['n_pred_intervals']} & {fmt(r3['recall'])} & "
                     f"{fmt(r3['precision'])} & {fmt(sgs['at_thr']['0.3']['precision'])} & "
                     f"{fmt(sg['recall_at_thr'])} & {fmt(sg['precision_at_thr'])} & "
                     f"{fmt(sg['mean_tiou_matched'])} & {err_cells(e, thr)} & {fmt(far['frame_recall'])} & {fmt(near['frame_recall'])} \\\\")
        if not write_macros:
            continue
        err_macros("turn", tag, e)
        macro(f"turnRthree{tag}", fmt(r3["recall"]))
        macro(f"turnPthree{tag}", fmt(r3["precision"]))
        macro(f"turnPthreeScoped{tag}", fmt(sgs["at_thr"]["0.3"]["precision"]))
        macro(f"turnRfive{tag}", fmt(sg["recall_at_thr"]))
        macro(f"turnPfive{tag}", fmt(sg["precision_at_thr"]))
        macro(f"turnTiou{tag}", fmt(sg["mean_tiou_matched"]))
        macro(f"turnPred{tag}", str(sg["n_pred_intervals"]))
        macro(f"turnGtBouts{tag}", str(sg["n_gt_bouts"]))
        macro(f"turnSpurious{tag}", str(sg["n_pred_spurious"]))
        macro(f"turnFarFrameR{tag}", fmt(far["frame_recall"]))
        macro(f"turnNearFrameR{tag}", fmt(near["frame_recall"]))
        macro(f"turnFrameP{tag}", fmt(full["per_class"]["turn"]["precision"]))
        macro(f"turnFrameR{tag}", fmt(full["per_class"]["turn"]["recall"]))
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(OUT, out_name), "w").write("\n".join(lines) + "\n")


def table_seg_turn_whole():
    """Supplement: the turn detector on the whole recording (both kinds of turn, never pooled)."""
    suffix = "Whole"
    lines = ["\\begin{tabular}{lcccccccccc}", "\\toprule",
             "Cohort & GT bouts & Pred. & R@0.3 & P@0.3 & P@0.3 (turn frames only) & R@0.5 & P@0.5 & mTIoU & "
             "Frame recall: 360$^\\circ$ turn & Frame recall: TUG turns \\\\", "\\midrule"]
    for tag in ("Healthy", "Stroke"):
        full, _ = load_agg(os.path.join(W_ROOT[tag], "action_scores_v2_turn_geom_full.json"))
        scoped, _ = load_agg(os.path.join(W_ROOT[tag], "action_scores_v2_turn_geom_scoped.json"))
        sg, sgs = seg(full, "turn"), seg(scoped, "turn")
        r3 = sg["at_thr"]["0.3"]
        sub = scoped["turn_subgroups"]
        rs = sub["turnSpot"]["called_instead"].get("turn", 0) / sub["turnSpot"]["gt_frames"]
        rt = sub["tug"]["called_instead"].get("turn", 0) / sub["tug"]["gt_frames"]
        lines.append(f"{tag} & {sg['n_gt_bouts']} & {sg['n_pred_intervals']} & {fmt(r3['recall'])} & "
                     f"{fmt(r3['precision'])} & {fmt(sgs['at_thr']['0.3']['precision'])} & "
                     f"{fmt(sg['recall_at_thr'])} & {fmt(sg['precision_at_thr'])} & "
                     f"{fmt(sg['mean_tiou_matched'])} & {fmt(rs)} & {fmt(rt)} \\\\")
        for k, v in (("Rthree", r3["recall"]), ("Pthree", r3["precision"]),
                     ("PthreeScoped", sgs["at_thr"]["0.3"]["precision"]), ("Rfive", sg["recall_at_thr"]),
                     ("Pfive", sg["precision_at_thr"]), ("Tiou", sg["mean_tiou_matched"]),
                     ("SpotFrameR", rs), ("TugFrameR", rt)):
            macro(f"turn{k}{tag}{suffix}", fmt(v))
        macro(f"turnOn{tag}{suffix}", fmt(sg["mean_abs_onset_err_sec"], 2))
        macro(f"turnOff{tag}{suffix}", fmt(sg["mean_abs_offset_err_sec"], 2))
        macro(f"turnPred{tag}{suffix}", str(sg["n_pred_intervals"]))
        macro(f"turnGtBouts{tag}{suffix}", str(sg["n_gt_bouts"]))
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(OUT, "tab_seg_turn_whole.tex"), "w").write("\n".join(lines) + "\n")


def table_seg_phase(thr="0.3", out_name="tab_seg_phase.tex", write_macros=True):
    """Main text: one row per TUG component (window T), from tables/tug_per_phase.json. Boundary errors
    (abs and signed, predicted minus annotated) over the matches at tIoU >= thr."""
    ph = json.load(open(os.path.join(OUT, "tug_per_phase.json")))["cohorts"]
    comps = [("sit2standTUG", "Sit-to-stand", "trans_ntu", "NTU", "SitToStandNtu"),
             ("sit2standTUG", "Sit-to-stand", "trans_rule", "RULE", "SitToStandRule"),
             ("walkTUG", "Walk out", "route1_preds/majority", "SlowFast", "WalkOut"),
             ("turn01TUG", "First turn", TURN_DET, "rotation", "FarTurn"),
             ("walk02TUG", "Walk back", "route1_preds/majority", "SlowFast", "WalkBack"),
             ("turn02TUG", "Second turn", TURN_DET, "rotation", "NearTurn"),
             ("stand2sitTUG", "Stand-to-sit", "trans_ntu", "NTU", "StandToSitNtu"),
             ("stand2sitTUG", "Stand-to-sit", "trans_rule", "RULE", "StandToSitRule")]
    lines = ["\\begin{tabular}{llcccccccccc}", "\\toprule",
             f" & & & & & & & & {ERR_HEAD} \\\\", "\\cmidrule(lr){9-10} \\cmidrule(lr){11-12}",
             "Cohort & TUG component (detector) & GT bouts & Frame recall & R@0.3 & P@0.3 & R@0.5 & mTIoU & "
             f"{ERR_SUB} \\\\", "\\midrule"]
    for tag in ("Healthy", "Stroke"):
        first = True
        for base, cname, det, dname, mk in comps:
            r = ph[COH_KEY[tag]]["T"].get(f"{det}:{base}")
            if r is None:
                continue
            ctag = tag if first else ""
            first = False
            lines.append(f"{ctag} & {cname} ({dname}) & {r['n_gt_bouts']} & {fmt(r['frame_recall'])} & {fmt(r['R03'])} & "
                         f"{fmt(r['P03'])} & {fmt(r['R05'])} & {fmt(r['mtiou'])} & {err_cells(r, thr)} \\\\")
            if not write_macros:
                continue
            for k, v, nd in (("FrameR", r["frame_recall"], 3), ("Rthree", r["R03"], 3), ("Pthree", r["P03"], 3),
                             ("Rfive", r["R05"], 3), ("Tiou", r["mtiou"], 3)):
                macro(f"phase{mk}{k}{tag}", fmt(v, nd))
            err_macros(f"phase{mk}", tag, r)
            macro(f"phase{mk}Bouts{tag}", str(r["n_gt_bouts"]))
            macro(f"phase{mk}Pred{tag}", str(r["n_pred"]))
        if tag == "Healthy":
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(OUT, out_name), "w").write("\n".join(lines) + "\n")
    if not write_macros:
        return
    # boundary-rule bookkeeping
    sc = json.load(open(os.path.join(OUT, "tug_scores.json")))["cohorts"]
    for tag in ("Healthy", "Stroke"):
        macro(f"dcbErased{tag}", str(sc[COH_KEY[tag]]["dcb"]["n_erased"]))


# --------------------------------------------------------------------------- #
# 4. substrate (tracking + identity) summary macros
# --------------------------------------------------------------------------- #
def substrate_macros():
    """Tracking and identity quality of the side-view videos (the videos the manuscript reports; since 2026-09-21)."""
    # stroke: box_quality.csv has mIoU of the selected patient trajectory vs the gold box
    rows = [r for r in read_csv(os.path.join(STROKE_SUB, "box_quality.csv")) if "_chd" in r["video_id"]]
    m = [float(r["mIoU"]) for r in rows]
    macro("strokeBoxN", str(len(m)))
    macro("strokeBoxMedianIou", f"{st.median(m):.3f}")
    macro("strokeBoxMinIou", f"{min(m):.3f}")
    macro("strokeBoxBelowRef", str(sum(x < 0.955 for x in m)))
    frag = [r for r in read_csv(os.path.join(STROKE_SUB, "patient_fragmentation.csv"))
            if r["ref_mode"] == "disjoint" and "_chd" in r.get("video_id", "_chd")]
    macro("strokeFragmented", str(sum(r["fragmented"] == "1" for r in frag)))
    macro("strokeLowCoverage", str(sum(r["low_coverage"] == "1" for r in frag)))
    macro("strokeMedianMargin", f"{st.median(float(r['margin']) for r in frag):.2f}")
    # healthy: from the subject_id docs (validation block = selected trajectory vs the manual box)
    man = json.load(open(os.path.join(HEALTHY, "manifest.json")))["videos"]
    nfr = {v["video_id"]: v["meta"]["n_frames"] for v in man}
    ious, cov, marg, fr = [], [], [], 0
    for f in sorted(glob.glob(os.path.join(HEALTHY, "subject_id", "disjoint", "*chd*.json"))):
        d = json.load(open(f))
        svg = (d.get("validation") or {}).get("spliced_vs_gold") or {}
        if svg.get("mIoU") is not None:
            ious.append(float(svg["mIoU"]))
        sp = d.get("spliced") or {}
        if sp.get("n_frames") and d["video_id"] in nfr:
            cov.append(sp["n_frames"] / nfr[d["video_id"]])
        if d.get("margin") is not None:
            marg.append(float(d["margin"]))
        if sp.get("n_trajs", 1) > 1:
            fr += 1
    macro("healthyBoxMedianIou", f"{st.median(ious):.3f}" if ious else "--")
    macro("healthyBoxN", str(len(ious)))
    macro("healthyBoxBelowRef", str(sum(x < 0.955 for x in ious)) if ious else "--")
    macro("healthyMedianMargin", f"{st.median(marg):.2f}" if marg else "--")
    macro("healthyLowCoverage", str(sum(c < 0.9 for c in cov)) if cov else "--")
    macro("healthyFragmented", str(fr))
    # pose diagnostics
    for tag, root in (("Healthy", os.path.join(HEALTHY, "pose_hrnet")),
                      ("Stroke", os.path.join(STROKE_SUB, "pose_hrnet"))):
        sc, low = [], []
        for f in glob.glob(os.path.join(root, "*chd*.json")):
            dg = json.load(open(f))["diagnostics"]
            sc.append(dg["mean_kpt_score"])
            low.append(dg["pct_frames_low_score"])
        macro(f"poseN{tag}", str(len(sc)))
        macro(f"poseScoreMedian{tag}", f"{st.median(sc):.2f}")
        macro(f"poseScoreMin{tag}", f"{min(sc):.2f}")
        macro(f"poseLowPctMedian{tag}", f"{st.median(low):.1f}")


# --------------------------------------------------------------------------- #
# 5. biomarkers from the transition pickle (reported roster only)
# --------------------------------------------------------------------------- #
SCALARS = [("duration_s", "Duration (s)", 2),
           ("peak_pelvis_v_up", "Peak vertical pelvis velocity (m/s)", 2),
           ("min_hip", "Minimum hip angle ($^\\circ$)", 0),
           ("min_knee", "Minimum knee angle ($^\\circ$)", 0),
           ("max_leanAP", "Maximum forward trunk lean ($^\\circ$)", 0),
           ("max_trunk_com_speed", "Peak trunk speed (m/s)", 2)]
TURN_SCALARS = [("duration_s", "Duration (s)", 2),
                ("total_shoulder_rot", "Total shoulder rotation ($^\\circ$)", 0),
                ("max_abs_shoulder_headvel", "Peak heading velocity ($^\\circ$/s)", 0),
                ("time_to_170deg_s", "Time to 170$^\\circ$ (s)", 2),
                ("max_leanAP", "Maximum forward trunk lean ($^\\circ$)", 0)]
EVENTS = [("sit2stand#2", "TUG sit-to-stand", SCALARS),
          ("stand2sit#3", "TUG stand-to-sit", SCALARS),
          ("turn#2", "TUG first turn", TURN_SCALARS),
          ("turn#3", "TUG second turn", TURN_SCALARS)]


def cliffs_delta(a, b):
    a, b = np.asarray(a), np.asarray(b)
    gt = sum((x > b).sum() for x in a)
    lt = sum((x < b).sum() for x in a)
    return (gt - lt) / (len(a) * len(b))


def load_pkl_reported():
    """The pickle restricted to the reported roster, with the declared bad events removed."""
    d = pickle.load(open(KIN["pkl"], "rb"))
    coh = {k: v for k, v in d["cohort_of"].items() if in_roster(k)}
    ev = {}
    for src, groups in d["events"].items():
        ev[src] = {}
        for label, subs in groups.items():
            ev[src][label] = {k: e for k, e in subs.items()
                              if k in coh and event_ok(k, e.get("gt_name", e.get("matched_gt")))}
    macro("nBioHealthy", str(sum(v == "healthy" for v in coh.values())))
    macro("nBioStroke", str(sum(v == "stroke" for v in coh.values())))
    macro("nBioStrokeExtracted", str(sum(v == "stroke" for v in d["cohort_of"].values())))
    macro("nBioEvents", str(sum(len(v) for src in ev.values() for v in src.values())))
    macro("nBioGtEvents", str(sum(len(v) for v in ev["gt"].values())))
    macro("nBioGtTugEvents", str(sum(len(v) for label, v in ev["gt"].items()
                                     if label in ("sit2stand#2", "stand2sit#3", "turn#2", "turn#3"))))
    return coh, ev


def table_bio_group():
    coh, ev = load_pkl_reported()
    gt = ev["gt"]
    lines = ["\\begin{tabular}{llcccc}", "\\toprule",
             "Event & Biomarker & Healthy (mean $\\pm$ SD, $n$) & Stroke (mean $\\pm$ SD, $n$) & "
             "Cliff's $\\delta$ & $p$ (Mann--Whitney) \\\\", "\\midrule"]
    for label, name, scalars in EVENTS:
        subs = gt[label]
        first = True
        for key, sname, nd in scalars:
            # EXCLUDED_VALUES leave this table too (since 2026-12-02; before, only the profile and the durations)
            h = [e["scalars"].get(key) for k, e in subs.items() if coh[k] == "healthy" and not scalar_excluded(k, label, key)]
            s = [e["scalars"].get(key) for k, e in subs.items() if coh[k] == "stroke" and not scalar_excluded(k, label, key)]
            h = [v for v in h if v is not None and np.isfinite(v)]
            s = [v for v in s if v is not None and np.isfinite(v)]
            if key == "peak_pelvis_v_up":
                h, s = [abs(v) for v in h], [abs(v) for v in s]
            if len(h) < 3 or len(s) < 3:
                continue
            u, p = stats.mannwhitneyu(h, s, alternative="two-sided")
            dl = cliffs_delta(s, h)
            lab = name if first else ""
            first = False
            lines.append(f"{lab} & {sname} & {np.mean(h):.{nd}f} $\\pm$ {np.std(h, ddof=1):.{nd}f} ({len(h)}) & "
                         f"{np.mean(s):.{nd}f} $\\pm$ {np.std(s, ddof=1):.{nd}f} ({len(s)}) & "
                         f"{dl:+.2f} & {pfmt(p)} \\\\")
            mk = label.replace("#", "").replace("sit2stand", "SitToStand").replace("stand2sit", "StandToSit") \
                .replace("turn", "Turn").replace("1", "One").replace("2", "Two").replace("3", "Three")
            sk = key.replace("_", "").replace("170", "OneSeventy")
            macro(f"bio{mk}{sk}H", f"{np.mean(h):.{nd}f}")
            macro(f"bio{mk}{sk}S", f"{np.mean(s):.{nd}f}")
            macro(f"bio{mk}{sk}P", prel(p))
            macro(f"bio{mk}{sk}D", f"{dl:+.2f}")
            macro(f"bio{mk}{sk}NH", str(len(h)))
            macro(f"bio{mk}{sk}NS", str(len(s)))
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    open(os.path.join(OUT, f"tab_bio_group{KIN['sfx']}.tex"), "w").write("\n".join(lines) + "\n")


def table_turn_extent():
    """Turn biomarkers under both interval definitions (annotated window vs pose-derived extent)."""
    d = json.load(open(KIN["turn"]))
    recs = [r for r in d["records"] if in_roster(r["subject"])]
    phases = [("turn01TUG", "TUG first turn", "TurnOne"), ("turn02TUG", "TUG second turn", "TurnTwo")]
    keys = [("duration_s", "Duration (s)", 2, "duration"),
            ("total_rot_deg", "Total shoulder rotation ($^\\circ$)", 0, "totalrot"),
            ("peak_headvel", "Peak heading velocity ($^\\circ$/s)", 0, "peakheadvel"),
            ("time_to_170_s", "Time to 170$^\\circ$ (s)", 2, "timeOneSeventy"),
            ("max_leanAP", "Maximum forward trunk lean ($^\\circ$)", 0, "maxleanAP")]
    lines = ["\\begin{tabular}{llcccccc}", "\\toprule",
             " & & \\multicolumn{3}{c}{Annotated window} & \\multicolumn{3}{c}{Pose-derived extent} \\\\",
             "\\cmidrule(lr){3-5} \\cmidrule(lr){6-8}",
             "Turn & Biomarker & Healthy & Stroke & $p$ & Healthy & Stroke & $p$ \\\\", "\\midrule"]
    tug_recs = [r for r in recs if r["phase"] in ("turn01TUG", "turn02TUG")]
    macro("extN", str(len(tug_recs)))
    macro("extCapped", str(sum(r["hit_cap"] for r in tug_recs)))
    for ph, pname, pk in phases:
        rs_ph = [r for r in recs if r["phase"] == ph]
        macro(f"extN{pk}", str(len(rs_ph)))
        macro(f"extCapped{pk}", str(sum(r["hit_cap"] for r in rs_ph)))
        first = True
        for key, kname, nd, sk in keys:
            cells = []
            # an excluded peak heading velocity (EXCLUDED_VALUES) leaves both definitions (since 2026-12-02)
            drop = {r["subject"] for r in recs if key == "peak_headvel" and (r["subject"], {"turn01TUG": "turn1_peak_headvel",
                    "turn02TUG": "turn2_peak_headvel"}[ph]) in EXCLUDED_VALUES}
            for defn, dk in (("annotated", "ann"), ("extent", "ext")):
                h = [r[defn][key] for r in recs if r["phase"] == ph and r["cohort"] == "healthy" and r["subject"] not in drop]
                s_ = [r[defn][key] for r in recs if r["phase"] == ph and r["cohort"] == "stroke" and r["subject"] not in drop]
                h = [v for v in h if v is not None and np.isfinite(v)]
                s_ = [v for v in s_ if v is not None and np.isfinite(v)]
                if len(h) >= 3 and len(s_) >= 3:
                    _, p = stats.mannwhitneyu(h, s_, alternative="two-sided")
                    cells += [f"{np.mean(h):.{nd}f} $\\pm$ {np.std(h, ddof=1):.{nd}f} ({len(h)})",
                              f"{np.mean(s_):.{nd}f} $\\pm$ {np.std(s_, ddof=1):.{nd}f} ({len(s_)})", pfmt(p)]
                    macro(f"{dk}{pk}{sk}P", prel(p))
                else:
                    cells += [f"{np.mean(h):.{nd}f} ({len(h)})" if h else "--",
                              f"{np.mean(s_):.{nd}f} ({len(s_)})" if s_ else "--", "--"]
                if h:
                    macro(f"{dk}{pk}{sk}H", f"{np.mean(h):.{nd}f}")
                    macro(f"{dk}{pk}{sk}MedH", f"{np.median(h):.{nd}f}")
                    macro(f"{dk}{pk}{sk}NH", str(len(h)))
                if s_:
                    macro(f"{dk}{pk}{sk}S", f"{np.mean(s_):.{nd}f}")
                    macro(f"{dk}{pk}{sk}MedS", f"{np.median(s_):.{nd}f}")
                    macro(f"{dk}{pk}{sk}NS", str(len(s_)))
            lab = pname if first else ""
            first = False
            lines.append(f"{lab} & {kname} & " + " & ".join(cells) + " \\\\")
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    open(os.path.join(OUT, f"tab_turn_extent{KIN['sfx']}.tex"), "w").write("\n".join(lines) + "\n")


def table_bio_agreement():
    """Scalars from predicted windows vs the same subject's matched GT window, TUG transitions only."""
    coh, ev = load_pkl_reported()
    gt = ev["gt"]
    gt_by_name = {}
    for label, subs in gt.items():
        for k, e in subs.items():
            gt_by_name[(k, e["gt_name"])] = e
    keys = [("peak_pelvis_v_up", "Peak vertical pelvis velocity (m/s)", 3),
            ("duration_s", "Duration (s)", 2),
            ("min_hip", "Minimum hip angle ($^\\circ$)", 1),
            ("min_knee", "Minimum knee angle ($^\\circ$)", 1),
            ("max_leanAP", "Maximum forward trunk lean ($^\\circ$)", 1)]
    lines = ["\\begin{tabular}{llccccc}", "\\toprule",
             "Segmentation & Biomarker & Matched events & $r$ & Bias (auto $-$ manual) & "
             "Median $|\\Delta|$ & Window tIoU (mean) \\\\", "\\midrule"]
    for src, sname in (("ntu", "NTU (pose-based)"), ("rule", "RULE (boundary rule)")):
        first = True
        pairs_all = []
        n_pred = 0
        for label, subs in ev[src].items():
            for k, e in subs.items():
                m = e.get("matched_gt")
                if m not in TUG_TRANS or (k, m) not in gt_by_name:
                    continue
                pairs_all.append((k, e, gt_by_name[(k, m)]))
        n_pred = sum(1 for subs in ev[src].values() for e in subs.values() if e.get("matched_gt") in TUG_TRANS
                     or e.get("matched_gt") is None)
        macro(f"agree{src}NPred", str(n_pred))
        macro(f"agree{src}NMatched", str(len(pairs_all)))
        macro(f"agree{src}NMatchedStroke", str(sum(1 for k, _, _ in pairs_all if coh[k] == "stroke")))
        macro(f"agree{src}MeanIou", f"{np.mean([e['iou'] for _, e, _ in pairs_all]):.2f}")
        for key, kname, nd in keys:
            a, b = [], []
            for k, e, g in pairs_all:
                va, vb = e["scalars"].get(key), g["scalars"].get(key)
                if va is None or vb is None or not (np.isfinite(va) and np.isfinite(vb)):
                    continue
                if key == "peak_pelvis_v_up":
                    va, vb = abs(va), abs(vb)
                a.append(va)
                b.append(vb)
            a, b = np.asarray(a), np.asarray(b)
            r = stats.pearsonr(a, b)[0]
            diff = a - b
            lab = sname if first else ""
            first = False
            lines.append(f"{lab} & {kname} & {len(a)} & {r:.2f} & {np.mean(diff):+.{nd}f} $\\pm$ "
                         f"{np.std(diff, ddof=1):.{nd}f} & {np.median(np.abs(diff)):.{nd}f} & "
                         f"{np.mean([e['iou'] for _, e, _ in pairs_all]):.2f} \\\\")
            sk = key.replace("_", "")
            macro(f"agree{src}{sk}R", f"{r:.2f}")
            macro(f"agree{src}{sk}Bias", f"{np.mean(diff):+.{nd}f}")
            macro(f"agree{src}{sk}Mad", f"{np.median(np.abs(diff)):.{nd}f}")
            macro(f"agree{src}{sk}N", str(len(a)))
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    open(os.path.join(OUT, f"tab_bio_agreement{KIN['sfx']}.tex"), "w").write("\n".join(lines) + "\n")

    # GT-window anchor check from the diagnostic csv (TUG transitions, reported roster)
    rows = read_csv(KIN["offset"])
    rows = [r for r in rows if r["gt_name"] in TUG_TRANS and in_roster(r["subject_key"])
            and event_ok(r["subject_key"], r["gt_name"])]
    inside = [int(r["extremum_inside_gt_window"]) for r in rows]
    off = [abs(int(r["offset_from_gt_centre_frames"])) for r in rows]
    macro("anchorCheckN", str(len(rows)))
    macro("anchorInsidePct", pct(np.mean(inside), 0))
    macro("anchorOffFiftyPct", pct(np.mean([o >= 50 for o in off]), 0))
    macro("anchorMedianOffsetFrames", f"{int(np.median([int(r['offset_from_gt_centre_frames']) for r in rows]))}")

# --------------------------------------------------------------------------- #
# 6. vertical-axis test (2026-09-16), oracle ceiling and keypoint check (2026-09-21): numbers for the prose
# --------------------------------------------------------------------------- #
def _side_groups(summary):
    return {k: v for k, v in summary.items() if k.endswith(" chd") or k.endswith("single001")}


def _high_groups(summary):
    return {k: v for k, v in summary.items() if k.endswith(" adt")}


def vertical_macros():
    """Camera pitch, level checks and depth-noise numbers of the IMU test, side view vs high-angle view."""
    lv = json.load(open(os.path.join(OUT, "vertical_levels.json")))
    side_rows = [r for r in lv["rows"] if r["view"] in ("chd", "single001")]
    high_rows = [r for r in lv["rows"] if r["view"] == "adt"]
    macro("vtSidePitchMin", f"{min(r['angle_imu_vs_camera'] for r in side_rows):.0f}")
    macro("vtSidePitchMax", f"{max(r['angle_imu_vs_camera'] for r in side_rows):.0f}")
    macro("vtHighPitchMin", f"{min(r['angle_imu_vs_camera'] for r in high_rows):.0f}")
    macro("vtHighPitchMax", f"{max(r['angle_imu_vs_camera'] for r in high_rows):.0f}")
    sg, hg = _side_groups(lv["summary"]), _high_groups(lv["summary"])
    side_level = max(abs(g["imu"][k]["median"]) for g in sg.values() for k in ("path_out", "path_back", "trunk"))
    high_path = [abs(g["imu"][k]["median"]) for g in hg.values() for k in ("path_out", "path_back")]
    high_trunk = [abs(g["imu"]["trunk"]["median"]) for g in hg.values()]
    high_trunk_cal = [abs(g["calibration"]["trunk"]["median"]) for g in hg.values()]
    macro("vtSideLevelMax", f"{side_level:.0f}")
    macro("vtHighPathMin", f"{min(high_path):.0f}")
    macro("vtHighPathMax", f"{max(high_path):.0f}")
    macro("vtHighTrunkMin", f"{min(high_trunk):.0f}")
    macro("vtHighTrunkMax", f"{max(high_trunk):.0f}")
    macro("vtHighTrunkCalibMin", f"{min(high_trunk_cal):.0f}")
    macro("vtHighTrunkCalibMax", f"{max(high_trunk_cal):.0f}")
    vd = json.load(open(os.path.join(OUT, "vertical_velocity_diag.json")))["summary"]
    sg, hg = _side_groups(vd), _high_groups(vd)
    macro("vtDepthJitterMin", f"{min(g['jitter_z'] for g in vd.values()):.2f}")
    macro("vtDepthJitterMax", f"{max(g['jitter_z'] for g in vd.values()):.2f}")
    macro("vtImageJitterMax", f"{max(max(g['jitter_x'], g['jitter_y']) for g in vd.values()):.2f}")
    macro("vtHighDepthShareMin", f"{min(g['uz_imu'] for g in hg.values()):.2f}")
    macro("vtHighDepthShareMax", f"{max(g['uz_imu'] for g in hg.values()):.2f}")
    macro("vtSideDepthShareMin", f"{min(g['uz_imu'] for g in sg.values()):.2f}")
    macro("vtSideDepthShareMax", f"{max(g['uz_imu'] for g in sg.values()):.2f}")
    macro("vtCalibDepthShare", f"{st.median(g['uz_calibration'] for g in vd.values()):.2f}")
    vc = json.load(open(os.path.join(OUT, "vertical_compare.json")))

    def headline(block, name):
        for h in vc[block]["headline"]:
            if h["macro"] == name:
                return h
        return None
    for block, tag in (("high-angle (14 patients)", "High"), ("side view (17 patients)", "Side")):
        for mk, short in (("bioSitToStandTwopeakpelvisvupH", "RisePeakH"), ("bioSitToStandTwopeakpelvisvupS", "RisePeakS"),
                          ("bioStandToSitThreepeakpelvisvupH", "SitPeakH"), ("bioStandToSitThreepeakpelvisvupS", "SitPeakS"),
                          ("anchorInsidePct", "AnchorInside")):
            h = headline(block, mk)
            if h is not None:
                macro(f"vt{tag}{short}Calib", str(h["calibration"]))
                macro(f"vt{tag}{short}Imu", str(h["imu"]))
        vel = [headline(block, m) for m in ("bioSitToStandTwopeakpelvisvupH", "bioSitToStandTwopeakpelvisvupS",
                                            "bioStandToSitThreepeakpelvisvupH", "bioStandToSitThreepeakpelvisvupS")]
        lean = [headline(block, m) for m in ("bioSitToStandTwomaxleanAPH", "bioSitToStandTwomaxleanAPS",
                                             "bioStandToSitThreemaxleanAPH", "bioStandToSitThreemaxleanAPS")]
        dv = [abs(float(h["imu"]) - float(h["calibration"])) for h in vel if h]
        dl = [abs(float(h["imu"]) - float(h["calibration"])) for h in lean if h]
        macro(f"vt{tag}MaxVelChange", f"{max(dv):.2f}" if dv else "--")
        macro(f"vt{tag}MaxLeanChange", f"{max(dl):.0f}" if dl else "--")
    hp = headline("high-angle (14 patients)", "bioSitToStandTwopeakpelvisvupH")
    if hp:
        macro("vtHighRisePeakIncreasePct", f"{100 * (float(hp['imu']) / float(hp['calibration']) - 1):.0f}")


def low_iou_macros():
    """The side-view stroke video with the loosest tracked box and its TUG walk recall (Discussion)."""
    bq = {r["video_id"]: float(r["mIoU"]) for r in read_csv(os.path.join(STROKE_SUB, "box_quality.csv"))
          if "_chd" in r["video_id"]}
    pv = json.load(open(os.path.join(OUT, "tug_scores.json")))["cohorts"]["stroke"]["per_video_T"]
    wr = {r["video"]: r["walk_recall"] for r in pv}
    vid = min(bq, key=bq.get)
    macro("lowIouVideoIou", f"{bq[vid]:.2f}")
    macro("lowIouVideoWalkR", fmt(wr.get(vid), 2))
    macro("lowIouVideoPatient", str(int(vid.split("patient")[1][:3])))


def oracle_macros():
    """Gold-box ceiling of the walking stage on window T (tables/gtbox_oracle_T.json, Linux box); optional."""
    p = os.path.join(OUT, "gtbox_oracle_T.json")
    if not os.path.exists(p):
        print("  (no gtbox_oracle_T.json yet: oracle macros set to '--')")
        for k in ("oracleNVideos", "oracleWalkRGoldHealthy", "oracleWalkRTrackedHealthy", "oracleWalkRDeltaHealthy",
                  "oracleUnpredGoldPct", "oracleUnpredTrackedPct", "oracleMissRecoveredPct", "oracleGapFrames",
                  "oracleGapFramesPerVideo", "oracleGapSecondsPerVideo", "oracleMislabelledGoldPct",
                  "oracleMislabelledTrackedPct"):
            macro(k, "--")
        return
    d = json.load(open(p))
    macro("oracleNVideos", str(d["n_videos_oracle"]))
    macro("oracleWalkRGoldHealthy", fmt(d["walk_recall_gold"]))
    macro("oracleWalkRTrackedHealthy", fmt(d["walk_recall_tracked"]))
    macro("oracleWalkRDeltaHealthy", f"{d['walk_recall_gold'] - d['walk_recall_tracked']:+.3f}")
    macro("oracleUnpredGoldPct", fmt(d.get("pct_unpredicted_gold"), 1))
    macro("oracleUnpredTrackedPct", fmt(d.get("pct_unpredicted_tracked"), 1))
    miss_t, miss_g = 1 - d["walk_recall_tracked"], 1 - d["walk_recall_gold"]
    macro("oracleMissRecoveredPct", f"{100 * (miss_t - miss_g) / miss_t:.0f}" if miss_t > 0 else "--")
    # the gap in frames: inside window T every reference frame is a walking frame, so the recall denominator is the
    # evaluated frame count; unpredicted frames (no class reached the vote threshold) count as misses in the scorer
    gap = (d["walk_recall_gold"] - d["walk_recall_tracked"]) * d["n_eval_frames_oracle"]
    macro("oracleGapFrames", f"{gap:.0f}")
    macro("oracleGapFramesPerVideo", f"{gap / d['n_videos_oracle']:.0f}")
    macro("oracleGapSecondsPerVideo", f"{gap / d['n_videos_oracle'] / FPS:.2f}")
    macro("oracleMislabelledGoldPct", f"{100 * miss_g - d['pct_unpredicted_gold']:.1f}")
    macro("oracleMislabelledTrackedPct", f"{100 * miss_t - d['pct_unpredicted_tracked']:.1f}")


def keypoint_macros():
    """Keypoint-in-gold-box check of the HRNet skeletons (tables/keypoint_box_check.json, Linux box); optional."""
    p = os.path.join(OUT, "keypoint_box_check.json")
    if not os.path.exists(p):
        print("  (no keypoint_box_check.json yet: keypoint macros skipped)")
        return
    d = json.load(open(p))
    for coh, tag in (("healthy", "Healthy"), ("stroke", "Stroke")):
        s = d["summary"][coh]
        rows = [r for r in d["rows"] if r["cohort"] == coh]
        macro(f"kpN{tag}", str(s["n_videos"]))
        macro(f"kpFlagged{tag}", str(s["n_flagged"]))
        macro(f"kpOkMinTug{tag}", pct(s["tug_frac_frames_ok"]["min"], 0))
        macro(f"kpOkMedianTug{tag}", pct(s["tug_frac_frames_ok"]["median"], 0))
        macro(f"kpTherapistMaxTug{tag}", pct(s["tug_frac_frames_therapist"]["max"], 1))
        macro(f"kpTherapistOverFive{tag}", str(s["n_videos_therapist_over_5pct_tug"]))
        macro(f"kpOkBelowNinety{tag}", str(s["n_videos_ok_below_90pct_tug"]))
        if s["n_flagged"]:
            macro(f"kpOkMinTugFlagged{tag}", pct(s["tug_frac_frames_ok_flagged"]["min"], 0))
            macro(f"kpTherapistMaxTugFlagged{tag}", pct(s["tug_frac_frames_therapist_flagged"]["max"], 1))
        allf = [r["all_frames"]["frac_frames_ok"] for r in rows if r["all_frames"]["frac_frames_ok"] is not None]
        macro(f"kpOkMinAll{tag}", pct(min(allf), 0) if allf else "--")
    flagged = sorted(int(v.split("patient")[1][:3]) for v in d["summary"]["stroke"]["flagged"])
    macro("kpFlaggedStrokeList", ", ".join(str(x) for x in flagged))
    # supplementary table: one row per stroke side-view video
    lines = ["\\begin{tabular}{lccccc}", "\\toprule",
             "Patient & Box mIoU & TUG frames posed & Skeleton centroid in the participant's box & "
             "Skeleton centroid on the therapist & Keypoints inside the participant's box (mean fraction) \\\\", "\\midrule"]
    for r in sorted((r for r in d["rows"] if r["cohort"] == "stroke"), key=lambda r: r["video_id"]):
        t = r["tug_window"]
        pid = int(r["video_id"].split("patient")[1][:3])
        flag = "$^\\dagger$" if r["flagged"] else ""
        lines.append(f"{pid}{flag} & {fmt(r['mIoU'])} & {t['n_frames']} & {pct(t['frac_frames_ok'], 1)}\\% & "
                     f"{pct(t['frac_frames_therapist'], 1)}\\% & {fmt(t['mean_inside'], 2)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(OUT, "tab_box_check.tex"), "w").write("\n".join(lines) + "\n")


NUMWORD = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "Seven", 8: "Eight", 9: "Nine",
           10: "Ten", 11: "Eleven", 12: "Twelve", 13: "Thirteen", 14: "Fourteen", 15: "Fifteen", 16: "Sixteen",
           17: "Seventeen"}     # macro names must be letters only


def table_lean_lr():
    """Supplement: lateral trunk lean of the patients with a documented lesion side, positive = the participant's
    right (the co-author's convention, 2026-09-23: left and right are always the participant's own, never re-signed
    towards the side of paresis); mean over the phase, peak to the right, peak to the left."""
    coh, ev = load_pkl_reported()
    gt = ev["gt"]
    events = [("sit2stand#2", "Rise", "Sit-to-stand"), ("stand2sit#3", "Sit", "Stand-to-sit")]
    lines = ["\\begin{tabular}{llcccccc}", "\\toprule",
             " & & \\multicolumn{3}{c}{TUG sit-to-stand} & \\multicolumn{3}{c}{TUG stand-to-sit} \\\\",
             "\\cmidrule(lr){3-5} \\cmidrule(lr){6-8}",
             "Participant & Lesion & Mean & Peak right & Peak left & Mean & Peak right & Peak left \\\\", "\\midrule"]
    n_pat = 0
    group_means = {(tag, les): [] for _, tag, _ in events for les in ("Right", "Left")}   # side of the lesion
    group_peaks = {(tag, les): [] for _, tag, _ in events for les in ("Right", "Left")}
    for pid, lesion in sorted(tc.LESION_SIDE.items()):
        les_side = tc.LESION[pid]["side"].capitalize()
        key = f"stroke_{pid}"
        if key not in coh:
            continue
        cells = []
        for label, tag, _ in events:
            e = gt[label].get(key)
            if e is None:
                cells += ["--", "--", "--"]
                continue
            x = np.asarray(e["signals"]["leanLR"], float)          # + = participant's right, as everywhere
            x = x[np.isfinite(x)]
            cells += [f"${np.mean(x):+.0f}$", f"${np.max(x):+.0f}$", f"${-np.min(x):+.0f}$"]
            sk = f"leanLR{tag}P{NUMWORD[int(pid[-3:])]}"
            macro(f"{sk}Mean", f"{np.mean(x):+.0f}")
            macro(f"{sk}PeakRight", f"{np.max(x):+.0f}")
            macro(f"{sk}PeakLeft", f"{-np.min(x):+.0f}")
            group_means[(tag, les_side)].append(float(np.mean(x)))
            group_peaks[(tag, les_side)].append((float(np.max(x)), float(-np.min(x))))
        lines.append(f"Patient {int(pid[-3:])} & {lesion} & " + " & ".join(cells) + " \\\\")
        n_pat += 1
    macro("leanLRPatients", str(n_pat))
    for (tag, les), vals in group_means.items():
        if vals:
            macro(f"leanLR{tag}{les}N", str(len(vals)))
            macro(f"leanLR{tag}{les}MeanMin", f"{min(vals):+.0f}")
            macro(f"leanLR{tag}{les}MeanMax", f"{max(vals):+.0f}")
            macro(f"leanLR{tag}{les}MeanMean", f"{np.mean(vals):+.0f}")
            macro(f"leanLR{tag}{les}PeakRightMax", f"{max(t for t, _ in group_peaks[(tag, les)]):.0f}")
            macro(f"leanLR{tag}{les}PeakLeftMax", f"{max(a for _, a in group_peaks[(tag, les)]):.0f}")
    # controls: no paretic side, so the magnitude only (mean |lean| and peak |lean| over the event)
    cells = []
    for label, tag, _ in events:
        means, peaks = [], []
        for k, e in gt[label].items():
            if coh[k] != "healthy":
                continue
            x = np.asarray(e["signals"]["leanLR"], float)
            x = x[np.isfinite(x)]
            if len(x):
                means.append(np.mean(np.abs(x)))
                peaks.append(np.max(np.abs(x)))
        cells += [f"{np.mean(means):.0f} $\\pm$ {np.std(means, ddof=1):.0f}",
                  f"{np.mean(peaks):.0f} $\\pm$ {np.std(peaks, ddof=1):.0f} ({len(peaks)})", "--"]
        macro(f"leanLR{tag}ControlMeanAbs", f"{np.mean(means):.0f}")
        macro(f"leanLR{tag}ControlPeakAbs", f"{np.mean(peaks):.0f}")
        macro(f"leanLR{tag}ControlPeakAbsSD", f"{np.std(peaks, ddof=1):.0f}")
        macro(f"leanLR{tag}ControlN", str(len(peaks)))
    lines.append("\\midrule")
    lines.append("Controls (mean $\\pm$ SD, $n$): $|$lean$|$ & -- & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(OUT, f"tab_lean_lr{KIN['sfx']}.tex"), "w").write("\n".join(lines) + "\n")


CASE_PATIENTS = {"patient005": "Five", "patient004": "Four"}    # the two example patients


def case_macros():
    """Numbers quoted in the per-case prose (fig_cases): the two example patients, TUG rise and sit-down."""
    coh, ev = load_pkl_reported()
    gt = ev["gt"]
    for pid, word in CASE_PATIENTS.items():
        key = f"stroke_{pid}"
        for label, tag in (("sit2stand#2", "Rise"), ("stand2sit#3", "Sit")):
            e = gt[label].get(key)
            if e is None:
                continue
            sc, sig, pre = e["scalars"], e["signals"], f"caseP{word}{tag}"
            macro(pre + "Dur", f"{sc['duration_s']:.1f}")
            macro(pre + "PeakVup", f"{abs(sc['peak_pelvis_v_up']):.2f}")
            macro(pre + "MinKnee", f"{sc['min_knee']:.0f}")
            macro(pre + "MinHip", f"{sc['min_hip']:.0f}")
            macro(pre + "MaxLeanAP", f"{sc['max_leanAP']:.0f}")
            lr = np.asarray(sig["leanLR"], float)
            lr = lr[np.isfinite(lr)]
            macro(pre + "MeanLeanLR", f"{np.mean(lr):+.0f}")
            macro(pre + "MaxAbsLeanLR", f"{np.max(np.abs(lr)):.0f}")
            k = np.asarray(sig["kneeMean"], float)
            k = k[np.isfinite(k)]
            macro(pre + "StartKnee", f"{k[0]:.0f}")
            macro(pre + "EndKnee", f"{k[-1]:.0f}")
            a = int(e["anchors"]["pelvis_v_up_peak"])
            ap = np.asarray(sig["leanAP"], float)
            if np.isfinite(ap).any():
                macro(pre + "MaxLeanAPTime", f"{(int(np.nanargmax(ap)) - a) / FPS:+.1f}")
    for label, tag in (("sit2stand#2", "Rise"), ("stand2sit#3", "Sit")):
        h = [e for k, e in gt[label].items() if coh[k] == "healthy"]
        ks = [np.asarray(e["signals"]["kneeMean"], float) for e in h]
        ks = [k[np.isfinite(k)] for k in ks if np.isfinite(k).any()]
        macro(f"caseControl{tag}StartKnee", f"{np.mean([k[0] for k in ks]):.0f}")
        macro(f"caseControl{tag}EndKnee", f"{np.mean([k[-1] for k in ks]):.0f}")


def per_subject_csv():
    """Supplementary data: every phase scalar of every reported subject and annotated TUG event."""
    coh, ev = load_pkl_reported()
    gt = ev["gt"]
    keys = ["duration_s", "peak_pelvis_v_up", "min_hip", "min_knee", "max_leanAP", "max_trunk_com_speed",
            "total_shoulder_rot", "max_abs_shoulder_headvel", "time_to_170deg_s"]
    with open(os.path.join(OUT, "per_subject_scalars.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["subject", "cohort", "lesion_side", "event", "phase", "start_f", "end_f", "mean_leanLR_right_pos"] + keys)
        for label, _, _ in EVENTS:
            for k, e in sorted(gt[label].items()):
                lr = np.asarray(e["signals"]["leanLR"], float)
                lr = lr[np.isfinite(lr)]
                w.writerow([k, coh[k], tc.LESION.get(k.replace("stroke_", ""), {}).get("label", ""), label, e["gt_name"], e["start_f"], e["end_f"],
                            f"{np.mean(lr):.2f}" if len(lr) else ""] +
                           [("" if e["scalars"].get(x) is None else f"{e['scalars'][x]:.4f}") for x in keys])


# --------------------------------------------------------------------------- #
# 7. Revised manuscript (npj Digital Medicine draft, 2026-10-12): the turn detector against the annotated turns,
#    automatic versus manual anchors, the phase durations, single patients and the deviation profile. The numbers
#    that were process data in manuscript_v1011/manuscript_tex_v1011/data (data/scripts/outline_analyses.py,
#    extra_case_checks.py, case_facts.py) are regenerated here with the same definitions. Manuscript setting only.
# --------------------------------------------------------------------------- #
TUG_PH = ["sit2standTUG", "walkTUG", "turn01TUG", "walk02TUG", "turn02TUG", "stand2sitTUG"]
PH_NAME = {"sit2standTUG": "Sit-to-stand", "walkTUG": "Walk out", "turn01TUG": "First turn",
           "walk02TUG": "Walk back", "turn02TUG": "Second turn", "stand2sitTUG": "Stand-to-sit"}
PH_WORD = {"sit2standTUG": "Rise", "walkTUG": "WalkOut", "turn01TUG": "FirstTurn", "walk02TUG": "WalkBack",
           "turn02TUG": "SecondTurn", "stand2sitTUG": "SitDown"}
TRANS_EV = [("sit2stand#2", "sit2standTUG", 1.0, "Rise"), ("stand2sit#3", "stand2sitTUG", -1.0, "SitDown")]
ANCHOR_SCALARS = [("peak_pelvis_v_up", "PeakV", "Peak vertical pelvis velocity (m/s)", 2),
                  ("min_hip", "MinHip", "Minimum hip angle ($^\\circ$)", 1),
                  ("min_knee", "MinKnee", "Minimum knee angle ($^\\circ$)", 1),
                  ("max_leanAP", "MaxLean", "Maximum forward trunk lean ($^\\circ$)", 1)]
# values left out of every analysis (user, 2026-11-04: out-of-range values are dropped, without a note in the text;
# the annotations stay as they are): (subject, TUG phase) drops the annotated duration and the parts of it before the
# anchor; (subject, profile biomarker) drops that cell of the deviation profile
EXCLUDED_VALUES = {("session1_subject004", "sit2standTUG"),     # longer than its whole stopwatch TUG
                   ("stroke_patient012", "turn02TUG"),            # a few frames, implausibly short turn
                   ("stroke_patient007", "turn2_peak_headvel"),   # implausible: a few-frame jump of the shoulder heading
                   # 2026-12-02 (user: exclude implausible control values caused by pose glitches; the participant stays)
                   ("session2_subject002", "turn1_peak_headvel"),  # implausible: pose root depth jump nearby
                   ("session1_subject006", "turn2_peak_headvel"),  # implausible: joint jumps in the turn
                   ("session1_subject006", "sitdown_min_knee"),    # the pose shows no sit-down inside the annotated window
                   ("session1_subject006", "sitdown_min_hip"),     # (only a few-frame jump)
                   ("session1_subject006", "sitdown_fast"),        # the frames of that jump
                   ("session1_subject006", "stand2sit#3:max_trunk_com_speed"),  # implausible (event scalar, archived table)
                   ("session2_subject002", "peak_swing_speed_m_s")}  # implausible: from the depth jump above (checks/extra_gait_swing.py)
# the profile measures that are one event scalar: an excluded profile value leaves the event tables too (tab_bio_group)
PROFILE_SCALAR = {f"{t}_{m}": (label, m) for t, label in (("rise", "sit2stand#2"), ("sitdown", "stand2sit#3"))
                  for m in ("min_knee", "min_hip", "max_leanAP")}
PROFILE_SCALAR.update({"rise_peak_v": ("sit2stand#2", "peak_pelvis_v_up"),
                       "sitdown_peak_v": ("stand2sit#3", "peak_pelvis_v_up"),
                       "turn1_peak_headvel": ("turn#2", "max_abs_shoulder_headvel"),
                       "turn2_peak_headvel": ("turn#3", "max_abs_shoulder_headvel")})


def scalar_excluded(k, label, key):
    """True when the event scalar of subject k is in EXCLUDED_VALUES (directly, or as the profile measure it is)."""
    return (k, f"{label}:{key}") in EXCLUDED_VALUES or any(
        (k, m) in EXCLUDED_VALUES for m, lk in PROFILE_SCALAR.items() if lk == (label, key))


PROSE_SCALAR = {"peak_pelvis_v_up": "peak vertical pelvis velocity", "min_hip": "minimum hip angle",
                "min_knee": "minimum knee angle", "max_leanAP": "maximum forward trunk lean"}
CASES = {4: "Four", 10: "Ten"}         # the two case patients, decision of 2026-10-12
FAST_FRAC = 0.2                        # fast phase: vertical pelvis velocity >= 20 % of its peak, around the anchor
NEW = set()                            # the macros of this section (checked against the builders above)


def nmacro(name, value):
    """A macro of section 7; its name must not be taken by an earlier builder."""
    assert name not in MACROS or name in NEW, f"macro name already used: {name}"
    NEW.add(name)
    macro(name, value)


def _join_words(xs):
    """['a', 'b', 'c'] -> 'a, b and c'."""
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def p_rel(p):
    """p for the prose, inside math, with its relation sign: '= 0.009', '< 0.001' (below 0.001)."""
    return "< 0.001" if p < 0.001 else f"= {p:.3f}"


def p_tab(p):
    """p for the tables: '$<$0.001' below 0.001, else 3 dp."""
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def _welch(a, b):
    """Welch t-test of b against a (b - a): t, df, two-sided p, mean difference and its 95 % CI."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb, na, nb = a.var(ddof=1), b.var(ddof=1), len(a), len(b)
    se = np.sqrt(va / na + vb / nb)
    t = (b.mean() - a.mean()) / se
    df = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    q, d = stats.t.ppf(0.975, df), b.mean() - a.mean()
    return dict(t=t, df=df, p=2 * stats.t.sf(abs(t), df), diff=d, lo=d - q * se, hi=d + q * se)


def _hedges(a, b):
    """Hedges' g of b against a, with the large-sample 95 % CI of Hedges and Olkin."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    g = (1 - 3 / (4 * (na + nb) - 9)) * (b.mean() - a.mean()) / sp
    se = np.sqrt((na + nb) / (na * nb) + g ** 2 / (2 * (na + nb)))
    return g, g - 1.96 * se, g + 1.96 * se


def _holm(p):
    p = np.asarray(p, float)
    adj, run = np.empty(len(p)), 0.0
    for rank, i in enumerate(np.argsort(p)):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def _finite(x):
    return np.asarray([v for v in x if v is not None and np.isfinite(v)], float)


def _compare(h, s):
    """Controls against patients (patients minus controls): Welch t-test (primary), Hedges' g, Mann-Whitney U,
    AUROC and, for positive values, the Welch t-test on the log scale with the ratio of geometric means."""
    h, s = _finite(h), _finite(s)
    r = dict(n_h=len(h), n_s=len(s))
    if len(h) < 3 or len(s) < 3:
        return r
    w = _welch(h, s)
    g, glo, ghi = _hedges(h, s)
    u = stats.mannwhitneyu(s, h, alternative="two-sided")
    auc = u.statistic / (len(s) * len(h))
    r.update(mean_h=h.mean(), sd_h=h.std(ddof=1), mean_s=s.mean(), sd_s=s.std(ddof=1), median_h=np.median(h),
             median_s=np.median(s), t=w["t"], df=w["df"], p=w["p"], diff=w["diff"], diff_lo=w["lo"],
             diff_hi=w["hi"], g=g, g_lo=glo, g_hi=ghi, p_mwu=u.pvalue, auroc=max(auc, 1 - auc))
    if np.all(h > 0) and np.all(s > 0):
        wl = _welch(np.log(h), np.log(s))
        r.update(p_log=wl["p"], gmr=np.exp(wl["diff"]), gmr_lo=np.exp(wl["lo"]), gmr_hi=np.exp(wl["hi"]))
    return r


def _age_adjusted(rows):
    """[(is_patient, age, value)] -> least squares of log(value) on group (patient = 1) and age (years) with HC3
    standard errors: the age-adjusted ratio of geometric means (patients / controls) and the ratio per 10 years of
    age, with 95 % CIs and two-sided t-based p-values (df = n - 3)."""
    rows = [(bool(g), float(a), float(v)) for g, a, v in rows if a is not None and v is not None and v > 0]
    X = np.array([[1.0, float(g), a] for g, a, _ in rows])
    y = np.log([v for _, _, v in rows])
    XtX = np.linalg.inv(X.T @ X)
    b = XtX @ X.T @ y
    e = y - X @ b
    h = np.einsum("ij,jk,ik->i", X, XtX, X)
    V = XtX @ ((X.T * (e / (1 - h)) ** 2) @ X) @ XtX
    se = np.sqrt(np.diag(V))
    df = len(y) - X.shape[1]
    q = stats.t.ppf(0.975, df)
    p = 2 * stats.t.sf(np.abs(b / se), df)
    return dict(n_h=sum(not g for g, _, _ in rows), n_s=sum(g for g, _, _ in rows), df=df,
                gmr=np.exp(b[1]), gmr_lo=np.exp(b[1] - q * se[1]), gmr_hi=np.exp(b[1] + q * se[1]), p=p[1],
                age10=np.exp(10 * b[2]), age10_lo=np.exp(10 * (b[2] - q * se[2])),
                age10_hi=np.exp(10 * (b[2] + q * se[2])), p_age=p[2])


def _auroc_ci(h, s, n=5000, seed=20261104):
    """Stratified bootstrap 95 % CI of the AUROC (patients above controls): each group resampled with replacement."""
    h, s = _finite(h), _finite(s)
    rng = np.random.default_rng(seed)

    def auc(a, b):
        return stats.mannwhitneyu(b, a, alternative="two-sided").statistic / (len(a) * len(b))
    b = [auc(rng.choice(h, len(h)), rng.choice(s, len(s))) for _ in range(n)]
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def _delong_paired(h, s):
    """DeLong's test of two AUROCs (patients above controls) measured on the same participants: h and s hold one
    (x, y) pair per control and per patient. Two-sided p-value of AUROC(x) - AUROC(y)."""
    h, s = np.asarray(h, float), np.asarray(s, float)

    def comps(hv, sv):
        v10 = np.array([np.mean((x > hv) + 0.5 * (x == hv)) for x in sv])
        v01 = np.array([np.mean((sv > y) + 0.5 * (sv == y)) for y in hv])
        return v10, v01
    a10, a01 = comps(h[:, 0], s[:, 0])
    b10, b01 = comps(h[:, 1], s[:, 1])
    s10, s01 = np.cov(np.vstack([a10, b10])), np.cov(np.vstack([a01, b01]))
    var = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / len(s) + (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / len(h)
    return float(2 * stats.norm.sf(abs(a10.mean() - b10.mean()) / np.sqrt(var)))


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else float(x)
    return x


def _clinical():
    """Subject key (pickle convention) -> cohort, age, stopwatch TUG time and the six annotated TUG phase durations
    ((stop - start + 1) / fps) from the annotation sheets."""
    out = {}
    for path, cohort in ((GT_HEALTHY, "healthy"), (GT_STROKE, "stroke")):
        for r in read_csv(path):
            sub = r["subject###"].strip()
            key = f'{r["Date"].strip()}_{sub}' if cohort == "healthy" else f"stroke_{sub}"
            d = dict(cohort=cohort, age=row_age(r), tug=num(r.get("TUG (s)")))
            for p in TUG_PH:
                a, b = num(r.get(p + "_start")), num(r.get(p + "_stop"))
                d[p] = (b - a + 1) / FPS if (a is not None and b is not None and a > 0 and b >= a) else None
                if (key, p) in EXCLUDED_VALUES:
                    d[p] = None
            out[key] = d
    return out


def _rosters(clin):
    """The recordings of the segmentation scores and the phase durations (window-T roster): 52 + 17."""
    h = [k for k, d in clin.items() if d["cohort"] == "healthy" and k not in tc.EXCLUDED["healthy"]]
    s = [k for k, d in clin.items() if d["cohort"] == "stroke"]
    return h, s


def _sval(e, key):
    v = e["scalars"].get(key)
    if v is None or not np.isfinite(v):
        return np.nan
    return abs(v) if key == "peak_pelvis_v_up" else float(v)


def _fast_phase(e, sign, frac=FAST_FRAC):
    """Fast phase of a transition event: the frames around the anchor in which the vertical pelvis velocity (upward
    for the rise, downward for the sit-down) stays at or above frac x its peak. Local indices i..j (inclusive)."""
    v = sign * np.asarray(e["signals"]["pelvis_v_up"], float)
    a = int(e["anchors"]["pelvis_v_up_peak"])
    if not (0 <= a < len(v)) or not np.isfinite(v[a]) or v[a] <= 0:
        return None
    thr = frac * v[a]
    i = j = a
    while i - 1 >= 0 and np.isfinite(v[i - 1]) and v[i - 1] >= thr:
        i -= 1
    while j + 1 < len(v) and np.isfinite(v[j + 1]) and v[j + 1] >= thr:
        j += 1
    return dict(dur=(j - i + 1) / FPS, i=i, j=j, a=a, n=len(v), clipped=bool(i == 0 or j == len(v) - 1))


def _best_auto(ev, src, gt_name):
    """Subject -> the detected window of src matched to the annotated phase gt_name with the largest tIoU."""
    best = {}
    for subs in ev[src].values():
        for k, e in subs.items():
            if e.get("matched_gt") == gt_name and (k not in best or e["iou"] > best[k]["iou"]):
                best[k] = e
    return best


def _key_of_video(vid):
    """Scorer video id -> pickle subject key."""
    if vid.startswith("remaining__"):
        return "stroke_" + vid.split("__")[1].split("_")[0]
    d, rest = vid.split("__")
    return f"{d}_{rest.split('_')[0]}"


CURVE_HALF_S = 4.0                     # anchored curves: +-4 s of whole-recording signal around each anchor
CURVE_CHANNELS = ("pelvis_v_up", "kneeL", "kneeR", "kneeMean", "leanAP", "leanLR", "shoulder_headvel")


def _signal_worker(job):
    """One recording, whole-recording signals of the side-view pose (biomarkers.compute_signals, IMU vertical):
    (1) the anchor (frame of the peak heading velocity) and the peak heading velocity of each detected turn
    interval, as biomarkers.interval_signals gives them for the annotated turns; (2) the anchored curves of the
    annotated events: +-CURVE_HALF_S of each channel around the event's anchor, heading signals multiplied by the
    direction of the turn, the cumulative rotation counted from the start of the annotated turn."""
    from threadpoolctl import threadpool_limits
    import biomarkers as bm
    key, pose_f, wu, intervals, events = job
    h = int(round(CURVE_HALF_S * FPS))
    with threadpool_limits(1):
        pose = np.load(pose_f).astype(np.float64)
        sig = bm.compute_signals(pose, bm.unit_vector(np.asarray(wu, float)), FPS)
        T = len(pose)
        turns = {}
        for tag, (s, e) in intervals.items():
            iv = bm.interval_signals(sig, "turn", s, min(e + 1, T), FPS)
            turns[tag] = dict(anchor_f=int(s + iv["anchors"]["pelvis_v_up_peak"]),
                              peak_headvel=float(iv["scalars"]["max_abs_shoulder_headvel"]))
        idx = None
        curves = {}
        for label, ev_ in events.items():
            A, a, d = ev_["anchor_f"], ev_["start_f"], ev_["direction"]
            idx = np.arange(A - h, A + h + 1)
            ok = (idx >= 0) & (idx < T)
            ch = {}
            for c in CURVE_CHANNELS:
                x = np.full(len(idx), np.nan)
                x[ok] = np.asarray(sig[c], float)[idx[ok]]
                ch[c] = x * d if (c == "shoulder_headvel" and d) else x
            if d:
                head = np.asarray(sig["_shoulder_head_deg"], float)
                x = np.full(len(idx), np.nan)
                x[ok] = (head[idx[ok]] - head[a]) * d
                ch["shoulder_rot"] = x
            curves[label] = dict(ev_, channels=ch)
    return key, turns, curves


def turn_detector_events():
    """The turn detector (turn_rot since 2026-10-14) on window T against the annotated first and second turn: every
    annotated turn bout gets the detected interval matched to it by the scorer's own functions (score_actions.pred_intervals and
    match_by_tiou, as collect_tug.py does for the per-phase scores), its tIoU, its duration and its anchor.
    The same pass over the pose writes the anchored whole-recording curves of the annotated events
    (tables/anchored_curves.pkl, the data behind the single-patient figures). Writes tables/turn_auto.json and
    returns its records."""
    import multiprocessing as mp
    os.environ.setdefault("MCT_GT_CSV", tc.COHORTS["healthy"]["gt_csv"])
    tc.scorer_path()
    import score_actions as sa
    sys.path.insert(0, os.path.join(XG, "transition_align_work"))
    import events as evm
    import extract_transitions as ex
    ex.set_view(VIEW)
    ex.set_vertical(VERTICAL)
    recs = []
    for cohort in tc.COHORTS:
        os.environ["MCT_GT_CSV"] = tc.COHORTS[cohort]["gt_csv"]
        ag = tc.register("T")
        gts, _ = tc.load_gts(cohort, ag.TAXONOMIES[tc.taxonomy_name("v2", "T")][0])
        pdir = os.path.join(tc.FINAL, cohort, "preds_T", TURN_DET)
        for vid, g in sorted(gts.items()):
            if g["gt_source"] != "native_chd":
                continue
            n = g["n_frames"]
            labels = tc.densify(json.load(open(os.path.join(pdir, f"{vid}.json"))), n, tc.ORDER_V2)
            keep = [g["labels"][f] in set(tc.ORDER_V2) for f in range(n)]
            bouts = [(iv["start_f"], iv["end_f"], iv["base"]) for iv in g["intervals"] if iv["cls"] == "turn"]
            preds = [(s, e) for s, e, _ in sa.pred_intervals(labels, keep, "turn")]
            pairs, _, _ = sa.match_by_tiou([b[:2] for b in bouts], preds)
            match = {bouts[gi][2]: (preds[pi], v) for gi, pi, v in pairs}
            for s, e, base in bouts:
                m = match.get(base)
                recs.append(dict(subject=_key_of_video(vid), cohort=cohort, video=vid, phase=base, gt=[s, e],
                                 gt_dur_s=(e - s + 1) / FPS, n_pred_in_video=len(preds),
                                 det=list(m[0]) if m else None, tiou=m[1] if m else None,
                                 found=bool(m and m[1] >= 0.3),
                                 det_dur_s=(m[0][1] - m[0][0] + 1) / FPS if m else None))
    # one pass over the pose of every subject: anchors of the matched intervals, anchored curves of the annotated events
    coh, ev = load_pkl_reported()
    gt_h, _ = evm.read_gt_csv(ex.GT_CSV_HEALTHY, ("Date", "subject###"))
    gt_s, _ = evm.read_gt_csv(ex.GT_CSV_STROKE, ("subject###",))
    calib = json.load(open(ex.CALIB))
    roster = {r[0]: r for r in ex.build_roster(gt_h, gt_s)}
    jobs = {}
    for key in sorted(coh):
        _, cohort, pose_f, _, _, sess = roster[key]
        wu, _ = ex.world_up_for(calib, pose_f, sess if cohort == "healthy" else None)
        events = {}
        for label, gt_name in (("sit2stand#2", "sit2standTUG"), ("stand2sit#3", "stand2sitTUG"),
                               ("turn#2", "turn01TUG"), ("turn#3", "turn02TUG")):
            e = ev["gt"][label].get(key)
            if e is None or e["gt_name"] != gt_name:
                continue
            events[label] = dict(anchor_f=int(e["start_f"] + e["anchors"]["pelvis_v_up_peak"]), start_f=int(e["start_f"]),
                                 end_f=int(e["end_f"]), direction=int(e["scalars"]["turn_direction"]), cohort=coh[key])
        jobs[key] = (key, pose_f, [float(x) for x in wu], {}, events)
    for r in recs:
        if r["det"] is not None:
            jobs[r["subject"]][3][r["phase"]] = tuple(r["det"])
    with mp.Pool(16) as pool:
        got = {k: (t, c) for k, t, c in pool.map(_signal_worker, list(jobs.values()))}
    for r in recs:
        a = got[r["subject"]][0].get(r["phase"]) if r["det"] else None
        r["det_anchor_f"] = a["anchor_f"] if a else None
        r["det_peak_headvel"] = a["peak_headvel"] if a else None
    with open(os.path.join(OUT, "anchored_curves.pkl"), "wb") as fh:
        pickle.dump(dict(fps=FPS, half_window_s=CURVE_HALF_S, pose_view=VIEW, vertical=VERTICAL,
                         note="whole-recording signals around the anchor of each annotated TUG event; heading signals "
                              "signed by the turn direction; shoulder_rot counted from the start of the annotated turn",
                         curves={(k, lab): v for k, (_, c) in got.items() for lab, v in c.items()}), fh)
    json.dump(_jsonable(dict(window="T", match="score_actions.match_by_tiou on window T; found = tIoU >= 0.3",
                             anchor="frame of the peak |heading velocity| inside the detected interval "
                                    "(biomarkers.interval_signals)", pose_view=VIEW, vertical=VERTICAL,
                             records=recs)), open(os.path.join(OUT, "turn_auto.json"), "w"), indent=1)
    print(f"  turn_auto.json: {len(recs)} annotated turns, {sum(r['found'] for r in recs)} found at tIoU >= 0.3")
    return recs


def _f(x, nd):
    return f"{x:.{nd}f}"


def _pm(m, sd, nd):
    return f"{m:.{nd}f} $\\pm$ {sd:.{nd}f}"


def automatic_versus_manual(turn_recs):
    """Automatic (NTU windows, turn detector) against manual phases: anchor frames, anchored scalars, the group
    test decisions, the anchor-to-anchor TUG time against the stopwatch, and the turn-detector durations and
    anchors. Writes tables/auto_vs_manual.json (data behind Fig. 2) and the macros."""
    coh, ev = load_pkl_reported()
    clin = _clinical()
    out = dict(anchor_pairs={}, scalar_pairs={}, group={}, examples={})
    man_ev, auto_ev = {}, {}
    same_decision, same_decision_all, n_dec = 0, 0, 0
    diff_all = {}                       # transition -> the anchored scalars whose decision differs from all annotated events
    for label, gt_name, sign, tag in TRANS_EV:
        man = {k: e for k, e in ev["gt"][label].items() if e["gt_name"] == gt_name}
        auto = _best_auto(ev, "ntu", gt_name)
        man_ev[gt_name], auto_ev[gt_name] = man, auto
        common = sorted(k for k in auto if k in man)
        diff = np.array([auto[k]["scalars"]["peak_pelvis_v_up_frame"] - man[k]["scalars"]["peak_pelvis_v_up_frame"]
                         for k in common])
        nmacro(f"auto{tag}NPairs", str(len(common)))
        nmacro(f"auto{tag}NPairsH", str(sum(coh[k] == "healthy" for k in common)))
        nmacro(f"auto{tag}NPairsS", str(sum(coh[k] == "stroke" for k in common)))
        nmacro(f"auto{tag}SameAnchor", str(int(np.sum(diff == 0))))
        nmacro(f"auto{tag}SameAnchorPct", f"{100 * np.mean(diff == 0):.0f}")
        nmacro(f"auto{tag}Tiou", f"{np.mean([auto[k]['iou'] for k in common]):.2f}")
        # the NTU window holds the whole annotated transition (Discussion, paragraph of Story 1; 2026-10-14)
        nmacro(f"auto{tag}ContainN", str(sum(auto[k]["start_f"] <= man[k]["start_f"] and
                                             auto[k]["end_f"] >= man[k]["end_f"] for k in common)))
        # the anchor with and without containment, and the pairs below tIoU 0.3 (every NTU window that overlaps the
        # annotated transition is paired; review of 2026-10-28)
        cont = {k for k in common if auto[k]["start_f"] <= man[k]["start_f"] and auto[k]["end_f"] >= man[k]["end_f"]}
        same = {k for k, d in zip(common, diff) if d == 0}
        assert cont <= same, "R2 says: the anchor coincided in every pair whose NTU window held the annotated transition"
        nmacro(f"auto{tag}NotContainN", str(len(common) - len(cont)))
        nmacro(f"auto{tag}NotContainSame", str(len(same - cont)))
        low = [k for k in common if auto[k]["iou"] < 0.3]
        nmacro(f"auto{tag}LowIouN", str(len(low)))
        nmacro(f"auto{tag}LowIouSame", str(sum(k in same for k in low)))
        nmacro(f"auto{tag}NManH", str(sum(coh[k] == "healthy" for k in man)))
        nmacro(f"auto{tag}NManS", str(sum(coh[k] == "stroke" for k in man)))
        out["anchor_pairs"][tag] = [dict(subject=k, cohort=coh[k], man_start=man[k]["start_f"], man_end=man[k]["end_f"],
                                         auto_start=auto[k]["start_f"], auto_end=auto[k]["end_f"], iou=auto[k]["iou"],
                                         man_anchor=man[k]["scalars"]["peak_pelvis_v_up_frame"],
                                         auto_anchor=auto[k]["scalars"]["peak_pelvis_v_up_frame"]) for k in common]
        hc = [k for k in common if coh[k] == "healthy"]
        sc = [k for k in common if coh[k] == "stroke"]
        for key, sk, sname, nd in ANCHOR_SCALARS + [("fast", "Fast", "Fast phase (s)", 2)]:
            def val(e):
                if key == "fast":
                    fp = _fast_phase(e, sign)
                    return fp["dur"] if fp else np.nan
                return _sval(e, key)
            x = np.array([val(man[k]) for k in common])
            y = np.array([val(auto[k]) for k in common])
            ok = np.isfinite(x) & np.isfinite(y)
            r = stats.pearsonr(x[ok], y[ok])[0]
            nmacro(f"auto{tag}{sk}R", f"{r:.2f}")
            nmacro(f"auto{tag}{sk}RThree", f"{r:.3f}")
            nmacro(f"auto{tag}{sk}IdentPct", f"{100 * np.mean(np.abs(x[ok] - y[ok]) < 1e-9):.0f}")
            nmacro(f"auto{tag}{sk}IdentN", str(int(np.sum(np.abs(x[ok] - y[ok]) < 1e-9))))
            nmacro(f"auto{tag}{sk}N", str(int(ok.sum())))
            out["scalar_pairs"][f"{tag}:{key}"] = dict(manual=x[ok].tolist(), auto=y[ok].tolist(),
                                                       cohort=[coh[k] for k, o in zip(common, ok) if o], r=r)
            if key == "fast":
                continue
            rows = {}
            for wtag, h, s in (("manual_all", [val(man[k]) for k in man if coh[k] == "healthy"],
                                [val(man[k]) for k in man if coh[k] == "stroke"]),
                               ("manual_found", [val(man[k]) for k in hc], [val(man[k]) for k in sc]),
                               ("auto", [val(auto[k]) for k in hc], [val(auto[k]) for k in sc])):
                rows[wtag] = _compare(h, s)
            out["group"][f"{tag}:{key}"] = dict(name=sname, **rows)
            dm, da = rows["manual_found"]["p"] < 0.05, rows["auto"]["p"] < 0.05
            same_decision += int(dm == da)
            same_decision_all += int((rows["manual_all"]["p"] < 0.05) == da)    # NTU windows against all annotated events
            if (rows["manual_all"]["p"] < 0.05) != da:
                diff_all.setdefault(tag, []).append(PROSE_SCALAR[key])
            n_dec += 1
            for wtag, w in (("ManAll", "manual_all"), ("ManFound", "manual_found"), ("Auto", "auto")):
                c = rows[w]
                nmacro(f"auto{tag}{sk}{wtag}H", f"{c['mean_h']:.{nd}f}")
                nmacro(f"auto{tag}{sk}{wtag}S", f"{c['mean_s']:.{nd}f}")
                nmacro(f"auto{tag}{sk}{wtag}P", p_rel(c["p"]))
                nmacro(f"auto{tag}{sk}{wtag}G", f"{c['g']:.2f}")
        # the knee timing (rise: anchor to 90 % extension; sit-down: 10 % flexion to anchor) is window-based: read in
        # the NTU window against the manual window for its agreement, not counted among the anchored scalars above
        def kt(e):
            v = _knee_time(e, tag)
            return np.nan if v is None else v
        kx = np.array([kt(man[k]) for k in common])
        ky = np.array([kt(auto[k]) for k in common])
        ok = np.isfinite(kx) & np.isfinite(ky)
        nmacro(f"auto{tag}KneeTimeR", f"{stats.pearsonr(kx[ok], ky[ok])[0]:.2f}")
        nmacro(f"auto{tag}KneeTimeN", str(int(ok.sum())))
        out["scalar_pairs"][f"{tag}:knee_time"] = dict(manual=kx[ok].tolist(), auto=ky[ok].tolist(),
                                                     cohort=[coh[k] for k, o in zip(common, ok) if o])
        kg = {}
        for wtag, arr in (("manual_found", kx), ("auto", ky)):
            kg[wtag] = _compare([arr[i] for i, k in enumerate(common) if coh[k] == "healthy"],
                                [arr[i] for i, k in enumerate(common) if coh[k] == "stroke"])
        out["group"][f"{tag}:knee_time"] = dict(name="Knee timing (s)", **kg)
        nmacro(f"auto{tag}KneeTimeManFoundP", p_rel(kg["manual_found"]["p"]))
        nmacro(f"auto{tag}KneeTimeAutoP", p_rel(kg["auto"]["p"]))
    nmacro("autoSameDecision", str(same_decision))
    nmacro("autoSameDecisionAll", str(same_decision_all))
    nmacro("autoNDecisions", str(n_dec))
    # the metrics whose decision differs (the Results name them; review of 2026-10-28)
    assert n_dec - same_decision_all == sum(len(v) for v in diff_all.values())
    nmacro("autoDiffDecisionList", " and ".join(
        f"the {_join_words(v)} of the {'sit-to-stand' if t == 'Rise' else 'stand-to-sit'}" for t, v in diff_all.items())
        or "none")
    # the anchor-to-anchor TUG time: rise anchor to sit-down anchor, manual windows and NTU windows (all subjects)
    core = {"manual": {}, "auto": {}}
    for k in coh:
        mr, ms = man_ev["sit2standTUG"].get(k), man_ev["stand2sitTUG"].get(k)
        if mr is not None and ms is not None:
            core["manual"][k] = (ms["scalars"]["peak_pelvis_v_up_frame"] - mr["scalars"]["peak_pelvis_v_up_frame"]) / FPS
        ar, as_ = auto_ev["sit2standTUG"].get(k), auto_ev["stand2sitTUG"].get(k)
        if ar is not None and as_ is not None:
            core["auto"][k] = (as_["scalars"]["peak_pelvis_v_up_frame"] - ar["scalars"]["peak_pelvis_v_up_frame"]) / FPS
    common = sorted(k for k in core["auto"] if k in core["manual"])
    assert len(common) == len(core["auto"]), "R2 says: the participants in whom the NTU model found both transitions"
    x = np.array([core["manual"][k] for k in common])
    y = np.array([core["auto"][k] for k in common])
    nmacro("aaNPairs", str(len(common)))
    nmacro("aaIdentical", str(int(np.sum(np.abs(x - y) < 1e-9))))
    nmacro("aaR", f"{stats.pearsonr(x, y)[0]:.4f}")
    for tag in ("manual", "auto"):
        wt = "Man" if tag == "manual" else "Auto"
        c = _compare([v for k, v in core[tag].items() if coh[k] == "healthy"],
                     [v for k, v in core[tag].items() if coh[k] == "stroke"])
        out["group"][f"aa:{tag}"] = c
        nmacro(f"aa{wt}NH", str(c["n_h"]))
        nmacro(f"aa{wt}NS", str(c["n_s"]))
        nmacro(f"aa{wt}H", _f(c["mean_h"], 1))
        nmacro(f"aa{wt}SdH", _f(c["sd_h"], 1))
        nmacro(f"aa{wt}S", _f(c["mean_s"], 1))
        nmacro(f"aa{wt}SdS", _f(c["sd_s"], 1))
        nmacro(f"aa{wt}P", p_rel(c["p"]))
        nmacro(f"aa{wt}G", _f(c["g"], 2))
        nmacro(f"aa{wt}Auroc", _f(c["auroc"], 2))
        for cohort, ct in (("healthy", "H"), ("stroke", "S"), ("all", "")):
            ks = [k for k in core[tag] if (cohort == "all" or coh[k] == cohort) and clin.get(k, {}).get("tug")]
            a = np.array([core[tag][k] for k in ks])
            b = np.array([clin[k]["tug"] for k in ks])
            nmacro(f"aa{wt}SwR{ct}", f"{stats.pearsonr(a, b)[0]:.3f}")
            nmacro(f"aa{wt}SwN{ct}", str(len(ks)))
            d = b - a                                   # Bland-Altman: stopwatch minus anchor-to-anchor time
            nmacro(f"aa{wt}BaBias{ct}", _f(d.mean(), 2))
            nmacro(f"aa{wt}BaLow{ct}", _f(d.mean() - 1.96 * d.std(ddof=1), 2))
            nmacro(f"aa{wt}BaHigh{ct}", _f(d.mean() + 1.96 * d.std(ddof=1), 2))
            out.setdefault("bland_altman", {})[f"{tag}:{cohort}"] = dict(
                bias=d.mean(), sd=d.std(ddof=1), n=len(ks), slope_r=stats.pearsonr((a + b) / 2, d)[0] if len(ks) > 2 else None)
    out["core"] = {tag: [dict(subject=k, cohort=coh[k], value=v, stopwatch=clin.get(k, {}).get("tug"))
                         for k, v in sorted(core[tag].items())] for tag in core}
    # the stopwatch time of the participants without an automatic anchor-to-anchor time (Discussion, limitations)
    rh, rs = _rosters(clin)
    for ks, ct in ((rh, "H"), (rs, "S")):
        miss = [clin[k]["tug"] for k in ks if k not in core["auto"] and clin[k].get("tug")]
        got = [clin[k]["tug"] for k in ks if k in core["auto"] and clin[k].get("tug")]
        nmacro(f"aaMissN{ct}", str(sum(k not in core["auto"] for k in ks)))
        nmacro(f"aaMissTugMed{ct}", _f(np.median(miss), 1))
        nmacro(f"aaFoundTugMed{ct}", _f(np.median(got), 1))
    # the manual anchor-to-anchor time on the participants that have the automatic one (Fig. 3d)
    same = [k for k in core["auto"] if k in core["manual"]]
    c = _compare([core["manual"][k] for k in same if coh[k] == "healthy"],
                 [core["manual"][k] for k in same if coh[k] == "stroke"])
    out["group"]["aa:manual_same"] = c
    nmacro("aaManSameP", p_rel(c["p"]))
    nmacro("aaManSameAuroc", _f(c["auroc"], 2))
    # the stopwatch time on the same participants (its AUROC is quoted beside the automatic one; 2026-10-29)
    c = _compare([clin[k]["tug"] for k in same if coh[k] == "healthy" and clin.get(k, {}).get("tug")],
                 [clin[k]["tug"] for k in same if coh[k] == "stroke" and clin.get(k, {}).get("tug")])
    out["group"]["aa:stopwatch_same"] = c
    nmacro("aaSwSameAuroc", _f(c["auroc"], 2))
    # the turn detector: first-turn duration against the annotation (window-T roster) and the turn anchors
    t1 = [r for r in turn_recs if r["phase"] == "turn01TUG"]
    t2 = [r for r in turn_recs if r["phase"] == "turn02TUG"]
    for cohort, ct in (("healthy", "H"), ("stroke", "S")):
        for rs, tt in ((t1, "One"), (t2, "Two")):
            nmacro(f"tdBouts{tt}{ct}", str(sum(r["cohort"] == cohort for r in rs)))
            nmacro(f"tdFound{tt}{ct}", str(sum(r["cohort"] == cohort and r["found"] for r in rs)))
    found = [r for r in t1 if r["found"]]
    missed_s = [r for r in t1 if r["cohort"] == "stroke" and not r["found"]]
    longest_s = max((r for r in t1 if r["cohort"] == "stroke"), key=lambda r: r["gt_dur_s"])
    assert [r["subject"] for r in missed_s] == [longest_s["subject"]], \
        "R3 says: the one first turn that the detector missed in the patients was the longest of the group"
    nmacro("tdMissOneDurS", _f(longest_s["gt_dur_s"], 1))
    c = _compare([r["det_dur_s"] for r in found if r["cohort"] == "healthy"],
                 [r["det_dur_s"] for r in found if r["cohort"] == "stroke"])
    out["group"]["td:first_turn_duration"] = c
    nmacro("tdDurH", _f(c["mean_h"], 2))
    nmacro("tdDurSdH", _f(c["sd_h"], 2))
    nmacro("tdDurS", _f(c["mean_s"], 2))
    nmacro("tdDurSdS", _f(c["sd_s"], 2))
    nmacro("tdDurP", p_rel(c["p"]))
    nmacro("tdDurG", _f(c["g"], 2))
    nmacro("tdDurAuroc", _f(c["auroc"], 2))
    lo, hi = _auroc_ci([r["det_dur_s"] for r in found if r["cohort"] == "healthy"],
                       [r["det_dur_s"] for r in found if r["cohort"] == "stroke"])
    nmacro("tdDurAurocLo", _f(lo, 2))
    nmacro("tdDurAurocHi", _f(hi, 2))
    nmacro("tdDurMwuP", p_rel(c["p_mwu"]))
    ca = _compare([r["gt_dur_s"] for r in found if r["cohort"] == "healthy"],     # the annotated duration of the
                  [r["gt_dur_s"] for r in found if r["cohort"] == "stroke"])      # same turns (Fig. 3d)
    out["group"]["td:first_turn_annotated_found"] = ca
    nmacro("tdDurAnnP", p_rel(ca["p"]))
    ann = np.array([r["gt_dur_s"] for r in found])
    det = np.array([r["det_dur_s"] for r in found])
    d = det - ann
    nmacro("tdDurR", _f(stats.pearsonr(ann, det)[0], 2))
    nmacro("tdDurBias", f"{d.mean():+.2f}")
    nmacro("tdDurLoaLow", f"{d.mean() - 1.96 * d.std(ddof=1):+.2f}")
    nmacro("tdDurLoaHigh", f"{d.mean() + 1.96 * d.std(ddof=1):+.2f}")
    for cohort, ct in (("healthy", "H"), ("stroke", "S")):
        sel = [r for r in found if r["cohort"] == cohort]
        dd = np.array([r["det_dur_s"] - r["gt_dur_s"] for r in sel])
        nmacro(f"tdDurBias{ct}", f"{dd.mean():+.2f}")
        nmacro(f"tdDurAnn{ct}", _f(np.mean([r["gt_dur_s"] for r in sel]), 2))
    out["turn_durations"] = [dict(subject=r["subject"], cohort=r["cohort"], annotated=r["gt_dur_s"],
                                  detected=r["det_dur_s"], tiou=r["tiou"]) for r in found]
    # turn anchors: detector (peak heading velocity inside the detected interval) against the annotated window
    man_turn = {}
    for label, base in (("turn#2", "turn01TUG"), ("turn#3", "turn02TUG")):
        for k, e in ev["gt"][label].items():
            if e["gt_name"] == base:
                man_turn[(k, base)] = e["start_f"] + e["anchors"]["pelvis_v_up_peak"]
    for cohort, ct in (("healthy", "H"), ("stroke", "S")):
        dd = [r["det_anchor_f"] - man_turn[(r["subject"], "turn01TUG")] for r in found
              if r["cohort"] == cohort and (r["subject"], "turn01TUG") in man_turn and r["det_anchor_f"] is not None]
        assert len(dd) == sum(r["cohort"] == cohort for r in found), "R2 says: those in whom the first turn was found"
        nmacro(f"tdAnchorN{ct}", str(len(dd)))
        nmacro(f"tdAnchorSame{ct}", str(sum(x == 0 for x in dd)))
        nmacro(f"tdAnchorOne{ct}", str(sum(abs(x) <= 1 for x in dd)))
    # the second turn, found by the turn detector since 2026-10-14: duration and anchor as for the first turn
    found2 = [r for r in t2 if r["found"]]
    longest2 = max((r for r in t2 if r["cohort"] == "stroke"), key=lambda r: r["gt_dur_s"])
    assert not longest_s["found"] and not longest2["found"], "Discussion says: the detector missed the slowest turns"
    c = _compare([r["det_dur_s"] for r in found2 if r["cohort"] == "healthy"],
                 [r["det_dur_s"] for r in found2 if r["cohort"] == "stroke"])
    out["group"]["td:second_turn_duration"] = c
    nmacro("tdDurTwoH", _f(c["mean_h"], 2))
    nmacro("tdDurTwoSdH", _f(c["sd_h"], 2))
    nmacro("tdDurTwoS", _f(c["mean_s"], 2))
    nmacro("tdDurTwoSdS", _f(c["sd_s"], 2))
    nmacro("tdDurTwoP", p_rel(c["p"]))
    nmacro("tdDurTwoG", _f(c["g"], 2))
    nmacro("tdDurTwoAuroc", _f(c["auroc"], 2))
    nmacro("tdDurTwoMwuP", p_rel(c["p_mwu"]))
    ca = _compare([r["gt_dur_s"] for r in found2 if r["cohort"] == "healthy"],
                  [r["gt_dur_s"] for r in found2 if r["cohort"] == "stroke"])
    out["group"]["td:second_turn_annotated_found"] = ca
    nmacro("tdDurTwoAnnP", p_rel(ca["p"]))
    ann = np.array([r["gt_dur_s"] for r in found2])
    det = np.array([r["det_dur_s"] for r in found2])
    d = det - ann
    nmacro("tdDurTwoR", _f(stats.pearsonr(ann, det)[0], 2))
    nmacro("tdDurTwoBias", f"{d.mean():+.2f}")
    nmacro("tdDurTwoLoaLow", f"{d.mean() - 1.96 * d.std(ddof=1):+.2f}")
    nmacro("tdDurTwoLoaHigh", f"{d.mean() + 1.96 * d.std(ddof=1):+.2f}")
    out["turn_durations_second"] = [dict(subject=r["subject"], cohort=r["cohort"], annotated=r["gt_dur_s"],
                                         detected=r["det_dur_s"], tiou=r["tiou"]) for r in found2]
    for cohort, ct in (("healthy", "H"), ("stroke", "S")):
        dd = [r["det_anchor_f"] - man_turn[(r["subject"], "turn02TUG")] for r in found2
              if r["cohort"] == cohort and (r["subject"], "turn02TUG") in man_turn and r["det_anchor_f"] is not None]
        nmacro(f"tdAnchorTwoN{ct}", str(len(dd)))
        nmacro(f"tdAnchorTwoSame{ct}", str(sum(x == 0 for x in dd)))
        nmacro(f"tdAnchorTwoOne{ct}", str(sum(abs(x) <= 1 for x in dd)))
    # anchor-to-anchor intervals with the turn anchors (window-T roster)
    roster_h, roster_s = _rosters(clin)
    roster = set(roster_h) | set(roster_s)
    auto_t = {(r["subject"], r["phase"]): r["det_anchor_f"] for r in turn_recs if r["found"]}

    def anchors(k, src):
        if src == "manual":
            mr, ms = man_ev["sit2standTUG"].get(k), man_ev["stand2sitTUG"].get(k)
            return dict(rise=mr["scalars"]["peak_pelvis_v_up_frame"] if mr else None, t1=man_turn.get((k, "turn01TUG")),
                        t2=man_turn.get((k, "turn02TUG")), sit=ms["scalars"]["peak_pelvis_v_up_frame"] if ms else None)
        ar, as_ = auto_ev["sit2standTUG"].get(k), auto_ev["stand2sitTUG"].get(k)
        return dict(rise=ar["scalars"]["peak_pelvis_v_up_frame"] if ar else None, t1=auto_t.get((k, "turn01TUG")),
                    t2=auto_t.get((k, "turn02TUG")), sit=as_["scalars"]["peak_pelvis_v_up_frame"] if as_ else None)
    out["intervals"] = {}
    for name, (p0, p1) in (("RiseFirst", ("rise", "t1")), ("FirstSecond", ("t1", "t2")), ("SecondSit", ("t2", "sit")),
                           ("FirstSit", ("t1", "sit")), ("RiseSit", ("rise", "sit"))):
        vals = {"manual": {}, "auto": {}}
        for k in sorted(roster & set(coh)):
            for src in vals:
                a = anchors(k, src)
                if a[p0] is not None and a[p1] is not None:
                    vals[src][k] = (a[p1] - a[p0]) / FPS
        for src, wt in (("manual", "Man"), ("auto", "Auto")):
            c = _compare([v for k, v in vals[src].items() if coh[k] == "healthy"],
                         [v for k, v in vals[src].items() if coh[k] == "stroke"])
            out["group"][f"iv:{name}:{src}"] = c
            nmacro(f"iv{name}{wt}NH", str(c["n_h"]))
            nmacro(f"iv{name}{wt}NS", str(c["n_s"]))
            if "p" in c:
                nmacro(f"iv{name}{wt}H", _f(c["mean_h"], 2))
                nmacro(f"iv{name}{wt}SdH", _f(c["sd_h"], 2))
                nmacro(f"iv{name}{wt}S", _f(c["mean_s"], 2))
                nmacro(f"iv{name}{wt}SdS", _f(c["sd_s"], 2))
                nmacro(f"iv{name}{wt}P", p_rel(c["p"]))
        both = [k for k in vals["auto"] if k in vals["manual"]]
        if name in ("RiseFirst", "FirstSit"):
            assert len(both) == len(vals["auto"]), "R2 says: those in whom both anchors were found automatically"
        c = _compare([vals["manual"][k] for k in both if coh[k] == "healthy"],      # manual anchors, the participants
                     [vals["manual"][k] for k in both if coh[k] == "stroke"])       # with automatic anchors (Fig. 3d)
        out["group"][f"iv:{name}:manual_same"] = c
        if "p" in c:
            nmacro(f"iv{name}ManSameP", p_rel(c["p"]))
        nmacro(f"iv{name}NPairs", str(len(both)))
        if len(both) > 2:
            x = np.array([vals["manual"][k] for k in both])
            y = np.array([vals["auto"][k] for k in both])
            nmacro(f"iv{name}Identical", str(int(np.sum(np.abs(x - y) < 1e-9))))
            nmacro(f"iv{name}R", f"{stats.pearsonr(x, y)[0]:.3f}")
        out["intervals"][name] = vals
    json.dump(_jsonable(out), open(os.path.join(OUT, "auto_vs_manual.json"), "w"), indent=1)
    return out


def _m(x, nd):
    """A signed number in math mode, so that a negative value gets a true minus sign."""
    return f"${x:.{nd}f}$"


def _phase_cells(c, nd=2):
    return dict(h=_pm(c["mean_h"], c["sd_h"], nd), s=_pm(c["mean_s"], c["sd_s"], nd),
                diff=f"{_m(c['diff'], nd)} ({_m(c['diff_lo'], nd)} to {_m(c['diff_hi'], nd)})",
                t=f"{_m(c['t'], 2)} ({c['df']:.1f})",
                gmr=(f"{c['gmr']:.2f} ({c['gmr_lo']:.2f} to {c['gmr_hi']:.2f})" if "gmr" in c else "--"),
                plog=(p_tab(c["p_log"]) if "p_log" in c else "--"), pmwu=p_tab(c["p_mwu"]), g=_m(c["g"], 2),
                auroc=f"{c['auroc']:.2f}")


def phase_duration_tests(auto):
    """Phase durations from the manual annotation, controls against patients (window-T roster, 52 + 17): Welch
    t-tests with Holm over the six phases, the share of the TUG in each phase, the transitions split at the anchor,
    the age check, Table 3 (tab_phase_durations.tex), the supplementary test table (tab_tests_full.tex) and
    tables/phase_durations.json (data behind Fig. 3)."""
    coh, ev = load_pkl_reported()
    clin = _clinical()
    H, S = _rosters(clin)
    res, out = {}, dict(subjects={}, tests={}, shares={}, split={})
    for p in TUG_PH:
        res[p] = _compare([clin[k][p] for k in H], [clin[k][p] for k in S])
    holm = _holm([res[p]["p"] for p in TUG_PH])
    for p, ph in zip(TUG_PH, holm):
        res[p]["p_holm"] = ph
    res["stopwatch"] = _compare([clin[k]["tug"] for k in H], [clin[k]["tug"] for k in S])
    for p in TUG_PH + ["stopwatch"]:
        c, w = res[p], PH_WORD.get(p, "Stopwatch")
        nd = 2
        nmacro(f"ph{w}H", _f(c["mean_h"], nd))
        nmacro(f"ph{w}SdH", _f(c["sd_h"], nd))
        nmacro(f"ph{w}S", _f(c["mean_s"], nd))
        nmacro(f"ph{w}SdS", _f(c["sd_s"], nd))
        nmacro(f"ph{w}P", p_rel(c["p"]))
        nmacro(f"ph{w}Gmr", _f(c["gmr"], 2))
        nmacro(f"ph{w}GmrLo", _f(c["gmr_lo"], 2))
        nmacro(f"ph{w}GmrHi", _f(c["gmr_hi"], 2))
        nmacro(f"ph{w}G", _f(c["g"], 2))
        nmacro(f"ph{w}Auroc", _f(c["auroc"], 2))
        nmacro(f"ph{w}AurocThree", _f(c["auroc"], 3))
        if "p_holm" in c:
            nmacro(f"ph{w}Holm", p_rel(c["p_holm"]))
    ph = [res[p] for p in TUG_PH]
    nmacro("phNH", str(len(H)))        # the participants; Table 3 gives n for each phase
    nmacro("phNS", str(len(S)))
    nmacro("phHolmMin", _f(min(r["p_holm"] for r in ph), 3))
    nmacro("phHolmMax", _f(max(r["p_holm"] for r in ph), 3))
    nmacro("phGmrMin", _f(min(r["gmr"] for r in ph), 2))
    nmacro("phGmrMax", _f(max(r["gmr"] for r in ph), 2))
    nmacro("phGMin", _f(min(r["g"] for r in ph), 2))
    nmacro("phGMax", _f(max(r["g"] for r in ph), 2))
    nmacro("phAurocMin", _f(min(r["auroc"] for r in ph), 2))
    nmacro("phAurocMax", _f(max(r["auroc"] for r in ph), 2))
    nmacro("phCheckPMax", _f(max(max(r["p_log"], r["p_mwu"]) for r in ph), 3))
    nmacro("phSdRatioMax", _f(max(r["sd_s"] / r["sd_h"] for r in ph), 0))
    # the first turn against the stopwatch time: bootstrap CIs of the two AUROCs and DeLong's test between them
    for p, key in (("turn01TUG", "turn01TUG"), ("stopwatch", "tug")):
        lo, hi = _auroc_ci([clin[k][key] for k in H], [clin[k][key] for k in S])
        nmacro(f"ph{PH_WORD.get(p, 'Stopwatch')}AurocLo", _f(lo, 3))
        nmacro(f"ph{PH_WORD.get(p, 'Stopwatch')}AurocHi", _f(hi, 3))
    pairs = {g: [(clin[k]["turn01TUG"], clin[k]["tug"]) for k in ks if clin[k]["turn01TUG"] and clin[k]["tug"]]
             for g, ks in (("h", H), ("s", S))}
    assert (len(pairs["h"]), len(pairs["s"])) == (len(H), len(S)), "the two AUROCs are compared on the same people"
    nmacro("phFirstTurnSwDelongP", p_rel(_delong_paired(pairs["h"], pairs["s"])))
    # share of the annotated TUG in each phase
    def share(k, p):
        tot = sum(clin[k][q] for q in TUG_PH)
        return clin[k][p] / tot

    def full(ks):                       # the participants with all six phase durations
        return [k for k in ks if all(clin[k][q] is not None for q in TUG_PH)]
    for p in TUG_PH:
        c = _compare([share(k, p) for k in full(H)], [share(k, p) for k in full(S)])
        res[f"share:{p}"] = c
        w = PH_WORD[p]
        nmacro(f"sh{w}H", _f(c["mean_h"], 2))
        nmacro(f"sh{w}S", _f(c["mean_s"], 2))
        nmacro(f"sh{w}P", p_rel(c["p"]))
        out["shares"][p] = dict(mean_h=c["mean_h"], mean_s=c["mean_s"], median_h=c["median_h"], median_s=c["median_s"])
    # the transitions split at the anchor (manual windows, every annotated event of the kinematic analysis)
    for label, gt_name, sign, tag in TRANS_EV:
        man = {k: e for k, e in ev["gt"][label].items() if e["gt_name"] == gt_name}
        parts = {}
        for k, e in man.items():
            fp = _fast_phase(e, sign)
            a, n = int(e["anchors"]["pelvis_v_up_peak"]), len(e["signals"]["pelvis_v_up"])
            # frames, not frame intervals: the annotated transition has N frames (its samples in the event stop one
            # frame before the last annotated frame); pre = the frames before the anchor, post = the anchor frame and
            # the frames after it, so pre + post is the annotated duration (they fell two frames short before
            # 2026-11-04); the fast phase likewise splits into fast_pre + fast_post
            N = n + 1
            dur = clin.get(k, {}).get(gt_name)
            assert dur is None or abs(dur * FPS - N) < 1e-6, ("annotated frames against the event", k, gt_name, dur, n)
            parts[k] = dict(pre=a / FPS, post=(N - a) / FPS, fast=fp["dur"] if fp else np.nan,
                            before_fast=fp["i"] / FPS if fp else np.nan, fast_pre=(a - fp["i"]) / FPS if fp else np.nan,
                            fast_post=(fp["j"] - a + 1) / FPS if fp else np.nan,
                            after_fast=(N - 1 - fp["j"]) / FPS if fp else np.nan, clipped=fp["clipped"] if fp else None)
            if (k, gt_name) in EXCLUDED_VALUES:  # the excluded duration: its part before the anchor goes with it
                parts[k].update(pre=np.nan, before_fast=np.nan)
            if (k, f"{'rise' if tag == 'Rise' else 'sitdown'}_fast") in EXCLUDED_VALUES:  # an excluded fast phase: its parts
                parts[k].update(fast=np.nan, before_fast=np.nan, fast_pre=np.nan, fast_post=np.nan, after_fast=np.nan)
        for part, pt in (("pre", "Pre"), ("post", "Post"), ("fast", "Fast")):
            c = _compare([v[part] for k, v in parts.items() if coh[k] == "healthy"],
                         [v[part] for k, v in parts.items() if coh[k] == "stroke"])
            res[f"split:{tag}:{part}"] = c
            nmacro(f"sp{tag}{pt}H", _f(c["mean_h"], 2))
            nmacro(f"sp{tag}{pt}S", _f(c["mean_s"], 2))
            nmacro(f"sp{tag}{pt}P", p_rel(c["p"]))
            nmacro(f"sp{tag}{pt}MwuP", p_rel(c["p_mwu"]))
            nmacro(f"sp{tag}{pt}NH", str(c["n_h"]))
            nmacro(f"sp{tag}{pt}NS", str(c["n_s"]))
        nmacro(f"sp{tag}ClippedH", str(sum(bool(v["clipped"]) for k, v in parts.items() if coh[k] == "healthy")))
        nmacro(f"sp{tag}ClippedS", str(sum(bool(v["clipped"]) for k, v in parts.items() if coh[k] == "stroke")))
        out["split"][tag] = {k: dict(cohort=coh[k], **v) for k, v in parts.items()}
        # the knee timing inside the annotated phase: rise, anchor to 90 % knee extension; sit-down, 10 % knee
        # flexion to anchor (every annotated event of the kinematic analysis)
        kt = {k: _knee_time(e, tag) for k, e in man.items()}
        c = _compare([v for k, v in kt.items() if coh[k] == "healthy"], [v for k, v in kt.items() if coh[k] == "stroke"])
        res[f"knee:{tag}"] = c
        for suf, val in (("H", _f(c["mean_h"], 2)), ("SdH", _f(c["sd_h"], 2)), ("S", _f(c["mean_s"], 2)),
                         ("SdS", _f(c["sd_s"], 2)), ("MedH", _f(c["median_h"], 2)), ("MedS", _f(c["median_s"], 2)),
                         ("P", p_rel(c["p"])), ("PLog", p_rel(c["p_log"])), ("MwuP", p_rel(c["p_mwu"])),
                         ("G", _f(c["g"], 2)), ("Auroc", _f(c["auroc"], 2)), ("NH", str(c["n_h"])), ("NS", str(c["n_s"]))):
            nmacro(f"kn{tag}{suf}", val)
        out.setdefault("knee", {})[tag] = {k: dict(cohort=coh[k], value=v) for k, v in kt.items()}
    # age: the older controls of the window-T roster against the patients; age and duration inside the controls
    ages = [clin[k]["age"] for k in H if clin[k]["age"]]
    nmacro("ageCtrlN", str(len(ages)))
    nmacro("ageCtrlMean", _f(np.mean(ages), 1))
    nmacro("ageCtrlSd", _f(np.std(ages, ddof=1), 1))
    nmacro("ageCtrlMin", f"{min(ages):.0f}")
    nmacro("ageCtrlMax", f"{max(ages):.0f}")
    nmacro("ageCtrlMedian", f"{np.median(ages):.0f}")
    old = [k for k in H if clin[k]["age"] and clin[k]["age"] >= 60]
    nmacro("ageOldN", str(len(old)))
    nmacro("ageOldNAll", str(sum(a >= 60 for a in ages)))
    pv, rho, rho_p = {}, {}, {}
    for p in TUG_PH:
        c = _compare([clin[k][p] for k in old], [clin[k][p] for k in S])
        res[f"old:{p}"] = c
        pv[p] = c["p"]
        xa = [(clin[k]["age"], clin[k][p]) for k in H if clin[k]["age"] and clin[k][p] is not None]
        rho[p], rho_p[p] = stats.spearmanr([a for a, _ in xa], [b for _, b in xa])
        nmacro(f"ageOld{PH_WORD[p]}P", p_rel(c["p"]))
    sig = [p for p in TUG_PH if pv[p] < 0.05]
    nmacro("ageOldNSig", str(len(sig)))
    nmacro("ageOldPMin", _f(min(pv[p] for p in sig), 3))
    nmacro("ageOldPMax", _f(max(pv[p] for p in sig), 3))
    nmacro("ageRhoMin", _f(min(rho.values()), 2))
    nmacro("ageRhoMax", _f(max(rho.values()), 2))
    nmacro("ageRhoN", str(len([k for k in H if clin[k]["age"]])))
    nmacro("ageRhoNSig", str(sum(v < 0.05 for v in rho_p.values())))
    # the patients' ages (every patient of the roster since the age sheet of 2026-11-02)
    ages_s = [clin[k]["age"] for k in S]
    nmacro("agePatN", str(len(ages_s)))
    nmacro("agePatMean", _f(np.mean(ages_s), 1))
    nmacro("agePatSd", _f(np.std(ages_s, ddof=1), 1))
    nmacro("agePatMin", f"{min(ages_s):.0f}")
    nmacro("agePatMax", f"{max(ages_s):.0f}")
    nmacro("agePatMedian", f"{np.median(ages_s):.0f}")
    # age-adjusted comparison (user, 2026-11-03): least squares of the log duration on group and age with HC3 standard
    # errors, Holm over the six phases; every participant, and the participants inside the age range of both groups
    # (youngest patient to oldest control). Supplementary table tab_age_adjusted.tex
    lo_age, hi_age = min(ages_s), max(clin[k]["age"] for k in H)
    adj = {}
    for pre, ks in (("", H + S), ("Shared", [k for k in H + S if lo_age <= clin[k]["age"] <= hi_age])):
        for p in TUG_PH + ["stopwatch"]:
            adj[pre, p] = _age_adjusted([(k in S, clin[k]["age"], clin[k]["tug" if p == "stopwatch" else p]) for k in ks])
        for p, ph_ in zip(TUG_PH, _holm([adj[pre, p]["p"] for p in TUG_PH])):
            adj[pre, p]["p_holm"] = ph_
        nh, ns = sum(k in H for k in ks), sum(k in S for k in ks)    # the participants of the model set; a phase
        assert all(adj[pre, p]["n_h"] <= nh and adj[pre, p]["n_s"] <= ns for p in TUG_PH + ["stopwatch"])  # may lack one
        nmacro(f"adj{pre}NH", str(nh))
        nmacro(f"adj{pre}NS", str(ns))
        for p in TUG_PH + ["stopwatch"]:
            a, w = adj[pre, p], PH_WORD.get(p, "Stopwatch")
            nmacro(f"adj{pre}{w}Gmr", _f(a["gmr"], 2))
            nmacro(f"adj{pre}{w}GmrLo", _f(a["gmr_lo"], 2))
            nmacro(f"adj{pre}{w}GmrHi", _f(a["gmr_hi"], 2))
            nmacro(f"adj{pre}{w}P", p_rel(a["p"]))
            if "p_holm" in a:
                nmacro(f"adj{pre}{w}Holm", p_rel(a["p_holm"]))
        sig = [p for p in TUG_PH if adj[pre, p]["p_holm"] < 0.05]
        assert sig == TUG_PH, "Results and Discussion say: with age in the model, every phase still differs"
        hmax = np.ceil(max(adj[pre, p]["p_holm"] for p in sig) * 1000) / 1000   # rounded up: the text says p <= hmax
        nmacro(f"adj{pre}NSig", str(len(sig)))
        nmacro(f"adj{pre}SigGmrMin", _f(min(adj[pre, p]["gmr"] for p in sig), 2))
        nmacro(f"adj{pre}SigGmrMax", _f(max(adj[pre, p]["gmr"] for p in sig), 2))
        nmacro(f"adj{pre}SigHolmMax", "< 0.001" if hmax <= 0.001 else f"\\le {hmax:.3f}")
    nmacro("adjSharedAgeMin", f"{lo_age:.0f}")
    nmacro("adjSharedAgeMax", f"{hi_age:.0f}")
    nmacro("ageCtrlInPatRangeN", str(sum(min(ages_s) <= clin[k]["age"] <= max(ages_s) for k in H)))
    six = [adj["", p] for p in TUG_PH]
    nmacro("adjAgeTenMin", _f(min(a["age10"] for a in six), 2))
    nmacro("adjAgeTenMax", _f(max(a["age10"] for a in six), 2))
    nmacro("adjAgeNSig", str(sum(a["p_age"] < 0.05 for a in six)))

    def ci(m, lo, hi):
        return f"{m:.2f} ({lo:.2f} to {hi:.2f})"

    def pcell(a):
        return f"{p_tab(a['p'])} ({p_tab(a['p_holm'])})" if "p_holm" in a else p_tab(a["p"])
    n_all = (len(H), len(S))
    n_shr = (int(MACROS["adjSharedNH"]), int(MACROS["adjSharedNS"]))
    lines = ["\\begin{tabular}{lcccccccc}", "\\toprule",
             f" & \\multicolumn{{5}}{{c}}{{All participants ({n_all[0]} / {n_all[1]})}} & "
             f"\\multicolumn{{3}}{{c}}{{Aged {lo_age:.0f}--{hi_age:.0f} years ({n_shr[0]} / {n_shr[1]})}} \\\\",
             "\\cmidrule(lr){2-6} \\cmidrule(lr){7-9}",
             "Phase & $n$ & Unadjusted ratio (95\\% CI) & Age-adjusted ratio (95\\% CI) & $p$ (Holm) & "
             "Ratio per 10 years of age (95\\% CI) & $n$ & Age-adjusted ratio (95\\% CI) & $p$ (Holm) \\\\", "\\midrule"]
    for p in TUG_PH + ["stopwatch"]:
        c, a, b = res[p], adj["", p], adj["Shared", p]
        if p == "stopwatch":
            lines.append("\\midrule")
        lines.append(f"{PH_NAME.get(p, 'Stopwatch TUG time')} & {a['n_h']} / {a['n_s']} & "
                     f"{ci(c['gmr'], c['gmr_lo'], c['gmr_hi'])} & {ci(a['gmr'], a['gmr_lo'], a['gmr_hi'])} & {pcell(a)} & "
                     f"{ci(a['age10'], a['age10_lo'], a['age10_hi'])} & {b['n_h']} / {b['n_s']} & "
                     f"{ci(b['gmr'], b['gmr_lo'], b['gmr_hi'])} & {pcell(b)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(OUT, "tab_age_adjusted.tex"), "w").write("\n".join(lines) + "\n")
    out["age_adjusted"] = {f"{pre or 'all'}:{p}": a for (pre, p), a in adj.items()}
    # Table 3: the six phases and the stopwatch time
    lines = ["\\begin{tabular}{lccccccccccc}", "\\toprule",
             "Phase & $n$ & Controls, s & Patients, s & Difference, s (95\\% CI) & $t$ (df) & $p$ (Holm) & "
             "Ratio of geometric means (95\\% CI) & $p$, log scale & $p$, Mann--Whitney & Hedges' $g$ & AUROC \\\\",
             "\\midrule"]
    for p in TUG_PH + ["stopwatch"]:
        c = res[p]
        cl = _phase_cells(c, 2)
        name = PH_NAME.get(p, "Stopwatch TUG time")
        pcell = f"{p_tab(c['p'])} ({p_tab(c['p_holm'])})" if "p_holm" in c else p_tab(c["p"])
        if p == "stopwatch":
            lines.append("\\midrule")
        lines.append(f"{name} & {c['n_h']} / {c['n_s']} & {cl['h']} & {cl['s']} & {cl['diff']} & {cl['t']} & {pcell} & "
                     f"{cl['gmr']} & {cl['plog']} & {cl['pmwu']} & {cl['g']} & {cl['auroc']} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(OUT, "tab_phase_durations.tex"), "w").write("\n".join(lines) + "\n")
    # supplementary: every other group test of the paper
    rows = []
    for p in TUG_PH:
        rows.append((f"Share of the TUG: {PH_NAME[p].lower()}", res[f"share:{p}"], 2))
    for label, gt_name, sign, tag in TRANS_EV:
        nm = "Sit-to-stand" if tag == "Rise" else "Stand-to-sit"
        rows += [(f"{nm}: start to anchor, s", res[f"split:{tag}:pre"], 2),
                 (f"{nm}: anchor to end, s", res[f"split:{tag}:post"], 2),
                 (f"{nm}: fast phase, s", res[f"split:{tag}:fast"], 2),
                 ((f"{nm}: anchor to 90\\% knee extension, s" if tag == "Rise" else
                   f"{nm}: 10\\% knee flexion to anchor, s"), res[f"knee:{tag}"], 2)]
    g = auto["group"]
    rows += [("Anchor-to-anchor TUG time, manual windows, s", g["aa:manual"], 2),
             ("Anchor-to-anchor TUG time, NTU windows, s", g["aa:auto"], 2),
             ("First-turn duration, turn detector, s", g["td:first_turn_duration"], 2),
             ("Second-turn duration, turn detector, s", g["td:second_turn_duration"], 2)]
    for name, nm in (("RiseFirst", "sit-to-stand anchor to first-turn anchor"),
                     ("FirstSit", "first-turn anchor to stand-to-sit anchor")):
        for src, sn in (("manual", "manual"), ("auto", "automatic")):
            c = g[f"iv:{name}:{src}"]
            if "p" in c:
                rows.append((f"Interval, {nm}, {sn} anchors, s", c, 2))
    for p in TUG_PH:
        rows.append((f"{PH_NAME[p]}, controls aged 60 years or more, s", res[f"old:{p}"], 2))
    lines = ["\\begin{tabular}{lccccccccc}", "\\toprule",
             "Measure & $n$ & Controls & Patients & Difference (95\\% CI) & $t$ (df) & $p$ & "
             "$p$, log scale & $p$, Mann--Whitney & Hedges' $g$ \\\\", "\\midrule"]
    for name, c, nd in rows:
        cl = _phase_cells(c, nd)
        lines.append(f"{name} & {c['n_h']} / {c['n_s']} & {cl['h']} & {cl['s']} & {cl['diff']} & {cl['t']} & "
                     f"{p_tab(c['p'])} & {cl['plog']} & {cl['pmwu']} & {cl['g']} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(OUT, "tab_tests_full.tex"), "w").write("\n".join(lines) + "\n")
    out["tests"] = res
    for k in H + S:
        out["subjects"][k] = dict(cohort=clin[k]["cohort"], tug=clin[k]["tug"], **{p: clin[k][p] for p in TUG_PH})
    json.dump(_jsonable(out), open(os.path.join(OUT, "phase_durations.json"), "w"), indent=1)
    return res


def _lr_measures(e):
    s = e["signals"]
    lean = np.asarray(s["leanLR"], float)
    out = dict(leanLR_mean=np.nanmean(lean), leanLR_peak_right=np.nanmax(lean), leanLR_peak_left=-np.nanmin(lean))
    for j in ("knee", "hip"):
        out[f"{j}_R_minus_L"] = np.nanmean(np.asarray(s[j + "R"], float) - np.asarray(s[j + "L"], float))
    return out


def _velocity_peaks(e, sign):
    """Peaks of the vertical pelvis velocity (upward for the rise) that reach 25 % of the event's own peak
    (prominence >= 10 % of the peak, >= 5 frames apart)."""
    from scipy.signal import find_peaks
    v = sign * np.asarray(e["signals"]["pelvis_v_up"], float)
    v = np.where(np.isfinite(v), v, 0.0)
    top = v.max()
    if top <= 0:
        return None
    pk, _ = find_peaks(v, height=0.25 * top, prominence=0.10 * top, distance=5)
    return len(pk)


def _knee_t90(e):
    """Knee-extension time of the rise: time from the anchor to the first frame at which the knee angle (mean of the
    two knees) reaches 90 % of its range inside the rise window (minimum + 0.9 x (maximum - minimum))."""
    k = np.asarray(e["signals"]["kneeMean"], float)
    a = int(e["anchors"]["pelvis_v_up_peak"])
    if not np.isfinite(k).any():
        return None
    lo, hi = np.nanmin(k), np.nanmax(k)
    idx = np.flatnonzero(np.isfinite(k) & (k >= lo + 0.9 * (hi - lo)))
    idx = idx[idx >= a]
    return (idx[0] - a) / FPS if idx.size else None


def _knee_lead10(e):
    """Knee-flexion lead of the sit-down, the mirror of _knee_t90: time from the last frame before the anchor at which
    the knee angle (mean of the two knees) is still within 10 % of its range from its maximum inside the sit-down window
    (the knees have begun to bend) to the anchor. Window-based: both knee measures need the annotated phase (the NTU
    window moves them; automatic_versus_manual gives the agreement)."""
    k = np.asarray(e["signals"]["kneeMean"], float)
    a = int(e["anchors"]["pelvis_v_up_peak"])
    if not np.isfinite(k).any():
        return None
    lo, hi = np.nanmin(k), np.nanmax(k)
    idx = np.flatnonzero(np.isfinite(k) & (k >= hi - 0.1 * (hi - lo)))
    idx = idx[idx <= a]
    return (a - idx[-1]) / FPS if idx.size else None


def _knee_time(e, tag):
    return _knee_t90(e) if tag == "Rise" else _knee_lead10(e)


PROFILE = [("dur_sit2standTUG", "Sit-to-stand", "duration"), ("dur_walkTUG", "Walk out", "duration"),
           ("dur_turn01TUG", "First turn", "duration"), ("dur_walk02TUG", "Walk back", "duration"),
           ("dur_turn02TUG", "Second turn", "duration"), ("dur_stand2sitTUG", "Stand-to-sit", "duration"),
           ("rise_peak_v", "Peak upward pelvis velocity", "sit-to-stand"), ("rise_fast", "Fast phase", "sit-to-stand"),
           ("rise_knee_t90", "Knee-extension time", "sit-to-stand"),
           ("rise_max_leanAP", "Forward trunk lean", "sit-to-stand"), ("rise_leanLR_mean", "Lateral trunk lean", "sit-to-stand"),
           ("rise_min_hip", "Minimum hip angle", "sit-to-stand"), ("rise_min_knee", "Minimum knee angle", "sit-to-stand"),
           ("rise_knee_R_minus_L", "Knee asymmetry (right - left)", "sit-to-stand"),
           ("sitdown_peak_v", "Peak downward pelvis velocity", "stand-to-sit"), ("sitdown_fast", "Fast phase", "stand-to-sit"),
           ("sitdown_knee_lead10", "Knee-flexion lead", "stand-to-sit"),
           ("sitdown_max_leanAP", "Forward trunk lean", "stand-to-sit"),
           ("sitdown_leanLR_mean", "Lateral trunk lean", "stand-to-sit"),
           ("sitdown_min_hip", "Minimum hip angle", "stand-to-sit"), ("sitdown_min_knee", "Minimum knee angle", "stand-to-sit"),
           ("sitdown_knee_R_minus_L", "Knee asymmetry (right - left)", "stand-to-sit"),
           ("turn1_peak_headvel", "Peak heading velocity", "first turn"),
           ("turn2_peak_headvel", "Peak heading velocity", "second turn")]
PROFILE_MACRO = {"dur_sit2standTUG": "DurRise", "dur_walkTUG": "DurWalkOut", "dur_turn01TUG": "DurFirstTurn",
                 "dur_walk02TUG": "DurWalkBack", "dur_turn02TUG": "DurSecondTurn", "dur_stand2sitTUG": "DurSitDown",
                 "rise_peak_v": "RisePeakV", "rise_fast": "RiseFast", "rise_knee_t90": "RiseKneeExt",
                 "rise_max_leanAP": "RiseLean", "rise_leanLR_mean": "RiseLeanLR", "rise_min_hip": "RiseMinHip",
                 "rise_min_knee": "RiseMinKnee", "rise_knee_R_minus_L": "RiseKneeAsym", "sitdown_peak_v": "SitPeakV",
                 "sitdown_fast": "SitFast", "sitdown_knee_lead10": "SitKneeFlex", "sitdown_max_leanAP": "SitLean",
                 "sitdown_leanLR_mean": "SitLeanLR", "sitdown_min_hip": "SitMinHip", "sitdown_min_knee": "SitMinKnee",
                 "sitdown_knee_R_minus_L": "SitKneeAsym", "turn1_peak_headvel": "TurnOnePeak",
                 "turn2_peak_headvel": "TurnTwoPeak"}
LOG_Z = {"dur_sit2standTUG", "dur_walkTUG", "dur_turn01TUG", "dur_walk02TUG", "dur_turn02TUG", "dur_stand2sitTUG",
         "rise_fast", "sitdown_fast", "rise_knee_t90", "sitdown_knee_lead10"}


def _near_side(coh, ev):
    """(subject, 'rise' / 'sitdown') -> the side of the body nearer the camera during the annotated TUG transition:
    the hip with the smaller depth in the camera coordinates of the side-view 3D pose (median over the transition)."""
    sys.path.insert(0, os.path.join(XG, "transition_align_work"))
    import biomarkers as bm
    import events as evm
    import extract_transitions as ex
    ex.set_view(VIEW)
    ex.set_vertical(VERTICAL)
    gt_h, _ = evm.read_gt_csv(ex.GT_CSV_HEALTHY, ("Date", "subject###"))
    gt_s, _ = evm.read_gt_csv(ex.GT_CSV_STROKE, ("subject###",))
    roster = {r[0]: r for r in ex.build_roster(gt_h, gt_s)}
    out = {}
    for k in sorted(coh):
        pose = np.load(roster[k][2], mmap_mode="r")
        for label, gt_name, t in (("sit2stand#2", "sit2standTUG", "rise"), ("stand2sit#3", "stand2sitTUG", "sitdown")):
            e = ev["gt"][label].get(k)
            if e is not None and e["gt_name"] == gt_name:
                seg = np.asarray(pose[e["start_f"]:e["end_f"] + 1], float)
                out[(k, t)] = "left" if np.nanmedian(seg[:, bm.L_HIP, 2] - seg[:, bm.R_HIP, 2]) < 0 else "right"
    return out


def patients_and_profile():
    """Single patients against the controls: the per-subject measures, the control reference (2.5th to 97.5th
    percentile), the robust z-scores ((value - control median) / (1.4826 x control MAD), durations and fast phases
    on the log scale), the facts of the two case patients, the lateral lean by lesion side (tab_lean_lesion.tex)
    and tables/deviation_profile.json (data behind Figs. 4 to 6)."""
    coh, ev = load_pkl_reported()
    clin = _clinical()
    H, S = _rosters(clin)
    H_ALL = sorted(k for k, c in coh.items() if c == "healthy")
    S_ALL = sorted(k for k, c in coh.items() if c == "stroke")
    gt = ev["gt"]
    prof = {}
    for k in H_ALL + S_ALL:
        p = {}
        for ph in TUG_PH:
            p[f"dur_{ph}"] = clin.get(k, {}).get(ph) if (k in H or k in S) else None
        for label, gt_name, sign, tag in TRANS_EV:
            e = gt[label].get(k)
            if e is None or e["gt_name"] != gt_name:
                continue
            t = "rise" if tag == "Rise" else "sitdown"
            p[f"{t}_peak_v"] = _sval(e, "peak_pelvis_v_up")
            p[f"{t}_min_knee"] = _sval(e, "min_knee")
            p[f"{t}_min_hip"] = _sval(e, "min_hip")
            p[f"{t}_max_leanAP"] = _sval(e, "max_leanAP")
            fp = _fast_phase(e, sign)
            p[f"{t}_fast"] = fp["dur"] if fp else None
            p[f"{t}_peaks"] = _velocity_peaks(e, sign)
            for mk, mv in _lr_measures(e).items():
                p[f"{t}_{mk}"] = mv
            if tag == "Rise":
                p["rise_knee_t90"] = _knee_t90(e)
            else:
                p["sitdown_knee_lead10"] = _knee_lead10(e)
        for label, base, t in (("turn#2", "turn01TUG", "turn1"), ("turn#3", "turn02TUG", "turn2")):
            e = gt[label].get(k)
            if e is not None and e["gt_name"] == base:
                p[f"{t}_peak_headvel"] = _sval(e, "max_abs_shoulder_headvel")
        prof[k] = p
    for k, m in EXCLUDED_VALUES:
        if k in prof and m in prof[k]:
            prof[k][m] = None
    keys = sorted({m for p in prof.values() for m in p})
    ref = {}
    for m in keys:
        v = _finite([prof[k].get(m) for k in H_ALL])
        if len(v) < 3:
            continue
        lv = np.log(v[v > 0]) if m in LOG_Z else v
        ref[m] = dict(n=len(v), mean=v.mean(), sd=v.std(ddof=1), p2_5=np.percentile(v, 2.5), median=np.median(v),
                      p97_5=np.percentile(v, 97.5), z_median=np.median(lv),
                      z_mad=1.4826 * np.median(np.abs(lv - np.median(lv))))

    def z(k, m):
        v = prof[k].get(m)
        if v is None or not np.isfinite(v) or m not in ref or ref[m]["z_mad"] <= 0:
            return None
        if m in LOG_Z:
            if v <= 0:
                return None
            v = np.log(v)
        return (v - ref[m]["z_median"]) / ref[m]["z_mad"]
    # the control reference used in the prose
    for m, nm, nd in (("rise_leanLR_mean", "RiseLeanLR", 1), ("sitdown_leanLR_mean", "SitLeanLR", 1),
                      ("rise_knee_R_minus_L", "RiseKneeAsym", 1), ("sitdown_knee_R_minus_L", "SitKneeAsym", 1)):
        nmacro(f"ref{nm}Low", _f(ref[m]["p2_5"], nd))
        nmacro(f"ref{nm}High", _f(ref[m]["p97_5"], nd))
    nmacro("refRisePeakV", _f(ref["rise_peak_v"]["mean"], 2))
    nmacro("refRisePeakVSd", _f(ref["rise_peak_v"]["sd"], 2))
    nmacro("refSitPeakV", _f(ref["sitdown_peak_v"]["mean"], 2))
    nmacro("refSitPeakVSd", _f(ref["sitdown_peak_v"]["sd"], 2))
    nmacro("refSitLean", _f(ref["sitdown_max_leanAP"]["mean"], 0))
    nmacro("refSitLeanSd", _f(ref["sitdown_max_leanAP"]["sd"], 0))
    nmacro("refRiseLean", _f(ref["rise_max_leanAP"]["mean"], 0))
    nmacro("refRiseLeanSd", _f(ref["rise_max_leanAP"]["sd"], 0))
    nmacro("refSitFastMedian", _f(ref["sitdown_fast"]["median"], 2))
    nmacro("refRiseFastMedian", _f(ref["rise_fast"]["median"], 2))
    nmacro("refTurnOnePeakMedian", _f(ref["turn1_peak_headvel"]["median"], 0))
    nmacro("refTurnTwoPeakMedian", _f(ref["turn2_peak_headvel"]["median"], 0))
    nmacro("refKneeTninetyMedian", _f(ref["rise_knee_t90"]["median"], 2))
    nmacro("refKneeLeadMedian", _f(ref["sitdown_knee_lead10"]["median"], 2))
    peaks = [prof[k].get("rise_peaks") for k in H_ALL if prof[k].get("rise_peaks") is not None]
    nmacro("refRiseOnePeakPct", f"{100 * np.mean([x == 1 for x in peaks]):.0f}")
    nmacro("refRiseOnePeakN", str(len(peaks)))
    # the two case patients
    auto_rise = _best_auto(ev, "ntu", "sit2standTUG")
    auto_sit = _best_auto(ev, "ntu", "stand2sitTUG")
    td_recs = {(r["subject"], r["phase"]): r for r in json.load(open(os.path.join(OUT, "turn_auto.json")))["records"]}
    for pid, w in CASES.items():
        k = f"stroke_patient{pid:03d}"
        p, c = prof[k], clin[k]
        nmacro(f"case{w}Tug", _f(c["tug"], 1))
        ratios, zs = [], []
        for ph in TUG_PH:
            nmacro(f"case{w}{PH_WORD[ph]}Dur", _f(c[ph], 1))
            ratios.append(c[ph] / ref[f"dur_{ph}"]["median"])
            zs.append(z(k, f"dur_{ph}"))
        nmacro(f"case{w}RatioMin", _f(min(ratios), 1))
        nmacro(f"case{w}RatioMax", _f(max(ratios), 1))
        nmacro(f"case{w}DurZMin", _f(min(zs), 1))
        nmacro(f"case{w}DurZMax", _f(max(zs), 1))
        nmacro(f"case{w}RisePeaks", str(p.get("rise_peaks")))
        nmacro(f"case{w}RisePeakV", _f(p["rise_peak_v"], 2))
        nmacro(f"case{w}SitPeakV", _f(p["sitdown_peak_v"], 2))
        nmacro(f"case{w}RiseLean", _f(p["rise_max_leanAP"], 0))
        nmacro(f"case{w}SitLean", _f(p["sitdown_max_leanAP"], 0))
        nmacro(f"case{w}RiseFast", _f(p["rise_fast"], 2))
        nmacro(f"case{w}SitFast", _f(p["sitdown_fast"], 2))
        nmacro(f"case{w}RiseLeanLR", _f(p["rise_leanLR_mean"], 1))
        nmacro(f"case{w}SitLeanLR", _f(p["sitdown_leanLR_mean"], 1))
        nmacro(f"case{w}RiseKneeAsym", f"{p['rise_knee_R_minus_L']:+.1f}")
        nmacro(f"case{w}SitKneeAsym", f"{p['sitdown_knee_R_minus_L']:+.1f}")
        nmacro(f"case{w}TurnOnePeak", _f(p["turn1_peak_headvel"], 0))
        nmacro(f"case{w}TurnTwoPeak", _f(p["turn2_peak_headvel"], 0))
        nmacro(f"case{w}KneeTninety", _f(p["rise_knee_t90"], 2) if p.get("rise_knee_t90") is not None else "--")
        nmacro(f"case{w}KneeLead", _f(p["sitdown_knee_lead10"], 2) if p.get("sitdown_knee_lead10") is not None else "--")
        for nm, a_ev, label, gt_name in (("Rise", auto_rise, "sit2stand#2", "sit2standTUG"),
                                         ("Sit", auto_sit, "stand2sit#3", "stand2sitTUG")):
            a, m = a_ev.get(k), gt[label].get(k)
            nmacro(f"case{w}{nm}NtuFound", "yes" if a else "no")
            nmacro(f"case{w}{nm}NtuShift", str(a["scalars"]["peak_pelvis_v_up_frame"] - m["scalars"]["peak_pelvis_v_up_frame"])
                   if (a and m) else "--")
        # the turn detector on the two turns of the case patient: found (tIoU >= 0.3) and the anchor shift in frames
        for nm, label, base in (("TurnOne", "turn#2", "turn01TUG"), ("TurnTwo", "turn#3", "turn02TUG")):
            r, m = td_recs.get((k, base)), gt[label].get(k)
            m = m if (m is not None and m["gt_name"] == base) else None
            found = bool(r and r["found"])
            nmacro(f"case{w}{nm}DetFound", "yes" if found else "no")
            nmacro(f"case{w}{nm}DetShift", str(r["det_anchor_f"] - (m["start_f"] + m["anchors"]["pelvis_v_up_peak"]))
                   if (found and m is not None and r["det_anchor_f"] is not None) else "--")
    # lateral lean by lesion side (participant's own right = +): the one-sided hemispheric or brainstem lesions of
    # the patient sheet (tug_common.PX_SHEET; until 2026-11-10: the seven LMCA / RMCA patients of the co-author's notebook)
    lesion = {f"stroke_{k}": v for k, v in tc.LESION_SIDE.items()}
    side_of = {f"stroke_{k}": tc.LESION[k]["side"] for k in tc.LESION_SIDE}
    lean = {}
    for les, nm in (("left", "Left"), ("right", "Right")):
        vals = [(prof[k][f"{t}_leanLR_mean"], t) for k in S_ALL if side_of.get(k) == les for t in ("rise", "sitdown")
                if prof[k].get(f"{t}_leanLR_mean") is not None]
        lean[les] = vals
        nmacro(f"lean{nm}N", str(sum(side_of.get(k) == les for k in S_ALL)))
        nmacro(f"lean{nm}NVals", str(len(vals)))
        nmacro(f"lean{nm}NToLeft", str(sum(v < 0 for v, _ in vals)))
        nmacro(f"lean{nm}Min", f"{min(v for v, _ in vals):+.1f}")
        nmacro(f"lean{nm}Max", f"{max(v for v, _ in vals):+.1f}")
        nmacro(f"lean{nm}OutN", str(sum(not ref[f"{t}_leanLR_mean"]["p2_5"] <= v <= ref[f"{t}_leanLR_mean"]["p97_5"]
                                        for v, t in vals)))
    to_left = {les: np.mean([v < 0 for v, _ in vals]) for les, vals in lean.items()}
    assert all(v < 0 for v, t in lean["left"] if not ref[f"{t}_leanLR_mean"]["p2_5"] <= v <= ref[f"{t}_leanLR_mean"]["p97_5"]), \
        "R4 says: the values of the left-sided lesions outside the control band all point to the left"
    assert to_left["left"] >= 0.75 and 0.3 <= to_left["right"] <= 0.7, \
        ("R4 says: most mean lateral leans of the patients with a left-sided lesion point to the (non-paretic) left, "
         "and those with a right-sided lesion show no consistent direction", to_left)
    lines = ["\\begin{tabular}{lllcccccc}", "\\toprule",
             " & & & \\multicolumn{3}{c}{Sit-to-stand} & \\multicolumn{3}{c}{Stand-to-sit} \\\\",
             "\\cmidrule(lr){4-6} \\cmidrule(lr){7-9}",
             "Patient & Lesion & Paretic side & Mean & Peak right & Peak left & Mean & Peak right & Peak left \\\\",
             "\\midrule"]
    for les in ("left", "right"):              # left-sided lesions first, then right-sided
        if les == "right":
            lines.append("\\midrule")
        for k in S_ALL:
            if side_of.get(k) != les:
                continue
            p = prof[k]
            cells = []
            for t in ("rise", "sitdown"):
                cells += [f"${p[f'{t}_{m}']:+.1f}$" if p.get(f"{t}_{m}") is not None else "--"
                          for m in ("leanLR_mean", "leanLR_peak_right", "leanLR_peak_left")]
            lines.append(f"{int(k[-3:])} & {lesion[k]} & {tc.PARETIC_SIDE[lesion[k]]} & " + " & ".join(cells) + " \\\\")
    cells = []
    for t in ("rise", "sitdown"):
        for m in ("leanLR_mean", "leanLR_peak_right", "leanLR_peak_left"):
            r = ref[f"{t}_{m}"]
            cells.append(f"${r['p2_5']:+.1f}$ to ${r['p97_5']:+.1f}$")
    nr, ns = ref["rise_leanLR_mean"]["n"], ref["sitdown_leanLR_mean"]["n"]
    lines += ["\\midrule", f"Controls, 2.5th to 97.5th percentile ($n$ = {nr}" + (f" / {ns}" if ns != nr else "") +
              ") & & & " + " & ".join(cells) + " \\\\", "\\bottomrule", "\\end{tabular}"]
    open(os.path.join(OUT, "tab_lean_lesion.tex"), "w").write("\n".join(lines) + "\n")
    # the deviation profile (Fig. 6): patients in the order of the stopwatch TUG time
    rows = []
    for k in sorted(S_ALL, key=lambda k: clin[k]["tug"]):
        pid = int(k[-3:])
        rows.append(dict(patient=pid, lesion=lesion.get(k, ""), tug=clin[k]["tug"],
                         z={m: z(k, m) for m, _, _ in PROFILE}, value={m: prof[k].get(m) for m, _, _ in PROFILE},
                         n_abs_z_gt2=int(sum(abs(v) > 2 for v in (z(k, m) for m, _, _ in PROFILE) if v is not None))))
    tugs = sorted((r["tug"], r["patient"]) for r in rows)
    # the four patients with nearly the same stopwatch time (the closest run of four)
    best = min(range(len(tugs) - 3), key=lambda i: tugs[i + 3][0] - tugs[i][0])
    four = tugs[best:best + 4]
    nmacro("profFourTugMin", _f(four[0][0], 1))
    nmacro("profFourTugMax", _f(four[-1][0], 1))
    nmacro("profFourList", ", ".join(str(p) for _, p in sorted(four, key=lambda t: t[1])[:-1]) + " and "
           + str(sorted(four, key=lambda t: t[1])[-1][1]))
    for r in rows:
        nmacro(f"profP{NUMWORD[r['patient']]}NAbsZ", str(r["n_abs_z_gt2"]))
        for m, short in PROFILE_MACRO.items():
            v = r["z"][m]
            nmacro(f"profP{NUMWORD[r['patient']]}{short}", f"{v:+.1f}" if v is not None else "--")
    nz = [r["n_abs_z_gt2"] for r in rows]
    nmacro("profNAbsZMin", str(min(nz)))
    nmacro("profNAbsZMax", str(max(nz)))
    nmacro("profNAbsZMedian", f"{np.median(nz):.0f}")
    nmacro("profNBiomarkers", str(len(PROFILE)))
    # how often a control deviates: each control against the other controls (leave-one-out); and the profile against
    # an age-adjusted reference, a Theil-Sen line of the (log) biomarker on age in the controls with the robust z of
    # the residual (review of 2026-10-28)
    cols = [m for m, _, _ in PROFILE]

    def tval(k, m):
        v = prof[k].get(m)
        if v is None or not np.isfinite(v) or (m in LOG_Z and v <= 0):
            return None
        return np.log(v) if m in LOG_Z else float(v)

    def plain_ref(keys, m):
        v = np.array([x for x in (tval(k, m) for k in keys) if x is not None])
        return 0.0, np.median(v), 0.0, 1.4826 * np.median(np.abs(v - np.median(v)))

    def age_ref(keys, m):
        xy = np.array([(clin[k]["age"], x) for k in keys for x in [tval(k, m)] if x is not None], float)
        slope, icpt, _, _ = stats.theilslopes(xy[:, 1], xy[:, 0])
        res = xy[:, 1] - (icpt + slope * xy[:, 0])
        return slope, icpt, np.median(res), 1.4826 * np.median(np.abs(res - np.median(res)))

    def n_dev(k, refs):
        zs = []
        for m in cols:
            x, (b1, b0, c0, s) = tval(k, m), refs[m]
            if x is not None and s > 0:
                zs.append((x - (b0 + b1 * clin[k]["age"]) - c0) / s)
        return sum(abs(z) > 2 for z in zs), zs

    plain = {m: plain_ref(H_ALL, m) for m in cols}
    assert [n_dev(f"stroke_patient{r['patient']:03d}", plain)[0] for r in rows] == nz, "the leave-one-out z is the z of Fig. 6"
    loo = [n_dev(k, {m: plain_ref([x for x in H_ALL if x != k], m) for m in cols})[0] for k in H_ALL]
    nmacro("profCtrlNAbsZMedian", f"{np.median(loo):.0f}")
    nmacro("profCtrlNAbsZMax", str(max(loo)))
    nmacro("profCtrlNAtLeastPatMin", str(sum(x >= min(nz) for x in loo)))
    nmacro("profLooP", p_rel(stats.mannwhitneyu(nz, loo, alternative="two-sided").pvalue))
    aged = {m: age_ref(H_ALL, m) for m in cols}
    nz_age, kept, flagged = [], 0, 0
    for r in rows:
        k = f"stroke_patient{r['patient']:03d}"
        n, zs = n_dev(k, aged)
        nz_age.append(n)
        z0 = [r["z"][m] for m in cols]
        za = {m: z for m, z in zip([m for m in cols if tval(k, m) is not None and aged[m][3] > 0], zs)}
        flagged += sum(z is not None and abs(z) > 2 for z in z0)
        kept += sum(z is not None and abs(z) > 2 and abs(za.get(m, 0)) > 2 for m, z in zip(cols, z0))
    loo_age = [n_dev(k, {m: age_ref([x for x in H_ALL if x != k], m) for m in cols})[0] for k in H_ALL]
    nmacro("profAgeNAbsZMedian", f"{np.median(nz_age):.0f}")
    nmacro("profAgeCtrlNAbsZMedian", f"{np.median(loo_age):.0f}")
    nmacro("profAgeFlagged", str(flagged))
    nmacro("profAgeKept", str(kept))
    nmacro("profAgeOlderN", str(sum(clin[k]["age"] > max(clin[x]["age"] for x in H_ALL) for k in S_ALL)))
    # the side of the body nearer the camera in each transition, and the side-specific measures of the two case
    # patients against the controls recorded from the same side
    side = _near_side(coh, ev)
    for t, tt in (("rise", "Rise"), ("sitdown", "Sit")):
        nmacro(f"side{tt}RightNearS", str(sum(side.get((k, t)) == "right" for k in S_ALL)))
        nmacro(f"side{tt}RightNearH", str(sum(side.get((k, t)) == "right" for k in H_ALL)))
        for m, nm in ((f"{t}_knee_R_minus_L", "KneeAsym"), (f"{t}_leanLR_mean", "LeanLR")):
            for pid, w in CASES.items():
                k = f"stroke_patient{pid:03d}"
                v = _finite([prof[x].get(m) for x in H_ALL if side.get((x, t)) == side.get((k, t))])
                med, mad = np.median(v), 1.4826 * np.median(np.abs(v - np.median(v)))
                lo, hi = np.percentile(v, 2.5), np.percentile(v, 97.5)
                nmacro(f"case{w}{tt}{nm}SideZ", f"{(prof[k][m] - med) / mad:+.1f}")
                nmacro(f"case{w}{tt}{nm}SideOut", "inside" if lo <= prof[k][m] <= hi else "outside")
                nmacro(f"case{w}{tt}{nm}SideN", str(len(v)))    # for the reply to the reviewers; not in the text
    json.dump(_jsonable(dict(columns=[dict(key=m, name=nm, group=g) for m, nm, g in PROFILE], rows=rows,
                             reference={m: ref[m] for m in ref}, cases=list(CASES),
                             profiles={k: prof[k] for k in H_ALL + S_ALL}, lesion=lesion,
                             controls_leave_one_out=dict(zip(H_ALL, loo)),
                             age_adjusted=dict(patients={r["patient"]: n for r, n in zip(rows, nz_age)},
                                               controls_leave_one_out=dict(zip(H_ALL, loo_age)),
                                               flagged=flagged, kept=kept),
                             near_side={f"{k}:{t}": v for (k, t), v in side.items()})),
              open(os.path.join(OUT, "deviation_profile.json"), "w"), indent=1)


GAIT = [("n_steps", "Steps", "Steps per walk", 1, 1.0), ("step_len_mm", "StepLen", "Step length, m", 2, 1e-3),
        ("speed_steps_m_s", "Speed", "Walking speed, m/s", 2, 1.0), ("cadence_events", "Cad", "Cadence, steps/min", 0, 1.0)]


def gait_measures():
    """Step measures of the two TUG walks (user, 2026-11-04: add the gait analysis of gait_quick_check.md): the rows of
    tables/gait_quick_check.json (scripts/checks/gait_quick_check.py, side-view pose, IMU vertical; run it first),
    manual walk windows and the automatic ones (end of the fast phase of the NTU rise to the first detected turn, end of
    the first turn to the second). Each participant: the mean of the two walks. Controls against patients with the
    paper's tests, the age-adjusted ratio, the agreement of the automatic with the manual walks, Supplementary Table 5
    (tab_gait.tex). Only the measures that the note keeps: step count, step length, speed from the steps, cadence."""
    G = json.load(open(os.path.join(OUT, "gait_quick_check.json")))
    clin = _clinical()
    H, S = _rosters(clin)
    side = [r for r in G["rows"] if r["view"] == "chd"]
    assert {r["key"] for r in side if r["window"] == "manual"} == set(H) | set(S), "gait roster: the 52 + 17"

    def per_subject(win, m):
        return _gait_per_subject(side, win, m)
    res = {}
    for win, wt in (("manual", "Man"), ("auto_bounds", "Auto")):
        for m, nm, _, nd, sc in GAIT:
            v = per_subject(win, m)
            c = _compare([v[k] * sc for k in H if k in v], [v[k] * sc for k in S if k in v])
            res[win, m] = c
            nmacro(f"gait{nm}{wt}H", _f(c["mean_h"], nd))
            nmacro(f"gait{nm}{wt}SdH", _f(c["sd_h"], nd))
            nmacro(f"gait{nm}{wt}S", _f(c["mean_s"], nd))
            nmacro(f"gait{nm}{wt}SdS", _f(c["sd_s"], nd))
            nmacro(f"gait{nm}{wt}P", p_rel(c["p"]))
            nmacro(f"gait{nm}{wt}Auroc", _f(c["auroc"], 2))
        nmacro(f"gait{wt}NH", str(res[win, "n_steps"]["n_h"]))
        nmacro(f"gait{wt}NS", str(res[win, "n_steps"]["n_s"]))
    for w, wn in (("walkTUG", "Out"), ("walk02TUG", "Back")):
        ks = {r["key"] for r in side if r["window"] == "auto_bounds" and r["walk"] == w}
        nmacro(f"gaitAuto{wn}NH", str(len(ks & set(H))))
        nmacro(f"gaitAuto{wn}NS", str(len(ks & set(S))))
    strong = ["n_steps", "step_len_mm", "speed_steps_m_s"]
    pmax = max(res["auto_bounds", m]["p"] for m in strong)
    assert pmax < 0.05 and all(res["manual", m]["p"] < 0.05 for m in strong), \
        "R3 says: the step count, step length and walking speed differ between the groups in both windows"
    assert res["manual", "cadence_events"]["auroc"] < min(res["manual", m]["auroc"] for m in strong), \
        "R3 says: the cadence differed less"
    nmacro("gaitAutoStrongPMax", p_rel(pmax))
    # the automatic walks against the manual walks: same participant and walk
    pair = {}
    for r in side:
        if r["window"] in ("manual", "auto_bounds"):
            pair.setdefault((r["key"], r["walk"]), {})[r["window"]] = r
    both = [d for d in pair.values() if len(d) == 2]
    nmacro("gaitAgreeNWalks", str(len(both)))
    agree = {}
    for m, nm, _, _, _ in GAIT:
        xy = np.array([(d["manual"][m], d["auto_bounds"][m]) for d in both
                       if d["manual"][m] is not None and d["auto_bounds"][m] is not None], float)
        agree[m] = stats.pearsonr(xy[:, 0], xy[:, 1])[0]
        nmacro(f"gait{nm}AgreeR", _f(agree[m], 2))
    ti = [w["tiou_auto_bounds"] for w in G["windows"] if w.get("tiou_auto_bounds") is not None]
    nmacro("gaitAutoTiouMedian", _f(np.median(ti), 2))
    # age-adjusted ratio (manual windows), as for the phase durations
    adj = {}
    for m, nm, _, _, sc in GAIT[:3]:
        v = per_subject("manual", m)
        a = _age_adjusted([(k in S, clin[k]["age"], v[k] * sc) for k in H + S if k in v])
        adj[m] = a
        nmacro(f"gaitAdj{nm}Gmr", _f(a["gmr"], 2))
        nmacro(f"gaitAdj{nm}GmrLo", _f(a["gmr_lo"], 2))
        nmacro(f"gaitAdj{nm}GmrHi", _f(a["gmr_hi"], 2))
        nmacro(f"gaitAdj{nm}P", p_rel(a["p"]))
    # the two case patients against the controls (manual windows, robust z as in the deviation profile)
    cz = {}
    for pid, w in CASES.items():
        k = f"stroke_patient{pid:03d}"
        for m, nm, _, nd, sc in GAIT[:3]:
            v = per_subject("manual", m)
            ctl = np.array([v[x] * sc for x in H])
            med, mad = np.median(ctl), 1.4826 * np.median(np.abs(ctl - np.median(ctl)))
            cz[pid, m] = (v[k] * sc - med) / mad
            nmacro(f"case{w}Gait{nm}", _f(v[k] * sc, nd))
            nmacro(f"case{w}Gait{nm}Z", f"{cz[pid, m]:+.1f}")
            if pid == min(CASES):
                nmacro(f"refGait{nm}Median", _f(med, nd))
    assert abs(cz[10, "speed_steps_m_s"]) < 2 and cz[10, "n_steps"] > 0 and cz[10, "step_len_mm"] < 0, \
        "R4 says: patient 10 walked at a speed close to the controls' with more and shorter steps"
    # Supplementary Table 5
    rm, ra = res["manual", "n_steps"], res["auto_bounds", "n_steps"]
    lines = ["\\begin{tabular}{lccccccccc}", "\\toprule",
             f" & \\multicolumn{{4}}{{c}}{{Manual walk windows ({rm['n_h']} / {rm['n_s']})}} & "
             f"\\multicolumn{{4}}{{c}}{{Automated walk windows ({ra['n_h']} / {ra['n_s']})}} & \\\\",
             "\\cmidrule(lr){2-5} \\cmidrule(lr){6-9}",
             "Measure & Controls & Patients & $p$ & AUROC & Controls & Patients & $p$ & AUROC & "
             f"$r$ ({len(both)} walks) \\\\", "\\midrule"]
    for m, nm, name, nd, sc in GAIT:
        a, b = res["manual", m], res["auto_bounds", m]
        lines.append(f"{name} & {_pm(a['mean_h'], a['sd_h'], nd)} & {_pm(a['mean_s'], a['sd_s'], nd)} & {p_tab(a['p'])} & "
                     f"{a['auroc']:.2f} & {_pm(b['mean_h'], b['sd_h'], nd)} & {_pm(b['mean_s'], b['sd_s'], nd)} & "
                     f"{p_tab(b['p'])} & {b['auroc']:.2f} & {agree[m]:.2f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(OUT, "tab_gait.tex"), "w").write("\n".join(lines) + "\n")
    json.dump(_jsonable(dict(source="tables/gait_quick_check.json (scripts/checks/gait_quick_check.py)",
                             groups={f"{w}:{m}": c for (w, m), c in res.items()}, agreement_r=agree,
                             age_adjusted=adj)), open(os.path.join(OUT, "gait_measures.json"), "w"), indent=1)


TINETTI_GAIT = ["Tinetti_gait", "Tinetti_stepLH", "Tinetti_footClear", "Tinetti_stepSym", "Tinetti_stepCont",
                "Tinetti_path", "Tinetti_trunk", "Tinetti_walk"]       # the gait items (Tinetti_gait: initiation)
TINETTI_BAL = ["Tinetti_sitBal", "Tinetti_riseChair", "Tinetti_numRise", "Tinetti_immedBal", "Tinetti_standBal",
               "Tinetti_nudge", "Tinetti_eyesClosed", "Tinetti_turn", "Tinetti_sitDown"]
LESION_WORDS = {"LMCA": "left MCA", "RMCA": "right MCA", "Lbrainstem": "left brainstem",
                "Lcerebellar": "left cerebellum", "Rcerebellar(clinical)": "right cerebellum (clinical)",
                "Bposterior, Lcerebellar, LMCA": "bilateral posterior, left cerebellum, left MCA",
                "cerebellar(clinical)": "cerebellum (clinical)", "BMCA": "bilateral MCA"}
CORR_MEASURES = [("tug", "Stopwatch TUG time"), ("sit2standTUG", "Sit-to-stand duration"),
                 ("walkTUG", "Walk-out duration"), ("turn01TUG", "First-turn duration"),
                 ("walk02TUG", "Walk-back duration"), ("turn02TUG", "Second-turn duration"),
                 ("stand2sitTUG", "Stand-to-sit duration"), ("n_dev", "Deviating biomarkers ($|z| > 2$)"),
                 ("n_steps", "Steps per walk"), ("step_len_mm", "Step length"), ("speed_steps_m_s", "Walking speed")]
CORR_SCORES = [("tin_bal", "Tinetti balance"), ("tin_gait", "Tinetti gait"), ("nihss_ass", "NIHSS at assessment"),
               ("mrc_leg", "MRC grade, weaker leg"), ("mrc_arm", "MRC grade, weaker arm"), ("moca", "MoCA")]


def _gait_per_subject(rows, win, m):
    """Participant -> mean of a step measure over the walks with a value (side-view rows of gait_quick_check.json)."""
    v = {}
    for r in rows:
        if r["window"] == win and r[m] is not None and np.isfinite(r[m]):
            v.setdefault(r["key"], []).append(r[m])
    return {k: float(np.mean(x)) for k, x in v.items()}


def _patient_scores():
    """stroke_patientNNN -> the clinical scores of the patient sheet (tug_common.PX_SHEET): Tinetti balance and gait
    scores (the item sums; they must add up to the sheet's total, and match its balance and gait totals where it has
    them, as the 11-09 sheet did), NIHSS at admission and at assessment, MRC grade of each limb and of the weaker
    arm and leg, MoCA (None where the sheet holds no MoCA score)."""
    out = {}
    for pid, r in tc.patient_sheet().items():
        bal, gait = sum(int(r[c]) for c in TINETTI_BAL), sum(int(r[c]) for c in TINETTI_GAIT)
        assert bal + gait == int(r["Tinetti_total"]), ("Tinetti total", pid)
        assert "Tinetti_balance" not in r or (bal, gait) == (int(r["Tinetti_balance"]), int(r["Tinetti_gaitTotal"])), \
            ("Tinetti balance and gait totals", pid)
        mrc = {c: float(r[c]) for c in ("ulR", "ulL", "llR", "llL")}
        moca = r["moca"].strip()
        out[f"stroke_{pid}"] = dict(sex=r["Sex"].strip(), tin_bal=bal, tin_gait=gait, nihss_adm=int(r["adm-nihss"]),
                                    nihss_ass=int(r["ass-nihss"]), mrc=mrc, mrc_arm=min(mrc["ulR"], mrc["ulL"]),
                                    mrc_leg=min(mrc["llR"], mrc["llL"]), moca=int(moca) if moca.isdigit() else None)
    return out


def table_patients():
    """Supplementary Table 6 and its summary macros (user, 2026-11-10, the co-author's request: describe the patient
    population): the co-author's patient sheet, corrected on 2026-11-13 (age, sex, stroke type, rough lesion location,
    NIHSS at admission and at assessment, MRC grade of each limb, Tinetti balance and gait scores, MoCA)."""
    clin = _clinical()
    _, S = _rosters(clin)
    S = sorted(S)
    sc = _patient_scores()
    assert sorted(sc) == S, "patient sheet: the 17 patients"
    les = {k: tc.LESION[k.replace("stroke_", "")] for k in S}
    sex = [sc[k]["sex"] for k in S]
    assert sorted(set(sex)) == ["F", "M"], sex
    nmacro("patMenN", str(sex.count("M")))
    nmacro("patWomenN", str(sex.count("F")))
    typ = [les[k]["type"] for k in S]
    assert typ.count("ischaemic") + typ.count("haemorrhagic") == len(S)
    nmacro("patIschN", str(typ.count("ischaemic")))
    nmacro("patHaemN", str(typ.count("haemorrhagic")))
    for nm, f in (("Adm", "nihss_adm"), ("Ass", "nihss_ass")):
        x = [sc[k][f] for k in S]
        nmacro(f"patNihss{nm}Median", f"{np.median(x):g}")
        nmacro(f"patNihss{nm}Min", str(min(x)))
        nmacro(f"patNihss{nm}Max", str(max(x)))
    # lesion: one-sided hemispheric or brainstem (left / right), cerebellum, both sides
    grp = {k: (les[k]["side"] if les[k]["paretic"] else ("both" if les[k]["side"] == "both" else "cerebellum"))
           for k in S}
    assert all(les[k]["region"] == "cerebellum" for k in S if grp[k] == "cerebellum")
    for g, nm in (("left", "Left"), ("right", "Right"), ("cerebellum", "Cereb"), ("both", "Both")):
        nmacro(f"patLes{nm}N", str(sum(v == g for v in grp.values())))
    for nm, f in (("TinBal", "tin_bal"), ("TinGait", "tin_gait")):
        x = [sc[k][f] for k in S]
        nmacro(f"pat{nm}Median", f"{np.median(x):g}")
        nmacro(f"pat{nm}Min", str(min(x)))
        nmacro(f"pat{nm}Max", str(max(x)))
    nmacro("patMocaN", str(sum(sc[k]["moca"] is not None for k in S)))
    lines = ["\\begin{tabular}{rrclllccccccc}", "\\toprule",
             " & & & & & & \\multicolumn{2}{c}{NIHSS} & \\multicolumn{2}{c}{MRC grade, right / left} & "
             "\\multicolumn{2}{c}{Tinetti} & \\\\",
             "\\cmidrule(lr){7-8} \\cmidrule(lr){9-10} \\cmidrule(lr){11-12}",
             "Patient & Age, years & Sex & Stroke & Lesion & Region & Admission & Assessment & Arm & Leg & Balance & "
             "Gait & MoCA \\\\", "\\midrule"]
    for k in S:
        s, l, m = sc[k], les[k], sc[k]["mrc"]
        lines.append(f"{int(k[-3:])} & {clin[k]['age']:.0f} & {s['sex']} & {l['type']} & {LESION_WORDS[l['code']]} & "
                     f"{l['region']} & {s['nihss_adm']} & {s['nihss_ass']} & {m['ulR']:g} / {m['ulL']:g} & "
                     f"{m['llR']:g} / {m['llL']:g} & {s['tin_bal']} & {s['tin_gait']} & "
                     f"{s['moca'] if s['moca'] is not None else '--'} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(OUT, "tab_patients.tex"), "w").write("\n".join(lines) + "\n")
    # the same rows for the review deck of 2026-11-12 (scripts/build_pxinfo_deck.js)
    json.dump(_jsonable([dict(patient=int(k[-3:]), age=clin[k]["age"], sex=sc[k]["sex"], type=les[k]["type"],
                              lesion=LESION_WORDS[les[k]["code"]], label=les[k]["label"], side=les[k]["side"],
                              paretic=les[k]["paretic"], region=les[k]["region"], group=grp[k],
                              nihss_adm=sc[k]["nihss_adm"], nihss_ass=sc[k]["nihss_ass"], mrc=sc[k]["mrc"],
                              tin_bal=sc[k]["tin_bal"], tin_gait=sc[k]["tin_gait"], moca=sc[k]["moca"],
                              tug=clin[k]["tug"]) for k in S]),
              open(os.path.join(OUT, "patients.json"), "w"), indent=1)


def _spearman_ci(x, y):
    """Spearman's rho, its two-sided p (scipy) and the 95 % CI from Fisher's z transformation (SE 1 / sqrt(n - 3)).
    A percentile bootstrap CI was tried first (2026-11-10): with n = 17 and the tied clinical scores it disagreed with
    the p-value in five cells (p < 0.05 with 0 inside the CI, or the reverse); the Fisher CI agrees with p in all."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    r, p = stats.spearmanr(x, y)
    z, se = np.arctanh(r), 1 / np.sqrt(len(x) - 3)
    return dict(rho=float(r), p=float(p), n=len(x), lo=float(np.tanh(z - 1.96 * se)), hi=float(np.tanh(z + 1.96 * se)))


def clinical_correlations():
    """Exploratory correlations in the patients (user, 2026-11-10, the co-author's request): Spearman's rho between
    the clinical scores of the patient sheet (Tinetti balance and gait, NIHSS at assessment, i.e. the score closest to
    the recording, MRC grade of the weaker leg and arm, MoCA) and the stopwatch time, the six annotated phase
    durations, the number of deviating biomarkers
    (|z| > 2, Fig. 6, tables/deviation_profile.json) and the step measures (manual walk windows); unadjusted p,
    Fisher-z 95 % CI; Supplementary Table 7 (tab_clinical_corr.tex), tables/clinical_correlations.json."""
    clin = _clinical()
    _, S = _rosters(clin)
    S = sorted(S)
    sc = _patient_scores()
    prof = json.load(open(os.path.join(OUT, "deviation_profile.json")))
    ndev = {f"stroke_patient{r['patient']:03d}": r["n_abs_z_gt2"] for r in prof["rows"]}
    G = json.load(open(os.path.join(OUT, "gait_quick_check.json")))
    side = [r for r in G["rows"] if r["view"] == "chd"]
    gait = {m: _gait_per_subject(side, "manual", m) for m in ("n_steps", "step_len_mm", "speed_steps_m_s")}
    val = {k: dict(tug=clin[k]["tug"], n_dev=ndev[k], **{p: clin[k][p] for p in TUG_PH},
                   **{m: gait[m].get(k) for m in gait}) for k in S}
    res = {}
    for m, _ in CORR_MEASURES:
        for c, _ in CORR_SCORES:
            ks = [k for k in S if val[k][m] is not None and sc[k][c] is not None]
            res[m, c] = _spearman_ci([val[k][m] for k in ks], [sc[k][c] for k in ks])
            assert (res[m, c]["p"] < 0.05) == (res[m, c]["lo"] > 0 or res[m, c]["hi"] < 0), ("CI against p", m, c)
    sig = {c: {m for m, _ in CORR_MEASURES if res[m, c]["p"] < 0.05} for c, _ in CORR_SCORES}
    allm = {m for m, _ in CORR_MEASURES}
    assert sig["tin_gait"] == allm - {"stand2sitTUG"}, \
        ("R5 says: the Tinetti gait score correlated with every measure except the stand-to-sit duration", sig["tin_gait"])
    # since the corrected sheet of 2026-11-13 (corrected clinical items; NIHSS at
    # assessment): the balance score no longer correlates with the deviation count, and the NIHSS correlates with the
    # stand-to-sit duration (R5 and the discussion of 2026-11-10 said neither)
    assert sig["tin_bal"] == {"tug", "sit2standTUG", "turn01TUG", "turn02TUG", "n_steps"}, \
        ("the balance score correlated with the sit-to-stand and turn durations, the step count and the stopwatch "
         "time only", sig["tin_bal"])
    assert sig["nihss_ass"] == {"stand2sitTUG"} and not (sig["mrc_leg"] | sig["mrc_arm"]), \
        ("the NIHSS score correlated with the stand-to-sit duration only, the MRC grades with no measure",
         sig["nihss_ass"], sig["mrc_leg"], sig["mrc_arm"])
    assert sig["moca"] == {"turn01TUG"}, ("the MoCA correlated with the first-turn duration only", sig["moca"])
    for c in ("tin_bal", "tin_gait"):            # lower score: longer, more deviations, more and shorter steps, slower
        for m in sig[c]:
            assert (res[m, c]["rho"] > 0) == (m in ("step_len_mm", "speed_steps_m_s")), (m, c)
    assert res["stand2sitTUG", "nihss_ass"]["rho"] > 0, "higher NIHSS: longer stand-to-sit"
    r5 = [res[p, "tin_gait"]["rho"] for p in TUG_PH if p != "stand2sitTUG"]
    nmacro("ccTinGaitDurMin", f"{min(r5):.2f}")
    nmacro("ccTinGaitDurMax", f"{max(r5):.2f}")
    st_ = [abs(res[m, "tin_gait"]["rho"]) for m in ("n_steps", "step_len_mm", "speed_steps_m_s")]
    nmacro("ccTinGaitStepAbsMin", f"{min(st_):.2f}")
    nmacro("ccTinGaitStepAbsMax", f"{max(st_):.2f}")
    nmacro("ccTinGaitDev", f"{res['n_dev', 'tin_gait']['rho']:.2f}")
    nmacro("ccTinGaitTug", f"{res['tug', 'tin_gait']['rho']:.2f}")
    rb = [res[p, "tin_bal"]["rho"] for p in ("sit2standTUG", "turn01TUG", "turn02TUG")]
    nmacro("ccTinBalDurMin", f"{min(rb):.2f}")
    nmacro("ccTinBalDurMax", f"{max(rb):.2f}")
    nmacro("ccTinBalSteps", f"{res['n_steps', 'tin_bal']['rho']:.2f}")
    nmacro("ccTinBalDev", f"{res['n_dev', 'tin_bal']['rho']:.2f}")
    nmacro("ccTinBalTug", f"{res['tug', 'tin_bal']['rho']:.2f}")
    # ccImpMaxAbs (the NIHSS and the MRC grades together, 2026-11-10) is gone: the NIHSS now correlates with one measure
    nmacro("ccMrcMaxAbs", f"{max(abs(res[m, c]['rho']) for m, _ in CORR_MEASURES for c in ('mrc_leg', 'mrc_arm')):.2f}")
    nmacro("ccNihssSitDown", f"{res['stand2sitTUG', 'nihss_ass']['rho']:.2f}")
    nmacro("ccNihssOtherMaxAbs",
           f"{max(abs(res[m, 'nihss_ass']['rho']) for m, _ in CORR_MEASURES if m != 'stand2sitTUG'):.2f}")
    nmacro("ccMocaN", str(res["tug", "moca"]["n"]))
    nmacro("ccMocaTurnOne", f"{res['turn01TUG', 'moca']['rho']:.2f}")
    nmacro("ccN", str(res["tug", "tin_bal"]["n"]))
    nmacro("ccNTurnTwo", str(res["turn02TUG", "tin_bal"]["n"]))
    assert {res[m, "moca"]["n"] for m, _ in CORR_MEASURES} == {res["tug", "moca"]["n"]}
    lines = ["\\begin{tabular}{l" + "c" * len(CORR_SCORES) + "}", "\\toprule",
             "Measure & " + " & ".join(nm for _, nm in CORR_SCORES) + " \\\\", "\\midrule"]
    for m, nm in CORR_MEASURES:
        cells = []
        for c, _ in CORR_SCORES:
            r = res[m, c]
            cells.append(f"${r['rho']:.2f}$ [${r['lo']:.2f}$, ${r['hi']:.2f}$]" + ("$^{*}$" if r["p"] < 0.05 else ""))
        lines.append(f"{nm} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(OUT, "tab_clinical_corr.tex"), "w").write("\n".join(lines) + "\n")
    # robustness, for the review deck only (not in the paper): Benjamini-Hochberg over all the tests and within the
    # Tinetti tests; the weaker-leg against the weaker-arm grade (Williams' t for two dependent correlations that
    # share the measure, applied to Spearman's rho); the NIHSS without patient 11 (a high-NIHSS patient)
    def bh(p):
        p = np.asarray(p, float)
        o, m = np.argsort(p), len(p)
        q = np.empty(m)
        q[o] = np.minimum(1, np.minimum.accumulate((p[o] * m / np.arange(1, m + 1))[::-1])[::-1])
        return q
    keys = [(m, c) for m, _ in CORR_MEASURES for c, _ in CORR_SCORES]
    q_all = dict(zip(keys, bh([res[k]["p"] for k in keys])))
    tk = [k for k in keys if k[1] in ("tin_bal", "tin_gait")]
    q_tin = dict(zip(tk, bh([res[k]["p"] for k in tk])))
    will = {}
    for m, _ in CORR_MEASURES:
        ks = [k for k in S if val[k][m] is not None]
        n = len(ks)
        r12, r13 = res[m, "mrc_leg"]["rho"], res[m, "mrc_arm"]["rho"]
        r23 = stats.spearmanr([sc[k]["mrc_leg"] for k in ks], [sc[k]["mrc_arm"] for k in ks])[0]
        det = 1 - r12 ** 2 - r13 ** 2 - r23 ** 2 + 2 * r12 * r13 * r23
        t = (r12 - r13) * np.sqrt((n - 1) * (1 + r23) / (2 * (n - 1) / (n - 3) * det + ((r12 + r13) / 2) ** 2 * (1 - r23) ** 3))
        will[m] = dict(leg=r12, arm=r13, r_leg_arm=r23, t=t, p=2 * stats.t.sf(abs(t), n - 3), n=n)
    no11 = {}
    for m, _ in CORR_MEASURES:
        ks = [k for k in S if k != "stroke_patient011" and val[k][m] is not None]
        no11[m] = _spearman_ci([val[k][m] for k in ks], [sc[k]["nihss_ass"] for k in ks])
    assert all(v["p"] >= 0.05 for v in no11.values()), "the review deck says: without patient 11, no NIHSS correlation"
    robust = dict(bh_all=dict(m=len(keys), n_q05=int(sum(q < 0.05 for q in q_all.values())),
                              q_min=float(min(q_all.values()))),
                  bh_tinetti=dict(m=len(tk), n_q05=int(sum(q < 0.05 for q in q_tin.values())),
                                  q={f"{m}:{c}": float(q) for (m, c), q in q_tin.items()}),
                  q_all={f"{m}:{c}": float(q) for (m, c), q in q_all.items()},
                  williams_leg_arm=will, nihss_without_patient11=no11)
    json.dump(_jsonable(dict(scores={k: sc[k] for k in S}, measures=val,
                             correlations={f"{m}:{c}": r for (m, c), r in res.items()}, robustness=robust)),
              open(os.path.join(OUT, "clinical_correlations.json"), "w"), indent=1)


def table_participants():
    """Table 1 of the revised manuscript: participants and recordings. One roster for every analysis (52 + 17, user
    2026-10-13): the participants, the scored recordings and the kinematic analysis are the same people."""
    sc = json.load(open(os.path.join(OUT, "tug_scores.json")))["cohorts"]
    clin = _clinical()
    H, S = _rosters(clin)
    assert (MACROS["nHealthySubjects"], MACROS["nBioHealthy"], MACROS["nHealthySideVideos"]) == (str(len(H)),) * 3, \
        ("one roster", len(H), MACROS["nHealthySubjects"], MACROS["nBioHealthy"], MACROS["nHealthySideVideos"])
    assert (MACROS["nStrokePatients"], MACROS["nBioStroke"], MACROS["nStrokeSideVideos"]) == (str(len(S)),) * 3
    tug_h = [clin[k]["tug"] for k in H if clin[k]["tug"]]
    tug_s = [clin[k]["tug"] for k in S if clin[k]["tug"]]
    age_h, age_s = [clin[k]["age"] for k in H], [clin[k]["age"] for k in S]
    rows = [("Participants", str(len(H)), str(len(S))),
            ("Age, years, mean $\\pm$ SD (range)",
             f"{np.mean(age_h):.1f} $\\pm$ {np.std(age_h, ddof=1):.1f} ({min(age_h):.0f}--{max(age_h):.0f})",
             f"{np.mean(age_s):.1f} $\\pm$ {np.std(age_s, ddof=1):.1f} ({min(age_s):.0f}--{max(age_s):.0f})"),
            ("Stopwatch TUG time, s, median (range)", f"{np.median(tug_h):.1f} ({min(tug_h):.1f}--{max(tug_h):.1f})",
             f"{np.median(tug_s):.1f} ({min(tug_s):.1f}--{max(tug_s):.1f})"),
            ("Side-view recordings (footage, h)", f"{MACROS['nHealthySideVideos']} ({MACROS['healthyHoursSide']})",
             f"{MACROS['nStrokeSideVideos']} ({MACROS['strokeHoursSide']})"),
            ("Annotated TUG frames", MACROS["tugFramesHealthy"], MACROS["tugFramesStroke"])]
    lines = ["\\begin{tabular}{lcc}", "\\toprule", " & Controls & Patients \\\\", "\\midrule"]
    lines += [f"{a} & {b} & {c} \\\\" for a, b, c in rows]
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(OUT, "tab_participants.tex"), "w").write("\n".join(lines) + "\n")
    nmacro("nSegHealthy", str(len(H)))
    nmacro("nSegStroke", str(len(S)))
    nmacro("nTugSwHealthy", str(len(tug_h)))
    assert sc["healthy"]["T"]["v1"]["n_videos"] == len(H) and sc["stroke"]["T"]["v1"]["n_videos"] == len(S)


RECOG = [("walkTUG", "route1_preds/majority", "Walk out", "AVA model"),
         ("walk02TUG", "route1_preds/majority", "Walk back", "AVA model"),
         ("sit2standTUG", "trans_ntu", "Sit-to-stand", "NTU model"),
         ("stand2sitTUG", "trans_ntu", "Stand-to-sit", "NTU model"),
         ("turn01TUG", TURN_DET, "First turn", "turn detector"),
         ("turn02TUG", TURN_DET, "Second turn", "turn detector")]


def table_recognition():
    """Table 2 (main text) and Supplementary Table 1 (full): recognition of each TUG component by the model that
    gives it, inside the TUG (window T), from tables/tug_per_phase.json."""
    ph = json.load(open(os.path.join(OUT, "tug_per_phase.json")))["cohorts"]
    main = ["\\begin{tabular}{llccccccc}", "\\toprule",
            "Component (model) & Group & Annotated & Frame recall & Recall, tIoU 0.3 & Precision, tIoU 0.3 & "
            "Mean tIoU & Onset error, s & Offset error, s \\\\", "\\midrule"]
    full = ["\\begin{tabular}{llcccccccccccc}", "\\toprule",       # group headings over columns 10-11, 12-13 and 14
            " & & & & & & & & & \\multicolumn{2}{c}{Onset error, s} & \\multicolumn{2}{c}{Offset error, s} & "
            "Errors at tIoU 0.5, s \\\\",
            "\\cmidrule(lr){10-11} \\cmidrule(lr){12-13} \\cmidrule(lr){14-14}",
            "Component (model) & Group & Annotated & Detected & Frame recall & R@0.3 & P@0.3 & R@0.5 & "
            "mean tIoU & abs & signed & abs & signed & onset / offset \\\\", "\\midrule"]
    for i, (base, det, cname, model) in enumerate(RECOG):
        for j, (tag, cn) in enumerate((("healthy", "Controls"), ("stroke", "Patients"))):
            r = ph[tag]["T"][f"{det}:{base}"]
            lab = f"{cname} ({model})" if j == 0 else ""
            main.append(f"{lab} & {cn} & {r['n_gt_bouts']} & {fmt(r['frame_recall'])} & {fmt(r['R03'])} & "
                        f"{fmt(r['P03'])} & {fmt(r['mtiou'])} & {fmt(r['onset_err'], 2)} & {fmt(r['offset_err'], 2)} \\\\")
            full.append(f"{lab} & {cn} & {r['n_gt_bouts']} & {r['n_pred']} & {fmt(r['frame_recall'])} & {fmt(r['R03'])} & "
                        f"{fmt(r['P03'])} & {fmt(r['R05'])} & {fmt(r['mtiou'])} & {fmt(r['onset_err'], 2)} & "
                        f"{sfmt(r['onset_err_signed'])} & {fmt(r['offset_err'], 2)} & {sfmt(r['offset_err_signed'])} & "
                        f"{fmt(r['onset_err05'], 2)} / {fmt(r['offset_err05'], 2)} \\\\")
        if i < len(RECOG) - 1:
            main.append("\\midrule")
            full.append("\\midrule")
    for L, name in ((main, "tab_recognition.tex"), (full, "tab_recognition_full.tex")):
        L += ["\\bottomrule", "\\end{tabular}"]
        open(os.path.join(OUT, name), "w").write("\n".join(L) + "\n")
    # range of the boundary errors of each turn (both groups, onset and offset)
    for base, nm in (("turn01TUG", "first"), ("turn02TUG", "second")):
        errs = [ph[t]["T"][f"{TURN_DET}:{base}"][e] for t in ("healthy", "stroke") for e in ("onset_err", "offset_err")]
        nmacro(f"{nm}TurnErrMin", fmt(min(errs), 2))
        nmacro(f"{nm}TurnErrMax", fmt(max(errs), 2))
    pr = [ph[t]["T"][f"trans_ntu:{b}"]["P03"] for t in ("healthy", "stroke") for b in ("sit2standTUG", "stand2sitTUG")]
    nmacro("ntuPrecisionMin", fmt(min(pr), 3))


def walk_as_stand():
    """The walking frames that the AVA model labelled as standing, against the walking time (window T, one row per
    recording): Spearman between the mean duration of the annotated walk bouts (walk out, walk back) and the share of
    the annotated walking frames that carry the label stand."""
    for tag in ("Healthy", "Stroke"):
        dur, share = [], []
        for pv in per_video_rows(T_ROOT[tag]):
            bouts = pv["walk_bout_length"]["bouts"]
            n = pv["per_class"]["walk"]["gt_frames"]
            if not bouts or not n:
                continue
            dur.append(np.mean([b["dur_sec"] for b in bouts]))
            share.append(pv["confusion"]["walk"].get("stand", 0) / n)
        rho, p = stats.spearmanr(dur, share)
        nmacro(f"walkStandRho{tag}", f"{rho:.2f}")
        nmacro(f"walkStandP{tag}", p_rel(p))
        nmacro(f"walkStandN{tag}", str(len(dur)))


# run records (batch_state.json: seconds per video and stage, model loading included) of the runs that produced the
# analysed outputs (2026-10-14): the patient run (tracking and identification, AVA model), the earlier control run whose
# identification the control results link to (tracking and identification), and the control results (AVA model)
RUN_PATIENTS = os.path.join(tc.CV, "runs", "remaining", "results", "corpus")
RUN_CONTROLS_TRACK = "/path/to/project/mct_autoanno/cv_pipeline/results/corpus"
RUN_RECORDS = {"stroke": {"TrackId": RUN_PATIENTS, "AVA": RUN_PATIENTS},
               "healthy": {"TrackId": RUN_CONTROLS_TRACK, "AVA": tc.COHORTS["healthy"]["results"]}}
TRACK_STAGES = ("track", "reid", "stitch", "subject")    # tracking, re-identification features, track linking, identification


def _run_record(run_dir):
    """batch_state.json of a run -> {video_id: {stage: seconds}} over the stages that ran without error."""
    return {vid: {st: float(x["sec"]) for st, x in r.items()
                  if isinstance(x, dict) and x.get("ok") and x.get("sec") is not None}
            for vid, r in json.load(open(os.path.join(run_dir, "batch_state.json")))["results"].items()}


def run_time():
    """Run time of the solution per side-view recording of the roster (52 + 17), each stage from the run that produced
    the analysed outputs (2026-10-14; before, only the recordings that had every stage in three run records, 22 and 52):
    the tracking and identification stage and the AVA model from the run records (RUN_RECORDS), the HRNet keypoints and
    the NTU model from the seconds that they write into their outputs (runtime.pose_sec, runtime.ntu_sec; model loading
    excluded, about 10 s and 7 s in the controls), because the patient run of these two left no run record. The turn
    detector (turn_rot) reads the stored 3D pose on the CPU; its seconds per recording (pose loading included) are in
    its own output. Every timing covers the whole roster (asserted); rtAllN and rtAllLenMedian give the number and the
    median length (manifest) of these recordings. The GPU is not in the run records."""
    assert os.path.realpath(os.path.join(tc.COHORTS["healthy"]["results"], "subject_id")) == \
        os.path.join(RUN_CONTROLS_TRACK, "subject_id"), "run time: the control identification is not from the timed run"
    rec = {c: {g: _run_record(d) for g, d in RUN_RECORDS[c].items()} for c in tc.COHORTS}
    dur, sec = {}, {"TrackId": {}, "Recog": {}, "Turn": {}}
    for c in tc.COHORTS:
        for v in json.load(open(tc.COHORTS[c]["manifest"]))["videos"]:
            vid = v["video_id"]
            if v["cohort"] != "chd" or tc.subject_of(c, v) in tc.EXCLUDED[c]:
                continue
            dur[vid] = v["meta"]["duration_sec"]
            out = {det: json.load(open(os.path.join(tc.pred_root(c, det), f"{vid}.json")))
                   for det in ("pose_hrnet", "trans_ntu", TURN_DET)}
            trk, ava = rec[c]["TrackId"].get(vid, {}), rec[c]["AVA"].get(vid, {})
            if all(st in trk for st in TRACK_STAGES):
                sec["TrackId"][vid] = sum(trk[st] for st in TRACK_STAGES)
            if "route1" in ava:
                sec["Recog"][vid] = (ava["route1"] + out["pose_hrnet"]["runtime"]["pose_sec"]
                                     + out["trans_ntu"]["runtime"]["ntu_sec"])
            sec["Turn"][vid] = out[TURN_DET]["runtime_s"]
    vids = sorted(dur)
    for name, s in sec.items():
        assert sorted(s) == vids, f"run time: {name} misses {sorted(set(vids) - set(s))}"
    ln = np.array([dur[v] for v in vids])
    nmacro("rtAllN", str(len(vids)))
    nmacro("rtAllLenMedian", _f(np.median(ln) / 60, 1))
    for name in ("TrackId", "Recog"):
        tot = np.array([sec[name][v] for v in vids])
        nmacro(f"rt{name}Median", _f(np.median(tot) / 60, 1))
        nmacro(f"rt{name}Min", _f(tot.min() / 60, 1))
        nmacro(f"rt{name}Max", _f(tot.max() / 60, 1))
        nmacro(f"rt{name}N", str(len(vids)))
        nmacro(f"rt{name}NS", str(sum(v.startswith("remaining__") for v in vids)))
        nmacro(f"rt{name}LenMedian", _f(np.median(ln) / 60, 1))
        nmacro(f"rt{name}Factor", _f(np.median(tot / ln), 1))     # seconds of computation per second of video
    turn = [sec["Turn"][v] for v in vids]
    nmacro("rtTurnMedianSec", _f(np.median(turn), 1))
    nmacro("rtTurnMaxSec", _f(max(turn), 1))
    nmacro("rtTurnN", str(len(turn)))


def write_macros():
    name = f"numbers{KIN['sfx']}.tex"
    with open(os.path.join(OUT, name), "w") as fh:
        fh.write(f"% auto-generated by scripts/make_tables.py (view: {VIEW}, vertical: {VERTICAL}) -- do not edit by hand\n")
        for k, v in sorted(MACROS.items()):
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    print(f"wrote {name}: {len(MACROS)} macros")


if __name__ == "__main__":
    view = sys.argv[sys.argv.index("--view") + 1] if "--view" in sys.argv else "chd"
    vertical = sys.argv[sys.argv.index("--vertical") + 1] if "--vertical" in sys.argv else "imu"
    configure(view, vertical)
    print(f"view: {VIEW}, vertical: {VERTICAL}, suffix: '{KIN['sfx']}'")
    table_cohorts()
    table_seg_v1_tug()
    table_seg_trans()
    table_seg_trans(preds=(("AVA", "trans_ava"),), out_name="tab_seg_trans_ava.tex")
    table_seg_turn_tug()
    table_seg_phase()
    # the same tables with the boundary errors over the matches at tIoU >= 0.5 (companion files, no macros)
    table_seg_trans(thr="0.5", out_name="tab_seg_trans_thr05.tex", write_macros=False)
    table_seg_trans(preds=(("AVA", "trans_ava"),), thr="0.5", out_name="tab_seg_trans_ava_thr05.tex", write_macros=False)
    table_seg_turn_tug(thr="0.5", out_name="tab_seg_turn_thr05.tex", write_macros=False)
    table_seg_phase(thr="0.5", out_name="tab_seg_phase_thr05.tex", write_macros=False)
    if "--whole" in sys.argv:            # whole-recording supplement, dropped from the manuscript 2026-09-21
        table_seg_v1_whole()
        table_seg_trans(out_name="tab_seg_trans_whole.tex", roots=W_ROOT, suffix="Whole", window="W")
        table_seg_trans(preds=(("AVA", "trans_ava"),), out_name="tab_seg_trans_ava_whole.tex", roots=W_ROOT, suffix="Whole", window="W")
        table_seg_turn_whole()
    substrate_macros()
    low_iou_macros()
    vertical_macros()
    oracle_macros()
    keypoint_macros()
    table_turn_extent()
    table_bio_group()
    table_lean_lr()
    case_macros()
    per_subject_csv()
    table_bio_agreement()
    if not KIN["sfx"]:                   # the revised manuscript (2026-10-12), manuscript setting only
        if "--reuse-turn-auto" in sys.argv and os.path.exists(os.path.join(OUT, "turn_auto.json")):
            turn_recs = json.load(open(os.path.join(OUT, "turn_auto.json")))["records"]   # development shortcut
        else:
            turn_recs = turn_detector_events()
        auto = automatic_versus_manual(turn_recs)
        phase_duration_tests(auto)
        patients_and_profile()
        gait_measures()
        table_patients()
        clinical_correlations()
        table_participants()
        table_recognition()
        walk_as_stand()
        run_time()
    write_macros()
    for f in sorted(os.listdir(OUT)):
        print("  ", f)
