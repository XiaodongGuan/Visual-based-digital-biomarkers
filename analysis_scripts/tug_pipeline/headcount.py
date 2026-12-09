"""Headcount: which participants are present at each stage of the study, with subject lists.

Reads only files that already exist (annotation csvs, manifests, pose files, calibration, scoreboards,
biomarker exports) and writes manuscript_tex/tables/headcount.json for the HTML report.
"""
import csv
import glob
import json
import os
import re
from collections import OrderedDict
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tug_common as tc  # noqa: E402  (GT_CSV_HEALTHY)

XG = "/path/to/project/XG_hotasTUG"
PC = "/path/to/project/packed_clean"
LOCAL = "/path/to/project/packed_clean_localdata"
OUT = os.path.join(XG, "manuscript_tex", "tables", "headcount.json")
TUG = ["sitting02", "sit2standTUG", "walkTUG", "turn01TUG", "walk02TUG", "turn02TUG", "stand2sitTUG", "sitting03"]


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def read(path):
    return list(csv.DictReader(open(path, encoding="utf-8-sig")))


stages = OrderedDict()          # stage -> {"healthy": [...], "stroke": [...], "note": str}
subjects = OrderedDict()        # id -> {"cohort", "session", ...}


def add(stage, cohort, ids, note=""):
    stages.setdefault(stage, {"healthy": [], "stroke": [], "note": note})
    stages[stage][cohort] = sorted(set(ids))
    if note:
        stages[stage]["note"] = note


# 1. annotation csvs -------------------------------------------------------------------------
H = read(tc.GT_CSV_HEALTHY)
S = read(os.path.join(XG, "data", "annotations_patients.csv"))
hid = lambda r: f'{r["Date"]}_{r["subject###"].strip()}'
sid = lambda r: r["subject###"].strip()
for r in H:
    subjects[hid(r)] = dict(cohort="healthy", session=r["Date"], age=num(r.get("Age")), tug_s=num(r.get("TUG (s)")))
for r in S:
    subjects[sid(r)] = dict(cohort="stroke", session=r["Date"], age=num(r.get("Age")), tug_s=num(r.get("TUG (s)")))
add("annotation row (phase csv)", "healthy", [hid(r) for r in H], "56 healthy rows in annotations_controls.csv; 17 stroke rows in annotations_patients.csv")
add("annotation row (phase csv)", "stroke", [sid(r) for r in S])


def tug_complete(r):
    for p in TUG:
        a, b = num(r.get(p + "_start")), num(r.get(p + "_stop"))
        if a is None or b is None or (a == 0 and b == 0) or b < a:
            return False
    return True


odd = {}
for r in H:
    if not tug_complete(r):
        odd[hid(r)] = {p: (r.get(p + "_start"), r.get(p + "_stop")) for p in TUG
                       if num(r.get(p + "_start")) in (None, 0.0) or num(r.get(p + "_stop")) in (None, 0.0)
                       or (num(r.get(p + "_stop")) or 0) < (num(r.get(p + "_start")) or 0)}
for r in S:
    if not tug_complete(r):
        odd[sid(r)] = {p: (r.get(p + "_start"), r.get(p + "_stop")) for p in TUG
                       if num(r.get(p + "_start")) in (None, 0.0) or num(r.get(p + "_stop")) in (None, 0.0)
                       or (num(r.get(p + "_stop")) or 0) < (num(r.get(p + "_start")) or 0)}
add("TUG block fully annotated (all 8 phases, no typo)", "healthy", [hid(r) for r in H if tug_complete(r)],
    "phases sitting02 .. sitting03; a phase with a blank or zero frame or stop < start counts as incomplete")
add("TUG block fully annotated (all 8 phases, no typo)", "stroke", [sid(r) for r in S if tug_complete(r)])
add("age recorded in the csv", "healthy", [hid(r) for r in H if num(r.get("Age")) not in (None, 0.0)])
add("age recorded in the csv", "stroke", [sid(r) for r in S if num(r.get("Age")) not in (None, 0.0)])
add("stopwatch TUG time in the csv", "healthy", [hid(r) for r in H if num(r.get("TUG (s)")) not in (None, 0.0)])
add("stopwatch TUG time in the csv", "stroke", [sid(r) for r in S if num(r.get("TUG (s)")) not in (None, 0.0)])

# 2. videos processed by the pipeline (manifests) ------------------------------------------
mh = json.load(open(os.path.join(LOCAL, "corpus_local", "results", "corpus", "manifest.json")))
ms = json.load(open(os.path.join(LOCAL, "patients_run", "remaining_v2_predictions_substrate", "manifest.json")))
vids_h = mh["videos"]
vids_s = ms["videos"]
add("video processed, side view (chd)", "healthy", [f'{v["session"]}_{v["subject"]}' for v in vids_h if v["cohort"] == "chd"])
add("video processed, side view (chd)", "stroke", [v["subject"] for v in vids_s if v["cohort"] == "chd"],
    "patient001-003 were recorded with one camera; the pipeline files them as chd")
add("video processed, high-angle view (adt)", "healthy", [f'{v["session"]}_{v["subject"]}' for v in vids_h if v["cohort"] == "adt"])
add("video processed, high-angle view (adt)", "stroke", [v["subject"] for v in vids_s if v["cohort"] == "adt"])

# 3. segmentation scoreboards (native side-view annotation) -----------------------------------
ah = json.load(open(os.path.join(LOCAL, "corpus_local", "results", "corpus", "action_scores.json")))
as_ = json.load(open(os.path.join(PC, "project", "cv_pipeline", "runs", "remaining", "results", "corpus", "action_scores.json")))
def vid2sub(v):
    m = re.match(r"(\d{4}_\d{4})__(subject\d+)_", v)
    if m:
        return f"{m.group(1)}_{m.group(2)}"
    m = re.match(r"remaining__(patient\d+[b]?)_", v)
    return m.group(1) if m else v
add("segmentation scored (walk/stand/sit, native side view)", "healthy",
    [vid2sub(r["video"]) for r in ah["per_video"] if r["gt_source"] == "native_chd"],
    "session1 subject017 excluded: its annotation over-runs the clip")
add("segmentation scored (walk/stand/sit, native side view)", "stroke",
    [vid2sub(r["video"]) for r in as_["per_video"] if r["gt_source"] == "native_chd"])
v2h = json.load(open(os.path.join(LOCAL, "corpus_local", "results", "corpus", "action_scores_v2_trans_ntu_full.json")))
v2s = json.load(open(os.path.join(LOCAL, "patients_run", "patients_SessionRemaining_v2_transition_turn_scores", "action_scores_v2_trans_ntu_full.json")))
add("transition and turn detectors scored (native side view)", "healthy",
    [vid2sub(r["video"]) for r in v2h["per_video"] if r["gt_source"] == "native_chd"])
add("transition and turn detectors scored (native side view)", "stroke",
    [vid2sub(r["video"]) for r in v2s["per_video"] if r["gt_source"] == "native_chd"])

# 4. 3D pose files (MeTRAbs export) ----------------------------------------------------------
POSE = os.path.join(XG, "data", "metrabs_pose_data", "pose_data_study_smpl24")
pose = {}
for f in glob.glob(os.path.join(POSE, "*", "*pose3d*.npy")):
    sess = os.path.basename(os.path.dirname(f)).replace("_study", "")
    stem = os.path.basename(f).replace("_patient_pose3d_mtx.npy", "")
    m = re.match(r"(subject\d+|patient\d+[b]?)_(adt|chd|single)", stem)
    if not m:
        continue
    sub = f"{sess}_{m.group(1)}" if m.group(1).startswith("subject") else m.group(1)
    pose.setdefault(sub, set()).add(m.group(2))
add("3D pose, high-angle view (adt)", "healthy", [s for s, v in pose.items() if "adt" in v and s.startswith("2024_0")])
add("3D pose, high-angle view (adt)", "stroke", [s for s, v in pose.items() if "adt" in v and s.startswith("patient")],
    "patient015 has a second recording (patient015b); patient001-003 have a single-camera file only")
add("3D pose, side view (chd)", "healthy", [s for s, v in pose.items() if "chd" in v and s.startswith("2024_0")])
add("3D pose, side view (chd)", "stroke", [s for s, v in pose.items() if "chd" in v and s.startswith("patient")])
add("3D pose, single camera only", "stroke", [s for s, v in pose.items() if v == {"single"}])
add("3D pose, single camera only", "healthy", [])

# 5. calibration and IMU entries --------------------------------------------------------------
calib = json.load(open(os.path.join(XG, "data", "metrabs_pose_data", "calibration_data.json")))
cal_subj = set()
for k in calib:
    m = re.match(r"(\d{4}_\d{4})_(subject\d+)_", k)
    if m:
        cal_subj.add(f"{m.group(1)}_{m.group(2)}")
    m = re.match(r"(patient\d+[b]?)_", k)
    if m:
        cal_subj.add(m.group(1))
add("camera calibration entry (json; IMU file has the same 147 keys)", "healthy", [s for s in cal_subj if s.startswith("2024")])
add("camera calibration entry (json; IMU file has the same 147 keys)", "stroke", [s for s in cal_subj if s.startswith("patient")])

# 6. biomarker extraction (transition_align_work) --------------------------------------------
bio = json.load(open(os.path.join(XG, "transition_align_work", "transitions_biomarkers.json")))
bio_subj = {}
def walk(o):
    if isinstance(o, dict):
        for k, v in o.items():
            if isinstance(v, dict) and "cohort" in v and ("subject" in v or "pose_file" in v):
                bio_subj[k] = v["cohort"]
            walk(v)
    elif isinstance(o, list):
        for v in o:
            walk(v)
walk(bio)
if not bio_subj:   # fall back to key names
    for k in (bio.get("subjects") or bio.get("results") or {}):
        bio_subj[k] = "stroke" if "patient" in k else "healthy"
def bio_key(k):
    k = k.replace("__", "_")
    m = re.match(r"(\d{4}_\d{4})_(subject\d+)", k)
    if m:
        return f"{m.group(1)}_{m.group(2)}"
    m = re.search(r"(patient\d+[b]?)", k)
    return m.group(1) if m else k
add("biomarkers extracted (transition_align_work, high-angle pose)", "healthy", [bio_key(k) for k, c in bio_subj.items() if c == "healthy"],
    "roster fixed in extract_transitions.py: STROKE_PATIENTS = patient001..patient009")
add("biomarkers extracted (transition_align_work, high-angle pose)", "stroke", [bio_key(k) for k, c in bio_subj.items() if c == "stroke"])
te = json.load(open(os.path.join(XG, "manuscript_tex", "tables", "turn_extent.json")))
add("turn extent computed", "healthy", [bio_key(r["subject"]) for r in te["records"] if r["cohort"] == "healthy"])
add("turn extent computed", "stroke", [bio_key(r["subject"]) for r in te["records"] if r["cohort"] == "stroke"])

# 7. TabPFN / notebook export ---------------------------------------------------------------
exp = glob.glob(os.path.join(XG, "**", "tinetti_kinematic_biometrics_export.csv"), recursive=True)
tab_note = "Word draft: 56 controls and 14 stroke patients with usable high-angle video"
if exp:
    rows = read(exp[0])
    cols = [c for c in rows[0] if re.search(r"subject|patient|id|file|name", c, re.I)]
    ids = set()
    for r in rows:
        for c in cols:
            m = re.search(r"(\d{4}_\d{4})_(subject\d+)|(patient\d+[b]?)", str(r.get(c, "")))
            if m:
                ids.add(f"{m.group(1)}_{m.group(2)}" if m.group(1) else m.group(3))
    add("kinematic feature export for TabPFN (notebook csv)", "healthy", [i for i in ids if i.startswith("2024")],
        f"from {os.path.relpath(exp[0], XG)}; {tab_note}")
    add("kinematic feature export for TabPFN (notebook csv)", "stroke", [i for i in ids if i.startswith("patient")])
else:
    add("kinematic feature export for TabPFN (notebook csv)", "healthy", [], f"export csv not found locally; {tab_note}")
    add("kinematic feature export for TabPFN (notebook csv)", "stroke", [])

out = dict(stages=stages, subjects=subjects, odd_rows=odd,
           counts={k: {"healthy": len(v["healthy"]), "stroke": len(v["stroke"])} for k, v in stages.items()})
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(out, open(OUT, "w"), indent=1)
for k, v in out["counts"].items():
    print(f"{k:70s} healthy {v['healthy']:3d}  stroke {v['stroke']:3d}   {stages[k]['note'][:60]}")
print("odd rows:", list(odd))
print("wrote", OUT)
