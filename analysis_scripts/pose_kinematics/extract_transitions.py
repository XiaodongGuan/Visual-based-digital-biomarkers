"""Roster -> whole-recording biomarker signals -> labelled intervals -> pkl + master JSON.

Cohorts (same subjects as the legacy ``extract_align_transitions.py``; since 2026-09-07 the
pose files come from data/metrabs_pose_data, adt view -- see POSE_ROOT below):
  healthy  56 subjects, sessions session1 / session2,
           GT = packed_clean/data/annotations_controls.csv (tug_common.GT_CSV_HEALTHY; v0 until 2026-12-02),
           preds = packed_clean_localdata/corpus_local (trans_rule / trans_ntu), adt json
  stroke    17 patients (patient001-017, session3 export; patient001-003 single camera),
           GT = data/annotations_patients.csv,
           preds = packed_clean_localdata/patients_run remaining substrate (adt; chd for 001-003)
  (until 2026-09-15 the stroke roster was patient001-009 -- the patients that had pose files in the
   pre-metrabs exports; the manuscript filters the reported stroke set in
   manuscript_tex/scripts/tug_common.py, the extraction covers everyone)

View: ``--view adt`` (default; the manuscript view) or ``--view chd`` (side view, written to
transitions_extracted_chd.pkl / transitions_biomarkers_chd.json; the single-camera files of patient001-003
are the side view and enter both runs).

Vertical: ``--vertical calibration`` (default: the world_up_vector stored per camera in the calibration json,
which is one constant for all cameras) or ``--vertical imu`` (test of 2026-09-16, manuscript_tex/next_steps.md
item 1: the direction of gravity from that camera's mean static accelerometer reading in imu_data_all_mean.npy,
remapped from the Azure Kinect IMU frame into the colour-camera frame; outputs get an extra ``_imu`` suffix so
the calibration files stay).

Signals are computed ONCE per recording (``biomarkers.compute_signals``) and then sliced per
event, so interval edges carry no derivative artefacts from cutting.  ``world_up`` comes from
the metrabs calibration file; if a recording has no calibration entry the mean trunk
direction is used instead and the subject is flagged ``world_up_source = "trunk_proxy"``.

Outputs (both in this directory):
  transitions_extracted.pkl     per briefs/PKL_SCHEMA.md (numpy arrays, full precision)
  transitions_biomarkers.json   master JSON, floats rounded, NaN -> null

Run with the silvertraj python.
"""
import glob
import json
import math
import os
import pickle
from collections import defaultdict
from datetime import datetime

import numpy as np

import biomarkers as bm
import events as ev

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = "/path/to/project/XG_hotasTUG/data"
# the control sheet comes from tug_common.GT_CSV_HEALTHY (one constant for every consumer; the 2024-06-02 sheet since
# 2026-12-02, the 2024-04-08 sheet before)
import sys  # noqa: E402
sys.path.append(os.path.join(os.path.dirname(HERE), "manuscript_tex", "scripts"))
from tug_common import GT_CSV_HEALTHY  # noqa: E402
GT_CSV_STROKE = os.path.join(DATA, "annotations_patients.csv")
CORPUS = "/path/to/project/packed_clean_localdata/corpus_local/results/corpus"
SITE = ("/path/to/project/packed_clean_localdata/patients_run/"
       "remaining_v2_predictions_substrate")
# source -> (healthy dir, stroke dir, needs_merge). trans_ntu emits overlapping windows.
PRED_SOURCES = {"rule": (os.path.join(CORPUS, "trans_rule"),
                         os.path.join(SITE, "trans_rule"), False),
                "ntu": (os.path.join(CORPUS, "trans_ntu"),
                        os.path.join(SITE, "trans_ntu"), True)}
# Pose files: the metrabs export that the GT frame annotations were made against
# (checked 2026-09-07: pelvis-velocity extremum inside the GT sit/stand window in 89 %
# of events with these files vs 64 % with the older data/pose_data_*_smpl24 chd exports,
# which are 50-300 frames shorter for ~40 % of subjects). View = adt, as in the notebooks;
# patient001-003 were recorded with a single camera ("single001", predictions named chd).
POSE_ROOT = os.path.join(DATA, "metrabs_pose_data", "pose_data_study_smpl24")
# Pose patches (2026-10-14): recordings whose pose was estimated again, with the same model and settings, in a corrected
# participant box (data/pose_patch/README.md). The stored export stays as it is; build_roster returns the
# patch file (same name and arrays), so every reader of the roster gets it. session2 subject023 chd001: the stored
# box holds the coat on the floor from frame ~480 (the whole TUG); frames >= 457 use silver track 8.
POSE_PATCH_ROOT = os.path.join(DATA, "pose_patch", "pose_data_study_smpl24")
POSE_PATCHES = {"session2_study/subject023_chd001_patient_pose3d_mtx.npy"}
POSE_VIEW = "adt"
HEALTHY_SESSIONS = {"session1": "session1_study",
                    "session2": "session2_study"}
STROKE_DIR = "session3_study"
STROKE_PATIENTS = [f"patient{i:03d}" for i in range(1, 18)]   # all 17 annotated patients
CALIB = os.path.join(DATA, "metrabs_pose_data",
                     "calibration_data.json")
FPS = 30.0
PKL_PATH = os.path.join(HERE, "transitions_extracted.pkl")
JSON_PATH = os.path.join(HERE, "transitions_biomarkers.json")

# Vertical axis of every recording: "calibration" = the world_up_vector of the calibration json (one constant
# for all cameras, the depth-to-colour tilt); "imu" = gravity from the camera's own accelerometer.
VERTICAL = "calibration"
IMU_NPY = os.path.join(DATA, "metrabs_pose_data", "imu_data_all_mean.npy")
# Azure Kinect IMU frame (+X backward, +Y left, +Z down) -> colour-camera frame (+X right, +Y down, +Z forward):
# camera = (-acc_y, +acc_z, -acc_x). This is the co-author's notebook remap (IMU_AXIS_ORDER (1, 2, 0),
# IMU_AXIS_SIGN (-1, 1, -1)); checked against the Azure Kinect DK coordinate-system documentation 2026-09-16.
IMU_AXIS_ORDER = (1, 2, 0)
IMU_AXIS_SIGN = (-1.0, 1.0, -1.0)
_IMU_UP = None          # calibration key -> unit up vector in the colour-camera frame (filled on first use)


def _set_paths():
    global PKL_PATH, JSON_PATH
    suffix = ("" if POSE_VIEW == "adt" else f"_{POSE_VIEW}") + ("" if VERTICAL == "calibration" else f"_{VERTICAL}")
    PKL_PATH = os.path.join(HERE, f"transitions_extracted{suffix}.pkl")
    JSON_PATH = os.path.join(HERE, f"transitions_biomarkers{suffix}.json")


def set_view(view):
    """Select the pose/prediction view; chd outputs get a _chd suffix so the adt files stay."""
    global POSE_VIEW
    assert view in ("adt", "chd"), view
    POSE_VIEW = view
    _set_paths()


def set_vertical(vertical):
    """Select the vertical axis; imu outputs get an extra _imu suffix so the calibration files stay."""
    global VERTICAL
    assert vertical in ("calibration", "imu"), vertical
    VERTICAL = vertical
    _set_paths()


def load_imu_up(calib):
    """calibration key -> unit up vector from the mean static accelerometer, in the colour-camera frame.

    The npy records are index-matched to the calibration keys (asserted through the filename suffix). A static
    accelerometer reads the reaction to gravity, i.e. a vector pointing up, so after the axis remap the vector
    is up already; it is flipped only if it points against the stored calibration up (never expected)."""
    imu = np.load(IMU_NPY, allow_pickle=True)
    keys = list(calib)
    assert len(keys) == len(imu), (len(keys), len(imu))
    out, flips, angles = {}, 0, {}
    for k, rec in zip(keys, imu):
        assert k.endswith(rec["filename"].replace(".mkv", "")), (k, rec["filename"])
        a = np.array([rec["imu_data"]["acc_x"], rec["imu_data"]["acc_y"], rec["imu_data"]["acc_z"]], float)
        assert 9.0 < np.linalg.norm(a) < 10.6, (k, a)          # one g, camera static
        u = a[list(IMU_AXIS_ORDER)] * np.asarray(IMU_AXIS_SIGN, float)
        u = u / np.linalg.norm(u)
        stored = bm.unit_vector(np.asarray(calib[k]["world_up_vector"], float))
        if float(np.dot(u, stored)) < 0:
            u, flips = -u, flips + 1
        out[k] = u
        grp = "adt" if "adt" in k else ("chd" if "chd" in k else "single")
        angles.setdefault(grp, []).append(float(np.degrees(np.arccos(np.clip(np.dot(u, stored), -1, 1)))))
    print(f"IMU vertical: {len(out)} records matched to the calibration keys, {flips} sign flips")
    for grp, a in angles.items():
        print(f"  angle IMU-up vs calibration-up, {grp}: n={len(a)} median {np.median(a):.1f} "
              f"range {min(a):.1f}..{max(a):.1f} deg")
    return out

SOURCE_KEY = {"gt": "GT", "rule": "RULE", "ntu": "NTU"}
UNITS = {"pelvis_h": "mm", "pelvis_h_rel": "mm", "pelvis_v_up": "m/s",
         "trunk_com_speed": "m/s", "foot_sep_LR": "mm", "foot_sep_AP": "mm",
         "pelvis_path_curv": "1/mm", "angles": "deg", "headvel": "deg/s",
         "vert_progress_pct": "%", "frames": "0-based, end exclusive"}
SMOOTHING = ("paper angles/lean: 5-frame boxcar on joint positions; "
             "notebook signals: 5-frame running median (moving_average_nan) with "
             "nan_gradient_1d derivatives (smooth -> gradient -> smooth)")


def jnum(v, nd=3):
    """JSON-safe number: NaN/inf -> None, 3 dp, 3 significant digits below 0.01."""
    if v is None:
        return None
    if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
        return int(v)
    v = float(v)
    if not math.isfinite(v):
        return None
    if v != 0.0 and abs(v) < 0.01:
        return float(f"{v:.3g}")
    return round(v, nd)


def patched(f):
    """The pose file to read for a stored export file: its patch (POSE_PATCHES) or the file itself."""
    rel = os.path.relpath(f, POSE_ROOT)
    if rel in POSE_PATCHES:
        p = os.path.join(POSE_PATCH_ROOT, rel)
        assert os.path.isfile(p), f"pose patch missing: {p}"
        return p
    return f


def build_roster(gt_healthy, gt_stroke):
    """[(subject_key, cohort, pose_file, gt_row, pred_glob, session)] -- legacy roster; pose_file after patched()."""
    roster = []
    for sess, d in HEALTHY_SESSIONS.items():
        for f in sorted(glob.glob(f"{POSE_ROOT}/{d}/subject*_{POSE_VIEW}0*_pose3d_mtx.npy")):
            sub = os.path.basename(f).split("_")[0]
            roster.append((f"{sess}_{sub}", "healthy", patched(f), gt_healthy.get((sess, sub)),
                           f"{sess}__{sub}_{POSE_VIEW}*.json", sess))
    for sub in STROKE_PATIENTS:
        cands = glob.glob(f"{POSE_ROOT}/{STROKE_DIR}/{sub}_{POSE_VIEW}_*pose3d_mtx.npy")
        if not cands:   # patient001-003: one hip-level camera (single001) = the side view; also the only adt stand-in
            cands = glob.glob(f"{POSE_ROOT}/{STROKE_DIR}/{sub}_single*_pose3d_mtx.npy")
        if not cands:
            print(f"  WARN no {POSE_VIEW} pose file for {sub}")
            continue
        f = patched(cands[0])
        view = os.path.basename(f).split("_")[1]            # adt | single001
        pred_view = POSE_VIEW if view == POSE_VIEW else "chd"  # single-camera preds are named chd
        roster.append((f"stroke_{sub}", "stroke", f, gt_stroke.get(sub),
                       f"remaining__{sub}_{pred_view}*.json", STROKE_DIR))
    return roster


def world_up_for(calib, pose_f, sess=None):
    """(up vector, source) for a pose file: the stored calibration vector, or under --vertical imu the
    accelerometer up of the same camera; (None, None) when the recording has no calibration entry."""
    global _IMU_UP
    toks = os.path.basename(pose_f).split("_")
    ck = f"{sess}_{toks[0]}_{toks[1]}" if sess else f"{toks[0]}_{toks[1]}"
    e = calib.get(ck)
    if e is None:
        return None, None
    if VERTICAL == "imu":
        if _IMU_UP is None:
            _IMU_UP = load_imu_up(calib)
        return _IMU_UP[ck].copy(), "imu"
    return np.asarray(e["world_up_vector"], dtype=float), "calibration"


def main():
    gt_healthy, header_h = ev.read_gt_csv(GT_CSV_HEALTHY, ("Date", "subject###"))
    gt_stroke, header_s = ev.read_gt_csv(GT_CSV_STROKE, ("subject###",))
    phase_order = ev.check_gt_ordinals(header_h)
    assert ev.gt_phase_order(header_s) == phase_order, "stroke CSV has a different phase order"
    gt_name_of = {f"{cls}#{k}": name for name, cls, k in phase_order}

    roster = build_roster(gt_healthy, gt_stroke)
    n_h = sum(1 for r in roster if r[1] == "healthy")
    n_s = sum(1 for r in roster if r[1] == "stroke")
    print(f"roster: {n_h} healthy + {n_s} stroke = {len(roster)} recordings")

    calib = json.load(open(CALIB))
    extracted = {src: defaultdict(dict) for src in ("gt", "rule", "ntu")}
    cohort_of, video_of, subjects_json = {}, {}, {}
    dropped_all, violations_all, no_gt, no_pred = [], [], [], []
    sanity = {"s2s_pos": [], "s2s_neg": [], "turn_rot": defaultdict(list),
              "hip_bad": 0, "knee_bad": 0, "n_events": 0, "sign_odd": [], "anchor_bad": 0}

    for key, cohort, pose_f, row, pred_glob, sess_tag in roster:
        pose = np.load(pose_f).astype(np.float64)
        T = len(pose)
        cohort_of[key] = cohort
        wu, wu_src = world_up_for(calib, pose_f, sess_tag if cohort == "healthy" else None)
        if wu is None:
            trunk = pose[:, bm.NECK] - pose[:, bm.PELVIS]
            wu, wu_src = trunk.mean(0), "trunk_proxy"
            print(f"  WARN no calibration for {key} -- world_up from trunk-mean proxy")
        wu = bm.unit_vector(wu)
        sig = bm.compute_signals(pose, wu, FPS)

        # ---- ground truth
        if row is None:
            no_gt.append(key)
            gt_events, diag = [], {"dropped": [], "chronology_violations": []}
        else:
            header = header_h if cohort == "healthy" else header_s
            gt_events, diag = ev.parse_gt_events(row, header, T)
        for dr in diag["dropped"]:
            dropped_all.append((key, T) + dr)
        for v in diag["chronology_violations"]:
            violations_all.append((key,) + v)

        per_source = {"gt": ("gt", gt_events, None)}
        video = None
        for src, (hdir, sdir, needs_merge) in PRED_SOURCES.items():
            pdir = hdir if cohort == "healthy" else sdir
            cands = sorted(glob.glob(os.path.join(pdir, pred_glob)))
            if not cands:
                no_pred.append((key, src))
                per_source[src] = (src, [], None)
                continue
            pe, vid = ev.parse_pred_events(cands[0], T, needs_merge)
            ev.match_to_gt(pe, gt_events)
            video = video or vid
            per_source[src] = (src, pe, os.path.relpath(cands[0], os.path.dirname(pdir)))
        video = video or os.path.basename(pose_f).replace("_pose3d_mtx.npy", "")
        video_of[key] = video

        gt_src_name = os.path.basename(GT_CSV_HEALTHY if cohort == "healthy" else GT_CSV_STROKE)
        results_json = {}
        for src, evts, src_name in per_source.values():
            out_events = []
            for e in evts:
                iv = bm.interval_signals(sig, e["cls"], e["start_f"], e["end_f"], FPS)
                rec = {"cls": e["cls"], "ordinal": e["ordinal"], "label": e["label"],
                       "start_f": e["start_f"], "end_f": e["end_f"],
                       "signals": iv["signals"], "anchors": iv["anchors"],
                       "scalars": iv["scalars"]}
                if src == "gt":
                    rec["gt_name"] = e["gt_name"]
                else:
                    rec["matched_gt"], rec["iou"] = e["matched_gt"], e["iou"]
                extracted[src][e["label"]][key] = rec

                # sanity accumulation
                sanity["n_events"] += 1
                pv = rec["scalars"]["peak_pelvis_v_up"]
                if e["cls"] == "sit2stand" and math.isfinite(pv):
                    sanity["s2s_pos"].append(pv > 0)
                    if pv <= 0:
                        sanity["sign_odd"].append((src, key, e["label"], pv))
                if e["cls"] == "stand2sit" and math.isfinite(pv):
                    sanity["s2s_neg"].append(pv < 0)
                    if pv >= 0:
                        sanity["sign_odd"].append((src, key, e["label"], pv))
                # unit check: the stored anchor is the class extremum of the slice
                anc, pvu = rec["anchors"]["pelvis_v_up_peak"], iv["signals"]["pelvis_v_up"]
                ref = bm._extremum_idx(
                    iv["signals"]["shoulder_headvel"] if e["cls"] == "turn" else pvu,
                    {"sit2stand": "max", "stand2sit": "min"}.get(e["cls"], "absmax"))
                if anc != ref:
                    sanity["anchor_bad"] += 1
                if e["cls"] == "turn" and src == "gt":
                    tr = rec["scalars"]["total_shoulder_rot"]
                    if math.isfinite(tr):
                        sanity["turn_rot"][e["label"]].append(abs(tr))
                for ch in ("hipL", "hipR"):
                    s = iv["signals"][ch]
                    if np.any(np.isfinite(s) & ((s < 0) | (s > 180))):
                        sanity["hip_bad"] += 1
                for ch in ("kneeL", "kneeR"):
                    s = iv["signals"][ch]
                    if np.any(np.isfinite(s) & ((s < 0) | (s > 180))):
                        sanity["knee_bad"] += 1

                ej = {k: rec[k] for k in ("label", "cls", "ordinal")}
                if src == "gt":
                    ej["gt_name"] = rec["gt_name"]
                else:
                    ej["matched_gt"], ej["iou"] = rec["matched_gt"], jnum(rec["iou"])
                ej["start_f"], ej["end_f"] = e["start_f"], e["end_f"]
                ej["duration_s"] = jnum(rec["scalars"]["duration_s"])
                ej["anchors"] = dict(rec["anchors"])
                ej["scalars"] = {k: jnum(v) for k, v in rec["scalars"].items()}
                ej["signals"] = {k: [jnum(x) for x in iv["signals"][k]] for k in bm.SIGNALS}
                out_events.append(ej)
            results_json[SOURCE_KEY[src]] = {
                "source": gt_src_name if src == "gt" else src_name,
                "events": out_events}

        subjects_json[key] = {
            "cohort": cohort,
            "session": key.rsplit("_", 1)[0] if cohort == "healthy" else sess_tag,
            "subject": key.rsplit("_", 1)[1],
            "video": video,
            "pose_file": pose_f,
            "n_frames": int(T),
            "world_up": [jnum(x, 6) for x in wu],
            "world_up_source": wu_src,
            "results": results_json,
        }

    # ---------------------------------------------------------------- diagnostics
    print(f"\nGT intervals dropped: {len(dropped_all)}")
    for key, T, name, reason, a, b in dropped_all:
        print(f"    {key:24s} {name:14s} {reason:13s} {a}..{b} (T={T})")
    print(f"chronology violations (start frames decreasing in header order): "
          f"{len(violations_all)}")
    for v in violations_all:
        print(f"    {v[0]}: {v[1]}@{v[2]} -> {v[3]}@{v[4]}")
    if no_gt:
        print(f"subjects without a GT row ({len(no_gt)}): {', '.join(no_gt)}")
    if no_pred:
        print(f"missing prediction files ({len(no_pred)}): "
              f"{', '.join(f'{k}/{s}' for k, s in no_pred)}")

    print("\nevent counts per source and label:")
    for src in ("gt", "rule", "ntu"):
        for grp in sorted(extracted[src],
                          key=lambda g: (g.split("#")[0], int(g.split("#")[1]))):
            items = extracted[src][grp]
            ns = sum(1 for k in items if cohort_of[k] == "stroke")
            print(f"  {src:4s} {grp:14s} n={len(items):3d} (stroke {ns})")

    print("\nsanity checks:")
    for name, arr in (("sit2stand peak pelvis_v_up > 0", sanity["s2s_pos"]),
                      ("stand2sit peak pelvis_v_up < 0", sanity["s2s_neg"])):
        frac = float(np.mean(arr)) if arr else float("nan")
        print(f"  {name}: {frac:.3f}  ({sum(arr)}/{len(arr)})")
    for grp in sorted(sanity["turn_rot"]):
        vals = sanity["turn_rot"][grp]
        print(f"  median |total_shoulder_rot| {grp:12s} = {np.median(vals):7.1f} deg "
              f"(n={len(vals)})")
    for src, key, lab, pv in sanity["sign_odd"]:
        print(f"    unexpected sign: {src:4s} {key:24s} {lab:12s} peak_pelvis_v_up={pv:+.3f}")
    print(f"  anchor != class extremum (must be 0): {sanity['anchor_bad']}")
    print(f"  events with hip angle outside [0,180]:  {sanity['hip_bad']}")
    print(f"  events with knee angle outside [0,180]: {sanity['knee_bad']}")
    print(f"  total events extracted: {sanity['n_events']}")

    # ---------------------------------------------------------------- write pkl
    pkl = {"meta": {"fps": FPS, "signals": list(bm.SIGNALS),
                    "signal_defs": dict(bm.SIGNAL_DEFS), "gt_name_of": gt_name_of,
                    "pose_view": POSE_VIEW, "vertical": VERTICAL,
                    "generated": datetime.now().isoformat(timespec="seconds")},
           "cohort_of": cohort_of, "video_of": video_of,
           "events": {src: {g: dict(d) for g, d in extracted[src].items()}
                      for src in ("gt", "rule", "ntu")}}
    with open(PKL_PATH, "wb") as fh:
        pickle.dump(pkl, fh)
    print(f"\nwrote {PKL_PATH} ({os.path.getsize(PKL_PATH)/1e6:.1f} MB)")

    # ---------------------------------------------------------------- write json
    doc = {"meta": {"generated": pkl["meta"]["generated"], "fps": FPS, "units": UNITS,
                    "pose_view": POSE_VIEW, "vertical": VERTICAL,
                    "signals": dict(bm.SIGNAL_DEFS), "smoothing": SMOOTHING,
                    "label_scheme": "<cls>#<chronological ordinal>",
                    "gt_name_of": gt_name_of,
                    "sources": {"GT": "data CSV named phase columns (fuzzy keyword match)",
                                "RULE": "trans_rule placed windows",
                                "NTU": "trans_ntu sliding windows merged per class"}},
           "subjects": subjects_json}
    with open(JSON_PATH, "w") as fh:
        json.dump(doc, fh)
    print(f"wrote {JSON_PATH} ({os.path.getsize(JSON_PATH)/1e6:.1f} MB)")


if __name__ == "__main__":
    import sys
    if "--view" in sys.argv:
        set_view(sys.argv[sys.argv.index("--view") + 1])
    if "--vertical" in sys.argv:
        set_vertical(sys.argv[sys.argv.index("--vertical") + 1])
    print(f"view: {POSE_VIEW}, vertical: {VERTICAL} -> {os.path.basename(PKL_PATH)}, {os.path.basename(JSON_PATH)}")
    main()
