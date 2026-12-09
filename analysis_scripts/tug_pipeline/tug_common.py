"""Shared constants and helpers for the TUG-only analysis (decided 2026-09-15).

Window T  = the six TUG-suffixed phases of the annotation csv: sit2standTUG, walkTUG, turn01TUG,
            walk02TUG, turn02TUG, stand2sitTUG (sit2standTUG_start .. stand2sitTUG_stop). Every other
            phase is don't-care when scoring.
Exclusions  videos whose annotation inside window T has a blank or a typo (derived from the csv by
            scan_bad_rows and asserted against EXCLUDED); they leave the segmentation scoreboards until
            the annotator corrects the cells.
Roster      the extraction covers every annotated subject and both camera views; since 2026-09-21 the
            manuscript reports all 17 stroke patients from the side-view (chd) pose with the IMU vertical
            (the single-camera recordings of patient001-003 count as side view). REPORT_STROKE keeps the
            high-angle roster (patients with an adt recording) for the archived high-angle variant.
Lesion side from the clinical patient sheet (PX_SHEET): the rough lesion location of every patient. LESION holds
            every patient; LESION_SIDE the one-sided hemispheric or brainstem lesions, which have a paretic side.
Don't-care bout rule  a predicted transition interval whose best-matching same-class annotated bout
            (tIoU >= DCB_THR) lies outside window T is removed before scoring instead of being counted
            as a false alarm (implemented in tug_dcb_filter.py).
Turn detector  since 2026-10-14 the manuscript's turn detector is turn_rot (scripts/turn_rot.py: rotation of the
            3D shoulder heading, option B of turn_detector_investigation); its raw windows are not in the
            pipeline results but under RAW (pred_root). turn_geom stays scored for the archived tables.

The pipeline scorer (packed_clean/project/cv_pipeline/score_actions.py, action_gt.py) is never edited;
the TUG label sets are registered from here at run time.
"""
import csv
import json
import os
import sys
from collections import Counter, OrderedDict

CV = "/path/to/project/packed_clean/project/cv_pipeline"
LOCAL = "/path/to/project/packed_clean_localdata"
XG = "/path/to/project/XG_hotasTUG"
FINAL = os.path.join(LOCAL, "tug_only_scores", "final")
TABLES = os.path.join(XG, "manuscript_tex", "tables")
FPS = 30

# Control annotation sheet of record: since 2026-12-02 (user decision) the 2024-06-02 revision, the sheet the vision
# pipeline already reads (cv_pipeline/config.py GT_CSV). Until 2026-12-02 the manuscript read the 2024-04-08 sheet; that
# file is kept unchanged (GT_CSV_HEALTHY_0408) and no script reads it. The revision differs in 6 cells (a few phase-boundary
# frames) and adds a trailing column startPose2cam, which every reader
# ignores (the phases are read by their *_start / *_stop column names). Every consumer takes the path from here.
ANNOT_CSV_DIR = "/path/to/project/packed_clean/data"
GT_CSV_HEALTHY = os.path.join(ANNOT_CSV_DIR, "annotations_controls.csv")
GT_CSV_HEALTHY_0408 = os.path.join(ANNOT_CSV_DIR, "annotations_controls_v0.csv")   # superseded 2026-12-02; not read

COHORTS = {
    "healthy": dict(
        results=os.path.join(LOCAL, "corpus_local", "results", "corpus"),
        gt_csv=GT_CSV_HEALTHY,
        key=lambda r: f'{r["Date"].strip()}_{r["subject###"].strip()}'),
    "stroke": dict(
        results=os.path.join(LOCAL, "patients_run", "remaining_v2_predictions_substrate"),
        gt_csv=os.path.join(LOCAL, "patients_run", "annotations_patients_scoring.csv"),
        key=lambda r: r["subject###"].strip()),
}
for _c in COHORTS.values():
    _c["manifest"] = os.path.join(_c["results"], "manifest.json")

TUG_T = ["sit2standTUG", "walkTUG", "turn01TUG", "walk02TUG", "turn02TUG", "stand2sitTUG"]
TUG_NEXT = "sitting03"                     # the phase that follows the block in the csv
TUG_NAMES = {"sit2standTUG": "sit-to-stand", "walkTUG": "walk out", "turn01TUG": "first turn",
             "walk02TUG": "walk back", "turn02TUG": "second turn", "stand2sitTUG": "stand-to-sit"}
WINDOWS = {"T": TUG_T,
           "A": TUG_T + ["sitting03"],                      # the co-author's list (2026-09-11)
           "B": ["sitting02"] + TUG_T + ["sitting03"],
           "W": None}                                        # whole recording

# declared exclusions (videos): subject key -> reason; must equal scan_bad_rows()
EXCLUDED = {
    "healthy": {
        "session2_subject021": "walkTUG stop < start",
        "session2_subject036": "sit2standTUG stop blank",
        "session1_subject017": "stand2sitTUG stop > sitting03 start; annotation over-runs the clip",
        "session2_subject028": "sit2standTUG only 2 frames",
    },
    "stroke": {},
}
# annotation defects outside window T that do not exclude the video (recorded for the front notes)
NOTED = {
    "healthy": {"session2_subject010": "sitting03 and Fsit2stand02 blank (outside the window)"},
    "stroke": {"patient005": "sitting03 stop blank (outside the window)"},
}
# stroke patients with a high-angle (adt) recording: the roster of the archived high-angle variant
REPORT_STROKE = [f"patient{i:03d}" for i in range(4, 18)]
# the clinical patient sheet (patient_info.xlsx, saved as csv with the values
# only; its sex column has no header and is named Sex; no Tinetti balance and gait totals, which are the item sums):
# age, sex, stopwatch TUG time, Tinetti items and total, NIHSS at admission (presentation to hospital) and at
# assessment (the score closest to the recording), MoCA, MRC grade of each limb, stroke type and the rough lesion
# location of every patient.
PX_SHEET = os.path.join(XG, "data", "patient_info.csv")
# rough lesion location (the sheet's "stroke" column) -> short label, side of the lesion, paretic side (opposite a
# one-sided hemispheric or brainstem lesion; none for the cerebellar, bilateral and side-unknown lesions); the
# codes of the 11-09 sheet are kept so that it still reads
LESION_CODES = {"LMCA": ("LMCA", "left", "right"), "RMCA": ("RMCA", "right", "left"),
                "Lbrainstem": ("left pons", "left", "right"),
                "Lcerebellar": ("left cerebellum", "left", None),
                "Rcerebellar(clinical)": ("right cerebellum", "right", None),
                "Bposterior, Lcerebellar, LMCA": ("bilateral", "both", None),
                "cerebellar(clinical)": ("cerebellum", None, None), "BMCA": ("bilateral MCA", "both", None)}


_PX = {}


def patient_sheet():
    """patientNNN -> its row of PX_SHEET. The rows of repeat recordings (patientNNN_02, _03) are skipped; a
    blank sex is taken from the repeat-recording row that has it."""
    if not _PX:
        with open(PX_SHEET) as fh:
            rows = {r["subject###"].strip(): r for r in csv.DictReader(fh)}
        _PX.update({k: dict(v) for k, v in rows.items() if len(k) == len("patient001")})
        assert not _PX["patient004"]["Sex"] and rows["patient004_03"]["Sex"]
        _PX["patient004"]["Sex"] = rows["patient004_03"]["Sex"]
        assert sorted(_PX) == [f"patient{i:03d}" for i in range(1, 18)], sorted(_PX)
    return _PX


def _lesions():
    out = {}
    for k, r in patient_sheet().items():
        label, side, paretic = LESION_CODES[r["stroke"].strip()]
        out[k] = dict(code=r["stroke"].strip(), label=label, side=side, paretic=paretic, region=r["lobe"].strip(),
                      type={"isch": "ischaemic", "haem": "haemorrhagic"}[r["stroke type"].strip()])
    return out


# every patient (the Linux tree; empty where the sheet is absent)
LESION = _lesions() if os.path.exists(PX_SHEET) else {}
# the one-sided hemispheric or brainstem lesions -> label; PARETIC_SIDE: label -> paretic side. Left and right in
# every lean signal are the participant's own (co-author's convention, 2026-09-23); the lesion side only groups the
# patients and names the paretic knee in the figures, it never re-signs a lean
LESION_SIDE = {k: v["label"] for k, v in LESION.items() if v["paretic"]}
PARETIC_SIDE = {v["label"]: v["paretic"] for v in LESION.values() if v["paretic"]}
# biomarker events dropped from the manuscript tables (annotation typo); keys as in the pickle
BAD_EVENTS = {("session1_subject017", "stand2sitTUG"), ("session2_subject036", "sit2standTUG")}

ORDER_V2 = ["walk", "stand", "sit", "turn", "sit2stand", "stand2sit"]
DETECTORS = OrderedDict([("trans_rule", ["sit2stand", "stand2sit"]), ("trans_ntu", ["sit2stand", "stand2sit"]),
                         ("trans_ava", ["sit2stand"]), ("turn_geom", ["turn"]), ("turn_rot", ["turn"])])
RAW = os.path.join(LOCAL, "tug_only_scores", "raw")     # raw windows of the detectors that run outside the pipeline
RAW_DETECTORS = {"turn_rot"}                             # written by scripts/turn_rot.py


def pred_root(cohort, det):
    """Directory of a detector's raw prediction windows for one cohort."""
    if det in RAW_DETECTORS:
        return os.path.join(RAW, cohort, det)
    return os.path.join(COHORTS[cohort]["results"], det)
DCB_THR = 0.3
OVERLAP_TOL = 2        # frames; consecutive phases may overlap by this much (annotation off-by-one)
MIN_PHASE_FRAMES = 5   # a TUG phase shorter than this is an annotation defect (as in events.py MIN_FRAMES)


# ------------------------------------------------------------------------------------- scorer access
def scorer_path():
    if CV not in sys.path:
        sys.path.insert(0, CV)


def register(window):
    """Register the window's label sets (v1tug<W>, v2tug<W>) in the pipeline scorer's taxonomy table."""
    scorer_path()
    import action_gt as ag
    keep = WINDOWS[window]
    if keep is None:
        return ag
    for fam in ("v1", "v2"):
        table, classes = ag.TAXONOMIES[fam]
        tug = OrderedDict((k, (v if k in keep else ag.IGNORE)) for k, v in table.items())
        ag.TAXONOMIES[f"{fam}tug{window}"] = (tug, classes)
    return ag


def taxonomy_name(fam, window):
    return fam if window == "W" else f"{fam}tug{window}"


def load_gts(cohort, taxonomy, manifest=None):
    """{video_id: gt} for the cohort under the given taxonomy table (native and proxy videos)."""
    scorer_path()
    import action_gt as ag
    gts, excluded = ag.load_corpus(manifest or roster_manifest_path(cohort), csv_path=COHORTS[cohort]["gt_csv"],
                                   taxonomy=taxonomy)
    return gts, excluded


# ------------------------------------------------------------------------------------- csv scan
def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def scan_bad_rows(cohort):
    """Videos whose annotation inside window T is unusable: blank or zero cell, stop < start, or a stop
    beyond the start of the next phase. -> {subject key: [reasons]}"""
    rows = list(csv.DictReader(open(COHORTS[cohort]["gt_csv"], encoding="utf-8-sig")))
    key = COHORTS[cohort]["key"]
    bad = {}
    seq = TUG_T + [TUG_NEXT]
    for r in rows:
        reasons = []
        for i, p in enumerate(TUG_T):
            a, b = _num(r.get(p + "_start")), _num(r.get(p + "_stop"))
            if a is None or b is None or (a == 0 and b == 0):
                reasons.append(f"{p}: blank cell")
                continue
            if b < a:
                reasons.append(f"{p}: stop {b:.0f} < start {a:.0f}")
                continue
            if b - a + 1 < MIN_PHASE_FRAMES:
                reasons.append(f"{p}: only {b - a + 1:.0f} frames ({a:.0f}, {b:.0f})")
                continue
            q = seq[i + 1]
            c = _num(r.get(q + "_start"))
            if c not in (None, 0) and b > c + OVERLAP_TOL:
                reasons.append(f"{p}: stop {b:.0f} > {q} start {c:.0f}")
        if reasons:
            bad[key(r)] = reasons
    return bad


def subject_of(cohort, video):
    """Manifest video entry -> subject key used in EXCLUDED."""
    return f'{video["session"]}_{video["subject"]}' if cohort == "healthy" else video["subject"]


# ------------------------------------------------------------------------------------- roster manifests
def roster_manifest_path(cohort):
    return os.path.join(FINAL, cohort, "manifest.json")


def write_roster_manifest(cohort):
    """Copy of the committed manifest without the excluded subjects (both views)."""
    scan = scan_bad_rows(cohort)
    assert set(scan) == set(EXCLUDED[cohort]), (cohort, scan, EXCLUDED[cohort])
    src = COHORTS[cohort]["manifest"]
    man = json.load(open(src))
    keep, dropped = [], []
    for v in man["videos"]:
        s = subject_of(cohort, v)
        if s in EXCLUDED[cohort]:
            dropped.append(dict(video_id=v["video_id"], subject=s, reason=EXCLUDED[cohort][s]))
        else:
            keep.append(v)
    out = dict(man)
    out["videos"] = keep
    out["derived_from"] = src
    out["derived_on"] = "2026-09-15"
    out["window"] = "T = " + ", ".join(TUG_T)
    out["excluded"] = dropped
    out["noted_outside_window"] = NOTED[cohort]
    path = roster_manifest_path(cohort)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(out, open(path, "w"), indent=1)
    return path, len(keep), dropped


# ------------------------------------------------------------------------------------- interval helpers
def densify(doc, n, order=ORDER_V2):
    """Scorer-identical densification: every window adds its class score (hard cls = 1.0); the frame's
    label is the argmax with ties broken by `order`; uncovered frames are None."""
    if "frame_labels" in doc:
        lab = list(doc["frame_labels"])[:n]
        return [None if x in (None, "none") else x for x in lab] + [None] * (n - len(lab))
    votes = [None] * n
    for w in doc.get("windows", []):
        sc = {w["cls"]: 1.0} if "cls" in w else dict(w["scores"])
        for f in range(max(0, int(w["start_f"])), min(n - 1, int(w["end_f"])) + 1):
            if votes[f] is None:
                votes[f] = Counter()
            votes[f].update(sc)
    out = []
    for v in votes:
        if not v:
            out.append(None)
            continue
        best = max(v.values())
        out.append(next(c for c in order if v.get(c) == best))
    return out


def runs(labels, cls):
    out, start = [], None
    for f in range(len(labels) + 1):
        on = f < len(labels) and labels[f] == cls
        if on and start is None:
            start = f
        elif not on and start is not None:
            out.append((start, f - 1))
            start = None
    return out


def tiou(a, b):
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]) + 1)
    union = (a[1] - a[0] + 1) + (b[1] - b[0] + 1) - inter
    return inter / union if union else 0.0


if __name__ == "__main__":
    for cohort in COHORTS:
        print(cohort, "bad rows:", scan_bad_rows(cohort))
        path, n_keep, dropped = write_roster_manifest(cohort)
        print(f"  wrote {path}: {n_keep} videos kept, {len(dropped)} dropped: {[d['video_id'] for d in dropped]}")
