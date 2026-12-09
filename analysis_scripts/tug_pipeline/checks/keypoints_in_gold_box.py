#!/usr/bin/env python
"""Keypoint-in-gold-box check for the pose-based (NTU) transition detector, side-view videos (2026-09-21).

Question (pipeline handover v0821 step 4; the manuscript's Limitations): the HRNet keypoints behind the NTU
detector are estimated top-down inside the TRACKED participant box. Where that box is loose (mean IoU
against the gold patient box below 0.955) it may contain the therapist, and the keypoints, hence the NTU
windows, could belong to the wrong person without any signal in the pose file. Measured here with the
gold boxes, for every posed frame that has a gold patient box:
  on patient  the centroid of the confident keypoints (score >= KPT_THR, the pipeline's own low-score
              threshold) lies inside the gold patient box expanded by MARGIN of its width and height on
              each side ("ok" frame);
  therapist   the centroid lies inside the gold therapist box and outside the (expanded) gold patient box:
              a frame whose skeleton is on the wrong body;
  inside      the fraction of the confident keypoints inside the expanded gold patient box (secondary: the
              gold boxes are often shorter than the body, so a full-body skeleton on the right person can
              still spill over them; the centroid criterion is the one that answers the question).
Per video over all posed frames and over window T (the six annotated TUG phases), next to the box mIoU.

Reads (Linux box): pose_hrnet/*.json of corpus_local (healthy) and patients_run (stroke); gold pickles
packed_clean/project/gt_bboxes/<shoot>/<stem>_{patient,therapist01}_bbox_dat.pkl (healthy) and
XG_hotasTUG/data/metrabs_pose_data/bbox/session3_study/ (stroke; patientNNN_chd, and
patientNNN_single001 for patients 1-3); box_quality.csv (stroke mIoU); subject_id/disjoint docs (healthy
mIoU); the annotation csvs (window T); the roster manifests of tug_only_scores/final.
Writes manuscript_tex/tables/keypoint_box_check.json. Run with the silvertraj python.
  --self-test   synthetic boxes and keypoints, writes nothing.
"""
import csv
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import tug_common as tc  # noqa: E402

ROOT = "/path/to/project"
HEALTHY = os.path.join(ROOT, "packed_clean_localdata", "corpus_local", "results", "corpus")
STROKE = os.path.join(ROOT, "packed_clean_localdata", "patients_run", "remaining_v2_predictions_substrate")
GT_BBOX_H = os.path.join(ROOT, "packed_clean", "project", "gt_bboxes")
GT_BBOX_S = os.path.join(ROOT, "XG_hotasTUG", "data", "metrabs_pose_data", "bbox", "session3_study")
OUT = os.path.join(ROOT, "XG_hotasTUG", "manuscript_tex", "tables", "keypoint_box_check.json")
KPT_THR = 0.3       # pipeline kpt_low_score_thr
MARGIN = 0.10       # box expansion, fraction of width / height per side
OK_FRAC = 0.8       # (informational) fraction of confident keypoints inside the patient box
MIN_CONF = 5        # frames with fewer confident keypoints are counted, not judged
IOU_REF = 0.955     # the handover's flag threshold


def load_gold(path):
    """(F,4,2) corner pickle -> {frame: [x1,y1,x2,y2]} for present (non-zero) frames."""
    a = np.asarray(pickle.load(open(path, "rb")))
    out = {}
    for f in range(a.shape[0]):
        c = a[f]
        if (c == 0).all():
            continue
        x1, y1, x2, y2 = c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max()
        if x2 - x1 >= 1 and y2 - y1 >= 1:
            out[f] = [float(x1), float(y1), float(x2), float(y2)]
    return out


def expand(b, m=MARGIN):
    w, h = b[2] - b[0], b[3] - b[1]
    return [b[0] - m * w, b[1] - m * h, b[2] + m * w, b[3] + m * h]


def inside(pts, b):
    return (pts[:, 0] >= b[0]) & (pts[:, 0] <= b[2]) & (pts[:, 1] >= b[1]) & (pts[:, 1] <= b[3])


def judge_frame(kpts, patient, therapist):
    """-> (n_conf, inside_frac, on_patient, on_therapist); the last three None when too few confident keypoints."""
    k = np.asarray(kpts, float)
    conf = k[k[:, 2] >= KPT_THR][:, :2]
    if len(conf) < MIN_CONF:
        return len(conf), None, None, None
    pb = expand(patient)
    frac = float(inside(conf, pb).mean())
    cen = conf.mean(0)[None, :]
    on_pat = bool(inside(cen, pb)[0])
    ther = bool(therapist is not None and inside(cen, therapist)[0] and not on_pat)
    return len(conf), frac, on_pat, ther


def summarise(frames, judged, t_window):
    """frames: sorted posed frame numbers with a gold patient box; judged: {f: (n_conf, frac, ther)}."""
    def block(fs):
        fr = [judged[f][1] for f in fs if judged[f][1] is not None]
        op = [judged[f][2] for f in fs if judged[f][2] is not None]
        th = [judged[f][3] for f in fs if judged[f][3] is not None]
        low = sum(1 for f in fs if judged[f][1] is None)
        return dict(n_frames=len(fs), n_low_conf=low,
                    mean_inside=(float(np.mean(fr)) if fr else None),
                    frac_frames_inside_ok=(float(np.mean([x >= OK_FRAC for x in fr])) if fr else None),
                    frac_frames_ok=(float(np.mean(op)) if op else None),          # centroid on the patient
                    frac_frames_therapist=(float(np.mean(th)) if th else None),
                    n_frames_therapist=int(sum(th)) if th else 0)
    allb = block(frames)
    tb = block([f for f in frames if t_window and t_window[0] <= f <= t_window[1]])
    return allb, tb


def window_t(row):
    try:
        a, b = float(row["sit2standTUG_start"]), float(row["stand2sitTUG_stop"])
    except (TypeError, ValueError, KeyError):
        return None
    return (int(a), int(b)) if b > a > 0 else None


def read_rows(path):
    with open(path, encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def stroke_gold_stem(stem):
    """manifest stem patientNNN_chd -> gold pickle stem (patients 1-3 were recorded with one camera)."""
    pid = stem.split("_")[0]
    return f"{pid}_single001" if pid in ("patient001", "patient002", "patient003") else stem


def run():
    rows_out = []
    csv_h = read_rows(tc.COHORTS["healthy"]["gt_csv"])
    csv_s = read_rows(tc.COHORTS["stroke"]["gt_csv"])
    bq = {r["video_id"]: float(r["mIoU"]) for r in read_rows(os.path.join(STROKE, "box_quality.csv"))}
    for cohort, root in (("healthy", HEALTHY), ("stroke", STROKE)):
        man = json.load(open(tc.roster_manifest_path(cohort)))["videos"]
        for v in sorted(man, key=lambda x: x["video_id"]):
            vid, stem = v["video_id"], v["stem"]
            if "chd" not in vid:
                continue
            pose_p = os.path.join(root, "pose_hrnet", f"{vid}.json")
            if not os.path.exists(pose_p):
                print(f"  {vid}: no pose file"); continue
            if cohort == "healthy":
                shoot = os.path.basename(os.path.dirname(v["path"])).replace("_mp4", "")
                gdir, gstem = os.path.join(GT_BBOX_H, shoot), stem
                row = next((r for r in csv_h if r["Date"].strip() == v["session"] and r["subject###"].strip() == v["subject"]), None)
                sd = json.load(open(os.path.join(root, "subject_id", "disjoint", f"{vid}.json")))
                miou = ((sd.get("validation") or {}).get("spliced_vs_gold") or {}).get("mIoU")
            else:
                gdir, gstem = GT_BBOX_S, stroke_gold_stem(stem)
                row = next((r for r in csv_s if r["subject###"].strip() == v["subject"]), None)
                miou = bq.get(vid)
            patient = load_gold(os.path.join(gdir, f"{gstem}_patient_bbox_dat.pkl"))
            tp = os.path.join(gdir, f"{gstem}_therapist01_bbox_dat.pkl")
            therapist = load_gold(tp) if os.path.exists(tp) else {}
            pose = json.load(open(pose_p))
            judged, frames = {}, []
            for fs, fr in pose["frames"].items():
                f = int(fs)
                if f not in patient:
                    continue
                judged[f] = judge_frame(fr["kpts"], patient[f], therapist.get(f))
                frames.append(f)
            frames.sort()
            tw = window_t(row) if row else None
            allb, tb = summarise(frames, judged, tw)
            rows_out.append(dict(cohort=cohort, video_id=vid, mIoU=miou, flagged=(miou is not None and miou < IOU_REF),
                                 n_posed=len(pose["frames"]), n_gold_patient=len(patient),
                                 window_T=tw, all_frames=allb, tug_window=tb))
            print(f"  {vid:32s} mIoU {miou if miou is None else round(miou, 3)!s:6} flag {int(rows_out[-1]['flagged'])} "
                  f"| all: ok {allb['frac_frames_ok']!s:6.6} ther {allb['frac_frames_therapist']!s:6.6} "
                  f"| TUG: n {tb['n_frames']:5d} ok {tb['frac_frames_ok']!s:6.6} ther {tb['frac_frames_therapist']!s:6.6}")
    summary = {}
    for cohort in ("healthy", "stroke"):
        rs = [r for r in rows_out if r["cohort"] == cohort]
        fl = [r for r in rs if r["flagged"]]
        def agg(sel, key):
            vals = [r["tug_window"][key] for r in sel if r["tug_window"][key] is not None]
            return dict(n=len(vals), min=(min(vals) if vals else None), median=(float(np.median(vals)) if vals else None),
                        max=(max(vals) if vals else None))
        summary[cohort] = dict(n_videos=len(rs), n_flagged=len(fl), flagged=[r["video_id"] for r in fl],
                               tug_frac_frames_ok=agg(rs, "frac_frames_ok"),
                               tug_frac_frames_ok_flagged=agg(fl, "frac_frames_ok"),
                               tug_frac_frames_therapist=agg(rs, "frac_frames_therapist"),
                               tug_frac_frames_therapist_flagged=agg(fl, "frac_frames_therapist"),
                               n_videos_any_therapist_frame_tug=sum(1 for r in rs if (r["tug_window"]["frac_frames_therapist"] or 0) > 0),
                               n_videos_therapist_over_5pct_tug=sum(1 for r in rs if (r["tug_window"]["frac_frames_therapist"] or 0) > 0.05),
                               n_videos_ok_below_90pct_tug=sum(1 for r in rs if r["tug_window"]["frac_frames_ok"] is not None and r["tug_window"]["frac_frames_ok"] < 0.9))
    json.dump(dict(params=dict(kpt_thr=KPT_THR, margin=MARGIN, ok_frac=OK_FRAC, min_conf=MIN_CONF, iou_ref=IOU_REF,
                               window="T (sit2standTUG_start .. stand2sitTUG_stop)"),
                   rows=rows_out, summary=summary), open(OUT, "w"), indent=1)
    print(json.dumps(summary, indent=1))
    print(f"wrote {OUT}")


def self_test():
    patient = [100.0, 100.0, 200.0, 400.0]
    therapist = [400.0, 100.0, 500.0, 400.0]
    k_in = [[150.0, 100.0 + 15 * i, 0.9] for i in range(17)]              # all inside the patient box
    k_out = [[450.0, 100.0 + 15 * i, 0.9] for i in range(17)]             # all inside the therapist box
    k_low = [[150.0, 150.0, 0.1] for _ in range(17)]                       # nothing confident
    k_edge = [[100.0 - 0.09 * 100, 250.0, 0.9] for _ in range(17)]         # inside the 10 % margin
    k_tall = [[150.0, 20.0 + 30 * i, 0.9] for i in range(17)]            # full body, gold box covers the middle only
    assert judge_frame(k_in, patient, therapist) == (17, 1.0, True, False)
    assert judge_frame(k_out, patient, therapist) == (17, 0.0, False, True)
    assert judge_frame(k_low, patient, therapist) == (0, None, None, None)
    assert judge_frame(k_edge, patient, therapist)[1] == 1.0
    tall = judge_frame(k_tall, patient, therapist)
    assert tall[2] is True and tall[3] is False and tall[1] < 1.0, tall
    judged = {0: judge_frame(k_in, patient, therapist), 1: judge_frame(k_out, patient, therapist),
              2: judge_frame(k_low, patient, therapist), 3: judge_frame(k_in, patient, therapist)}
    allb, tb = summarise([0, 1, 2, 3], judged, (2, 3))
    assert allb["n_frames"] == 4 and allb["n_low_conf"] == 1 and abs(allb["frac_frames_ok"] - 2 / 3) < 1e-9
    assert abs(allb["frac_frames_inside_ok"] - 2 / 3) < 1e-9
    assert allb["n_frames_therapist"] == 1 and tb["n_frames"] == 2 and tb["frac_frames_ok"] == 1.0
    a = np.zeros((5, 4, 2)); a[2] = [[10, 20], [110, 20], [10, 220], [110, 220]]
    import tempfile
    p = os.path.join(tempfile.mkdtemp(), "x_patient_bbox_dat.pkl"); pickle.dump(a, open(p, "wb"))
    assert load_gold(p) == {2: [10.0, 20.0, 110.0, 220.0]}
    assert stroke_gold_stem("patient002_chd") == "patient002_single001" and stroke_gold_stem("patient012_chd") == "patient012_chd"
    print("self-test OK")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        self_test()
    else:
        run()
