"""Stage `trans_rule` — BOTH transitions from stage (f)'s predicted boundaries.

A RULE, not a prediction : wherever the route-1 majority
timeline switches sit->stand (or stand->sit), a transition window of PRE-DECLARED duration is
placed around the boundary. No model runs; this is the zero-cost baseline the C1 (AVA `get up`)
and C2a (PoseC3D NTU-60) predictors are compared against. The three are published together with
their agreement rate.

PRE-DECLARED PARAMETERS (fixed a priori) — median transition durations from the development
annotations, recorded before any trans_rule result existed, never tuned on accuracy:

  SIT2STAND_SEC = 2.42   GT median sit->stand duration; window CENTRED on the boundary
  STAND2SIT_SEC = 3.32   GT median stand->sit duration; window CENTRED on the boundary

BOUNDARY RULE (declared here, before this rule has ever been scored):
  * densify the majority windows exactly as score_actions.py does (plurality of covering
    windows, ties by the fixed class order walk > stand > sit, uncovered = UNPREDICTED);
  * collapse the frame timeline into maximal runs of one label and DROP UNPREDICTED runs;
  * every adjacent (sit, stand) run pair yields `sit2stand`, every (stand, sit) pair yields
    `stand2sit`, at boundary frame = midpoint of the gap between the two runs (= the shared
    edge when they touch);
  * no minimum run length, no smoothing — jitter is reported, not filtered.

Stdlib only (base python).

  python trans_rule.py --video <mp4 path> --pred-dir <route1_preds>/majority \
                       --out-dir <trans_rule> --name-by video_id
"""
import argparse
import json
import os
from collections import Counter

import config as C

PRED_DIR = os.path.join(C.RESULTS_DIR, "route1_preds", "majority")
OUT_DIR = os.path.join(C.RESULTS_DIR, "trans_rule")
NAME_BY = "stem"

PREDICTOR = "trans_rule"
KIND = "rule (derived from route1 predicted sit/stand boundaries), NOT an independent prediction"
SOURCE_CLASSES = ["walk", "stand", "sit"]     # route1's emission set, in tie-break order
FPS = 30.0

# --- pre-declared (fixed a priori): GT median transition durations, window centred on the boundary. ---
SIT2STAND_SEC = 2.42
STAND2SIT_SEC = 3.32
UNPRED = "UNPREDICTED"


def video_id_from_path(path):
    """Same as common.video_id_from_path (`common` imports cv2; this stage is stdlib-only)."""
    return os.path.splitext(os.path.basename(path))[0]


def densify(pred):
    """Majority windows -> per-frame labels, exactly score_actions.densify's rule."""
    n = 1 + max(int(w["end_f"]) for w in pred["windows"]) if pred["windows"] else 0
    acc = {}
    for w in pred["windows"]:
        scores = w.get("scores") or {w["cls"]: 1.0}
        for f in range(max(0, int(w["start_f"])), n and min(n - 1, int(w["end_f"])) + 1):
            c = acc.setdefault(f, Counter())
            for k, v in scores.items():
                c[k] += float(v)
    out = []
    for f in range(n):
        c = acc.get(f)
        if not c:
            out.append(UNPRED)
        else:
            best = max(c.values())
            out.append(next(k for k in SOURCE_CLASSES if c.get(k, float("-inf")) == best))
    return out


def runs_of(labels):
    """Maximal same-label runs, UNPREDICTED runs dropped. -> [(label, start_f, end_f)]"""
    out, start = [], 0
    for f in range(1, len(labels) + 1):
        if f == len(labels) or labels[f] != labels[start]:
            if labels[start] != UNPRED:
                out.append((labels[start], start, f - 1))
            start = f
    return out


def transitions(labels):
    """-> [{cls, boundary_f, start_f, end_f, from_run, to_run}] per the boundary rule."""
    out = []
    rr = runs_of(labels)
    for (l1, s1, e1), (l2, s2, e2) in zip(rr, rr[1:]):
        cls = ("sit2stand" if (l1, l2) == ("sit", "stand") else
               "stand2sit" if (l1, l2) == ("stand", "sit") else None)
        if cls is None:
            continue
        b = (e1 + s2 + 1) // 2                      # midpoint of the gap; e1+1 when adjacent
        half = round((SIT2STAND_SEC if cls == "sit2stand" else STAND2SIT_SEC) * FPS) // 2
        out.append(dict(cls=cls, boundary_f=b,
                        start_f=max(0, b - half), end_f=b + half,
                        from_run=[l1, s1, e1], to_run=[l2, s2, e2],
                        gap_frames=s2 - e1 - 1))
    return out


def run_video(video_path):
    vid = video_id_from_path(video_path)
    stem = os.path.splitext(os.path.basename(video_path))[0]
    key = vid if NAME_BY == "video_id" else stem
    pred = json.load(open(os.path.join(PRED_DIR, f"{key}.json")))
    trs = transitions(densify(pred))
    doc = dict(
        video=key, video_id=vid,
        predictor=PREDICTOR, kind=KIND,
        label_space="PHASE_CLASS_V2 transitions (sit2stand, stand2sit)",
        source=f"{PREDICTOR}/{os.path.relpath(PRED_DIR, C.PIPELINE_DIR)}",
        upstream=dict(source=pred.get("source"), aggregation=pred.get("aggregation"),
                      n_windows=pred.get("n_windows")),
        fps=round(FPS),
        params=dict(sit2stand_sec=SIT2STAND_SEC, stand2sit_sec=STAND2SIT_SEC,
                    placement="window centred on the run boundary (midpoint of any gap)",
                    min_run_frames=0, smoothing=None,
                    declared="GT median durations — fixed before any scoring"),
        n_windows=len(trs),
        windows=[dict(start_f=t["start_f"], end_f=t["end_f"], cls=t["cls"]) for t in trs],
        diagnostics=dict(transitions=trs))
    return doc, key


def main():
    global PRED_DIR, OUT_DIR, NAME_BY
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, help="mp4 path (frames are NOT decoded)")
    ap.add_argument("--pred-dir", default=None,
                    help=f"route1 majority prediction dir (default {PRED_DIR})")
    ap.add_argument("--out-dir", default=None, help=f"output dir (default {OUT_DIR})")
    ap.add_argument("--name-by", choices=["stem", "video_id"], default=NAME_BY,
                    help="output key: `stem` (default) or `video_id`")
    args = ap.parse_args()
    PRED_DIR = args.pred_dir or PRED_DIR
    OUT_DIR = args.out_dir or OUT_DIR
    NAME_BY = args.name_by

    doc, key = run_video(args.video)
    os.makedirs(OUT_DIR, exist_ok=True)
    p = os.path.join(OUT_DIR, f"{key}.json")
    with open(p, "w") as fh:
        json.dump(doc, fh, indent=1)
    kinds = Counter(w["cls"] for w in doc["windows"])
    print(f"{key:34} transitions {doc['n_windows']} {dict(kinds)} -> {p}")


if __name__ == "__main__":
    main()
