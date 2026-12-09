"""Stage `trans_ava` — `sit2stand` from AVA `get up`, pure post-processing.

The cheapest member of the three-way transition comparison (C1 this / C2b `trans_rule` /
C2a `trans_ntu`). NO inference: stage (f) already scored every window against all 80 AVA classes;
`route1_slowfast.py --save-all-scores` persists that vector into the raw doc, and this stage just reads out
one class:

    AVA  6: "get up"  ->  sit2stand

ASYMMETRY : AVA has NO "sit down" class usable here, so C1 emits `sit2stand`
ONLY. The comparison with C2a/C2b is on the sit2stand half alone; `stand2sit` from this stage is
UNPREDICTED, never a negative claim.

The class id is resolved BY NAME from the raw doc's own `ava_label_map`, never hardcoded.

PRE-DECLARED PARAMETERS (fixed a priori):
  SCORE_THR = 0.4   route-1's `action_thr` REUSED verbatim (same sigmoid head, same
                    windows — the exact rule stage (f) applies to walk/stand/sit). Not tuned.
  vote rule         per window: emit hard cls `sit2stand` iff scores_all["get up"] > SCORE_THR;
                    the window span is the raw doc's nominal [start_f, end_f], unchanged.

Requires raw docs written WITH `--save-all-scores` . A raw doc without `scores_all`
fails loudly — no silent empty timeline.

Stdlib only (base python).

  python trans_ava.py --video <mp4 path> --raw-dir <route1_slowfast> \
                      --out-dir <trans_ava> --name-by video_id
"""
import argparse
import json
import os

import config as C

RAW_DIR = os.path.join(C.RESULTS_DIR, "route1_slowfast")
OUT_DIR = os.path.join(C.RESULTS_DIR, "trans_ava")
NAME_BY = "stem"

PREDICTOR = "trans_ava"
GET_UP_NAME = "get up"
SCORE_THR = 0.4          # pre-declared (fixed a priori): route-1's action_thr, reused verbatim


def video_id_from_path(path):
    """Same as common.video_id_from_path (`common` imports cv2; this stage is stdlib-only)."""
    return os.path.splitext(os.path.basename(path))[0]


def get_up_id(raw):
    lm = raw.get("ava_label_map")
    if not lm:
        raise RuntimeError(
            f"{raw.get('video_id')}: raw doc has no `ava_label_map` — it was written without "
            f"--save-all-scores . Re-run stage (f) with the flag; refusing to emit an "
            f"empty timeline silently.")
    hits = [k for k, v in lm.items() if v.strip().lower() == GET_UP_NAME]
    assert len(hits) == 1, f"ava_label_map: {GET_UP_NAME!r} matched {hits}"
    return hits[0]


def run_video(video_path):
    vid = video_id_from_path(video_path)
    stem = os.path.splitext(os.path.basename(video_path))[0]
    key = vid if NAME_BY == "video_id" else stem
    raw = json.load(open(os.path.join(RAW_DIR, f"{key}.json")))
    gid = get_up_id(raw)

    wins, n_abstain = [], 0
    for w in raw["windows"]:
        sa = w.get("scores_all")
        if sa is None:
            raise RuntimeError(f"{key}: window at kf={w.get('keyframe')} has no `scores_all` — "
                               f"raw doc predates --save-all-scores ; re-run stage (f)")
        s = float(sa[gid])
        if s > SCORE_THR:
            wins.append(dict(start_f=w["start_f"], end_f=w["end_f"], cls="sit2stand",
                             get_up_score=round(s, 5)))
        else:
            n_abstain += 1

    doc = dict(
        video=key, video_id=vid,
        predictor=PREDICTOR,
        label_space="AVA-80 `get up` -> PHASE_CLASS_V2 `sit2stand` ONLY (AVA has no sit-down)",
        model=raw.get("model"), weights="stage (f) raw scores — no new inference",
        ava_class_id={GET_UP_NAME: gid},
        source=f"{PREDICTOR}/{os.path.relpath(RAW_DIR, C.PIPELINE_DIR)}",
        upstream=dict(substrate=raw.get("substrate"), identity=raw.get("identity", {}).get("source"),
                      clip_params=raw.get("clip_params")),
        fps=round(raw["video_meta"]["fps"]),
        no_claim=("`stand2sit` is NEVER emitted by this predictor (AVA asymmetry) — those frames "
                  "stay UNPREDICTED. Compare with C2a/C2b on the sit2stand half only."),
        params=dict(score_thr=SCORE_THR,
                    declared="route-1 action_thr reused verbatim — trans_ava.py docstring, "
                             "fixed before any C1 scoring"),
        n_windows=len(wins),
        windows=[dict(start_f=w["start_f"], end_f=w["end_f"], cls=w["cls"]) for w in wins],
        diagnostics=dict(n_windows_scored=len(raw["windows"]), n_abstained=n_abstain,
                         emitted=wins))
    return doc, key


def main():
    global RAW_DIR, OUT_DIR, NAME_BY
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, help="mp4 path (frames are NOT decoded)")
    ap.add_argument("--raw-dir", default=None,
                    help=f"route1 raw dir with scores_all (default {RAW_DIR})")
    ap.add_argument("--out-dir", default=None, help=f"output dir (default {OUT_DIR})")
    ap.add_argument("--name-by", choices=["stem", "video_id"], default=NAME_BY,
                    help="output key: `stem` (default) or `video_id`")
    args = ap.parse_args()
    RAW_DIR = args.raw_dir or RAW_DIR
    OUT_DIR = args.out_dir or OUT_DIR
    NAME_BY = args.name_by

    doc, key = run_video(args.video)
    os.makedirs(OUT_DIR, exist_ok=True)
    p = os.path.join(OUT_DIR, f"{key}.json")
    with open(p, "w") as fh:
        json.dump(doc, fh, indent=1)
    d = doc["diagnostics"]
    print(f"{key:34} sit2stand windows {doc['n_windows']} / {d['n_windows_scored']} scored "
          f"(abstain {d['n_abstained']}) -> {p}")


if __name__ == "__main__":
    main()
