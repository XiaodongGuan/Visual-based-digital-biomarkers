"""Stage `trans_ntu` — BOTH transitions via PoseC3D NTU-60, sliding window.

The pose-based member of the three-way transition comparison (C1 `trans_ava` / C2b `trans_rule` /
C2a this). PoseC3D (SlowOnly-R50, NTU60 XSub, keypoint modality, mmaction2 model-zoo
checkpoint) classifies a sliding window of the PATIENT's COCO-17 keypoints from stage `pose`:

    NTU-60  8: "sitting down"                        -> stand2sit
    NTU-60  9: "standing up (from sitting position)" -> sit2stand

Class ids are resolved BY NAME from the label map at runtime, never hardcoded.

FEASIBILITY CAVEAT: PoseC3D is a TRIMMED-CLIP classifier used here in sliding-window mode, and NTU-60
is clean lab capture. Both gaps are structural and are stamped into every output doc.

PRE-DECLARED PARAMETERS (invariant I5, declared here before this predictor has ever been scored):
  WINDOW_FRAMES = 72   2.4 s at 30 fps ~= the GT median sit->stand duration (2.42 s);
                       one window length for both directions — the GT medians differ (3.32 s
                       stand->sit) but a per-class window would double the sweep surface
  STRIDE_FRAMES = 16   route-1's stride, for window-grid comparability
  SCORE_THR     = 0.4  route-1's action_thr REUSED verbatim (softmax here vs sigmoid
                       there — a strong claim on 60 classes; recorded, not tuned)
  vote rule            per window: emit hard cls = argmax of the two mapped classes if its
                       softmax score > SCORE_THR, else ABSTAIN (frame stays UNPREDICTED)

  conda run -n openmmlab python trans_ntu.py --video <mp4> \
      --pose-dir ... --out-dir ... --name-by video_id
"""
import argparse
import json
import os
import time

import config as C

POSE_DIR = os.path.join(C.RESULTS_DIR, "pose_hrnet")
OUT_DIR = os.path.join(C.RESULTS_DIR, "trans_ntu")
NAME_BY = "stem"

PREDICTOR = "trans_ntu"
NTU_CONFIG = os.path.join(C.MMACTION2_ROOT, "configs", "skeleton", "posec3d",
                          "slowonly_r50_8xb16-u48-240e_ntu60-xsub-keypoint.py")
NTU_CHECKPOINT = os.path.join(C.MMACTION2_ROOT, "checkpoints",
                              "slowonly_r50_8xb16-u48-240e_ntu60-xsub-keypoint_20220815-38db104b.pth")
NTU_LABEL_MAP = os.path.join(C.MMACTION2_ROOT, "tools", "data", "skeleton",
                             "label_map_ntu60.txt")
# NTU label-name fragment -> our V2 class. Ids resolved from the label map at runtime.
NAME_TO_CLS = {"sitting down": "stand2sit", "standing up": "sit2stand"}

# --- pre-declared (fixed a priori) — see the docstring. DO NOT re-tune against a scoreboard. ---
WINDOW_FRAMES = 72
STRIDE_FRAMES = 16
SCORE_THR = 0.4


def resolve_ntu_ids():
    """label map line index (0-based = model class index) for each target, by name."""
    lines = [ln.strip().lower() for ln in open(NTU_LABEL_MAP)]
    out = {}
    for frag, cls in NAME_TO_CLS.items():
        hits = [i for i, ln in enumerate(lines) if frag in ln]
        assert len(hits) == 1, f"label map: {frag!r} matched lines {hits}"
        out[cls] = hits[0]
    return out


def load_pose(vid_key):
    p = os.path.join(POSE_DIR, f"{vid_key}.json")
    d = json.load(open(p))
    return d


def run_video(video_path):
    import numpy as np
    from mmaction.apis import inference_skeleton, init_recognizer
    from common import probe_video, video_id_from_path

    vid = video_id_from_path(video_path)
    stem = os.path.splitext(os.path.basename(video_path))[0]
    key = vid if NAME_BY == "video_id" else stem
    pose = load_pose(key)
    meta = probe_video(video_path)
    h, w = meta["height"], meta["width"]
    n_video = meta["num_frames"]

    ids = resolve_ntu_ids()
    model = init_recognizer(NTU_CONFIG, NTU_CHECKPOINT, device=C.DEVICE)

    frames = pose["frames"]
    posed = sorted(int(f) for f in frames)
    wins, n_abstain, n_skipped = [], 0, 0
    t0 = time.time()
    lo = posed[0]
    while lo + WINDOW_FRAMES - 1 <= posed[-1]:
        hi = lo + WINDOW_FRAMES - 1
        seq = [f for f in range(lo, hi + 1) if str(f) in frames]
        if len(seq) < WINDOW_FRAMES // 2:          # window mostly off the traj: no claim
            n_skipped += 1
            lo += STRIDE_FRAMES
            continue
        pose_results = []
        for f in seq:
            kp = np.array(frames[str(f)]["kpts"], dtype=np.float32)   # (17, 3)
            pose_results.append(dict(keypoints=kp[None, :, :2],
                                     keypoint_scores=kp[None, :, 2]))
        res = inference_skeleton(model, pose_results, (h, w))
        scores = res.pred_score.cpu().numpy()
        two = {cls: round(float(scores[i]), 5) for cls, i in ids.items()}
        top_i = int(scores.argmax())
        rec = dict(start_f=lo, end_f=hi, scores_transitions=two,
                   top1=dict(idx=top_i, score=round(float(scores[top_i]), 5)))
        cls = max(two, key=two.get)
        if two[cls] > SCORE_THR:
            rec["cls"] = cls
        else:
            n_abstain += 1
        wins.append(rec)
        lo += STRIDE_FRAMES
    sec = round(time.time() - t0, 1)

    emitted = [dict(start_f=w_["start_f"], end_f=w_["end_f"], cls=w_["cls"])
               for w_ in wins if "cls" in w_]
    doc = dict(
        video=key, video_id=vid,
        predictor=PREDICTOR,
        label_space="NTU-60 -> PHASE_CLASS_V2 transitions (sit2stand, stand2sit)",
        model=os.path.basename(NTU_CONFIG).replace(".py", ""),
        weights=os.path.basename(NTU_CHECKPOINT),
        ntu_class_ids=ids,
        pose_source=dict(dir=os.path.relpath(POSE_DIR, C.PIPELINE_DIR),
                         predictor=pose.get("predictor"), weights=pose.get("weights"),
                         n_frames_posed=len(frames)),
        fps=round(meta["fps"]),
        caveat=("FEASIBILITY CHECK, not a measurement: PoseC3D is a trimmed-clip classifier used "
                "in sliding-window mode, and NTU-60 is clean lab capture. "
                "Also inherits pose's silent wrong-body risk (see pose_hrnet.py)."),
        params=dict(window_frames=WINDOW_FRAMES, stride_frames=STRIDE_FRAMES,
                    score_thr=SCORE_THR, score_head="softmax over 60 classes",
                    vote="argmax of the two mapped classes if > thr, else abstain",
                    declared="trans_ntu.py docstring — fixed before any C2a scoring"),
        runtime=dict(ntu_sec=sec, n_windows=len(wins), n_abstained=n_abstain,
                     n_skipped_off_traj=n_skipped, n_video_frames=n_video),
        n_windows=len(emitted),
        windows=emitted,
        windows_raw=wins)
    return doc, key


def main():
    global POSE_DIR, OUT_DIR, NAME_BY
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, help="mp4 path (probed for size/fps, not decoded)")
    ap.add_argument("--pose-dir", default=None, help=f"stage `pose` output (default {POSE_DIR})")
    ap.add_argument("--out-dir", default=None, help=f"output dir (default {OUT_DIR})")
    ap.add_argument("--name-by", choices=["stem", "video_id"], default=NAME_BY,
                    help="output key: `stem` (default) or `video_id`")
    args = ap.parse_args()
    POSE_DIR = args.pose_dir or POSE_DIR
    OUT_DIR = args.out_dir or OUT_DIR
    NAME_BY = args.name_by

    doc, key = run_video(args.video)
    os.makedirs(OUT_DIR, exist_ok=True)
    p = os.path.join(OUT_DIR, f"{key}.json")
    with open(p, "w") as fh:
        json.dump(doc, fh, indent=1)
    rt = doc["runtime"]
    from collections import Counter
    kinds = Counter(w_["cls"] for w_ in doc["windows"])
    print(f"{key:34} windows {rt['n_windows']} (abstain {rt['n_abstained']}, "
          f"off-traj {rt['n_skipped_off_traj']})  emitted {dict(kinds)}  "
          f"{rt['ntu_sec']}s -> {p}")


if __name__ == "__main__":
    main()
