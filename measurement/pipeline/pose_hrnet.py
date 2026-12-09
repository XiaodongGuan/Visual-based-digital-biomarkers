"""Stage `pose` — HRNet top-down COCO-17 keypoints on the PATIENT box.

Run once per video, shared by BOTH consumers: `trans_ntu` (C2a, PoseC3D sliding window) and
`turn_geom --pose-dir` (D1b, body orientation for the turnSpot regime). env openmmlab (mmpose).

WHAT IT DOES: for every frame where the subject-ID'd patient has a silver box, HRNet-W32
(256x192, COCO) estimates 17 keypoints INSIDE that box (top-down: the box is trusted, not
re-detected). Checkpoint: $MMACTION2_ROOT/checkpoints (mmpose model zoo).

THE SILENT FAILURE THIS MUST NOT HIDE : HRNet assumes one
dominant person in the crop. An OVERSIZED box that also contains the therapist can put keypoints
on the WRONG BODY, and nothing errors. Pose output should be VALIDATED (e.g. against reference
boxes) before trans_ntu or turn_geom consume it. To make that validation possible every frame here records
`box_status` (DET/INTERP, from the silver) and the doc carries per-video diagnostics
(mean keypoint score, share of low-confidence frames) — but a high mean score does NOT prove the
right body.

Output: <out-dir>/<key>.json
  { video, video_id, predictor: "pose_hrnet", keypoint_space: "COCO-17",
    model, weights, identity: {...}, params: {...},
    frames: { "<frame>": {kpts: [[x,y,score] x 17], box_status: "DET"|"INTERP"} },
    diagnostics: {...} }
Keypoints are in ORIGINAL video pixel coordinates, rounded to 2 decimals.

  conda run -n openmmlab python pose_hrnet.py --video <mp4> \
      --silver-dir ... --subject-id-dir ... --out-dir ... --name-by video_id
"""
import argparse
import json
import os
import time

import config as C

SILVER_DIR = os.path.join(C.RESULTS_DIR, "silver")
SUBJECT_ID_DIR = os.path.join(C.RESULTS_DIR, "subject_id", "disjoint")
OUT_DIR = os.path.join(C.RESULTS_DIR, "pose_hrnet")
NAME_BY = "stem"

PREDICTOR = "pose_hrnet"
POSE_CONFIG_NAME = os.path.join("body_2d_keypoint", "topdown_heatmap", "coco",
                                "td-hm_hrnet-w32_8xb64-210e_coco-256x192.py")
POSE_CHECKPOINT = os.path.join(C.MMACTION2_ROOT, "checkpoints",
                               "hrnet_w32_coco_256x192-c78dce93_20200708.pth")
KPT_LOW_SCORE = 0.3     # reporting threshold only (diagnostics); nothing is filtered by it


def resolve_pose_config():
    """The config file, wherever this mmpose install keeps it: the pip/mim wheel bundles
    configs under <pkg>/.mim/configs/, an editable checkout has <repo>/configs/."""
    import mmpose
    pkg = os.path.dirname(mmpose.__file__)
    for root in (os.path.join(pkg, ".mim", "configs"),
                 os.path.join(os.path.dirname(pkg), "configs")):
        p = os.path.join(root, POSE_CONFIG_NAME)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"mmpose config {POSE_CONFIG_NAME} not found under {pkg}")


def subject_boxes(vid):
    """Union of the subject traj set's boxes + per-frame silver status (DET/INTERP)."""
    d = json.load(open(os.path.join(SUBJECT_ID_DIR, f"{vid}.json")))
    tids = d.get("selected_trajs") or ([d["selected_traj"]] if d.get("selected_traj") else [])
    if not tids:
        raise RuntimeError(f"{vid}: subject_id selected no traj — cannot run pose")
    silver = json.load(open(os.path.join(SILVER_DIR, f"{vid}.json")))["silver"]
    boxes, status = {}, {}
    for tid in tids:
        s = silver[tid]
        for f, b in s["boxes"].items():
            f = int(f)
            assert f not in boxes, f"traj set overlaps in time at frame {f} — not a valid splice"
            boxes[f] = [float(c) for c in b]
            status[f] = (s.get("status") or {}).get(str(f), "DET")
    return boxes, status, tids


def run_video(video_path, device=None):
    import cv2
    import numpy as np
    from mmpose.apis import inference_topdown, init_model
    from common import video_id_from_path

    device = device or C.DEVICE
    vid = video_id_from_path(video_path)
    boxes, status, tids = subject_boxes(vid)

    cfg_path = resolve_pose_config()
    model = init_model(cfg_path, POSE_CHECKPOINT, device=device)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)

    frames_out = {}
    scores_all, n_low = [], 0
    t0 = time.time()
    f = -1
    while True:
        ok, img = cap.read()
        if not ok:
            break
        f += 1
        b = boxes.get(f)
        if b is None:
            continue
        res = inference_topdown(model, img, bboxes=np.array([b], dtype=np.float32),
                                bbox_format="xyxy")
        inst = res[0].pred_instances
        kp = inst.keypoints[0]                     # (17, 2)
        ks = inst.keypoint_scores[0]               # (17,)
        mean_s = float(ks.mean())
        scores_all.append(mean_s)
        if mean_s < KPT_LOW_SCORE:
            n_low += 1
        frames_out[str(f)] = dict(
            kpts=[[round(float(x), 2), round(float(y), 2), round(float(s), 3)]
                  for (x, y), s in zip(kp, ks)],
            box_status=status[f])
    cap.release()
    sec = round(time.time() - t0, 1)

    n = len(frames_out)
    doc = dict(
        video=os.path.splitext(os.path.basename(video_path))[0], video_id=vid,
        predictor=PREDICTOR, keypoint_space="COCO-17",
        model=os.path.basename(POSE_CONFIG_NAME).replace(".py", ""),
        weights=os.path.basename(POSE_CHECKPOINT),
        identity=dict(source=os.path.relpath(SUBJECT_ID_DIR, C.PIPELINE_DIR),
                      selected_trajs=tids),
        substrate=os.path.relpath(SILVER_DIR, C.PIPELINE_DIR),
        fps=round(fps, 3),
        params=dict(bbox_format="xyxy, the silver patient box, trusted (top-down)",
                    input_size="256x192", kpt_low_score_thr=KPT_LOW_SCORE),
        caveat=("top-down pose trusts the box: an oversized box containing the therapist can put "
                "keypoints on the wrong body WITHOUT any signal here. Dataset-level validation "
                "against reference boxes is recommended before trans_ntu/turn_geom consume this."),
        runtime=dict(pose_sec=sec, n_frames_posed=n),
        diagnostics=dict(
            n_frames_posed=n,
            n_frames_interp_box=sum(1 for v in frames_out.values()
                                    if v["box_status"] == "INTERP"),
            mean_kpt_score=round(sum(scores_all) / n, 4) if n else None,
            n_frames_low_score=n_low,
            pct_frames_low_score=round(100.0 * n_low / n, 2) if n else None),
        frames=frames_out)
    return doc


def main():
    global SILVER_DIR, SUBJECT_ID_DIR, OUT_DIR, NAME_BY
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, help="mp4 path")
    ap.add_argument("--silver-dir", default=None, help=f"substrate (default {SILVER_DIR})")
    ap.add_argument("--subject-id-dir", default=None,
                    help=f"subject-ID dir, ref-mode level (default {SUBJECT_ID_DIR})")
    ap.add_argument("--out-dir", default=None, help=f"output dir (default {OUT_DIR})")
    ap.add_argument("--name-by", choices=["stem", "video_id"], default=NAME_BY,
                    help="output key: `stem` (default) or `video_id`")
    args = ap.parse_args()
    SILVER_DIR = args.silver_dir or SILVER_DIR
    SUBJECT_ID_DIR = args.subject_id_dir or SUBJECT_ID_DIR
    OUT_DIR = args.out_dir or OUT_DIR
    NAME_BY = args.name_by

    doc = run_video(args.video)
    key = doc["video_id"] if NAME_BY == "video_id" else doc["video"]
    doc["video"] = key                    # the scorer/consumer join key, like route1's out_key
    os.makedirs(OUT_DIR, exist_ok=True)
    p = os.path.join(OUT_DIR, f"{key}.json")
    with open(p, "w") as fh:
        json.dump(doc, fh, indent=1)
    d = doc["diagnostics"]
    print(f"{key:34} posed {d['n_frames_posed']} frames "
          f"(INTERP box {d['n_frames_interp_box']})  mean kpt score {d['mean_kpt_score']}  "
          f"low-score frames {d['n_frames_low_score']} ({d['pct_frames_low_score']}%)  "
          f"{doc['runtime']['pose_sec']}s -> {p}")


if __name__ == "__main__":
    main()
