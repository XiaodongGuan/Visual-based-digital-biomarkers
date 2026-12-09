"""Stage 3 of the silver-traj substrate: per-tracklet appearance embeddings (OSNet-AIN).

Appearance is the PRIMARY (and only) stitching cue (charter decision #3): it is the one cue
that survives the temporal GAP between fragments. Extractor = torchreid OSNet-AIN
(`osnet_ain_x1_0`, domain-generalized, MIT); CLIP-ReID is the documented upgrade if the
overlay shows residual splits.

CROP HYGIENE IS MANDATORY : embed a track's box on a frame ONLY if
that box is backed by a real detection (boxmot `det_ind >= 0`); DROP degenerate boxes
(w<=1 or h<=1) — NEVER crop a coasted/predicted Kalman tail (garbage embeddings).

Inputs : results/track_botsort/<vid>.tracks.npz  (rich rows w/ det_ind)
         + the video frames
Output : results/reid/<vid>.pkl  = { raw_id: {"times":[f...], "bboxes_xywh":[[x,y,w,h]...],
                                              "scores":[...], "feats": np.ndarray[N,512]} }

RUN UNDER `silvertraj`.  python extract_reid.py --video V.mp4 --track-dir D --out-dir O --model clipreid
"""
import argparse
import os
import pickle
from collections import defaultdict

import cv2
import numpy as np

import config as C
from common import video_id_from_path


def clean_rows_by_frame(rows, min_wh=1.0):
    """Keep only detection-backed (det_ind>=0), non-degenerate boxes. Group by frame."""
    by_frame = defaultdict(list)
    kept = 0
    for r in rows:
        fid, tid, x1, y1, x2, y2, conf, det_ind = r
        if det_ind < 0:                       # coasted/predicted -> no clean crop
            continue
        if (x2 - x1) <= min_wh or (y2 - y1) <= min_wh:
            continue
        by_frame[int(fid)].append((int(tid), float(x1), float(y1), float(x2), float(y2),
                                   float(conf)))
        kept += 1
    return by_frame, kept


class OsnetBackend:
    """torchreid OSNet-AIN — manual crop then embed (512-d)."""
    def __init__(self, model, model_path, device):
        from torchreid.reid.utils import FeatureExtractor
        self.ex = FeatureExtractor(model_name=model, model_path=model_path, device=device)

    def embed(self, img, xyxys):
        crops = [img[b[1]:b[3], b[0]:b[2]] for b in xyxys]
        return self.ex(crops).cpu().numpy().astype(np.float32)


class ClipBackend:
    """boxmot CLIP-ReID (ViT-B/16) — get_features crops internally (1280-d).
    NOTE: boxmot's CLIP zoo has no MSMT17 weight; using clip_market1501.pt (CLIP-ReID person
    model). Syliz517/CLIP-ReID MSMT17 is the documented upgrade if this underperforms."""
    def __init__(self, weight, device):
        from boxmot.appearance.reid_auto_backend import ReidAutoBackend
        from pathlib import Path
        # boxmot's select_device wants 'cuda:0'/'0'/'cpu' (it strips 'cuda:' -> '0');
        # a bare 'cuda' would be mis-set as CUDA_VISIBLE_DEVICES=cuda -> 0 devices.
        if device == "cuda":
            device = "cuda:0"
        self.model = ReidAutoBackend(weights=Path(weight), device=device, half=False).model

    def embed(self, img, xyxys):
        return np.asarray(self.model.get_features(np.asarray(xyxys, dtype=np.float32), img),
                          dtype=np.float32)


def extract_one(video_path, rows, backend):
    by_frame, kept = clean_rows_by_frame(rows)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    per_id = defaultdict(lambda: {"times": [], "bboxes_xywh": [], "scores": [], "feats": []})
    fid = -1
    while True:
        ok, img = cap.read()
        if not ok:
            break
        fid += 1
        boxes = by_frame.get(fid)
        if not boxes:
            continue
        xyxys, metas = [], []
        for tid, x1, y1, x2, y2, conf in boxes:
            xi1, yi1 = max(0, int(x1)), max(0, int(y1))
            xi2, yi2 = min(W, int(round(x2))), min(H, int(round(y2)))
            if xi2 - xi1 < 2 or yi2 - yi1 < 2:       # skip degenerate crops
                continue
            xyxys.append((xi1, yi1, xi2, yi2))
            metas.append((tid, x1, y1, x2 - x1, y2 - y1, conf))
        if not xyxys:
            continue
        feats = backend.embed(img, xyxys)            # (n, D)
        for (tid, x, y, w, h, conf), f in zip(metas, feats):
            d = per_id[tid]
            d["times"].append(fid)
            d["bboxes_xywh"].append([x, y, w, h])
            d["scores"].append(conf)
            d["feats"].append(f)
    cap.release()
    out = {}
    for tid, d in per_id.items():
        out[tid] = {"times": d["times"], "bboxes_xywh": d["bboxes_xywh"],
                    "scores": d["scores"], "feats": np.stack(d["feats"]).astype(np.float32)}
    return out, kept, len(per_id)


def main():
    import warnings
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="mp4 path")
    ap.add_argument("--track-dir", default=os.path.join(C.RESULTS_DIR, "track_botsort"))
    ap.add_argument("--out-dir", required=True,
                    help="tagged per-scheme, e.g. results/reid_botsort_clipreid")
    ap.add_argument("--model", default="osnet_ain", choices=["osnet_ain", "clipreid"])
    ap.add_argument("--model-path", default="",
                    help="osnet_ain: torchreid ckpt (blank=auto-DL); clipreid: boxmot weight name")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    if args.model == "osnet_ain":
        backend = OsnetBackend("osnet_ain_x1_0", args.model_path, args.device)
    else:
        backend = ClipBackend(args.model_path or C.CLIPREID_WEIGHT, args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    videos = [args.video]
    print(f"re-ID extract  |  model={args.model}  device={args.device}  -> {args.out_dir}")
    print(f"{'video':30} {'clean_crops':>11} {'#raw_ids':>9}")
    for v in videos:
        vid = video_id_from_path(v)
        rows = np.load(os.path.join(args.track_dir, f"{vid}.tracks.npz"))["tracks"]
        emb, kept, nid = extract_one(v, rows, backend)
        out = os.path.join(args.out_dir, f"{vid}.pkl")
        with open(out, "wb") as fh:
            pickle.dump(emb, fh)
        print(f"{vid:30} {kept:>11} {nid:>9}  -> {out}")


if __name__ == "__main__":
    main()
