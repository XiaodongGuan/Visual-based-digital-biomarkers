"""Stage (a) detection + tracking: SAM 3.1 promptable-concept video tracking (bare "person").

Prompt the WHOLE video with the bare concept `"person"` -> per-person masklets (box/frame +
persistent id) -> dump to the tracklet contract (`.tracks.npz` + MOT `.txt`) consumed by
`extract_reid.py` -> `stitch_gta.py`.

DESIGN RULE: the concept prompt is the bare category **"person"** and NOTHING
else. NEVER "walking person" / "the participant" / "person turning" -- any activity/one-walker word
would smuggle a Layer-2 prior into the activity-agnostic substrate. The prompt string is fixed below
and not a CLI knob, on purpose. Nothing here is tuned on walk-F1.

Env: dedicated **`sam3`** conda env (python 3.12, torch 2.7.1+cu126, sam3 0.1.0). Driver 545 stays
untouched; cu126 initialises via CUDA minor-version compat (verified: torch.cuda.is_available()==True
on 545.29.06). `silvertraj` / `evad_cuda` / `openmmlab` are NOT touched.

  conda run -n sam3 python sam_track_v4.py --video /path/to/video.mp4 --out-dir OUT/track

Outputs:
  <vid>.tracks.npz   tracks=[frame0, id, x1,y1,x2,y2, conf, det_ind]  (float32)  -- OUR contract.
                     det_ind is a running >=0 index so every SAM masklet box counts as
                     detection-backed for `extract_reid.py`'s crop hygiene (SAM boxes are all real
                     mask-derived detections; there are no coasted Kalman tails to exclude).
  <vid>.txt          MOT  frame(1-idx),id,x,y,w,h,conf,-1,-1,-1                 -- read-out mirror.
  <vid>.maskarea.npz mask=[frame0, id, mask_area_px]  (float32)  -- kept cheap
                     (per-box pixel area only, not the full masks) for later mask-guided re-ID /
                     occlusion signals. Enabled by default; --no-mask-area to skip.

NOTE: SAM 3.1 weights (`facebook/sam3.1`) are a GATED HuggingFace repo. Accept the license and
authenticate ONCE before running:
  huggingface-cli login          # or: export HF_TOKEN=hf_xxx
"""
import argparse
import os
import time
from collections import defaultdict

import cv2
import numpy as np

import config as C
from common import video_id_from_path

# --- DESIGN RULE: bare concept category. Do NOT add activity/role words. ---
CONCEPT_PROMPT = "person"


def _set_grounding_batch(predictor, n):
    """VRAM lever: the SAM 3.1 detector batches `batched_grounding_batch_size` FRAMES through the
    mask-segmentation head at once (default 16 -> a ~16x memory spike every 16 frames that OOMs the
    24 GB 4090 on crowded clips). Steady-state is ~4.5 GB; setting this small collapses the spike.
    Set on every submodule that carries the attribute (the tracking model + any nested detector)."""
    hits = 0
    for m in [predictor] + [predictor.model] + list(predictor.model.modules()):
        if hasattr(m, "batched_grounding_batch_size"):
            m.batched_grounding_batch_size = n
            hits += 1
    return hits


def load_predictor(use_fa3, compile_model, max_objects, multiplex_count, prob_thresh,
                   grounding_batch=2):
    """Build the SAM 3.1 multiplex video predictor (auto-downloads the gated ckpt from HF).

    use_fa3=False by default: FlashAttention-3 targets Hopper (sm_90); this box is an Ada 4090
    (sm_89) and flash-attn is not installed, so we run standard attention.
    """
    from sam3.model_builder import build_sam3_predictor
    predictor = build_sam3_predictor(
        version="sam3.1",
        use_fa3=use_fa3,
        compile=compile_model,
        max_num_objects=max_objects,
        multiplex_count=multiplex_count,
        default_output_prob_thresh=prob_thresh,
    )
    # Compat shim (repo revision mismatch, NOT a vendored-repo edit): Sam3BasePredictor.start_session
    # always forwards offload_state_to_cpu to model.init_state, but the SAM 3.1 multiplex
    # init_state signature (Sam3MultiplexTrackingWithInteractivity) does not accept that kwarg
    # (it was written for the non-multiplex model). offload_state_to_cpu defaults to False and we
    # do not use CPU offload, so dropping it is semantically a no-op. Shim the instance method.
    _orig_init_state = predictor.model.init_state

    def _init_state_compat(*a, **kw):
        kw.pop("offload_state_to_cpu", None)
        return _orig_init_state(*a, **kw)

    predictor.model.init_state = _init_state_compat
    hits = _set_grounding_batch(predictor, grounding_batch)
    print(f"[vram] batched_grounding_batch_size={grounding_batch} set on {hits} module(s)")
    return predictor


def probe_frame_size(resource_path):
    """(W, H, n_frames_hint) from an mp4 file or a JPEG frames dir."""
    if os.path.isdir(resource_path):
        import glob
        jpgs = sorted(glob.glob(os.path.join(resource_path, "*.jpg")))
        if not jpgs:
            raise RuntimeError(f"no *.jpg in frames dir: {resource_path}")
        im = cv2.imread(jpgs[0])
        h, w = im.shape[:2]
        return w, h, len(jpgs)
    cap = cv2.VideoCapture(resource_path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {resource_path}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return w, h, n


def extract_frames(video_path, out_dir, target_h):
    """Pre-extract frames to a JPEG folder (numbered 0.jpg..) which the predictor accepts as
    resource_path; this also lets us window the clip for bounded VRAM. target_h>0 downscales to
    that height (box coords are rescaled to native W,H by the caller since SAM boxes are relative);
    target_h<=0 keeps native resolution. Skips extraction if the folder already holds >= n frames."""
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))  # noqa: probe count for the resume check
    nframes_hint = H
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    Hpx = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    import glob
    existing = len(glob.glob(os.path.join(out_dir, "*.jpg")))
    if existing >= nframes_hint > 0:
        cap.release()
        return out_dir, W, Hpx, existing
    resize = target_h and target_h > 0 and target_h < Hpx
    tw, th = (int(round(W * target_h / float(Hpx))), target_h) if resize else (W, Hpx)
    i = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if resize:
            img = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(out_dir, f"{i}.jpg"), img)
        i += 1
    cap.release()
    return out_dir, W, Hpx, i


def rel_xywh_to_abs_xyxy(box_xywh, W, H):
    """SAM out_boxes_xywh are RELATIVE (0-1) top-left xywh -> absolute xyxy in pixels."""
    x, y, w, h = [float(v) for v in box_xywh]
    x1, y1 = x * W, y * H
    x2, y2 = (x + w) * W, (y + h) * H
    # clamp to frame
    x1, y1 = max(0.0, x1), max(0.0, y1)
    x2, y2 = min(float(W), x2), min(float(H), y2)
    return x1, y1, x2, y2


def _to_np(v):
    try:
        import torch
        if isinstance(v, torch.Tensor):
            return v.detach().cpu().numpy()
    except Exception:
        pass
    return np.asarray(v)


def _build_window_dir(frames_dir, start, end, win_dir):
    """Symlink frames [start, end) of frames_dir into win_dir renumbered 0.jpg.. so start_session
    tracks only this window (bounded VRAM). Returns the number of frames linked."""
    if os.path.exists(win_dir):
        import shutil
        shutil.rmtree(win_dir)
    os.makedirs(win_dir)
    n = 0
    for gf in range(start, end):
        src = os.path.join(frames_dir, f"{gf}.jpg")
        if not os.path.exists(src):
            break
        os.symlink(os.path.abspath(src), os.path.join(win_dir, f"{n}.jpg"))
        n += 1
    return n


def _track_window(predictor, win_dir, offload_video, want_mask_area, W, H, gstart, id_base, det0):
    """Track ONE window (a JPEG folder). Frame indices/ids are shifted to the global namespace:
    global_frame = gstart + local_frame; global_id = id_base + local_obj_id (keeps masklet ids
    unique across windows so the appearance stitcher can relink identities across the seam)."""
    resp = predictor.handle_request(dict(type="start_session", resource_path=win_dir,
                                         offload_video_to_cpu=offload_video))
    sid = resp["session_id"]
    predictor.handle_request(dict(type="add_prompt", session_id=sid,
                                  frame_index=0, text=CONCEPT_PROMPT))  # "person" only
    rows, mask_rows = [], []
    det_ind = det0
    for response in predictor.handle_stream_request(
            dict(type="propagate_in_video", session_id=sid)):
        gfid = gstart + int(response["frame_index"])
        out = response["outputs"]
        obj_ids = _to_np(out["out_obj_ids"]).reshape(-1)
        boxes = out["out_boxes_xywh"]
        probs = _to_np(out["out_probs"]).reshape(-1)
        masks = out.get("out_binary_masks") if want_mask_area else None
        for i in range(len(obj_ids)):
            gid = id_base + int(obj_ids[i])
            x1, y1, x2, y2 = rel_xywh_to_abs_xyxy(boxes[i], W, H)
            if (x2 - x1) <= 1.0 or (y2 - y1) <= 1.0:
                continue
            conf = float(probs[i]) if i < len(probs) else 1.0
            rows.append([gfid, gid, x1, y1, x2, y2, conf, det_ind])
            det_ind += 1
            if want_mask_area and masks is not None:
                mask_rows.append([gfid, gid, float(_to_np(masks[i]).astype(bool).sum())])
    predictor.handle_request(dict(type="close_session", session_id=sid))
    return rows, mask_rows, det_ind


def track_windowed(predictor, frames_dir, n_frames, W, H, want_mask_area, offload_video,
                   window, id_stride, max_frames):
    """Run SAM 3.1 "person" tracking over the clip in fixed-size FRAME WINDOWS.

    Why windows: the tracker's per-frame memory grows ~unbounded over a long clip (SAM 3's known
    long-video memory limitation) and OOMs the 24 GB 4090 around ~1700 frames. Windowing bounds
    peak VRAM; masklet ids are offset per window and the downstream GTA appearance stitcher relinks
    the same identity across window seams (exactly its job -- appearance survives the seam gap).
    """
    import torch
    total = min(n_frames, max_frames) if max_frames else n_frames
    rows, mask_rows = [], []
    det_ind = 0
    win_root = os.path.join(os.path.dirname(frames_dir.rstrip("/")), "_win")
    os.makedirs(win_root, exist_ok=True)
    k = 0
    for start in range(0, total, window):
        end = min(start + window, total)
        win_dir = os.path.join(win_root, f"w{k}")
        got = _build_window_dir(frames_dir, start, end, win_dir)
        if got == 0:
            break
        r, m, det_ind = _track_window(predictor, win_dir, offload_video, want_mask_area, W, H,
                                      start, (k + 1) * id_stride, det_ind)
        rows.extend(r)
        mask_rows.extend(m)
        print(f"    window {k}: frames [{start},{start+got}) -> {len(r)} rows, "
              f"{len(set(x[1] for x in r))} masklet ids")
        import shutil
        shutil.rmtree(win_dir, ignore_errors=True)
        torch.cuda.empty_cache()
        k += 1
    return rows, mask_rows


def save_outputs(rows, mask_rows, out_dir, vid):
    os.makedirs(out_dir, exist_ok=True)
    arr = np.asarray(rows, dtype=np.float32).reshape(-1, 8)
    npz = os.path.join(out_dir, f"{vid}.tracks.npz")
    np.savez(npz, tracks=arr)
    # MOT-txt mirror (xywh top-left, 1-indexed) -- identical format to track_botsort.py
    txt = os.path.join(out_dir, f"{vid}.txt")
    lines = []
    for r in arr[np.argsort(arr[:, 0])] if len(arr) else arr:
        fid, tid, x1, y1, x2, y2, conf, _di = r
        lines.append(f"{int(fid)+1},{int(tid)},{x1:.2f},{y1:.2f},{x2-x1:.2f},{y2-y1:.2f},"
                     f"{conf:.2f},-1,-1,-1")
    with open(txt, "w") as fh:
        fh.write("\n".join(lines) + ("\n" if lines else ""))
    if mask_rows:
        marr = np.asarray(mask_rows, dtype=np.float32).reshape(-1, 3)
        np.savez(os.path.join(out_dir, f"{vid}.maskarea.npz"), mask=marr)
    return txt, npz, arr


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, help="single mp4 path")
    ap.add_argument("--vid", help="override the derived video_id (default: the mp4 stem)")
    ap.add_argument("--out-dir", default=os.path.join(C.RESULTS_DIR, "sam_track_v4"))
    ap.add_argument("--downscale-h", type=int, default=720,
                    help="pre-extract frames at this height into a JPEG dir; boxes rescaled to native "
                         "(re-ID re-crops the native video, so this only affects box precision). "
                         "0 = native. Default 720 (mask-storage VRAM lever).")
    ap.add_argument("--window", type=int, default=1000,
                    help="frames per SAM session (bounds VRAM; the stitcher relinks ids across "
                         "seams). ~1700 OOMs the 4090, so 1000 leaves margin.")
    ap.add_argument("--frames-cache", default=os.path.join(C.RESULTS_DIR, "sam_track_v4", "_frames"),
                    help="where --downscale-h dumps per-video JPEG folders")
    ap.add_argument("--max-frames", type=int, default=0,
                    help="stop after N frames (smoke test / longest-clip VRAM probe). 0 = full clip.")
    ap.add_argument("--use-fa3", action="store_true",
                    help="enable FlashAttention-3 (Hopper only; leave OFF on the 4090)")
    ap.add_argument("--compile", dest="compile_model", action="store_true",
                    help="torch.compile the model (~2x, SAM 3.1); off by default for a first run")
    ap.add_argument("--max-objects", type=int, default=16,
                    help="max tracked masklets (VRAM lever)")
    ap.add_argument("--multiplex-count", type=int, default=16,
                    help="objects per multiplex bucket (VRAM lever; lower = less memory)")
    ap.add_argument("--offload-video", dest="offload_video", action="store_true", default=True,
                    help="keep decoded frames on CPU (VRAM lever; ON by default for long clips)")
    ap.add_argument("--no-offload-video", dest="offload_video", action="store_false")
    ap.add_argument("--grounding-batch", type=int, default=2,
                    help="frames the detector batches through the mask-seg head at once (default 16 "
                         "in-repo OOMs the 4090; 2 fits with margin). PRIMARY VRAM lever.")
    ap.add_argument("--prob-thresh", type=float, default=0.5,
                    help="SAM presence/output probability threshold (recall floor; NOT walk-tuned)")
    ap.add_argument("--no-mask-area", dest="mask_area", action="store_false", default=True,
                    help="skip the per-box mask-area sidecar")
    args = ap.parse_args()

    videos = [args.video]

    print(f"SAM 3.1 concept-track  prompt={CONCEPT_PROMPT!r}  fa3={args.use_fa3} "
          f"compile={args.compile_model}  downscale_h={args.downscale_h or 'native'}  "
          f"-> {args.out_dir}")
    predictor = load_predictor(args.use_fa3, args.compile_model, args.max_objects,
                               args.multiplex_count, args.prob_thresh, args.grounding_batch)

    print(f"win={args.window}  downscale_h={args.downscale_h or 'native'}  offload_video="
          f"{args.offload_video}  grounding_batch={args.grounding_batch}")
    print(f"{'video':32} {'#frames':>8} {'#masklet_ids':>12} {'#rows':>8} {'sec':>7}")
    for v in videos:
        vid = args.vid or video_id_from_path(v)
        t0 = time.time()
        fdir = os.path.join(args.frames_cache, vid)
        _rp, W, H, nfr_extracted = extract_frames(v, fdir, args.downscale_h)
        rows, mask_rows = track_windowed(predictor, fdir, nfr_extracted, W, H, args.mask_area,
                                         args.offload_video, args.window, 100000, args.max_frames)
        txt, npz, arr = save_outputs(rows, mask_rows, args.out_dir, vid)
        n_ids = len(set(arr[:, 1].astype(int))) if len(arr) else 0
        nfr = len(set(arr[:, 0].astype(int))) if len(arr) else 0
        print(f"{vid:32} {nfr:>8} {n_ids:>12} {len(arr):>8} {time.time()-t0:>7.1f}  -> {txt}")


if __name__ == "__main__":
    main()
