"""Stage (f) ACTION RECOGNITION: SlowFast/AVA-80 given-box run on the SUBJECT's trajectory.

The patient's full-clip, identity-stable boxes (stage c trajectories + the traj(s) that
`subject_id.py --ref-mode disjoint` selected) are fed to SlowFast as RoI proposals:

    <subject-id-dir>/<vid>.json   ->  selected_trajs
    <silver-dir>/<vid>.json       ->  those trajs' per-frame boxes
    -> SlowFast given-box RoIAlign at each window keyframe
    -> per-window AVA scores for  14: walk, 12: stand, 11: sit
    -> aggregate over overlapping windows -> per-window prediction docs (majority / soft)

SCOPE: walk / sit / stand only. `turn` is not taken from AVA — AVA-80's `60: turn` is
"turn a screwdriver", object manipulation, so using it would be measurement fraud. No turn class is
emitted or claimed.

Window parameters (fixed): clip_len 32 x frame_interval 2 = 64 f = 2.13 s window @30 fps;
  stride 16 (0.53 s);  short_side 256;  action_thr 0.4;  nominal window span [kf - 32, kf + 32]
  with "direct" edges.

AGGREGATION over overlapping windows — both fixed a priori, primary chosen before any score was seen:
  majority (PRIMARY) : each covering window votes for its argmax class among
      {walk,stand,sit} IF that score > action_thr, else ABSTAINS; frame label = plurality of votes;
      a frame with no votes is UNPREDICTED and counts as an error, never as a free pass. (Plurality is
      the 3-class generalization of the binary ">half voted walk"; a strict >half rule would leave a
      large share of frames undecided for no measurement gain.)
  soft (SECONDARY, sensitivity check) : sum the sigmoid scores per class over covering windows, argmax.
      Never abstains, so it has no UNPREDICTED frames. Reported alongside, not instead.

KNOWN SAMPLING ASYMMETRY (inherited from mmaction2, NOT introduced here): `SampleAVAFrames` actually
feeds the model frames [kf-62 .. kf] — the clip ENDS at the keyframe — while the nominal span used for
aggregation is [kf-32, kf+32]. So a window's label is attached ~1 s later than its evidence. Kept
as-is and flagged rather than silently "fixed".

  conda activate openmmlab
  python route1_slowfast.py --video V.mp4 --silver-dir S --subject-id-dir I/disjoint \
      --raw-dir R --pred-dir P --name-by video_id [--save-all-scores]
  python route1_slowfast.py --from-raw --raw-dir R --pred-dir P   # re-derive predictions only
"""
import argparse
import json
import os
from collections import Counter

import config as C
# NOTE: `common` pulls in cv2, so it is imported lazily inside run_video() only — that keeps
# `--from-raw` (pure aggregation) runnable under base python when the GPU envs are unavailable.

# DEFAULT dirs; every one is overridable by a flag, and the dirs actually used are stamped into
# every raw doc (`substrate`, `identity.source`) and every prediction doc (`source`).
SILVER_DIR = os.path.join(C.RESULTS_DIR, "silver")
SUBJECT_ID_DIR = os.path.join(C.RESULTS_DIR, "subject_id", "disjoint")
RAW_DIR = os.path.join(C.RESULTS_DIR, "route1_slowfast")
PRED_DIR = os.path.join(C.RESULTS_DIR, "route1_preds")

# Output key: video STEM or `video_id` (see common.video_id_from_path). The key is the filename AND
# the prediction doc's `video` field.
NAME_BY = "stem"

TARGET = ["walk", "stand", "sit"]        # our classes; `turn` descoped, never emitted
AVA_NAME = {"walk": "walk", "stand": "stand", "sit": "sit"}   # exact AVA-80 label names
STRIDE = 16
SHORT_SIDE = 256
ACTION_THR = 0.4
AGGREGATIONS = ["majority", "soft"]


# ---------------------------------------------------------------------------
def subject_trajs(vid, rank=0):
    """The subject traj SET chosen by subject_id.py (disjoint mode).

    rank=0 -> `selected_trajs`, the spliced multi-fragment subject (the product path). The subject
    may legitimately be more than one traj if the substrate fragments them; the set members are
    non-co-occurring by construction, so their boxes union into one timeline without conflict.
    rank>=1 -> the single traj at that position in the OK ranking. Used ONLY as a control
    (`--traj-rank 1` = the runner-up): if the runner-up's action timeline scores as well as the
    subject's against the PATIENT's GT, the score is measuring the room's protocol structure rather
    than this person's actions. A falsification test, not a second product.
    """
    d = json.load(open(os.path.join(SUBJECT_ID_DIR, f"{vid}.json")))
    if rank == 0:
        tids = d.get("selected_trajs") or ([d["selected_traj"]] if d.get("selected_traj") else [])
        if not tids:
            raise RuntimeError(f"{vid}: subject_id selected no traj — cannot run route 1")
        score = next(r["subject_score"] for r in d["ranking"] if r["tid"] == tids[0])
        return tids, d["margin"], score, d["validation"], d.get("spliced", {})
    ok = [r for r in d["ranking"] if r["status"] == "OK"]
    if len(ok) <= rank:
        raise RuntimeError(f"{vid}: no traj at rank {rank}")
    return [ok[rank]["tid"]], d["margin"], ok[rank]["subject_score"], d["validation"], {}


def traj_boxes(vid, tids):
    """Union the set's boxes into ONE subject timeline (DET + INTERP), keeping provenance.
    -> ({frame -> xyxy}, span, n_det, {frame -> tid})"""
    silver = json.load(open(os.path.join(SILVER_DIR, f"{vid}.json")))["silver"]
    boxes, prov, n_det = {}, {}, 0
    for tid in tids:
        s = silver[tid]
        n_det += s["n_det"]
        for f, b in s["boxes"].items():
            f = int(f)
            assert f not in boxes, f"traj set overlaps in time at frame {f} — not a valid splice"
            boxes[f] = [float(c) for c in b]
            prov[f] = tid
    fr = sorted(boxes)
    return boxes, [fr[0], fr[-1]], n_det, prov


# ---------------------------------------------------------------------------
# the GPU run
# ---------------------------------------------------------------------------
def run_video(video_path, stride=STRIDE, short_side=SHORT_SIDE, device=None, traj_rank=0,
              frame_interval=None, save_all_scores=False):
    """SlowFast given-box over the selected traj. -> raw doc with per-window class scores.

    frame_interval: None = the config's value (2, the 2.13 s window).
        N stretches the SAME 32-frame clip over N*32 frames (e.g. 4 -> 4.27 s) for slow gait;
        the model still sees 32 frames. Callers writing N != config MUST use separate dirs.
    save_all_scores: also persist the FULL AVA score vector per window (`scores_all`) plus the
        label map into the raw doc (needed by trans_ava.py). Prediction docs are unaffected.
    """
    import tempfile
    import time
    import mmcv
    import numpy as np
    import torch
    from mmengine.structures import InstanceData
    from mmaction.structures import ActionDataSample
    from mmaction.utils import frame_extract
    from common import GpuTimer, map_ava_label, probe_video, video_id_from_path
    from ava_model import build_ava_model, load_label_map, traj_box_at

    device = device or C.DEVICE
    vid = video_id_from_path(video_path)
    tids, margin, sscore, validation, spliced = subject_trajs(vid, traj_rank)
    boxes, span, n_det, prov = traj_boxes(vid, tids)
    tsorted = sorted(boxes)

    meta = probe_video(video_path)
    fps = meta["fps"]
    tmp = tempfile.TemporaryDirectory()
    frame_paths, original = frame_extract(video_path, out_dir=tmp.name)
    num_frame = len(frame_paths)
    h, w, _ = original[0].shape
    new_w, new_h = mmcv.rescale_size((w, h), (short_side, np.inf))
    frames = [mmcv.imresize(im, (new_w, new_h)) for im in original]
    w_ratio, h_ratio = new_w / w, new_h / h

    model, clip_len, fi_cfg, img_norm = build_ava_model(device)
    frame_interval = frame_interval or fi_cfg          # None -> the config value
    window = clip_len * frame_interval
    label_map = load_label_map(C.AVA_LABEL_MAP)
    idx = {}
    for k, v in label_map.items():
        m = map_ava_label(v)
        if m in TARGET and AVA_NAME[m] == v.strip().lower():
            idx[m] = k
    assert set(idx) == set(TARGET), f"missing AVA class ids: {idx}"

    timestamps = np.arange(window // 2, num_frame + 1 - window // 2, stride)   # 1-based centers
    wins, n_absent = [], 0
    with GpuTimer(device) as gt:
        t0 = time.perf_counter()
        for timestamp in timestamps:
            kf = int(timestamp) - 1                                  # 0-based keyframe
            b = traj_box_at(boxes, tsorted, kf)
            if b is None:                                            # traj absent -> no prediction
                n_absent += 1
                continue
            proposal = torch.tensor([[b[0] * w_ratio, b[1] * h_ratio,
                                      b[2] * w_ratio, b[3] * h_ratio]],
                                    dtype=torch.float32, device=device)
            start_frame = int(timestamp) - (clip_len // 2 - 1) * frame_interval
            frame_inds = list(start_frame + np.arange(0, window, frame_interval) - 1)
            frame_inds = [min(max(ii, 0), num_frame - 1) for ii in frame_inds]
            imgs = [frames[ii].astype(np.float32) for ii in frame_inds]
            _ = [mmcv.imnormalize_(im, **img_norm) for im in imgs]
            inp = torch.from_numpy(np.stack(imgs).transpose((3, 0, 1, 2))[np.newaxis]).to(device)
            ds = ActionDataSample()
            ds.proposals = InstanceData(bboxes=proposal)
            ds.set_metainfo(dict(img_shape=(new_h, new_w)))
            with torch.no_grad():
                result = model(inp, [ds], mode="predict")
            sc = result[0].pred_instances.scores
            w_rec = dict(keyframe=kf,
                         start_f=int(kf - window // 2), end_f=int(kf + window // 2),
                         clip_first_f=int(frame_inds[0]), clip_last_f=int(frame_inds[-1]),
                         scores={c: round(float(sc[0, idx[c]].item()), 5) for c in TARGET})
            if save_all_scores:                  # the full vector, raw doc only
                w_rec["scores_all"] = {str(k): round(float(sc[0, k].item()), 5)
                                       for k in label_map}
            wins.append(w_rec)
        ava_sec = round(time.perf_counter() - t0, 2)
    tmp.cleanup()

    doc = dict(
        video=os.path.splitext(os.path.basename(video_path))[0], video_id=vid, model="path_a_ava_slowfast (given-box RoIAlign)",
        label_space="AVA-80", target_classes=TARGET,
        ava_class_ids=idx, note_turn="turn DESCOPED; AVA-80 `60: turn` is 'turn a screwdriver'",
        identity=dict(source=os.path.relpath(SUBJECT_ID_DIR, C.PIPELINE_DIR),
                      selected_trajs=tids, selected_traj=tids[0], n_fragments=len(tids),
                      spliced=spliced, traj_rank=traj_rank, is_control=(traj_rank != 0),
                      subject_score=sscore, margin=margin, span=span, n_det=n_det,
                      ceiling_traj=validation["ceiling_traj"], matches_ceiling=validation["correct"]),
        substrate=os.path.relpath(SILVER_DIR, C.PIPELINE_DIR),
        clip_params=dict(clip_len=clip_len, frame_interval=frame_interval, window_frames=window,
                         window_seconds=round(window / fps, 3), stride_frames=stride,
                         stride_seconds=round(stride / fps, 3), short_side=short_side,
                         action_thr=ACTION_THR,
                         span_convention=f"nominal [kf-{window // 2}, kf+{window // 2}], edges=direct",
                         sampling=f"SampleAVAFrames — clip actually spans "
                                  f"[kf-{(clip_len - 1) * frame_interval}, kf] (see docstring)"),
        video_meta=meta,
        runtime=dict(ava_sec=ava_sec, vram_peak_alloc_mb=gt.vram_peak_alloc_mb,
                     n_windows=len(wins), n_windows_traj_absent=n_absent),
        windows=wins)
    if save_all_scores:                          # stamp the label map, raw doc only
        doc["ava_label_map"] = {str(k): v for k, v in label_map.items()}
        doc["all_scores"] = True
    return doc


# ---------------------------------------------------------------------------
# aggregation -> the scorer's `windows` contract (stdlib only)
# ---------------------------------------------------------------------------
def to_predictions(raw, aggregation):
    """Raw per-window scores -> a prediction doc in score_actions.py's `windows` schema.

    majority: hard vote per window (argmax if > action_thr else abstain) -> the scorer's plurality
              over covering windows. Abstaining windows are simply not emitted, so frames covered by
              no surviving window come out UNPREDICTED and count as errors.
    soft    : emit the raw class scores -> the scorer sums them over covering windows and argmaxes.
    """
    thr = raw["clip_params"]["action_thr"]
    out = []
    n_abstain = 0
    for w in raw["windows"]:
        if aggregation == "soft":
            out.append(dict(start_f=w["start_f"], end_f=w["end_f"], scores=dict(w["scores"])))
            continue
        cls = max(TARGET, key=lambda c: w["scores"][c])
        if w["scores"][cls] <= thr:
            n_abstain += 1
            continue
        out.append(dict(start_f=w["start_f"], end_f=w["end_f"], cls=cls))
    return dict(video=out_key(raw), traj=raw["identity"]["selected_traj"],
                source=f"route1_slowfast/{raw['substrate']} agg={aggregation}",
                fps=round(raw["video_meta"]["fps"]), aggregation=aggregation,
                n_windows=len(raw["windows"]), n_windows_abstained=n_abstain,
                windows=out)


def out_key(raw):
    """The output key for a raw doc: the stem (default) or the video_id."""
    return raw["video_id"] if NAME_BY == "video_id" else raw["video"]


def write_predictions(raw):
    paths = []
    for agg in AGGREGATIONS:
        d = os.path.join(PRED_DIR, agg)
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, f"{out_key(raw)}.json")
        with open(p, "w") as fh:
            json.dump(to_predictions(raw, agg), fh, indent=1)
        paths.append(p)
    return paths


# ---------------------------------------------------------------------------
def main():
    global RAW_DIR, PRED_DIR, SILVER_DIR, SUBJECT_ID_DIR, NAME_BY
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", help="mp4 path (required unless --from-raw)")
    ap.add_argument("--from-raw", action="store_true",
                    help="skip the GPU; re-derive prediction files from cached raw JSONs")
    ap.add_argument("--stride", type=int, default=STRIDE)
    ap.add_argument("--short-side", type=int, default=SHORT_SIDE)
    ap.add_argument("--frame-interval", type=int, default=None,
                    help="stretch the 32-frame clip over 32*N frames (default: the config's 2 = "
                         "2.13 s window). Passing the flag suffixes the output dirs with _fi{N}.")
    ap.add_argument("--save-all-scores", action="store_true",
                    help="persist the full AVA score vector per window (`scores_all` + "
                         "`ava_label_map`) into the RAW doc only (needed by trans_ava.py).")
    ap.add_argument("--traj-rank", type=int, default=0,
                    help="0 = the selected patient traj (product). 1 = runner-up, a CONTROL only.")
    ap.add_argument("--tag", default="", help="suffix for the output dirs (e.g. runnerup)")
    ap.add_argument("--silver-dir", default=None, help=f"substrate (default {SILVER_DIR})")
    ap.add_argument("--subject-id-dir", default=None,
                    help=f"subject-ID dir, ref-mode level (default {SUBJECT_ID_DIR})")
    ap.add_argument("--raw-dir", default=None, help=f"raw per-window scores (default {RAW_DIR})")
    ap.add_argument("--pred-dir", default=None,
                    help=f"prediction root; <dir>/{{majority,soft}}/ (default {PRED_DIR})")
    ap.add_argument("--name-by", choices=["stem", "video_id"], default=NAME_BY,
                    help="output key: `stem` (default) or `video_id`.")
    args = ap.parse_args()

    SILVER_DIR = args.silver_dir or SILVER_DIR
    SUBJECT_ID_DIR = args.subject_id_dir or SUBJECT_ID_DIR
    RAW_DIR = args.raw_dir or RAW_DIR
    PRED_DIR = args.pred_dir or PRED_DIR
    NAME_BY = args.name_by
    if args.tag:                                  # --tag still suffixes whatever dirs are in force
        RAW_DIR, PRED_DIR = f"{RAW_DIR}_{args.tag}", f"{PRED_DIR}_{args.tag}"
    if args.frame_interval:                       # never write a non-default window over
        RAW_DIR = f"{RAW_DIR}_fi{args.frame_interval}"     # the default dirs, even at N=2
        PRED_DIR = f"{PRED_DIR}_fi{args.frame_interval}"

    os.makedirs(RAW_DIR, exist_ok=True)
    if args.from_raw:
        for f in sorted(os.listdir(RAW_DIR)):
            if not f.endswith(".json"):
                continue
            raw = json.load(open(os.path.join(RAW_DIR, f)))
            print(f"{out_key(raw):22} traj {raw['identity']['selected_traj']:>2} "
                  f"windows {len(raw['windows'])} -> {', '.join(write_predictions(raw))}")
        return

    assert args.video, "provide --video"
    videos = [args.video]
    print(f"route 1 | SlowFast given-box on the subject traj | stride={args.stride} "
          f"short_side={args.short_side} action_thr={ACTION_THR} classes={TARGET}")
    if (args.silver_dir or args.subject_id_dir or args.raw_dir or args.pred_dir
            or NAME_BY != "stem"):
        print(f"  DIR OVERRIDE | substrate {SILVER_DIR} | identity {SUBJECT_ID_DIR}"
              f"\n               | raw {RAW_DIR} | pred {PRED_DIR} | key-by {NAME_BY}")
    for v in videos:
        raw = run_video(v, args.stride, args.short_side, traj_rank=args.traj_rank,
                        frame_interval=args.frame_interval,
                        save_all_scores=args.save_all_scores)
        p = os.path.join(RAW_DIR, f"{out_key(raw)}.json")
        with open(p, "w") as fh:
            json.dump(raw, fh, indent=1)
        ident, rt = raw["identity"], raw["runtime"]
        top = Counter(max(TARGET, key=lambda c: w["scores"][c]) for w in raw["windows"])
        mc = ident["matches_ceiling"]
        print(f"  {out_key(raw):22} trajs {','.join(ident['selected_trajs']):>5} "
              f"(ceiling {ident['ceiling_traj']}, "
              f"{'n/a' if mc is None else ('HIT' if mc else 'MISS')})  "
              f"windows {rt['n_windows']} (absent {rt['n_windows_traj_absent']})  "
              f"ava {rt['ava_sec']}s vram {rt['vram_peak_alloc_mb']}MB  argmax {dict(top)}")
        write_predictions(raw)
    print(f"\nraw -> {RAW_DIR}\npredictions -> {PRED_DIR}/{{{','.join(AGGREGATIONS)}}}/")


if __name__ == "__main__":
    main()
