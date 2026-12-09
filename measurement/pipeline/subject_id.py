"""Stage (e) SUBJECT IDENTIFICATION: which person trajectory is the patient?

The stitched trajectories (stage c) say how many people there are and where each one is. They do
NOT say which one is the patient. This module answers that:

    for each traj:  sample K DET-backed frames -> crop -> CLIP-ReID embed
                    compare against the SUBJECT's reference crops
                    subject_score(traj) = robust aggregate of the cosine agreement
    argmax subject_score -> the subject's traj

It is **few-shot reference matching**: the reference currently comes from a small set of reference
boxes of the patient (`--ref-box-dir`, see `ref_boxes.py`); `identity_source` is stamped in every
output. The swap point is the `ReferenceSource` interface: a new backend (e.g. an intake photo)
returns reference *crops* and the scoring code below never changes.

TWO REFERENCE MODES:
  --ref-mode disjoint  references drawn from time points far from every query sample
                       (>= DISJOINT_GAP_FRAMES). Genuine appearance re-ID; USE THIS ONE downstream.
  --ref-mode matched   references at the SAME time points as the query samples. Near-tautological
                       (reference crop ~ query crop); an UPPER BOUND only.

CROP HYGIENE: only frames whose trajectory `status` is "DET" are embedded (never a coasted /
interpolated box), degenerate boxes are dropped, and crops whose shorter side is below MIN_CROP_PX
are dropped and COUNTED.

MIXING DETECTOR: the per-sample cosines within one traj should agree if the traj is one person. Their
IQR is the dispersion; a high IQR means the sample points disagree about who they are => likely two
people in one traj. Emits `dispersion`, `mixing_flag` and the dissenting sample frames.

All constants are fixed a priori (not tuned).

Output : <out-dir>/<ref_mode>/<video_id>.json

RUN UNDER `silvertraj` (boxmot CLIP-ReID + cv2).
  python subject_id.py --video <mp4> --ref-mode disjoint --silver-dir <stitch out> \
      --ref-box-dir <dir with <stem>_patient_bbox_dat.pkl> --out-dir <out>
"""
import argparse
import json
import os
from collections import defaultdict

import cv2
import numpy as np

import config as C
from common import video_id_from_path
from extract_reid import ClipBackend                     # reuse — do NOT write a 2nd CLIP-ReID loader
from ref_boxes import load_ref_track, REF_BOX_DIR

# --- constants, FIXED A PRIORI. Changing one = a documented decision, not a sweep. ---
K_SAMPLES = 8            # query samples per traj
N_REF = 5                # reference crops per traj (matched) / per video (disjoint)
MIN_CROP_PX = 72         # crop floor on the SHORTER side
MIN_SAMPLES = 3          # fewer valid samples than this -> INSUFFICIENT, cannot win
DISJOINT_GAP_FRAMES = 150  # 5 s @30 fps: min temporal distance ref <-> query in disjoint mode
MATCHED_TOL_FRAMES = 15  # matched mode: nearest GT-present frame within +-0.5 s of the query frame
MIXING_IQR_THR = 0.10    # per-sample cosine IQR at/above which a traj is flagged as possibly mixed
SEED = 0                 # sampling is deterministic-by-construction; recorded for reproducibility

# --- MULTI-FRAGMENT SELECTION (the user's requirement is "which traj(S)", plural) --------------
# The subject may be split across several trajs if the substrate fragments them (a fragmented
# patient would silently lose coverage under a single argmax). Selection is therefore a SET:
#   (a) subject_score >= winner_score - SELECT_DELTA, and
#   (b) mutually NON-CO-OCCURRING in time (two people can be in one frame; one person cannot be in
#       two places), the same hard guard the stitcher uses.
# SELECT_DELTA is RELATIVE to the winner, not an absolute cosine, because the absolute level moves
# with ref-mode — a fixed bar would mean different things in the two modes.
# The value is anchored to within-person variation (pose/scale/viewpoint across protocol phases),
# not to selection accuracy: a true fragment of the same person can plausibly sit ~0.15 below the
# winner's median. Below that the evidence looks more like a different person. Guard (b) is what actually prevents a co-occurring impostor being admitted, so
# this bar does not have to be tight. NOT swept: no value was tried against selection accuracy.
SELECT_DELTA = 0.15

AGGREGATE = "median_of_per_sample_max_over_refs"
SUBJECT_ROLE = "patient"                                 # role suffix of the reference-box file
# Trajectory substrate = stage (c) output. `--silver-dir` sets it; the chosen dir is stamped
# into every output under `params.substrate`.
SILVER_DIR = os.path.join(C.RESULTS_DIR, "silver")
# Optional ORACLE ceiling file (validation only); absent -> validation fields are null.
CEILING_PATH = os.path.join(C.RESULTS_DIR, "silver_gt_scores.json")
CEILING_CONFIG = "silver"


# ---------------------------------------------------------------------------
# geometry / sampling helpers
# ---------------------------------------------------------------------------
def short_side(box):
    return min(box[2] - box[0], box[3] - box[1])


def clamp_box(box, W, H):
    """-> integer xyxy inside the frame, or None if degenerate after clamping."""
    x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
    x2, y2 = min(W, int(round(box[2]))), min(H, int(round(box[3])))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return [x1, y1, x2, y2]


def evenly_spaced(seq, k):
    """k evenly-spaced elements of an ordered sequence (deterministic; dedup keeps order)."""
    if not seq:
        return []
    if len(seq) <= k:
        return list(seq)
    idx = np.unique(np.round(np.linspace(0, len(seq) - 1, k)).astype(int))
    return [seq[i] for i in idx]


def quantile_picks(seq, k):
    """k elements at the (i+0.5)/k quantiles — spread across the clip but never at the extreme
    ends, so a reference does not black out a traj that only exists in the tail."""
    if not seq:
        return []
    if len(seq) <= k:
        return list(seq)
    idx = np.unique([int(round((i + 0.5) / k * (len(seq) - 1))) for i in range(k)])
    return [seq[i] for i in idx]


# ---------------------------------------------------------------------------
# ReferenceSource — THE swap point for de-oracling
# ---------------------------------------------------------------------------
class ReferenceSource:
    """Where the subject's reference crops come from.

    A backend returns reference *descriptors*, each either
        {"key": str, "frame": int, "box": [x1,y1,x2,y2]}   -> cropped from THIS video, or
        {"key": str, "image": np.ndarray}                   -> an external image (intake photo)
    so an out-of-video photo backend is a new class here and nothing else changes.

    `identity_source` is stamped verbatim into every output file. Be honest in it.
    """
    identity_source = "abstract"

    def blackout_frames(self):
        """Frames that query sampling must AVOID (disjoint mode). Empty for a photo backend."""
        return set()

    def references(self, query_frames, n_ref):
        raise NotImplementedError


class GtBboxReference(ReferenceSource):
    """First backend: the subject's crops come from reference identity boxes (`ref_boxes.py`).

    THIS IS AN ORACLE FOR IDENTITY. It de-oracles the *selection* step only — the pipeline no longer
    needs per-frame GT boxes to know which traj to run actions on, but it still needs a reference of
    the patient. Never stamp a result produced with this backend as "de-oracled".
    """
    identity_source = "gt_reference_crops"

    def __init__(self, gt_track, ref_mode, min_crop_px=MIN_CROP_PX, n_ref=N_REF):
        self.gt = gt_track
        self.ref_mode = ref_mode
        self.min_crop_px = min_crop_px
        # pool = GT-present frames whose box clears the crop floor
        self.pool = sorted(f for f, b in gt_track.items() if short_side(b) >= min_crop_px)
        self.n_lost_to_floor = len(gt_track) - len(self.pool)
        # disjoint mode fixes ONE reference set per video, up front, before any query sampling
        self.global_refs = quantile_picks(self.pool, n_ref) if ref_mode == "disjoint" else []

    def blackout_frames(self):
        if self.ref_mode != "disjoint":
            return set()
        out = set()
        for f in self.global_refs:
            out.update(range(f - DISJOINT_GAP_FRAMES, f + DISJOINT_GAP_FRAMES + 1))
        return out

    def _nearest_pool_frame(self, f, tol):
        best, bd = None, tol + 1
        for p in self.pool:                      # pools are ~2k frames, 5 lookups per traj: fine
            d = abs(p - f)
            if d < bd:
                best, bd = p, d
        return best if bd <= tol else None

    def references(self, query_frames, n_ref):
        if self.ref_mode == "disjoint":
            frames = self.global_refs
        else:                                    # matched: GT boxes AT the query time points
            frames = []
            for q in evenly_spaced(sorted(query_frames), n_ref):
                p = self._nearest_pool_frame(q, MATCHED_TOL_FRAMES)
                if p is not None and p not in frames:
                    frames.append(p)
        return [{"key": f"gt:{f}", "frame": f, "box": self.gt[f]} for f in sorted(frames)]


# ---------------------------------------------------------------------------
# traj sampling
# ---------------------------------------------------------------------------
def sample_traj(traj, blackout, k=K_SAMPLES, min_crop_px=MIN_CROP_PX):
    """K evenly-spaced DET-backed, above-floor, non-blacked-out frames.

    Deliberately filters FIRST and samples SECOND: sampling blindly then dropping sub-floor crops throws away evidence for exactly the
    trajs that need it most.
    """
    boxes, status = traj["boxes"], traj["status"]
    det = [int(f) for f, s in status.items() if s == "DET"]
    above, lost_floor, degenerate = [], 0, 0
    for f in det:
        b = boxes[str(f)]
        if (b[2] - b[0]) <= 1 or (b[3] - b[1]) <= 1:
            degenerate += 1
        elif short_side(b) < min_crop_px:
            lost_floor += 1
        else:
            above.append(f)
    above.sort()
    usable = [f for f in above if f not in blackout]
    return dict(frames=evenly_spaced(usable, k), n_det=len(det), n_above_floor=len(above),
                n_lost_to_floor=lost_floor, n_degenerate=degenerate,
                n_lost_to_blackout=len(above) - len(usable))


# ---------------------------------------------------------------------------
# embedding: ONE sequential pass over the video, every crop known up front
# ---------------------------------------------------------------------------
def embed_jobs(video_path, jobs, backend):
    """jobs: {frame:int -> [(key, box), ...]} -> {key: L2-normalized (D,) float32}."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    last = max(jobs) if jobs else -1
    feats, fid = {}, -1
    while fid < last:
        ok, img = cap.read()
        if not ok:
            break
        fid += 1
        todo = jobs.get(fid)
        if not todo:
            continue
        keys, xyxys = [], []
        for key, box in todo:
            cb = clamp_box(box, W, H)
            if cb is None:                        # never embed a degenerate crop
                continue
            keys.append(key)
            xyxys.append(cb)
        if not keys:
            continue
        emb = backend.embed(img, xyxys)
        for key, e in zip(keys, emb):
            n = np.linalg.norm(e) or 1.0
            feats[key] = (e / n).astype(np.float32)
    cap.release()
    return feats


# ---------------------------------------------------------------------------
# scoring + mixing detection
# ---------------------------------------------------------------------------
def aggregate_scores(query_feats, ref_feats):
    """-> (subject_score, per_sample[(frame, cosine)]).

    Per-sample score = MAX cosine over the reference crops (the subject looks different across
    phases; one matching reference is evidence, and demanding agreement with all of them would
    punish pose/viewpoint change rather than identity).
    Traj score = MEDIAN over samples (robust aggregate, fixed a priori: one bad crop
    must not sink a traj, and one lucky crop must not carry a 45-frame traj).
    """
    R = np.stack(ref_feats) if ref_feats else None
    per_sample = []
    for frame, q in query_feats:
        per_sample.append((frame, float((R @ q).max()) if R is not None else 0.0))
    if not per_sample:
        return 0.0, []
    return float(np.median([s for _, s in per_sample])), per_sample


def mixing_stats(per_sample):
    """Dispersion of the per-sample agreement inside one traj = the mixing signal."""
    s = np.array([v for _, v in per_sample], dtype=float)
    if s.size < 2:
        return dict(dispersion=0.0, std=0.0, iqr=0.0, spread=0.0, largest_gap=0.0,
                    mixing_flag=False, dissent_frames=[])
    q1, q3 = float(np.percentile(s, 25)), float(np.percentile(s, 75))
    iqr = q3 - q1
    srt = np.sort(s)
    gaps = np.diff(srt)
    largest_gap = float(gaps.max()) if gaps.size else 0.0
    # dissenters = the samples in the low tail; they are where a future split should cut
    dissent = [dict(frame=f, cosine=round(v, 4)) for f, v in per_sample if v < q1]
    return dict(dispersion=round(iqr, 4), std=round(float(s.std()), 4), iqr=round(iqr, 4),
                spread=round(float(srt[-1] - srt[0]), 4), largest_gap=round(largest_gap, 4),
                mixing_flag=bool(iqr >= MIXING_IQR_THR),
                dissent_frames=sorted(dissent, key=lambda d: d["frame"]))


# ---------------------------------------------------------------------------
# per-video driver
# ---------------------------------------------------------------------------
def spans_overlap(a, b):
    """Inclusive frame spans [f0,f1]. True if they share any frame (temporal co-occurrence).
    Same guard the stitcher uses: two people can be in one frame; one person cannot be in two."""
    return not (a[1] < b[0] or b[1] < a[0])


def select_set(ranking, spans, delta=SELECT_DELTA):
    """Multi-fragment selection -> (selected tids in rank order, margin, rejected-with-reason).

    Greedy over the OK ranking by descending subject_score: admit a traj if it clears the relative
    similarity bar AND does not co-occur with anything already admitted. Deterministic.
    """
    ok = [r for r in ranking if r["status"] == "OK"]
    if not ok:
        return [], None, []
    bar = ok[0]["subject_score"] - delta
    chosen, rejected = [], []
    for r in ok:
        if r["subject_score"] < bar:
            rejected.append(dict(tid=r["tid"], subject_score=r["subject_score"],
                                 reason=f"below bar {round(bar, 4)} (winner-{delta})"))
            continue
        clash = next((c for c in chosen if spans_overlap(spans[r["tid"]], spans[c])), None)
        if clash is not None:
            rejected.append(dict(tid=r["tid"], subject_score=r["subject_score"],
                                 reason=f"co-occurs in time with selected traj {clash}"))
            continue
        chosen.append(r["tid"])
    # margin = winner vs the best OK traj NOT selected (identical to the old winner-vs-runner-up
    # definition whenever the set is a singleton, so the reported series stays comparable)
    out = next((r["subject_score"] for r in ok if r["tid"] not in chosen), None)
    margin = round(ok[0]["subject_score"] - out, 4) if out is not None else None
    return chosen, margin, rejected


def splice(tids, silver):
    """Union the selected trajs into ONE subject timeline. Spans are non-overlapping by
    construction, so there is no conflict to resolve — but assert it rather than assume it.
    -> (boxes {frame: xyxy}, provenance {frame: tid}, summary)"""
    boxes, prov = {}, {}
    for tid in tids:
        for f, b in silver[tid]["boxes"].items():
            f = int(f)
            assert f not in boxes, f"splice conflict at frame {f}: {prov[f]} vs {tid}"
            boxes[f] = [float(c) for c in b]
            prov[f] = tid
    frames = sorted(boxes)
    runs = []
    for f in frames:                                  # provenance as contiguous runs, not per-frame
        if runs and runs[-1]["tid"] == prov[f] and runs[-1]["end_f"] == f - 1:
            runs[-1]["end_f"] = f
        else:
            runs.append(dict(tid=prov[f], start_f=f, end_f=f))
    return boxes, prov, dict(n_trajs=len(tids), n_frames=len(frames),
                             span=[frames[0], frames[-1]] if frames else None,
                             provenance=runs)


def score_spliced(boxes, gt_track):
    """Validate the SPLICED timeline against the reference patient boxes (ORACLE, validation only)."""
    from ref_boxes import iou
    if not gt_track:
        return None
    ious = [iou(gt_track[f], boxes[f]) for f in gt_track if f in boxes]
    hit = sum(1 for v in ious if v >= 0.5)
    return dict(gt_present=len(gt_track), covered=len(ious),
                recall_at_0_5=round(hit / len(gt_track), 4),
                mIoU=round(sum(ious) / len(ious), 4) if ious else 0.0)


def load_ceiling():
    """Optional ORACLE ceiling: the full-per-frame-GT primary traj per video (validation only)."""
    if not os.path.exists(CEILING_PATH):
        return {}
    return {r["video"]: r["primary"] for r in json.load(open(CEILING_PATH))
            if r["config"] == CEILING_CONFIG and r["person"] == SUBJECT_ROLE}


def run_video(video_path, ref_mode, backend, ceiling, k=K_SAMPLES, n_ref=N_REF,
              min_crop_px=MIN_CROP_PX, ref_box_dir=None):
    vid = video_id_from_path(video_path)
    base = os.path.splitext(os.path.basename(video_path))[0]
    silver = json.load(open(os.path.join(SILVER_DIR, f"{vid}.json")))["silver"]
    ref_track = load_ref_track(base, SUBJECT_ROLE, ref_box_dir)
    ref_src = GtBboxReference(ref_track, ref_mode,
                              min_crop_px=min_crop_px, n_ref=n_ref)
    blackout = ref_src.blackout_frames()

    # 1. sample every traj, 2. resolve its references -> one global job list
    sampling, refs_by_tid, jobs = {}, {}, defaultdict(list)
    for tid, traj in silver.items():
        smp = sample_traj(traj, blackout, k=k, min_crop_px=min_crop_px)
        sampling[tid] = smp
        for f in smp["frames"]:
            jobs[f].append((f"q:{tid}:{f}", traj["boxes"][str(f)]))
        refs = ref_src.references(smp["frames"], n_ref) if smp["frames"] else []
        refs_by_tid[tid] = refs
        for r in refs:
            jobs[r["frame"]].append((r["key"], r["box"]))
    # dedupe identical (key) crop requests across trajs (matched mode reuses reference frames)
    jobs = {f: list({k_: b for k_, b in v}.items()) for f, v in jobs.items()}

    feats = embed_jobs(video_path, jobs, backend)

    # 3. score
    ranking = []
    for tid, smp in sampling.items():
        qf = [(f, feats[f"q:{tid}:{f}"]) for f in smp["frames"] if f"q:{tid}:{f}" in feats]
        rf = [feats[r["key"]] for r in refs_by_tid[tid] if r["key"] in feats]
        score, per_sample = aggregate_scores(qf, rf)
        mix = mixing_stats(per_sample)
        ok = len(qf) >= MIN_SAMPLES and len(rf) >= 1
        ranking.append(dict(
            tid=tid, subject_score=round(score, 4), n_samples_valid=len(qf),
            n_samples_lost_to_floor=smp["n_lost_to_floor"],
            n_samples_lost_to_blackout=smp["n_lost_to_blackout"],
            n_det_frames=smp["n_det"], n_det_above_floor=smp["n_above_floor"],
            n_refs_used=len(rf), span=silver[tid]["span"],
            per_sample=[dict(frame=f, cosine=round(v, 4)) for f, v in per_sample],
            status="OK" if ok else "INSUFFICIENT", **mix))
    ranking.sort(key=lambda r: (r["status"] == "INSUFFICIENT", -r["subject_score"]))

    ok_rows = [r for r in ranking if r["status"] == "OK"]
    spans = {tid: silver[tid]["span"] for tid in silver}
    selected_trajs, margin, rejected = select_set(ranking, spans)
    selected = selected_trajs[0] if selected_trajs else None       # primary (back-compat)
    sp_boxes, _, sp_summary = splice(selected_trajs, silver)
    gt_track = ref_track

    caveats = []
    if not selected_trajs:
        caveats.append("no traj had enough valid evidence — selection is null")
    elif ok_rows[0]["mixing_flag"]:
        caveats.append(f"winner traj {selected} is FLAGGED as possibly identity-mixed "
                       f"(dispersion {ok_rows[0]['dispersion']}) — its action timeline is contaminated")
    if margin is not None and margin < 0.02:
        caveats.append(f"margin {margin} is within noise — the pick is effectively a coin flip")
    if len(selected_trajs) > 1:
        caveats.append(f"subject spliced from {len(selected_trajs)} fragments {selected_trajs} — "
                       f"check the provenance runs before trusting the timeline")

    return dict(
        video=base, video_id=vid, ref_mode=ref_mode,
        identity_source=ref_src.identity_source,
        params=dict(K=k, n_ref=n_ref, min_crop_px=min_crop_px, seed=SEED, aggregate=AGGREGATE,
                    min_samples=MIN_SAMPLES, mixing_iqr_thr=MIXING_IQR_THR,
                    select_delta=SELECT_DELTA,
                    select_rule="score >= winner-SELECT_DELTA AND non-co-occurring with the set",
                    disjoint_gap_frames=DISJOINT_GAP_FRAMES if ref_mode == "disjoint" else None,
                    reid_model="clip_market1501 (boxmot CLIP-ReID ViT-B/16, 1280-d)",
                    substrate=os.path.relpath(SILVER_DIR, C.PIPELINE_DIR)),
        reference_frames=[r["frame"] for r in ref_src.references(
            sorted({f for s in sampling.values() for f in s["frames"]}), n_ref)]
        if ref_mode == "disjoint" else "per-traj (matched to each traj's query frames)",
        ref_pool_lost_to_floor=ref_src.n_lost_to_floor,
        selected_trajs=selected_trajs,          # THE contract: the subject may be >1 fragment
        selected_traj=selected,                 # primary member, kept for back-compat
        spliced=sp_summary, rejected_from_set=rejected,
        margin=margin, caveats=caveats,
        validation=dict(note="ORACLE ceiling — full per-frame GT box assignment, validation only",
                        ceiling_traj=ceiling.get(base),
                        correct=(selected == ceiling.get(base)) if base in ceiling else None,
                        set_contains_ceiling=(ceiling.get(base) in selected_trajs
                                              if base in ceiling else None),
                        set_equals_ceiling_singleton=(selected_trajs == [ceiling.get(base)]
                                                      if base in ceiling else None),
                        spliced_vs_gold=score_spliced(sp_boxes, gt_track)),
        ranking=ranking)


# ---------------------------------------------------------------------------
def main():
    global SILVER_DIR
    import warnings
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, help="mp4 path")
    ap.add_argument("--ref-mode", choices=["matched", "disjoint"], required=True)
    ap.add_argument("--ref-box-dir", default=REF_BOX_DIR,
                    help="dir holding <stem>_patient_bbox_dat.pkl (default $MCT_REF_BOX_DIR)")
    ap.add_argument("--out-dir", default=os.path.join(C.RESULTS_DIR, "subject_id"))
    ap.add_argument("--silver-dir", default=None,
                    help=f"substrate dir (default {os.path.relpath(SILVER_DIR, C.PIPELINE_DIR)}); "
                         f"stamped into every output as params.substrate")
    ap.add_argument("--no-summary", action="store_true",
                    help="skip _summary.json (per-video batch runs would each overwrite it with a "
                         "one-video file)")
    ap.add_argument("--weight", default=C.CLIPREID_WEIGHT)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--k", type=int, default=K_SAMPLES)
    ap.add_argument("--n-ref", type=int, default=N_REF)
    ap.add_argument("--min-crop-px", type=int, default=MIN_CROP_PX)
    args = ap.parse_args()

    if args.silver_dir and args.silver_dir != SILVER_DIR:
        SILVER_DIR = args.silver_dir
        print(f"substrate: {SILVER_DIR}")
    assert args.ref_box_dir, "set --ref-box-dir or $MCT_REF_BOX_DIR"

    videos = [args.video]
    out_dir = os.path.join(args.out_dir, args.ref_mode)
    os.makedirs(out_dir, exist_ok=True)

    backend = ClipBackend(args.weight, args.device)
    ceiling = load_ceiling()
    print(f"subject-id | ref_mode={args.ref_mode} K={args.k} n_ref={args.n_ref} "
          f"floor={args.min_crop_px}px agg={AGGREGATE}")
    print(f"identity_source=gt_reference_crops  (NOT de-oracled: the reference is still GT)")

    summary = []
    for v in videos:
        res = run_video(v, args.ref_mode, backend, ceiling, k=args.k, n_ref=args.n_ref,
                        min_crop_px=args.min_crop_px, ref_box_dir=args.ref_box_dir)
        with open(os.path.join(out_dir, f"{res['video_id']}.json"), "w") as fh:
            json.dump(res, fh, indent=1)
        sv = res["validation"]["spliced_vs_gold"] or {}
        corr = res["validation"]["correct"]
        print(f"\n[{res['video']}]  selected={res['selected_trajs']}  margin={res['margin']}  "
              f"ceiling={res['validation']['ceiling_traj']}  "
              f"{'n/a' if corr is None else ('HIT' if corr else 'MISS')}"
              f"  | spliced {res['spliced']['n_trajs']} traj / {res['spliced']['n_frames']} f"
              f"  vs ref: recall@.5 {sv.get('recall_at_0_5')} mIoU {sv.get('mIoU')}")
        print(f"  {'tid':>4} {'score':>7} {'disp':>6} {'mix':>4} {'nQ':>3} {'floorLost':>9} "
              f"{'blackLost':>9} {'nRef':>4} {'status':>12}  span")
        for r in res["ranking"]:
            print(f"  {r['tid']:>4} {r['subject_score']:>7.4f} {r['dispersion']:>6.3f} "
                  f"{'YES' if r['mixing_flag'] else '-':>4} {r['n_samples_valid']:>3} "
                  f"{r['n_samples_lost_to_floor']:>9} {r['n_samples_lost_to_blackout']:>9} "
                  f"{r['n_refs_used']:>4} {r['status']:>12}  {r['span']}")
        for c in res["caveats"]:
            print(f"  ! {c}")
        summary.append(dict(video=res["video"], selected=res["selected_trajs"],
                            n_fragments=res["spliced"]["n_trajs"],
                            ceiling=res["validation"]["ceiling_traj"],
                            correct=res["validation"]["correct"],
                            set_equals_ceiling_singleton=res["validation"][
                                "set_equals_ceiling_singleton"],
                            spliced_vs_gold=res["validation"]["spliced_vs_gold"],
                            margin=res["margin"],
                            winner_mixing_flag=res["ranking"][0]["mixing_flag"]
                            if res["ranking"] else None))

    scored = [s for s in summary if s["correct"] is not None]
    hits = sum(1 for s in scored if s["correct"])
    margins = [s["margin"] for s in summary if s["margin"] is not None]
    print(f"\n=== {args.ref_mode}: selection accuracy {hits}/{len(scored)} (vs optional ceiling) ===")
    if margins:
        print(f"    margin  min={min(margins):.4f}  median={np.median(margins):.4f}  "
              f"max={max(margins):.4f}")
    if not args.no_summary:
        with open(os.path.join(out_dir, "_summary.json"), "w") as fh:
            json.dump(dict(ref_mode=args.ref_mode, identity_source="gt_reference_crops",
                           accuracy=f"{hits}/{len(scored)}", per_video=summary), fh, indent=1)


if __name__ == "__main__":
    main()
