"""Stage 4+5 of the silver-traj substrate: appearance-primary offline stitching (GTA-link)
+ gap policy -> per-person SILVER trajectories.

Connector = gta-link (sjc042/gta-link, MIT): hierarchical clustering that iteratively merges
tracklet pairs by AVERAGED COSINE DISTANCE of their OSNet-AIN embeddings (stage 3). This is the
appearance cue that survives temporal gaps (charter decision #3). Two on-charter guards are used:
  * CO-OCCURRENCE guard (logical filter): gta-link's get_distance
    already returns max distance (1.0) for temporally-overlapping tracklets -> two boxes in the
    same frame are never merged (different people). Verified in the source.
  * KINEMATIC gate NEUTRALIZED (charter red line: motion stitching is parked): gta-link's
    spatial constraint (exit/enter box distance) is disabled by passing max_x/y_range = inf, so
    merging is APPEARANCE-ONLY. No motion model anywhere.
Splitter (conservative, optional): DBSCAN on a tracklet's embeddings to separate a tracklet that
accidentally holds two identities. Identity-purity is activity-agnostic, so it is on-charter;
kept conservative (gta defaults: len_thres 100, eps 0.7, min_samples 10) so a genuine long track
is not over-split.

Gap policy: within a silver trajectory, linear-interpolate SHORT gaps
(<= --max-interp frames, default 15 ~0.5s); mark LONG gaps ABSENT (never fabricate a box).

Output contract -> results/silver/<vid>.json:
  { "video", "meta":{merges:{raw_id:silver_id}, extractor, connector/splitter params, ...},
    "silver": { silver_id: {"boxes":{frame:[x1,y1,x2,y2]}, "status":{frame:"DET|INTERP"},
                            "absent_gaps":[[s,e]], "span":[f0,f1], "n_det","n_interp"} } }
Route-1 ready (feed boxes to SlowFast RoIAlign), route-2 ready (spatial-match query outputs),
VLM-target-selection ready. A MOT-txt mirror results/silver/<vid>.txt is written for read-outs.

RUN UNDER `silvertraj`.  python stitch_gta.py --video V.mp4 --track-dir D --reid-dir R --out-dir O
"""
import argparse
import json
import os
import pickle
import sys
import warnings
from collections import defaultdict, Counter

import numpy as np

import config as C
from common import video_id_from_path

warnings.filterwarnings("ignore")
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "third_party", "gta_link"))
from Tracklet import Tracklet                                    # noqa: E402
from refine_tracklets import (split_tracklets, get_distance_matrix,  # noqa: E402
                              merge_tracklets)

INF = float("inf")


def build_tracklets(emb):
    """{raw_id -> Tracklet} from stage-3 embeddings (feats as a LIST of 1-D arrays)."""
    tid2track = {}
    for tid, d in emb.items():
        feats = [np.asarray(f, dtype=np.float32) for f in d["feats"]]
        tid2track[int(tid)] = Tracklet(int(tid), list(map(int, d["times"])),
                                       list(map(float, d["scores"])),
                                       [list(map(float, b)) for b in d["bboxes_xywh"]],
                                       feats=feats)
    return tid2track


def silver_lookup(final_tracklets):
    """(frame, round(x,1), round(y,1)) -> silver_id, from merged tracklets' xywh top-left."""
    sids = {tid: i + 1 for i, tid in enumerate(sorted(final_tracklets.keys()))}
    lut = {}
    for tid, trk in final_tracklets.items():
        sid = sids[tid]
        for f, b in zip(trk.times, trk.bboxes):
            lut[(int(f), round(float(b[0]), 1), round(float(b[1]), 1))] = sid
    return lut, sids


def assign_silver(rows, lut):
    """Map every FULL tracker row -> silver_id.
    Clean rows resolve via the lookup; other rows of the same raw_id inherit the nearest
    clean frame's silver. Returns per-row silver list + merges {raw_id: majority silver}."""
    # per raw_id: sorted (frame, silver) for its rows found in the lut
    raw_clean = defaultdict(list)
    for r in rows:
        fid, tid, x1, y1 = int(r[0]), int(r[1]), float(r[2]), float(r[3])
        sid = lut.get((fid, round(x1, 1), round(y1, 1)))
        if sid is not None:
            raw_clean[tid].append((fid, sid))
    for tid in raw_clean:
        raw_clean[tid].sort()

    def nearest_silver(tid, fid):
        cand = raw_clean.get(tid)
        if not cand:
            return None
        # nearest by frame
        best = min(cand, key=lambda fs: abs(fs[0] - fid))
        return best[1]

    row_sid = []
    for r in rows:
        fid, tid, x1, y1 = int(r[0]), int(r[1]), float(r[2]), float(r[3])
        sid = lut.get((fid, round(x1, 1), round(y1, 1)))
        if sid is None:
            sid = nearest_silver(tid, fid)
        row_sid.append(sid)
    merges = {tid: Counter(s for _, s in fs).most_common(1)[0][0]
              for tid, fs in raw_clean.items()}
    return row_sid, merges


def gap_fill(frame2box, max_interp):
    """Linear-interp short gaps (<=max_interp), mark long gaps ABSENT. Never fabricate long."""
    frames = sorted(frame2box)
    boxes, status, absent = {}, {}, []
    for f in frames:
        boxes[f] = frame2box[f]
        status[f] = "DET"
    for a, b in zip(frames[:-1], frames[1:]):
        gap = b - a
        if gap <= 1:
            continue
        if gap - 1 <= max_interp:
            ba, bb = frame2box[a], frame2box[b]
            for k in range(1, gap):
                t = k / gap
                boxes[a + k] = [ba[i] + t * (bb[i] - ba[i]) for i in range(4)]
                status[a + k] = "INTERP"
        else:
            absent.append([a + 1, b - 1])
    return boxes, status, absent


def process(video_path, track_dir, reid_dir, args):
    vid = video_id_from_path(video_path)
    emb = pickle.load(open(os.path.join(reid_dir, f"{vid}.pkl"), "rb"))
    rows = np.load(os.path.join(track_dir, f"{vid}.tracks.npz"))["tracks"]  # full rows

    tid2track = build_tracklets(emb)
    n_before = len(tid2track)
    raw_ids = set(tid2track.keys())
    max_raw = max(raw_ids) if raw_ids else 0

    n_after_split = n_before
    n_split_events = 0        # # original tracklets the splitter actually BROKE
    n_split_products = 0      # # new sub-tracklets the splitter created
    if args.split:
        tid2track = split_tracklets(tid2track, eps=args.eps, max_k=args.max_k,
                                    min_samples=args.min_samples, len_thres=args.min_len)
        n_after_split = len(tid2track)
        # split_tracklets removes a broken original id and adds new ids (> max_raw) per cluster
        n_split_events = len(raw_ids - set(tid2track.keys()))
        n_split_products = len([t for t in tid2track if t > max_raw])

    Dist = get_distance_matrix(tid2track)
    merged = merge_tracklets(tid2track, {}, Dist, seq_name=vid,
                             max_x_range=INF, max_y_range=INF,   # kinematic gate OFF (charter)
                             merge_dist_thres=args.merge_dist)
    n_silver = len(merged)

    lut, sids = silver_lookup(merged)
    row_sid, merges = assign_silver(rows, lut)

    # group full boxes (xyxy) by silver, dedup per frame (keep higher conf)
    sid2frame = defaultdict(dict)          # sid -> {frame: (box_xyxy, conf)}
    for r, sid in zip(rows, row_sid):
        if sid is None:
            continue
        fid = int(r[0])
        box = [float(r[2]), float(r[3]), float(r[4]), float(r[5])]
        conf = float(r[6])
        cur = sid2frame[sid].get(fid)
        if cur is None or conf > cur[1]:
            sid2frame[sid][fid] = (box, conf)

    silver = {}
    for sid, fb in sid2frame.items():
        frame2box = {f: v[0] for f, v in fb.items()}
        boxes, status, absent = gap_fill(frame2box, args.max_interp)
        fr = sorted(boxes)
        silver[str(sid)] = {
            "span": [fr[0], fr[-1]],
            "n_det": sum(1 for s in status.values() if s == "DET"),
            "n_interp": sum(1 for s in status.values() if s == "INTERP"),
            "absent_gaps": absent,
            "boxes": {str(f): [round(c, 2) for c in boxes[f]] for f in fr},
            "status": {str(f): status[f] for f in fr},
        }

    doc = {
        "video": vid, "video_file": os.path.basename(video_path),
        "meta": {
            "detector": ("(unified in base tracker)" if "sam" in args._base_tracker.lower()
                         else "faster_rcnn_r50_fpn_2x_coco (reused)"),
            "base_tracker": args._base_tracker,
            "extractor": args._extractor_tag,
            "connector": "gta-link (appearance cosine, co-occurrence guard, kinematic gate OFF)",
            "splitter": (f"DBSCAN eps={args.eps} min_samples={args.min_samples} "
                         f"len_thres={args.min_len}") if args.split else "disabled",
            "splitter_params": ({"eps": args.eps, "min_samples": args.min_samples,
                                 "len_thres": args.min_len} if args.split else None),
            "n_split_events": n_split_events, "n_split_products": n_split_products,
            "merge_dist_thres": args.merge_dist, "max_interp_frames": args.max_interp,
            "n_raw_ids": n_before, "n_after_split": n_after_split, "n_silver": n_silver,
            "merges": {str(k): int(v) for k, v in merges.items()},
        },
        "silver": silver,
    }
    return doc


def write_outputs(doc, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    vid = doc["video"]
    with open(os.path.join(out_dir, f"{vid}.json"), "w") as fh:
        json.dump(doc, fh)
    # MOT-txt mirror (silver ids), xywh top-left, 1-indexed
    lines = []
    for sid, s in doc["silver"].items():
        for f, box in s["boxes"].items():
            x1, y1, x2, y2 = box
            lines.append(f"{int(f)+1},{sid},{x1:.2f},{y1:.2f},{x2-x1:.2f},{y2-y1:.2f},1,-1,-1,-1")
    lines.sort(key=lambda ln: (int(ln.split(',')[0]), int(ln.split(',')[1])))
    with open(os.path.join(out_dir, f"{vid}.txt"), "w") as fh:
        fh.write("\n".join(lines) + ("\n" if lines else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, help="mp4 path")
    ap.add_argument("--track-dir", default=os.path.join(C.RESULTS_DIR, "track_botsort"))
    ap.add_argument("--reid-dir", default=os.path.join(C.RESULTS_DIR, "reid"))
    ap.add_argument("--out-dir", default=os.path.join(C.RESULTS_DIR, "silver"))
    ap.add_argument("--merge-dist", dest="merge_dist", type=float, default=0.4,
                    help="Connector cosine merge threshold (main knob; judged by eye, NOT walk-F1)")
    ap.add_argument("--max-interp", type=int, default=15, help="max gap (frames) to interpolate")
    # Splitter (conservative gta defaults)
    ap.add_argument("--split", dest="split", action="store_true", default=True)
    ap.add_argument("--no-split", dest="split", action="store_false")
    ap.add_argument("--eps", type=float, default=0.7)
    ap.add_argument("--min-samples", dest="min_samples", type=int, default=10)
    ap.add_argument("--min-len", dest="min_len", type=int, default=100)
    ap.add_argument("--max-k", dest="max_k", type=int, default=3)
    ap.add_argument("--extractor-tag", dest="_extractor_tag", default="osnet_ain_x1_0",
                    help="records the re-ID model in meta (osnet_ain_x1_0 | clip_market1501)")
    ap.add_argument("--base-tracker", dest="_base_tracker",
                    default="boxmot BoT-SORT + OSNet re-ID",
                    help="records the base tracker in meta (for the viz caption)")
    args = ap.parse_args()

    videos = [args.video]
    print(f"GTA stitch  |  merge_dist={args.merge_dist} split={args.split} "
          f"(eps={args.eps},min_samples={args.min_samples},len_thres={args.min_len}) "
          f"kinematic_gate=OFF  |  {len(videos)} videos")
    print(f"{'video':30} {'raw':>4} {'split':>5} {'silver':>6} {'split_events':>12}")
    for v in videos:
        doc = process(v, args.track_dir, args.reid_dir, args)
        write_outputs(doc, args.out_dir)
        m = doc["meta"]
        print(f"{doc['video']:30} {m['n_raw_ids']:>4} {m['n_after_split']:>5} {m['n_silver']:>6} "
              f"{m['n_split_events']:>12}")


if __name__ == "__main__":
    main()
