"""Stage `turn_geom` — `turn` from box geometry, pose-OPTIONAL.

ONE stage, two regimes (D1a/D1b):

  D1a (this file, no pose)  moving turns — the `tug` subgroup (`turn01TUG` direction reversal,
      `turn02TUG` turn+decelerate). A turn is a sustained heading change while moving. The
      centroid of the SUBJECT's silver boxes is the only signal; no model runs.
  D1b (--pose-dir)  stationary turns — the `turnSpot` regime, where the centroid barely moves
      and heading from displacement is undefined. Uses shoulder orientation from stage `pose`.
      Without pose, stationary turns are STRUCTURALLY UNDETECTABLE and this stage claims
      nothing about them.

PRE-DECLARED PARAMETERS (fixed a priori). The first three are from a GT speed/duration probe on the
development annotations, made BEFORE any accuracy was compared; the measurement-window constants below them
are declared here, in this file, before this predictor has ever been scored. None of them may be
re-tuned by looking at a scoreboard.

  TURN_THR_DEG   = 90.0    geometric definition of a turn (heading change > 90 deg)
  MOVING_FLOOR   = 0.0011  box-heights/frame = GT walk median speed 0.0045 / 4; separates
                           `turnSpot` p90 0.0005 from `turn01TUG` p10 0.0016
  normalisation:           ALL speeds in box-heights/frame — raw px/frame is camera-distance
                           dependent and will not transfer between rooms
  W_SPEED        = 7       frames each side for the local speed estimate (+-0.23 s at 30 fps;
                           narrower than the shortest GT tug turn, 0.43 s, so a real turn is
                           not blurred away)
  DISP_MIN_BH    = 0.10    net displacement (in box-heights) a heading estimate must rest on.
                           Noise floor for direction: below it, atan2 measures jitter.
  L_MIN, L_MAX   = 10, 90  the ADAPTIVE heading window (a fixed +-30 f window left many
                           TUG turn bouts unmeasured). Each side of a
                           candidate frame uses the SMALLEST lookback/lookahead in [L_MIN, L_MAX]
                           whose net displacement reaches DISP_MIN_BH. L_MAX is floor-consistent,
                           not independent: 90 f x MOVING_FLOOR ~= 0.10 box-heights, i.e. a side
                           that cannot accumulate DISP_MIN_BH within L_MAX is below the moving
                           floor by construction — "heading defined" IS the moving test.

RULE: frame f is a `turn` frame  <=>  heading is defined on BOTH sides of f (each side moving,
per the adaptive window)  AND  the angle between the two headings exceeds TURN_THR_DEG.
Contiguous turn frames merge into one bout; bouts are emitted as hard-label windows in
score_actions.py's `windows` contract. Frames not covered by a bout are simply NOT claimed —
UNPREDICTED at the scorer, never a negative prediction.

Stdlib only; env silvertraj by registration, but any python >= 3.8 works.

  python turn_geom.py --video <mp4 path> --silver-dir ... --subject-id-dir ... \
                      --out-dir ... --name-by video_id
"""
import argparse
import json
import math
import os

import config as C

SILVER_DIR = os.path.join(C.RESULTS_DIR, "silver")
SUBJECT_ID_DIR = os.path.join(C.RESULTS_DIR, "subject_id", "disjoint")
OUT_DIR = os.path.join(C.RESULTS_DIR, "turn_geom")
NAME_BY = "stem"

PREDICTOR = "turn_geom"
MODE_NO_POSE = "D1a_centroid_heading(no_pose)"

# --- pre-declared (fixed a priori) — see the docstring. DO NOT re-tune against a scoreboard. ---
TURN_THR_DEG = 90.0
MOVING_FLOOR = 0.0011          # box-heights/frame (GT speed probe)
W_SPEED = 7                    # frames each side, local speed estimate
DISP_MIN_BH = 0.10             # box-heights of net displacement under a heading estimate
L_MIN, L_MAX = 10, 90          # adaptive heading window bounds, frames

# --- D1b (pose mode) pre-declared parameters, declared here BEFORE any D1b scoring (fixed a priori). ------
# Orientation from the signed L/R shoulder x-offset; head-keypoint confidences disambiguate
# front/back (HRNet's L/R assignment is least reliable facing away). A frame is
# classed F(rontal)/B(ack)/S(ide-on); a stationary >90-degree turn MUST traverse side-on, so a
# turnSpot bout = an F..S..B or B..S..F traversal completed within the GT turnSpot duration band.
MODE_POSE = "D1b_shoulder_orientation(pose)"
KPT_LS, KPT_RS = 5, 6          # COCO-17 left/right shoulder
KPT_HEAD = (0, 1, 2, 3, 4)     # nose, eyes, ears — the front/back disambiguator
FACE_THR = 0.5                 # mean head-kpt confidence above = facing camera-ish (HRNet midpoint)
SIDE_BAND = 0.35               # |shoulder offset| / p95 separation below = side-on (cos 70 deg)
O_SMOOTH = 15                  # median-filter width on the offset signal, frames (0.5 s)
TURN_MAX_FRAMES = 210          # traversal must complete within 7 s = the GT turnSpot upper bound
STATIONARY = "speed < MOVING_FLOOR over +-W_SPEED — the same floor as D1a, opposite side"


def video_id_from_path(path):
    """Same as common.video_id_from_path (`common` imports cv2; this stage is stdlib-only)."""
    return os.path.splitext(os.path.basename(path))[0]


def subject_boxes(vid):
    """Union of the subject traj set's boxes (same splice rule as route1_slowfast.traj_boxes).
    -> ({frame -> xyxy}, tids)"""
    d = json.load(open(os.path.join(SUBJECT_ID_DIR, f"{vid}.json")))
    tids = d.get("selected_trajs") or ([d["selected_traj"]] if d.get("selected_traj") else [])
    if not tids:
        raise RuntimeError(f"{vid}: subject_id selected no traj — cannot run turn_geom")
    sdoc = json.load(open(os.path.join(SILVER_DIR, f"{vid}.json")))
    silver, meta = sdoc["silver"], sdoc.get("meta") or {}
    boxes = {}
    for tid in tids:
        for f, b in silver[tid]["boxes"].items():
            f = int(f)
            assert f not in boxes, f"traj set overlaps in time at frame {f} — not a valid splice"
            boxes[f] = [float(c) for c in b]
    return boxes, tids, meta


def _centroid(b):
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def _height(b):
    return max(b[3] - b[1], 1e-6)


def _median(xs):
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def _disp(boxes, f0, f1):
    """Net displacement f0 -> f1 in box-heights (normalised by the median height over the span).
    None if either endpoint has no box."""
    if f0 not in boxes or f1 not in boxes:
        return None
    c0, c1 = _centroid(boxes[f0]), _centroid(boxes[f1])
    hs = [_height(boxes[f]) for f in range(f0, f1 + 1) if f in boxes]
    h = _median(hs)
    dx, dy = c1[0] - c0[0], c1[1] - c0[1]
    return math.hypot(dx, dy) / h, math.atan2(dy, dx)


def _adaptive_heading(boxes, f, direction):
    """Heading on one side of frame f, over the smallest window in [L_MIN, L_MAX] whose net
    displacement reaches DISP_MIN_BH. direction=-1 looks back, +1 looks ahead.
    -> (heading_rad, window_frames) or (None, None): that side is below the moving floor."""
    for L in range(L_MIN, L_MAX + 1):
        pair = (f - L, f) if direction < 0 else (f, f + L)
        d = _disp(boxes, *pair)
        if d is None:
            continue
        mag, ang = d
        if mag >= DISP_MIN_BH:
            return ang, L
    return None, None


def local_speed(boxes, f):
    """Speed at f in box-heights/frame over +-W_SPEED, or None off the traj."""
    d = _disp(boxes, f - W_SPEED, f + W_SPEED)
    return None if d is None else d[0] / (2 * W_SPEED)


def detect(boxes):
    """-> (turn bout list, diagnostics). A bout is a maximal run of turn frames."""
    frames = sorted(boxes)
    turn = {}
    n_defined = 0
    for f in frames:
        pre, l_pre = _adaptive_heading(boxes, f, -1)
        post, l_post = _adaptive_heading(boxes, f, +1)
        if pre is None or post is None:
            continue
        n_defined += 1
        dh = abs(math.degrees(math.atan2(math.sin(post - pre), math.cos(post - pre))))
        if dh > TURN_THR_DEG:
            turn[f] = dict(dh=dh, l_pre=l_pre, l_post=l_post)
    bouts, run = [], []
    for f in frames:
        if f in turn:
            run.append(f)
        elif run:
            bouts.append(run)
            run = []
    if run:
        bouts.append(run)
    out = []
    for run in bouts:
        speeds = [s for s in (local_speed(boxes, f) for f in run) if s is not None]
        out.append(dict(start_f=run[0], end_f=run[-1], n_frames=len(run),
                        peak_heading_change_deg=round(max(turn[f]["dh"] for f in run), 1),
                        mean_speed_bh=round(sum(speeds) / len(speeds), 5) if speeds else None))
    diag = dict(n_traj_frames=len(frames), n_heading_defined=n_defined,
                n_turn_frames=len(turn), n_bouts=len(out))
    return out, diag


# ---------------------------------------------------------------------------
# D1b — stationary turns from shoulder orientation (pose mode)
# ---------------------------------------------------------------------------
def _median_filter(xs, w):
    half = w // 2
    out = []
    for i in range(len(xs)):
        seg = [x for x in xs[max(0, i - half):i + half + 1] if x is not None]
        out.append(_median(seg) if seg else None)
    return out


def pose_states(pose_frames, boxes):
    """Per-frame orientation state on STATIONARY frames: 'F' facing / 'B' back / 'S' side-on.
    None where pose is absent, the subject is moving (D1a's regime), or shoulders are low-conf."""
    frames = sorted(boxes)
    offs = []
    for f in frames:
        p = pose_frames.get(str(f))
        if p is None:
            offs.append(None)
            continue
        ls, rs = p["kpts"][KPT_LS], p["kpts"][KPT_RS]
        offs.append(ls[0] - rs[0] if min(ls[2], rs[2]) >= 0.3 else None)
    sep95 = sorted(abs(o) for o in offs if o is not None)
    if not sep95:
        return {}, None
    sep95 = sep95[int(0.95 * (len(sep95) - 1))] or 1e-6
    offs = _median_filter(offs, O_SMOOTH)
    states = {}
    for f, o in zip(frames, offs):
        if o is None:
            continue
        sp = local_speed(boxes, f)
        if sp is None or sp >= MOVING_FLOOR:
            continue                                   # moving -> D1a's regime, not ours
        if abs(o) / sep95 < SIDE_BAND:
            states[f] = "S"
        else:
            p = pose_frames.get(str(f))
            face = sum(p["kpts"][k][2] for k in KPT_HEAD) / len(KPT_HEAD)
            states[f] = "F" if face >= FACE_THR else "B"
    return states, sep95


def detect_stationary(pose_frames, boxes):
    """F..S..B / B..S..F traversals within TURN_MAX_FRAMES -> turnSpot-regime bouts."""
    sf = sorted(states := pose_states(pose_frames, boxes)[0])
    bouts, i = [], 0
    while i < len(sf):
        f0, s0 = sf[i], states[sf[i]]
        if s0 == "S":
            i += 1
            continue
        j, seen_side = i + 1, False
        while j < len(sf) and sf[j] - f0 <= TURN_MAX_FRAMES:
            s = states[sf[j]]
            if s == "S":
                seen_side = True
            elif s != s0:                              # opposite pole reached
                if seen_side:
                    bouts.append(dict(start_f=f0, end_f=sf[j], n_frames=sf[j] - f0 + 1,
                                      path=f"{s0}->S->{states[sf[j]]}"))
                    i = j                              # continue scanning after this bout
                break
            j += 1
        i += 1
    # merge overlapping traversals into maximal bouts
    merged = []
    for b in sorted(bouts, key=lambda b: b["start_f"]):
        if merged and b["start_f"] <= merged[-1]["end_f"]:
            merged[-1]["end_f"] = max(merged[-1]["end_f"], b["end_f"])
            merged[-1]["n_frames"] = merged[-1]["end_f"] - merged[-1]["start_f"] + 1
            merged[-1]["path"] += "+" + b["path"]
        else:
            merged.append(dict(b))
    return merged


def run_video(video_path, pose_dir=None):
    vid = video_id_from_path(video_path)
    key = vid if NAME_BY == "video_id" else os.path.splitext(os.path.basename(video_path))[0]
    boxes, tids, meta = subject_boxes(vid)
    bouts, diag = detect(boxes)
    mode = MODE_NO_POSE
    if pose_dir:
        pp = os.path.join(pose_dir, f"{key}.json")
        if not os.path.exists(pp):
            raise FileNotFoundError(f"--pose-dir given but no pose doc at {pp} — refusing to "
                                    f"silently fall back to the no-pose mode")
        pose_frames = json.load(open(pp))["frames"]
        st_bouts = detect_stationary(pose_frames, boxes)
        for b in st_bouts:
            b["peak_heading_change_deg"] = None        # not displacement-derived
            b["mean_speed_bh"] = None
            b["detector"] = "D1b"
        for b in bouts:
            b["detector"] = "D1a"
        bouts = sorted(bouts + st_bouts, key=lambda b: b["start_f"])
        diag["n_stationary_bouts"] = len(st_bouts)
        diag["n_bouts"] = len(bouts)
        mode = f"{MODE_NO_POSE}+{MODE_POSE}"
    doc = dict(
        video=key, video_id=vid,
        predictor=PREDICTOR, mode=mode,
        label_space="action_gt CLASSES `turn` (v2 scoreboard)",
        source=f"{PREDICTOR}/{os.path.relpath(SILVER_DIR, C.PIPELINE_DIR)}",
        identity=dict(source=os.path.relpath(SUBJECT_ID_DIR, C.PIPELINE_DIR),
                      selected_trajs=tids),
        fps=round((meta.get("fps") or 30.0)),
        params=dict(turn_thr_deg=TURN_THR_DEG, moving_floor_bh_per_f=MOVING_FLOOR,
                    w_speed=W_SPEED, disp_min_bh=DISP_MIN_BH, l_min=L_MIN, l_max=L_MAX,
                    normalisation="box-heights (median subject box height over the window)",
                    d1b=dict(face_thr=FACE_THR, side_band=SIDE_BAND, o_smooth=O_SMOOTH,
                             turn_max_frames=TURN_MAX_FRAMES, stationary=STATIONARY)
                    if pose_dir else None,
                    declared="turn_geom.py docstring, before any scoring"),
        no_claim=(("speed gates which detector applies: moving => D1a, stationary => D1b — a "
                   "physical switch, not a blend. turnSpot and tug are separate scoreboard rows, "
                   "never averaged.") if pose_dir else
                  ("stationary turns (the turnSpot regime) are structurally undetectable without "
                   "pose; frames outside the emitted windows are UNPREDICTED, never `not-turn`. "
                   "D1b (--pose-dir) upgrades this in place when pose exists.")),
        n_windows=len(bouts),
        windows=[dict(start_f=b["start_f"], end_f=b["end_f"], cls="turn") for b in bouts],
        diagnostics=dict(**diag, bouts=bouts))
    return doc, key


def main():
    global SILVER_DIR, SUBJECT_ID_DIR, OUT_DIR, NAME_BY
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, help="mp4 path (frames are NOT decoded — boxes only)")
    ap.add_argument("--silver-dir", default=None, help=f"substrate (default {SILVER_DIR})")
    ap.add_argument("--subject-id-dir", default=None,
                    help=f"subject-ID dir, ref-mode level (default {SUBJECT_ID_DIR})")
    ap.add_argument("--out-dir", default=None, help=f"output dir (default {OUT_DIR})")
    ap.add_argument("--pose-dir", default=None,
                    help="stage `pose` output dir — enables D1b (shoulder-orientation turnSpot "
                         "detector) alongside D1a, speed-gated. Missing pose doc = hard error.")
    ap.add_argument("--name-by", choices=["stem", "video_id"], default=NAME_BY,
                    help="output key: `stem` (default) or `video_id`")
    args = ap.parse_args()
    SILVER_DIR = args.silver_dir or SILVER_DIR
    SUBJECT_ID_DIR = args.subject_id_dir or SUBJECT_ID_DIR
    OUT_DIR = args.out_dir or OUT_DIR
    NAME_BY = args.name_by

    doc, key = run_video(args.video, pose_dir=args.pose_dir)
    os.makedirs(OUT_DIR, exist_ok=True)
    p = os.path.join(OUT_DIR, f"{key}.json")
    with open(p, "w") as fh:
        json.dump(doc, fh, indent=1)
    d = doc["diagnostics"]
    extra = f"  stationary(D1b) {d['n_stationary_bouts']}" if "n_stationary_bouts" in d else ""
    print(f"{key:34} mode={doc['mode']}  traj frames {d['n_traj_frames']}  "
          f"heading defined {d['n_heading_defined']}  turn frames {d['n_turn_frames']}  "
          f"bouts {d['n_bouts']}{extra} -> {p}")


if __name__ == "__main__":
    main()
