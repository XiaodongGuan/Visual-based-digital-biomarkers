"""Collect the per-stage outputs of ONE video into a single temporal-segmentation table.

Reads (all optional except route1; a missing source is skipped and reported):
  route1   <out>/route1_preds/majority/<vid>.json   walk / stand / sit   (densified per frame,
                                                    then collapsed into runs; UNPREDICTED dropped)
  trans_rule, trans_ntu, trans_ava                  sit2stand / stand2sit windows
  turn_geom                                         turn windows

Windows of the same class from the same source that overlap or touch are merged into one
segment (trans_ntu and trans_ava emit overlapping sliding windows). No other smoothing is applied.

Output: <out>/segments/<vid>.json and <vid>.csv with columns
  source, label, start_f, end_f, start_s, end_s

Stdlib only.
  python export_segments.py --vid <video_id> --out <run output root>
"""
import argparse
import csv
import json
import os
from collections import Counter

SOURCE_CLASSES = ["walk", "stand", "sit"]          # route1 tie-break order
UNPRED = "UNPREDICTED"
EVENT_SOURCES = [("trans_rule", "trans_rule"), ("trans_ntu", "trans_ntu"),
                 ("trans_ava", "trans_ava"), ("turn_geom", "turn_geom")]


def densify(windows):
    """Majority windows -> per-frame labels (plurality of covering windows, fixed tie order)."""
    n = 1 + max(int(w["end_f"]) for w in windows) if windows else 0
    acc = {}
    for w in windows:
        scores = w.get("scores") or {w["cls"]: 1.0}
        for f in range(max(0, int(w["start_f"])), min(n - 1, int(w["end_f"])) + 1):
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


def runs(labels):
    out, start = [], 0
    for f in range(1, len(labels) + 1):
        if f == len(labels) or labels[f] != labels[start]:
            if labels[start] != UNPRED:
                out.append((labels[start], start, f - 1))
            start = f
    return out


def merge_windows(windows):
    """Same-class windows that overlap or touch -> one segment each."""
    out = []
    for cls in sorted({w["cls"] for w in windows}):
        ws = sorted((max(0, int(w["start_f"])), int(w["end_f"])) for w in windows if w["cls"] == cls)
        cur = None
        for s, e in ws:
            if cur and s <= cur[1] + 1:
                cur[1] = max(cur[1], e)
            else:
                if cur:
                    out.append((cls, cur[0], cur[1]))
                cur = [s, e]
        if cur:
            out.append((cls, cur[0], cur[1]))
    return sorted(out, key=lambda r: (r[1], r[0]))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vid", required=True, help="video id (= mp4 stem)")
    ap.add_argument("--out", required=True, help="run output root used by run_measurement.sh")
    args = ap.parse_args()

    rows, fps, missing = [], None, []
    p = os.path.join(args.out, "route1_preds", "majority", f"{args.vid}.json")
    pred = json.load(open(p))
    fps = float(pred.get("fps") or 30)
    for lab, s, e in runs(densify(pred["windows"])):
        rows.append(("route1", lab, s, e))
    for src, d in EVENT_SOURCES:
        p = os.path.join(args.out, d, f"{args.vid}.json")
        if not (os.path.exists(p) and os.path.getsize(p) > 0):
            missing.append(src)
            continue
        doc = json.load(open(p))
        fps = float(doc.get("fps") or fps)
        for lab, s, e in merge_windows(doc.get("windows", [])):
            rows.append((src, lab, s, e))

    segs = [dict(source=src, label=lab, start_f=s, end_f=e,
                 start_s=round(s / fps, 3), end_s=round((e + 1) / fps, 3))
            for src, lab, s, e in rows]
    od = os.path.join(args.out, "segments")
    os.makedirs(od, exist_ok=True)
    with open(os.path.join(od, f"{args.vid}.json"), "w") as fh:
        json.dump(dict(video_id=args.vid, fps=fps, sources_missing=missing, segments=segs),
                  fh, indent=1)
    with open(os.path.join(od, f"{args.vid}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["source", "label", "start_f", "end_f",
                                           "start_s", "end_s"])
        w.writeheader()
        w.writerows(segs)
    print(f"{args.vid}: {len(segs)} segments "
          f"{dict(Counter((r['source'], r['label']) for r in segs))}"
          f"{'  (missing: ' + ', '.join(missing) + ')' if missing else ''} -> {od}")


if __name__ == "__main__":
    main()
