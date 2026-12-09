"""Transition event parsing, chronological labelling and GT<->prediction matching.

Three event classes are recognised by fuzzy keyword match: ``sit2stand``, ``stand2sit``
and ``turn``.

GROUND TRUTH (data CSV)
    Phases are stored as ``<name>_start`` / ``<name>_stop`` frame columns whose names carry
    an inconsistent index/prefix (``sit2stand01``, ``sit2standTUG``, ``Fsit2stand02``,
    ``turnSpot``, ``turn01TUG`` ...).  A column belongs to a class when the class keyword is
    a case-insensitive substring of the ``_start`` stem.  The CSV header order is
    chronological and identical for every subject, so the ordinal of a phase within its
    class is taken from the header, NOT from the subject's own frame numbers.  That keeps
    ``sit2stand#2`` meaning the same physical event even when a subject is missing a phase.
    Expected mapping (asserted at import of the header, see ``EXPECTED_GT_ORDINALS``)::

        sit2stand#1 sit2stand01   #2 sit2standTUG   #3 Fsit2stand02
        stand2sit#1 stand2sit01   #2 stand2sit02    #3 stand2sitTUG
        turn#1      turnSpot      #2 turn01TUG      #3 turn02TUG

    Missing phases are encoded ``0,0`` or blank and are dropped.  ``stop`` is clipped to the
    pose length; intervals starting beyond the pose range are counted and dropped.

PREDICTIONS (trans_rule / trans_ntu JSON)
    ``windows`` = ``{start_f, end_f, cls}``.  trans_ntu emits overlapping sliding windows,
    which are first merged into maximal same-class overlapping segments.  Ordinals are then
    assigned chronologically per class (there is no canonical header to lean on).  Windows
    shorter than 5 frames are dropped.  Turn is never predicted (GT only).

Every event list returned by this module is sorted by ``start_f``.
"""
import csv
import json
import os

KEYWORDS = ("sit2stand", "stand2sit", "turn")
MIN_FRAMES = 5

# What the canonical CSV header order must yield (asserted by ``check_gt_ordinals``).
EXPECTED_GT_ORDINALS = {
    "sit2stand#1": "sit2stand01", "sit2stand#2": "sit2standTUG", "sit2stand#3": "Fsit2stand02",
    "stand2sit#1": "stand2sit01", "stand2sit#2": "stand2sit02", "stand2sit#3": "stand2sitTUG",
    "turn#1": "turnSpot", "turn#2": "turn01TUG", "turn#3": "turn02TUG",
}


def classify(stem):
    """Class of a GT phase name, or None. Longest keyword wins if several match."""
    low = stem.lower()
    hits = [k for k in KEYWORDS if k in low]
    if not hits:
        return None
    return max(hits, key=len)


def gt_phase_order(header):
    """Header order -> [(phase_name, cls, ordinal)] for every ``*_start`` column of a class.

    A phase is kept only when its partner ``<stem>_stop`` column also exists.
    """
    cols = set(header)
    out, counts = [], {}
    for col in header:
        if not col.endswith("_start"):
            continue
        stem = col[: -len("_start")]
        cls = classify(stem)
        if cls is None or (stem + "_stop") not in cols:
            continue
        counts[cls] = counts.get(cls, 0) + 1
        out.append((stem, cls, counts[cls]))
    return out


def check_gt_ordinals(header, verbose=True):
    """Print the ordinal table the header yields and assert it matches the expected one."""
    order = gt_phase_order(header)
    got = {f"{cls}#{k}": name for name, cls, k in order}
    if verbose:
        print("GT ordinal mapping (from CSV header order):")
        for cls in KEYWORDS:
            row = [f"#{k}={n}" for n, c, k in order if c == cls]
            print(f"  {cls:10s} " + "  ".join(row))
    assert got == EXPECTED_GT_ORDINALS, (
        f"GT ordinal mapping from header does not match expectation.\n"
        f"  got      {got}\n  expected {EXPECTED_GT_ORDINALS}")
    return order


def read_gt_csv(path, key_fields):
    """Return (rows_by_key, header). ``key_fields`` is a tuple of column names."""
    with open(path, encoding="utf-8-sig") as fh:
        rd = csv.DictReader(fh)
        header = list(rd.fieldnames)
        rows = {tuple(r[f] for f in key_fields): r for r in rd}
    if len(key_fields) == 1:
        rows = {k[0]: v for k, v in rows.items()}
    return rows, header


def parse_gt_events(row, header, T):
    """Parse one CSV row into chronologically sorted GT events.

    Returns ``(events, diag)``.  ``diag["dropped"]`` lists ``(phase, reason, start, stop)``
    for annotated phases that could not be used (``out_of_range`` = start beyond the pose
    recording, ``too_short`` = fewer than 5 usable frames after clipping ``stop`` to T).
    ``diag["chronology_violations"]`` lists pairs of header-consecutive phases whose start
    frames decrease -- reported, never raised.
    """
    order = gt_phase_order(header)
    events, dropped, seq = [], [], []
    for name, cls, k in order:
        try:
            a = float(row[name + "_start"])
            b = float(row[name + "_stop"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (a > 0 and b > a):          # 0/0, blank or inverted -> phase not annotated
            continue
        seq.append((name, int(a)))
        if a >= T:                          # entirely past the end of the pose recording
            dropped.append((name, "out_of_range", int(a), int(b)))
            continue
        a, b = int(a), min(int(b), T)
        if b - a < MIN_FRAMES:
            dropped.append((name, "too_short", a, b))
            continue
        events.append({"label": f"{cls}#{k}", "cls": cls, "ordinal": k,
                       "gt_name": name, "start_f": a, "end_f": b})

    violations = [(seq[i - 1][0], seq[i - 1][1], seq[i][0], seq[i][1])
                  for i in range(1, len(seq)) if seq[i][1] < seq[i - 1][1]]
    events.sort(key=lambda e: e["start_f"])
    return events, {"dropped": dropped, "chronology_violations": violations}


def merge_windows(segs):
    """Merge overlapping/touching same-class windows into maximal segments (trans_ntu)."""
    out = []
    for s in sorted(segs, key=lambda s: (s["cls"], s["start_f"])):
        if out and out[-1]["cls"] == s["cls"] and s["start_f"] <= out[-1]["end_f"]:
            out[-1]["end_f"] = max(out[-1]["end_f"], s["end_f"])
        else:
            out.append(dict(s))
    return sorted(out, key=lambda s: s["start_f"])


def parse_pred_events(json_path, T, needs_merge):
    """Parse a trans_rule / trans_ntu JSON into chronologically labelled events.

    Returns ``(events, video)``; ``video`` is the JSON's own ``video`` field (falls back to
    the file stem).  Ordinals are chronological per class.
    """
    with open(json_path) as fh:
        doc = json.load(fh)
    video = doc.get("video") or os.path.basename(json_path)[: -len(".json")]
    segs = doc.get("windows", [])
    if needs_merge:
        segs = merge_windows(segs)

    events, counters = [], {}
    for s in sorted(segs, key=lambda s: int(s["start_f"])):
        cls = s["cls"]
        counters[cls] = counters.get(cls, 0) + 1
        a, b = int(s["start_f"]), min(int(s["end_f"]), T)
        if a < 0 or b - a < MIN_FRAMES:
            continue
        events.append({"label": f"{cls}#{counters[cls]}", "cls": cls,
                       "ordinal": counters[cls], "start_f": a, "end_f": b})
    events.sort(key=lambda e: e["start_f"])
    return events, video


def _iou(a1, a2, b1, b2):
    inter = max(0, min(a2, b2) - max(a1, b1))
    union = (a2 - a1) + (b2 - b1) - inter
    return inter / union if union > 0 else 0.0


def match_to_gt(pred_events, gt_events):
    """Attach ``matched_gt`` / ``iou`` to each pred event: same-class max-IoU GT (IoU>0)."""
    for e in pred_events:
        best, best_iou = None, 0.0
        for g in gt_events:
            if g["cls"] != e["cls"]:
                continue
            v = _iou(e["start_f"], e["end_f"], g["start_f"], g["end_f"])
            if v > best_iou:
                best, best_iou = g, v
        e["matched_gt"] = best["gt_name"] if best else None
        e["iou"] = round(best_iou, 4)
    return pred_events
