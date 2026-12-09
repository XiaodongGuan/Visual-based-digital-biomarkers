"""Reload transitions_biomarkers.json and check the Job-4 contract. Exit 1 on any failure.

Checks: every subject carries a non-empty ``video``; every source's event list is sorted by
``start_f``; every signal array has exactly ``end_f - start_f`` samples and all 23 signal
names are present; frame bounds are inside the recording.  Also prints the event counts per
source and label.
"""
import json
import os
import sys
from collections import defaultdict

import biomarkers as bm

JSON_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "transitions_biomarkers.json")


def main():
    with open(JSON_PATH) as fh:
        doc = json.load(fh)
    subs = doc["subjects"]
    expected = set(bm.SIGNALS)
    errs = []
    counts = defaultdict(lambda: defaultdict(int))
    n_events = 0

    for key, s in subs.items():
        if not s.get("video"):
            errs.append(f"{key}: missing video")
        for fld in ("cohort", "session", "subject", "pose_file", "n_frames",
                    "world_up", "world_up_source", "results"):
            if fld not in s:
                errs.append(f"{key}: missing field {fld}")
        T = s.get("n_frames", 0)
        for src, blk in s["results"].items():
            last = -1
            for e in blk["events"]:
                n_events += 1
                counts[src][e["label"]] += 1
                a, b = e["start_f"], e["end_f"]
                if a < last:
                    errs.append(f"{key}/{src}/{e['label']}: start_f {a} < previous {last}")
                last = a
                if not (0 <= a < b <= T):
                    errs.append(f"{key}/{src}/{e['label']}: bad frame range {a}..{b} (T={T})")
                names = set(e["signals"])
                if names != expected:
                    errs.append(f"{key}/{src}/{e['label']}: signal names differ "
                                f"(missing {sorted(expected - names)}, "
                                f"extra {sorted(names - expected)})")
                for nm, arr in e["signals"].items():
                    if len(arr) != b - a:
                        errs.append(f"{key}/{src}/{e['label']}/{nm}: len {len(arr)} "
                                    f"!= end_f-start_f {b - a}")
                anc = e.get("anchors", {}).get("pelvis_v_up_peak")
                if anc is None or not (0 <= anc < b - a):
                    errs.append(f"{key}/{src}/{e['label']}: anchor {anc} outside 0..{b-a-1}")

    print(f"subjects: {len(subs)}  events: {n_events}")
    for src in sorted(counts):
        for lab in sorted(counts[src], key=lambda g: (g.split("#")[0], int(g.split("#")[1]))):
            print(f"  {src:4s} {lab:14s} n={counts[src][lab]}")

    if errs:
        print(f"\nFAILED: {len(errs)} problem(s)")
        for e in errs[:50]:
            print("   ", e)
        if len(errs) > 50:
            print(f"    ... and {len(errs) - 50} more")
        return 1
    print("\nOK: all checks passed")
    return 0


if __name__ == "__main__":
    if "--json" in sys.argv:                       # e.g. --json transitions_biomarkers_chd_imu.json
        JSON_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), sys.argv[sys.argv.index("--json") + 1])
    print("checking", os.path.basename(JSON_PATH))
    sys.exit(main())
