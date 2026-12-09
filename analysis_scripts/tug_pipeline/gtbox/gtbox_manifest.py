#!/usr/bin/env python
"""Derived manifest for the gold-box ceiling re-run on window T (2026-09-21): the side-view (chd) videos of the
final healthy roster (tug_only_scores/final/healthy/manifest.json, 52 videos after the four exclusions) with
the video path pointed at the copy of the corpus on this machine (mct_autoanno/packed/data; the manifest's
original paths are on a mount that no longer exists). Written to tug_only_scores/gtbox/results/corpus/
manifest.json, which is both what gtbox_ceiling.py / route1_slowfast.py read (MCT_RESULTS_DIR) and the
manifest the TUG-window scoring uses. Nothing under corpus_local or packed_clean is written.
"""
import json
import os
import sys

P = os.path.expanduser("~/data_root/projects")
SRC = os.path.join(P, "packed_clean_localdata", "tug_only_scores", "final", "healthy", "manifest.json")
MP4 = os.path.join(P, "mct_autoanno", "packed", "data")
GB = os.path.join(P, "packed_clean_localdata", "tug_only_scores", "gtbox")
OUT = os.path.join(GB, "results", "corpus", "manifest.json")

man = json.load(open(SRC))
keep = []
for v in man["videos"]:
    if "chd" not in v["video_id"]:
        continue
    shoot = os.path.basename(os.path.dirname(v["path"]))
    new = os.path.join(MP4, shoot, os.path.basename(v["path"]))
    assert os.path.exists(new), new
    v = dict(v)
    v["path_original"] = v["path"]
    v["path"] = new
    keep.append(v)
out = dict(man)
out["videos"] = keep
out["derived_from"] = SRC
out["derived_on"] = "2026-09-21"
out["purpose"] = "gold-box ceiling of the SlowFast walking stage, side-view roster videos, scored on window T"
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(out, open(OUT, "w"), indent=1)
print(f"{len(keep)} side-view roster videos -> {OUT}")
