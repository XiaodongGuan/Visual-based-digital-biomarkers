#!/usr/bin/env python
"""Collect the gold-box ceiling on window T next to the achieved (tracked-box) numbers (2026-09-21).

Reads tug_only_scores/gtbox/scores/healthy/T/action_scores_v1_route1.json (the oracle: SlowFast run with the
per-frame gold patient boxes, scored with the T taxonomy on the same 52 side-view roster videos) and
manuscript_tex/tables/tug_scores.json (achieved). Writes manuscript_tex/tables/gtbox_oracle_T.json:
walk recall (the only reference class inside T), n videos, n reference frames, per-video pairs, and the
same for the whole recording is NOT computed (the manuscript is TUG-only).
"""
import json
import os

P = os.path.expanduser("~/data_root/projects")
GB = os.path.join(P, "packed_clean_localdata", "tug_only_scores", "gtbox")
MT = os.path.join(P, "XG_hotasTUG", "manuscript_tex")
ORACLE = os.path.join(GB, "scores", "healthy", "T", "action_scores_v1_route1.json")
OUT = os.path.join(MT, "tables", "gtbox_oracle_T.json")


def native(doc):
    aggs = [a for a in doc["aggregates"] if a.get("gt_source") == "native_chd"]
    return max(aggs, key=lambda a: a["n_videos"])


o = json.load(open(ORACLE))
oa = native(o)
ach = json.load(open(os.path.join(MT, "tables", "tug_scores.json")))["cohorts"]["healthy"]
v1 = ach["T"]["v1"]
per_video_ach = {r["video"]: r for r in ach["per_video_T"]}
per_video_orc = {r["video"]: r for r in o["per_video"] if r.get("gt_source") == "native_chd"}
pairs = []
for vid, r in sorted(per_video_orc.items()):
    a = per_video_ach.get(vid)
    pairs.append(dict(video=vid, walk_recall_tracked=(a or {}).get("walk_recall"),
                      walk_recall_gold=r["per_class"]["walk"]["recall"], n_eval=r["n_eval_frames"],
                      pct_unpredicted_gold=r.get("pct_unpredicted")))
res = dict(cohort="healthy", window="T", n_videos_oracle=oa["n_videos"], n_eval_frames_oracle=oa["n_eval_frames"],
           walk_recall_gold=oa["per_class"]["walk"]["recall"], walk_precision_gold=oa["per_class"]["walk"]["precision"],
           pct_unpredicted_gold=oa.get("pct_unpredicted"),
           walk_recall_tracked=v1["per_class"]["walk"]["recall"], n_videos_tracked=v1["n_videos"],
           n_eval_frames_tracked=v1["n_eval_frames"], pct_unpredicted_tracked=v1.get("pct_unpredicted"),
           per_video=pairs,
           note="oracle: per-frame gold patient boxes substituted for the tracked trajectory (gtbox_ceiling.py), "
                "SlowFast unchanged, scored on window T with the same 52 side-view roster videos; never a system result")
json.dump(res, open(OUT, "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "per_video"}, indent=1))
