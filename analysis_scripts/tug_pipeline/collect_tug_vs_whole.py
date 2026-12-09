"""Collect the whole-recording (W) and TUG-only (A, B) scoreboards into one JSON for the HTML report.

Reads packed_clean_localdata/tug_only_scores/<cohort>/<window>/action_scores_*.json (written by
score_tug_only.py) and the annotation csvs (per-phase data richness), writes tables/tug_vs_whole.json.
"""
import csv
import json
import os
import statistics as st
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tug_common as tc  # noqa: E402  (GT_CSV_HEALTHY)

XG = "/path/to/project/XG_hotasTUG"
CV = "/path/to/project/packed_clean/project/cv_pipeline"
LOCAL = "/path/to/project/packed_clean_localdata"
R = os.path.join(LOCAL, "tug_only_scores")
OUT = os.path.join(XG, "manuscript_tex", "tables", "tug_vs_whole.json")
FPS = 30
sys.path.insert(0, CV)
import action_gt as ag  # noqa: E402

COHORTS = {
    "healthy": dict(manifest=os.path.join(LOCAL, "corpus_local", "results", "corpus", "manifest.json"),
                    csv=tc.GT_CSV_HEALTHY),
    "stroke": dict(manifest=os.path.join(LOCAL, "patients_run", "remaining_v2_predictions_substrate", "manifest.json"),
                   csv=os.path.join(LOCAL, "patients_run", "annotations_patients_scoring.csv")),
}
TUG_A = ["sit2standTUG", "walkTUG", "turn01TUG", "walk02TUG", "turn02TUG", "stand2sitTUG", "sitting03"]
TUG_B = ["sitting02"] + TUG_A
WINDOWS = ["W", "A", "B"]
PREDS = ["trans_rule", "trans_ntu", "trans_ava", "turn_geom"]
PRED_CLASSES = {"trans_rule": ["sit2stand", "stand2sit"], "trans_ntu": ["sit2stand", "stand2sit"],
                "trans_ava": ["sit2stand"], "turn_geom": ["turn"]}


def native_agg(doc):
    aggs = [a for a in doc["aggregates"] if a.get("gt_source") == "native_chd"]
    return max(aggs, key=lambda a: a["n_videos"])


def load(cohort, window, tag):
    return json.load(open(os.path.join(R, cohort, window, f"action_scores_{tag}.json")))


out = {"windows": {"W": "whole recording", "A": "TUG block as listed (sitting02_stop .. Fsit2stand02_start)",
                   "B": "TUG block plus the seated period before the rise (sitting02)"},
       "phases_A": TUG_A, "phases_B": TUG_B, "cohorts": {}}

for cohort, cfg in COHORTS.items():
    C = {"v1": {}, "trans": {}, "turn": {}, "gt": {}, "phase_richness": {}}
    # ---- frame-level walk/stand/sit (v1) ----
    for w in WINDOWS:
        d = load(cohort, w, "v1_route1")
        a = native_agg(d)
        fl = native_agg({"aggregates": d["constant_stand_floor"]["aggregates"]})
        gtf = {c: a["per_class"][c]["gt_frames"] for c in ("walk", "stand", "sit")}
        tot = sum(gtf.values())
        C["v1"][w] = dict(n_videos=a["n_videos"], n_eval_frames=a["n_eval_frames"], accuracy=a["accuracy"],
                          macro_f1=a["macro_f1"], pct_unpredicted=a["pct_unpredicted"],
                          constant_stand_floor=fl["accuracy"],
                          majority_class=max(gtf, key=gtf.get), majority_floor=round(max(gtf.values()) / tot, 4) if tot else None,
                          per_class={c: {k: a["per_class"][c][k] for k in ("precision", "recall", "f1", "gt_frames")}
                                     for c in ("walk", "stand", "sit")},
                          confusion=a["confusion"])
    # ---- transitions and turns (v2 scoped + full) ----
    for w in WINDOWS:
        C["trans"][w] = {}
        C["turn"][w] = {}
        for p in PREDS:
            sc = native_agg(load(cohort, w, f"v2_{p}_scoped"))
            fu = native_agg(load(cohort, w, f"v2_{p}_full"))
            for cls in PRED_CLASSES[p]:
                s = sc["segments"]["per_class"][cls]
                f = fu["segments"]["per_class"][cls]
                rec = dict(n_gt_bouts=s["n_gt_bouts"], n_pred=s["n_pred_intervals"],
                           R03=s["at_thr"]["0.3"]["recall"], P03_scoped=s["at_thr"]["0.3"]["precision"],
                           P03_full=f["at_thr"]["0.3"]["precision"],
                           R05=s["recall_at_thr"], P05_scoped=s["precision_at_thr"], P05_full=f["precision_at_thr"],
                           mtiou=s["mean_tiou_matched"], onset_err=s["mean_abs_onset_err_sec"],
                           offset_err=s["mean_abs_offset_err_sec"],
                           frame_R=fu["per_class"][cls]["recall"], frame_P_full=fu["per_class"][cls]["precision"],
                           frame_P_scoped=sc["per_class"][cls]["precision"])
                if p == "turn_geom":
                    rec["subgroups"] = {k: dict(gt_frames=v["gt_frames"], n_bouts=v["n_bouts"], recall=v["recall"])
                                        for k, v in fu["turn_subgroups"].items()}
                    C["turn"][w][p] = rec
                else:
                    C["trans"][w].setdefault(p, {})[cls] = rec
        # GT composition under the v2 label set (all six classes)
        fu = native_agg(load(cohort, w, "v2_trans_ntu_full"))
        C["gt"][w] = dict(n_eval_frames=fu["n_eval_frames"], pct_ignored=fu["pct_ignored"],
                          frames={c: fu["per_class"][c]["gt_frames"] for c in fu["per_class"]},
                          bouts={c: fu["segments"]["per_class"][c]["n_gt_bouts"] for c in fu["segments"]["per_class"]})
    # ---- per-phase richness from the annotation (native side-view videos that were scored) ----
    gts, _ = ag.load_corpus(cfg["manifest"], csv_path=cfg["csv"], taxonomy=ag.PHASE_CLASS_V2)
    per_phase = {}
    n_vid = 0
    for g in gts.values():
        if g["gt_source"] != "native_chd":
            continue
        n_vid += 1
        seen = set()
        for iv in g["intervals"]:
            b = iv["base"]
            rec = per_phase.setdefault(b, dict(cls=iv["cls"], videos=0, bouts=0, frames=0, durs=[]))
            rec["bouts"] += 1
            rec["frames"] += iv["n_frames"]
            rec["durs"].append(iv["dur_sec"])
            if b not in seen:
                rec["videos"] += 1
                seen.add(b)
    for b, rec in per_phase.items():
        ds = sorted(rec["durs"])
        rec["dur_median"] = round(st.median(ds), 2)
        rec["dur_q1"] = round(ds[len(ds) // 4], 2)
        rec["dur_q3"] = round(ds[(3 * len(ds)) // 4], 2)
        rec["dur_min"] = round(ds[0], 2)
        rec["dur_max"] = round(ds[-1], 2)
        rec["seconds"] = round(rec["frames"] / FPS, 1)
        rec["in_A"] = b in TUG_A
        rec["in_B"] = b in TUG_B
        del rec["durs"]
    C["phase_richness"] = dict(n_videos=n_vid, phases=per_phase, order=list(ag.PHASE_CLASS.keys()))
    out["cohorts"][cohort] = C

json.dump(out, open(OUT, "w"), indent=1)
for cohort, C in out["cohorts"].items():
    print(f"== {cohort}")
    for w in WINDOWS:
        v = C["v1"][w]
        print(f"  {w}: v1 acc {v['accuracy']:.4f} mF1 {v['macro_f1']:.4f} eval {v['n_eval_frames']:>7d} "
              f"floor(stand) {v['constant_stand_floor']:.3f} majority {v['majority_class']} {v['majority_floor']}  "
              f"walkR {v['per_class']['walk']['recall']:.3f} sitR {v['per_class']['sit']['recall']:.3f} standGT {v['per_class']['stand']['gt_frames']}")
        for p in ("trans_rule", "trans_ntu"):
            for cls, r in C["trans"][w][p].items():
                print(f"     {p:10s} {cls:10s} gt {r['n_gt_bouts']:>3d} pred {r['n_pred']:>4d} R@.3 {r['R03']:.3f} P@.3 full {r['P03_full']:.3f} scoped {r['P03_scoped']:.3f} on/off {r['onset_err']:.2f}/{r['offset_err']:.2f}")
        t = C["turn"][w]["turn_geom"]
        print(f"     turn_geom  turn       gt {t['n_gt_bouts']:>3d} pred {t['n_pred']:>4d} R@.3 {t['R03']:.3f} P@.3 full {t['P03_full']:.3f} scoped {t['P03_scoped']:.3f} on/off {t['onset_err']:.2f}/{t['offset_err']:.2f} subgroups {[(k, v['n_bouts'], v['recall']) for k, v in t['subgroups'].items()]}")
print("wrote", OUT)
