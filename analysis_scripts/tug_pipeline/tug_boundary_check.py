"""Boundary effect of TUG-only scoring on the transition detectors.

Under TUG-only scoring a predicted transition window that belongs to a transition just OUTSIDE the TUG block
(the final sit-to-stand that starts the frame after sitting03, or the stand-to-sit that precedes sitting02)
can still overlap kept TUG frames and is then counted as a false alarm. This script re-derives every
predicted interval from the prediction files and classifies it as: hit (matches a TUG bout of the same class
at tIoU >= 0.3), spill (matches a same-class bout outside the window at tIoU >= 0.3), or spurious.
Writes tables/tug_boundary.json.
"""
import json
import os
import sys
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tug_common as tc  # noqa: E402  (GT_CSV_HEALTHY)

XG = "/path/to/project/XG_hotasTUG"
CV = "/path/to/project/packed_clean/project/cv_pipeline"
LOCAL = "/path/to/project/packed_clean_localdata"
OUT = os.path.join(XG, "manuscript_tex", "tables", "tug_boundary.json")
sys.path.insert(0, CV)
import action_gt as ag  # noqa: E402

COHORTS = {
    "healthy": dict(manifest=os.path.join(LOCAL, "corpus_local", "results", "corpus", "manifest.json"),
                    csv=tc.GT_CSV_HEALTHY,
                    results=os.path.join(LOCAL, "corpus_local", "results", "corpus")),
    "stroke": dict(manifest=os.path.join(LOCAL, "patients_run", "remaining_v2_predictions_substrate", "manifest.json"),
                   csv=os.path.join(LOCAL, "patients_run", "annotations_patients_scoring.csv"),
                   results=os.path.join(LOCAL, "patients_run", "remaining_v2_predictions_substrate")),
}
TUG_A = ["sit2standTUG", "walkTUG", "turn01TUG", "walk02TUG", "turn02TUG", "stand2sitTUG", "sitting03"]
WINDOWS = {"A": TUG_A, "B": ["sitting02"] + TUG_A}
PREDS = {"trans_rule": ["sit2stand", "stand2sit"], "trans_ntu": ["sit2stand", "stand2sit"], "trans_ava": ["sit2stand"]}
ORDER = ["walk", "stand", "sit", "turn", "sit2stand", "stand2sit"]
THR = 0.3


def densify(doc, n):
    votes = [None] * n
    for w in doc.get("windows", []):
        if "cls" in w:
            sc = {w["cls"]: 1.0}
        else:
            sc = dict(w["scores"])
        for f in range(max(0, int(w["start_f"])), min(n - 1, int(w["end_f"])) + 1):
            if votes[f] is None:
                votes[f] = Counter()
            votes[f].update(sc)
    labels = []
    for v in votes:
        if not v:
            labels.append(None)
            continue
        best = max(v.values())
        labels.append(next(c for c in ORDER if v.get(c) == best))
    return labels


def runs(labels, cls):
    out, start = [], None
    for f in range(len(labels) + 1):
        on = f < len(labels) and labels[f] == cls
        if on and start is None:
            start = f
        elif not on and start is not None:
            out.append((start, f - 1))
            start = None
    return out


def tiou(a, b):
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]) + 1)
    union = (a[1] - a[0] + 1) + (b[1] - b[0] + 1) - inter
    return inter / union if union else 0.0


res = {}
for cohort, cfg in COHORTS.items():
    gts, _ = ag.load_corpus(cfg["manifest"], csv_path=cfg["csv"], taxonomy=ag.PHASE_CLASS_V2)
    for wname, keep_phases in WINDOWS.items():
        agg = {}
        for vid, g in gts.items():
            if g["gt_source"] != "native_chd":
                continue
            n = g["n_frames"]
            kept = [False] * n
            for iv in g["intervals"]:
                if iv["base"] in keep_phases:
                    for f in range(iv["start_f"], min(iv["end_f"], n - 1) + 1):
                        kept[f] = True
            for pred, classes in PREDS.items():
                path = os.path.join(cfg["results"], pred, f"{vid}.json")
                if not os.path.exists(path):
                    continue
                labels = densify(json.load(open(path)), n)
                for cls in classes:
                    bouts = [(iv["start_f"], iv["end_f"], iv["base"]) for iv in g["intervals"] if iv["cls"] == cls]
                    a = agg.setdefault((pred, cls), dict(n_pred=0, hits=0, spill=0, spurious=0, spill_from=Counter(),
                                                         n_gt=0))
                    a["n_gt"] += sum(1 for b in bouts if b[2] in keep_phases)
                    for r in runs(labels, cls):
                        if not any(kept[f] for f in range(r[0], min(r[1], n - 1) + 1)):
                            continue                      # the scorer drops runs with no scored frame
                        a["n_pred"] += 1
                        best, base = 0.0, None
                        for b in bouts:
                            t = tiou(r, b[:2])
                            if t > best:
                                best, base = t, b[2]
                        if best >= THR and base in keep_phases:
                            a["hits"] += 1
                        elif best >= THR:
                            a["spill"] += 1
                            a["spill_from"][base] += 1
                        else:
                            a["spurious"] += 1
        for (pred, cls), a in agg.items():
            a["spill_from"] = dict(a["spill_from"])
            a["P_scored"] = round(a["hits"] / a["n_pred"], 3) if a["n_pred"] else None
            a["P_adjusted"] = round(a["hits"] / (a["n_pred"] - a["spill"]), 3) if a["n_pred"] - a["spill"] else None
            a["R"] = round(a["hits"] / a["n_gt"], 3) if a["n_gt"] else None
            res.setdefault(cohort, {}).setdefault(wname, {})[f"{pred}:{cls}"] = a
            print(f"{cohort:8s} {wname} {pred:10s} {cls:10s} gt {a['n_gt']:3d} pred {a['n_pred']:3d} hits {a['hits']:3d} "
                  f"spill {a['spill']:3d} {a['spill_from']} spurious {a['spurious']:3d}  P {a['P_scored']} -> {a['P_adjusted']}")

json.dump(dict(thr=THR, windows=WINDOWS, results=res), open(OUT, "w"), indent=1)
print("wrote", OUT)
