"""Don't-care-bout filter for TUG-only scoring (pre-declared rule, 2026-09-15).

For every native side-view video on the roster and every transition/turn detector, the original prediction
windows are densified exactly as the scorer does (tug_common.densify) and every maximal same-class run that
(a) overlaps at least one frame of window T and (b) best-matches, at tIoU >= DCB_THR, a same-class annotated
bout whose phase lies OUTSIDE window T, is erased (set to null = unpredicted). The result is written as dense
frame labels, which the unchanged scorer accepts, into final/<cohort>/preds_T/<detector>/<video_id>.json,
with every erased run listed in final/<cohort>/preds_T/dcb_log.json.

--no-erase writes identity re-encodings to final/<cohort>/preds_W_check/ for the byte-identity check.
"""
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tug_common as tc  # noqa: E402


def main(no_erase=False):
    for cohort, cfg in tc.COHORTS.items():
        os.environ["MCT_GT_CSV"] = cfg["gt_csv"]
        ag = tc.register("T")
        gts, _ = tc.load_gts(cohort, ag.PHASE_CLASS_V2)          # full label set: every bout keeps its phase
        sub = "preds_W_check" if no_erase else "preds_T"
        root = os.path.join(tc.FINAL, cohort, sub)
        erased, counts, n_videos = [], Counter(), 0
        for vid, g in sorted(gts.items()):
            if g["gt_source"] != "native_chd":
                continue
            n_videos += 1
            n = g["n_frames"]
            window = [False] * n
            for iv in g["intervals"]:
                if iv["base"] in tc.TUG_T:
                    for f in range(iv["start_f"], min(iv["end_f"], n - 1) + 1):
                        window[f] = True
            for det, classes in tc.DETECTORS.items():
                src = os.path.join(tc.pred_root(cohort, det), f"{vid}.json")
                doc = json.load(open(src))
                labels = tc.densify(doc, n)
                if not no_erase:
                    for cls in classes:
                        bouts = [(iv["start_f"], iv["end_f"], iv["base"]) for iv in g["intervals"] if iv["cls"] == cls]
                        for s, e in tc.runs(labels, cls):
                            counts[(det, cls, "runs_in_window")] += int(any(window[s:e + 1]))
                            if not any(window[s:e + 1]):
                                continue
                            best, base = 0.0, None
                            for b in bouts:
                                t = tc.tiou((s, e), b[:2])
                                if t > best:
                                    best, base = t, b[2]
                            if best >= tc.DCB_THR and base not in tc.TUG_T:
                                for f in range(s, e + 1):
                                    labels[f] = None
                                counts[(det, cls, "erased")] += 1
                                erased.append(dict(video=vid, detector=det, cls=cls, start_f=s, end_f=e,
                                                   matched_phase=base, tiou=round(best, 3)))
                out = {"video": vid, "video_id": vid, "predictor": doc.get("predictor", det),
                       "source": src, "filter": "none" if no_erase else "dcb_T",
                       "fps": doc.get("fps", 30), "frame_labels": labels}
                os.makedirs(os.path.join(root, det), exist_ok=True)
                json.dump(out, open(os.path.join(root, det, f"{vid}.json"), "w"))
        if not no_erase:
            log = dict(rule=(f"erase a predicted run that overlaps window T and best-matches (tIoU >= {tc.DCB_THR}) "
                             f"a same-class annotated bout outside T; window T = {tc.TUG_T}"),
                       cohort=cohort, n_videos=n_videos,
                       counts={f"{d}:{c}:{k}": v for (d, c, k), v in sorted(counts.items())},
                       erased=erased)
            json.dump(log, open(os.path.join(root, "dcb_log.json"), "w"), indent=1)
        print(f"{cohort}: {n_videos} videos -> {root}")
        for (d, c, k), v in sorted(counts.items()):
            print(f"   {d:10s} {c:10s} {k:14s} {v}")


if __name__ == "__main__":
    main(no_erase="--no-erase" in sys.argv)
