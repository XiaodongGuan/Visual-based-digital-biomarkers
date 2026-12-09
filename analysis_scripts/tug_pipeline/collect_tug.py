"""Collect the final TUG-only (T) and whole-recording (W) scoreboards on the corrected roster, and derive the
per-component TUG metrics that the scorer does not split (far vs near turn, walk out vs walk back).

Reads packed_clean_localdata/tug_only_scores/final/<cohort>/{T,W,Wcheck}/ and the filtered predictions;
writes tables/tug_scores.json and tables/tug_per_phase.json. Run with cwd = the scorer directory.

Boundary errors (2026-10-08): every matched pair gives predicted minus annotated onset and offset in seconds
(negative = the detector is early). They are averaged as absolute and as signed values over the matches at
tIoU >= 0.3 and, separately, >= 0.5, per TUG phase (tug_per_phase.json) and per class (tug_scores.json,
detectors[det][cls]["err"]). The scorer's own mean_abs/mean_signed fields (tIoU >= 0.5) stay as a cross-check.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tug_common as tc  # noqa: E402

THRS = (0.3, 0.5)


def native_agg(doc):
    aggs = [a for a in doc["aggregates"] if a.get("gt_source") == "native_chd"]
    return max(aggs, key=lambda a: a["n_videos"])


def load(cohort, window, tag):
    return json.load(open(os.path.join(tc.FINAL, cohort, window, f"action_scores_{tag}.json")))


def seg_block(agg, cls):
    s = agg["segments"]["per_class"][cls]
    return dict(n_gt_bouts=s["n_gt_bouts"], n_pred=s["n_pred_intervals"], n_hits03=s["at_thr"]["0.3"]["n_hits"],
                R03=s["at_thr"]["0.3"]["recall"], P03=s["at_thr"]["0.3"]["precision"],
                R05=s["recall_at_thr"], P05=s["precision_at_thr"], mtiou=s["mean_tiou_matched"],
                onset_err=s["mean_abs_onset_err_sec"], offset_err=s["mean_abs_offset_err_sec"],
                onset_err_signed=s["mean_signed_onset_err_sec"], offset_err_signed=s["mean_signed_offset_err_sec"],
                n_spurious=s["n_pred_spurious"])


def err_stats(a):
    """Mean absolute and mean signed boundary errors (s) over the matches at tIoU >= 0.3 and >= 0.5."""
    def mean(v):
        return round(sum(v) / len(v), 3) if v else None
    return dict(onset_err=mean([abs(v) for v in a["on03"]]), offset_err=mean([abs(v) for v in a["off03"]]),
                onset_err_signed=mean(a["on03"]), offset_err_signed=mean(a["off03"]), n_err=len(a["on03"]),
                onset_err05=mean([abs(v) for v in a["on05"]]), offset_err05=mean([abs(v) for v in a["off05"]]),
                onset_err05_signed=mean(a["on05"]), offset_err05_signed=mean(a["off05"]), n_err05=len(a["on05"]))


def per_phase(cohort, window, sa, ag):
    """Per-phase segment metrics from the (filtered) predictions the scorer saw, reusing its own functions.
    Every predicted interval of a class is attributed to the same-class annotated bout with the nearest
    centre (pre-declared), so per-phase hits and intervals sum to the scorer's class totals."""
    tax = ag.TAXONOMIES[tc.taxonomy_name("v2", window)][0]
    gts, _ = tc.load_gts(cohort, tax)
    out = {}
    sources = {"trans_rule": ["sit2stand", "stand2sit"], "trans_ntu": ["sit2stand", "stand2sit"],
               "trans_ava": ["sit2stand"], "turn_geom": ["turn"], "turn_rot": ["turn"], "route1_preds/majority": ["walk"]}
    cls_acc = {}                                   # det:cls -> signed boundary errors over the class's phases
    for det, classes in sources.items():
        if window == "T" and not det.startswith("route1"):
            pdir = os.path.join(tc.FINAL, cohort, "preds_T", det)
        else:
            pdir = tc.pred_root(cohort, det)
        order = ["walk", "stand", "sit"] if det.startswith("route1") else tc.ORDER_V2
        acc = {}
        for vid, g in gts.items():
            if g["gt_source"] != "native_chd":
                continue
            path = os.path.join(pdir, f"{vid}.json")
            if not os.path.exists(path):
                continue
            n = g["n_frames"]
            labels = tc.densify(json.load(open(path)), n, order)
            scored = set(c for c in (order if det.startswith("route1") else tc.ORDER_V2))
            keep = [g["labels"][f] in scored for f in range(n)]
            for cls in classes:
                bouts = [(iv["start_f"], iv["end_f"], iv["base"]) for iv in g["intervals"] if iv["cls"] == cls]
                preds = [(s, e) for s, e, _ in sa.pred_intervals(labels, keep, cls)]
                pairs, _, _ = sa.match_by_tiou([b[:2] for b in bouts], preds)
                matched_pred = {pi: (gi, v) for gi, pi, v in pairs}
                for gi, (s, e, base) in enumerate(bouts):
                    a = acc.setdefault(base, dict(cls=cls, n_gt=0, n_pred=0, hits={t: 0 for t in THRS},
                                                 tiou_sum=0.0, n_matched=0, on03=[], off03=[], on05=[], off05=[]))
                    a["n_gt"] += 1
                # per-phase frame recall: frames of each bout that carry the class label
                for s, e, base in bouts:
                    a = acc[base]
                    a.setdefault("frames", 0)
                    a.setdefault("frames_hit", 0)
                    a["frames"] += e - s + 1
                    a["frames_hit"] += sum(1 for f in range(s, min(e, n - 1) + 1) if labels[f] == cls)
                # attribute predicted intervals to the nearest-centre bout of the class; a video without a
                # bout of the class sends its intervals to the class's only T phase, else to 'unattributed'
                single = {"sit2stand": "sit2standTUG", "stand2sit": "stand2sitTUG"}
                for pi, (ps, pe) in enumerate(preds):
                    if pi in matched_pred:                    # matched by tIoU: attribute to that bout
                        base = bouts[matched_pred[pi][0]][2]
                    elif bouts:
                        pc = (ps + pe) / 2
                        gi = min(range(len(bouts)), key=lambda i: abs((bouts[i][0] + bouts[i][1]) / 2 - pc))
                        base = bouts[gi][2]
                    else:
                        base = single.get(cls, f"{cls}:unattributed")
                    a = acc.setdefault(base, dict(cls=cls, n_gt=0, n_pred=0, hits={t: 0 for t in THRS},
                                                 tiou_sum=0.0, n_matched=0, on03=[], off03=[], on05=[], off05=[]))
                    a["n_pred"] += 1
                for gi, pi, v in pairs:
                    base = bouts[gi][2]
                    a = acc[base]
                    a["n_matched"] += 1
                    a["tiou_sum"] += v
                    for t in THRS:
                        if v >= t:
                            a["hits"][t] += 1
                    if v >= 0.3:
                        ps, pe = preds[pi]
                        don = (ps - bouts[gi][0]) / tc.FPS      # predicted minus annotated: negative = early
                        doff = (pe - bouts[gi][1]) / tc.FPS
                        ce = cls_acc.setdefault(f"{det}:{cls}", dict(on03=[], off03=[], on05=[], off05=[]))
                        for d in (a, ce):
                            d["on03"].append(don)
                            d["off03"].append(doff)
                            if v >= 0.5:
                                d["on05"].append(don)
                                d["off05"].append(doff)
        for base, a in acc.items():
            out[f"{det}:{base}"] = dict(
                detector=det, phase=base, cls=a["cls"], n_gt_bouts=a["n_gt"], n_pred=a["n_pred"],
                R03=round(a["hits"][0.3] / a["n_gt"], 4) if a["n_gt"] else None,
                R05=round(a["hits"][0.5] / a["n_gt"], 4) if a["n_gt"] else None,
                P03=round(a["hits"][0.3] / a["n_pred"], 4) if a["n_pred"] else None,
                P05=round(a["hits"][0.5] / a["n_pred"], 4) if a["n_pred"] else None,
                n_hits03=a["hits"][0.3], mtiou=round(a["tiou_sum"] / a["n_matched"], 4) if a["n_matched"] else None,
                frame_recall=round(a.get("frames_hit", 0) / a["frames"], 4) if a.get("frames") else None,
                gt_frames=a.get("frames", 0), **err_stats(a))
    return out, {k: err_stats(v) for k, v in cls_acc.items()}


def main():
    tc.scorer_path()
    import action_gt as ag
    import score_actions as sa
    scores = {"windows": {"T": "the six TUG-suffixed phases", "W": "whole recording, same roster"},
              "window_T": tc.TUG_T, "excluded": tc.EXCLUDED, "noted": tc.NOTED, "cohorts": {}}
    phases = {"cohorts": {}}
    for cohort in tc.COHORTS:
        os.environ["MCT_GT_CSV"] = tc.COHORTS[cohort]["gt_csv"]
        for w in ("T", "W"):
            tc.register(w)
        C = {}
        for w in ("T", "W"):
            v1 = native_agg(load(cohort, w, "v1_route1"))
            gtf = {c: v1["per_class"][c]["gt_frames"] for c in ("walk", "stand", "sit")}
            tot = sum(gtf.values())
            block = dict(n_videos=v1["n_videos"], n_eval_frames=v1["n_eval_frames"], accuracy=v1["accuracy"],
                         macro_f1=v1["macro_f1"], pct_unpredicted=v1["pct_unpredicted"],
                         majority_class=max(gtf, key=gtf.get), majority_share=round(max(gtf.values()) / tot, 4) if tot else None,
                         per_class={c: {k: v1["per_class"][c][k] for k in ("precision", "recall", "f1", "gt_frames", "tp", "fp", "fn")}
                                    for c in ("walk", "stand", "sit")},
                         confusion=v1["confusion"], walk_bouts=v1["walk_bout_length"], descoped=v1.get("descoped"))
            det = {}
            for d, classes in tc.DETECTORS.items():
                sc = native_agg(load(cohort, w, f"v2_{d}_scoped"))
                fu = native_agg(load(cohort, w, f"v2_{d}_full"))
                det[d] = {}
                for cls in classes:
                    b = seg_block(fu, cls)
                    b["P03_scoped"] = sc["segments"]["per_class"][cls]["at_thr"]["0.3"]["precision"]
                    b["P05_scoped"] = sc["segments"]["per_class"][cls]["precision_at_thr"]
                    b["frame_R"] = fu["per_class"][cls]["recall"]
                    b["frame_P"] = fu["per_class"][cls]["precision"]
                    b["frame_gt"] = fu["per_class"][cls]["gt_frames"]
                    if d in ("turn_geom", "turn_rot"):
                        b["subgroups"] = {k: dict(gt_frames=v["gt_frames"], n_bouts=v["n_bouts"], recall=v["recall"])
                                          for k, v in fu["turn_subgroups"].items()}
                    det[d][cls] = b
            full = native_agg(load(cohort, w, "v2_trans_ntu_full"))
            C[w] = dict(v1=block, detectors=det,
                        gt=dict(n_eval_frames=full["n_eval_frames"], pct_ignored=full["pct_ignored"],
                                frames={c: full["per_class"][c]["gt_frames"] for c in full["per_class"]},
                                bouts={c: full["segments"]["per_class"][c]["n_gt_bouts"] for c in full["segments"]["per_class"]}))
        # per-video spread and slow-gait relation under T
        pv = [r for r in load(cohort, "T", "v1_route1")["per_video"] if r["gt_source"] == "native_chd"]
        C["per_video_T"] = [dict(video=r["video"], walk_recall=r["per_class"]["walk"]["recall"],
                                 n_eval=r["n_eval_frames"],
                                 walk_bout_mean_s=(sum(b["dur_sec"] for b in r["walk_bout_length"]["bouts"]) /
                                                   len(r["walk_bout_length"]["bouts"])) if r["walk_bout_length"]["bouts"] else None)
                            for r in pv]
        log = json.load(open(os.path.join(tc.FINAL, cohort, "preds_T", "dcb_log.json")))
        C["dcb"] = dict(counts=log["counts"], n_erased=len(log["erased"]),
                        erased_by_phase={}, n_videos=log["n_videos"])
        for e in log["erased"]:
            k = f'{e["detector"]}:{e["cls"]}:{e["matched_phase"]}'
            C["dcb"]["erased_by_phase"][k] = C["dcb"]["erased_by_phase"].get(k, 0) + 1
        man = json.load(open(tc.roster_manifest_path(cohort)))
        C["roster"] = dict(n_videos_native=sum(1 for v in man["videos"] if v["cohort"] == "chd"),
                           excluded=man["excluded"])
        scores["cohorts"][cohort] = C
        phases["cohorts"][cohort] = {}
        for w in ("T", "W"):
            ph_w, cls_err = per_phase(cohort, w, sa, ag)
            phases["cohorts"][cohort][w] = ph_w
            for key, e in cls_err.items():
                det, cls = key.split(":")
                if det in C[w]["detectors"] and cls in C[w]["detectors"][det]:
                    C[w]["detectors"][det][cls]["err"] = e     # boundary errors at tIoU 0.3 and 0.5, abs and signed
            for det in C[w]["detectors"]:                     # a class without any matched pair (AVA, healthy)
                for b in C[w]["detectors"][det].values():
                    b.setdefault("err", err_stats(dict(on03=[], off03=[], on05=[], off05=[])))
        # consistency: per-phase sums vs scorer totals under T; class-level errors at 0.5 vs the scorer's own
        for det, cls in (("turn_geom", "turn"), ("turn_rot", "turn"), ("trans_ntu", "sit2stand"), ("trans_ntu", "stand2sit"),
                         ("trans_rule", "sit2stand"), ("trans_rule", "stand2sit"), ("trans_ava", "sit2stand")):
            tot = C["T"]["detectors"][det][cls]
            ph = [v for k, v in phases["cohorts"][cohort]["T"].items() if k.startswith(det + ":") and v["cls"] == cls]
            s_hits, s_pred, s_gt = sum(p["n_hits03"] for p in ph), sum(p["n_pred"] for p in ph), sum(p["n_gt_bouts"] for p in ph)
            flag = "" if (s_hits, s_pred, s_gt) == (tot["n_hits03"], tot["n_pred"], tot["n_gt_bouts"]) else "  <-- MISMATCH"
            print(f"{cohort} T {det}:{cls} per-phase sums hits/pred/gt {s_hits}/{s_pred}/{s_gt} vs scorer {tot['n_hits03']}/{tot['n_pred']}/{tot['n_gt_bouts']}{flag}")
            e = tot.get("err")
            if e is not None:
                same = all((x is None and y is None) or (x is not None and y is not None and abs(x - y) <= 0.0015)
                           for x, y in ((e["onset_err05"], tot["onset_err"]), (e["offset_err05"], tot["offset_err"]),
                                        (e["onset_err05_signed"], tot["onset_err_signed"]),
                                        (e["offset_err05_signed"], tot["offset_err_signed"])))
                flag = "" if same else "  <-- MISMATCH"
                print(f"{cohort} T {det}:{cls} errors@0.5 abs on/off {e['onset_err05']}/{e['offset_err05']} signed "
                      f"{e['onset_err05_signed']}/{e['offset_err05_signed']} (n {e['n_err05']}) vs scorer "
                      f"{tot['onset_err']}/{tot['offset_err']} signed {tot['onset_err_signed']}/{tot['offset_err_signed']}{flag}; "
                      f"@0.3 abs {e['onset_err']}/{e['offset_err']} signed {e['onset_err_signed']}/{e['offset_err_signed']} (n {e['n_err']})")
    json.dump(scores, open(os.path.join(tc.TABLES, "tug_scores.json"), "w"), indent=1)
    json.dump(phases, open(os.path.join(tc.TABLES, "tug_per_phase.json"), "w"), indent=1)
    for cohort, C in scores["cohorts"].items():
        for w in ("T", "W"):
            v = C[w]["v1"]
            print(f"{cohort} {w}: videos {v['n_videos']} eval {v['n_eval_frames']} acc {v['accuracy']} walkR {v['per_class']['walk']['recall']} "
                  f"majority {v['majority_class']} {v['majority_share']}")
            for d in ("trans_rule", "trans_ntu", "turn_geom", "turn_rot"):
                for cls, b in C[w]["detectors"][d].items():
                    print(f"     {d:10s} {cls:10s} gt {b['n_gt_bouts']:3d} pred {b['n_pred']:3d} R@.3 {b['R03']} P@.3 {b['P03']} (scoped {b['P03_scoped']}) on/off {b['onset_err']}/{b['offset_err']}")
        print(f"  dcb erased: {C['dcb']['erased_by_phase']}")
    print("wrote tug_scores.json, tug_per_phase.json")


if __name__ == "__main__":
    main()
