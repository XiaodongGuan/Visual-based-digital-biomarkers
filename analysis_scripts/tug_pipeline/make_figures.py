#!/usr/bin/env python
"""Paper figures for the hotasTUG manuscript. Run with the silvertraj python.

Kinematic setting (2026-09-21): the side-view (chd) pose with the IMU vertical is the manuscript and writes into
figures/; any other setting (--view adt, --vertical calibration) writes into figures/<adt>[_]<calibration>/.

  fig_timeline.pdf     GT vs predictor timelines for one healthy and two stroke videos (no video frames)
  fig_transitions.pdf  TUG sit-to-stand / stand-to-sit curves anchored at the pelvis-velocity extremum (cohorts)
  fig_cases.pdf        the same transitions for two example patients (patients 5 and 4) against the
                       control band, in the layout of the Word draft's Figures 1 and 2 (pelvis velocity, knee angle
                       or pelvic descent, forward lean, lateral lean)
  fig_cases_all_*.pdf  one row per patient, all 17 (supplement)
  fig_lean_lr.pdf      lateral trunk lean (+ = the participant's right) of the patients with a one-sided lesion, by side
  fig_turn.pdf         TUG first and second turn: cumulative shoulder rotation (onset-anchored), heading velocity (peak-anchored)
  fig_agreement.pdf    biomarkers from automatic windows vs the same subject's manual window
  fig_turn_extent.pdf  annotated window vs pose-derived extent (supplementary)
  fig_anchor_offset.pdf  where the pelvis-velocity extremum lies relative to the manual window (supplementary)
"""
import csv
import json
import os
import pickle
import shutil
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = "/path/to/project"
XG = os.path.join(ROOT, "XG_hotasTUG")
TA = os.path.join(XG, "transition_align_work")
OUT = os.path.join(XG, "manuscript_tex", "figures")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, TA)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import alignment as al  # noqa: E402
import tug_common as tc  # noqa: E402


def in_roster(key):
    """Pickle subject key -> reported? (healthy: the controls outside tug_common.EXCLUDED, one roster for every
    analysis (52 + 17, user 2026-10-13); stroke: all 17 in the side view, REPORT_STROKE in the high-angle view)."""
    if key.startswith("stroke_"):
        return ALL_STROKE or key[len("stroke_"):] in tc.REPORT_STROKE
    return key not in tc.EXCLUDED["healthy"]


def load_pkl_reported():
    """The transition pickle restricted to the reported roster, with the declared bad events removed."""
    d = pickle.load(open(PKL, "rb"))
    coh = {k: v for k, v in d["cohort_of"].items() if in_roster(k)}
    ev = {}
    for src, groups in d["events"].items():
        ev[src] = {}
        for label, subs in groups.items():
            ev[src][label] = {k: e for k, e in subs.items()
                              if k in coh and (k, e.get("gt_name", e.get("matched_gt"))) not in tc.BAD_EVENTS}
    return {"cohort_of": coh, "events": ev, "meta": d["meta"]}

HEALTHY = os.path.join(ROOT, "packed_clean_localdata", "corpus_local", "results", "corpus")
STROKE = os.path.join(ROOT, "packed_clean_localdata", "patients_run", "remaining_v2_predictions_substrate")
GT_HEALTHY = tc.GT_CSV_HEALTHY   # 2024-06-02 sheet since 2026-12-02 (tug_common; 2024-04-08 before)
GT_STROKE = os.path.join(ROOT, "packed_clean_localdata", "patients_run", "annotations_patients_scoring.csv")
FPS = 30.0
VIEW, VERTICAL, ALL_STROKE = "chd", "imu", True
PKL = TURN_JSON = OFFSET_CSV = None


def configure(view="chd", vertical="imu"):
    """Kinematic inputs (extraction naming transitions_extracted[_chd][_imu].pkl, turn_extent[_adt][_calibration].json)
    and the figures directory: figures/ for the manuscript setting (chd, imu), figures/<sfx>/ otherwise."""
    global VIEW, VERTICAL, ALL_STROKE, PKL, TURN_JSON, OFFSET_CSV, OUT
    assert view in ("adt", "chd") and vertical in ("calibration", "imu"), (view, vertical)
    VIEW, VERTICAL, ALL_STROKE = view, vertical, view == "chd"
    ex = ("" if view == "adt" else "_chd") + ("" if vertical == "calibration" else "_imu")
    sfx = ("" if view == "chd" else "_adt") + ("" if vertical == "imu" else "_calibration")
    PKL = os.path.join(TA, f"transitions_extracted{ex}.pkl")
    TURN_JSON = os.path.join(XG, "manuscript_tex", "tables", f"turn_extent{sfx}.json")
    OFFSET_CSV = os.path.join(TA, f"gt_window_offset_check{ex}.csv")
    OUT = os.path.join(XG, "manuscript_tex", "figures", sfx.strip("_")) if sfx else os.path.join(XG, "manuscript_tex", "figures")
    os.makedirs(OUT, exist_ok=True)


configure()

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "pdf.fonttype": 42, "figure.dpi": 150})

# class colours: no green / red among classes (the pipeline's colour-role rule)
COL = {"walk": "#e6a23c", "stand": "#c9c9c9", "sit": "#8c6d46", "turn": "#4c78a8",
       "sit2stand": "#f2d21b", "stand2sit": "#b04fc8", "none": "#ffffff"}
CLASS_NAMES = {"walk": "walk", "stand": "stand", "sit": "sit", "turn": "turn",
               "sit2stand": "sit-to-stand", "stand2sit": "stand-to-sit"}
PHASE_CLASS = {
    "Fwalking01": "walk", "walkTUG": "walk", "walk02TUG": "walk", "Fwalk02": "walk",
    "standing01": "stand", "standing02": "stand", "standing03": "stand", "standing04": "stand",
    "standFeetTogether": "stand", "standFeetApart": "stand", "nudge": "stand",
    "sitting01": "sit", "sitting02": "sit", "sitting03": "sit",
    "turnSpot": "turn", "turn01TUG": "turn", "turn02TUG": "turn",
    "stand2sit01": "stand2sit", "stand2sit02": "stand2sit", "stand2sitTUG": "stand2sit",
    "sit2stand01": "sit2stand", "sit2standTUG": "sit2stand", "Fsit2stand02": "sit2stand"}
# the CSV pairs columns by adjacency (Fwalk02_start pairs with Fwalk_stop)
TUG_PHASES = ("sit2standTUG", "walkTUG", "turn01TUG", "walk02TUG", "turn02TUG", "stand2sitTUG")


def read_gt_row(path, date, subject):
    with open(path, encoding="utf-8-sig") as fh:
        rd = csv.DictReader(fh)
        header = rd.fieldnames
        for r in rd:
            if r["Date"] == date and r["subject###"] == subject:
                return r, header
    raise KeyError((date, subject))


def gt_intervals(row, header):
    """[(phase, cls, start, stop)] using adjacency pairing of *_start / *_stop columns."""
    cols = [h for h in header if h.endswith("_start") or h.endswith("_stop")]
    out = []
    for i in range(0, len(cols) - 1, 2):
        a, b = cols[i], cols[i + 1]
        assert a.endswith("_start") and b.endswith("_stop"), (a, b)
        name = a[:-len("_start")]
        try:
            s, e = float(row[a]), float(row[b])
        except ValueError:
            continue
        if s <= 0 or e <= s:
            continue
        out.append((name, PHASE_CLASS.get(name, "none"), int(s), int(e)))
    return out


def densify_majority(doc, n):
    """Plurality over covering hard-label windows, ties by walk > stand > sit; uncovered = none."""
    order = ["walk", "stand", "sit"]
    votes = np.zeros((n, 3), dtype=int)
    for w in doc["windows"]:
        a, b = max(0, int(w["start_f"])), min(n - 1, int(w["end_f"]))
        if "cls" in w:
            votes[a:b + 1, order.index(w["cls"])] += 1
    lab = np.full(n, "none", dtype=object)
    for f in range(n):
        if votes[f].sum() > 0:
            lab[f] = order[int(np.argmax(votes[f]))]
    return lab


def windows_to_labels(doc, n):
    lab = np.full(n, "none", dtype=object)
    for w in doc.get("windows", []):
        a, b = max(0, int(w["start_f"])), min(n - 1, int(w["end_f"]))
        lab[a:b + 1] = w["cls"]
    return lab


def draw_track(ax, y, labels, h=0.8):
    """Draw runs of equal labels as coloured bars."""
    n = len(labels)
    start = 0
    for f in range(1, n + 1):
        if f == n or labels[f] != labels[start]:
            c = labels[start]
            if c != "none":
                ax.barh(y, (f - start) / FPS, left=start / FPS, height=h, color=COL[c],
                        edgecolor="none")
            start = f


def figure_timeline():
    videos = [("Healthy control (subject 02, 2024-03 session)", HEALTHY, GT_HEALTHY, "session1", "subject002",
               "session1_subject002_chd001"),
              ("Stroke patient 02", STROKE, GT_STROKE, "remaining", "patient002", "remaining__patient002_chd"),
              ("Stroke patient 15", STROKE, GT_STROKE, "remaining", "patient015",
               "remaining__patient015_chd")]
    rows = ["Manual annotation", "SlowFast (walk/stand/sit)", "RULE (sit/stand boundary)",
            "NTU (pose-based)", "AVA get-up", "Turn (geometry)"]
    fig, axes = plt.subplots(len(videos), 1, figsize=(7.2, 1.55 * len(videos) + 0.6), sharex=False)
    for ax, (title, root, gtcsv, date, subj, vid) in zip(axes, videos):
        row, header = read_gt_row(gtcsv, date, subj)
        gts = gt_intervals(row, header)
        n = max(e for _, _, _, e in gts) + 1
        maj = json.load(open(os.path.join(root, "route1_preds", "majority", f"{vid}.json")))
        n = max(n, max(int(w["end_f"]) for w in maj["windows"]) + 1)
        tracks = []
        gt = np.full(n, "none", dtype=object)
        for name, cls, s, e in gts:
            gt[s:min(e, n - 1) + 1] = cls
        tracks.append(gt)
        tracks.append(densify_majority(maj, n))
        for d in ("trans_rule", "trans_ntu", "trans_ava", "turn_geom"):
            doc = json.load(open(os.path.join(root, d, f"{vid}.json")))
            tracks.append(windows_to_labels(doc, n))
        for i, (name, lab) in enumerate(zip(rows, tracks)):
            draw_track(ax, len(rows) - 1 - i, lab)
        # the scored TUG window (the six TUG-suffixed phases) from the manual annotation; the panel shows
        # the window with a 5 s margin on each side
        tug = [(s, e) for name, _, s, e in gts if name in TUG_PHASES]
        s, e = min(s for s, _ in tug), max(e for _, e in tug)
        ax.axvspan(s / FPS, e / FPS, color="k", alpha=0.06, lw=0)
        ax.text((s + e) / 2 / FPS, len(rows) - 0.35, "TUG window", ha="center", va="bottom", fontsize=7)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels(rows[::-1])
        ax.set_ylim(-0.6, len(rows) - 0.1)
        ax.set_xlim(max(0, s / FPS - 5), min(n / FPS, e / FPS + 5))
        ax.set_title(title, loc="left")
        ax.tick_params(axis="y", length=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[-1].set_xlabel("time (s)")
    handles = [Patch(color=COL[c], label=CLASS_NAMES[c]) for c in ("walk", "stand", "sit", "sit2stand",
                                                                  "stand2sit", "turn")]
    fig.legend(handles=handles, ncol=6, loc="lower center", frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(OUT, "fig_timeline.pdf"))
    fig.savefig(os.path.join(OUT, "fig_timeline.png"), dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------- #
def overlay(items, cohort_of, channel, anchors):
    keys = sorted(items)
    curves = [np.asarray(items[k]["signals"][channel], float) for k in keys]
    x, M = al.anchor_overlay(curves, [anchors[k] for k in keys], FPS)
    coh = np.array([cohort_of[k] for k in keys])
    return keys, x, M, coh


def draw_cohorts(ax, x, M, coh, xlim=None, ci=True):
    for i in np.where(coh == "healthy")[0]:
        ax.plot(x, M[i], color="tab:blue", alpha=0.12, lw=0.6)
    for i in np.where(coh == "stroke")[0]:
        ax.plot(x, M[i], color="tab:red", alpha=0.55, lw=0.8)
    for c, col, lw in (("healthy", "navy", 2.0), ("stroke", "darkred", 2.0)):
        rows = M[coh == c]
        if len(rows) == 0:
            continue
        n = np.sum(np.isfinite(rows), axis=0)
        mean = np.where(n >= 3, np.nanmean(rows, axis=0), np.nan)
        ax.plot(x, mean, color=col, lw=lw, label=f"{c} (n={len(rows)})")
        if ci and c == "healthy":
            sd = np.where(n >= 3, np.nanstd(rows, axis=0), np.nan)
            sem = sd / np.sqrt(np.maximum(n, 1))
            ax.fill_between(x, mean - 1.96 * sem, mean + 1.96 * sem, color="navy", alpha=0.18, lw=0)
    ax.axvline(0, color="k", ls=":", lw=0.8)
    if xlim is not None:
        ax.set_xlim(*xlim)


def robust_ylim(ax, M, coh, lo_pct=1.0, hi_pct=99.0, pad=0.08):
    vals = M[np.isfinite(M)]
    if vals.size == 0:
        return
    lo, hi = np.percentile(vals, lo_pct), np.percentile(vals, hi_pct)
    for c in ("healthy", "stroke"):
        rows = M[coh == c]
        if len(rows):
            n = np.sum(np.isfinite(rows), axis=0)
            mean = np.where(n >= 3, np.nanmean(rows, axis=0), np.nan)
            if np.isfinite(mean).any():
                lo, hi = min(lo, np.nanmin(mean)), max(hi, np.nanmax(mean))
    span = hi - lo
    ax.set_ylim(lo - pad * span, hi + pad * span)


def figure_transitions():
    d = load_pkl_reported()
    coh = d["cohort_of"]
    gt = d["events"]["gt"]
    panels = [("sit2stand#2", "(a) TUG sit-to-stand"),
              ("stand2sit#3", "(b) TUG stand-to-sit")]
    # quartet order requested by the clinical co-author (2026-09-12): hip angle top left, pelvis velocity
    # top right, knee angle bottom left, forward lean bottom right
    chans = [[("hipMean", "hip angle (deg)"), ("pelvis_v_up", "vertical pelvis velocity (m/s)")],
             [("kneeMean", "knee angle (deg)"), ("leanAP", "forward trunk lean (deg)")]]
    fig = plt.figure(figsize=(7.2, 4.6), layout="constrained")
    subfigs = fig.subfigures(1, 2, wspace=0.05)
    for sf, (label, title) in zip(subfigs, panels):
        items = {}
        for k, e in gt[label].items():
            s = dict(e["signals"])
            s["hipMean"] = 0.5 * (np.asarray(s["hipL"]) + np.asarray(s["hipR"]))
            items[k] = {"signals": s, "anchors": e["anchors"]}
        anchors = {k: items[k]["anchors"]["pelvis_v_up_peak"] for k in items}
        axes = sf.subplots(2, 2)
        for r in range(2):
            for c in range(2):
                ch, ylab = chans[r][c]
                ax = axes[r, c]
                keys, x, M, cc = overlay(items, coh, ch, anchors)
                xlim = al.support_xlim(x, M, 3)
                draw_cohorts(ax, x, M, cc, xlim)
                if ch == "pelvis_v_up":
                    ax.axhline(0, color="grey", lw=0.5)
                ax.set_title(ylab, fontsize=7.5)
                robust_ylim(ax, M, cc)
                if label == "sit2stand#2" and ch == "pelvis_v_up":
                    ax.legend(loc="upper left", frameon=False)
        sf.suptitle(title, fontsize=8.5, x=0.02, ha="left")
        sf.supxlabel("time from peak vertical pelvis velocity (s)", fontsize=8)
    fig.savefig(os.path.join(OUT, "fig_transitions.pdf"))
    fig.savefig(os.path.join(OUT, "fig_transitions.png"), dpi=200)
    plt.close(fig)


def figure_turn():
    d = load_pkl_reported()
    coh = d["cohort_of"]
    gt = d["events"]["gt"]
    panels = [("turn#2", "TUG first turn"), ("turn#3", "TUG second turn")]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.2))
    for r, (label, title) in enumerate(panels):
        items = gt[label]
        # (a) cumulative shoulder rotation anchored at rotation onset (the voted 'dent' of peak_own)
        res = al.align_panel(items, coh, "peak_own", "shoulder_rot", "turn", FPS)
        ax = axes[r, 0]
        keys = sorted(res["series"])
        curves = [np.asarray(items[k]["signals"]["shoulder_rot"], float) for k in keys]
        anchors = [int(np.argmin(np.abs(res["series"][k][0]))) for k in keys]   # x==0 index
        x, M = al.anchor_overlay(curves, anchors, FPS)
        cc = np.array([coh[k] for k in keys])
        draw_cohorts(ax, x, M, cc, res["xlim"], ci=True)
        robust_ylim(ax, M, cc)
        ax.set_ylabel("cumulative shoulder rotation (deg)")
        ax.set_title(title, loc="left")
        ax.set_xlabel("time from rotation onset (s)")
        if r == 0:
            ax.legend(loc="lower right", frameon=False)
        # (b) heading velocity anchored at its peak
        res = al.align_panel(items, coh, "peak_own", "shoulder_headvel", "turn", FPS)
        ax = axes[r, 1]
        curves = [np.asarray(items[k]["signals"]["shoulder_headvel"], float) for k in keys]
        anchors = [int(np.argmin(np.abs(res["series"][k][0]))) for k in keys]
        x, M = al.anchor_overlay(curves, anchors, FPS)
        draw_cohorts(ax, x, M, cc, res["xlim"], ci=True)
        robust_ylim(ax, M, cc)
        ax.axhline(0, color="grey", lw=0.5)
        ax.set_ylabel("shoulder heading velocity (deg/s)")
        ax.set_title(title, loc="left")
        ax.set_xlabel("time from peak heading velocity (s)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_turn.pdf"))
    fig.savefig(os.path.join(OUT, "fig_turn.png"), dpi=200)
    plt.close(fig)


def figure_agreement():
    d = load_pkl_reported()
    coh = d["cohort_of"]
    gt_by_name = {}
    for label, subs in d["events"]["gt"].items():
        for k, e in subs.items():
            gt_by_name[(k, e["gt_name"])] = e
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
    specs = [("peak_pelvis_v_up", "|peak vertical pelvis velocity| (m/s)", True),
             ("min_knee", "minimum knee angle (deg)", False),
             ("max_leanAP", "maximum forward trunk lean (deg)", False)]
    mk = {"ntu": ("o", "NTU"), "rule": ("^", "RULE")}
    for ax, (key, name, absval) in zip(axes, specs):
        lo, hi = np.inf, -np.inf
        for src in ("ntu", "rule"):
            xs, ys, cs = [], [], []
            for label, subs in d["events"][src].items():
                for k, e in subs.items():
                    m = e.get("matched_gt")
                    if m not in ("sit2standTUG", "stand2sitTUG") or (k, m) not in gt_by_name:
                        continue
                    a, b = e["scalars"].get(key), gt_by_name[(k, m)]["scalars"].get(key)
                    if a is None or b is None or not (np.isfinite(a) and np.isfinite(b)):
                        continue
                    if absval:
                        a, b = abs(a), abs(b)
                    xs.append(b)
                    ys.append(a)
                    cs.append("tab:red" if coh[k] == "stroke" else "tab:blue")
            xs, ys = np.asarray(xs), np.asarray(ys)
            r = np.corrcoef(xs, ys)[0, 1]
            ax.scatter(xs, ys, s=9, marker=mk[src][0], c=cs, alpha=0.55, lw=0,
                       label=f"{mk[src][1]} (n={len(xs)}, r={r:.2f})")
            lo, hi = min(lo, xs.min(), ys.min()), max(hi, xs.max(), ys.max())
        pad = 0.05 * (hi - lo)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="k", lw=0.6, ls="--")
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlabel("manual window")
        ax.set_ylabel("automatic window")
        ax.set_title(name, fontsize=7.5)
        ax.legend(loc="upper left", frameon=False, handletextpad=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_agreement.pdf"))
    fig.savefig(os.path.join(OUT, "fig_agreement.png"), dpi=200)
    plt.close(fig)


def figure_turn_extent():
    """Supplementary: total shoulder rotation under the annotated window vs the pose-derived extent."""
    d = json.load(open(TURN_JSON))
    recs = [r for r in d["records"] if in_roster(r["subject"])]
    phases = [("turn01TUG", "TUG first turn"), ("turn02TUG", "TUG second turn")]
    fig, axes = plt.subplots(1, 2, figsize=(5.0, 2.5))
    for ax, (ph, name) in zip(axes, phases):
        for coh, col in (("healthy", "tab:blue"), ("stroke", "tab:red")):
            rs = [r for r in recs if r["phase"] == ph and r["cohort"] == coh]
            x = [r["annotated"]["total_rot_deg"] for r in rs]
            y = [r["extent"]["total_rot_deg"] for r in rs]
            ax.scatter(x, y, s=10, c=col, alpha=0.6, lw=0, label=f"{coh} (n={len(rs)})")
        lim = (0, 260)
        ax.plot(lim, lim, color="k", lw=0.6, ls="--")
        ref = 180
        ax.axhline(ref, color="grey", lw=0.5, ls=":")
        ax.axvline(ref, color="grey", lw=0.5, ls=":")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xlabel("annotated window (deg)")
        ax.set_ylabel("pose-derived extent (deg)")
        ax.set_title(name, fontsize=7.5)
        ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_turn_extent.pdf"))
    fig.savefig(os.path.join(OUT, "fig_turn_extent.png"), dpi=200)
    plt.close(fig)


def figure_anchor_offset():
    rows = list(csv.DictReader(open(OFFSET_CSV)))
    off = np.array([int(r["offset_from_gt_centre_frames"]) for r in rows]) / FPS
    inside = np.array([int(r["extremum_inside_gt_window"]) for r in rows])
    fig, ax = plt.subplots(figsize=(3.6, 2.4))
    ax.hist(off, bins=np.arange(-4.0, 4.01, 0.2), color="tab:blue", alpha=0.8)
    ax.axvline(0, color="k", ls=":", lw=0.8)
    ax.set_xlabel("pelvis-velocity extremum minus window centre (s)")
    ax.set_ylabel("manual sit/stand windows")
    ax.set_title(f"n = {len(off)}; extremum inside the window: {100 * inside.mean():.0f}%", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_anchor_offset.pdf"))
    plt.close(fig)


# --------------------------------------------------------------------------- #
# per-case figures (the Word draft's Figures 1 and 2, regenerated from the pipeline) and the lesion-side lean
# --------------------------------------------------------------------------- #
CASE_PATIENTS = [("stroke_patient005", "", "patient 5", "#c0392b"),
                 ("stroke_patient004", "", "patient 4", "#e67e22")]
CASE_PANELS = {"sit2stand#2": [("pelvis_v_up", "vertical pelvis velocity (m/s)"), ("kneeMean", "knee angle (deg)"),
                               ("leanAP", "forward trunk lean (deg)"), ("leanLR", "lateral lean (deg, + = right)")],
               "stand2sit#3": [("pelvis_v_up", "vertical pelvis velocity (m/s)"), ("vert_progress_pct", "pelvic descent (%)"),
                               ("leanAP", "forward trunk lean (deg)"), ("leanLR", "lateral lean (deg, + = right)")]}
CASE_EVENTS = [("sit2stand#2", "(a) TUG sit-to-stand"), ("stand2sit#3", "(b) TUG stand-to-sit")]
CASE_XLIM = (-1.0, 1.5)          # the notebook's display window around the anchor (s)


def _event_items(gt, label):
    return {k: {"signals": e["signals"], "anchors": e["anchors"]} for k, e in gt[label].items()}


def draw_control_band(ax, x, M, coh, label="controls"):
    """Mean and 95 % CI of the healthy rows of M (where at least three contribute)."""
    rows = M[coh == "healthy"]
    n = np.sum(np.isfinite(rows), axis=0)
    mean = np.where(n >= 3, np.nanmean(rows, axis=0), np.nan)
    sd = np.where(n >= 3, np.nanstd(rows, axis=0), np.nan)
    sem = sd / np.sqrt(np.maximum(n, 1))
    ax.fill_between(x, mean - 1.96 * sem, mean + 1.96 * sem, color="navy", alpha=0.18, lw=0)
    ax.plot(x, mean, color="navy", lw=1.6, label=f"{label} (n={len(rows)})")


def _patient_curve(items, key, ch):
    e = items[key]
    y = np.asarray(e["signals"][ch], float)
    return (np.arange(len(y)) - e["anchors"]["pelvis_v_up_peak"]) / FPS, y


def _ylim_window(ax, x, M, coh, curves, xlim, pad=0.08):
    """y range from the control mean and CI inside xlim plus the individual curves inside xlim."""
    sel = (x >= xlim[0]) & (x <= xlim[1])
    rows = M[coh == "healthy"][:, sel]
    n = np.sum(np.isfinite(rows), axis=0)
    ok = n >= 3
    vals = []
    if ok.any():
        mean = np.nanmean(rows[:, ok], axis=0)
        sem = np.nanstd(rows[:, ok], axis=0) / np.sqrt(n[ok])
        vals += [mean - 1.96 * sem, mean + 1.96 * sem]
    for xc, yc in curves:
        s2 = (xc >= xlim[0]) & (xc <= xlim[1]) & np.isfinite(yc)
        if s2.any():
            vals.append(yc[s2])
    if not vals:
        return
    v = np.concatenate(vals)
    lo, hi = float(np.min(v)), float(np.max(v))
    span = hi - lo if hi > lo else 1.0
    ax.set_ylim(lo - pad * span, hi + pad * span)


def _case_panel(ax, items, coh, ch, label, patients, xlim=CASE_XLIM, legend=False):
    anchors = {k: items[k]["anchors"]["pelvis_v_up_peak"] for k in items}
    keys, x, M, cc = overlay(items, coh, ch, anchors)
    draw_control_band(ax, x, M, cc)
    curves = []
    for key, _, name, col in patients:
        if key in items:
            xc, yc = _patient_curve(items, key, ch)
            ax.plot(xc, yc, color=col, lw=1.4, label=name)
            curves.append((xc, yc))
    ax.axvline(0, color="k", ls=":", lw=0.8)
    if ch in ("pelvis_v_up", "leanLR"):
        ax.axhline(0, color="grey", lw=0.5)
    ax.set_xlim(*xlim)
    _ylim_window(ax, x, M, cc, curves, xlim)
    ax.set_title(label, fontsize=7.5)
    if legend:
        ax.legend(loc="best", frameon=False, fontsize=6.5)


def figure_cases():
    """Two example patients against the control band (Word draft Figures 1-2, regenerated; TUG phases, side view, IMU)."""
    d = load_pkl_reported()
    coh, gt = d["cohort_of"], d["events"]["gt"]
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.4))
    for r, (label, title) in enumerate(CASE_EVENTS):
        items = _event_items(gt, label)
        for c, (ch, ylab) in enumerate(CASE_PANELS[label]):
            _case_panel(axes[r, c], items, coh, ch, ylab, CASE_PATIENTS, legend=(r == 0 and c == 0))
        axes[r, 0].annotate(title, xy=(0, 1.22), xycoords="axes fraction", fontsize=8.5, fontweight="bold",
                            ha="left", va="bottom", annotation_clip=False)
    fig.supxlabel("time from the peak vertical pelvis velocity (s)", fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 0.98), h_pad=2.2)
    fig.savefig(os.path.join(OUT, "fig_cases.pdf"))
    fig.savefig(os.path.join(OUT, "fig_cases.png"), dpi=200)
    plt.close(fig)


def figure_cases_all(rows_per_page=9):
    """Supplement: every patient against the control band, one row per patient, one file per transition and page."""
    d = load_pkl_reported()
    coh, gt = d["cohort_of"], d["events"]["gt"]
    patients = sorted(k for k, v in coh.items() if v == "stroke")
    tags = {"sit2stand#2": "s2s", "stand2sit#3": "st2s"}
    for label, title in CASE_EVENTS:
        items = _event_items(gt, label)
        pages = [patients[i:i + rows_per_page] for i in range(0, len(patients), rows_per_page)]
        for pi, page in enumerate(pages, 1):
            fig, axes = plt.subplots(len(page), 4, figsize=(7.2, 1.25 * len(page) + 0.5), squeeze=False)
            for r, key in enumerate(page):
                pid = int(key.split("patient")[1][:3])
                side = tc.LESION.get(f"patient{pid:03d}", {}).get("label")
                name = f"patient {pid}" + (f" ({side})" if side else "")
                for c, (ch, ylab) in enumerate(CASE_PANELS[label]):
                    ax = axes[r, c]
                    if key in items:
                        _case_panel(ax, items, coh, ch, ylab if r == 0 else "", [(key, side, name, "#c0392b")])
                    else:
                        ax.text(0.5, 0.5, "no annotated event", ha="center", va="center", fontsize=7, transform=ax.transAxes)
                        ax.set_xlim(*CASE_XLIM)
                    if c == 0:
                        ax.set_ylabel(name, fontsize=7)
                    if r < len(page) - 1:
                        ax.set_xticklabels([])
            fig.suptitle(f"{title}: each patient (red) against the control mean and 95% CI (blue), page {pi} of {len(pages)}",
                         fontsize=8, x=0.02, ha="left")
            fig.supxlabel("time from the peak vertical pelvis velocity (s)", fontsize=8)
            fig.tight_layout(rect=(0, 0.02, 1, 0.97))
            name = f"fig_cases_all_{tags[label]}_p{pi}"
            fig.savefig(os.path.join(OUT, name + ".pdf"))
            fig.savefig(os.path.join(OUT, name + ".png"), dpi=150)
            plt.close(fig)


def figure_lean_lr():
    """Lateral trunk lean of the patients with a documented lesion side, grouped by side, against the controls; the sign
    is the participant's own right everywhere (co-author's convention, 2026-09-23)."""
    d = load_pkl_reported()
    coh, gt = d["cohort_of"], d["events"]["gt"]
    col = {"right": "#c0392b", "left": "#e67e22"}      # side of the lesion (patient sheet, tug_common.PX_SHEET)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for ax, (label, title) in zip(axes, CASE_EVENTS):
        items = _event_items(gt, label)
        anchors = {k: items[k]["anchors"]["pelvis_v_up_peak"] for k in items}
        keys, x, M, cc = overlay(items, coh, "leanLR", anchors)
        draw_control_band(ax, x, M, cc, label="controls")
        curves, seen = [], set()
        for pid, lesion in sorted(tc.LESION_SIDE.items()):
            key = f"stroke_{pid}"
            if key not in items:
                continue
            xc, yc = _patient_curve(items, key, "leanLR")
            les = tc.LESION[pid]["side"]
            ax.plot(xc, yc, color=col[les], lw=1.1, alpha=0.9,
                    label=(f"{les}-sided lesion" if les not in seen else None))
            seen.add(les)
            curves.append((xc, yc))
        ax.axvline(0, color="k", ls=":", lw=0.8)
        ax.axhline(0, color="grey", lw=0.5)
        ax.set_xlim(*CASE_XLIM)
        _ylim_window(ax, x, M, cc, curves, CASE_XLIM)
        ax.set_title(title.split(") ")[1], loc="left")
        ax.set_ylabel("lateral trunk lean (deg, + = right)")
        ax.set_xlabel("time from the peak vertical pelvis velocity (s)")
        ax.legend(loc="best", frameon=False, fontsize=6.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_lean_lr.pdf"))
    fig.savefig(os.path.join(OUT, "fig_lean_lr.png"), dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Revised manuscript (npj Digital Medicine draft, 2026-10-12): Fig. 1b, Figs. 2 to 6 and the supplementary sheets.
# Every patient-against-control panel shows one patient against the control reference band (2.5th to 97.5th
# percentile of the individual controls) and the control mean; no patient-group curve. Inputs: tables/*.json and
# tables/anchored_curves.pkl (make_tables.py), the prediction files and the annotation sheets. No video frames.
# Colours: controls blue, patients orange (validated colour-blind-safe pair); class colours of the timeline:
# transitions warm (sit-to-stand orange, stand-to-sit yellow), walk blue, turn aqua, sit and stand grey.
# --------------------------------------------------------------------------- #
TAB = os.path.join(XG, "manuscript_tex", "tables")
C_CTRL, C_PAT, C_BAND, C_AUTO = "#2a78d6", "#eb6834", "#cde2fb", "#1baf7a"
INK, INK2, INK3 = "#0b0b0b", "#52514e", "#8a8984"
C_CLASS = {"sit2stand": "#eb6834", "walk": "#2a78d6", "turn": "#1baf7a", "stand2sit": "#eda100",
           "sit": "#52514e", "stand": "#c3c2b7", "none": "#ffffff"}
C_PHASE = {"sit2standTUG": "#eb6834", "walkTUG": "#2a78d6", "turn01TUG": "#1baf7a", "walk02TUG": "#86b6ef",
           "turn02TUG": "#8fd8bd", "stand2sitTUG": "#eda100"}
PH_LABEL = {"sit2standTUG": "sit-to-stand", "walkTUG": "walk out", "turn01TUG": "first turn",
            "walk02TUG": "walk back", "turn02TUG": "second turn", "stand2sitTUG": "stand-to-sit"}
BAND_MIN_N = 20                 # the control band is drawn where at least 20 controls contribute
FIG1_VIDEO = ("Stroke patient 2", STROKE, GT_STROKE, "remaining", "patient002", "remaining__patient002_chd")
FIG2_EXAMPLE = "stroke_patient010"
CASE_XLIM, TURN_XLIM = (-1.5, 1.5), (-1.5, 2.5)     # transitions: +-1.5 s (2026-10-13; the knee timing of patient 4)


def _tab(name):
    return json.load(open(os.path.join(TAB, name)))


def _anchored():
    return pickle.load(open(os.path.join(TAB, "anchored_curves.pkl"), "rb"))


def _clean(ax, grid_y=False):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_linewidth(0.6)
        ax.spines[sp].set_color(INK2)
    ax.tick_params(length=2.5, width=0.6, colors=INK2, labelcolor=INK)
    if grid_y:
        ax.yaxis.grid(True, color="#e6e5e1", lw=0.5)
        ax.set_axisbelow(True)


def _letter(ax, s, x=-0.16, y=1.06):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left", color=INK)


def _band(rows, min_n=BAND_MIN_N):
    """2.5th and 97.5th percentile and mean of the rows, per time point, where at least min_n rows contribute."""
    import warnings
    rows = np.asarray(rows, float)
    n = np.sum(np.isfinite(rows), axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lo, hi = np.nanpercentile(rows, 2.5, axis=0), np.nanpercentile(rows, 97.5, axis=0)
        mean = np.nanmean(rows, axis=0)
    bad = n < min_n
    for a in (lo, hi, mean):
        a[bad] = np.nan
    return lo, mean, hi


def _ylim_from(ax, t, xlim, arrays, pad=0.08):
    sel = (t >= xlim[0]) & (t <= xlim[1])
    v = np.concatenate([np.asarray(a, float)[sel] for a in arrays])
    v = v[np.isfinite(v)]
    if v.size:
        lo, hi = float(v.min()), float(v.max())
        span = hi - lo if hi > lo else 1.0
        ax.set_ylim(lo - pad * span, hi + pad * span)


def figure_overview_timeline():
    """Fig. 1b: one recording, frame by frame: the manual annotation and the three recognisers of the solution; the
    anchors of the annotated phases and of the detected phases are marked."""
    title, root, gtcsv, date, subj, vid = FIG1_VIDEO
    key = f"stroke_{subj}"
    row, header = read_gt_row(gtcsv, date, subj)
    gts = gt_intervals(row, header)
    maj = json.load(open(os.path.join(root, "route1_preds", "majority", f"{vid}.json")))
    n = max(max(e for _, _, _, e in gts) + 1, max(int(w["end_f"]) for w in maj["windows"]) + 1)
    gt = np.full(n, "none", dtype=object)
    for name, cls, s, e in gts:
        gt[s:min(e, n - 1) + 1] = cls
    tracks = [("Manual annotation", gt), ("AVA model: walk, stand, sit", densify_majority(maj, n)),
              ("NTU model: sit-to-stand, stand-to-sit", windows_to_labels(json.load(open(os.path.join(root, "trans_ntu", f"{vid}.json"))), n)),
              ("Turn detector: turns", windows_to_labels(json.load(open(os.path.join(   # turn_rot since 2026-10-14
                  tc.pred_root("stroke" if key.startswith("stroke_") else "healthy", "turn_rot"), f"{vid}.json"))), n))]
    tug = [(s, e) for name, _, s, e in gts if name in TUG_PHASES]
    s0, e0 = min(s for s, _ in tug), max(e for _, e in tug)
    # anchors: annotated phases (row 0), NTU windows (row 2), turn detector (row 3)
    C = _anchored()["curves"]
    A = _tab("auto_vs_manual.json")
    td = [r for r in _tab("turn_auto.json")["records"] if r["subject"] == key and r["found"]]
    man = [v["anchor_f"] for (k, lab), v in C.items() if k == key]
    ntu = [p["auto_anchor"] for tag in ("Rise", "SitDown") for p in A["anchor_pairs"][tag] if p["subject"] == key]
    marks = {0: man, 2: ntu, 3: [r["det_anchor_f"] for r in td]}
    fig, ax = plt.subplots(figsize=(7.2, 1.95))
    for i, (name, lab) in enumerate(tracks):
        y = len(tracks) - 1 - i
        start = 0
        for f in range(1, n + 1):
            if f == n or lab[f] != lab[start]:
                c = lab[start]
                if c != "none":
                    ax.barh(y, (f - start) / FPS, left=(start - s0) / FPS, height=0.62, color=C_CLASS[c], edgecolor="white", lw=0.4)
                start = f
        for a in marks.get(i, []):
            ax.plot([(a - s0) / FPS], [y + 0.43], marker="v", ms=4.2, color=INK, ls="none", zorder=5)
    ax.set_yticks(range(len(tracks)))
    ax.set_yticklabels([t for t, _ in tracks][::-1])
    ax.set_xlim(-2.0, (e0 - s0) / FPS + 2.0)
    ax.set_ylim(-0.55, len(tracks) - 0.3)
    ax.set_xlabel("time from the start of the TUG (s)")
    _clean(ax)
    ax.tick_params(axis="y", length=0)
    handles = [Patch(color=C_CLASS[c], label=lab) for c, lab in (("sit", "sit"), ("sit2stand", "sit-to-stand"), ("walk", "walk"),
                                                             ("turn", "turn"), ("stand", "stand"), ("stand2sit", "stand-to-sit"))]
    handles.append(plt.Line2D([], [], marker="v", ms=4.2, color=INK, ls="none", label="anchor"))
    fig.legend(handles=handles, ncol=7, loc="lower center", frameon=False, bbox_to_anchor=(0.6, -0.02), handlelength=1.1,
               columnspacing=1.1)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_overview_timeline.{ext}"), dpi=300)
    plt.close(fig)


def figure_auto_vs_manual():
    """Fig. 2: automatic against manual phases. a, one rise with its manual and its NTU window over the vertical pelvis
    velocity; b, anchored scalars from the NTU window against the manual window; c, the turn detector against the
    annotation: first-turn duration, and the time between anchors with automatic and with manual anchors; d,
    anchor-to-anchor TUG time from the NTU windows against the stopwatch, with a Bland-Altman inset. (The Hedges' g
    panel of the first draft, 2026-10-12, left the figure on 2026-10-13; the group decisions are in the text.)"""
    A = _tab("auto_vs_manual.json")
    C = _anchored()
    fig = plt.figure(figsize=(7.2, 7.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.0], height_ratios=[1.0, 1.05], hspace=0.45, wspace=0.34)
    # a: one rise
    ax = fig.add_subplot(gs[0, 0])
    pair = next(p for p in A["anchor_pairs"]["Rise"] if p["subject"] == FIG2_EXAMPLE)
    cur = C["curves"][(FIG2_EXAMPLE, "sit2stand#2")]
    h = int(round(C["half_window_s"] * FPS))
    t = (np.arange(2 * h + 1) - h) / FPS
    anc = pair["man_anchor"]

    def rel(f):
        return (f - anc) / FPS
    lo = min(rel(pair["man_start"]), rel(pair["auto_start"])) - 0.5
    hi = max(rel(pair["man_end"]), rel(pair["auto_end"])) + 0.5
    sel = (t >= lo) & (t <= hi)
    v = cur["channels"]["pelvis_v_up"]
    top = float(np.nanmax(v[sel]))
    for y0, s, e, col, name in ((top * 1.12, pair["man_start"], pair["man_end"], INK3, "manual window"),
                                (top * 1.42, pair["auto_start"], pair["auto_end"], C_AUTO, "NTU window")):
        ax.add_patch(plt.Rectangle((rel(s), y0), rel(e) - rel(s), top * 0.11, color=col, lw=0))
        ax.axvspan(rel(s), rel(e), color=col, alpha=0.10, lw=0)
        ax.text(rel(s), y0 + top * 0.15, f"{name}, {(e - s) / FPS:.1f} s", va="bottom", ha="left", fontsize=7, color=INK)
    ax.plot(t[sel], v[sel], color=INK, lw=1.2)
    ax.axvline(rel(pair["man_anchor"]), color=INK2, ls=":", lw=0.9)
    ax.plot([rel(pair["auto_anchor"])], [v[h + pair["auto_anchor"] - anc]], marker="o", ms=4.5, mfc="white", mec=INK, mew=1.0)
    ax.annotate("anchor of both windows", xy=(rel(pair["auto_anchor"]), v[h + pair["auto_anchor"] - anc]),
                xytext=(0.45, top * 0.62), fontsize=7, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax.axhline(0, color=INK3, lw=0.5)
    ax.set_xlim(lo, hi)
    ax.set_ylim(min(float(np.nanmin(v[sel])) * 1.2, -0.05), top * 1.75)
    ax.set_xlabel("time from the anchor (s)")
    ax.set_ylabel("vertical pelvis velocity (m/s)")
    _clean(ax)
    _letter(ax, "a", x=-0.2)
    # b: anchored scalars, NTU window against manual window (both transitions)
    sub = gs[0, 1].subgridspec(2, 2, hspace=0.75, wspace=0.6)
    specs = [("peak_pelvis_v_up", "peak pelvis velocity (m/s)"), ("min_hip", "minimum hip angle (deg)"),
             ("min_knee", "minimum knee angle (deg)"), ("max_leanAP", "max. forward lean (deg)")]
    for i, (key, name) in enumerate(specs):
        bx = fig.add_subplot(sub[i // 2, i % 2])
        xs, ys = [], []
        for tag, mk in (("Rise", "o"), ("SitDown", "^")):
            sp = A["scalar_pairs"][f"{tag}:{key}"]
            cols = [C_PAT if c == "stroke" else C_CTRL for c in sp["cohort"]]
            bx.scatter(sp["manual"], sp["auto"], s=7, marker=mk, c=cols, lw=0, alpha=0.75)
            xs += sp["manual"]
            ys += sp["auto"]
        xs, ys = np.array(xs), np.array(ys)
        lo_, hi_ = min(xs.min(), ys.min()), max(xs.max(), ys.max())
        pad = 0.06 * (hi_ - lo_)
        bx.plot([lo_ - pad, hi_ + pad], [lo_ - pad, hi_ + pad], color=INK3, lw=0.6, ls="--", zorder=0)
        bx.set_xlim(lo_ - pad, hi_ + pad)
        bx.set_ylim(lo_ - pad, hi_ + pad)
        bx.set_title(name, fontsize=7)
        bx.text(0.05, 0.86, f"r = {np.corrcoef(xs, ys)[0, 1]:.2f}", transform=bx.transAxes, fontsize=6.5, color=INK)
        bx.tick_params(labelsize=6)
        if i // 2 == 1:
            bx.set_xlabel("manual window", fontsize=7)
        if i % 2 == 0:
            bx.set_ylabel("NTU window", fontsize=7)
        _clean(bx)
        if i == 0:
            _letter(bx, "b", x=-0.62, y=1.2)
        if i == 2:
            hd = [plt.Line2D([], [], marker="o", ls="none", color=C_CTRL, ms=3.5, label="controls"),
                  plt.Line2D([], [], marker="o", ls="none", color=C_PAT, ms=3.5, label="patients"),
                  plt.Line2D([], [], marker="o", ls="none", color=INK3, ms=3.5, label="sit-to-stand"),
                  plt.Line2D([], [], marker="^", ls="none", color=INK3, ms=3.5, label="stand-to-sit")]
            bx.legend(handles=hd, ncol=4, loc="upper left", bbox_to_anchor=(-0.45, -0.42), frameon=False, fontsize=6.3,
                      handletextpad=0.2, columnspacing=0.8)
    # c: the turn detector against the annotation: first-turn duration; time between anchors, automatic against manual
    sub_c = gs[1, 0].subgridspec(1, 2, wspace=0.55)
    c1 = fig.add_subplot(sub_c[0, 0])
    td = A["turn_durations"]
    for coh, col in (("healthy", C_CTRL), ("stroke", C_PAT)):
        c1.scatter([r["annotated"] for r in td if r["cohort"] == coh], [r["detected"] for r in td if r["cohort"] == coh],
                   s=9, color=col, lw=0, alpha=0.8)
    xa, ya = np.array([r["annotated"] for r in td]), np.array([r["detected"] for r in td])
    mx = max(xa.max(), ya.max()) * 1.08
    c1.plot([0, mx], [0, mx], color=INK3, lw=0.6, ls="--", zorder=0)
    c1.set_xlim(0, mx)
    c1.set_ylim(0, mx)
    c1.set_aspect("equal", adjustable="box")
    c1.set_anchor("N")
    c1.text(0.05, 0.9, f"r = {np.corrcoef(xa, ya)[0, 1]:.2f}", transform=c1.transAxes, fontsize=6.5, color=INK)
    c1.set_title("first-turn duration (s)", fontsize=7)
    c1.set_xlabel("annotated turn", fontsize=7)
    c1.set_ylabel("turn detector", fontsize=7)
    c1.tick_params(labelsize=6)
    _clean(c1)
    _letter(c1, "c", x=-0.55, y=1.12)
    c2 = fig.add_subplot(sub_c[0, 1])
    lo_, hi_ = np.inf, 0.0
    rs = []
    for name, mk in (("RiseFirst", "o"), ("FirstSit", "^")):
        m, au = A["intervals"][name]["manual"], A["intervals"][name]["auto"]
        both = [k for k in au if k in m]
        x, y = np.array([m[k] for k in both]), np.array([au[k] for k in both])
        c2.scatter(x, y, s=9, marker=mk, c=[C_PAT if k.startswith("stroke_") else C_CTRL for k in both], lw=0, alpha=0.8)
        lo_, hi_ = min(lo_, x.min(), y.min()), max(hi_, x.max(), y.max())
        rs.append(np.corrcoef(x, y)[0, 1])
    pad = 0.06 * (hi_ - lo_)
    c2.plot([lo_ - pad, hi_ + pad], [lo_ - pad, hi_ + pad], color=INK3, lw=0.6, ls="--", zorder=0)
    c2.set_xlim(lo_ - pad, hi_ + pad)
    c2.set_ylim(lo_ - pad, hi_ + pad)
    c2.set_aspect("equal", adjustable="box")
    c2.set_anchor("N")
    c2.text(0.04, 0.96, f"r = {rs[0]:.3f}, circles\nr = {rs[1]:.3f}, triangles", transform=c2.transAxes, fontsize=6,
            color=INK, va="top", ha="left")
    c2.set_title("time between anchors (s)", fontsize=7)
    c2.set_xlabel("manual anchors", fontsize=7)
    c2.set_ylabel("automatic anchors", fontsize=7)
    c2.tick_params(labelsize=6)
    _clean(c2)
    hd = [plt.Line2D([], [], marker="o", ls="none", color=C_CTRL, ms=3.5, label="controls"),
          plt.Line2D([], [], marker="o", ls="none", color=C_PAT, ms=3.5, label="patients"),
          plt.Line2D([], [], marker="o", ls="none", color=INK3, ms=3.5, label="sit-to-stand to first turn"),
          plt.Line2D([], [], marker="^", ls="none", color=INK3, ms=3.5, label="first turn to stand-to-sit")]
    c1.legend(handles=hd, ncol=2, loc="upper left", bbox_to_anchor=(-0.45, -0.3), frameon=False, fontsize=6.3,
              handletextpad=0.2, columnspacing=0.8)
    # d: anchor-to-anchor TUG time (NTU windows) against the stopwatch, with a Bland-Altman inset
    dx = fig.add_subplot(gs[1, 1])
    pts = [r for r in A["core"]["auto"] if r["stopwatch"] is not None]
    for coh, col, lab in (("healthy", C_CTRL, "controls"), ("stroke", C_PAT, "patients")):
        sw = [r["stopwatch"] for r in pts if r["cohort"] == coh]
        aa = [r["value"] for r in pts if r["cohort"] == coh]
        dx.scatter(sw, aa, s=12, color=col, lw=0, alpha=0.85, label=f"{lab} (n = {len(sw)})")
    mx = max(max(r["stopwatch"] for r in pts), max(r["value"] for r in pts)) * 1.05
    dx.plot([0, mx], [0, mx], color=INK3, lw=0.6, ls="--", zorder=0)
    dx.set_xlim(0, mx)
    dx.set_ylim(0, mx)
    dx.set_xlabel("stopwatch TUG time (s)")
    dx.set_ylabel("anchor-to-anchor TUG time, NTU windows (s)")
    dx.legend(loc="upper left", frameon=False, fontsize=6.5)
    _clean(dx)
    _letter(dx, "d", x=-0.22, y=1.02)
    ix = dx.inset_axes([0.58, 0.12, 0.4, 0.32])
    for coh, col in (("healthy", C_CTRL), ("stroke", C_PAT)):
        sw = np.array([r["stopwatch"] for r in pts if r["cohort"] == coh])
        aa = np.array([r["value"] for r in pts if r["cohort"] == coh])
        d = sw - aa
        ix.scatter((sw + aa) / 2, d, s=5, color=col, lw=0, alpha=0.85)
        ix.axhline(d.mean(), color=col, lw=0.8)
        for s_ in (-1.96, 1.96):
            ix.axhline(d.mean() + s_ * d.std(ddof=1), color=col, lw=0.6, ls=":")
    ix.set_xlabel("mean of the two (s)", fontsize=6, labelpad=1)
    ix.set_ylabel("difference (s)", fontsize=6, labelpad=1)
    ix.set_title("stopwatch minus anchor-to-anchor", fontsize=6)
    ix.tick_params(labelsize=5.5, length=2)
    _clean(ix)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_auto_vs_manual.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def _share_dots(bx, S, shares):
    """Fig. 3b with the full distribution: each participant's share of the TUG in each phase (one dot per
    participant; share = phase duration / summed duration of the six annotated phases, as in the tables), with the
    group means of phase_durations.json as black lines."""
    rb = np.random.default_rng(11)
    full = [k for k, s in S.items() if all(s[p] is not None for p in TUG_PHASES)]
    for i, p in enumerate(TUG_PHASES):
        for j, (coh, col, key) in enumerate((("healthy", C_CTRL, "mean_h"), ("stroke", C_PAT, "mean_s"))):
            v = np.array([S[k][p] / sum(S[k][q] for q in TUG_PHASES) for k in full if S[k]["cohort"] == coh])
            x0 = i * 3 + j
            bx.scatter(x0 + rb.uniform(-0.3, 0.3, len(v)), 100 * v, s=5, color=col, lw=0, alpha=0.75, zorder=2)
            bx.plot([x0 - 0.4, x0 + 0.4], [100 * shares[p][key]] * 2, color=INK, lw=1.1, zorder=3)
    bx.set_xticks([i * 3 + 0.5 for i in range(len(TUG_PHASES))])
    bx.set_xticklabels([PH_LABEL[p] for p in TUG_PHASES], rotation=40, ha="right", fontsize=6.5)
    bx.set_xlim(-0.8, len(TUG_PHASES) * 3 - 1.2)
    bx.set_ylim(0, 60)
    bx.set_ylabel("share of the TUG (%)")
    bx.legend(handles=[plt.Line2D([], [], marker="o", ls="none", color=C_CTRL, ms=3.5, label="controls"),
                       plt.Line2D([], [], marker="o", ls="none", color=C_PAT, ms=3.5, label="patients"),
                       plt.Line2D([], [], color=INK, lw=1.1, label="mean")],
              loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, frameon=False, fontsize=6.2, handlelength=1.2,
              columnspacing=0.8)
    _clean(bx, grid_y=True)


def figure_phase_durations(points=False, out_name="fig_phase_durations"):
    """Fig. 3: a, the six annotated phase durations, controls against patients (log axis; the two case patients
    marked; Welch p with Holm correction); b, mean share of the TUG in each phase; c, the transitions split at the
    anchor, with the fast phase; d, the times that the automatic phases give (first-turn duration from the turn
    detector, time between automatic anchors, anchor-to-anchor TUG time from the NTU windows) against the same times
    from the manual annotation, in the same participants, with the Welch p of each.
    points=True (preview of 2026-10-27, npj: "a format that clearly shows the full data distribution"): b becomes a
    dot plot of each participant's share with the group means, and c shows each participant's time before and after
    the anchor over the group-mean bars. It is written to out_name, so the default figure is never overwritten."""
    D = _tab("phase_durations.json")
    A = _tab("auto_vs_manual.json")
    S, T = D["subjects"], D["tests"]
    rng = np.random.default_rng(7)
    fig = plt.figure(figsize=(7.2, 9.0))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.2, 1.0, 1.1], width_ratios=[0.85, 1.15], hspace=0.72, wspace=0.55)
    ax = fig.add_subplot(gs[0, :])
    cases = {f"stroke_patient{p:03d}": p for p in (4, 10)}
    for i, p in enumerate(TUG_PHASES):
        for j, (coh, col) in enumerate((("healthy", C_CTRL), ("stroke", C_PAT))):
            ks = [k for k, s in S.items() if s["cohort"] == coh and s[p] is not None]
            x0 = i * 3 + j
            v = np.array([S[k][p] for k in ks])
            xj = x0 + rng.uniform(-0.28, 0.28, len(v))
            ax.scatter(xj, v, s=9, color=col, lw=0, alpha=0.75, zorder=2)
            ax.plot([x0 - 0.36, x0 + 0.36], [np.median(v)] * 2, color=INK, lw=1.2, zorder=3)
            for k, xx, vv in zip(ks, xj, v):
                if k in cases:
                    ax.scatter([xx], [vv], s=26, facecolor="none", edgecolor=INK, lw=0.9, zorder=4)
                    ax.text(xx + 0.2, vv, str(cases[k]), fontsize=6.5, va="center", color=INK, zorder=4)
        ph = T[p]["p_holm"]
        ax.text(i * 3 + 0.5, 26, "p < 0.001" if ph < 0.001 else f"p = {ph:.3f}", ha="center", fontsize=7, color=INK)
    ax.set_yscale("log")
    ax.set_ylim(0.15, 36)
    ax.set_yticks([0.2, 0.5, 1, 2, 5, 10, 20])
    ax.set_yticklabels(["0.2", "0.5", "1", "2", "5", "10", "20"])
    ax.set_xticks([i * 3 + 0.5 for i in range(len(TUG_PHASES))])
    ax.set_xticklabels([PH_LABEL[p] for p in TUG_PHASES])
    ax.set_xlim(-0.8, len(TUG_PHASES) * 3 - 1.2)
    ax.set_ylabel("annotated duration (s, log scale)")
    ax.text(1.0, 1.02, "manual annotation", transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color=INK2,
            fontstyle="italic")
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="none", color=C_CTRL, ms=4, label=f"controls (n = {sum(v['cohort'] == 'healthy' for v in S.values())})"),
                       plt.Line2D([], [], marker="o", ls="none", color=C_PAT, ms=4, label=f"patients (n = {sum(v['cohort'] == 'stroke' for v in S.values())})"),
                       plt.Line2D([], [], marker="o", ls="none", mfc="none", mec=INK, ms=5, label="patients 4 and 10"),
                       plt.Line2D([], [], color=INK, lw=1.2, label="median")],
              loc="lower left", frameon=False, fontsize=6.5, ncol=4, bbox_to_anchor=(0.0, 1.0))
    _clean(ax, grid_y=True)
    _letter(ax, "a", x=-0.07, y=1.02)
    # b: mean share of the TUG in each phase (points: each participant's share, with the group means)
    bx = fig.add_subplot(gs[1, 0])
    if points:
        _share_dots(bx, S, D["shares"])
    else:
        for j, (coh, key, lab) in enumerate((("healthy", "mean_h", "controls"), ("stroke", "mean_s", "patients"))):
            left = 0.0
            for p in TUG_PHASES:
                w = D["shares"][p][key]
                bx.barh(j, w, left=left, height=0.62, color=C_PHASE[p], edgecolor="white", lw=1.0)
                if w >= 0.08:
                    bx.text(left + w / 2, j, f"{100 * w:.0f}", ha="center", va="center", fontsize=6.5, color=INK)
                left += w
        bx.set_yticks([0, 1])
        bx.set_yticklabels(["controls", "patients"])
        bx.set_xlim(0, 1)
        bx.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        bx.set_xticklabels(["0", "25", "50", "75", "100"])
        bx.set_xlabel("mean share of the TUG (%)")
        bx.invert_yaxis()
        bx.legend(handles=[Patch(color=C_PHASE[p], label=PH_LABEL[p]) for p in TUG_PHASES], ncol=3, fontsize=6,
                  loc="upper center", bbox_to_anchor=(0.42, -0.3), frameon=False, handlelength=1.0, columnspacing=0.8)
        _clean(bx)
        bx.tick_params(axis="y", length=0)
    _letter(bx, "b", x=-0.3, y=1.02)
    # c: the transitions split at the anchor (points: each participant's time before and after the anchor)
    cx = fig.add_subplot(gs[1, 1])
    yt, yl, names = [], [], []
    rc = np.random.default_rng(13)
    lim = [2.4, 2.0]                     # half-widths of the x axis: before and after the anchor
    CLIP = 4.0                           # points: a time beyond 4 s is drawn at the axis edge with its value
    for i, (tag, name) in enumerate((("Rise", "sit-to-stand"), ("SitDown", "stand-to-sit"))):
        for j, (coh, col, lab) in enumerate((("healthy", C_CTRL, "controls"), ("stroke", C_PAT, "patients"))):
            parts = [v for v in D["split"][tag].values() if v["cohort"] == coh]
            m = {k: np.nanmean(np.array([v[k] for v in parts], float)) for k in ("pre", "post", "fast_pre", "fast_post")}
            y = i * 2.8 + j
            cx.barh(y, m["pre"], left=-m["pre"], height=0.7, color=col, alpha=0.35, lw=0)
            cx.barh(y, m["post"], left=0, height=0.7, color=col, alpha=0.35, lw=0)
            cx.barh(y, m["fast_pre"] + m["fast_post"], left=-m["fast_pre"], height=0.7, color=col, lw=0)
            if points:
                pre = np.array([v["pre"] for v in parts], float)
                post = np.array([v["post"] for v in parts], float)
                yj = y + rc.uniform(-0.24, 0.24, len(parts))
                for xs in (-pre, post):
                    far = np.abs(xs) > CLIP
                    cx.scatter(xs[~far], yj[~far], s=6, color=col, edgecolor=INK, lw=0.25, zorder=4)
                    for xv, yv in zip(xs[far], yj[far]):
                        edge = np.sign(xv) * CLIP
                        cx.scatter([edge], [yv], s=14, marker="<" if xv < 0 else ">", color=col, edgecolor=INK,
                                   lw=0.25, zorder=4)
                        cx.text(edge + (0.12 if xv < 0 else -0.12), yv + 0.32, f"{abs(xv):.1f} s",
                                ha="left" if xv < 0 else "right", va="center", fontsize=5.5, color=INK)
                cx.text(-m["pre"], y - 0.4, f"{m['pre']:.2f}", ha="center", va="bottom", fontsize=5.8, color=INK)
                cx.text(m["post"], y - 0.4, f"{m['post']:.2f}", ha="center", va="bottom", fontsize=5.8, color=INK)
                lim = [min(max(lim[0], np.nanmax(pre) + 0.3), CLIP + 0.25),
                       min(max(lim[1], np.nanmax(post) + 0.3), CLIP + 0.25)]
            else:
                cx.text(-m["pre"] - 0.06, y, f"{m['pre']:.2f}", ha="right", va="center", fontsize=6.5, color=INK)
                cx.text(m["post"] + 0.06, y, f"{m['post']:.2f}", ha="left", va="center", fontsize=6.5, color=INK)
            yt.append(y)
            yl.append(lab)
        if points:
            names.append((i * 2.8 - 0.75, name))
        else:
            cx.text(-2.35, i * 2.8 - 0.75, name, fontsize=7.5, fontweight="bold", color=INK, va="center")
    for yy, name in names:
        cx.text(-lim[0] + 0.05, yy, name, fontsize=7.5, fontweight="bold", color=INK, va="center")
    cx.axvline(0, color=INK, lw=0.8, ls=":")
    cx.set_yticks(yt)
    cx.set_yticklabels(yl, fontsize=7)
    cx.set_ylim(4.4, -1.3)
    cx.set_xlim(-lim[0], lim[1])
    cx.set_xlabel("time from the anchor (s)\nbars, group means; dots, participants" if points else
                  "time from the anchor (s), group means")
    cx.legend(handles=[Patch(color=INK3, alpha=0.35, label="before or after the fast phase"), Patch(color=INK3, label="fast phase")],
              loc="upper center", bbox_to_anchor=(0.5, -0.42 if points else -0.3), ncol=2, frameon=False, fontsize=6.5)
    _clean(cx)
    cx.tick_params(axis="y", length=0)
    _letter(cx, "c", x=-0.3, y=1.02)
    # d: the automatic times against the manual times of the same participants
    G = A["group"]
    td = A["turn_durations"]
    man_core = {r["subject"]: r["value"] for r in A["core"]["manual"]}
    auto_core = {r["subject"]: r["value"] for r in A["core"]["auto"]}
    both_core = [k for k in auto_core if k in man_core]

    def split(pairs):
        """[(subject, manual, automatic)] -> {(cohort, source): values}"""
        out = {}
        for k, mv, av in pairs:
            coh = "stroke" if k.startswith("stroke_") else "healthy"
            out.setdefault((coh, "manual"), []).append(mv)
            out.setdefault((coh, "auto"), []).append(av)
        return out
    meas = [("first-turn\nduration", split([(r["subject"], r["annotated"], r["detected"]) for r in td]),
             G["td:first_turn_annotated_found"], G["td:first_turn_duration"])]
    for name, lab in (("RiseFirst", "sit-to-stand anchor\nto first-turn anchor"),
                      ("FirstSit", "first-turn anchor\nto stand-to-sit anchor")):
        m, au = A["intervals"][name]["manual"], A["intervals"][name]["auto"]
        meas.append((lab, split([(k, m[k], au[k]) for k in au if k in m]), G[f"iv:{name}:manual_same"], G[f"iv:{name}:auto"]))
    meas.append(("anchor-to-anchor\nTUG time", split([(k, man_core[k], auto_core[k]) for k in both_core]),
                 G["aa:manual_same"], G["aa:auto"]))
    dx = fig.add_subplot(gs[2, :])
    xt, xl = [], []
    for i, (lab, vals, gm, ga) in enumerate(meas):
        x0 = i * 5.2
        for j, (coh, col) in enumerate((("healthy", C_CTRL), ("stroke", C_PAT))):
            for s, (src, filled) in enumerate((("manual", False), ("auto", True))):
                v = np.asarray(vals[(coh, src)], float)
                xx = x0 + j * 2.3 + s * 1.0
                xj = xx + rng.uniform(-0.3, 0.3, len(v))
                dx.scatter(xj, v, s=8, lw=0.7, zorder=2, alpha=0.85,
                           facecolor=col if filled else "none", edgecolor=col)
                dx.plot([xx - 0.36, xx + 0.36], [np.median(v)] * 2, color=INK, lw=1.1, zorder=3)
        pm = "< 0.001" if gm["p"] < 0.001 else f"= {gm['p']:.3f}"
        pa = "< 0.001" if ga["p"] < 0.001 else f"= {ga['p']:.3f}"
        dx.text(x0 + 1.65, 1.01, f"manual p {pm}\nautomatic p {pa}", ha="center", va="bottom", fontsize=6.3, color=INK,
                transform=dx.get_xaxis_transform())
        xt.append(x0 + 1.65)
        xl.append(f"{lab}\n(n = {len(vals[('healthy', 'auto')])} / {len(vals[('stroke', 'auto')])})")
    dx.set_yscale("log")
    dx.set_ylim(0.3, 70)
    dx.set_yticks([0.5, 1, 2, 5, 10, 20, 50])
    dx.set_yticklabels(["0.5", "1", "2", "5", "10", "20", "50"])
    dx.set_xticks(xt)
    dx.set_xticklabels(xl, fontsize=7)
    dx.set_xlim(-0.8, (len(meas) - 1) * 5.2 + 4.1)
    dx.set_ylabel("time (s, log scale)")
    dx.legend(handles=[plt.Line2D([], [], marker="o", ls="none", mfc="none", mec=INK2, ms=4, label="manual annotation"),
                       plt.Line2D([], [], marker="o", ls="none", color=INK2, ms=4, label="automatic phases"),
                       plt.Line2D([], [], marker="o", ls="none", color=C_CTRL, ms=4, label="controls"),
                       plt.Line2D([], [], marker="o", ls="none", color=C_PAT, ms=4, label="patients")],
              loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=4, frameon=False, fontsize=6.5)
    _clean(dx, grid_y=True)
    _letter(dx, "d", x=-0.07, y=1.06)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{out_name}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def _patient_panel(ax, C, key, label, chan, xlim, side_lines=None, window=True, ylim_core=False):
    """One patient (orange) against the control band and the control mean, anchored whole-recording curves;
    side_lines draws the two knees of the patient against the band of the controls' single knees. ylim_core sets the
    y range from the control mean and the patient only (the band may leave the panel)."""
    h = int(round(C["half_window_s"] * FPS))
    t = (np.arange(2 * h + 1) - h) / FPS
    ctrl = [v for (k, lab), v in C["curves"].items() if lab == label and v["cohort"] == "healthy"]
    if side_lines:
        rows = [v["channels"][c] for v in ctrl for c in ("kneeL", "kneeR")]
    else:
        rows = [v["channels"][chan] for v in ctrl]
    lo, mean, hi = _band(rows)
    ax.fill_between(t, lo, hi, color=C_BAND, lw=0)
    ax.plot(t, mean, color=C_CTRL, lw=1.0)
    arrays = [mean] if ylim_core else [lo, hi]
    cur = C["curves"].get((key, label))
    if cur is not None:
        if window:
            a = cur["anchor_f"]
            ax.axvspan((cur["start_f"] - a) / FPS, (cur["end_f"] - 1 - a) / FPS, color="#efeeea", lw=0, zorder=0)
        if side_lines:
            for chn, ls, col, _ in side_lines:
                ax.plot(t, cur["channels"][chn], color=col, lw=1.3, ls=ls)
                arrays.append(cur["channels"][chn])
        else:
            ax.plot(t, cur["channels"][chan], color=C_PAT, lw=1.3)
            arrays.append(cur["channels"][chan])
    ax.axvline(0, color=INK2, ls=":", lw=0.8)
    if chan in ("pelvis_v_up", "leanLR", "shoulder_headvel"):
        ax.axhline(0, color=INK3, lw=0.5)
    ax.set_xlim(*xlim)
    _ylim_from(ax, t, xlim, arrays, pad=0.15 if ylim_core else 0.08)
    _clean(ax)


def _case_legend(fig, sides, y, loc="lower center", extra=()):
    (_, ls0, col0, lab0), (_, ls1, col1, lab1) = sides
    hd = [Patch(color=C_BAND, label="controls, 2.5th to 97.5th percentile"),
          plt.Line2D([], [], color=C_CTRL, lw=1.0, label="controls, mean"),
          plt.Line2D([], [], color=col0, ls=ls0, lw=1.3, label=f"patient (knee panels: {lab0})"),
          plt.Line2D([], [], color=col1, ls=ls1, lw=1.3, label=f"patient, {lab1}"),
          Patch(color="#efeeea", label="annotated phase of the patient")] + list(extra)
    fig.legend(handles=hd, loc=loc, bbox_to_anchor=(0.5, y), ncol=4, frameon=False, fontsize=6.8,
               handlelength=1.6, columnspacing=1.2)


def figure_case(pid):
    """Figs. 4 and 5: one patient against the controls. a, the six phase durations of the patient against the control
    medians; b, sit-to-stand and c, stand-to-sit (vertical pelvis velocity, the paretic and the non-paretic knee, forward
    and lateral trunk lean); d, the two turns (heading velocity and cumulative rotation). Curves are anchored at the
    peak vertical pelvis velocity (transitions) or the peak heading velocity (turns)."""
    C = _anchored()
    D = _tab("phase_durations.json")
    P = _tab("deviation_profile.json")
    key = f"stroke_patient{pid:03d}"
    lesion = tc.LESION_SIDE[f"patient{pid:03d}"]
    paretic = tc.PARETIC_SIDE[lesion]
    other = "left" if paretic == "right" else "right"
    knee = {"right": "kneeR", "left": "kneeL"}
    sides = [(knee[paretic], "-", C_PAT, f"{paretic} knee (paretic)"), (knee[other], "--", INK2, f"{other} knee (non-paretic)")]
    fig = plt.figure(figsize=(7.2, 8.7))
    gs = fig.add_gridspec(4, 4, height_ratios=[0.42, 1, 1, 1], hspace=0.78, wspace=0.42)
    # a: durations
    ax = fig.add_subplot(gs[0, :])
    ctrl = [s for s in D["subjects"].values() if s["cohort"] == "healthy"]
    bars = [(f"patient {pid}", [D["subjects"][key][p] for p in TUG_PHASES]),
            ("controls, median", [float(np.median([s[p] for s in ctrl if s[p] is not None])) for p in TUG_PHASES])]
    for j, (lab, ds) in enumerate(bars):
        left = 0.0
        for p, w in zip(TUG_PHASES, ds):
            ax.barh(j, w, left=left, height=0.62, color=C_PHASE[p], edgecolor="white", lw=1.0)
            left += w
        ax.text(left + 0.25, j, f"{left:.1f} s", va="center", fontsize=7, color=INK)
    ax.set_yticks([0, 1])
    ax.set_yticklabels([b[0] for b in bars])
    ax.invert_yaxis()
    ax.set_xlabel("time in the six annotated phases (s)", fontsize=7.5)
    ax.set_xlim(0, max(sum(b[1]) for b in bars) * 1.12)
    ax.legend(handles=[Patch(color=C_PHASE[p], label=PH_LABEL[p]) for p in TUG_PHASES], ncol=6, fontsize=6.5,
              loc="lower left", bbox_to_anchor=(0.0, 1.0), frameon=False, handlelength=1.0, columnspacing=0.9)
    _clean(ax)
    ax.tick_params(axis="y", length=0)
    _letter(ax, "a", x=-0.1, y=1.15)
    fig.text(0.98, 0.985, f"Patient {pid}: {lesion}, paretic side {paretic}, stopwatch TUG time "
             f"{D['subjects'][key]['tug']:.1f} s; phases and anchors from the manual annotation", ha="right", va="top",
             fontsize=7.5, color=INK)
    # knee timing (inside the annotated phase): rise, anchor to 90 % knee extension; sit-down, 10 % knee flexion to anchor
    prof, ref = P["profiles"][key], P["reference"]
    knee_t = {"sit2stand#2": (prof.get("rise_knee_t90"), ref["rise_knee_t90"]["median"]),
              "stand2sit#3": (None if prof.get("sitdown_knee_lead10") is None else -prof["sitdown_knee_lead10"],
                              -ref["sitdown_knee_lead10"]["median"])}
    # b, c: the transitions; d: the turns
    rows = [("b", "sit-to-stand", [("sit2stand#2", "pelvis_v_up", "vertical pelvis velocity (m/s)", None),
                                   ("sit2stand#2", "knee", "knee angle (deg)", sides),
                                   ("sit2stand#2", "leanAP", "forward trunk lean (deg)", None),
                                   ("sit2stand#2", "leanLR", "lateral trunk lean (deg, + right)", None)], CASE_XLIM),
            ("c", "stand-to-sit", [("stand2sit#3", "pelvis_v_up", "vertical pelvis velocity (m/s)", None),
                                   ("stand2sit#3", "knee", "knee angle (deg)", sides),
                                   ("stand2sit#3", "leanAP", "forward trunk lean (deg)", None),
                                   ("stand2sit#3", "leanLR", "lateral trunk lean (deg, + right)", None)], CASE_XLIM),
            ("d", "turns", [("turn#2", "shoulder_headvel", "first turn: heading velocity (deg/s)", None),
                            ("turn#2", "shoulder_rot", "first turn: rotation (deg)", None),
                            ("turn#3", "shoulder_headvel", "second turn: heading velocity (deg/s)", None),
                            ("turn#3", "shoulder_rot", "second turn: rotation (deg)", None)], TURN_XLIM)]
    for r, (letter, name, panels, xlim) in enumerate(rows, start=1):
        for c, (label, chan, title, sl) in enumerate(panels):
            bx = fig.add_subplot(gs[r, c])
            _patient_panel(bx, C, key, label, chan, xlim, side_lines=sl, ylim_core=(chan == "shoulder_headvel"))
            if chan == "knee" and label in knee_t:
                y0, y1 = bx.get_ylim()
                for tv, col in zip(knee_t[label], (C_PAT, C_CTRL)):
                    if tv is not None:
                        bx.plot([tv], [y1 - 0.05 * (y1 - y0)], marker="v", ms=4.5, color=col, mec="white", mew=0.5,
                                ls="none", zorder=6)
            bx.set_title(title, fontsize=6.8, pad=3)
            bx.tick_params(labelsize=6.5)
            bx.set_xlabel("time from the anchor (s)", fontsize=6.5, labelpad=1)
            if c == 0:
                _letter(bx, letter, x=-0.42, y=1.18)
                bx.text(-0.22, 1.18, name, transform=bx.transAxes, fontsize=8, va="bottom", color=INK)
    _case_legend(fig, sides, 0.0, extra=[
        plt.Line2D([], [], marker="v", ls="none", color=C_PAT, mec="white", ms=5, label="knee timing, patient"),
        plt.Line2D([], [], marker="v", ls="none", color=C_CTRL, mec="white", ms=5, label="knee timing, control median")])
    fig.subplots_adjust(left=0.08, right=0.98, top=0.93, bottom=0.09)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_case_patient{pid:02d}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


PROFILE_SHORT = {"rise_peak_v": "peak velocity", "rise_fast": "fast phase", "rise_knee_t90": "knee extension time",
                 "rise_max_leanAP": "forward lean", "rise_leanLR_mean": "lateral lean", "rise_min_hip": "min. hip angle",
                 "rise_min_knee": "min. knee angle", "rise_knee_R_minus_L": "knee, right − left",
                 "sitdown_peak_v": "peak velocity", "sitdown_fast": "fast phase", "sitdown_knee_lead10": "knee flexion lead",
                 "sitdown_max_leanAP": "forward lean", "sitdown_leanLR_mean": "lateral lean",
                 "sitdown_min_hip": "min. hip angle", "sitdown_min_knee": "min. knee angle",
                 "sitdown_knee_R_minus_L": "knee, right − left",
                 "turn1_peak_headvel": "first turn", "turn2_peak_headvel": "second turn"}
PROFILE_GROUP = {"duration": "phase durations", "sit-to-stand": "sit-to-stand", "stand-to-sit": "stand-to-sit",
                 "first turn": "turns: peak\nheading velocity", "second turn": "turns: peak\nheading velocity"}


def figure_deviation_profile():
    """Fig. 6: the deviation profile of the 17 patients (robust z-scores against the controls), rows in the order of
    the stopwatch TUG time, the two case patients and the four patients with nearly the same TUG time marked."""
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    P = _tab("deviation_profile.json")
    cols, rows = P["columns"], P["rows"]
    Z = np.array([[np.nan if r["z"][c["key"]] is None else r["z"][c["key"]] for c in cols] for r in rows])
    cmap = LinearSegmentedColormap.from_list("dev", ["#184f95", "#3987e5", "#f0efec", "#e66767", "#a52626"])
    cmap.set_bad("#d9d8d4")
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    im = ax.imshow(np.clip(Z, -6, 6), cmap=cmap, norm=TwoSlopeNorm(0, -6, 6), aspect="auto", interpolation="nearest")
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            z = Z[i, j]
            if np.isfinite(z) and abs(z) > 2:           # the deviations counted in the Results (|z| > 2)
                ax.text(j, i, f"{z:.0f}" if abs(z) >= 10 else f"{z:.1f}", ha="center", va="center", fontsize=5.2,
                        color="white" if abs(z) >= 4 else INK)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([PROFILE_SHORT.get(c["key"], c["name"].lower()) for c in cols], rotation=50, ha="right", fontsize=6.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"patient {r['patient']}  ({r['tug']:.1f} s)" for r in rows], fontsize=6.8)
    for tl, r in zip(ax.get_yticklabels(), rows):
        if r["patient"] in P["cases"]:
            tl.set_fontweight("bold")
    groups = []
    for j, c in enumerate(cols):
        g = PROFILE_GROUP[c["group"]]
        if not groups or groups[-1][0] != g:
            groups.append([g, j, j])
        else:
            groups[-1][2] = j
    for g, a, b in groups:
        ax.text((a + b) / 2, -1.05, g, ha="center", va="bottom", fontsize=7 if "\n" not in g else 6.3, color=INK)
        ax.plot([a - 0.4, b + 0.4], [-0.8, -0.8], color=INK2, lw=0.8, clip_on=False)
        if a > 0:
            ax.axvline(a - 0.5, color="white", lw=2.0)
    order = sorted(range(len(rows)), key=lambda i: rows[i]["tug"])
    tugs = [rows[i]["tug"] for i in order]
    best = min(range(len(tugs) - 3), key=lambda i: tugs[i + 3] - tugs[i])
    idx = order[best:best + 4]
    y0, y1 = min(idx) - 0.45, max(idx) + 0.45
    xr = len(cols) - 0.35
    ax.plot([xr, xr + 0.25, xr + 0.25, xr], [y0, y0, y1, y1], color=INK, lw=0.8, clip_on=False)
    ax.text(xr + 0.4, (y0 + y1) / 2, "nearly the same\nTUG time", va="center", fontsize=6.5, color=INK)
    ax.set_xlim(-0.5, len(cols) - 0.5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.17)
    cb.set_label("robust z-score against the controls", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_deviation_profile.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure_sheets(rows_per_page=9):
    """Supplementary: every patient against the control band, one row per patient, sit-to-stand and stand-to-sit;
    knees: right solid, left dashed (the participant's own sides)."""
    C = _anchored()
    keys = sorted({k for (k, lab), v in C["curves"].items() if v["cohort"] == "stroke"})
    knees = [("kneeR", "-", C_PAT, "right knee"), ("kneeL", "--", INK2, "left knee")]
    for label, tag, name in (("sit2stand#2", "s2s", "Sit-to-stand"), ("stand2sit#3", "st2s", "Stand-to-sit")):
        pages = [keys[i:i + rows_per_page] for i in range(0, len(keys), rows_per_page)]
        for pi, page in enumerate(pages, 1):
            fig, axes = plt.subplots(len(page), 4, figsize=(7.2, 1.2 * len(page) + 0.9), squeeze=False)
            for r, key in enumerate(page):
                pid = int(key[-3:])
                les = tc.LESION.get(f"patient{pid:03d}", {}).get("label")     # every patient (patient sheet)
                lab = f"patient {pid}" + (f"\n({les})" if les else "")
                panels = [("pelvis_v_up", "vertical pelvis velocity (m/s)", None), ("knee", "knee angle (deg)", knees),
                          ("leanAP", "forward trunk lean (deg)", None), ("leanLR", "lateral trunk lean (deg, + right)", None)]
                for c, (chan, ylab, sl) in enumerate(panels):
                    ax = axes[r, c]
                    _patient_panel(ax, C, key, label, chan, CASE_XLIM, side_lines=sl)
                    ax.tick_params(labelsize=6)
                    if r == 0:
                        ax.set_title(ylab, fontsize=7)
                    if c == 0:
                        ax.set_ylabel(lab, fontsize=7)
                    if r < len(page) - 1:
                        ax.set_xticklabels([])
            fig.supxlabel(f"{name}: time from the anchor (s)", fontsize=7.5)
            _case_legend(fig, knees, 1.0, loc="upper center")
            fig.tight_layout(rect=(0, 0.01, 1, 0.95), h_pad=0.6)
            for ext in ("pdf", "png"):
                fig.savefig(os.path.join(OUT, f"fig_sheets_{tag}_p{pi}.{ext}"), dpi=200)
            plt.close(fig)


def revised_figures():
    figure_overview_timeline()
    figure_auto_vs_manual()
    figure_phase_durations()
    for pid in (4, 10):
        figure_case(pid)
    figure_deviation_profile()
    figure_sheets()


if __name__ == "__main__":
    if "--points-preview" in sys.argv:     # Fig. 3 with each participant's points (2026-10-27): only writes
        configure()                        # fig_phase_durations_points.{pdf,png}; no other figure is touched
        figure_phase_durations(points=True, out_name="fig_phase_durations_points")
        sys.exit(0)
    if "--revised-only" in sys.argv:       # the figures of the revised manuscript only (development shortcut)
        configure()
        revised_figures()
        sys.exit(0)
    view = sys.argv[sys.argv.index("--view") + 1] if "--view" in sys.argv else "chd"
    vertical = sys.argv[sys.argv.index("--vertical") + 1] if "--vertical" in sys.argv else "imu"
    configure(view, vertical)
    print(f"view: {VIEW}, vertical: {VERTICAL} -> {OUT}")
    if (view, vertical) == ("chd", "imu"):
        figure_timeline()            # prediction timelines: independent of the kinematic setting, written once
    figure_transitions()
    figure_turn()
    figure_agreement()
    figure_anchor_offset()
    figure_turn_extent()
    figure_cases()
    figure_cases_all()
    figure_lean_lr()
    if (view, vertical) == ("chd", "imu"):
        revised_figures()            # the revised manuscript (2026-10-12): Fig. 1b, Figs. 2 to 6, supplementary sheets
    for f in sorted(os.listdir(OUT)):
        if os.path.isfile(os.path.join(OUT, f)):
            print("  ", f, os.path.getsize(os.path.join(OUT, f)))
