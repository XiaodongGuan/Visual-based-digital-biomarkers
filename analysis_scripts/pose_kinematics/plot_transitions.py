"""Figures for the transition biomarkers (jobs 1 & 3 of the v2 plan).

Reads `transitions_extracted.pkl` (schema: briefs/PKL_SCHEMA.md) and writes

    plots/<mode>/<family>_<source>.png     one figure per alignment mode x family x source
    plots/overview/<family>_gt.png         the 6 modes side by side, #1 events, channel 1
    plots/anchor_polarity.json             the peak/dent vote, keyed
                                           <mode>|<source>|<family>|<group>|<channel>

Layout: rows = chronological ordinal k (union of ordinals that have n >= 3 subjects
in any column), columns = `stand2sit ch1|ch2 | sit2stand ch1|ch2` and, for source
`gt`, `turn ch1|ch2` as well.  Single-channel families get one column per class.
Turn-specific families (headvel, rot, torsion, curvature) are drawn for source
`gt` only and only for the turn columns.

Style follows the legacy figures: blue = healthy control, red = stroke, per-cohort
mean lines (navy / darkred), dpi 110.

Axis ranges are robust to outliers: peak-anchored panels are limited to the x range
where at least MIN_SUBJECTS curves contribute (+5 % pad), and each figure shares
y-limits taken from the 1st-99th percentile of every plotted sample (+8 % pad, never
tighter than the cohort mean lines). Individual traces may run off the panel.

    python plot_transitions.py [--pkl PATH] [--outdir DIR] [--modes m1,m2] \
                              [--families f1,f2] [--sources gt,rule,ntu] [--no-overview]
"""
import argparse
import json
import os
import pickle
import sys
import time
from collections import defaultdict

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import alignment  # noqa: E402
from alignment import MODES, MIN_SUBJECTS, align_panel  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PKL = os.path.join(HERE, "transitions_extracted.pkl")
DPI = 110

# cohort -> (curve colour, mean colour, alpha, linewidth)
STYLE = {"healthy": ("tab:blue", "navy", 0.15, 0.7),
         "stroke": ("tab:red", "darkred", 0.65, 1.2)}
COHORTS = ("healthy", "stroke")

CLASSES_ALL = ("stand2sit", "sit2stand", "turn")
PRED_CLASSES = ("stand2sit", "sit2stand")

# family -> (channels, panel suffixes, ylabel, signed?, turn_only?)
FAMILIES = {
    "hip":             (("hipL", "hipR"), ("L", "R"), "hip angle (deg)", False, False),
    "knee":            (("kneeL", "kneeR"), ("L", "R"), "knee angle (deg)", False, False),
    "lean":            (("leanAP", "leanLR"), ("AP", "LR"),
                        "paper lean (deg, +fwd / +right)", True, False),
    "nbLean":          (("nbLeanAP", "nbLeanLR"), ("AP", "LR"),
                        "notebook lean (deg)", True, False),
    "nbLeanTotal":     (("nbLeanTotal",), ("total",), "notebook total lean (deg)", False, False),
    "pelvis_v":        (("pelvis_v_up",), ("up",),
                        "pelvis vertical velocity (m/s)", True, False),
    "pelvis_h_rel":    (("pelvis_h_rel",), ("rel",),
                        "pelvis height rel. to start (mm)", True, False),
    "trunk_com_speed": (("trunk_com_speed",), ("speed",), "trunk COM speed (m/s)", False, False),
    "headvel":         (("shoulder_headvel", "hip_headvel"), ("shoulder", "hip"),
                        "heading velocity (deg/s)", True, True),
    "rot":             (("shoulder_rot", "hip_rot"), ("shoulder", "hip"),
                        "cumulative rotation (deg)", True, True),
    "torsion":         (("shoulder_hip_torsion",), ("shoulder-hip",), "torsion (deg)", True, True),
    "foot_sep":        (("foot_sep_LR", "foot_sep_AP"), ("LR", "AP"),
                        "foot separation (mm)", True, False),
    "curvature":       (("pelvis_path_curv",), ("curv",),
                        "pelvis path curvature (1/mm)", False, True),
    "progress_pct":    (("vert_progress_pct",), ("%",), "vertical progress (%)", False, False),
}


# --------------------------------------------------------------------------- #
# pkl handling
# --------------------------------------------------------------------------- #
def load_pkl(path):
    with open(path, "rb") as f:
        d = pickle.load(f)
    if "meta" not in d or "events" not in d:
        raise SystemExit(
            f"{path} is not the v2 schema (no 'meta'/'events' key) — "
            "it is probably the legacy v1 pickle. See briefs/PKL_SCHEMA.md.")
    return d


def classes_for(source, turn_only):
    if turn_only:
        return ("turn",) if source == "gt" else ()
    return CLASSES_ALL if source == "gt" else PRED_CLASSES


def panel_columns(source, family):
    """[(cls, channel, suffix)] in `stand2sit ch1|ch2, sit2stand ch1|ch2, turn ch1|ch2` order."""
    chans, sufs, _, _, turn_only = FAMILIES[family]
    return [(cls, ch, sf) for cls in classes_for(source, turn_only)
            for ch, sf in zip(chans, sufs)]


def row_ordinals(events_src, cols, max_k=12):
    """Union of ordinals with n >= MIN_SUBJECTS in any column, chronological."""
    ks = []
    for k in range(1, max_k + 1):
        if any(len(events_src.get(f"{cls}#{k}", {})) >= MIN_SUBJECTS for cls, _, _ in cols):
            ks.append(k)
    return ks


def panel_title(source, label, gt_name_of, suffix, polarity=None):
    gt = gt_name_of.get(label)
    head = f"{label} ({gt})" if (source == "gt" and gt) else f"{label}"
    t = f"{head}  {suffix}"
    if polarity:
        t += f"   anchor: {polarity}"
    return t


# --------------------------------------------------------------------------- #
# one panel
# --------------------------------------------------------------------------- #
EMPTY = {"polarity": None, "agreement": None, "samples": None, "mean_range": None}


def draw_panel(ax, items, cohort_of, mode, channel, cls, fps, signed, ylab=None):
    """Draw one panel.

    Returns {"polarity", "agreement", "samples", "mean_range"} — `samples` are the
    finite plotted values and `mean_range` the (min, max) of the cohort mean lines,
    which the caller pools per figure to pick robust shared y-limits.
    """
    n = len(items)
    if n < MIN_SUBJECTS:
        # NB: never set_yticks([]) here — with sharey the tick locator is shared, so
        # blanking an empty panel would blank the whole figure's y axis.
        ax.tick_params(labelleft=False, labelbottom=False, length=0)
        ax.text(0.5, 0.5, f"n={n}", ha="center", va="center",
                transform=ax.transAxes, fontsize=8, color="grey")
        return dict(EMPTY)

    res = align_panel(items, cohort_of, mode, channel, cls, fps=fps)
    if signed:
        ax.axhline(0, color="grey", lw=0.8, ls=":")
    samples = []
    for key, (x, y) in res["series"].items():
        col, _, alpha, lw = STYLE.get(cohort_of.get(key, "healthy"), STYLE["healthy"])
        ax.plot(x, y, color=col, alpha=alpha, lw=lw)
        samples.append(np.asarray(y, dtype=np.float64))
    mlo, mhi = np.inf, -np.inf
    for coh in COHORTS:
        if coh not in res["means"]:
            continue
        x, m, nc = res["means"][coh]
        if not np.isfinite(m).any():
            continue
        ax.plot(x, m, color=STYLE[coh][1], lw=2, label=f"{coh} (n={nc})")
        mlo = min(mlo, float(np.nanmin(m)))
        mhi = max(mhi, float(np.nanmax(m)))
    if res["vline"] is not None:
        ax.axvline(res["vline"], color="k", lw=1.0, ls=":")
    if res.get("xlim"):
        ax.set_xlim(*res["xlim"])
    if ax.get_legend_handles_labels()[1]:
        ax.legend(fontsize=6)
    ax.set_xlabel(res["xlabel"], fontsize=8)
    if ylab:
        ax.set_ylabel(ylab, fontsize=9)
    ax.tick_params(labelsize=7)
    v = np.concatenate(samples) if samples else np.zeros(0)
    return {"polarity": res["polarity"], "agreement": res["agreement"],
            "samples": v[np.isfinite(v)],
            "mean_range": (mlo, mhi) if mhi >= mlo else None}


def robust_ylim(panels, lo_pct=1.0, hi_pct=99.0, pad_frac=0.08):
    """Shared y-limits from the 1st-99th percentile of every plotted sample.

    A single spike (one stroke pelvis_v_up trace at -4 m/s) otherwise flattens the
    whole figure. The window is never tighter than the cohort mean lines, so no mean
    is ever clipped.
    """
    vals = [p["samples"] for p in panels if p.get("samples") is not None
            and len(p["samples"])]
    if not vals:
        return None
    v = np.concatenate(vals)
    lo, hi = (float(x) for x in np.percentile(v, [lo_pct, hi_pct]))
    for p in panels:
        mr = p.get("mean_range")
        if mr:
            lo, hi = min(lo, mr[0]), max(hi, mr[1])
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return None
    if hi <= lo:
        lo, hi = float(v.min()), float(v.max())
        if hi <= lo:
            hi = lo + 1.0
    pad = pad_frac * (hi - lo)
    return lo - pad, hi + pad


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
def figure_for(d, source, family, mode, outdir, polarity_log):
    events_src = d["events"].get(source, {})
    cohort_of, fps = d["cohort_of"], float(d["meta"].get("fps", 30.0))
    gt_name_of = d["meta"].get("gt_name_of", {})
    _, _, ylab, signed, _ = FAMILIES[family]

    cols = panel_columns(source, family)
    if not cols:
        return None
    ks = row_ordinals(events_src, cols)
    if not ks:
        return None

    fig, axes = plt.subplots(len(ks), len(cols),
                             figsize=(4.75 * len(cols), 2.7 * len(ks)),
                             squeeze=False, sharey=True)
    drawn = []
    for ri, k in enumerate(ks):
        for ci, (cls, ch, sf) in enumerate(cols):
            label = f"{cls}#{k}"
            items = events_src.get(label, {})
            ax = axes[ri][ci]
            r = draw_panel(ax, items, cohort_of, mode, ch, cls, fps, signed,
                           ylab=ylab if ci == 0 else None)
            drawn.append(r)
            pol, agr = r["polarity"], r["agreement"]
            if pol is not None and mode in alignment.OWN_MODES:
                polarity_log[f"{mode}|{source}|{family}|{label}|{ch}"] = {
                    "polarity": pol, "agreement": round(float(agr), 3),
                    "n": len(items), "source": source}
            ax.set_title(panel_title(source, label, gt_name_of, sf,
                                     pol if mode in alignment.OWN_MODES else None),
                         fontsize=9)
    yl = robust_ylim(drawn)          # sharey=True -> one call sets the whole figure
    if yl:
        axes[0][0].set_ylim(*yl)

    colspec = ", ".join(f"{cls} {sf}" for cls, _, sf in cols)
    fig.suptitle(f"{family} — {source.upper()} intervals — alignment: {mode} — "
                 f"cols: {colspec}; rows chronological; "
                 f"blue=healthy control, red=stroke", y=1.0)
    fig.tight_layout()
    sub = os.path.join(outdir, mode)
    os.makedirs(sub, exist_ok=True)
    path = os.path.join(sub, f"{family}_{source}.png")
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def overview_for(d, family, outdir, polarity_log, modes=MODES):
    """plots/overview/<family>_gt.png: the 6 modes (cols) for the #1 events (rows)."""
    events_src = d["events"].get("gt", {})
    cohort_of, fps = d["cohort_of"], float(d["meta"].get("fps", 30.0))
    gt_name_of = d["meta"].get("gt_name_of", {})
    chans, sufs, ylab, signed, turn_only = FAMILIES[family]
    ch, sf = chans[0], sufs[0]
    # turn-only families have nothing to show on the sit/stand columns
    row_labels = ["turn#1", "turn#2"] if turn_only else ["stand2sit#1", "sit2stand#1"]
    row_labels = [l for l in row_labels if len(events_src.get(l, {})) >= MIN_SUBJECTS]
    if not row_labels:
        return None

    fig, axes = plt.subplots(len(row_labels), len(modes),
                             figsize=(3.6 * len(modes), 2.9 * len(row_labels)),
                             squeeze=False, sharey="row")
    for ri, label in enumerate(row_labels):
        cls = label.split("#")[0]
        items = events_src.get(label, {})
        drawn = []
        for ci, mode in enumerate(modes):
            ax = axes[ri][ci]
            r = draw_panel(ax, items, cohort_of, mode, ch, cls, fps, signed,
                           ylab=ylab if ci == 0 else None)
            drawn.append(r)
            pol, agr = r["polarity"], r["agreement"]
            if pol is not None and mode in alignment.OWN_MODES:
                polarity_log[f"{mode}|gt|{family}|{label}|{ch}"] = {
                    "polarity": pol, "agreement": round(float(agr), 3),
                    "n": len(items), "source": "gt"}
            head = panel_title("gt", label, gt_name_of, sf,
                               pol if mode in alignment.OWN_MODES else None)
            ax.set_title(f"{mode}\n{head}", fontsize=8)
        yl = robust_ylim(drawn)      # sharey="row" -> one call sets this row
        if yl:
            axes[ri][0].set_ylim(*yl)
    fig.suptitle(f"{family} ({ch}) — GT intervals — 6 alignment modes side by side; "
                 f"rows chronological; blue=healthy control, red=stroke", y=1.0)
    fig.tight_layout()
    sub = os.path.join(outdir, "overview")
    os.makedirs(sub, exist_ok=True)
    path = os.path.join(sub, f"{family}_gt.png")
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pkl", default=DEFAULT_PKL)
    ap.add_argument("--outdir", default=os.path.join(HERE, "plots"))
    ap.add_argument("--modes", default=",".join(MODES),
                    help=f"comma-separated subset of {','.join(MODES)}")
    ap.add_argument("--families", default=",".join(FAMILIES),
                    help=f"comma-separated subset of {','.join(FAMILIES)}")
    ap.add_argument("--sources", default="gt,rule,ntu")
    ap.add_argument("--no-overview", action="store_true")
    args = ap.parse_args(argv)

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    families = [f.strip() for f in args.families.split(",") if f.strip()]
    sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    bad = [m for m in modes if m not in MODES] + [f for f in families if f not in FAMILIES]
    if bad:
        raise SystemExit(f"unknown mode/family: {bad}")

    d = load_pkl(args.pkl)
    sources = [s for s in sources if s in d["events"]]
    os.makedirs(args.outdir, exist_ok=True)
    print(f"pkl: {args.pkl}  ({len(d['cohort_of'])} subjects, "
          f"sources {sorted(d['events'])}, generated {d['meta'].get('generated')})")
    for src in sources:
        counts = {g: len(v) for g, v in sorted(d["events"][src].items())}
        print(f"  {src:4s}: " + ", ".join(f"{g} n={n}" for g, n in counts.items()))

    polarity_log = {}
    t0 = time.time()
    n_written = 0
    for mode in modes:
        for family in families:
            for src in sources:
                p = figure_for(d, src, family, mode, args.outdir, polarity_log)
                if p:
                    n_written += 1
                    print(f"  wrote {os.path.relpath(p, HERE)}  "
                          f"[{time.time() - t0:.0f}s]")
    if not args.no_overview and "gt" in sources:
        for family in families:
            p = overview_for(d, family, args.outdir, polarity_log,
                             modes=[m for m in MODES if m in modes] or MODES)
            if p:
                n_written += 1
                print(f"  wrote {os.path.relpath(p, HERE)}  [{time.time() - t0:.0f}s]")

    jp = os.path.join(args.outdir, "anchor_polarity.json")
    with open(jp, "w") as f:
        json.dump(polarity_log, f, indent=1, sort_keys=True)
    print(f"  wrote {os.path.relpath(jp, HERE)} ({len(polarity_log)} decisions)")

    by_pol = defaultdict(int)
    for v in polarity_log.values():
        by_pol[v["polarity"]] += 1
    print(f"\n{n_written} figures in {time.time() - t0:.1f}s; "
          f"anchor polarities: {dict(by_pol)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
