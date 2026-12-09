#!/usr/bin/env python
"""Extra analyses of 2026-12-01, task 3b: the biomarkers against the stopwatch TUG time. EXPLORATORY; nothing here
feeds tables/numbers.tex or any existing table.

Measures: the 24 biomarkers of the deviation profile (tables/deviation_profile.json 'profiles': manual phases, raw
values, the same per-participant values as Fig. 6), the four step measures of Supplementary Table 5 (manual walk
windows, mean of the two walks; tables/gait_quick_check.json) and the swing measures of
reports/extra_gait_swing_2026-12-01.json (manual windows; scripts/checks/extra_gait_swing.py, run first).
Spearman rho with the Fisher-z 95 % CI (make_tables._spearman_ci) against the stopwatch time, in the 17 patients, in
all 69 and (JSON only) in the 52 controls; Benjamini-Hochberg q within each population over all the measures.

Also: the automatic anchor-to-anchor TUG time (rise anchor to sit-down anchor in the NTU windows; the sum of the
three automatic intervals rise->first turn->second turn->sit-down) against the stopwatch time, Spearman added to the
manuscript's Pearson r (aaAutoSwR*), from tables/auto_vs_manual.json 'core'.

Run on the Linux box (silvertraj): python scripts/checks/biomarker_tug_corr.py
Writes reports/biomarker_tug_corr_2026-12-01.json and reports/extra_2026-12-01/fig_extra_tug_corr.pdf.
"""
import json
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
MT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(MT, "scripts"))
sys.path.insert(0, HERE)
import make_tables as mt  # noqa: E402
from extra_gait_swing import bh, DATE, SWING, OUTDIR, REP  # noqa: E402

GAIT = [(m, name) for m, _, name, _, _ in mt.GAIT]


def main():
    clin = mt._clinical()
    H, S = mt._rosters(clin)
    H, S = sorted(H), sorted(S)
    prof = json.load(open(os.path.join(mt.OUT, "deviation_profile.json")))
    cols = [(c["key"], f"{c['name']} ({c['group']})" if c["group"] != "duration" else f"{c['name']} duration")
            for c in prof["columns"]]
    assert len(cols) == 24
    G = json.load(open(os.path.join(mt.OUT, "gait_quick_check.json")))
    side = [r for r in G["rows"] if r["view"] == "chd"]
    gait = {m: mt._gait_per_subject(side, "manual", m) for m, _ in GAIT}
    sw = json.load(open(os.path.join(REP, f"extra_gait_swing_{DATE}.json")))["participants"]["chd:manual"]
    measures = ([(k, n, "biomarker") for k, n in cols] + [(m, n, "step") for m, n in GAIT]
                + [(m, n, "swing") for m, n, *_ in SWING])

    def val(k, m, kind):
        if kind == "biomarker":
            return prof["profiles"][k].get(m)
        if kind == "step":
            return gait[m].get(k)
        return sw.get(k, {}).get(m)
    out = dict(note=__doc__.strip(), measures=[dict(key=m, name=n, kind=t) for m, n, t in measures], corr={})
    for pop, ks0 in (("patients", S), ("all", H + S), ("controls", H)):
        block = {}
        for m, _, kind in measures:
            ks = [k for k in ks0 if val(k, m, kind) is not None and np.isfinite(val(k, m, kind))]
            block[m] = mt._spearman_ci([val(k, m, kind) for k in ks], [clin[k]["tug"] for k in ks])
            assert (block[m]["p"] < 0.05) == (block[m]["lo"] > 0 or block[m]["hi"] < 0) or pop == "controls", (pop, m)
        for m, q in zip(block, bh([block[m]["p"] for m in block])):
            block[m]["q"] = float(q)
        out["corr"][pop] = block
    # automatic anchor-to-anchor time against the stopwatch
    av = json.load(open(os.path.join(mt.OUT, "auto_vs_manual.json")))
    core = {r["subject"]: r for r in av["core"]["auto"]}
    iv = av["intervals"]
    parts = ("RiseFirst", "FirstSecond", "SecondSit")
    full = set()
    for k, r in core.items():          # where all four anchors were found, it is the sum of the three automatic intervals
        assert abs(iv["RiseSit"]["auto"][k] - r["value"]) < 1e-6
        if all(k in iv[p]["auto"] for p in parts):
            assert abs(sum(iv[p]["auto"][k] for p in parts) - r["value"]) < 1e-6
            full.add(k)
    aa = {}
    for sub, keep in (("rise_sit", set(core)), ("all_four_anchors", full)):
        for pop, coh in (("all", None), ("controls", "healthy"), ("patients", "stroke")):
            rs = [r for k, r in core.items() if k in keep and r["stopwatch"] and (coh is None or r["cohort"] == coh)]
            x, y = [r["value"] for r in rs], [r["stopwatch"] for r in rs]
            aa[f"{sub}:{pop}"] = dict(**mt._spearman_ci(x, y), pearson=float(stats.pearsonr(x, y)[0]),
                                      mean_diff=float(np.mean(np.subtract(y, x))))
    aa["n_roster"] = dict(controls=len(H), patients=len(S))
    aa["n_partial"] = {p: dict(controls=sum(k in iv[p]["auto"] for k in H), patients=sum(k in iv[p]["auto"] for k in S))
                       for p in parts + ("RiseSit",)}
    out["anchor_to_anchor_auto"] = aa
    # beyond the brief, for the recommendation only (JSON, no table): (a) the same measures against the Tinetti
    # balance and gait scores in the patients; (b) the patients near the Tinetti gait ceiling (>= 10 of 12) and
    # their number of deviating biomarkers (|z| > 2, Fig. 6) against the controls' leave-one-out counts
    sc = mt._patient_scores()
    tin = {}
    for c in ("tin_gait", "tin_bal"):
        block = {}
        for m, _, kind in measures:
            ks = [k for k in S if val(k, m, kind) is not None and np.isfinite(val(k, m, kind))]
            block[m] = mt._spearman_ci([val(k, m, kind) for k in ks], [sc[k][c] for k in ks])
        for m, q in zip(block, bh([block[m]["p"] for m in block])):
            block[m]["q"] = float(q)
        tin[c] = block
    out["corr_tinetti_patients"] = tin
    ndev = {f"stroke_patient{r['patient']:03d}": r["n_abs_z_gt2"] for r in prof["rows"]}
    loo = np.array(list(prof["controls_leave_one_out"].values()))
    hi_ = sorted(k for k in S if sc[k]["tin_gait"] >= 10)
    out["tinetti_ceiling"] = dict(
        patients=[dict(patient=int(k[-3:]), tin_gait=sc[k]["tin_gait"], tin_bal=sc[k]["tin_bal"], n_dev=ndev[k],
                       tug=clin[k]["tug"]) for k in hi_],
        controls_loo_n_dev=dict(n=len(loo), median=float(np.median(loo)), p95=float(np.percentile(loo, 95)),
                                max=int(loo.max()), frac_ge5=float(np.mean(loo >= 5))))
    json.dump(mt._jsonable(out), open(os.path.join(REP, f"biomarker_tug_corr_{DATE}.json"), "w"), indent=1)
    figure(out)
    for pop in ("patients", "all", "controls"):
        print(pop)
        for m, n, _ in measures:
            c = out["corr"][pop][m]
            print(f"  {n:48s} rho {c['rho']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}] p {c['p']:.4f} q {c['q']:.4f} n {c['n']}")
    print(json.dumps(aa, indent=1))
    for c in ("tin_gait", "tin_bal"):
        print("patients vs", c)
        for m, n, _ in measures:
            r = out["corr_tinetti_patients"][c][m]
            print(f"  {n:48s} rho {r['rho']:+.2f} p {r['p']:.4f} q {r['q']:.3f}")
    print(json.dumps(out["tinetti_ceiling"]))


def figure(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False})
    ms = out["measures"]
    fig, ax = plt.subplots(figsize=(6.2, 7.5))
    y = np.arange(len(ms))[::-1]
    for off, pop, c in ((-0.18, "all", "0.35"), (0.18, "patients", "#d62728")):
        r = [out["corr"][pop][m["key"]] for m in ms]
        ax.errorbar([x["rho"] for x in r], y + off, xerr=[[x["rho"] - x["lo"] for x in r], [x["hi"] - x["rho"] for x in r]],
                    fmt="o", ms=3, color=c, lw=0.8, label={"all": "All 69", "patients": "17 patients"}[pop])
        for yy, x in zip(y + off, r):
            if x["q"] < 0.05:
                ax.plot(x["hi"] + 0.05, yy, marker="*", color=c, ms=4)
    ax.axvline(0, color="0.5", lw=0.6)
    ax.set_yticks(y, [m["name"] for m in ms])
    ax.set_xlim(-1.05, 1.15)
    ax.set_xlabel("Spearman rho with the stopwatch TUG time (95 % CI; * BH q < 0.05)")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, "fig_extra_tug_corr.pdf"))
    fig.savefig(os.path.join(OUTDIR, "fig_extra_tug_corr.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
