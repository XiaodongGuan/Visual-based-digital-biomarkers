"""The unsupervised check, one biomarker at a time (user, 2026-11-26: "possible to run again using the 24 biomarkers
individually?"). With a single variable, PCA and t-SNE reduce to the variable itself, so each biomarker gets the
one-dimensional counterparts, all fitted without the group labels:

  split     k-means with two clusters on the 69 values (one cut); scored against the groups (adjusted Rand index) and
            read as the patient-side cluster (the one holding the larger share of patients) and the patients left out
  two modes BIC of a one- against a two-component Gaussian mixture (dBIC > 0 favours two; > 10 strongly)
  anomaly   |robust z| from the pooled median and MAD of all 69 (no reference group); AUROC patients against
            controls, so deviations in either direction count
  patients  dBIC of the same mixtures within the 17 patients (subgroups on this biomarker?)
The AUROC of the value itself (patients against controls, either direction) is the labelled reference.
Temporal biomarkers log-transformed as in the Methods; missing values left out per biomarker.

Writes reports/unsupervised_individual_2026-11-26.json and .png (Fig. 6 column order). Run with the silvertraj python:
  MPLBACKEND=Agg python scripts/checks/unsupervised_individual.py
"""
import json
import os
import sys

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, roc_auc_score
from sklearn.mixture import GaussianMixture

sys.path.insert(0, os.path.dirname(__file__))
import unsupervised_check as u                     # noqa: E402  (the 24 columns, the 69 participants, the log list)

OUT = os.path.join(u.REP, "unsupervised_individual_2026-11-26")
UNIT = {"dur_": "s", "_peak_v": "m/s", "_fast": "s", "_knee_t90": "s", "_knee_lead10": "s", "_max_leanAP": "°",
        "_leanLR_mean": "°", "_min_hip": "°", "_min_knee": "°", "_knee_R_minus_L": "°", "_peak_headvel": "°/s"}


def unit(c):
    return next(v for k, v in UNIT.items() if k in c)


def is_log(c):
    return c.startswith("dur_") or c in u.LOG


def dbic(v):
    x = v.reshape(-1, 1)
    b1 = GaussianMixture(1, random_state=0).fit(x).bic(x)
    b2 = GaussianMixture(2, n_init=10, random_state=0).fit(x).bic(x)
    return float(b1 - b2)


def one(c):
    raw = np.array([np.nan if u.DP["profiles"][k].get(c) is None else u.DP["profiles"][k][c] for k in u.KEYS], float)
    m = ~np.isnan(raw)
    v = np.log(raw[m]) if is_log(c) else raw[m]
    y = u.y[m]
    ids = np.array([int(k[-3:]) if k.startswith("stroke_") else 0 for k in u.KEYS])[m]
    a = roc_auc_score(y, v)
    km = KMeans(2, n_init=50, random_state=0).fit(v.reshape(-1, 1))
    lab = km.labels_
    share = [((lab == j) & (y == 1)).sum() / max((lab == j).sum(), 1) for j in (0, 1)]
    pc = int(np.argmax(share))
    thr = float(np.mean(km.cluster_centers_))
    med = np.median(v)
    mad = 1.4826 * np.median(np.abs(v - med))
    z = np.abs(v - med) / mad
    pv = v[y == 1]
    return dict(key=c, name=u.NAMES[c], unit=unit(c), log=is_log(c), n_controls=int((y == 0).sum()), n_patients=int(y.sum()),
                auroc=float(max(a, 1 - a)), patients=("higher" if a >= 0.5 else "lower"),
                split=dict(ari=float(adjusted_rand_score(y, lab)), threshold=float(np.exp(thr) if is_log(c) else thr),
                           patient_side=("above" if km.cluster_centers_[pc, 0] > thr else "below"),
                           patients_in=int(((lab == pc) & (y == 1)).sum()), controls_in=int(((lab == pc) & (y == 0)).sum()),
                           patients_out=sorted(int(i) for i in ids[(lab != pc) & (y == 1)])),
                dbic_all=dbic(v), anomaly_auroc=float(roc_auc_score(y, z)), dbic_patients=dbic(pv),
                _values=dict(controls=raw[m][y == 0].tolist(), patients=raw[m][y == 1].tolist(),
                             patient_ids=ids[y == 1].tolist()))


def figure(rows):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    CTRL, PAT, INK, GREY = "#8A9BB4", "#9B1B30", "#1C2230", "#6B7280"
    fig, axes = plt.subplots(4, 6, figsize=(17, 14))
    rng = np.random.default_rng(1)
    for a, r in zip(axes.flat, rows):
        vc, vp = np.array(r["_values"]["controls"]), np.array(r["_values"]["patients"])
        a.scatter(rng.uniform(-0.15, 0.15, len(vc)), vc, s=12, c=CTRL, edgecolors="white", linewidths=0.4)
        a.scatter(1 + rng.uniform(-0.15, 0.15, len(vp)), vp, s=16, c=PAT, edgecolors="white", linewidths=0.4)
        a.axhline(r["split"]["threshold"], color=GREY, lw=0.9, ls="--")
        if r["log"] or "_peak_headvel" in r["key"]:          # the turn velocities: log axis, so three control spikes fit
            a.set_yscale("log")
            a.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
            a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            a.yaxis.set_minor_formatter(NullFormatter())
        s = r["split"]
        a.set_title(f"{r['name']}\nAUROC {r['auroc']:.2f} · anomaly {r['anomaly_auroc']:.2f}\n"
                    f"split ARI {s['ari']:.2f}: {s['patients_in']}/{r['n_patients']} pat. + {s['controls_in']}/{r['n_controls']} ctrl.",
                    fontsize=7.8, color=INK, loc="left")
        a.set_xticks([0, 1]); a.set_xticklabels(["controls", "patients"], fontsize=7.5); a.set_xlim(-0.5, 1.5)
        a.tick_params(axis="y", labelsize=7)
        a.set_ylabel(r["unit"], fontsize=7.5, color=GREY)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    fig.suptitle("Each biomarker on its own: values by group and the label-free two-cluster cut (dashed). "
                 "AUROC = labelled reference; anomaly = |robust z| from the pooled median", fontsize=11, x=0.01, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(OUT + ".png", dpi=150)


def main():
    rows = [one(c) for c in u.COLS]
    figure(rows)
    out = [{k: v for k, v in r.items() if k != "_values"} for r in rows]
    json.dump(dict(note=__doc__.split("\n\n")[0], rows=out), open(OUT + ".json", "w"), indent=1)
    w = max(len(r["name"]) for r in out)
    print(f"{'biomarker':{w}s}  AUROC pat.   anomaly  split ARI  pat./ctrl on patient side  dBIC all  dBIC pat.  patients left out")
    for r in sorted(out, key=lambda r: -r["auroc"]):
        s = r["split"]
        print(f"{r['name']:{w}s}  {r['auroc']:.2f} {r['patients']:6s}  {r['anomaly_auroc']:.2f}     {s['ari']:5.2f}      "
              f"{s['patients_in']:2d}/{r['n_patients']} + {s['controls_in']:2d}/{r['n_controls']}           {r['dbic_all']:6.1f}   "
              f"{r['dbic_patients']:6.1f}   {s['patients_out']}")
    print("wrote", OUT + ".json", OUT + ".png")


if __name__ == "__main__":
    main()
