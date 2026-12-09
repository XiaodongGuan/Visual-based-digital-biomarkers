"""TabPFN check (user, 2026-11-26: "also, possible to run a tabpfn?"). Supervised, unlike unsupervised_check.py: the
TabPFN v2 classifier (Prior Labs; open weights Prior-Labs/TabPFN-v2-clf under the Prior Labs License, i.e. Apache 2.0
with an attribution clause; the later versions need a licence login and are not used) learns patient against control
from the biomarkers. It runs locally on the GPU; no data leaves the machine.

  task       patients (17) against controls (52); repeated stratified 5-fold cross-validation (10 repeats), AUROC of
             the out-of-fold probabilities; the mean out-of-fold probability of each participant
  models     TabPFN v2; with the same folds, L2 logistic regression (median-imputed, standardised) and a random forest
  features   the 24 biomarkers; the 18 kinematic ones (no phase durations); the 6 phase durations
  references AUROC of a single raw value: the stopwatch time, age
  age        the participants inside the age range of both groups, leave-one-out

Writes reports/tabpfn_2026-11-26.json and .png. Run (TabPFN needs torch >= 2.5, hence another env with a target dir):
  TABPFN_MODEL_CACHE_DIR=<tmp> XDG_CACHE_HOME=<tmp> HF_HOME=<tmp> PYTHONPATH=<tabpfn target dir> MPLBACKEND=Agg \
    python scripts/checks/tabpfn_check.py
"""
import csv
import json
import os
import sys
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneOut, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(__file__))
import unsupervised_check as u                     # noqa: E402  (the 24 columns, the 69 participants, the profiles)

OUT = os.path.join(u.REP, "tabpfn_2026-11-26")
REPEATS, FOLDS = 10, 5


def tabpfn(seed):
    import torch
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    return TabPFNClassifier.create_default_for_version(ModelVersion.V2, device="cuda" if torch.cuda.is_available() else "cpu",
                                                       random_state=seed)


MODELS = {"TabPFN v2": tabpfn,
          "logistic regression": lambda s: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                                         LogisticRegression(C=1.0, max_iter=5000)),
          "random forest": lambda s: make_pipeline(SimpleImputer(strategy="median"),
                                                   RandomForestClassifier(n_estimators=500, random_state=s))}


def features(cols):
    return np.array([[np.nan if u.DP["profiles"][k].get(c) is None else u.DP["profiles"][k][c] for c in cols] for k in u.KEYS], float)


def cv(X, y, make, repeats=REPEATS):
    aucs, prob = [], np.zeros((repeats, len(y)))
    for r in range(repeats):
        for tr, te in StratifiedKFold(FOLDS, shuffle=True, random_state=r).split(X, y):
            m = make(r).fit(X[tr], y[tr])
            prob[r, te] = m.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, prob[r]))
    return dict(auroc_mean=float(np.mean(aucs)), auroc_sd=float(np.std(aucs)), auroc_min=float(np.min(aucs)),
                auroc_max=float(np.max(aucs))), prob.mean(axis=0)


def loo(X, y, make):
    p = np.zeros(len(y))
    for tr, te in LeaveOneOut().split(X):
        p[te] = make(0).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, p)), p


def main():
    y = u.y
    sets = {"24 biomarkers": u.COLS, "18 kinematic (no durations)": [c for c in u.COLS if not c.startswith("dur_")],
            "6 phase durations": [c for c in u.COLS if c.startswith("dur_")]}
    res = dict(n_controls=int((y == 0).sum()), n_patients=int(y.sum()), repeats=REPEATS, folds=FOLDS, cv={})
    # single raw values as references (no fitting): the stopwatch time and age
    pdj = json.load(open(os.path.join(u.TAB, "phase_durations.json")))["subjects"]
    tug = np.array([pdj[k]["tug"] for k in u.KEYS], float)
    pat = {r["subject###"].strip(): float(r["Age"]) for r in csv.DictReader(open(os.path.join(u.XG, "data", "patient_info.csv")))
           if len(r["subject###"].strip()) == len("patient001")}
    agesheet = {(r["Date"].strip(), r["subject###"].strip()): float(r["Age"])
                for r in csv.DictReader(open(os.path.join(u.XG, "data", "age_sheet.csv")))}
    age = np.array([pat[k[7:]] if k.startswith("stroke_") else agesheet[(k[:9], k[10:])] for k in u.KEYS])
    res["reference_auroc"] = dict(stopwatch=float(roc_auc_score(y, tug)), age=float(roc_auc_score(y, age)))
    oof = {}
    for sname, cols in sets.items():
        X = features(cols)
        res["cv"][sname] = {}
        for mname, make in MODELS.items():
            t0 = time.time()
            r, p = cv(X, y, make)
            r["seconds"] = round(time.time() - t0, 1)
            res["cv"][sname][mname] = r
            oof[(sname, mname)] = p
            print(f"{sname:28s} {mname:20s} AUROC {r['auroc_mean']:.3f} ± {r['auroc_sd']:.3f}  ({r['seconds']} s)", flush=True)
    p = oof[("24 biomarkers", "TabPFN v2")]
    ids = [int(k[-3:]) if k.startswith("stroke_") else None for k in u.KEYS]
    res["tabpfn_24_oof"] = dict(all={k: float(v) for k, v in zip(u.KEYS, p)},
                                patients={str(i): float(v) for i, v in zip(ids, p) if i is not None},
                                patients_below_half=sorted(i for i, v in zip(ids, p) if i is not None and v < 0.5),
                                controls_at_or_above_half=[u.KEYS[j] for j in range(len(p)) if ids[j] is None and p[j] >= 0.5])
    # the age range of both groups: leave-one-out
    lo, hi = max(age[y == 0].min(), age[y == 1].min()), min(age[y == 0].max(), age[y == 1].max())
    m = (age >= lo) & (age <= hi)
    X24 = features(u.COLS)
    res["shared_age"] = dict(range=[float(lo), float(hi)], n_controls=int((m & (y == 0)).sum()), n_patients=int((m & (y == 1)).sum()),
                             age_auroc=float(roc_auc_score(y[m], age[m])), stopwatch_auroc=float(roc_auc_score(y[m], tug[m])))
    for mname in ("TabPFN v2", "logistic regression"):
        a, _ = loo(X24[m], y[m], MODELS[mname])
        res["shared_age"][f"{mname} loo auroc"] = a
    print("shared age range:", res["shared_age"], flush=True)
    json.dump(res, open(OUT + ".json", "w"), indent=1)
    figure(res, p, ids)
    print("wrote", OUT + ".json", OUT + ".png")


def figure(res, p, ids):
    import matplotlib.pyplot as plt
    CTRL, PAT, INK, GREY = "#8A9BB4", "#9B1B30", "#1C2230", "#6B7280"
    COL = {"TabPFN v2": "#1E2761", "logistic regression": "#C9A227", "random forest": "#4C6A92"}
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw=dict(width_ratios=[1.35, 1]))
    sets = list(res["cv"])
    for i, s in enumerate(sets):
        for j, (mname, col) in enumerate(COL.items()):
            r = res["cv"][s][mname]
            yy = i + (j - 1) * 0.22
            a.errorbar(r["auroc_mean"], yy, xerr=[[r["auroc_mean"] - r["auroc_min"]], [r["auroc_max"] - r["auroc_mean"]]],
                       fmt="o", color=col, ms=6, capsize=2, lw=1, label=mname if i == 0 else None)
            a.text(r["auroc_mean"] + 0.004, yy + 0.07, f"{r['auroc_mean']:.2f}", fontsize=7.5, color=col)
    for name, v, ls, ha in (("age alone", res["reference_auroc"]["age"], ":", "right"),
                            ("stopwatch time alone", res["reference_auroc"]["stopwatch"], "--", "left")):
        a.axvline(v, color=GREY, ls=ls, lw=1)
        a.text(v + (0.002 if ha == "left" else -0.002), -0.72, f"{name} {v:.2f}", fontsize=7.5, color=GREY, ha=ha, va="center")
    a.set_yticks(range(len(sets))); a.set_yticklabels(sets, fontsize=9)
    a.set_ylim(len(sets) - 0.5, -0.95)                         # first set at the top, room for the reference labels
    a.set_xlabel(f"AUROC, out of fold ({res['repeats']} × {res['folds']}-fold; bars: range over repeats)", fontsize=9)
    a.set_xlim(0.85, 1.005); a.legend(fontsize=8, frameon=False, loc="lower left")
    a.set_title("a  Patients against controls: cross-validated AUROC", fontsize=10, color=INK, loc="left")
    y = u.y
    jit = np.random.default_rng(1).uniform(-0.12, 0.12, len(y))
    b.scatter(y[y == 0] + jit[y == 0], p[y == 0], s=18, c=CTRL, edgecolors="white", linewidths=0.4)
    b.scatter(y[y == 1] + jit[y == 1], p[y == 1], s=26, c=PAT, edgecolors="white", linewidths=0.4)
    for x_, v, i in zip(y + jit, p, ids):
        if i is not None:
            b.annotate(str(i), (x_, v), xytext=(4, 0), textcoords="offset points", fontsize=7, color=PAT, va="center")
    b.axhline(0.5, color=GREY, ls="--", lw=0.8)
    b.set_xticks([0, 1]); b.set_xticklabels(["controls", "patients"], fontsize=9); b.set_xlim(-0.5, 1.6)
    b.set_ylabel("probability of 'patient', mean out of fold", fontsize=9)
    b.set_title("b  TabPFN v2 on the 24 biomarkers", fontsize=10, color=INK, loc="left")
    for ax in (a, b):
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(OUT + ".png", dpi=160)


if __name__ == "__main__":
    main()
