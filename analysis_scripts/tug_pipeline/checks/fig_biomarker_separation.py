"""Main-text figure (reframe of 2026-12-01): the biomarkers separate patients from controls, also with age taken out.
Reads only the saved outputs, recomputes nothing:
  reports/tsne_age_conditioned_2026-12-01.json  (seed-0 ct-SNE map C, ages, keys, kNN scores over 10 seeds)
  reports/tabpfn_2026-11-26.json                (cross-validated AUROC, shared-age leave-one-out, out-of-fold probabilities)
Writes reports/fig_biomarker_separation.pdf and .png. Run: MPLBACKEND=Agg <silvertraj python> scripts/checks/fig_biomarker_separation.py
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np

REP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "reports")
OUT = os.path.join(REP, "fig_biomarker_separation")
C_CTRL, C_PAT, INK, GREY = "#2a78d6", "#eb6834", "#1C2230", "#6B7280"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42})

T = json.load(open(os.path.join(REP, "tsne_age_conditioned_2026-12-01.json")))
P = json.load(open(os.path.join(REP, "tabpfn_2026-11-26.json")))
MAP = "C  ct-SNE, age quartiles"
E = np.array(T["seed0"][MAP])
keys = T["keys"]
age = np.array(T["ages"])
y = np.array([k.startswith("stroke_") for k in keys], int)
ids = [int(k[-3:]) if k.startswith("stroke_") else None for k in keys]
assert len(E) == len(keys) == 69 and y.sum() == 17

fig = plt.figure(figsize=(7.1, 5.6))
gt = fig.add_gridspec(1, 2, wspace=0.12, left=0.02, right=0.93, top=0.95, bottom=0.55)
gb = fig.add_gridspec(1, 2, width_ratios=[1.2, 1], wspace=0.62, left=0.27, right=0.98, top=0.44, bottom=0.08)
a, b = fig.add_subplot(gt[0, 0]), fig.add_subplot(gt[0, 1])
c, d = fig.add_subplot(gb[0, 0]), fig.add_subplot(gb[0, 1])

# a, b: the ct-SNE map (seed 0), by group and by age
a.scatter(E[y == 0, 0], E[y == 0, 1], s=16, c=C_CTRL, edgecolors="white", linewidths=0.4, label=f"controls ({(y == 0).sum()})")
a.scatter(E[y == 1, 0], E[y == 1, 1], s=22, c=C_PAT, edgecolors="white", linewidths=0.4, label=f"patients ({y.sum()})")
for (px, py), i in zip(E, ids):
    if i is not None:
        a.annotate(str(i), (px, py), xytext=(2.5, 2.5), textcoords="offset points", fontsize=6, color=C_PAT)
a.legend(frameon=False, loc="best", handletextpad=0.2)
sc = b.scatter(E[:, 0], E[:, 1], c=age, cmap="viridis", s=18, edgecolors=np.where(y == 1, C_PAT, "white"),
               linewidths=np.where(y == 1, 1.1, 0.4))
cb = fig.colorbar(sc, ax=b, fraction=0.045, pad=0.02)
cb.set_label("age, years", fontsize=7); cb.ax.tick_params(labelsize=6.5)
for ax, t in ((a, "a"), (b, "b")):
    ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values():
        s_.set_color("#D5DAE3")
    ax.set_title(t, loc="left", fontweight="bold", fontsize=10)
a.set_title("ct-SNE conditioned on age", loc="right", fontsize=7.5, color=INK)
b.set_title("same map, coloured by age", loc="right", fontsize=7.5, color=INK)

# c: cross-validated AUROC
cvr, ref, sh = P["cv"], P["reference_auroc"], P["shared_age"]
rows = [("TabPFN, 24 biomarkers", cvr["24 biomarkers"]["TabPFN v2"], "model"),
        ("TabPFN, 18 kinematic biomarkers", cvr["18 kinematic (no durations)"]["TabPFN v2"], "model"),
        ("TabPFN, 6 phase durations", cvr["6 phase durations"]["TabPFN v2"], "model"),
        ("stopwatch time alone", dict(auroc_mean=ref["stopwatch"]), "ref"),
        ("age alone", dict(auroc_mean=ref["age"]), "ref"),
        None,
        ("TabPFN, 24 biomarkers", dict(auroc_mean=sh["TabPFN v2 loo auroc"]), "model"),
        ("stopwatch time alone", dict(auroc_mean=sh["stopwatch_auroc"]), "ref"),
        ("age alone", dict(auroc_mean=sh["age_auroc"]), "ref")]
labels, yy = [], 0
for r in rows:
    if r is None:
        yy += 0.6
        continue
    name, v, kind = r
    m = v["auroc_mean"]
    if "auroc_min" in v:
        c.plot([v["auroc_min"], v["auroc_max"]], [yy, yy], color=INK, lw=1)
    c.plot(m, yy, "o" if kind == "model" else "D", ms=5 if kind == "model" else 4,
           color=INK if kind == "model" else "white", mec=INK, mew=1)
    c.text(1.012, yy, f"{m:.2f}", va="center", fontsize=7, color=INK)
    labels.append((yy, name)); yy += 1
c.set_yticks([p for p, _ in labels]); c.set_yticklabels([n for _, n in labels])
c.set_ylim(yy - 0.4, -1.3); c.set_xlim(0.5, 1.0)
c.text(0.5, -0.95, f"all participants ({P['n_controls']} / {P['n_patients']}), {P['repeats']} $\\times$ {P['folds']}-fold",
       fontsize=7, color=GREY, ha="left", va="center")
lo, hi = sh["range"]
c.text(0.5, 5.15, f"shared age range, {lo:.0f}$-${hi:.0f} y ({sh['n_controls']} / {sh['n_patients']}), leave-one-out",
       fontsize=7, color=GREY, ha="left", va="center")
c.set_xlabel("AUROC, patients against controls (out of fold)")
c.set_title("c", loc="left", fontweight="bold", fontsize=10, x=-0.78)
for s_ in ("top", "right"):
    c.spines[s_].set_visible(False)

# d: out-of-fold probability of each participant (TabPFN, 24 biomarkers)
oof = P["tabpfn_24_oof"]["all"]
p = np.array([oof[k] for k in keys])
jit = np.random.default_rng(1).uniform(-0.13, 0.13, len(y))
d.scatter(y[y == 0] + jit[y == 0], p[y == 0], s=14, c=C_CTRL, edgecolors="white", linewidths=0.4)
d.scatter(y[y == 1] + jit[y == 1], p[y == 1], s=20, c=C_PAT, edgecolors="white", linewidths=0.4)
for x_, v, i in zip(y + jit, p, ids):
    if i is not None and v < 0.9:                             # label the patients near the 0.5 line only
        d.annotate(str(i), (x_, v), xytext=(3, 0), textcoords="offset points", fontsize=6, color=C_PAT, va="center")
d.axhline(0.5, color=GREY, ls="--", lw=0.8)
d.set_xticks([0, 1]); d.set_xticklabels(["controls", "patients"]); d.set_xlim(-0.5, 1.5); d.set_ylim(-0.02, 1.02)
d.set_ylabel("probability of patient\n(TabPFN, 24 biomarkers, out of fold)")
d.set_title("d", loc="left", fontweight="bold", fontsize=10, x=-0.40)
for s_ in ("top", "right"):
    d.spines[s_].set_visible(False)

fig.savefig(OUT + ".pdf")
fig.savefig(OUT + ".png", dpi=200)
print("wrote", OUT + ".pdf")
