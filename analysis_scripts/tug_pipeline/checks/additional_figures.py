"""Figures of the clinical correlations for additional.tex (user, 2026-12-01: an additional document with the new
analyses, the co-author's suggested correlations included). Reads tables/clinical_correlations.json; writes
reports/add_corr_heatmap.pdf (Spearman's rho of the 11 measures against the 6 clinical scores, p < 0.05 framed) and
reports/add_corr_scatter.pdf (one panel per question of the co-author). Run with the silvertraj python, MPLBACKEND=Agg.
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

MT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CC = json.load(open(os.path.join(MT, "tables", "clinical_correlations.json")))
REP = os.path.join(MT, "reports")
INK, PAT, GREY = "#1C2230", "#9B1B30", "#6B7280"
MEAS = [("tug", "Stopwatch TUG time"), ("sit2standTUG", "Sit-to-stand"), ("walkTUG", "Walk out"), ("turn01TUG", "First turn"),
        ("walk02TUG", "Walk back"), ("turn02TUG", "Second turn"), ("stand2sitTUG", "Stand-to-sit"),
        ("n_dev", "Deviating biomarkers"), ("n_steps", "Steps per walk"), ("step_len_mm", "Step length"),
        ("speed_steps_m_s", "Walking speed")]
SC = [("tin_bal", "Tinetti balance"), ("tin_gait", "Tinetti gait"), ("nihss_ass", "NIHSS,\nassessment"),
      ("mrc_leg", "MRC,\nweaker leg"), ("mrc_arm", "MRC,\nweaker arm"),
      ("moca", f"MoCA\n(n = {CC['correlations']['tug:moca']['n']})")]


def r(m, c):
    return CC["correlations"][f"{m}:{c}"]


def heatmap():
    R = np.array([[r(m, c)["rho"] for c, _ in SC] for m, _ in MEAS])
    P = np.array([[r(m, c)["p"] for c, _ in SC] for m, _ in MEAS])
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    im = ax.imshow(R, cmap="RdBu_r", norm=TwoSlopeNorm(0, -1, 1), aspect="auto")
    for i in range(R.shape[0]):
        for j in range(R.shape[1]):
            strong = P[i, j] < 0.05
            ax.text(j, i, f"{R[i, j]:+.2f}\n({P[i, j]:.3f})", ha="center", va="center", fontsize=7,
                    color="white" if abs(R[i, j]) >= 0.55 else INK, fontweight="bold" if strong else "normal")
            if strong:
                ax.add_patch(plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, lw=1.4, ec=INK))
    ax.set_xticks(range(len(SC))); ax.set_xticklabels([s for _, s in SC], fontsize=8)
    ax.set_yticks(range(len(MEAS))); ax.set_yticklabels([s for _, s in MEAS], fontsize=8)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("Spearman's ρ", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(REP, "add_corr_heatmap.pdf"))
    plt.close(fig)


def scatter():
    S, V = CC["scores"], CC["measures"]
    keys = sorted(S)
    panels = [("a", "tin_gait", "n_dev", "Tinetti gait score (0–12)", "deviating biomarkers (|z| > 2)", 1),
              ("b", "tin_gait", "step_len_mm", "Tinetti gait score (0–12)", "step length (m)", 0.001),
              ("c", "tin_bal", "sit2standTUG", "Tinetti balance score (0–16)", "sit-to-stand duration (s)", 1),
              ("d", "nihss_ass", "stand2sitTUG", "NIHSS at assessment", "stand-to-sit duration (s)", 1),
              ("e", "mrc_leg", "tug", "MRC grade, weaker leg", "stopwatch TUG time (s)", 1),
              ("f", "moca", "turn01TUG", "MoCA (0–30)", "first-turn duration (s)", 1)]
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.6))
    rng = np.random.default_rng(3)
    for ax, (lab, c, m, xl, yl, scale) in zip(axes.flat, panels):
        ks = [k for k in keys if S[k][c] is not None and V[k][m] is not None]
        x = np.array([S[k][c] for k in ks], float)
        y = np.array([V[k][m] * scale for k in ks], float)
        xj = x + (rng.uniform(-0.12, 0.12, len(x)) if c.startswith("mrc") else 0)
        col = [PAT if k.endswith("patient011") and c == "nihss_ass" else "#1E2761" for k in ks]
        ax.scatter(xj, y, s=26, c=col, edgecolors="white", linewidths=0.5, zorder=3)
        for xi, yi, k in zip(xj, y, ks):
            ax.annotate(str(int(k[-3:])), (xi, yi), xytext=(3, 2), textcoords="offset points", fontsize=6.5, color=GREY)
        rr = r(m, c)
        title = f"{lab}   ρ = {rr['rho']:+.2f}, p = {rr['p']:.3f} (n = {rr['n']})"
        if c == "nihss_ass":
            no11 = CC["robustness"]["nihss_without_patient11"][m]
            title += f"\n     without patient 11 (red): ρ = {no11['rho']:+.2f}, p = {no11['p']:.3f}"
        ax.set_title(title, fontsize=8.5, loc="left", color=INK)
        ax.set_xlabel(xl, fontsize=8.5); ax.set_ylabel(yl, fontsize=8.5)
        ax.tick_params(labelsize=7.5)
        if c.startswith("mrc"):
            ax.set_xticks(sorted(set(x)))
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(REP, "add_corr_scatter.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    heatmap()
    scatter()
    print("wrote", os.path.join(REP, "add_corr_heatmap.pdf"), os.path.join(REP, "add_corr_scatter.pdf"))
