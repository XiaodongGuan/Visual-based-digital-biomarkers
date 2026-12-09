"""Schematic of the hip / knee angle definitions used in the transition-alignment plots.

Side-view stick figures in a standing and a seated posture, with the two interior angles
annotated. Matches extract_align_transitions.py exactly:
  hip  = angle( knee - hip , neck - pelvis )   -> 180 deg standing straight, ~90 seated
  knee = angle( hip - knee , ankle - knee )    -> 180 deg full extension,   ~90 seated
Joints from metrabs SMPL-24: pelvis 0, L/R hip 1/2, L/R knee 4/5, L/R ankle 7/8, neck 12.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc

HERE = os.path.dirname(os.path.abspath(__file__))


def vec_angle(v1, v2):
    c = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def draw_pose(ax, J, title):
    """J: dict of 2D joint positions (side view, x forward, y up)."""
    def seg(a, b, **kw):
        ax.plot([J[a][0], J[b][0]], [J[a][1], J[b][1]], **kw)

    # body
    seg("pelvis", "neck", color="k", lw=3, solid_capstyle="round")
    seg("hip", "knee", color="tab:green", lw=3, solid_capstyle="round", zorder=3)
    seg("knee", "ankle", color="tab:purple", lw=3, solid_capstyle="round", zorder=3)
    seg("ankle", "toe", color="k", lw=2)
    seg("neck", "shoulder", color="k", lw=1.5)
    seg("shoulder", "elbow", color="grey", lw=2)
    seg("elbow", "wrist", color="grey", lw=2)
    ax.add_patch(plt.Circle((J["neck"][0] + 0.02, J["neck"][1] + 0.13), 0.09,
                            fill=False, color="k", lw=2))
    for j, c in (("pelvis", "k"), ("neck", "k"), ("hip", "tab:red"),
                 ("knee", "tab:blue"), ("ankle", "k")):
        ax.plot(*J[j], "o", color=c, ms=7 if j in ("hip", "knee") else 5, zorder=4)

    trunk = np.array(J["neck"]) - np.array(J["pelvis"])
    thigh = np.array(J["knee"]) - np.array(J["hip"])
    shank = np.array(J["ankle"]) - np.array(J["knee"])

    # ---- hip angle: thigh vs trunk-up vector, drawn (dashed) AT the hip
    tu = trunk / np.linalg.norm(trunk) * 0.42
    hx, hy = J["hip"]
    ax.annotate("", xy=(hx + tu[0], hy + tu[1]), xytext=(hx, hy),
                arrowprops=dict(arrowstyle="->", color="tab:red", ls="--", lw=1.6))
    ax.text(hx + tu[0] - 0.08, hy + tu[1] + 0.06, "trunk-up\n(neck$-$pelvis)",
            fontsize=8, color="tab:red", ha="right")
    a_hip = vec_angle(thigh, trunk)
    th0 = np.degrees(np.arctan2(tu[1], tu[0]))
    th1 = np.degrees(np.arctan2(thigh[1], thigh[0]))
    lo, hi = sorted((th0, th1))
    ax.add_patch(Arc((hx, hy), 0.5, 0.5, theta1=lo, theta2=hi, color="tab:red", lw=2))
    mid = np.radians((lo + hi) / 2)
    ax.text(hx + 0.46 * np.cos(mid), hy + 0.46 * np.sin(mid), f"hip\n{a_hip:.0f}°",
            fontsize=10, color="tab:red", ha="center", va="center", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))

    # ---- knee angle: interior angle at the knee
    kx, ky = J["knee"]
    v1 = -thigh / np.linalg.norm(thigh)
    v2 = shank / np.linalg.norm(shank)
    a_knee = vec_angle(v1, v2)
    th0 = np.degrees(np.arctan2(v1[1], v1[0]))
    th1 = np.degrees(np.arctan2(v2[1], v2[0]))
    lo, hi = sorted((th0, th1))
    if hi - lo > 180:
        lo, hi = hi, lo + 360
    ax.add_patch(Arc((kx, ky), 0.44, 0.44, theta1=lo, theta2=hi, color="tab:blue", lw=2))
    mid = np.radians((lo + hi) / 2)
    ax.text(kx + 0.42 * np.cos(mid), ky + 0.42 * np.sin(mid), f"knee\n{a_knee:.0f}°",
            fontsize=10, color="tab:blue", ha="center", va="center", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))

    ax.set_title(title, fontsize=11)
    ax.set_xlim(-0.75, 1.15)
    ax.set_ylim(-0.12, 2.15)
    ax.set_aspect("equal")
    ax.axis("off")


STANDING = {"pelvis": (0.00, 1.00), "neck": (0.02, 1.72), "shoulder": (0.03, 1.62),
            "elbow": (0.05, 1.30), "wrist": (0.06, 1.02),
            "hip": (0.00, 1.00), "knee": (0.03, 0.52), "ankle": (0.05, 0.08),
            "toe": (0.28, 0.05)}
SEATED = {"pelvis": (0.00, 0.92), "neck": (0.10, 1.63), "shoulder": (0.10, 1.53),
          "elbow": (0.30, 1.30), "wrist": (0.52, 1.18),
          "hip": (0.00, 0.92), "knee": (0.47, 0.88), "ankle": (0.52, 0.42),
          "toe": (0.74, 0.38)}

fig, axes = plt.subplots(1, 2, figsize=(9.5, 5.4))
draw_pose(axes[0], STANDING, "standing  (both angles ≈ 180°)")
draw_pose(axes[1], SEATED, "seated  (both angles ≈ 90°)")

fig.suptitle("Hip & knee angle definitions (side view)", fontsize=13, y=0.99)
fig.text(0.5, 0.055,
         "hip  =  ∠( knee−hip ,  neck−pelvis )      180° = thigh aligned with trunk (standing straight)\n"
         "knee =  ∠( hip−knee ,  ankle−knee )      180° = full extension\n"
         "computed per side (L/R) from metrabs SMPL-24 joints "
         "(pelvis 0 · hips 1/2 · knees 4/5 · ankles 7/8 · neck 12), 5-frame smoothed",
         ha="center", fontsize=9,
         bbox=dict(boxstyle="round", fc="#f2f2f2", ec="#bbbbbb"))
fig.tight_layout(rect=(0, 0.13, 1, 0.97))
out = os.path.join(HERE, "plots", "angle_definitions_schematic.png")
fig.savefig(out, dpi=150)
print("wrote", out)
