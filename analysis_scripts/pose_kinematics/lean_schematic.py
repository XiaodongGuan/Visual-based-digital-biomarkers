"""Schematic of the AP / LR lean definitions used in the transition-alignment plots.

Left: sagittal (side) view -> AP-lean, positive = forward.
Right: coronal view drawn from BEHIND the participant so their right = viewer's right
       -> LR-lean, positive = toward the participant's right.
Matches extract_align_transitions.py:
  trunk = neck - pelvis;  up = calibrated per-video world-up vector
  right = horizontal projection of (R_hip - L_hip);  forward = up x right
  leanAP = atan2(trunk.forward, trunk.up);  leanLR = atan2(trunk.right, trunk.up)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc

HERE = os.path.dirname(os.path.abspath(__file__))


def lean_arc(ax, origin, trunk_vec, color, label, label_xy):
    """Dashed world-up arrow, arc from up to trunk axis, angle label at label_xy."""
    ox, oy = origin
    L = 0.62
    ax.annotate("", xy=(ox, oy + L), xytext=(ox, oy),
                arrowprops=dict(arrowstyle="->", color="0.35", ls="--", lw=1.8))
    ax.text(ox - 0.10, oy + L - 0.42, "world-up\n(calibrated)", fontsize=8,
            color="0.35", ha="right")
    ang = np.degrees(np.arctan2(trunk_vec[0], trunk_vec[1]))   # from vertical
    th_up, th_tr = 90.0, 90.0 - ang
    lo, hi = sorted((th_up, th_tr))
    ax.add_patch(Arc((ox, oy), 0.9, 0.9, theta1=lo, theta2=hi, color=color, lw=2.5))
    mid = np.radians((lo + hi) / 2)
    ax.annotate(f"{label}\n+{abs(ang):.0f}°", xy=(ox + 0.46 * np.cos(mid), oy + 0.46 * np.sin(mid)),
                xytext=label_xy, fontsize=10, color=color, ha="center", va="center",
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=color, alpha=0.95),
                arrowprops=dict(arrowstyle="-", color=color, lw=1.0))


def side_view(ax):
    """Mid sit2stand, trunk pitched forward ~25 deg -> AP-lean."""
    a = np.radians(25)
    pelvis = np.array([0.0, 1.00])
    neck = pelvis + 0.72 * np.array([np.sin(a), np.cos(a)])
    knee, ankle, toe = (0.33, 0.60), (0.38, 0.10), (0.60, 0.07)
    ax.plot([pelvis[0], neck[0]], [pelvis[1], neck[1]], "k-", lw=4,
            solid_capstyle="round", zorder=3)
    ax.plot([pelvis[0], knee[0]], [knee[0] * 0 + pelvis[1], knee[1]], color="tab:green", lw=3)
    ax.plot([knee[0], ankle[0]], [knee[1], ankle[1]], color="tab:purple", lw=3)
    ax.plot([ankle[0], toe[0]], [ankle[1], toe[1]], "k-", lw=2)
    sh = pelvis + 0.62 * np.array([np.sin(a), np.cos(a)])
    ax.plot([sh[0], sh[0] + 0.18], [sh[1], sh[1] - 0.30], color="grey", lw=2)
    ax.plot([sh[0] + 0.18, sh[0] + 0.34], [sh[1] - 0.30, sh[1] - 0.44], color="grey", lw=2)
    hd = neck + 0.16 * np.array([np.sin(a), np.cos(a)])
    ax.add_patch(plt.Circle(hd, 0.09, fill=False, color="k", lw=2))
    ax.plot(*pelvis, "ko", ms=6, zorder=4)
    ax.plot(*neck, "ko", ms=4, zorder=4)
    ax.text(pelvis[0] - 0.06, pelvis[1] - 0.02, "pelvis", fontsize=8, ha="right")
    ax.text(neck[0] + 0.05, neck[1], "neck", fontsize=8)

    lean_arc(ax, pelvis, neck - pelvis, "tab:red", "AP-lean", (-0.48, 1.62))
    # +forward direction indicator
    ax.annotate("", xy=(0.85, 0.15), xytext=(0.55, 0.15),
                arrowprops=dict(arrowstyle="->", color="tab:red", lw=1.6))
    ax.text(0.70, 0.20, "+AP = forward", fontsize=9, color="tab:red", ha="center")
    ax.set_title("side view — AP-lean (sagittal)\nhere: leaning forward → AP > 0",
                 fontsize=10)
    ax.set_xlim(-0.85, 1.05)
    ax.set_ylim(-0.10, 2.10)
    ax.set_aspect("equal")
    ax.axis("off")


def back_view(ax):
    """Standing, trunk tilted ~12 deg toward the participant's right -> LR-lean.
    Drawn from behind: participant's right = viewer's right."""
    a = np.radians(12)
    pelvis = np.array([0.0, 1.00])
    neck = pelvis + 0.72 * np.array([np.sin(a), np.cos(a)])
    ax.plot([pelvis[0], neck[0]], [pelvis[1], neck[1]], "k-", lw=4,
            solid_capstyle="round", zorder=3)
    lhip, rhip = np.array([-0.13, 0.98]), np.array([0.13, 0.98])
    ax.plot([lhip[0], rhip[0]], [lhip[1], rhip[1]], color="tab:orange", lw=3, zorder=3)
    for hip, dx in ((lhip, -0.02), (rhip, 0.02)):
        ax.plot([hip[0], hip[0] + dx], [hip[1], 0.52], color="tab:green", lw=3)
        ax.plot([hip[0] + dx, hip[0] + dx], [0.52, 0.06], color="tab:purple", lw=3)
    sh = pelvis + 0.60 * np.array([np.sin(a), np.cos(a)])
    ax.plot([sh[0] - 0.22, sh[0] + 0.22], [sh[1] + 0.02, sh[1] - 0.02], "k-", lw=2)
    for sx, ex in ((-0.22, -0.30), (0.22, 0.30)):
        ax.plot([sh[0] + sx, sh[0] + ex], [sh[1], sh[1] - 0.40], color="grey", lw=2)
    hd = neck + 0.16 * np.array([np.sin(a), np.cos(a)])
    ax.add_patch(plt.Circle(hd, 0.09, fill=False, color="k", lw=2))
    ax.plot(*pelvis, "ko", ms=6, zorder=4)
    ax.plot(*lhip, "o", color="tab:orange", ms=6, zorder=4)
    ax.plot(*rhip, "o", color="tab:orange", ms=6, zorder=4)
    ax.text(lhip[0] - 0.05, lhip[1] - 0.10, "L hip", fontsize=8, ha="right")
    ax.text(rhip[0] + 0.05, rhip[1] - 0.10, "R hip", fontsize=8)

    lean_arc(ax, pelvis, neck - pelvis, "tab:blue", "LR-lean", (0.62, 1.55))
    ax.annotate("", xy=(0.80, 0.15), xytext=(0.50, 0.15),
                arrowprops=dict(arrowstyle="->", color="tab:blue", lw=1.6))
    ax.text(0.65, 0.20, "+LR = patient's right", fontsize=9, color="tab:blue", ha="center")
    ax.set_title("back view — LR-lean (coronal)\nhere: tilting right → LR > 0  "
                 "(upright: LR ≈ 0, neutral)", fontsize=10)
    ax.set_xlim(-0.85, 1.05)
    ax.set_ylim(-0.10, 2.10)
    ax.set_aspect("equal")
    ax.axis("off")


fig, axes = plt.subplots(1, 2, figsize=(9.5, 5.6))
side_view(axes[0])
back_view(axes[1])
fig.suptitle("AP / LR lean definitions — trunk axis vs calibrated world-up", fontsize=13, y=0.99)
fig.text(0.5, 0.05,
         "trunk = neck−pelvis      right = horizontal projection of (R hip − L hip)      "
         "forward = up × right\n"
         "AP-lean = atan2( trunk·forward , trunk·up )        "
         "LR-lean = atan2( trunk·right , trunk·up )\n"
         "0° = neutral upright; world-up per video from "
         "calibration_data.json; axes are participant-relative",
         ha="center", fontsize=9,
         bbox=dict(boxstyle="round", fc="#f2f2f2", ec="#bbbbbb"))
fig.tight_layout(rect=(0, 0.12, 1, 0.97))
out = os.path.join(HERE, "plots", "lean_definitions_schematic.png")
fig.savefig(out, dpi=150)
print("wrote", out)
