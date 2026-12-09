"""Why the vertical matters more in the high-angle view: decompose the pelvis velocity into the camera axes.

For every recording with a TUG annotation (both views): the pelvis velocity per camera axis (notebook recipe:
5-frame median, gradient, 5-frame median; m/s), then
  jitter_x/y/z  RMS of the velocity component minus its 15-frame (0.5 s) running mean over the TUG window,
                a frame-to-frame noise proxy per axis (the depth axis z of a monocular pose is the noisy one)
  uz            the z (depth) component of each candidate vertical: how much depth velocity it mixes into
                the "vertical" velocity (calibration vector: sin 6 deg; IMU: sin of the true camera pitch)
  peak_s2s      peak upward pelvis velocity inside the annotated sit2standTUG window under each vertical, and
                under the camera's own y axis (image-plane vertical) for reference
Writes manuscript_tex/tables/vertical_velocity_diag.json (rows + group medians) and
manuscript_tex/reports/fig_vertical_diag.png (one healthy subject, both views, TUG window: v_up under the
calibration vector and under the IMU vector, with the depth velocity v_z). Run with the silvertraj python.
"""
import csv
import glob
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = "/path/to/project/XG_hotasTUG"
sys.path.insert(0, os.path.join(ROOT, "transition_align_work"))
import extract_transitions as ex  # noqa: E402
import biomarkers as bm           # noqa: E402

OUT = os.path.join(ROOT, "manuscript_tex", "tables", "vertical_velocity_diag.json")
FIG = os.path.join(ROOT, "manuscript_tex", "reports", "fig_vertical_diag.png")
FPS = 30.0
FIG_SUBJECT = ("session1", "subject002")


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def vel(h):
    return bm.moving_average_nan(bm.nan_gradient_1d(bm.moving_average_nan(h), 1 / FPS)) / 1000.0


def run_mean(x, w=15):
    k = np.ones(w) / w
    xi = np.where(np.isfinite(x), x, np.nan)
    m = np.convolve(np.nan_to_num(xi), k, mode="same")
    c = np.convolve(np.isfinite(xi).astype(float), k, mode="same")
    with np.errstate(invalid="ignore", divide="ignore"):
        return m / c


def main():
    calib = json.load(open(ex.CALIB))
    imu = ex.load_imu_up(calib)
    rows, fig_data = [], {}

    def do(row, cohort, sess, sessdir, sub, views):
        a0, a1 = num(row["sit2standTUG_start"]), num(row["sit2standTUG_stop"])
        b0, b1 = num(row["stand2sitTUG_start"]), num(row["stand2sitTUG_stop"])
        if np.isnan(a0) or np.isnan(a1) or np.isnan(b1) or a1 <= a0:
            return
        for view in views:
            for f in sorted(glob.glob(os.path.join(ex.POSE_ROOT, sessdir, f"{sub}_{view}*pose3d_mtx.npy"))):
                toks = os.path.basename(f).split("_")
                key = f"{sess}_{toks[0]}_{toks[1]}" if cohort == "healthy" else f"{toks[0]}_{toks[1]}"
                if key not in calib:
                    continue
                P = np.load(f).astype(float)
                P = P.reshape(-1, 24, 3) if P.ndim == 2 else P
                T = len(P)
                lo, hi = int(a0), int(min(b1, T))
                if hi - lo < 30:
                    continue
                v = np.stack([vel(P[:, 0, i]) for i in range(3)], 1)     # (T, 3) m/s
                ups = {"calibration": bm.unit_vector(np.asarray(calib[key]["world_up_vector"], float)),
                       "imu": imu[key], "camera": np.array([0.0, -1.0, 0.0])}
                rec = {"cohort": cohort, "session": sess, "subject": sub, "view": view, "key": key}
                seg = v[lo:hi]
                for i, ax in enumerate("xyz"):
                    r = seg[:, i] - run_mean(seg[:, i])
                    rec[f"jitter_{ax}"] = float(np.sqrt(np.nanmean(r ** 2)))
                for name, u in ups.items():
                    rec[f"uz_{name}"] = float(abs(u[2]))
                    vu = v @ u
                    rec[f"peak_s2s_{name}"] = float(np.nanmax(vu[int(a0):int(min(a1, T))]))
                    r = vu[lo:hi] - run_mean(vu[lo:hi])
                    rec[f"jitter_up_{name}"] = float(np.sqrt(np.nanmean(r ** 2)))
                rows.append(rec)
                if (sess, sub) == FIG_SUBJECT and view in ("adt", "chd"):
                    t0, t1 = max(0, lo - 90), min(T, hi + 90)
                    fig_data[view] = {"t": (np.arange(t0, t1) - a0) / FPS,
                                      "cal": (v @ ups["calibration"])[t0:t1], "imu": (v @ ups["imu"])[t0:t1],
                                      "vz": v[t0:t1, 2], "s2s": ((a0 - a0) / FPS, (a1 - a0) / FPS),
                                      "s2sit": ((b0 - a0) / FPS, (b1 - a0) / FPS), "key": key,
                                      "pitch": float(np.degrees(np.arctan2(-ups["imu"][2], -ups["imu"][1])))}

    for r in csv.DictReader(open(ex.GT_CSV_HEALTHY, encoding="utf-8-sig")):
        do(r, "healthy", r["Date"], ex.HEALTHY_SESSIONS[r["Date"]], r["subject###"], ("adt", "chd"))
    for r in csv.DictReader(open(ex.GT_CSV_STROKE, encoding="utf-8-sig")):
        do(r, "stroke", "stroke", ex.STROKE_DIR, r["subject###"], ("adt", "chd", "single001"))

    groups = {}
    for rec in rows:
        g = f"{rec['cohort']} {rec['session']} {rec['view']}" if rec["cohort"] == "healthy" else f"stroke {rec['view']}"
        groups.setdefault(g, []).append(rec)
    keys = ["jitter_x", "jitter_y", "jitter_z", "uz_calibration", "uz_imu", "jitter_up_calibration", "jitter_up_imu",
            "peak_s2s_camera", "peak_s2s_calibration", "peak_s2s_imu"]
    summary = {g: {"n": len(rs), **{k: float(np.nanmedian([r[k] for r in rs])) for k in keys}} for g, rs in groups.items()}
    print("group medians: pelvis-velocity jitter per camera axis (m/s, RMS about a 0.5-s running mean, TUG window); "
          "depth component |u_z| of each vertical; jitter of v_up; peak upward pelvis velocity in sit2standTUG (m/s)")
    print(f"{'group':26s} {'n':>3s} | {'jit x':>6s} {'jit y':>6s} {'jit z':>6s} | {'uz cal':>6s} {'uz imu':>6s} | "
          f"{'jitup cal':>9s} {'jitup imu':>9s} | {'pk cam':>6s} {'pk cal':>6s} {'pk imu':>6s}")
    for g, s in summary.items():
        print(f"{g:26s} {s['n']:3d} | {s['jitter_x']:6.3f} {s['jitter_y']:6.3f} {s['jitter_z']:6.3f} | "
              f"{s['uz_calibration']:6.2f} {s['uz_imu']:6.2f} | {s['jitter_up_calibration']:9.3f} {s['jitter_up_imu']:9.3f} | "
              f"{s['peak_s2s_camera']:6.2f} {s['peak_s2s_calibration']:6.2f} {s['peak_s2s_imu']:6.2f}")
    json.dump({"rows": rows, "summary": summary}, open(OUT, "w"), indent=1)
    print("wrote", OUT)

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.0), sharex=True)
    for ax, view, title in zip(axes, ("adt", "chd"), ("high-angle camera", "side-view camera")):
        d = fig_data.get(view)
        if d is None:
            continue
        ax.axvspan(*d["s2s"], color="0.85", lw=0)
        ax.axvspan(*d["s2sit"], color="0.85", lw=0)
        ax.plot(d["t"], d["vz"], color="0.6", lw=0.8, label="depth velocity $v_z$ (camera axis)")
        ax.plot(d["t"], d["cal"], color="tab:blue", lw=1.2, label="$v_{up}$, calibration vector (pitch 6°)")
        ax.plot(d["t"], d["imu"], color="tab:red", lw=1.2, label=f"$v_{{up}}$, IMU vector (pitch {d['pitch']:.0f}°)")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_ylabel("pelvis velocity (m/s)")
        ax.set_title(f"{title}: {d['key']} (grey: annotated sit-to-stand and stand-to-sit)", fontsize=9)
        ax.legend(fontsize=7, loc="upper right", frameon=False)
    axes[-1].set_xlabel("time from the annotated sit-to-stand start (s)")
    fig.tight_layout()
    fig.savefig(FIG, dpi=160)
    print("wrote", FIG)


if __name__ == "__main__":
    main()
