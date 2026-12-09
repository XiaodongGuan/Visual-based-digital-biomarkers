"""Per-subject comparison of the co-author's notebook values (checks/notebook_values_dump.py, TUG rise, IMU
vertical) with the pipeline's transitions_extracted_imu.pkl (same phase, same vertical): bout frames, peak upward
pelvis velocity, minimum knee angle, maximum forward lean (paper and notebook conventions), stand-to-sit peak
downward velocity and pelvis height range. Run with the silvertraj python."""
import os, pickle, sys
import numpy as np
import pandas as pd
sys.path.insert(0, "/path/to/project/XG_hotasTUG/transition_align_work")
import biomarkers as bm

XG = "/path/to/project/XG_hotasTUG"
nb = pd.read_csv(os.path.join(XG, "manuscript_tex", "tables", "notebook_values_tug_imu.csv"))
pk = pickle.load(open(os.path.join(XG, "transition_align_work", "transitions_extracted_imu.pkl"), "rb"))
ev = pk["events"]["gt"]


def key_of(fn):
    return "stroke_" + fn.split("_")[0] if fn.startswith("patient") else "_".join(fn.split("_")[:3])


ap_col = next(c for c in nb.columns if c.startswith("s2s_lean_") and "ap" in c.lower() and "abs" in c.lower())
lr_col = next(c for c in nb.columns if c.startswith("s2s_lean_") and "lr" in c.lower() and "abs" in c.lower())
print("notebook lean columns used:", ap_col, "|", lr_col)
rows = []
for _, r in nb.iterrows():
    k = key_of(r["filename"])
    e = ev["sit2stand#2"].get(k); f = ev["stand2sit#3"].get(k)
    row = {"key": k, "group": r["group"]}
    if e is not None:
        s = e["scalars"]; sg = e["signals"]
        row.update({"nb_s2s_start": r["s2s_bout_start_f"], "nb_s2s_end": r["s2s_bout_end_f_incl"] + 1, "pl_s2s_start": e["start_f"], "pl_s2s_end": e["end_f"],
                    "nb_peak_up": r["s2s_peak_upward_velocity"], "pl_peak_up": s["peak_pelvis_v_up"] * 1000.0,
                    "nb_min_knee": r["s2s_min_knee_deg"], "pl_min_knee": s["min_knee"],
                    "nb_max_ap_abs": r[ap_col], "nb_max_ap_signed": r.get("s2s_max_ap_lean_deg_signed", np.nan),
                    "pl_max_leanAP_paper": s["max_leanAP"], "pl_max_nbLeanAP": float(np.nanmax(sg["nbLeanAP"])),
                    "pl_max_absnbLeanAP": float(np.nanmax(np.abs(sg["nbLeanAP"]))),
                    "nb_lr_abs": r[lr_col], "pl_max_absnbLeanLR": float(np.nanmax(np.abs(sg["nbLeanLR"])))})
    if f is not None:
        s = f["scalars"]; sg = f["signals"]
        h = bm.moving_average_nan(np.asarray(sg["pelvis_h"], float))
        row.update({"nb_st2s_start": r["st2s_start_frame"], "nb_st2s_end": r["st2s_end_frame"] + 1, "pl_st2s_start": f["start_f"], "pl_st2s_end": f["end_f"],
                    "nb_peak_down": r["st2s_peak_downward_velocity"], "pl_peak_down": -s["peak_pelvis_v_up"] * 1000.0,
                    "nb_height_range": r["st2s_height_range"], "pl_height_range": float(np.nanmax(h) - np.nanmin(h))})
    rows.append(row)
d = pd.DataFrame(rows)
d.to_csv(os.path.join(XG, "manuscript_tex", "tables", "notebook_vs_pipeline_tug_imu.csv"), index=False)


def cmp(a, b, label, unit="", mask=None):
    x, y = d[a].to_numpy(float), d[b].to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(y)
    if mask is not None: ok &= mask
    x, y = x[ok], y[ok]
    diff = y - x
    r = np.corrcoef(x, y)[0, 1] if len(x) > 2 else np.nan
    print(f"  {label:52s} n={len(x):2d}  r={r:6.3f}  median|diff|={np.median(np.abs(diff)):7.2f}{unit}  max|diff|={np.max(np.abs(diff)):7.2f}{unit}  mean nb={np.mean(x):8.2f} pipeline={np.mean(y):8.2f}")


same_s2s = (d["nb_s2s_start"] == d["pl_s2s_start"]) & (d["nb_s2s_end"] == d["pl_s2s_end"])
same_st2s = (d["nb_st2s_start"] == d["pl_st2s_start"]) & (d["nb_st2s_end"] == d["pl_st2s_end"])
print(f"\nsubjects matched: {d['pl_s2s_start'].notna().sum()} sit-to-stand, {d['pl_st2s_start'].notna().sum()} stand-to-sit "
      f"(notebook rows {len(nb)}; pipeline keys {len(ev['sit2stand#2'])})")
print(f"identical sit-to-stand bout frames: {int(same_s2s.sum())}; identical stand-to-sit frames: {int(same_st2s.sum())}")
print("bouts that differ (notebook csv v1/v2 vs pipeline csv v0/v3):")
for _, r in d[~same_s2s & d["pl_s2s_start"].notna()].iterrows():
    print(f"   s2s {r['key']:26s} notebook {int(r['nb_s2s_start'])}-{int(r['nb_s2s_end'])}  pipeline {int(r['pl_s2s_start'])}-{int(r['pl_s2s_end'])}")
for _, r in d[~same_st2s & d["pl_st2s_start"].notna()].iterrows():
    print(f"   st2s {r['key']:25s} notebook {int(r['nb_st2s_start'])}-{int(r['nb_st2s_end'])}  pipeline {int(r['pl_st2s_start'])}-{int(r['pl_st2s_end'])}")
print("\n=== all matched subjects ===")
cmp("nb_peak_up", "pl_peak_up", "sit-to-stand peak upward pelvis velocity", " mm/s")
cmp("nb_min_knee", "pl_min_knee", "sit-to-stand minimum knee angle (mean L/R)", " deg")
cmp("nb_max_ap_abs", "pl_max_nbLeanAP", "max AP lean: notebook vs pipeline nbLeanAP (notebook def.)", " deg")
cmp("nb_max_ap_abs", "pl_max_leanAP_paper", "max AP lean: notebook vs pipeline leanAP (paper def., the table)", " deg")
cmp("nb_lr_abs", "pl_max_absnbLeanLR", "max |LR lean|: notebook vs pipeline nbLeanLR", " deg")
cmp("nb_peak_down", "pl_peak_down", "stand-to-sit peak downward pelvis velocity", " mm/s")
cmp("nb_height_range", "pl_height_range", "stand-to-sit pelvis height range", " mm")
print("\n=== subjects whose bout frames are identical in both csv versions ===")
cmp("nb_peak_up", "pl_peak_up", "sit-to-stand peak upward pelvis velocity", " mm/s", same_s2s.to_numpy())
cmp("nb_min_knee", "pl_min_knee", "sit-to-stand minimum knee angle", " deg", same_s2s.to_numpy())
cmp("nb_max_ap_abs", "pl_max_nbLeanAP", "max AP lean, notebook def. both sides", " deg", same_s2s.to_numpy())
cmp("nb_peak_down", "pl_peak_down", "stand-to-sit peak downward pelvis velocity", " mm/s", same_st2s.to_numpy())
print("\n=== group means, notebook vs pipeline (this pickle, IMU vertical, TUG rise) ===")
for g in ("control", "stroke"):
    m = d["group"] == g
    print(f"  {g:8s} peak up {d.loc[m,'nb_peak_up'].mean():7.1f} vs {d.loc[m,'pl_peak_up'].mean():7.1f} mm/s | min knee {d.loc[m,'nb_min_knee'].mean():5.1f} vs {d.loc[m,'pl_min_knee'].mean():5.1f} | "
          f"max AP lean nb-def {d.loc[m,'nb_max_ap_abs'].mean():5.1f} vs {d.loc[m,'pl_max_nbLeanAP'].mean():5.1f}, paper-def {d.loc[m,'pl_max_leanAP_paper'].mean():5.1f} | peak down {d.loc[m,'nb_peak_down'].mean():7.1f} vs {d.loc[m,'pl_peak_down'].mean():7.1f}")
