#!/usr/bin/env python
"""Build manuscript_tex/tables_by_method/: the phase-scalar tables (healthy vs stroke, high-angle view) under three
settings, each in its own subfolder, so they can be compared side by side (user request 2026-09-17).

  notebook_imu_tinetti_rise/   the co-author's notebook as it is set (IMU vertical; sit-to-stand = the first Tinetti
                               rise, label 4; stand-to-sit = the TUG sit-down): its per-subject values (from
                               checks/notebook_values_dump.py --label 4) and a group table in the layout of
                               tab_bio_group built from them. The notebook computes per-subject values and group
                               mean/CI curves only; the mean +- SD, Cliff's delta and Mann-Whitney p are added here.
  ours_imu_tug_rise/           our pipeline (transitions_extracted_imu.pkl): IMU vertical, TUG rise and TUG sit-down,
                               the manuscript roster (tug_common.REPORT_STROKE, BAD_EVENTS dropped); the generated
                               tables copied as they are (tab_bio_group_imu, tab_turn_extent_imu, tab_bio_agreement_imu)
                               plus per-subject csvs.
  ours_calibration_tug_rise/   the same with the stored calibration vertical (transitions_extracted.pkl; the tables in
                               main.tex: tab_bio_group, tab_turn_extent, tab_bio_agreement).
Also writes comparison_headline.csv (the headline scalars across the three settings) and README.md.
Run with the silvertraj python, after checks/notebook_values_dump.py --label 4.
"""
import os
import pickle
import re
import shutil
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tug_common as tc  # noqa: E402
import make_tables as mt  # noqa: E402  (EVENTS, SCALARS, TURN_SCALARS, cliffs_delta, pfmt; nothing is executed)

XG = tc.XG
T = tc.TABLES
TA = os.path.join(XG, "transition_align_work")
OUT = os.path.join(XG, "manuscript_tex", "tables_by_method")
FPS = 30.0
SUB = {"notebook": "notebook_imu_tinetti_rise", "imu": "ours_imu_tug_rise", "cal": "ours_calibration_tug_rise"}
for d in SUB.values():
    os.makedirs(os.path.join(OUT, d), exist_ok=True)


def key_of(fn):
    return "stroke_" + fn.split("_")[0] if fn.startswith("patient") else "_".join(fn.split("_")[:3])


def in_roster(key):
    return (not key.startswith("stroke_")) or key[len("stroke_"):] in tc.REPORT_STROKE


def group_rows(df, event_name, scalars, groupcol="group"):
    """Rows of a tab_bio_group-style table from per-subject values: (event, scalar, healthy cell, stroke cell, delta, p)."""
    rows = []
    for col, name, nd in scalars:
        h = df.loc[df[groupcol] == "healthy", col].to_numpy(float); s = df.loc[df[groupcol] == "stroke", col].to_numpy(float)
        h, s = h[np.isfinite(h)], s[np.isfinite(s)]
        if len(h) < 3 or len(s) < 3:
            continue
        _, p = stats.mannwhitneyu(h, s, alternative="two-sided")
        rows.append({"event": event_name, "scalar": name, "healthy_mean": np.mean(h), "healthy_sd": np.std(h, ddof=1), "healthy_n": len(h),
                     "stroke_mean": np.mean(s), "stroke_sd": np.std(s, ddof=1), "stroke_n": len(s), "cliffs_delta": mt.cliffs_delta(s, h), "p": p, "nd": nd,
                     "healthy_cell": f"{np.mean(h):.{nd}f} $\\pm$ {np.std(h, ddof=1):.{nd}f} ({len(h)})",
                     "stroke_cell": f"{np.mean(s):.{nd}f} $\\pm$ {np.std(s, ddof=1):.{nd}f} ({len(s)})"})
    return rows


def write_tex(rows, path, note=None):
    lines = ["\\begin{tabular}{llcccc}", "\\toprule",
             "Event & Biomarker & Healthy (mean $\\pm$ SD, $n$) & Stroke (mean $\\pm$ SD, $n$) & Cliff's $\\delta$ & $p$ (Mann--Whitney) \\\\", "\\midrule"]
    last = None
    for r in rows:
        if last is not None and r["event"] != last:
            lines.append("\\midrule")
        lab = r["event"] if r["event"] != last else ""
        last = r["event"]
        lines.append(f"{lab} & {r['scalar']} & {r['healthy_cell']} & {r['stroke_cell']} & {r['cliffs_delta']:+.2f} & {mt.pfmt(r['p'])} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    if note:
        lines.insert(0, f"% {note}")
    open(path, "w").write("\n".join(lines) + "\n")


def rows_to_csv(rows, path):
    pd.DataFrame(rows).drop(columns=["nd"]).to_csv(path, index=False, float_format="%.4f")


# ------------------------------------------------------------------ 1. the notebook's setting
nb = pd.read_csv(os.path.join(T, "notebook_values_tinetti_imu.csv"))
nb["key"] = nb["filename"].map(key_of)
nb = nb[nb["key"].map(in_roster)].copy()
nb["group"] = np.where(nb["group"] == "control", "healthy", "stroke")
nb["s2s_duration_s"] = nb["s2s_n_frames"] / FPS
nb["s2s_peak_up_ms"] = nb["s2s_peak_upward_velocity"] / 1000.0
nb["st2s_duration_s"] = nb["st2s_n_frames"] / FPS
nb["st2s_peak_down_ms"] = nb["st2s_peak_downward_velocity"] / 1000.0
NB_S2S = [("s2s_duration_s", "Duration (s)", 2), ("s2s_peak_up_ms", "Peak vertical pelvis velocity (m/s)", 2),
          ("s2s_min_knee_deg", "Minimum knee angle ($^\\circ$)", 0), ("s2s_lean_ap_peak_abs_lean_deg", "Maximum forward trunk lean, notebook definition ($^\\circ$)", 0),
          ("s2s_lean_lr_peak_abs_lean_deg", "Peak absolute left--right lean ($^\\circ$)", 1)]
NB_ST2S = [("st2s_duration_s", "Duration (s)", 2), ("st2s_peak_down_ms", "Peak vertical pelvis velocity (m/s)", 2),
           ("st2s_height_range", "Pelvis descent (mm)", 0), ("st2s_descent50_time_s", "Time to 50\\% descent (s)", 2),
           ("st2s_lean_peak_ap_abs_lean_deg", "Maximum forward trunk lean, notebook definition ($^\\circ$)", 0),
           ("st2s_lean_peak_lr_abs_lean_deg", "Peak absolute left--right lean ($^\\circ$)", 1)]
rows_nb = group_rows(nb, "First Tinetti sit-to-stand (sit2stand01)", NB_S2S) + group_rows(nb, "TUG stand-to-sit", NB_ST2S)
d = os.path.join(OUT, SUB["notebook"])
write_tex(rows_nb, os.path.join(d, "tab_bio_group_notebook.tex"),
          "notebook setting (IMU vertical; sit-to-stand = first Tinetti rise, label 4; stand-to-sit = stand2sitTUG); per-subject values from the notebook's cells, group statistics added by build_tables_by_method.py")
rows_to_csv(rows_nb, os.path.join(d, "tab_bio_group_notebook.csv"))
nb.to_csv(os.path.join(d, "per_subject_values_notebook.csv"), index=False)
shutil.copy(os.path.join(T, "notebook_values_tinetti_imu.csv"), os.path.join(d, "notebook_dataframes_all_columns.csv"))

# ------------------------------------------------------------------ 2 and 3. our pipeline, two verticals
def per_subject_from_pickle(pkl_path):
    pk = pickle.load(open(pkl_path, "rb"))
    recs = []
    for label, ename, scalars in mt.EVENTS:
        for key, e in pk["events"]["gt"][label].items():
            if not in_roster(key) or (key, e["gt_name"]) in tc.BAD_EVENTS:
                continue
            row = {"key": key, "group": pk["cohort_of"][key], "event": label, "gt_name": e["gt_name"], "start_f": e["start_f"], "end_f": e["end_f"]}
            row.update({k: e["scalars"].get(k) for k in e["scalars"]})
            if label in ("sit2stand#2", "stand2sit#3"):
                sg = e["signals"]
                row["max_nbLeanAP_notebook_definition"] = float(np.nanmax(sg["nbLeanAP"])) if np.any(np.isfinite(sg["nbLeanAP"])) else np.nan
                row["max_abs_nbLeanLR_notebook_definition"] = float(np.nanmax(np.abs(sg["nbLeanLR"]))) if np.any(np.isfinite(sg["nbLeanLR"])) else np.nan
            recs.append(row)
    return pd.DataFrame(recs), pk["meta"]


def ours(tag, pkl_name, sfx):
    d = os.path.join(OUT, SUB[tag])
    df, meta = per_subject_from_pickle(os.path.join(TA, pkl_name))
    df.to_csv(os.path.join(d, "per_subject_values_pipeline.csv"), index=False)
    rows = []
    for label, ename, scalars in mt.EVENTS:
        sub = df[df["event"] == label].copy()
        if label.startswith(("sit2stand", "stand2sit")):
            sub["peak_pelvis_v_up"] = sub["peak_pelvis_v_up"].abs()
        rows += group_rows(sub, ename, scalars)
    rows_to_csv(rows, os.path.join(d, "tab_bio_group_recomputed.csv"))
    # the manuscript's own generated tables, copied as they are
    for name in ("tab_bio_group", "tab_turn_extent", "tab_bio_agreement"):
        shutil.copy(os.path.join(T, f"{name}{sfx}.tex"), os.path.join(d, f"{name}{sfx}.tex"))
    # check: the recomputed cells equal the cells of the generated tab_bio_group tex
    tex = open(os.path.join(T, f"tab_bio_group{sfx}.tex")).read()
    cells = re.findall(r"& ((?:\d|\.)+ \$\\pm\$ (?:\d|\.)+ \(\d+\)) & ((?:\d|\.)+ \$\\pm\$ (?:\d|\.)+ \(\d+\)) &", tex)
    mine = [(r["healthy_cell"], r["stroke_cell"]) for r in rows]
    ok = cells == mine
    print(f"{SUB[tag]}: {len(rows)} rows; pickle vertical = {meta.get('vertical')}, view = {meta.get('pose_view')}; recomputed cells equal the generated tex: {ok}")
    if not ok:
        for a, b in zip(cells, mine):
            if a != b:
                print("   tex:", a, "| recomputed:", b)
    return rows


rows_imu = ours("imu", "transitions_extracted_imu.pkl", "_imu")
rows_cal = ours("cal", "transitions_extracted.pkl", "")

# ------------------------------------------------------------------ headline comparison across the three settings
def pick(rows, event_sub, scalar_sub):
    for r in rows:
        if event_sub in r["event"] and scalar_sub in r["scalar"]:
            return r
    return None


HEAD = [("sit-to-stand", "Duration"), ("sit-to-stand", "Peak vertical pelvis velocity"), ("sit-to-stand", "Minimum knee angle"),
        ("sit-to-stand", "Maximum forward trunk lean"), ("stand-to-sit", "Duration"), ("stand-to-sit", "Peak vertical pelvis velocity"),
        ("stand-to-sit", "Maximum forward trunk lean")]
comp = []
for ev_sub, sc_sub in HEAD:
    row = {"event": ev_sub, "scalar": sc_sub}
    for tag, rows in (("notebook_imu_tinetti_rise", rows_nb), ("ours_imu_tug_rise", rows_imu), ("ours_calibration_tug_rise", rows_cal)):
        r = pick(rows, ev_sub, sc_sub)
        row[f"{tag}: healthy"] = f"{r['healthy_mean']:.{r['nd']}f} ({r['healthy_n']})" if r else "--"
        row[f"{tag}: stroke"] = f"{r['stroke_mean']:.{r['nd']}f} ({r['stroke_n']})" if r else "--"
        row[f"{tag}: p"] = mt.pfmt(r["p"]).replace("$", "") if r else "--"
    comp.append(row)
pd.DataFrame(comp).to_csv(os.path.join(OUT, "comparison_headline.csv"), index=False)
print(pd.DataFrame(comp).to_string(index=False))

open(os.path.join(OUT, "README.md"), "w").write(f"""# tables_by_method — the phase-scalar tables under three settings (2026-09-17)

High-angle view, 56 controls and the 14 patients with a high-angle recording (patient004-017), healthy vs stroke.
Built by scripts/build_tables_by_method.py; nothing in tables/ or the manuscript was changed.

| subfolder | vertical axis | sit-to-stand phase | stand-to-sit phase | who computes the values |
|---|---|---|---|---|
| notebook_imu_tinetti_rise/ | IMU (the notebook's USE_IMU_WORLD_UP = True) | first Tinetti rise (sit2stand01, notebook ACTION_LABEL = 4) | TUG sit-down (stand2sitTUG) | the co-author's notebook cells, run as they are (checks/notebook_values_dump.py --label 4) |
| ours_imu_tug_rise/ | IMU (extract_transitions.py --vertical imu) | TUG rise (sit2standTUG) | TUG sit-down | our pipeline (transitions_extracted_imu.pkl, make_tables.py --vertical imu) |
| ours_calibration_tug_rise/ | the stored calibration constant (6.1 deg for every camera) | TUG rise | TUG sit-down | our pipeline (transitions_extracted.pkl, make_tables.py); these are the tables in main.tex |

Files per subfolder:
- notebook: `tab_bio_group_notebook.tex/.csv` (group table in the layout of the manuscript's tab_bio_group; the notebook
  gives per-subject values and mean/CI curves only, so mean +- SD, Cliff's delta and Mann-Whitney p are added here),
  `per_subject_values_notebook.csv`, `notebook_dataframes_all_columns.csv` (every column of the notebook's summary
  dataframes for all 70 subjects).
- ours: the generated `tab_bio_group*.tex`, `tab_turn_extent*.tex`, `tab_bio_agreement*.tex` copied unchanged from
  tables/, `tab_bio_group_recomputed.csv` (the same cells recomputed from the pickle, checked equal to the tex), and
  `per_subject_values_pipeline.csv` (every event scalar per subject, plus the notebook-definition lean columns
  `max_nbLeanAP_notebook_definition` and `max_abs_nbLeanLR_notebook_definition`, which the manuscript table does not use).

Definitions that differ between the notebook and our tables (see the session notes of 2026-09-17): the table's
"maximum forward trunk lean" is the Word draft's definition (pelvis-to-neck axis, hips-based right axis, 5-frame boxcar
on positions); the notebook's is the trunk-centroid axis with a hips-and-shoulders right axis, running-median smoothed
(available in our per-subject csvs as the notebook-definition columns). The knee angle is computed on boxcar-smoothed
positions in our tables and on raw positions in the notebook (about 1.9 deg higher minimum in ours). The hip angle and the
trunk speed exist only in our tables; the pelvis descent and the time to 50 % descent only in the notebook's.
Rosters: the notebook's sit-to-stand includes subject036 (its first Tinetti rise is annotated; its TUG rise is not);
ours drop the two declared typo events (subject017 stand-to-sit, subject036 sit-to-stand) and the two-frame TUG rise of
subject028 is not a usable event.

comparison_headline.csv: the headline scalars across the three settings (healthy / stroke means with n, and p).
""")
print("wrote", OUT)
