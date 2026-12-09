"""Dump the co-author's notebook's per-subject sit-to-stand / stand-to-sit values for every subject (56 controls +
14 high-angle patients), by running the notebook's own cells (same mechanism as docx_figures_reproduced/
reproduce_docx_figures.py), with the TUG rise (label 10) and the notebook's IMU vertical, so that they can be
compared with the pipeline's transitions_extracted_imu.pkl (checks/notebook_vs_pipeline.py).
Writes manuscript_tex/tables/notebook_values_tug_imu.csv. Run with the silvertraj python (about 2 minutes)."""
import contextlib, io, json, os, sys, types
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")

XG = "/path/to/project/XG_hotasTUG"
NB = os.path.join(XG, "tinetti_kinematic.ipynb")
OUT = os.path.join(XG, "manuscript_tex", "tables", "notebook_values_tug_imu.csv")
S2S_LABEL = int(sys.argv[sys.argv.index("--label") + 1]) if "--label" in sys.argv else 10
if "--out" in sys.argv:
    OUT = sys.argv[sys.argv.index("--out") + 1]

ipyw = types.ModuleType("ipywidgets"); ipyw.interact = lambda *a, **k: None; ipyw.__getattr__ = lambda name: (lambda *a, **k: None)
sys.modules["ipywidgets"] = ipyw
ipy = types.ModuleType("IPython"); ipyd = types.ModuleType("IPython.display")
ipyd.display = lambda *a, **k: None; ipyd.clear_output = lambda *a, **k: None
ipy.display = ipyd; ipy.get_ipython = lambda: None; ipy.version_info = (8, 24, 0)
sys.modules["IPython"] = ipy; sys.modules["IPython.display"] = ipyd
cells = json.load(open(NB))["cells"]
G = {"__name__": "__notebook__"}
LOG = io.StringIO()


def run_cell(i, patch=None):
    src = "".join(cells[i]["source"])
    if patch:
        src = patch(src)
    with contextlib.redirect_stdout(LOG):
        exec(compile(src, f"<cell {i}>", "exec"), G)


def sub(old, new):
    def f(s):
        assert s.count(old) == 1, (old, s.count(old)); return s.replace(old, new)
    return f


MAC = "/path/to/project"
run_cell(2); run_cell(4); run_cell(8); run_cell(10); run_cell(16)
run_cell(18, lambda s: s.replace(f'"{MAC}/expt02"', f'"{XG}"').replace(f'"{MAC}/data/metrabs_pose_data"', f'"{XG}/data/metrabs_pose_data"'))
run_cell(20); run_cell(23); run_cell(24)
run_cell(26, lambda s: s.replace(f"{MAC}/data/", f"{XG}/data/"))
run_cell(27)
n = len(G["pdat_mtx"]); names = [str(f) for f in G["selected_filenames"]]
G["GROUPS"] = G["normalise_analysis_groups"]({"control": list(range(56)), "stroke": list(range(56, n))}, valid_subject_count=n)
run_cell(34, sub("ACTION_LABEL = 4", f"ACTION_LABEL = {S2S_LABEL}")); run_cell(36); run_cell(40); run_cell(42); run_cell(59); run_cell(63)

rows = {}
for i in range(n):
    rows[i] = {"subject_idx": i, "filename": names[i], "group": "control" if i < 56 else "stroke", "world_up_source": G["world_up_source"]}
for _, r in G["group_summary_df"].iterrows():
    i = int(r["subject_idx"]); rows[i].update({f"s2s_{k}": r[k] for k in r.index if k not in ("group", "subject_idx")})
for _, r in G["lean_subject_summary_df"].iterrows():
    i = int(r["subject_idx"]); rows[i].update({f"s2s_lean_{k}": r[k] for k in r.index if k not in ("group", "subject_idx")})
for _, r in G["stand2sit_summary_df"].iterrows():
    i = int(r["subject_idx"]); rows[i].update({f"st2s_{k}": r[k] for k in r.index if k not in ("group", "subject_idx", "subject_name")})
for _, r in G["stand2sit_trunk_lean_summary_df"].iterrows():
    i = int(r["subject_idx"]); rows[i].update({f"st2s_lean_{k}": r[k] for k in r.index if k not in ("group", "subject_idx", "subject_name", "action_label", "bout_id")})
items = []
for gname, sub in G["subject_traces"].items():          # keyed by group, then subject
    if isinstance(sub, dict):
        items += [(int(i), tr) for i, tr in sub.items()]
    else:
        items += [(int(tr["subject_idx"]), tr) for tr in sub]
for i, tr in items:
    v = G["pelvis_velocity_by_subject"][i]
    fi = np.asarray(v["frame_idx"])
    rows[int(i)].update({"s2s_bout_start_f": int(fi[0]), "s2s_bout_end_f_incl": int(fi[-1]), "s2s_n_frames": int(len(fi)),
                         "s2s_min_knee_deg": float(np.nanmin(tr["knee_angle_deg"])), "s2s_knee_n": int(np.isfinite(tr["knee_angle_deg"]).sum())})
for i, res in G["trunk_lean_by_subject"].items():
    ap = np.asarray(res.get("anterior_posterior_lean_deg", res.get("anterior_posterior_lean_plot_deg", [])), float)
    if ap.size:
        rows[int(i)]["s2s_max_ap_lean_deg_signed"] = float(np.nanmax(ap))
df = pd.DataFrame(sorted(rows.values(), key=lambda r: r["subject_idx"]))
df.to_csv(OUT, index=False)
print(f"wrote {OUT}: {len(df)} subjects, {len(df.columns)} columns; s2s label {S2S_LABEL}, vertical {G['world_up_source']}")
print("columns:", list(df.columns))
print("trunk_lean_by_subject result keys:", list(next(iter(G["trunk_lean_by_subject"].values())).keys())[:20])
