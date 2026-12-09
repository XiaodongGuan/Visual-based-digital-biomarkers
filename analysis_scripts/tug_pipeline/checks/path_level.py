import csv, glob, json, os, numpy as np
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))
import tug_common as tc  # noqa: E402  (GT_CSV_HEALTHY)
ROOT = "/path/to/project/XG_hotasTUG"
POSE = os.path.join(ROOT, "data/metrabs_pose_data/pose_data_study_smpl24")
calib = json.load(open(os.path.join(ROOT, "data/metrabs_pose_data/calibration_data.json")))
def num(x):
    try: return float(x)
    except: return np.nan
def load(f):
    P = np.load(f); return P.reshape(-1, 24, 3) if P.ndim == 2 else P
def elev(P, a, b, up):
    a, b = int(a), int(b)
    if b <= a or b >= len(P): return np.nan
    seg = P[a:b+1, 0, :]; seg = seg[~np.isnan(seg).any(1)]
    if len(seg) < 10: return np.nan
    v = np.nanmedian(seg[-5:], 0) - np.nanmedian(seg[:5], 0)   # net pelvis displacement over the walk
    return float(np.degrees(np.arcsin(np.dot(v, up) / np.linalg.norm(v) / np.linalg.norm(up))))
res = {}
def run(rows, sessdir_of, keyfmt, tagfmt):
    for r in rows:
        sub = r["subject###"]; sess = r["Date"]
        for view in ("adt", "chd"):
            fs = sorted(glob.glob(os.path.join(POSE, sessdir_of(sess), f"{sub}_{view}*pose3d*.npy")))
            keys = [k for k in calib if k.startswith(keyfmt(sess, sub, view))]
            if not fs or not keys: continue
            up = np.array(calib[keys[0]]["world_up_vector"], float); P = load(fs[0])
            e_out = elev(P, num(r["walkTUG_start"]), num(r["walkTUG_stop"]), up)
            e_back = elev(P, num(r["walk02TUG_start"]), num(r["walk02TUG_stop"]), up)
            res.setdefault(tagfmt(sess, view), []).append((e_out, e_back))
h = list(csv.DictReader(open(tc.GT_CSV_HEALTHY, encoding="utf-8-sig")))
run(h, lambda s: f"{s}_study", lambda s, sub, v: f"{s}_{sub}_{v}", lambda s, v: f"healthy {s} {v}")
s = list(csv.DictReader(open(os.path.join(ROOT, "data/annotations_patients.csv"), encoding="utf-8-sig")))
run(s, lambda s: "session3_study", lambda s, sub, v: f"{sub}_{v}", lambda s, v: f"stroke {v}")
print("elevation of the pelvis path against the calibration world-up plane (deg; 0 = level). walk out / walk back")
for k, v in res.items():
    a = np.array(v, float)
    print(f"{k:24s} n={len(a):2d}  out: median {np.nanmedian(a[:,0]):+6.1f} (IQR {np.nanpercentile(a[:,0],25):+5.1f}..{np.nanpercentile(a[:,0],75):+5.1f})   back: median {np.nanmedian(a[:,1]):+6.1f} (IQR {np.nanpercentile(a[:,1],25):+5.1f}..{np.nanpercentile(a[:,1],75):+5.1f})")
