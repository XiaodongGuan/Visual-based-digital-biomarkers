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
def unit(v): return v / np.linalg.norm(v)
def ang(a, b): return float(np.degrees(np.arccos(np.clip(np.dot(unit(a), unit(b)), -1, 1))))
def frames(r, phases):
    out = []
    for p in phases:
        a, b = num(r.get(p+"_start")), num(r.get(p+"_stop", r.get("Fwalk_stop") if p == "Fwalk02" else None))
        if not (np.isnan(a) or np.isnan(b)) and b > a: out += list(range(int(a), int(b)+1))
    return np.array(out, int)
def load(f):
    P = np.load(f)
    if P.ndim == 2 and P.shape[1] == 72: P = P.reshape(-1, 24, 3)
    return P
def check(tag, r, f, key):
    P = load(f); T = len(P)
    st = frames(r, ["standing01","standing02","standing03","standing04"]); st = st[st < T]
    wk = frames(r, ["Fwalking01","walkTUG","walk02TUG","Fwalk02"]); wk = wk[wk < T]
    trunk = P[:, 12, :] - P[:, 0, :]                      # neck - pelvis (SMPL-24)
    tm = np.nanmean(trunk[st], axis=0)
    ank = np.concatenate([P[wk, 7, :], P[wk, 8, :]], axis=0); ank = ank[~np.isnan(ank).any(1)]
    c = ank.mean(0); _, _, vt = np.linalg.svd(ank - c, full_matrices=False); n = vt[-1]
    if np.dot(n, tm) < 0: n = -n
    up = np.array(calib[key]["world_up_vector"], float) if key in calib else None
    cam_up = np.array([0, -1, 0.])
    print(f"{tag:32s} T={T:5d} shape={P.shape[1:]} | trunk(stand) vs world_up {ang(tm, up):5.1f} deg | floor-normal vs world_up {ang(n, up):5.1f} | trunk vs floor-normal {ang(tm, n):5.1f} | trunk vs camera-up {ang(tm, cam_up):5.1f} | floor-normal vs camera-up {ang(n, cam_up):5.1f}")
rows = list(csv.DictReader(open(tc.GT_CSV_HEALTHY, encoding="utf-8-sig")))
done = 0
for r in rows:
    sess, sub = r["Date"], r["subject###"]
    for view in ("adt", "chd"):
        fs = sorted(glob.glob(os.path.join(POSE, f"{sess}_study", f"{sub}_{view}*pose3d*.npy")))
        if not fs: continue
        key = [k for k in calib if k.startswith(f"{sess}_{sub}_{view}")]
        if not key: continue
        try: check(f"{sess} {sub} {view}", r, fs[0], key[0])
        except Exception as e: print("ERR", sess, sub, view, e)
    done += 1
    if done >= 5 and sess == "session1": pass
    if done >= 24: break
srows = list(csv.DictReader(open(os.path.join(ROOT, "data/annotations_patients.csv"), encoding="utf-8-sig")))
for r in srows[3:7]:
    sub = r["subject###"]
    for view in ("adt", "chd"):
        fs = sorted(glob.glob(os.path.join(POSE, "session3_study", f"{sub}_{view}*pose3d*.npy")))
        key = [k for k in calib if sub in k and view in k]
        if fs and key:
            try: check(f"stroke {sub} {view}", r, fs[0], key[0])
            except Exception as e: print("ERR", sub, view, e)
print("calib keys sample (stroke):", [k for k in calib if "patient" in k][:4])
