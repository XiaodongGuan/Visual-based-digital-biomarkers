import csv, glob, json, os, numpy as np
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))
import tug_common as tc  # noqa: E402  (GT_CSV_HEALTHY)
ROOT = "/path/to/project/XG_hotasTUG"
D = os.path.join(ROOT, "data/metrabs_pose_data")
POSE = os.path.join(D, "pose_data_study_smpl24")
calib = json.load(open(os.path.join(D, "calibration_data.json")))
imu = np.load(os.path.join(D, "imu_data_all_mean.npy"), allow_pickle=True)
keys = list(calib)
assert len(keys) == len(imu)
mism = [(k, r["filename"]) for k, r in zip(keys, imu) if not k.endswith(r["filename"].replace(".mkv", ""))]
print("index-matched calibration/IMU pairs:", len(keys), "suffix mismatches:", len(mism), mism[:3])
ORDER, SIGN = (1, 2, 0), (-1.0, 1.0, -1.0)     # the notebook's remap (cell 23)
def unit(v): return v / np.linalg.norm(v)
def imu_up(k, rec):
    a = np.array([rec["imu_data"]["acc_x"], rec["imu_data"]["acc_y"], rec["imu_data"]["acc_z"]], float)
    u = unit(a[list(ORDER)] * np.array(SIGN))
    R = np.array(calib[k]["extrinsic_matrix"], float)[:3, :3]; ext = unit(-R[:, 1])
    return -u if np.dot(u, ext) < 0 else u, float(np.linalg.norm(a))
UP = {k: imu_up(k, r) for k, r in zip(keys, imu)}
def ang(a, b): return float(np.degrees(np.arccos(np.clip(np.dot(unit(a), unit(b)), -1, 1))))
print("IMU norm range: %.2f..%.2f m/s2" % (min(v[1] for v in UP.values()), max(v[1] for v in UP.values())))
for grp, sel in [("adt", lambda k: "adt" in k), ("chd", lambda k: "chd" in k), ("single", lambda k: "single" in k)]:
    a = [ang(UP[k][0], np.array(calib[k]["world_up_vector"], float)) for k in keys if sel(k)]
    print(f"angle IMU-up vs JSON-up, {grp}: n={len(a)} median {np.median(a):.1f} range {min(a):.1f}..{max(a):.1f} deg")
def num(x):
    try: return float(x)
    except: return np.nan
def load(f):
    P = np.load(f); return P.reshape(-1, 24, 3) if P.ndim == 2 else P
def elev(P, a, b, up):
    a, b = int(a), int(b)
    if not (b > a and b < len(P)): return np.nan
    seg = P[a:b+1, 0, :]; seg = seg[~np.isnan(seg).any(1)]
    if len(seg) < 10: return np.nan
    v = np.nanmedian(seg[-5:], 0) - np.nanmedian(seg[:5], 0)
    return float(np.degrees(np.arcsin(np.dot(unit(v), unit(up)))))
def trunk_stand(P, r, up):
    fr = []
    for p in ["standing01","standing02","standing03","standing04"]:
        a, b = num(r[p+"_start"]), num(r[p+"_stop"])
        if not (np.isnan(a) or np.isnan(b)) and b > a: fr += list(range(int(a), min(int(b)+1, len(P))))
    t = np.nanmean(P[fr, 12, :] - P[fr, 0, :], 0)
    return ang(t, up)
res = {}
def run(rows, sessdir_of, keyfmt, tagfmt):
    for r in rows:
        sub, sess = r["subject###"], r["Date"]
        for view in ("adt", "chd"):
            fs = sorted(glob.glob(os.path.join(POSE, sessdir_of(sess), f"{sub}_{view}*pose3d*.npy")))
            ks = [k for k in keys if k.startswith(keyfmt(sess, sub, view))]
            if not fs or not ks: continue
            P = load(fs[0]); uj = np.array(calib[ks[0]]["world_up_vector"], float); ui = UP[ks[0]][0]
            res.setdefault(tagfmt(sess, view), []).append((
                elev(P, num(r["walkTUG_start"]), num(r["walkTUG_stop"]), uj), elev(P, num(r["walk02TUG_start"]), num(r["walk02TUG_stop"]), uj),
                elev(P, num(r["walkTUG_start"]), num(r["walkTUG_stop"]), ui), elev(P, num(r["walk02TUG_start"]), num(r["walk02TUG_stop"]), ui),
                trunk_stand(P, r, uj), trunk_stand(P, r, ui)))
h = list(csv.DictReader(open(tc.GT_CSV_HEALTHY, encoding="utf-8-sig")))
run(h, lambda s: f"{s}_study", lambda s, sub, v: f"{s}_{sub}_{v}", lambda s, v: f"healthy {s} {v}")
s = list(csv.DictReader(open(os.path.join(ROOT, "data/annotations_patients.csv"), encoding="utf-8-sig")))
run(s, lambda s: "session3_study", lambda s, sub, v: f"{sub}_{v}", lambda s, v: f"stroke {v}")
print("\npelvis-path elevation (deg, 0 = level) and standing-trunk angle to 'up' (deg), medians over recordings")
print(f"{'group':24s} {'n':>3s} | JSON up: out   back  trunk | IMU up: out   back  trunk")
for k, v in res.items():
    a = np.array(v, float); m = np.nanmedian(a, 0)
    print(f"{k:24s} {len(a):3d} | {m[0]:+6.1f} {m[1]:+6.1f} {m[4]:6.1f} | {m[2]:+6.1f} {m[3]:+6.1f} {m[5]:6.1f}")
