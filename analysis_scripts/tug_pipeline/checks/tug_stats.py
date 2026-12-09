import csv, numpy as np
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))
import tug_common as tc  # noqa: E402  (GT_CSV_HEALTHY)
FPS = 30
TUG = ["sitting02","sit2standTUG","walkTUG","turn01TUG","walk02TUG","turn02TUG","stand2sitTUG","sitting03"]
WALK = ["Fwalking01","walkTUG","walk02TUG","Fwalk02"]
STAND = ["standing01","standFeetTogether","nudge","standing02","standFeetApart","standing03","standing04"]
SIT = ["sitting01","sitting02","sitting03"]
TRANS = ["stand2sit01","sit2stand01","stand2sit02","sit2standTUG","stand2sitTUG","Fsit2stand02"]
TURN = ["turnSpot","turn01TUG","turn02TUG"]
def num(x):
    try: return float(x)
    except: return np.nan
def run(path, label):
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    phases = WALK+STAND+SIT+TRANS+TURN
    def span(r, p):
        a = num(r.get(p+"_start")); b = num(r.get(p+"_stop", r.get("Fwalk_stop") if p=="Fwalk02" else None))
        return a, b
    tot_whole = dict(walk=0, stand=0, sit=0, trans=0, turn=0)
    tot_tug = dict(walk=0, stand=0, sit=0, trans=0, turn=0, gap=0)
    tot_tugB = dict(walk=0, stand=0, sit=0, trans=0, turn=0, gap=0)
    spansA, spansB, whole, sit02, sit03, adj1, adj2, n_ok = [], [], [], [], [], 0, 0, 0
    for r in rows:
        vals = {p: span(r, p) for p in phases}
        if any(np.isnan(vals[p][0]) or np.isnan(vals[p][1]) for p in TUG):
            continue
        n_ok += 1
        allst = [vals[p][0] for p in phases if not np.isnan(vals[p][0])]
        allsp = [vals[p][1] for p in phases if not np.isnan(vals[p][1])]
        whole.append((max(allsp)-min(allst))/FPS)
        A = (vals["sit2standTUG"][0], vals["sitting03"][1])     # co-author's window (sitting02_stop .. sitting03_stop)
        B = (vals["sitting02"][0], vals["sitting03"][1])        # with the whole sitting02
        spansA.append((A[1]-A[0])/FPS); spansB.append((B[1]-B[0])/FPS)
        sit02.append((vals["sitting02"][1]-vals["sitting02"][0])/FPS)
        sit03.append((vals["sitting03"][1]-vals["sitting03"][0])/FPS)
        adj1 += int(vals["sitting02"][1] == vals["sit2standTUG"][0])
        f2 = num(r.get("Fsit2stand02_start")); adj2 += int(vals["sitting03"][1] == f2)
        def add(tot, win, cls, p):
            a, b = vals[p]
            if np.isnan(a) or np.isnan(b): return 0
            lo, hi = max(a, win[0]), min(b, win[1])
            d = max(0, hi-lo); tot[cls] += d; return d
        for cls, lst in [("walk",WALK),("stand",STAND),("sit",SIT),("trans",TRANS),("turn",TURN)]:
            for p in lst:
                a, b = vals[p]
                if not (np.isnan(a) or np.isnan(b)): tot_whole[cls] += b-a
                dA = add(tot_tug, A, cls, p); dB = add(tot_tugB, B, cls, p)
        tot_tug["gap"] += (A[1]-A[0]) - sum(tot_tug[c] for c in ["walk","stand","sit","trans","turn"]) + 0  # computed below properly
    # recompute gap totals properly
    tot_tug["gap"] = sum(spansA)*FPS - sum(tot_tug[c] for c in ["walk","stand","sit","trans","turn"])
    tot_tugB["gap"] = sum(spansB)*FPS - sum(tot_tugB[c] for c in ["walk","stand","sit","trans","turn"])
    print(f"== {label}: {len(rows)} rows, {n_ok} with complete TUG annotation")
    print(f"whole annotated span s: median {np.median(whole):.1f} range {min(whole):.1f}-{max(whole):.1f}")
    print(f"TUG window A (sit2standTUG_start..sitting03_stop) s: median {np.median(spansA):.1f} range {min(spansA):.1f}-{max(spansA):.1f}, total {sum(spansA)/60:.1f} min")
    print(f"TUG window B (sitting02_start..sitting03_stop) s: median {np.median(spansB):.1f} range {min(spansB):.1f}-{max(spansB):.1f}, total {sum(spansB)/60:.1f} min")
    print(f"sitting02 s: median {np.median(sit02):.1f} range {min(sit02):.1f}-{max(sit02):.1f}; sitting03 s: median {np.median(sit03):.1f} range {min(sit03):.1f}-{max(sit03):.1f}")
    print(f"sitting02_stop == sit2standTUG_start in {adj1}/{n_ok}; sitting03_stop == Fsit2stand02_start in {adj2}/{n_ok}")
    for name, tot in [("WHOLE", tot_whole), ("TUG A", tot_tug), ("TUG B", tot_tugB)]:
        scored = tot["walk"]+tot["stand"]+tot["sit"]
        print(f"{name}: frames walk {tot['walk']:.0f} stand {tot['stand']:.0f} sit {tot['sit']:.0f} | trans {tot['trans']:.0f} turn {tot['turn']:.0f} gap {tot.get('gap',float('nan')):.0f} | "
              f"v1-scored {scored:.0f}: walk {tot['walk']/scored:.2f} stand {tot['stand']/scored:.2f} sit {tot['sit']/scored:.2f}")
run(tc.GT_CSV_HEALTHY, "healthy")
run("/path/to/project/XG_hotasTUG/data/annotations_patients.csv", "stroke")
