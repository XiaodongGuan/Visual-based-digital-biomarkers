import csv, numpy as np
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))
import tug_common as tc  # noqa: E402  (GT_CSV_HEALTHY)
FPS=30
TUG = ["sitting02","sit2standTUG","walkTUG","turn01TUG","walk02TUG","turn02TUG","stand2sitTUG","sitting03"]
def num(x):
    try: return float(x)
    except: return np.nan
for path,label in [(tc.GT_CSV_HEALTHY,"healthy"),
                   ("/path/to/project/XG_hotasTUG/data/annotations_patients.csv","stroke")]:
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    print("==", label)
    g1, g2, overl = [], [], 0
    for r in rows:
        v = {p:(num(r[p+"_start"]), num(r[p+"_stop"])) for p in TUG}
        f2 = num(r["Fsit2stand02_start"])
        sid = r["Date"]+"_"+r["subject###"]
        bad = [p for p in TUG if v[p][1] < v[p][0]]
        seq = [v[p][0] for p in TUG]+[v["sitting03"][1]]
        nonmono = any(seq[i+1] < seq[i] for i in range(len(seq)-1))
        ov = [ (TUG[i],TUG[i+1]) for i in range(len(TUG)-1) if v[TUG[i+1]][0] < v[TUG[i]][1] ]
        if ov: overl += 1
        if bad or nonmono:
            print("  ODD", sid, {p:v[p] for p in TUG}, "Fsit2stand02_start", f2)
        g1.append((v["sit2standTUG"][0]-v["sitting02"][1])/FPS)
        g2.append((f2-v["sitting03"][1])/FPS)
    print(f"  gap sitting02_stop->sit2standTUG_start s: median {np.nanmedian(g1):.2f} range {np.nanmin(g1):.2f}..{np.nanmax(g1):.2f}")
    print(f"  gap sitting03_stop->Fsit2stand02_start s: median {np.nanmedian(g2):.2f} range {np.nanmin(g2):.2f}..{np.nanmax(g2):.2f}")
    print(f"  rows with overlapping consecutive TUG phases: {overl}/{len(rows)}")
