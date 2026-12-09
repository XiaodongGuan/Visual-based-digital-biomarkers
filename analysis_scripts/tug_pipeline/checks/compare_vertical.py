"""Compare the number macros between the calibration vertical and the IMU vertical (next_steps.md item 1, step 4).

Reads tables/numbers.tex vs numbers_imu.tex (high-angle kinematics, 14 patients) and numbers_sideview.tex vs
numbers_sideview_imu.tex (side-view kinematics, 17 patients). Prints the headline kinematic macros side by side,
then every other macro that differs; writes tables/vertical_compare.json. Run with the silvertraj python.
"""
import json
import os
import re

T = "/path/to/project/XG_hotasTUG/manuscript_tex/tables"

# (macro stem, label, unit); H/S = healthy/stroke means, P = p-value, D = Cliff's delta, R = Pearson r
HEADLINE = [
    ("nBioStroke", "stroke patients in the kinematic tables", ""),
    ("bioSitToStandTwodurations", "TUG sit-to-stand duration", "s"),
    ("bioSitToStandTwopeakpelvisvup", "TUG sit-to-stand peak upward pelvis velocity", "m/s"),
    ("bioSitToStandTwomaxleanAP", "TUG sit-to-stand maximum forward lean", "deg"),
    ("bioSitToStandTwominhip", "TUG sit-to-stand minimum hip angle", "deg"),
    ("bioSitToStandTwominknee", "TUG sit-to-stand minimum knee angle", "deg"),
    ("bioStandToSitThreedurations", "TUG stand-to-sit duration", "s"),
    ("bioStandToSitThreepeakpelvisvup", "TUG stand-to-sit peak downward pelvis velocity", "m/s"),
    ("bioStandToSitThreemaxleanAP", "TUG stand-to-sit maximum forward lean", "deg"),
    ("bioTurnTwodurations", "TUG far turn duration (annotated window)", "s"),
    ("bioTurnTwomaxabsshoulderheadvel", "TUG far turn peak heading velocity", "deg/s"),
    ("bioTurnTwototalshoulderrot", "TUG far turn total shoulder rotation (annotated window)", "deg"),
    ("bioTurnThreedurations", "TUG near turn duration (annotated window)", "s"),
    ("extTurnOneduration", "TUG far turn duration (pose-derived extent)", "s"),
    ("extTurnOnepeakheadvel", "TUG far turn peak heading velocity (extent)", "deg/s"),
    ("extTurnOnetotalrotMed", "TUG far turn total rotation, median (extent)", "deg"),
    ("extTurnTwototalrotMed", "TUG near turn total rotation, median (extent)", "deg"),
]
AGREE = [("agreentupeakpelvisvupR", "NTU: peak pelvis velocity r"), ("agreentuminhipR", "NTU: min hip r"),
         ("agreentuminkneeR", "NTU: min knee r"), ("agreentumaxleanAPR", "NTU: max forward lean r"),
         ("agreentudurationsR", "NTU: duration r"), ("agreerulepeakpelvisvupR", "RULE: peak pelvis velocity r"),
         ("agreeruleminhipR", "RULE: min hip r"), ("agreeruleminkneeR", "RULE: min knee r"),
         ("agreerulemaxleanAPR", "RULE: max forward lean r"), ("agreentuNMatched", "NTU matched pairs"),
         ("anchorCheckN", "anchor check: TUG transitions"), ("anchorInsidePct", "anchor inside the window (%)"),
         ("anchorMedianOffsetFrames", "anchor offset from window centre, median (frames)"),
         ("anchorOffFiftyPct", "windows more than 50 frames from the extremum (%)"),
         ("extCappedTurnTwo", "near-turn extents stopped by a phase cap"), ("extNTurnTwo", "near-turn extents")]


def read(name):
    return dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", open(os.path.join(T, name)).read()))


def main():
    out = {}
    for view, a, b in (("high-angle (14 patients)", "numbers.tex", "numbers_imu.tex"),
                       ("side view (17 patients)", "numbers_sideview.tex", "numbers_sideview_imu.tex")):
        cal, imu = read(a), read(b)
        print(f"\n=== {view}: {a} (calibration vertical) vs {b} (IMU vertical) ===")
        print(f"{'biomarker':58s} {'':>4s} {'calibration':>12s} {'IMU':>12s}")
        rows = []
        for stem, label, unit in HEADLINE:
            for sfx, what in (("H", "healthy"), ("S", "stroke"), ("P", "p"), ("D", "delta"), ("", "")):
                k = stem + sfx
                if k in cal or k in imu:
                    rows.append({"macro": k, "label": label, "unit": unit, "part": what,
                                 "calibration": cal.get(k), "imu": imu.get(k)})
                    flag = "" if cal.get(k) == imu.get(k) else "  <-"
                    print(f"{label + (' [' + unit + ']' if unit else ''):58s} {what:>4s} {str(cal.get(k)):>12s} {str(imu.get(k)):>12s}{flag}")
        print("--- agreement and anchor checks ---")
        for k, label in AGREE:
            if k in cal or k in imu:
                rows.append({"macro": k, "label": label, "unit": "", "part": "",
                             "calibration": cal.get(k), "imu": imu.get(k)})
                flag = "" if cal.get(k) == imu.get(k) else "  <-"
                print(f"{label:58s} {'':>4s} {str(cal.get(k)):>12s} {str(imu.get(k)):>12s}{flag}")
        shown = {r["macro"] for r in rows}
        diff = sorted(k for k in set(cal) | set(imu) if cal.get(k) != imu.get(k))
        others = [k for k in diff if k not in shown]
        n_bio = sum(1 for k in set(cal) | set(imu) if k.startswith(("bio", "ext", "ann", "agree", "anchor", "nBio")))
        print(f"--- macros: {len(cal)} calibration, {len(imu)} IMU; {len(diff)} differ ({n_bio} kinematic macros exist); "
              f"segmentation macros differing: {sum(1 for k in diff if not k.startswith(('bio', 'ext', 'ann', 'agree', 'anchor', 'nBio')))} ---")
        for k in others:
            print(f"  {k:44s} {str(cal.get(k)):>12s} {str(imu.get(k)):>12s}")
        out[view] = {"files": [a, b], "headline": rows, "n_differ": len(diff),
                     "other_differences": [{"macro": k, "calibration": cal.get(k), "imu": imu.get(k)} for k in others]}
    json.dump(out, open(os.path.join(T, "vertical_compare.json"), "w"), indent=1)
    print(f"\nwrote {os.path.join(T, 'vertical_compare.json')}")


if __name__ == "__main__":
    main()
