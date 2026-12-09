#!/usr/bin/env python
"""Extra analyses of 2026-12-01: the LaTeX side. Reads reports/extra_gait_swing_2026-12-01.json and
reports/biomarker_tug_corr_2026-12-01.json (run extra_gait_swing.py and biomarker_tug_corr.py first) and writes, in
reports/extra_2026-12-01/:
  numbers_extra.tex            macros, all prefixed 'ex' (none collides with tables/numbers.tex; asserted)
  tab_extra_swing.tex          swing measures: controls against patients, manual and automatic windows, agreement
  tab_extra_swing_tinetti.tex  cadence and swing measures against the Tinetti gait score and items (Spearman)
  tab_extra_tug_corr.tex       24 biomarkers + step + swing measures against the stopwatch TUG time (Spearman)
Every claim that the README of the extra analyses makes is asserted here. Nothing in tables/ is written.
Run on the Linux box (silvertraj): python scripts/checks/extra_tex.py
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(MT, "scripts"))
sys.path.insert(0, HERE)
import make_tables as mt  # noqa: E402  (PROFILE_MACRO, GAIT, p_rel, p_tab)
from extra_gait_swing import DATE, OUTDIR, REP, SWING, TIN_ITEMS  # noqa: E402

SW_MACRO = {"swing_time_s": "SwTime", "swing_frac_pct": "SwFrac", "peak_swing_speed_m_s": "SwPeak",
            "foot_lift_cm": "SwLift", "asym_swing_time": "SwAsymTime", "asym_swing_frac": "SwAsymFrac",
            "cadence": "Cad"}
GAIT_MACRO = {m: nm for m, nm, *_ in mt.GAIT}
TIN_MACRO = {"tin_gait": "TinGait", "Tinetti_gait": "TinInit", "Tinetti_stepLH": "TinStepLen",
             "Tinetti_footClear": "TinClear", "Tinetti_stepSym": "TinSym", "Tinetti_stepCont": "TinCont"}
M = {}


def macro(name, value):
    assert re.fullmatch(r"ex[A-Za-z]+", name), name
    assert name not in M, name
    M[name] = value


def rho_macros(prefix, r):
    macro(prefix + "Rho", f"{r['rho']:.2f}")
    macro(prefix + "Lo", f"{r['lo']:.2f}")
    macro(prefix + "Hi", f"{r['hi']:.2f}")
    macro(prefix + "P", mt.p_rel(r["p"]))
    macro(prefix + "Q", mt.p_rel(r["q"]))
    macro(prefix + "N", str(r["n"]))


def tex(name):
    return name.replace("%", "\\%")


def cell(r, nd=2):
    s = f"${r['rho']:.{nd}f}$ [${r['lo']:.{nd}f}$, ${r['hi']:.{nd}f}$]"
    return s + ("$^{\\dagger}$" if r["q"] < 0.05 else "$^{*}$" if r["p"] < 0.05 else "")


def main():
    sw = json.load(open(os.path.join(REP, f"extra_gait_swing_{DATE}.json")))
    tc_ = json.load(open(os.path.join(REP, f"biomarker_tug_corr_{DATE}.json")))
    g, ag = sw["groups"], sw["agreement"]

    # ---------------- plausibility and coverage
    pl = sw["plausibility"]
    macro("exSwFracCtrlMedian", f"{pl['H']['swing_frac_median']:.1f}")
    macro("exSwFracCtrlQone", f"{pl['H']['swing_frac_iqr'][0]:.1f}")
    macro("exSwFracCtrlQthree", f"{pl['H']['swing_frac_iqr'][1]:.1f}")
    macro("exSwFracCtrlCycles", str(pl["H"]["n_cycles"]))
    macro("exSwTimeCtrlMedian", f"{pl['H']['swing_time_median']:.2f}")
    macro("exCycleCtrlMedian", f"{pl['H']['cycle_median']:.2f}")
    macro("exCyclePatMedian", f"{pl['S']['cycle_median']:.2f}")
    assert 32 <= pl["H"]["swing_frac_median"] < 38, "README: controls' swing fraction a few points below 38-40 %"
    cov = sw["coverage"]
    assert cov["chd:manual"]["H"]["cycle"] == 52 and cov["chd:manual"]["S"]["cycle"] == 17
    macro("exAutoNH", str(cov["chd:auto_bounds"]["H"]["n"]))
    macro("exAutoNS", str(cov["chd:auto_bounds"]["S"]["n"]))
    macro("exCamNH", str(cov["adt:manual"]["H"]["swing"]))
    macro("exCamNS", str(cov["adt:manual"]["S"]["swing"]))

    # ---------------- group comparisons and agreement
    for m, name, nd, _ in SWING:
        w = SW_MACRO[m]
        c, a = g[f"manual:{m}"], g[f"auto_bounds:{m}"]
        macro(f"ex{w}H", f"{c['mean_h']:.{nd}f}")
        macro(f"ex{w}SdH", f"{c['sd_h']:.{nd}f}")
        macro(f"ex{w}S", f"{c['mean_s']:.{nd}f}")
        macro(f"ex{w}SdS", f"{c['sd_s']:.{nd}f}")
        macro(f"ex{w}P", mt.p_rel(c["p"]))
        macro(f"ex{w}Q", mt.p_rel(c["q"]))
        macro(f"ex{w}Auroc", f"{c['auroc']:.2f}")
        macro(f"ex{w}AdjGmr", f"{c['adj_gmr']:.2f}")
        macro(f"ex{w}AdjGmrLo", f"{c['adj_gmr_lo']:.2f}")
        macro(f"ex{w}AdjGmrHi", f"{c['adj_gmr_hi']:.2f}")
        macro(f"ex{w}AdjP", mt.p_rel(c["adj_p"]))
        macro(f"ex{w}AutoP", mt.p_rel(a["p"]))
        macro(f"ex{w}AutoAuroc", f"{a['auroc']:.2f}")
        macro(f"ex{w}CamR", f"{ag['adt_vs_chd_participant:' + m]['r']:.2f}")
        macro(f"ex{w}CamRho", f"{ag['adt_vs_chd_participant:' + m]['rho']:.2f}")
        if f"auto_vs_manual:{m}" in ag:
            macro(f"ex{w}AgreeR", f"{ag['auto_vs_manual:' + m]['r']:.2f}")
            macro(f"ex{w}AgreeRho", f"{ag['auto_vs_manual:' + m]['rho']:.2f}")
            macro(f"ex{w}CamRWalk", f"{ag['adt_vs_chd:' + m]['r']:.2f}")
        if "speed_adjusted" in c:
            s = c["speed_adjusted"]
            macro(f"ex{w}SpdGmr", f"{s['gmr']:.2f}")
            macro(f"ex{w}SpdGmrLo", f"{s['lo']:.2f}")
            macro(f"ex{w}SpdGmrHi", f"{s['hi']:.2f}")
            macro(f"ex{w}SpdP", mt.p_rel(s["p"]))
        for grp, gw in (("H", "Ctrl"), ("S", "Pat")):
            macro(f"ex{w}SpeedRho{gw}", f"{sw['vs_speed'][m + ':' + grp]['rho']:.2f}")
    # claims of the README
    spd = {m: g[f"manual:{m}"]["speed_adjusted"] for m in ("swing_time_s", "peak_swing_speed_m_s", "foot_lift_cm")}
    assert spd["foot_lift_cm"]["p"] < 0.05 and spd["foot_lift_cm"]["gmr"] < 1, "foot lift lower at equal age and speed"
    assert spd["swing_time_s"]["p"] > 0.5 and spd["peak_swing_speed_m_s"]["p"] > 0.5, \
        "swing time and peak swing speed add nothing beyond walking speed"
    assert g["manual:swing_frac_pct"]["p"] > 0.5, "the swing fraction (mean of the sides) does not differ"
    assert all(ag[f"adt_vs_chd_participant:{m}"]["r"] < 0.4 for m in ("asym_swing_time", "asym_swing_frac")), \
        "the asymmetry measures do not agree between the cameras"
    assert all(g[f"manual:{m}"]["p"] > 0.05 for m in ("asym_swing_time", "asym_swing_frac")), \
        "the asymmetry measures do not differ between the groups"
    assert ag["adt_vs_chd:peak_swing_speed_m_s"]["r"] < 0.2 < 0.8 < ag["adt_vs_chd_participant:peak_swing_speed_m_s"]["r"]
    assert g["manual:foot_lift_cm"]["q"] < 0.05 and g["auto_bounds:foot_lift_cm"]["p"] < 0.001
    assert ag["adt_vs_chd_participant:foot_lift_cm"]["r"] > 0.7 and ag["auto_vs_manual:foot_lift_cm"]["r"] > 0.9

    lines = ["\\begin{tabular}{lcccccccccc}", "\\toprule",
             f" & \\multicolumn{{6}}{{c}}{{Manual walk windows (52 / 17)}} & "
             f"\\multicolumn{{2}}{{c}}{{Automated ({M['exAutoNH']} / {M['exAutoNS']})}} & "
             "\\multicolumn{2}{c}{Agreement, $\\rho$} \\\\",
             "\\cmidrule(lr){2-7} \\cmidrule(lr){8-9} \\cmidrule(lr){10-11}",
             "Measure & Controls & Patients & $p$ & $q$ & AUROC & Age-adj.\\ ratio & $p$ & AUROC & "
             "Auto--manual & Camera \\\\", "\\midrule"]
    for m, name, nd, _ in SWING:
        c, a = g[f"manual:{m}"], g[f"auto_bounds:{m}"]
        agr = f"{ag['auto_vs_manual:' + m]['rho']:.2f}" if f"auto_vs_manual:{m}" in ag else "--"
        lines.append(f"{tex(name)} & {mt._pm(c['mean_h'], c['sd_h'], nd)} & {mt._pm(c['mean_s'], c['sd_s'], nd)} & "
                     f"{mt.p_tab(c['p'])} & {mt.p_tab(c['q'])} & {c['auroc']:.2f} & "
                     f"{c['adj_gmr']:.2f} ({c['adj_gmr_lo']:.2f}--{c['adj_gmr_hi']:.2f}) & {mt.p_tab(a['p'])} & "
                     f"{a['auroc']:.2f} & {agr} & {ag['adt_vs_chd_participant:' + m]['rho']:.2f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(OUTDIR, "tab_extra_swing.tex"), "w").write("\n".join(lines) + "\n")

    # ---------------- Tinetti
    cp, ca = sw["corr_patients"], sw["corr_all"]
    for m in ["cadence"] + [m for m, *_ in SWING]:
        for c, _ in TIN_ITEMS:
            rho_macros(f"ex{SW_MACRO[m]}{TIN_MACRO[c]}", cp[f"{m}:{c}"])
            if "rho" in ca[f"{m}:{c}"]:
                rho_macros(f"ex{SW_MACRO[m]}{TIN_MACRO[c]}All", ca[f"{m}:{c}"])
    ctl = sw["tinetti_controls"]
    macro("exCtrlTinGaitCeilN", str(ctl["tin_gait"][12]))
    macro("exCtrlTinGaitMin", str(min(i for i, n in enumerate(ctl["tin_gait"]) if n)))
    macro("exPatTinGaitNTenPlus", str(sum(sw["tinetti_patients"]["tin_gait"][10:])))
    assert ctl["Tinetti_stepLH"] == [0, 0, 52] and ctl["Tinetti_footClear"] == [0, 0, 52], \
        "README: every control scores 2 on step length and foot clearance"
    assert cp["cadence:tin_gait"]["p"] > 0.05 and cp["cadence:Tinetti_stepCont"]["p"] < 0.05 \
        and cp["cadence:Tinetti_stepCont"]["q"] > 0.05, "cadence: step continuity only, not after BH"
    assert ca["cadence:tin_gait"]["q"] < 0.05, "cadence correlates with the gait score over all 69"
    assert min(v["q"] for v in cp.values() if "q" in v) > 0.05, "no patient correlation survives BH"
    assert cp["foot_lift_cm:Tinetti_footClear"]["p"] > 0.05, "foot lift does not follow the foot-clearance item"
    fl = sw["foot_lift_full_clearance"]
    macro("exLiftFullClearN", str(fl["n_full"]))
    macro("exLiftFullClearBelowCtrlMinN", str(fl["n_below_ctrl_min"]))
    macro("exLiftCtrlMin", f"{fl['ctrl_min']:.1f}")
    macro("exLiftCtrlOldN", str(fl["ctrl_age60_n"]))
    macro("exLiftCtrlOldMin", f"{fl['ctrl_age60_min']:.1f}")
    macro("exLiftCtrlOldMax", f"{fl['ctrl_age60_max']:.1f}")
    assert fl["n_full"] == 12 and fl["n_below_ctrl_min"] == 8 and fl["ctrl_age60_min"] > g["manual:foot_lift_cm"]["mean_s"] + 2
    cols = TIN_ITEMS
    lines = ["\\begin{tabular}{l" + "c" * (len(cols) + 1) + "}", "\\toprule",
             f" & \\multicolumn{{{len(cols)}}}{{c}}{{17 patients}} & All 69 \\\\",
             f"\\cmidrule(lr){{2-{len(cols) + 1}}} \\cmidrule(lr){{{len(cols) + 2}-{len(cols) + 2}}}",
             "Measure & " + " & ".join(n for _, n in cols) + " & Tinetti gait total \\\\", "\\midrule"]
    for m, name in [("cadence", "Cadence, steps/min")] + [(m, n) for m, n, *_ in SWING]:
        lines.append(f"{tex(name)} & " + " & ".join(cell(cp[f"{m}:{c}"]) for c, _ in cols) + f" & {cell(ca[m + ':tin_gait'])} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(OUTDIR, "tab_extra_swing_tinetti.tex"), "w").write("\n".join(lines) + "\n")

    # ---------------- stopwatch TUG time
    cs, call = tc_["corr"]["patients"], tc_["corr"]["all"]
    names = {}
    for x in tc_["measures"]:
        k = x["key"]
        w = mt.PROFILE_MACRO.get(k) or GAIT_MACRO.get(k) or SW_MACRO[k]
        names[k] = w
        rho_macros(f"ex{w}TugPat", cs[k])
        rho_macros(f"ex{w}TugAll", call[k])
    bio = [x["key"] for x in tc_["measures"] if x["kind"] == "biomarker"]
    dur = [k for k in bio if k.startswith("dur_")]
    post = [k for k in bio if any(s in k for s in ("leanAP", "leanLR", "min_hip", "min_knee", "R_minus_L"))]
    assert len(post) == 10
    macro("exTugPatDurRhoMin", f"{min(cs[k]['rho'] for k in dur):.2f}")
    macro("exTugPatDurRhoMax", f"{max(cs[k]['rho'] for k in dur):.2f}")
    macro("exTugPatPostureAbsMax", f"{max(abs(cs[k]['rho']) for k in post):.2f}")
    macro("exTugAllPostureAbsMax", f"{max(abs(call[k]['rho']) for k in post):.2f}")
    macro("exTugPatBioNQ", str(sum(cs[k]["q"] < 0.05 for k in bio)))
    macro("exTugAllBioNQ", str(sum(call[k]["q"] < 0.05 for k in bio)))
    macro("exTugNMeasures", str(len(tc_["measures"])))
    assert all(cs[k]["p"] > 0.05 for k in post) and all(call[k]["q"] > 0.05 for k in post), \
        "README: no posture biomarker follows the stopwatch time"
    aa = tc_["anchor_to_anchor_auto"]
    for sub, w in (("rise_sit", "Aa"), ("all_four_anchors", "AaFull")):
        for pop, pw in (("all", ""), ("controls", "H"), ("patients", "S")):
            r = aa[f"{sub}:{pop}"]
            macro(f"ex{w}SwRho{pw}", f"{r['rho']:.3f}")
            macro(f"ex{w}SwN{pw}", str(r["n"]))
    tin = tc_["corr_tinetti_patients"]
    macro("exTinPatPostureAbsMax", f"{max(abs(tin[c][k]['rho']) for c in tin for k in post):.2f}")
    ce = tc_["tinetti_ceiling"]
    lo = ce["controls_loo_n_dev"]
    macro("exCeilN", str(len(ce["patients"])))
    macro("exCeilAboveCtrlMaxN", str(sum(p["n_dev"] > lo["max"] for p in ce["patients"])))
    macro("exCeilAboveCtrlPninetyfiveN", str(sum(p["n_dev"] > lo["p95"] for p in ce["patients"])))
    macro("exCtrlLooNdevMax", str(lo["max"]))
    macro("exCtrlLooNdevPninetyfive", f"{lo['p95']:.1f}")
    lines = ["\\begin{tabular}{lcccccc}", "\\toprule",
             " & \\multicolumn{3}{c}{17 patients} & \\multicolumn{3}{c}{All 69} \\\\",
             "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7}",
             "Measure & $\\rho$ [95\\% CI] & $p$ & $q$ & $\\rho$ [95\\% CI] & $p$ & $q$ \\\\", "\\midrule"]
    grp = None
    for x in tc_["measures"]:
        k = x["key"]
        label = {"biomarker": next(c["group"] for c in json.load(open(os.path.join(mt.OUT, "deviation_profile.json")))["columns"]
                                   if c["key"] == k) if x["kind"] == "biomarker" else None,
                 "step": "steps", "swing": "swing"}[x["kind"]]
        if label != grp:
            grp = label
            lines.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{{grp[0].upper() + grp[1:]}}}}} \\\\")
        name = x["name"].split(" (")[0]
        a, b = cs[k], call[k]
        lines.append(f"\\quad {tex(name)} & {cell(a)} & {mt.p_tab(a['p'])} & {mt.p_tab(a['q'])} & {cell(b)} & "
                     f"{mt.p_tab(b['p'])} & {mt.p_tab(b['q'])} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(OUTDIR, "tab_extra_tug_corr.tex"), "w").write("\n".join(lines) + "\n")

    # ---------------- macros: no collision with the manuscript's
    have = set(re.findall(r"\\newcommand\{\\(\w+)\}", open(os.path.join(mt.OUT, "numbers.tex")).read()))
    assert not (set(M) & have), set(M) & have
    with open(os.path.join(OUTDIR, "numbers_extra.tex"), "w") as fh:
        fh.write("% auto-generated by scripts/checks/extra_tex.py (extra analyses of 2026-12-01) -- do not edit by hand\n")
        for k, v in sorted(M.items()):
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    print(f"wrote numbers_extra.tex ({len(M)} macros), tab_extra_swing.tex, tab_extra_swing_tinetti.tex, "
          f"tab_extra_tug_corr.tex in {OUTDIR}")


if __name__ == "__main__":
    main()
