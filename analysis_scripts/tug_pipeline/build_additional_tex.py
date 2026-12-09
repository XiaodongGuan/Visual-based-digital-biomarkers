"""additional.tex: the analyses added after manuscript v1104 that are not in the manuscript (user, 2026-12-01: "制作一个
additional.tex 并编译成pdf，涵盖我们新增的分析，包括邮件suggest的项目 … 以及我们之前做的tsne和tabpfn，只陈列结果和基本
解读，不用按照完整文章来写"). Results with a short reading; no full article.

Writes into <target>, a LaTeX project whose tables/numbers.tex equals the pipeline's (e.g. the user's online copy):
  additional.tex; tables/numbers_additional.tex (the numbers that numbers.tex lacks, prefix ax); tables/tab_add_*.tex;
  tables/tab_clinical_corr.tex, tab_gait.tex (copied); figures/add_*.pdf / .png (from reports/;
  run scripts/checks/additional_figures.py first). Every number comes from the pipeline outputs, and the claims of the
  words are asserted against them. Stdlib only:  python3 -I scripts/build_additional_tex.py <target>
"""
import json
import os
import re
import shutil
import sys

MT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TAB, REP = os.path.join(MT, "tables"), os.path.join(MT, "reports")
TGT = sys.argv[1]


def js(*p):
    return json.load(open(os.path.join(*p), encoding="utf-8"))


def macros(path):
    return dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}", open(path, encoding="utf-8").read()))


def listing(xs):
    xs = [str(x) for x in xs]
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


NUM = macros(os.path.join(TAB, "numbers.tex"))
CC, PATS, DP = js(TAB, "clinical_correlations.json"), js(TAB, "patients.json"), js(TAB, "deviation_profile.json")
UNS, IND = js(REP, "unsupervised_2026-11-26.json"), js(REP, "unsupervised_individual_2026-11-26.json")
TPF, AGE = js(REP, "tabpfn_2026-11-26.json"), js(REP, "tsne_age_conditioned_2026-12-01.json")
C, ROB = CC["correlations"], CC["robustness"]
MEAS = ["tug", "sit2standTUG", "walkTUG", "turn01TUG", "walk02TUG", "turn02TUG", "stand2sitTUG", "n_dev", "n_steps",
        "step_len_mm", "speed_steps_m_s"]
SCORES = ("tin_gait", "tin_bal", "nihss_ass", "mrc_leg", "mrc_arm", "moca")
sig = {s: sorted(m for m in MEAS if C[f"{m}:{s}"]["p"] < 0.05) for s in SCORES}
TUG = {p["patient"]: p["tug"] for p in PATS}
BY_SPEED = sorted(TUG, key=TUG.get)                                  # fastest first

# ---------- the claims of the text, checked ----------
# correlations
assert sig["tin_gait"] == sorted(m for m in MEAS if m != "stand2sitTUG")
assert sig["tin_bal"] == sorted(["tug", "sit2standTUG", "turn01TUG", "turn02TUG", "n_steps"])
assert sig["nihss_ass"] == ["stand2sitTUG"] and C["stand2sitTUG:nihss_ass"]["rho"] > 0
assert not sig["mrc_leg"] and not sig["mrc_arm"]
assert sig["moca"] == ["turn01TUG"] and C["turn01TUG:moca"]["rho"] < 0
assert ROB["bh_all"]["n_q05"] == 0 and ROB["bh_tinetti"]["n_q05"] == 0
assert all(v["p"] >= 0.05 for v in ROB["nihss_without_patient11"].values())
assert all(w["p"] >= 0.05 for w in ROB["williams_leg_arm"].values())
for s in ("tin_gait", "tin_bal"):                                   # lower score: longer, more, shorter, slower
    for m in sig[s]:
        assert (C[f"{m}:{s}"]["rho"] > 0) == (m in ("step_len_mm", "speed_steps_m_s")), (m, s)
P11 = [p for p in PATS if p["patient"] == 11][0]
assert P11["nihss_adm"] == P11["nihss_ass"], "patient 11: the same NIHSS at both times"
leg = sorted({min(p["mrc"]["llR"], p["mrc"]["llL"]) for p in PATS})
# lateral lean: values outside the control band (participant's own right = +)
band = {t: DP["reference"][f"{t}_leanLR_mean"] for t in ("rise", "sitdown")}
lean_out = [(p["patient"], p["group"], v) for p in PATS if p["group"] in ("left", "right") for t in ("rise", "sitdown")
            for v in [DP["profiles"][f"stroke_patient{p['patient']:03d}"].get(f"{t}_leanLR_mean")]
            if v is not None and not band[t]["p2_5"] <= v <= band[t]["p97_5"]]
assert len(lean_out) == int(NUM["leanLeftOutN"]) + int(NUM["leanRightOutN"])
assert all(v < 0 for _, _, v in lean_out), "every value outside the band points left"
# unsupervised, all participants
u24, uk, us, pa = UNS["all_24"], UNS["kinematics_18"], UNS["all_24_plus_steps"], UNS["patients_only"]
sil = u24["kmeans_silhouette_by_k"]
assert max(sil, key=sil.get) == "2" and list(u24["hdbscan"]["table"]) == ["cluster -1"], "best at k = 2; HDBSCAN: noise"
assert [x[0].split(":")[0] for x in u24["pca"]["pc1_top"]] == ["duration"] * 6, "PC1 = the six durations"
assert uk["pca"]["pc1_auroc"] < 0.7 and uk["pca"]["pc2_auroc"] > 0.9
assert all(x[0].endswith(("hip angle", "trunk lean", "knee angle", "pelvis velocity")) for x in uk["pca"]["pc1_top"][:4])
pm = UNS["age_check"]["pc1_mean"]
assert pm["controls_under_60"] < pm["controls_60_plus"] < pm["patients"]
K2ALL = u24["clusters_k2"]
# since 2026-12-02 (2024-06-02 control sheet, implausible control values left out) Ward clustering no longer gives the
# k-means / Gaussian-mixture split: it is reported on its own (WARD), the shared claims cover the other two (K2)
WARD = K2ALL["ward"]
K2 = {n: c for n, c in K2ALL.items() if n != "ward"}
pat_side = {n: max(c["table"].values(), key=lambda t: t["patients"]) for n, c in K2.items()}
mixed = sorted(set().union(*(c["patients_with_controls"] for c in K2.values())))
assert mixed == sorted(BY_SPEED[:len(mixed)]), "the patients with the controls are the fastest"
ward_side = max(WARD["table"].values(), key=lambda t: t["patients"] - t["controls"])
ward_pat = sorted(set(BY_SPEED) - set(WARD["patients_with_controls"]))
assert ward_side["controls"] == 0 and ward_side["patients"] == len(ward_pat), "Ward: a patient-only cluster"
assert set(BY_SPEED[-6:]) <= set(ward_pat), "Ward's patient cluster holds the six slowest patients"
# the patients alone
assert max(pa["kmeans_silhouette_by_k"].values()) < 0.25
pv = pa["pc1_vs"]
assert all(pv[k]["p"] < 0.05 for k in ("stopwatch TUG", "Tinetti gait", "Tinetti balance"))
assert pv["NIHSS at assessment"]["p"] >= 0.05
slow = max(pa["kmeans_k2"].values(), key=lambda c: c["median_tug"])
assert sorted(slow["patients"]) == sorted(BY_SPEED[-len(slow["patients"]):]), "the slow cluster = the slowest patients"
# each biomarker alone
ROWS = {r["key"]: r for r in IND["rows"]}
best = max(IND["rows"], key=lambda r: r["auroc"])
assert best["key"] == "turn2_peak_headvel"
TIMING = {"turn1_peak_headvel", "turn2_peak_headvel", "rise_knee_t90", "sitdown_knee_lead10"} | {r["key"] for r in IND["rows"] if r["key"].startswith("dur_")}
assert {r["key"] for r in sorted(IND["rows"], key=lambda r: -r["auroc"])[:len(TIMING)]} == TIMING, "the best ten: timing and speed"
dur = [r for r in IND["rows"] if r["key"].startswith("dur_")]
clean = [r for r in dur if r["split"]["controls_in"] == 0]
assert [r["key"] for r in dur if r not in clean] == ["dur_stand2sitTUG"]
fast5 = sorted(BY_SPEED[:5])
assert all(set(fast5) <= set(r["split"]["patients_out"]) for r in clean)
POSTURE = ("_max_leanAP", "_leanLR_mean", "_min_hip", "_min_knee", "_knee_R_minus_L")
posture = [r["auroc"] for r in IND["rows"] if r["key"].endswith(POSTURE)]
assert len(posture) == 10
spikes = sorted(((v, k, b) for k, prof in DP["profiles"].items() if not k.startswith("stroke_")
                 for b in ("turn1_peak_headvel", "turn2_peak_headvel") for v in [prof.get(b)] if v is not None and v > 600),
                reverse=True)
for b in ("turn1_peak_headvel", "turn2_peak_headvel"):              # the split cut off exactly these control values
    s, r = ROWS[b]["split"], ROWS[b]
    mine = [v for v, _, bb in spikes if bb == b]
    assert s["patients_in"] == r["n_patients"] and r["n_controls"] - s["controls_in"] == len(mine) > 0
    assert all(v > s["threshold"] for v in mine)
# TabPFN
oof, cv = TPF["tabpfn_24_oof"], TPF["cv"]
missed = sorted(oof["patients_below_half"])
assert missed == sorted(BY_SPEED[:len(missed)]), "the missed patients are the fastest"
# age
EMB = AGE["embeddings"]
NA, NB, NC = "A  t-SNE", "B  t-SNE, age-adjusted", "C  ct-SNE, age quartiles"
EA, EB, EC = EMB[NA], EMB[NB], EMB[NC]
assert EA["patients_knn"] > EB["patients_knn"] > EC["patients_knn"] > AGE["chance_patients"]
assert EA["neighbour_age_gap"] < EB["neighbour_age_gap"] < EC["neighbour_age_gap"] < AGE["random_neighbour_age_gap"]
KEYS0, AGES0 = AGE["keys"], AGE["ages"]
PAT0 = [k.startswith("stroke_") for k in KEYS0]
near_age = {}
for name, E in AGE["seed0"].items():
    near = set()
    for i in range(len(E)):
        if PAT0[i]:
            d = sorted(((E[i][0] - E[j][0]) ** 2 + (E[i][1] - E[j][1]) ** 2, j) for j in range(len(E)) if j != i)
            near |= {j for _, j in d[:5] if not PAT0[j]}
    near_age[name] = sum(AGES0[j] for j in near) / len(near)
ctl_ages = [a for a, q in zip(AGES0, PAT0) if not q]
pat_ages = [a for a, q in zip(AGES0, PAT0) if q]
ctrl_age = sum(ctl_ages) / len(ctl_ages)
# since 2026-12-02 the plotted run's C has older neighbours than B (42.9 against 39.6 y; A 44.6, all controls 37.5)
assert near_age[NA] > max(near_age[NB], near_age[NC]) and min(near_age[NB], near_age[NC]) > ctrl_age, \
    "older neighbours in A, a smaller difference in B and C"
q4 = AGE["age_quartile_counts"]["q4"]
assert q4["patients"] > q4["controls"]
assert sorted(pat_ages) == sorted(p["age"] for p in PATS)


# ---------- numbers that numbers.tex lacks ----------
def f2(x):
    return f"{x:.2f}"


def f3(x):
    return f"{x:.3f}"


def pc(x):
    return f"{x * 100:.0f}"


def yr(x):
    return f"{x:.0f}"


AX = {
    # patients and correlations
    "axPatAgeMin": yr(min(pat_ages)), "axPatAgeMax": yr(max(pat_ages)),
    "axCtlAgeMin": yr(min(ctl_ages)), "axCtlAgeMax": yr(max(ctl_ages)),
    "axWeakN": str(sum(any(g < 5 for g in p["mrc"].values()) for p in PATS)),
    "axLegLevels": str(len(leg)), "axLegGrades": listing(f"{g:.0f}" for g in leg),
    "axTinBalDevP": f3(C["n_dev:tin_bal"]["p"]),
    "axNihssSitDownP": f3(C["stand2sitTUG:nihss_ass"]["p"]),
    "axElevenNihss": f"{P11['nihss_ass']}",
    "axNoElevenSitDownRho": f2(ROB["nihss_without_patient11"]["stand2sitTUG"]["rho"]),
    "axNoElevenSitDownP": f3(ROB["nihss_without_patient11"]["stand2sitTUG"]["p"]),
    "axMocaTurnOneP": f3(C["turn01TUG:moca"]["p"]),
    "axWilliamsMinP": f3(min(w["p"] for w in ROB["williams_leg_arm"].values())),
    "axNSigAll": str(sum(v["p"] < 0.05 for v in C.values())), "axNAll": str(len(C)),
    "axBhAllM": str(ROB["bh_all"]["m"]), "axBhAllQmin": f3(ROB["bh_all"]["q_min"]),
    "axBhTinM": str(ROB["bh_tinetti"]["m"]), "axBhTinQmin": f3(min(ROB["bh_tinetti"]["q"].values())),
    "axLeanOutN": str(len(lean_out)),
    # unsupervised, all participants
    "axPcOneVar": pc(u24["pca"]["explained"][0]), "axPcOneAuroc": f2(u24["pca"]["pc1_auroc"]),
    "axTsneKnn": pc(u24["tsne"]["knn_patients_mean"]), "axChance": pc(u24["tsne"]["chance_patients"]),
    "axKtwoPatMin": str(min(t["patients"] for t in pat_side.values())),
    "axKtwoPatMax": str(max(t["patients"] for t in pat_side.values())),
    "axKtwoCtl": listing(sorted({str(t["controls"]) for t in pat_side.values()})),
    "axKtwoAriMin": f2(min(c["ari"] for c in K2.values())), "axKtwoAriMax": f2(max(c["ari"] for c in K2.values())),
    "axKtwoMixed": listing(mixed),
    "axKtwoWardPat": str(ward_side["patients"]), "axKtwoWardAri": f2(WARD["ari"]), "axKtwoWardList": listing(ward_pat),
    "axKinPcOneAuroc": f2(uk["pca"]["pc1_auroc"]), "axKinPcTwoAuroc": f2(uk["pca"]["pc2_auroc"]),
    "axAgeRho": f2(UNS["age_check"]["pc1_vs_age_in_controls"]["rho"]), "axSixtyN": str(pm["n_60_plus"]),
    # the patients alone
    "axPatSilTwo": f2(pa["kmeans_silhouette_by_k"]["2"]), "axPatSilThree": f2(pa["kmeans_silhouette_by_k"]["3"]),
    "axPatBootAri": f2(pa["bootstrap_ari_k2"]["mean"]), "axPatBootAriTen": f2(pa["bootstrap_ari_k2"]["p10"]),
    "axPatPcOneVar": pc(pa["explained"][0]), "axPatPcOneTug": f2(pv["stopwatch TUG"]["rho"]),
    "axPatPcOneTinGait": f2(pv["Tinetti gait"]["rho"]), "axPatPcOneTinBal": f2(pv["Tinetti balance"]["rho"]),
    "axPatPcOneNihss": f2(pv["NIHSS at assessment"]["rho"]),
    "axSlowN": str(len(slow["patients"])), "axSlowList": listing(sorted(slow["patients"])),
    "axSlowMedTug": f"{slow['median_tug']:.0f}",
    # each biomarker alone
    "axBestAuroc": f2(best["auroc"]), "axTurnOneAuroc": f2(ROWS["turn1_peak_headvel"]["auroc"]),
    "axKneeLeadAuroc": f2(ROWS["sitdown_knee_lead10"]["auroc"]), "axKneeExtAuroc": f2(ROWS["rise_knee_t90"]["auroc"]),
    "axDurAucMin": f2(min(r["auroc"] for r in dur)), "axDurAucMax": f2(max(r["auroc"] for r in dur)),
    "axPostureMax": f2(max(posture)),
    "axDurSplitMin": str(min(r["split"]["patients_in"] for r in clean)),
    "axDurSplitMax": str(max(r["split"]["patients_in"] for r in clean)),
    "axFastList": listing(fast5), "axSpikes": listing(f"{v:.0f}" for v, _, _ in spikes),
    "axSpikesN": {1: "one", 2: "two", 3: "three", 4: "four"}[len(spikes)],
    # age
    "axTsneA": pc(EA["patients_knn"]), "axTsneB": pc(EB["patients_knn"]), "axTsneC": pc(EC["patients_knn"]),
    "axTsneChance": pc(AGE["chance_patients"]),
    "axGapA": f"{EA['neighbour_age_gap']:.1f}", "axGapB": f"{EB['neighbour_age_gap']:.1f}",
    "axGapC": f"{EC['neighbour_age_gap']:.1f}", "axGapRandom": f"{AGE['random_neighbour_age_gap']:.1f}",
    "axNearAgeA": f"{near_age[NA]:.1f}", "axNearAgeB": f"{near_age[NB]:.1f}", "axNearAgeC": f"{near_age[NC]:.1f}",
    "axCtrlAge": f"{ctrl_age:.1f}", "axOlderN": str(sum(a > max(ctl_ages) for a in pat_ages)),
    "axQfourPat": str(q4["patients"]), "axQfourCtl": str(q4["controls"]),
    "axAlphaP": f2(AGE["alpha_prime"]), "axBetaP": f2(AGE["beta_prime"]),
    # TabPFN
    "axTabAll": f2(cv["24 biomarkers"]["TabPFN v2"]["auroc_mean"]),
    "axTabKin": f2(cv["18 kinematic (no durations)"]["TabPFN v2"]["auroc_mean"]),
    "axTabDur": f2(cv["6 phase durations"]["TabPFN v2"]["auroc_mean"]),
    "axSwAuroc": f2(TPF["reference_auroc"]["stopwatch"]), "axAgeAuroc": f2(TPF["reference_auroc"]["age"]),
    "axReps": str(TPF["repeats"]), "axFolds": str(TPF["folds"]),
    "axSharedLo": yr(TPF["shared_age"]["range"][0]), "axSharedHi": yr(TPF["shared_age"]["range"][1]),
    "axSharedNH": str(TPF["shared_age"]["n_controls"]), "axSharedNS": str(TPF["shared_age"]["n_patients"]),
    "axSharedTab": f2(TPF["shared_age"]["TabPFN v2 loo auroc"]),
    "axSharedLr": f2(TPF["shared_age"]["logistic regression loo auroc"]),
    "axSharedAge": f2(TPF["shared_age"]["age_auroc"]), "axSharedSw": f2(TPF["shared_age"]["stopwatch_auroc"]),
    "axTabMissed": listing(missed), "axTabCtlHigh": str(len(oof["controls_at_or_above_half"])),
}
assert not set(AX) & set(NUM), "macro name clash with numbers.tex"
assert AX["axTabCtlHigh"] == "1", "the text says 'control' (singular)"


# ---------- tables ----------
PHASE = {"duration": "Phase duration", "sit-to-stand": "Sit-to-stand", "stand-to-sit": "Stand-to-sit",
         "first turn": "First turn", "second turn": "Second turn"}


def tab_single():
    rows = [r"\begin{tabular}{llccccc}", r"\toprule",
            r" & & \multicolumn{2}{c}{AUROC, patients against controls} & \multicolumn{3}{c}{Label-free two-cluster split} \\",
            r"\cmidrule(lr){3-4} \cmidrule(lr){5-7}",
            r"Phase & Biomarker & Value (patients) & Anomaly score & Patients on the patient side & Controls on the patient side & ARI \\",
            r"\midrule"]
    last = None
    for r in IND["rows"]:
        g, n = r["name"].split(": ", 1)
        s = r["split"]
        rows.append(f"{PHASE[g] if g != last else ''} & {n.replace(' - ', ' $-$ ')} & {r['auroc']:.2f} ({r['patients']}) & "
                    f"{r['anomaly_auroc']:.2f} & {s['patients_in']} of {r['n_patients']} & {s['controls_in']} of {r['n_controls']} & "
                    f"${s['ari']:.2f}$ \\\\")
        last = g
    rows += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(rows)


def tab_patients():
    pipeline = open(os.path.join(TAB, "tab_patients.tex"), encoding="utf-8").read()
    rows = [r"\begin{tabular}{rrcl>{\raggedright\arraybackslash}p{3.1cm}>{\raggedright\arraybackslash}p{2.9cm}ccccccc}", r"\toprule",
            r" & & & & & & \multicolumn{2}{c}{NIHSS} & \multicolumn{2}{c}{MRC grade, right / left} & \multicolumn{2}{c}{Tinetti} & \\",
            r"\cmidrule(lr){7-8} \cmidrule(lr){9-10} \cmidrule(lr){11-12}",
            r"Patient & Age, years & Sex & Stroke & Lesion & Region & Admission & Assessment & Arm & Leg & Balance & Gait & MoCA \\",
            r"\midrule"]
    for p in PATS:
        m = p["mrc"]
        row = (f"{p['patient']} & {p['age']:.0f} & {p['sex']} & {p['type']} & {p['lesion']} & {p['region']} & "
               f"{p['nihss_adm']} & {p['nihss_ass']} & {m['ulR']:g} / {m['ulL']:g} & {m['llR']:g} / {m['llL']:g} & "
               f"{p['tin_bal']} & {p['tin_gait']} & {p['moca'] if p['moca'] is not None else '--'} \\\\")
        assert row in pipeline, ("row differs from tables/tab_patients.tex", row)
        rows.append(row)
    rows += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(rows)


def tab_tabpfn():
    models = ["TabPFN v2", "logistic regression", "random forest"]
    rows = [r"\begin{tabular}{lccc}", r"\toprule", r"Features & TabPFN v2 & Logistic regression & Random forest \\", r"\midrule"]
    for fs, lab in (("24 biomarkers", "24 biomarkers"), ("18 kinematic (no durations)", "18 kinematic biomarkers (no phase durations)"),
                    ("6 phase durations", "6 phase durations")):
        rows.append(f"{lab} & " + " & ".join(f"{cv[fs][m]['auroc_mean']:.2f} $\\pm$ {cv[fs][m]['auroc_sd']:.2f}" for m in models) + r" \\")
    rows += [r"\midrule",
             f"Stopwatch TUG time alone (no model) & \\multicolumn{{3}}{{c}}{{{TPF['reference_auroc']['stopwatch']:.2f}}} \\\\",
             f"Age alone (no model) & \\multicolumn{{3}}{{c}}{{{TPF['reference_auroc']['age']:.2f}}} \\\\", r"\bottomrule", r"\end{tabular}"]
    return "\n".join(rows)


def tab_tsne():
    rows = [r"\begin{tabular}{l>{\centering\arraybackslash}p{3.3cm}>{\centering\arraybackslash}p{3.3cm}>{\centering\arraybackslash}p{4.0cm}}",
            r"\toprule",
            r"Map & Patients' 5 nearest neighbours that are patients & Age gap to the 5 nearest neighbours, years & Mean age of the controls next to patients, years \\",
            r"\midrule"]
    for lab, e, k in (("A\\quad t-SNE", EA, NA), ("B\\quad t-SNE, age-normed", EB, NB), ("C\\quad ct-SNE, age quartiles", EC, NC)):
        rows.append(f"{lab} & {e['patients_knn'] * 100:.0f}\\% & {e['neighbour_age_gap']:.1f} & {near_age[k]:.1f} \\\\")
    rows += [r"\midrule",
             f"Random & {AGE['chance_patients'] * 100:.0f}\\% & {AGE['random_neighbour_age_gap']:.1f} & {ctrl_age:.1f} (all controls) \\\\",
             r"\bottomrule", r"\end{tabular}"]
    return "\n".join(rows)


def tab_unsup():
    sk = [u24["kmeans_silhouette_by_k"][x] for x in ("3", "4", "5", "6")]
    rows = [r"\begin{tabular}{p{5.0cm}p{10.8cm}}", r"\toprule", r"Method, fitted without labels & Result \\", r"\midrule",
            f"PCA, 24 biomarkers & PC1 explains {pc(u24['pca']['explained'][0])}\\% of the variance and is the six phase durations; AUROC of PC1 {u24['pca']['pc1_auroc']:.2f} \\\\",
            f"t-SNE (perplexity {u24['tsne']['perplexity']}, {u24['tsne']['seeds']} seeds) & {pc(u24['tsne']['knn_patients_mean'])}\\% $\\pm$ {pc(u24['tsne']['knn_patients_sd'])}\\% of a patient's 5 nearest neighbours are patients (chance {pc(u24['tsne']['chance_patients'])}\\%) \\\\",
            f"Metric MDS & {pc(u24['mds']['knn']['patients'])}\\% of a patient's 5 nearest neighbours are patients \\\\"]
    for name, lab in (("kmeans", "k-means"), ("ward", "Ward clustering"), ("gmm_diag", "Gaussian mixture")):
        t = ward_side if name == "ward" else pat_side[name]
        rows.append(f"{lab}, $k = 2$ & {t['patients']} of 17 patients and {t['controls']} of 52 controls in the patient cluster (ARI {K2ALL[name]['ari']:.2f}) \\\\")
    rows += [f"k-means, $k = 2$ to 6 & silhouette {u24['kmeans_silhouette_by_k']['2']:.2f} at $k = 2$, {min(sk):.2f} to {max(sk):.2f} for $k = 3$ to 6 \\\\",
             r"HDBSCAN & every point labelled noise \\",
             f"Isolation Forest / LOF & AUROC {u24['anomaly']['isoforest_auroc']:.2f} / {u24['anomaly']['lof_auroc']:.2f}; {u24['anomaly']['patients_in_top17_isoforest']} of the 17 most unusual participants are patients \\\\",
             f"PCA, 18 kinematic biomarkers & PC1 (posture: hip angle, forward lean) AUROC {uk['pca']['pc1_auroc']:.2f}; PC2 (speed and timing: pelvis velocities, knee timings, turn velocity) AUROC {uk['pca']['pc2_auroc']:.2f} \\\\",
             f"24 biomarkers and 3 step measures & PC1 AUROC {us['pca']['pc1_auroc']:.2f}; Gaussian mixture ARI {us['clusters_k2']['gmm_diag']['ari']:.2f}; Isolation Forest AUROC {us['anomaly']['isoforest_auroc']:.2f} \\\\",
             f"PCA and k-means, the 17 patients alone & silhouette {pa['kmeans_silhouette_by_k']['2']:.2f} ($k = 2$) and {pa['kmeans_silhouette_by_k']['3']:.2f} ($k = 3$); bootstrap ARI of the $k = 2$ split {pa['bootstrap_ari_k2']['mean']:.2f} (10th percentile {pa['bootstrap_ari_k2']['p10']:.2f}); PC1 against the stopwatch time $\\rho = {pv['stopwatch TUG']['rho']:.2f}$ \\\\",
             r"\bottomrule", r"\end{tabular}"]
    return "\n".join(rows)


# ---------- the document ----------
DOC = r"""\documentclass[11pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage[margin=2.0cm]{geometry}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{array}
\usepackage{amsmath}
\usepackage{caption}
\usepackage{xcolor}
\usepackage{enumitem}
\usepackage[hidelinks]{hyperref}
\graphicspath{{figures/}}
\input{tables/numbers.tex}
\input{tables/numbers_additional.tex}
\DeclareCaptionLabelSeparator{pipe}{ $|$ }
\captionsetup{font=small,labelfont=bf,labelsep=pipe,justification=raggedright,singlelinecheck=false}
\setlist{itemsep=2pt,topsep=3pt}
\renewcommand{\tablename}{Additional Table}
\renewcommand{\figurename}{Additional Fig.}

\title{Additional analyses\\\large Clinical correlations, lateral lean, step measures, unsupervised analyses and TabPFN}
\author{}
\date{1 December 2026}

\begin{document}
\maketitle

\noindent These pages collect the analyses added after manuscript version v1104 that are not in the manuscript: the results and a short reading, with methods only as far as needed to read them. Cohort: \nHealthySubjects{} controls and \nStrokePatients{} patients, one side-view RGB camera; phases from the manual annotation unless stated. Clinical data: the patient sheet of 13 November 2026 (final version). Every number is read from the analysis outputs.

\section{The patients}
The patients were \patMenN{} men and \patWomenN{} women aged \axPatAgeMin{} to \axPatAgeMax{} years, with ischaemic (\patIschN) or haemorrhagic (\patHaemN) strokes (Additional Table~\ref{tab:pat}). The median NIHSS score was \patNihssAdmMedian{} on presentation to hospital and \patNihssAssMedian{} closest to the study assessment. \axWeakN{} patients had an MRC grade below 5 in at least one limb, and the MoCA was available for \patMocaN.

\begin{table}[!htbp]
  \centering\small
  \caption{\textbf{The patients.} NIHSS on presentation to hospital (admission) and closest to the study assessment (assessment); MRC grade (0 to 5) of the right and the left arm and leg; Tinetti balance (0 to 16) and gait (0 to 12) scores; MoCA (0 to 30); --, not available.}
  \label{tab:pat}
  \resizebox{\textwidth}{!}{\input{tables/tab_add_patients}}
\end{table}

\section{Correlations with the clinical scores}
As suggested, the TUG measures were related to the Tinetti gait and balance totals, the NIHSS at the assessment, the limb power (does the leg relate more closely than the arm?) and the MoCA. Spearman's $\rho$ was computed in the patients ($n = \ccN$; \ccNTurnTwo{} for the second turn; \ccMocaN{} for the MoCA) between these six scores and eleven measures: the stopwatch TUG time, the six annotated phase durations, the number of deviating biomarkers ($|z| > 2$ among the 24 of the deviation profile) and the steps per walk, step length and walking speed. 95\% confidence intervals come from Fisher's $z$ transformation; $p$-values are unadjusted. For the limb power, the weaker arm and the weaker leg are those with the lower MRC grade.

\begin{table}[!htbp]
  \centering\small
  \caption{\textbf{Spearman's $\rho$ [95\% CI] between the measures and the clinical scores.} $^{*}$, $p < 0.05$ (unadjusted).}
  \resizebox{\textwidth}{!}{\input{tables/tab_clinical_corr}}
\end{table}

\begin{figure}[!htbp]
  \centering
  \includegraphics[width=0.86\textwidth]{add_corr_heatmap.pdf}
  \caption{\textbf{Correlation matrix.} Spearman's $\rho$ with the unadjusted $p$ in brackets; framed and bold, $p < 0.05$. Higher Tinetti, MRC and MoCA scores and a lower NIHSS mean less impairment; longer phases, more deviating biomarkers, more and shorter steps and slower walking mean a worse TUG.}
\end{figure}

\begin{figure}[!htbp]
  \centering
  \includegraphics[width=\textwidth]{add_corr_scatter.pdf}
  \caption{\textbf{One panel for each suggested score.} Numbers, patients. \textbf{a}, \textbf{b}, Tinetti gait; \textbf{c}, Tinetti balance; \textbf{d}, NIHSS at the assessment, patient 11 in red; \textbf{e}, MRC grade of the weaker leg (points spread sideways); \textbf{f}, MoCA.}
\end{figure}

\paragraph{Results for the suggested items.}
\begin{itemize}
  \item \textbf{Tinetti gait total.} It correlated with every measure except the stand-to-sit duration: the other five phase durations ($\rho = \ccTinGaitDurMin$ to $\ccTinGaitDurMax$), the steps per walk, step length and walking speed ($|\rho| = \ccTinGaitStepAbsMin$ to $\ccTinGaitStepAbsMax$), the number of deviating biomarkers ($\rho = \ccTinGaitDev$) and the stopwatch time ($\rho = \ccTinGaitTug$). A lower gait score went with longer phases, more deviating biomarkers, more and shorter steps and slower walking.
  \item \textbf{Tinetti balance total.} It correlated with the sit-to-stand and the two turns ($\rho = \ccTinBalDurMin$ to $\ccTinBalDurMax$), the steps per walk ($\rho = \ccTinBalSteps$) and the stopwatch time ($\rho = \ccTinBalTug$), but not with the two walks, the stand-to-sit, the step length, the walking speed or the number of deviating biomarkers ($\rho = \ccTinBalDev$, $p = \axTinBalDevP$).
  \item \textbf{NIHSS at the assessment.} It correlated only with the stand-to-sit duration ($\rho = \ccNihssSitDown$, $p = \axNihssSitDownP$), a higher score going with a longer stand-to-sit; for the other measures the largest $|\rho|$ was \ccNihssOtherMaxAbs. Without patient 11, whose NIHSS was \axElevenNihss{} on presentation and at the assessment, $\rho$ for the stand-to-sit was \axNoElevenSitDownRho{} ($p = \axNoElevenSitDownP$), and no NIHSS correlation reached $p < 0.05$.
  \item \textbf{Limb power.} Neither the MRC grade of the weaker leg nor that of the weaker arm correlated with any measure (largest $|\rho|$ \ccMrcMaxAbs). The leg did not correlate more closely than the arm for any measure (Williams' test for two dependent correlations, smallest $p = \axWilliamsMinP$). Limb power varied little: \axWeakN{} patients had a grade below 5, and the weaker-leg grade took only \axLegLevels{} values (\axLegGrades).
  \item \textbf{MoCA} (\ccMocaN{} patients). It correlated only with the first-turn duration ($\rho = \ccMocaTurnOne$, $p = \axMocaTurnOneP$), a lower score going with a longer first turn.
  \item \textbf{Multiple testing.} \axNSigAll{} of the \axNAll{} correlations had $p < 0.05$. After Benjamini--Hochberg correction none kept $q < 0.05$, neither over all \axBhAllM{} (smallest $q = \axBhAllQmin$) nor over the \axBhTinM{} Tinetti correlations alone (smallest $q = \axBhTinQmin$).
\end{itemize}
\textbf{Reading.} The TUG measures follow the Tinetti scores, which rate gait and balance, the gait score more closely than the balance score. The NIHSS and the MRC grades, which rate impairment, hardly relate to them, and the leg does not relate more closely than the arm. With 17 patients no correlation survives a correction for multiple testing, so these results are exploratory.

\section{Lateral lean by lesion side}
Mean lateral trunk lean in the sit-to-stand and in the stand-to-sit of the patients with a one-sided lesion, against the control band (2.5th to 97.5th percentile of the controls). In the \leanLeftN{} patients with a left-sided lesion, \leanLeftNToLeft{} of the \leanLeftNVals{} values pointed to the left, the non-paretic side, and \leanLeftOutN{} were outside the control band. In the \leanRightN{} patients with a right-sided lesion, \leanRightNToLeft{} of the \leanRightNVals{} values also pointed to the left, here the paretic side, and \leanRightOutN{} were outside the band. All \axLeanOutN{} values outside the band point to the left, whatever the lesion side.

\noindent\textbf{Reading.} The lean does not follow the side of the lesion, so a lean towards the non-paretic side is only weakly supported. In the side view, lateral lean lies along the camera's depth axis, the direction a single camera estimates least well.

\section{Step measures in the two walks}
Steps were found in the 3D pose as the extremes of the separation of the two feet along the walking direction (the step detector of the gait notebook of 15 April 2026, constants unchanged). The step length is the separation at each step, and the walking speed is the summed step length divided by the walk duration. Lengths come from the monocular pose estimate and were not checked against a reference measurement. Each participant's value is the mean over the walk out and the walk back (Additional Table~\ref{tab:gait}).
\begin{itemize}
  \item Patients took \gaitStepsManS{} steps per walk against \gaitStepsManH{} in the controls (AUROC \gaitStepsManAuroc); step length \gaitStepLenManS{} against \gaitStepLenManH~m (AUROC \gaitStepLenManAuroc); walking speed \gaitSpeedManS{} against \gaitSpeedManH~m/s (AUROC \gaitSpeedManAuroc).
  \item The cadence differed less: \gaitCadManS{} against \gaitCadManH{} steps/min (AUROC \gaitCadManAuroc).
  \item After adjustment for age, the patients' step length was \gaitAdjStepLenGmr{} times that of the controls (95\% CI \gaitAdjStepLenGmrLo{} to \gaitAdjStepLenGmrHi).
  \item Read inside the automated walk windows, the measures agreed with the manual ones (Pearson's $r = \gaitStepsAgreeR$, \gaitStepLenAgreeR{} and \gaitSpeedAgreeR{} for steps, step length and speed; \gaitAgreeNWalks{} walks).
\end{itemize}

\begin{table}[!htbp]
  \centering\small
  \caption{\textbf{Step measures.} Mean $\pm$ SD of the participant means; $p$, Welch's $t$-test; AUROC, patients against controls; $r$, Pearson's correlation between manual and automated walk windows. In the header, controls / patients.}
  \label{tab:gait}
  \resizebox{\textwidth}{!}{\input{tables/tab_gait}}
\end{table}

\section{Unsupervised analyses}
These methods were fitted without the group labels; the labels only colour the plots and score the result (AUROC; ARI, the adjusted Rand index: 1, the groups recovered exactly; 0, chance). Features: the 24 biomarkers of the deviation profile, temporal biomarkers log-transformed, missing values replaced by the pooled median, each biomarker standardised over the 69 participants.

\paragraph{All participants.} Without labels, the biomarkers separate most patients from the controls (Additional Table~\ref{tab:unsup}, Additional Fig.~\ref{fig:unsup}). The first principal component (\axPcOneVar\% of the variance) is the six phase durations, i.e.\ slowness, and separates the groups with an AUROC of \axPcOneAuroc. In the t-SNE, \axTsneKnn\% of a patient's 5 nearest neighbours are patients (chance \axChance\%). A two-cluster split by k-means or a Gaussian mixture puts \axKtwoPatMin{} to \axKtwoPatMax{} of the 17 patients together with \axKtwoCtl{} of the 52 controls (ARI \axKtwoAriMin{} to \axKtwoAriMax); Ward clustering puts \axKtwoWardPat{} patients (\axKtwoWardList) and no control together (ARI \axKtwoWardAri). The silhouette is best for two clusters, and HDBSCAN finds no cluster. The patients that k-means and the Gaussian mixture leave with the controls (\axKtwoMixed) are the fastest by stopwatch time. Without the phase durations, the first component (posture: hip angle and forward lean) does not separate the groups (AUROC \axKinPcOneAuroc), but the second (speed and timing: pelvis velocities, knee timings, turn velocity) does (AUROC \axKinPcTwoAuroc). Within the controls, the first component rises with age ($\rho = \axAgeRho$): the \axSixtyN{} controls aged 60 or more lie between the younger controls and the patients.

\paragraph{The patients alone.} The 17 patients show no clusters: the silhouette is \axPatSilTwo{} for two and \axPatSilThree{} for three clusters, and the two-cluster split is unstable under bootstrap resampling (ARI \axPatBootAri, 10th percentile \axPatBootAriTen). The split only separates the \axSlowN{} slowest patients (\axSlowList; median stopwatch time \axSlowMedTug~s) from the others. The patients' first principal component (\axPatPcOneVar\% of the variance) follows the stopwatch time ($\rho = \axPatPcOneTug$) and the Tinetti gait and balance scores ($\rho = \axPatPcOneTinGait$ and $\axPatPcOneTinBal$), but not the NIHSS ($\rho = \axPatPcOneNihss$).

\begin{table}[!htbp]
  \centering\small
  \caption{\textbf{Unsupervised analyses: summary.} AUROC and ARI score the label-free result against the groups.}
  \label{tab:unsup}
  \input{tables/tab_add_unsup}
\end{table}

\begin{figure}[p]
  \centering
  \includegraphics[width=\textwidth]{add_unsupervised.png}
  \caption{\textbf{Unsupervised views of the 24 biomarkers.} \textbf{a}, PCA; \textbf{b}, t-SNE; \textbf{c}, metric MDS; \textbf{d}, PCA of the 18 kinematic biomarkers; \textbf{e}, Isolation Forest anomaly scores; \textbf{f}, PCA of the 17 patients alone, coloured by the Tinetti gait score. Numbers, patients; the labels only colour the points.}
  \label{fig:unsup}
\end{figure}

\paragraph{Each biomarker alone.} With a single variable, PCA and t-SNE reduce to the variable itself. Each biomarker therefore got a label-free two-cluster split (k-means on its value), an anomaly score (absolute robust $z$ from the pooled median) and, as the labelled reference, its AUROC (Additional Table~\ref{tab:single}, Additional Fig.~\ref{fig:single}). The best single biomarkers are those of timing and speed: the peak heading velocities of the second and the first turn (AUROC \axBestAuroc{} and \axTurnOneAuroc), the six phase durations (\axDurAucMin{} to \axDurAucMax) and the knee-flexion lead and knee-extension time (\axKneeLeadAuroc{} and \axKneeExtAuroc); the posture biomarkers reach at most \axPostureMax. Without labels, five of the six durations put only patients on the patient side (\axDurSplitMin{} to \axDurSplitMax{} patients, no control); patients \axFastList, the five fastest, stayed on the control side in all five. For the two turn velocities, the label-free split only cut off the \axSpikesN{} highest control values (\axSpikes~$^\circ$/s), which are implausibly high; the manuscript reports only the group medians of these biomarkers, which \axSpikesN{} values hardly change.

\begin{table}[p]
  \centering\small
  \caption{\textbf{Each biomarker alone.} AUROC of the value (direction in the patients) and of the anomaly score; the label-free two-cluster split: patients and controls on the patient side of the cut, and the agreement of the split with the groups (ARI).}
  \label{tab:single}
  \resizebox{\textwidth}{!}{\input{tables/tab_add_single}}
\end{table}

\begin{figure}[p]
  \centering
  \includegraphics[width=\textwidth]{add_single.png}
  \caption{\textbf{Each biomarker alone.} Values by group; dashed, the label-free two-cluster cut; temporal biomarkers and turn velocities on a log scale.}
  \label{fig:single}
\end{figure}

\paragraph{Taking age out.} The controls are younger than the patients (\axCtlAgeMin{} to \axCtlAgeMax{} against \axPatAgeMin{} to \axPatAgeMax{} years), so part of the separation could be age. Three t-SNE maps compare (Additional Table~\ref{tab:age}, Additional Fig.~\ref{fig:age}):
\begin{itemize}
  \item[\textbf{A}] t-SNE of robust $z$-scores against the controls (median and MAD of the 52 controls, $|z|$ clipped at 10): one reference for all ages.
  \item[\textbf{B}] A simple healthy-normative model. In the controls, each biomarker's age trend was fitted with a Theil--Sen line; each participant's deviation from that line was then expressed as a robust $z$-score against the controls' deviations, i.e.\ the deviation from healthy people of the same age. The line is straight and the spread around it the same at every age; for the \axOlderN{} patients older than the oldest control, the line is extrapolated.
  \item[\textbf{C}] Conditional t-SNE (ct-SNE; Kang et al., Machine Learning 2021) on the $z$-scores of A, with the age quartiles of all 69 participants as prior information: pairs in the same quartile are weighted $\alpha' = \axAlphaP$ and other pairs $\beta' = \axBetaP$, so the map need not show what the age groups already explain. This conditions the map on age; it is not a normative model.
\end{itemize}
Age and group overlap: the oldest age quartile holds \axQfourPat{} of the 17 patients but only \axQfourCtl{} of the 52 controls, so taking age out also takes out part of the group difference, in C most directly. In A, the controls next to patients are older than the controls overall (mean \axNearAgeA{} against \axCtrlAge~years); in B (\axNearAgeB~years) and C (\axNearAgeC~years) the difference is smaller. The age gap between neighbours moves towards that of random neighbours (\axGapA{} years in A, \axGapB{} in B, \axGapC{} in C, \axGapRandom{} at random). The patients still cluster: \axTsneB\% (B) and \axTsneC\% (C) of a patient's 5 nearest neighbours are patients, against \axTsneA\% in A and \axTsneChance\% by chance. Map A differs from the t-SNE above in the scaling of the biomarkers, hence \axTsneA\% rather than \axTsneKnn\%.

\noindent\textbf{Reading.} Taking age out lowers the patients' clustering only a little, and part of that drop is the group itself; most of the separation is not age.

\begin{table}[!htbp]
  \centering\small
  \caption{\textbf{Taking age out.} Means over 10 runs (seeds); the mean age of the controls among the patients' 5 nearest neighbours is from the plotted run.}
  \label{tab:age}
  \input{tables/tab_add_tsne}
\end{table}

\begin{figure}[p]
  \centering
  \includegraphics[width=\textwidth]{add_tsne_age.png}
  \caption{\textbf{Taking age out.} Top, coloured by group; bottom, the same maps coloured by age (red rim, patients). In a t-SNE map only the neighbourhoods carry meaning: the axes, the distances between groups and the group sizes do not, and different maps may be rotated or mirrored against each other.}
  \label{fig:age}
\end{figure}

\section{TabPFN}
TabPFN is a supervised classifier for small tables, a transformer pretrained on synthetic tabular data (Hollmann et al., Nature 2025). Version 2, whose weights are open, ran locally; no data left the analysis computer. It learnt patients against controls from the biomarkers and was scored by the out-of-fold AUROC of \axReps{} repetitions of \axFolds-fold cross-validation, against a logistic regression and a random forest on the same folds (Additional Table~\ref{tab:tabpfn}, Additional Fig.~\ref{fig:tabpfn}).
\begin{itemize}
  \item TabPFN reached an AUROC of \axTabAll{} on the 24 biomarkers, \axTabKin{} on the 18 kinematic biomarkers and \axTabDur{} on the 6 phase durations; the simpler models were close.
  \item The stopwatch time alone gives \axSwAuroc{} and age alone \axAgeAuroc, because the controls are younger. Within the age range shared by both groups (\axSharedLo{} to \axSharedHi{} years: \axSharedNH{} controls, \axSharedNS{} patients; leave-one-out), TabPFN reached \axSharedTab{} (logistic regression \axSharedLr, stopwatch time \axSharedSw), while age alone fell to \axSharedAge.
  \item Patients \axTabMissed, the two fastest by stopwatch time, were classified as controls (probability below 0.5), and \axTabCtlHigh{} control as a patient.
\end{itemize}
\textbf{Reading.} The groups are easy to separate, and TabPFN does not separate them better than the stopwatch time or the best single biomarker; with 17 patients, differences of a few hundredths cannot be told from noise. The kinematic set contains the two turn velocities, which alone reach \axTurnOneAuroc{} and \axBestAuroc. As a supervised method, TabPFN cannot find patient subgroups.

\begin{table}[!htbp]
  \centering\small
  \caption{\textbf{TabPFN and two simpler classifiers.} Out-of-fold AUROC, mean $\pm$ SD over \axReps{} repetitions of \axFolds-fold cross-validation; the last two rows score a single raw value without a model.}
  \label{tab:tabpfn}
  \input{tables/tab_add_tabpfn}
\end{table}

\begin{figure}[!htbp]
  \centering
  \includegraphics[width=\textwidth]{add_tabpfn.png}
  \caption{\textbf{TabPFN.} \textbf{a}, Out-of-fold AUROC (bars, range over the repetitions); dotted and dashed, age and stopwatch time alone. \textbf{b}, Each participant's mean out-of-fold probability of being a patient (24 biomarkers); dashed, 0.5.}
  \label{fig:tabpfn}
\end{figure}

\section{Summary}
\begin{itemize}
  \item The TUG measures follow the Tinetti gait score closely and the balance score in part. The NIHSS and the limb power hardly relate to them; the MoCA, available for \ccMocaN{} patients, relates only to the first-turn duration. All correlations are exploratory.
  \item A lean towards the non-paretic side is only weakly supported.
  \item The step measures separate the groups as well as the phase durations do.
  \item Without labels, the patients separate from the controls mainly by slowness, and taking age out changes this little. The 17 patients form no subgroups: they spread along one axis that follows the stopwatch time.
  \item TabPFN confirms that the groups are easy to separate, but adds nothing beyond the stopwatch time.
\end{itemize}

\end{document}
"""

# the summary's step-measure claim: as well as the phase durations
gait_auc = [float(NUM[k]) for k in ("gaitStepsManAuroc", "gaitStepLenManAuroc", "gaitSpeedManAuroc")]
assert min(gait_auc) >= min(r["auroc"] for r in dur) and max(gait_auc) >= max(r["auroc"] for r in dur) - 0.02

# ---------- write ----------
TNUM = macros(os.path.join(TGT, "tables", "numbers.tex"))
used = set(re.findall(r"\\([A-Za-z]+)", DOC + tab_unsup() + tab_tsne()))
for m in sorted(used & set(NUM)):
    assert TNUM.get(m) == NUM[m], ("the target's numbers.tex differs from the pipeline's", m)
assert {m for m in used if m.startswith("ax")} <= set(AX), sorted({m for m in used if m.startswith("ax")} - set(AX))
assert not set(AX) - used, ("unused macros", sorted(set(AX) - used))
os.makedirs(os.path.join(TGT, "tables"), exist_ok=True)
os.makedirs(os.path.join(TGT, "figures"), exist_ok=True)
open(os.path.join(TGT, "tables", "numbers_additional.tex"), "w", encoding="utf-8").write(
    "% additional.tex: the numbers that tables/numbers.tex lacks (scripts/build_additional_tex.py)\n" +
    "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(AX.items())))
for name, body in (("tab_add_patients", tab_patients()), ("tab_add_single", tab_single()), ("tab_add_tabpfn", tab_tabpfn()),
                   ("tab_add_tsne", tab_tsne()), ("tab_add_unsup", tab_unsup())):
    open(os.path.join(TGT, "tables", name + ".tex"), "w", encoding="utf-8").write(body + "\n")
for t in ("tab_clinical_corr.tex", "tab_gait.tex"):
    shutil.copy2(os.path.join(TAB, t), os.path.join(TGT, "tables", t))
for src, dst in (("add_corr_heatmap.pdf", "add_corr_heatmap.pdf"), ("add_corr_scatter.pdf", "add_corr_scatter.pdf"),
                 ("unsupervised_2026-11-26.png", "add_unsupervised.png"),
                 ("unsupervised_individual_2026-11-26.png", "add_single.png"),
                 ("tsne_age_conditioned_2026-12-01.png", "add_tsne_age.png"), ("tabpfn_2026-11-26.png", "add_tabpfn.png")):
    shutil.copy2(os.path.join(REP, src), os.path.join(TGT, "figures", dst))
open(os.path.join(TGT, "additional.tex"), "w", encoding="utf-8").write(DOC)
print("wrote additional.tex,", len(AX), "macros, 5 tables (+2 copied), 6 figures into", TGT)
