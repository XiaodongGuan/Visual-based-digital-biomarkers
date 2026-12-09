"""Unsupervised check (user, 2026-11-26: "用T-SNE PCA以及另外一些unsupervised machine learning方法尝试能否在我们的数据上
给患者做区分（数据点太少 如果不可行就算了）"): can the patients be told apart without labels?

Features: the 24 biomarkers of the deviation profile (tables/deviation_profile.json, profiles of the 52 controls and
17 patients; temporal biomarkers log-transformed as in the Methods), optionally with the three step measures of the
manual walk windows (tables/gait_quick_check.json). Missing values: pooled median; then standardised over all 69.
Every method is fitted without the group labels; the labels only score the result afterwards.

  A. all 69: PCA, t-SNE (10 seeds), metric MDS; k-means, Ward and Gaussian-mixture clustering (k = 2, and k chosen by
     silhouette), HDBSCAN; Isolation Forest and LOF anomaly scores (AUROC patients against controls)
  B. the same on the kinematic biomarkers alone (no phase durations), and with the step measures added
  C. the 17 patients alone: PCA, clustering with silhouette and bootstrap stability, PC1 against the clinical scores

Writes reports/unsupervised_2026-11-26.json and .png. Run with the silvertraj python (numpy, scipy, scikit-learn,
matplotlib):  MPLBACKEND=Agg python scripts/checks/unsupervised_check.py
"""
import csv
import json
import os

import numpy as np
from scipy import stats
from sklearn.cluster import HDBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.manifold import MDS, TSNE
from sklearn.metrics import adjusted_rand_score, roc_auc_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.preprocessing import StandardScaler

MT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
XG = os.path.dirname(MT)
TAB, REP = os.path.join(MT, "tables"), os.path.join(MT, "reports")
OUT = os.path.join(REP, "unsupervised_2026-11-26")
LOG = {"rise_fast", "sitdown_fast", "rise_knee_t90", "sitdown_knee_lead10"}     # plus every dur_* (Methods)
SEEDS = range(10)

DP = json.load(open(os.path.join(TAB, "deviation_profile.json")))
COLS = [c["key"] for c in DP["columns"]]
NAMES = {c["key"]: f"{c['group']}: {c['name']}" for c in DP["columns"]}
KEYS = sorted(DP["profiles"], key=lambda k: (k.startswith("stroke_"), k))
y = np.array([k.startswith("stroke_") for k in KEYS], int)                     # 1 = patient (scoring only)
assert (y == 0).sum() == 52 and y.sum() == 17


def matrix(cols):
    X = np.array([[np.nan if DP["profiles"][k].get(c) is None else DP["profiles"][k][c] for c in cols] for k in KEYS], float)
    for j, c in enumerate(cols):
        if c.startswith("dur_") or c in LOG:
            assert np.nanmin(X[:, j]) > 0, c
            X[:, j] = np.log(X[:, j])
    miss = int(np.isnan(X).sum())
    med = np.nanmedian(X, axis=0)
    X = np.where(np.isnan(X), med, X)
    return StandardScaler().fit_transform(X), miss


def gait_cols():
    G = json.load(open(os.path.join(TAB, "gait_quick_check.json")))["rows"]
    out = {}
    for m in ("n_steps", "step_len_mm", "speed_steps_m_s"):
        acc = {}
        for g in G:
            if g.get("view") == "chd" and g.get("window") == "manual" and g.get(m) is not None and np.isfinite(g[m]):
                acc.setdefault(g["key"], []).append(g[m])
        out[m] = {k: float(np.mean(v)) for k, v in acc.items()}
    return out


def auc(score):
    a = roc_auc_score(y, score)
    return float(max(a, 1 - a))


def knn_purity(E, k=5):
    """Mean share of each point's k nearest neighbours with its own label; patients only, and chance for them."""
    nn = NearestNeighbors(n_neighbors=k + 1).fit(E)
    idx = nn.kneighbors(E, return_distance=False)[:, 1:]
    same = (y[idx] == y[:, None]).mean(axis=1)
    return dict(all=float(same.mean()), patients=float(same[y == 1].mean()), chance_patients=float((y.sum() - 1) / (len(y) - 1)))


def contingency(lab):
    return {f"cluster {c}": dict(controls=int(((lab == c) & (y == 0)).sum()), patients=int(((lab == c) & (y == 1)).sum()))
            for c in sorted(set(lab))}


def analyse(X, tag):
    r = dict(n_features=X.shape[1])
    pca = PCA(n_components=min(5, X.shape[1])).fit(X)
    Z = pca.transform(X)
    r["pca"] = dict(explained=[float(v) for v in pca.explained_variance_ratio_[:3]], pc1_auroc=auc(Z[:, 0]),
                    pc2_auroc=auc(Z[:, 1]), silhouette_labels_pc12=float(silhouette_score(Z[:, :2], y)),
                    silhouette_labels_full=float(silhouette_score(X, y)), knn_pc12=knn_purity(Z[:, :2]))
    ts =[TSNE(n_components=2, perplexity=15, init="pca", random_state=s).fit_transform(X) for s in SEEDS]
    kp = [knn_purity(E) for E in ts]
    r["tsne"] = dict(perplexity=15, seeds=len(ts), knn_patients_mean=float(np.mean([v["patients"] for v in kp])),
                     knn_patients_sd=float(np.std([v["patients"] for v in kp])), knn_all_mean=float(np.mean([v["all"] for v in kp])),
                     chance_patients=kp[0]["chance_patients"],
                     silhouette_labels_mean=float(np.mean([silhouette_score(E, y) for E in ts])))
    M = MDS(n_components=2, random_state=0, n_init=4, normalized_stress="auto").fit_transform(X)
    r["mds"] = dict(knn=knn_purity(M), silhouette_labels=float(silhouette_score(M, y)))
    cl = {"kmeans": KMeans(2, n_init=50, random_state=0).fit_predict(X),
          "ward": AgglomerativeClustering(2, linkage="ward").fit_predict(X),
          "gmm_diag": GaussianMixture(2, covariance_type="diag", n_init=10, random_state=0).fit(X).predict(X)}
    r["clusters_k2"] = {m: dict(ari=float(adjusted_rand_score(y, lab)), table=contingency(lab),
                                patients_with_controls=sorted(int(KEYS[i][-3:]) for i in np.where(y == 1)[0]
                                                              if (lab[i] == np.bincount(lab[y == 0]).argmax())))
                        for m, lab in cl.items()}
    sil = {k: float(silhouette_score(X, KMeans(k, n_init=50, random_state=0).fit_predict(X))) for k in range(2, 7)}
    r["kmeans_silhouette_by_k"] = sil
    hd = HDBSCAN(min_cluster_size=5).fit_predict(X)
    r["hdbscan"] = dict(table=contingency(hd), ari=float(adjusted_rand_score(y, hd)))
    iso = -IsolationForest(n_estimators=1000, random_state=0).fit(X).score_samples(X)
    lof = -LocalOutlierFactor(n_neighbors=10).fit(X).negative_outlier_factor_
    top = np.argsort(-iso)[:17]
    r["anomaly"] = dict(isoforest_auroc=auc(iso), lof_auroc=auc(lof), patients_in_top17_isoforest=int(y[top].sum()))
    return r, Z, ts[0], M, iso


def age_of_controls():
    a = {(r["Date"].strip(), r["subject###"].strip()): float(r["Age"]) for r in csv.DictReader(open(os.path.join(XG, "data", "age_sheet.csv")))}
    return np.array([a[(k[:9], k[10:])] if not k.startswith("stroke_") else np.nan for k in KEYS])


def patients_only(cols):
    P = json.load(open(os.path.join(TAB, "clinical_correlations.json")))
    ks = [k for k in KEYS if k.startswith("stroke_")]
    X = np.array([[np.nan if DP["profiles"][k].get(c) is None else DP["profiles"][k][c] for c in cols] for k in ks], float)
    for j, c in enumerate(cols):
        if c.startswith("dur_") or c in LOG:
            X[:, j] = np.log(X[:, j])
    X = np.where(np.isnan(X), np.nanmedian(X, axis=0), X)
    X = StandardScaler().fit_transform(X)
    pca = PCA(n_components=3).fit(X)
    Z = pca.transform(X)
    sc, me = P["scores"], P["measures"]
    rel = {}
    for name, v in (("stopwatch TUG", [me[k]["tug"] for k in ks]), ("Tinetti gait", [sc[k]["tin_gait"] for k in ks]),
                    ("Tinetti balance", [sc[k]["tin_bal"] for k in ks]), ("NIHSS at assessment", [sc[k]["nihss_ass"] for k in ks])):
        rho, p = stats.spearmanr(Z[:, 0], v)
        rel[name] = dict(rho=float(rho), p=float(p))
    sil = {k: float(silhouette_score(X, KMeans(k, n_init=50, random_state=0).fit_predict(X))) for k in range(2, 5)}
    base = KMeans(2, n_init=50, random_state=0).fit_predict(X)
    rng = np.random.default_rng(0)
    aris = []
    for _ in range(200):
        idx = np.unique(rng.choice(len(ks), len(ks), replace=True))
        if len(idx) < 6:
            continue
        lab = KMeans(2, n_init=20, random_state=0).fit_predict(X[idx])
        aris.append(adjusted_rand_score(base[idx], lab))
    les = json.load(open(os.path.join(TAB, "patients.json")))
    grp = {f"stroke_patient{p['patient']:03d}": p["group"] for p in les}
    cross = {}
    for c in sorted(set(base)):
        members = [ks[i] for i in np.where(base == c)[0]]
        cross[f"cluster {c}"] = dict(patients=[int(k[-3:]) for k in members],
                                     groups={g: sum(grp[k] == g for k in members) for g in ("left", "right", "cerebellum", "both")},
                                     median_tug=float(np.median([me[k]["tug"] for k in members])))
    return dict(explained=[float(v) for v in pca.explained_variance_ratio_], pc1_vs=rel, kmeans_silhouette_by_k=sil,
                bootstrap_ari_k2=dict(mean=float(np.mean(aris)), p10=float(np.percentile(aris, 10)), n=len(aris)),
                kmeans_k2=cross), Z, ks


def main():
    res = {}
    X24, miss24 = matrix(COLS)
    r24, Z24, T24, M24, iso24 = analyse(X24, "all 24")
    pca = PCA(n_components=2).fit(X24)
    r24["pca"]["pc1_top"] = [(NAMES[c], float(w)) for w, c in sorted(zip(pca.components_[0], COLS), key=lambda t: -abs(t[0]))[:6]]
    r24["missing_values_imputed"] = miss24
    res["all_24"] = r24
    KIN = [c for c in COLS if not c.startswith("dur_")]
    Xk, missk = matrix(KIN)
    rk, Zk, Tk, Mk, isok = analyse(Xk, "kinematics")
    pk = PCA(n_components=2).fit(Xk)
    rk["pca"]["pc1_top"] = [(NAMES[c], float(w)) for w, c in sorted(zip(pk.components_[0], KIN), key=lambda t: -abs(t[0]))[:6]]
    res["kinematics_18"] = rk
    g = gait_cols()
    have = [k for k in KEYS if all(k in g[m] for m in g)]
    res["gait_coverage"] = dict(with_steps=len(have), of=len(KEYS))
    if len(have) == len(KEYS):
        Xg = np.column_stack([X24] + [StandardScaler().fit_transform(np.log(np.array([[g[m][k]] for k in KEYS]))) for m in g])
        rg, *_ = analyse(Xg, "all + steps")
        res["all_24_plus_steps"] = rg
    # age: the controls are younger; how PC1 sits with age inside the controls
    age = age_of_controls()
    c = y == 0
    rho, p = stats.spearmanr(Z24[c, 0], age[c])
    old = c & (age >= 60)
    sgn = 1 if Z24[y == 1, 0].mean() > Z24[c, 0].mean() else -1          # PC1 oriented towards the patients
    res["age_check"] = dict(pc1_vs_age_in_controls=dict(rho=float(rho), p=float(p)),
                            pc1_mean=dict(controls_under_60=float(sgn * Z24[c & (age < 60), 0].mean()),
                                          controls_60_plus=float(sgn * Z24[old, 0].mean()), n_60_plus=int(old.sum()),
                                          patients=float(sgn * Z24[y == 1, 0].mean())))
    rp, Zp, kp = patients_only(COLS)
    res["patients_only"] = rp
    json.dump(res, open(OUT + ".json", "w"), indent=1)
    figure(Z24, T24, M24, Zk, iso24, Zp, kp, res, sgn)
    print("wrote", OUT + ".json", OUT + ".png")


def figure(Z, T, M, Zk, iso, Zp, kp, res, sgn):
    import matplotlib.pyplot as plt
    CTRL, PAT, INK = "#8A9BB4", "#9B1B30", "#1C2230"
    fig, ax = plt.subplots(2, 3, figsize=(13.5, 8.6))
    pat_ids = [int(k[-3:]) for k in KEYS if k.startswith("stroke_")]

    def scatter(a, E, title, xl, yl):
        a.scatter(E[y == 0, 0], E[y == 0, 1], s=22, c=CTRL, edgecolors="white", linewidths=0.5, label="controls (52)")
        a.scatter(E[y == 1, 0], E[y == 1, 1], s=30, c=PAT, edgecolors="white", linewidths=0.5, label="patients (17)")
        for (px, py), pid in zip(E[y == 1], pat_ids):
            a.annotate(str(pid), (px, py), xytext=(3, 3), textcoords="offset points", fontsize=7, color=PAT)
        a.set_title(title, fontsize=10, color=INK, loc="left")
        a.set_xlabel(xl, fontsize=9); a.set_ylabel(yl, fontsize=9)
        a.tick_params(labelsize=8)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    r = res["all_24"]
    ev = r["pca"]["explained"]
    scatter(ax[0, 0], Z[:, :2] * [sgn, 1], f"a  PCA, 24 biomarkers\nPC1 AUROC {r['pca']['pc1_auroc']:.2f}",
            f"PC1 ({ev[0] * 100:.0f}% of variance)", f"PC2 ({ev[1] * 100:.0f}%)")
    ax[0, 0].legend(fontsize=8, frameon=False, loc="upper right")
    scatter(ax[0, 1], T, "b  t-SNE, 24 biomarkers\nperplexity 15, seed 0", "t-SNE 1", "t-SNE 2")
    scatter(ax[0, 2], M, "c  metric MDS, 24 biomarkers\n ", "MDS 1", "MDS 2")
    rk = res["kinematics_18"]
    scatter(ax[1, 0], Zk[:, :2], f"d  PCA, 18 kinematic biomarkers (no phase durations)\nPC1 AUROC {rk['pca']['pc1_auroc']:.2f}, PC2 AUROC {rk['pca']['pc2_auroc']:.2f}",
            f"PC1 ({rk['pca']['explained'][0] * 100:.0f}%)", f"PC2 ({rk['pca']['explained'][1] * 100:.0f}%)")
    a = ax[1, 1]
    jit = np.random.default_rng(1).uniform(-0.12, 0.12, len(y))
    a.scatter(y[y == 0] + jit[y == 0], iso[y == 0], s=20, c=CTRL, edgecolors="white", linewidths=0.5)
    a.scatter(y[y == 1] + jit[y == 1], iso[y == 1], s=28, c=PAT, edgecolors="white", linewidths=0.5)
    for (px, py), pid in zip(np.column_stack([y[y == 1] + jit[y == 1], iso[y == 1]]), pat_ids):
        a.annotate(str(pid), (px, py), xytext=(4, 0), textcoords="offset points", fontsize=7, color=PAT, va="center")
    a.set_xticks([0, 1]); a.set_xticklabels(["controls", "patients"], fontsize=9); a.set_xlim(-0.5, 1.6)
    a.set_ylabel("anomaly score (higher = more unusual)", fontsize=9); a.tick_params(labelsize=8)
    a.set_title(f"e  Isolation Forest, fitted without labels\nAUROC {r['anomaly']['isoforest_auroc']:.2f}", fontsize=10, color=INK, loc="left")
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    a = ax[1, 2]
    P = json.load(open(os.path.join(TAB, "clinical_correlations.json")))
    tg = np.array([P["scores"][k]["tin_gait"] for k in kp])
    sc_ = a.scatter(Zp[:, 0], Zp[:, 1], c=tg, cmap="viridis_r", s=40, edgecolors="white", linewidths=0.5)
    for (px, py), k in zip(Zp[:, :2], kp):
        a.annotate(str(int(k[-3:])), (px, py), xytext=(3, 3), textcoords="offset points", fontsize=7, color=INK)
    cb = fig.colorbar(sc_, ax=a, fraction=0.046, pad=0.02); cb.set_label("Tinetti gait score", fontsize=8); cb.ax.tick_params(labelsize=7)
    rp = res["patients_only"]
    a.set_title(f"f  the 17 patients alone: PCA\nPC1 against the stopwatch time: ρ = {rp['pc1_vs']['stopwatch TUG']['rho']:.2f}", fontsize=10, color=INK, loc="left")
    a.set_xlabel(f"PC1 ({rp['explained'][0] * 100:.0f}%)", fontsize=9); a.set_ylabel(f"PC2 ({rp['explained'][1] * 100:.0f}%)", fontsize=9)
    a.tick_params(labelsize=8)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    fig.suptitle("Unsupervised views of the 24 biomarkers (labels used for colour only)", fontsize=12, x=0.01, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT + ".png", dpi=160)


if __name__ == "__main__":
    main()
