"""t-SNE conditioned on age (user, 2026-12-01: "could you add a conditioned t-sne, conditioned on age?"). The controls
are younger than the patients, so part of the patient-control separation in the t-SNE of 2026-11-26 could be age.
Features: the 24 biomarkers as robust z-scores against the controls (temporal biomarkers log-transformed, as in the
deviation profile; |z| clipped at 10 so that three implausible control turn velocities cannot dominate the distances;
missing values 0, the control median). Three embeddings, each with 10 seeds, perplexity 15:

  A  t-SNE of the z-scores (no age adjustment)
  B  t-SNE of age-adjusted z-scores: each biomarker regressed on age in the controls (Theil-Sen, as the age-adjusted
     reference of the paper), z from the residuals of every participant
  C  conditional t-SNE (ct-SNE; Kang et al., Machine Learning 2021, doi 10.1007/s10994-020-05917-0) of the z-scores of
     A, with age quartiles (pooled) as the prior labels: same-label pairs weighted by alpha', other pairs by beta',
     alpha' S + beta' (1 - S) = 1 (Eq. 4), so the map need not show what the age groups already explain. Exact
     gradient (Eq. 5 and its gradient), checked against finite differences before use.

Scored afterwards with the labels: the share of a patient's 5 nearest neighbours that are patients (chance 16/68), and
the mean age gap to the 5 nearest neighbours (years; small = the map is ordered by age).
Writes reports/tsne_age_conditioned_2026-12-01.json and .png. Run with the silvertraj python (numpy, scipy, sklearn).
"""
import csv
import json
import os
import sys

import numpy as np
from scipy import stats
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, os.path.dirname(__file__))
import unsupervised_check as u                     # noqa: E402  (the 24 columns, the 69 participants, the profiles)

OUT = os.path.join(u.REP, "tsne_age_conditioned_2026-12-01")
SEEDS, PERP, CLIP = range(10), 15, 10.0


def ages():
    pat = {r["subject###"].strip(): float(r["Age"]) for r in csv.DictReader(open(os.path.join(u.XG, "data", "patient_info.csv")))
           if len(r["subject###"].strip()) == len("patient001")}
    sheet = {(r["Date"].strip(), r["subject###"].strip()): float(r["Age"])
             for r in csv.DictReader(open(os.path.join(u.XG, "data", "age_sheet.csv")))}
    return np.array([pat[k[7:]] if k.startswith("stroke_") else sheet[(k[:9], k[10:])] for k in u.KEYS])


def zscores(age, adjust):
    """Robust z against the controls; with adjust, of the residuals from a Theil-Sen line on age fitted in the controls."""
    c = u.y == 0
    Z = np.zeros((len(u.KEYS), len(u.COLS)))
    for j, col in enumerate(u.COLS):
        v = np.array([np.nan if u.DP["profiles"][k].get(col) is None else u.DP["profiles"][k][col] for k in u.KEYS], float)
        if col.startswith("dur_") or col in u.LOG:
            v = np.log(v)
        ok = ~np.isnan(v)
        if adjust:
            slope, icpt, _, _ = stats.theilslopes(v[c & ok], age[c & ok])
            v = v - (icpt + slope * age)
        med = np.median(v[c & ok])
        mad = 1.4826 * np.median(np.abs(v[c & ok] - med))
        Z[:, j] = np.where(ok, (v - med) / mad, 0.0)
    return np.clip(Z, -CLIP, CLIP)


# ---------- conditional t-SNE (exact, small n) ----------
def p_matrix(X, perplexity):
    n = len(X)
    D = np.square(X[:, None, :] - X[None, :, :]).sum(-1)
    P = np.zeros((n, n))
    target = np.log(perplexity)
    for i in range(n):
        d = np.delete(D[i], i)
        lo, hi, beta = 0.0, np.inf, 1.0
        for _ in range(100):
            w = np.exp(-(d - d.min()) * beta)
            p = w / w.sum()
            H = -(p * np.log(np.maximum(p, 1e-300))).sum()
            if abs(H - target) < 1e-6:
                break
            if H > target:
                lo, beta = beta, beta * 2 if hi == np.inf else (beta + hi) / 2
            else:
                hi, beta = beta, (beta + lo) / 2
        P[i, np.arange(n) != i] = p
    P = (P + P.T) / (2 * n)
    return np.maximum(P, 1e-12)


def weights(labels, alpha):
    n = len(labels)
    same = labels[:, None] == labels[None, :]
    np.fill_diagonal(same, False)
    S = same.sum() / (n * (n - 1))
    beta = (1 - alpha * S) / (1 - S)
    assert beta > 0, "alpha' must stay below 1/S"
    W = np.where(same, alpha, beta)
    np.fill_diagonal(W, 0.0)
    return W, S, beta


def kl_and_grad(Y, P, W):
    d2 = np.square(Y[:, None, :] - Y[None, :, :]).sum(-1)
    num = 1.0 / (1.0 + d2)
    np.fill_diagonal(num, 0.0)
    Q = num / num.sum()
    O = (W * Q).sum()
    R = W * Q / O
    m = P > 0
    np.fill_diagonal(m, False)
    kl = float((P[m] * np.log(P[m] / R[m])).sum())
    F = P * num - (W / O) * Q * num                    # attraction minus the label-weighted repulsion
    grad = 4.0 * (F.sum(1)[:, None] * Y - F @ Y)
    return kl, grad


def gradient_check():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(9, 4)); lab = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    P = p_matrix(X, 3.0); W, _, _ = weights(lab, 1.8)
    Y = rng.normal(size=(9, 2))
    _, g = kl_and_grad(Y, P, W)
    num = np.zeros_like(Y); h = 1e-6
    for i in range(9):
        for d in range(2):
            Yp, Ym = Y.copy(), Y.copy(); Yp[i, d] += h; Ym[i, d] -= h
            num[i, d] = (kl_and_grad(Yp, P, W)[0] - kl_and_grad(Ym, P, W)[0]) / (2 * h)
    err = float(np.abs(num - g).max() / np.abs(num).max())
    assert err < 1e-4, err
    return err


def ctsne(X, labels, alpha, seed, n_iter=1000, exag=12.0, exag_iter=250):
    P = p_matrix(X, PERP)
    W, S, beta = weights(labels, alpha)
    rng = np.random.default_rng(seed)
    Y = rng.normal(0, 1e-4, (len(X), 2))
    upd, gains, lr = np.zeros_like(Y), np.ones_like(Y), 50.0     # sklearn's "auto" rate for n = 69
    for it in range(n_iter):
        _, g = kl_and_grad(Y, P * exag if it < exag_iter else P, W)
        mom = 0.5 if it < exag_iter else 0.8
        gains = np.where(np.sign(g) != np.sign(upd), gains + 0.2, gains * 0.8).clip(0.01)
        upd = mom * upd - lr * gains * g
        Y = Y + upd
    return Y - Y.mean(0), kl_and_grad(Y, P, W)[0], S, beta


# ---------- scoring ----------
def scores(E, age):
    y = u.y
    idx = NearestNeighbors(n_neighbors=6).fit(E).kneighbors(E, return_distance=False)[:, 1:]
    pat = float((y[idx][y == 1] == 1).mean())
    gap = float(np.abs(age[idx] - age[:, None]).mean())
    gap_c = float(np.abs(age[idx] - age[:, None])[y == 0].mean())
    return pat, gap, gap_c


def main():
    age = ages()
    res = dict(gradient_check_rel_error=gradient_check(), perplexity=PERP, clip=CLIP, seeds=len(SEEDS),
               chance_patients=float((u.y.sum() - 1) / (len(u.y) - 1)))
    rng = np.random.default_rng(0)
    perm_gap = float(np.mean([np.abs(age[rng.permutation(len(age))[:5]] - a).mean() for a in age for _ in range(20)]))
    res["random_neighbour_age_gap"] = perm_gap
    q = np.quantile(age, [0.25, 0.5, 0.75])
    lab = np.digitize(age, q)
    res["age_quartile_edges"] = q.tolist()
    res["age_quartile_counts"] = {f"q{g + 1}": dict(controls=int(((lab == g) & (u.y == 0)).sum()), patients=int(((lab == g) & (u.y == 1)).sum()))
                                  for g in range(4)}
    ZA, ZB = zscores(age, False), zscores(age, True)
    S = (np.bincount(lab) * (np.bincount(lab) - 1)).sum() / (len(lab) * (len(lab) - 1))
    alpha = 0.5 * (1 + 1 / S)                                    # halfway between t-SNE (1) and the limit 1/S
    emb, out = {}, {}
    for name, fn in (("A  t-SNE", lambda s: TSNE(2, perplexity=PERP, init="pca", random_state=s).fit_transform(ZA)),
                     ("B  t-SNE, age-adjusted", lambda s: TSNE(2, perplexity=PERP, init="pca", random_state=s).fit_transform(ZB)),
                     ("C  ct-SNE, age quartiles", lambda s: ctsne(ZA, lab, alpha, s)[0])):
        E = [fn(s) for s in SEEDS]
        sc = np.array([scores(e, age) for e in E])
        out[name] = dict(patients_knn=float(sc[:, 0].mean()), patients_knn_sd=float(sc[:, 0].std()),
                         neighbour_age_gap=float(sc[:, 1].mean()), neighbour_age_gap_controls=float(sc[:, 2].mean()))
        emb[name] = E[0]
        print(name, out[name], flush=True)
    res["alpha_prime"], res["S"] = float(alpha), float(S)
    res["beta_prime"] = float((1 - alpha * S) / (1 - S))
    # the same t-SNE code at alpha' = 1 reproduces ordinary t-SNE (sanity check of the implementation)
    E1 = [ctsne(ZA, lab, 1.0, s)[0] for s in range(3)]
    res["own_code_alpha1_patients_knn"] = float(np.mean([scores(e, age)[0] for e in E1]))
    res["embeddings"] = out
    # the plotted maps (seed 0), so that a text describing the figure can be checked against them
    res["keys"] = list(u.KEYS)
    res["ages"] = age.tolist()
    res["seed0"] = {name: np.round(E, 4).tolist() for name, E in emb.items()}
    json.dump(res, open(OUT + ".json", "w"), indent=1)
    figure(emb, out, age, res)
    print("wrote", OUT + ".json", OUT + ".png")


def figure(emb, out, age, res):
    import matplotlib.pyplot as plt
    CTRL, PAT, INK = "#8A9BB4", "#9B1B30", "#1C2230"
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.6))
    y = u.y
    ids = [int(k[-3:]) if k.startswith("stroke_") else None for k in u.KEYS]
    for col, (name, E) in enumerate(emb.items()):
        o = out[name]
        a = axes[0, col]
        a.scatter(E[y == 0, 0], E[y == 0, 1], s=22, c=CTRL, edgecolors="white", linewidths=0.5, label="controls (52)")
        a.scatter(E[y == 1, 0], E[y == 1, 1], s=30, c=PAT, edgecolors="white", linewidths=0.5, label="patients (17)")
        for (px, py), i in zip(E, ids):
            if i is not None:
                a.annotate(str(i), (px, py), xytext=(3, 3), textcoords="offset points", fontsize=7, color=PAT)
        a.set_title(f"{name}\npatients' neighbours that are patients {o['patients_knn'] * 100:.0f}% (chance {res['chance_patients'] * 100:.0f}%)",
                    fontsize=9.5, color=INK, loc="left")
        if col == 0:
            a.legend(fontsize=8, frameon=False, loc="best")
        b = axes[1, col]
        sc = b.scatter(E[:, 0], E[:, 1], c=age, cmap="viridis", s=26, edgecolors=np.where(y == 1, PAT, "white"), linewidths=np.where(y == 1, 1.2, 0.4))
        b.set_title(f"coloured by age (red rim: patients)\nmean age gap to the 5 neighbours {o['neighbour_age_gap']:.1f} y (random {res['random_neighbour_age_gap']:.1f} y)",
                    fontsize=9.5, color=INK, loc="left")
        for ax in (a, b):
            ax.set_xticks([]); ax.set_yticks([])
            for s_ in ("top", "right", "left", "bottom"):
                ax.spines[s_].set_color("#D5DAE3")
    fig.suptitle("t-SNE of the 24 biomarkers with and without age taken out (labels and age used for colour only)", fontsize=12,
                 x=0.01, ha="left", color=INK)
    fig.subplots_adjust(left=0.02, right=0.92, top=0.88, bottom=0.03, wspace=0.08, hspace=0.32)
    cax = fig.add_axes([0.935, 0.05, 0.012, 0.33])            # outside the panels
    cb = fig.colorbar(sc, cax=cax); cb.set_label("age, years", fontsize=8); cb.ax.tick_params(labelsize=7)
    fig.savefig(OUT + ".png", dpi=160)


if __name__ == "__main__":
    main()
