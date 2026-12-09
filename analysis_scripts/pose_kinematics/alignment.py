"""Alignment methods for transition curves (job 3 of the v2 plan).

Six modes, per (group, metric channel):

| mode              | x-axis                | method                                              |
|-------------------|-----------------------|-----------------------------------------------------|
| `unaligned`       | normalized 0-1        | raw curves, time normalized                          |
| `dtw`             | ref timeline (s)      | warp onto the median-duration HEALTHY reference of   |
|                   |                       | the group with the (hipL, hipR) DTW feature pair     |
| `peak_own`        | t - t_anchor (s)      | anchor = this channel's own extremum (peak or dent,  |
|                   |                       | polarity voted per (channel, group)); no warping     |
| `peak_common`     | t - t_anchor (s)      | anchor = the interval's pelvis_v_up peak (stored in  |
|                   |                       | EVENT["anchors"]["pelvis_v_up_peak"])                |
| `peak_own_dtw`    | ref timeline, ref     | own anchor; pre-anchor segment DTW-warped onto the   |
|                   | anchor marked         | reference's pre-anchor segment, post onto post,      |
|                   |                       | DTW feature = the channel itself                     |
| `peak_common_dtw` | same                  | common anchor; two-sided DTW with the (hipL,hipR)    |
|                   |                       | feature (consistent with `dtw`)                      |

`dtw_path` / `warp_to_ref` are moved verbatim (behaviour-wise) from
`extract_align_transitions.py`.

Self-test on synthetic curves:  python -m alignment      (or: pytest tests/test_alignment.py)
"""
from collections import defaultdict

import numpy as np

FPS = 30.0
MIN_SUBJECTS = 3          # notebook convention: draw a cohort mean only where n >= 3
VOTE_THRESHOLD = 0.70     # >= 70 % agreement -> fixed polarity for the whole group
BASE_FRAC = 0.10          # baseline = median of the first and last 10 % of the interval

MODES = ("unaligned", "dtw", "peak_own", "peak_common",
         "peak_own_dtw", "peak_common_dtw")
PEAK_MODES = ("peak_own", "peak_common")            # x = t - t_anchor
DTW_MODES = ("dtw", "peak_own_dtw", "peak_common_dtw")
OWN_MODES = ("peak_own", "peak_own_dtw")            # polarity vote applies
COMMON_ANCHOR_KEY = "pelvis_v_up_peak"

# --- physics-known polarity overrides (skip the vote) ------------------------
# value is either a fixed polarity or a dict cls -> polarity
POLARITY_OVERRIDES = {
    "pelvis_v_up": {"sit2stand": "peak", "stand2sit": "dent", "turn": "abs"},
    "hipL": "dent", "hipR": "dent",
    "kneeL": "dent", "kneeR": "dent", "kneeMean": "dent",
    "nbLeanTotal": "peak", "trunk_com_speed": "peak", "pelvis_path_curv": "peak",
}

DTW_FEATURE_CHANNELS = ("hipL", "hipR")


# --------------------------------------------------------------------------- #
# DTW (moved from extract_align_transitions.py)
# --------------------------------------------------------------------------- #
def dtw_path(a, b):
    """Classic O(nm) DTW on (n,d) / (m,d) feature matrices; euclidean local cost."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n, m = len(a), len(b)
    cost = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        D[i, 1:] = cost[i - 1]
        for j in range(1, m + 1):
            D[i, j] += min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    path, (i, j) = [], (n, m)
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        step = np.argmin([D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]])
        i, j = (i - 1, j - 1) if step == 0 else (i - 1, j) if step == 1 else (i, j - 1)
    return path[::-1]


def apply_path(curve, path, n_ref):
    """Average `curve` onto a reference timeline of n_ref samples along a DTW path."""
    curve = np.asarray(curve, dtype=np.float64)
    acc = defaultdict(list)
    for i, j in path:
        acc[i].append(curve[j])
    out = np.empty(n_ref)
    for i in range(n_ref):
        vals = np.asarray(acc[i], dtype=np.float64)
        out[i] = np.nan if (vals.size == 0 or np.all(np.isnan(vals))) else np.nanmean(vals)
    return out


# The DTW path depends only on the feature pair, never on the plotted channel, so the
# same (ref, subject) path is reused across every channel and every metric family of a
# mode. Keyed on identities supplied by the caller; disabled when cache_key is None.
_PATH_CACHE = {}
_PATH_CACHE_MAX = 50000


def cached_dtw_path(ref_feat, cur_feat, cache_key=None):
    if cache_key is None:
        return dtw_path(ref_feat, cur_feat)
    p = _PATH_CACHE.get(cache_key)
    if p is None:
        p = dtw_path(ref_feat, cur_feat)
        if len(_PATH_CACHE) < _PATH_CACHE_MAX:
            _PATH_CACHE[cache_key] = p
    return p


def warp_to_ref(curve, ref_feat, cur_feat, cache_key=None):
    """Warp `curve` (aligned with cur_feat) onto the reference timeline of ref_feat."""
    path = cached_dtw_path(ref_feat, cur_feat, cache_key)
    return apply_path(curve, path, len(ref_feat))


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def fill_nan(x):
    """Linear interpolation over interior NaNs + edge hold; all-NaN -> zeros.

    DTW cannot cope with NaN in the feature matrix, so features are filled;
    plotted curves keep their NaNs.
    """
    x = np.asarray(x, dtype=np.float64).copy()
    good = np.isfinite(x)
    if good.all():
        return x
    if not good.any():
        return np.zeros_like(x)
    idx = np.arange(len(x))
    x[~good] = np.interp(idx[~good], idx[good], x[good])
    return x


def feature_matrix(signals, channels):
    """(n, len(channels)) NaN-free DTW feature matrix from a signals dict."""
    return np.stack([fill_nan(signals[c]) for c in channels], axis=1)


def linear_resample(y, n_out):
    """Resample `y` onto n_out samples (used when a DTW segment is < 3 frames)."""
    y = np.asarray(y, dtype=np.float64)
    if len(y) == n_out:
        return y.copy()
    if n_out <= 0:
        return np.zeros(0)
    if len(y) == 0:
        return np.full(n_out, np.nan)
    if len(y) == 1:
        return np.full(n_out, y[0])
    src = np.linspace(0.0, 1.0, len(y))
    dst = np.linspace(0.0, 1.0, n_out)
    return np.interp(dst, src, y)


def nanmean_min_n(M, min_n=MIN_SUBJECTS):
    """Column-wise nanmean of a (subjects, T) matrix, NaN where fewer than min_n."""
    M = np.asarray(M, dtype=np.float64)
    cnt = np.isfinite(M).sum(axis=0)
    out = np.full(M.shape[1], np.nan)
    ok = cnt >= min_n
    if ok.any():
        with np.errstate(invalid="ignore"):
            out[ok] = np.nanmean(M[:, ok], axis=0)
    return out


def support_xlim(x, M, min_n=MIN_SUBJECTS, pad_frac=0.05):
    """x range over which at least `min_n` rows of M contribute, padded by pad_frac.

    Peak-anchored overlays pad every curve onto the union grid, so a couple of very
    long outlier events (typically stroke turns) can stretch the axis until the
    population is a sliver in the middle. Limiting the view to the well-populated
    support keeps the cohort readable; individual curves simply run off the panel.
    """
    cnt = np.isfinite(np.asarray(M, dtype=np.float64)).sum(axis=0)
    ok = np.flatnonzero(cnt >= min_n)
    if ok.size == 0:
        return None
    lo, hi = float(x[ok[0]]), float(x[ok[-1]])
    pad = pad_frac * (hi - lo) if hi > lo else (x[1] - x[0] if len(x) > 1 else 1.0)
    return lo - pad, hi + pad


# --------------------------------------------------------------------------- #
# anchors
# --------------------------------------------------------------------------- #
def find_anchor(curve, polarity):
    """Local index of the anchor extremum, excluding the first and last frame.

    polarity: "peak" -> argmax, "dent" -> argmin, "abs" -> argmax |curve|,
              "mixed" -> whichever extremum has the larger prominence for THIS curve.
    Edge frames are excluded because gradient-type signals have derivative
    artefacts there. Curves shorter than 3 frames fall back to the whole range.
    """
    y = np.asarray(curve, dtype=np.float64)
    n = len(y)
    if n == 0:
        raise ValueError("empty curve")
    lo, hi = (1, n - 1) if n >= 3 else (0, n)
    seg = y[lo:hi]
    if not np.isfinite(seg).any():
        return lo + len(seg) // 2
    if polarity == "peak":
        return lo + int(np.nanargmax(seg))
    if polarity == "dent":
        return lo + int(np.nanargmin(seg))
    if polarity == "abs":
        return lo + int(np.nanargmax(np.abs(seg)))
    if polarity == "mixed":
        pm, pn = prominences(y)
        return find_anchor(y, "peak" if pm >= pn else "dent")
    raise ValueError(f"unknown polarity {polarity!r}")


def prominences(curve):
    """(prom_max, prom_min) of a curve relative to its first/last 10 % baseline.

    Extrema are searched away from the first/last frame (same rule as find_anchor).
    """
    y = np.asarray(curve, dtype=np.float64)
    n = len(y)
    k = max(1, int(round(BASE_FRAC * n)))
    edges = np.concatenate([y[:k], y[-k:]])
    base = np.nanmedian(edges) if np.isfinite(edges).any() else 0.0
    lo, hi = (1, n - 1) if n >= 3 else (0, n)
    seg = y[lo:hi]
    if not np.isfinite(seg).any():
        return 0.0, 0.0
    return float(np.nanmax(seg) - base), float(base - np.nanmin(seg))


def decide_polarity(curves, channel, cls):
    """Vote "peak or dent" for a (channel, class group) population.

    curves : iterable of 1-D arrays (one per subject in the group)
    returns (polarity, agreement) with polarity in
    {"peak", "dent", "mixed", "abs"}; "abs" only via a physics override
    (turn / pelvis_v_up), agreement = 1.0 for every override.
    """
    ov = POLARITY_OVERRIDES.get(channel)
    if isinstance(ov, dict):
        ov = ov.get(cls)
    if ov:
        return ov, 1.0

    curves = [np.asarray(c, dtype=np.float64) for c in curves]
    votes = []
    for y in curves:
        if len(y) < 3 or not np.isfinite(y).any():
            continue
        pm, pn = prominences(y)
        votes.append(pm > pn)
    if not votes:
        return "mixed", 0.0
    frac_peak = float(np.mean(votes))
    if frac_peak >= VOTE_THRESHOLD:
        return "peak", frac_peak
    if (1.0 - frac_peak) >= VOTE_THRESHOLD:
        return "dent", 1.0 - frac_peak
    return "mixed", max(frac_peak, 1.0 - frac_peak)


def anchor_overlay(curves, anchors, fps=FPS):
    """Pad curves onto a common [-pre_max, +post_max] grid around their anchors.

    returns (x, M): x = time axis in seconds (0 at the anchor),
    M = (len(curves), len(x)) NaN-padded matrix, row i holding curves[i] with
    curves[i][anchors[i]] landing exactly on x == 0.
    """
    curves = [np.asarray(c, dtype=np.float64) for c in curves]
    anchors = [int(a) for a in anchors]
    if not curves:
        return np.zeros(0), np.zeros((0, 0))
    pre_max = max(anchors)
    post_max = max(len(c) - 1 - a for c, a in zip(curves, anchors))
    width = pre_max + post_max + 1
    M = np.full((len(curves), width), np.nan)
    for i, (c, a) in enumerate(zip(curves, anchors)):
        off = pre_max - a
        M[i, off:off + len(c)] = c
    x = (np.arange(width) - pre_max) / fps
    return x, M


# --------------------------------------------------------------------------- #
# two-sided DTW
# --------------------------------------------------------------------------- #
def two_sided_dtw(curve, feat, ref_feat, anchor, ref_anchor, cache_key=None):
    """Warp `curve` onto the reference timeline with the anchor pinned.

    The pre-anchor segment (frames 0..anchor inclusive) is DTW-warped onto the
    reference's pre-anchor segment and the post-anchor segment (anchor+1..end)
    onto the reference's post-anchor segment; the two are concatenated, so the
    result has len(ref_feat) samples and curve[anchor] lands on index
    `ref_anchor`. Segments shorter than 3 frames are linearly resampled instead
    (DTW is meaningless there).

    returns (warped, ref_anchor)
    """
    curve = np.asarray(curve, dtype=np.float64)
    feat = np.atleast_2d(np.asarray(feat, dtype=np.float64))
    ref_feat = np.atleast_2d(np.asarray(ref_feat, dtype=np.float64))
    if feat.shape[0] == 1 and feat.shape[1] == len(curve):
        feat = feat.T
    if ref_feat.shape[0] == 1:
        ref_feat = ref_feat.T
    n_ref = len(ref_feat)
    anchor = int(np.clip(anchor, 0, len(curve) - 1))
    ref_anchor = int(np.clip(ref_anchor, 0, n_ref - 1))

    parts = []
    for side, (c_sl, r_sl) in enumerate(((slice(0, anchor + 1), slice(0, ref_anchor + 1)),
                                         (slice(anchor + 1, len(curve)),
                                          slice(ref_anchor + 1, n_ref)))):
        y, f, rf = curve[c_sl], feat[c_sl], ref_feat[r_sl]
        n_out = len(rf)
        if n_out == 0:
            continue
        if len(y) < 3 or n_out < 3:
            parts.append(linear_resample(y, n_out))
        else:
            ck = None if cache_key is None else cache_key + (side, anchor, ref_anchor)
            parts.append(warp_to_ref(y, rf, f, cache_key=ck))
    warped = np.concatenate(parts) if parts else np.full(n_ref, np.nan)
    assert len(warped) == n_ref, (len(warped), n_ref)
    return warped, ref_anchor


# --------------------------------------------------------------------------- #
# panel-level driver used by plot_transitions.py
# --------------------------------------------------------------------------- #
def _event_id(key, event):
    """Cache identity of one event: unique across groups and sources."""
    return (key, event.get("start_f"), event.get("end_f"))


def pick_reference(items, cohort_of, dur_channel="hipL"):
    """Median-duration HEALTHY subject of the group (all subjects if none healthy)."""
    keys = sorted(items)
    hkeys = [k for k in keys if cohort_of.get(k) == "healthy"] or keys
    durs = [len(items[k]["signals"][dur_channel]) for k in hkeys]
    return hkeys[int(np.argsort(durs)[len(durs) // 2])]


def align_panel(items, cohort_of, mode, channel, cls, fps=FPS):
    """Everything one panel needs, for one alignment mode.

    items : {subject_key: EVENT}  (EVENT per briefs/PKL_SCHEMA.md)
    returns dict with
      series   : {subject_key: (x, y)}
      means    : {cohort: (x, y, n)}   cohort nanmean where n >= MIN_SUBJECTS
      vline    : x position of the anchor marker (None for unaligned/dtw)
      xlim     : (lo, hi) covering the grid where >= MIN_SUBJECTS curves contribute,
                 padded 5 % (peak-anchored modes only; None elsewhere, where every
                 curve already spans the same axis). A few very long outlier events
                 would otherwise squeeze the population into a sliver.
      xlabel   : axis label
      polarity : voted polarity (own-anchor modes only) else None
      agreement: vote agreement (own-anchor modes only) else None
      ref_key  : reference subject key (DTW modes) else None
    """
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    keys = sorted(items)
    out = {"series": {}, "means": {}, "vline": None, "xlim": None, "xlabel": "",
           "polarity": None, "agreement": None, "ref_key": None}
    if not keys:
        return out

    curves = {k: np.asarray(items[k]["signals"][channel], dtype=np.float64) for k in keys}

    # --- anchors ---------------------------------------------------------- #
    anchors = None
    if mode in ("peak_own", "peak_own_dtw"):
        pol, agr = decide_polarity([curves[k] for k in keys], channel, cls)
        out["polarity"], out["agreement"] = pol, agr
        anchors = {k: find_anchor(curves[k], pol) for k in keys}
    elif mode in ("peak_common", "peak_common_dtw"):
        anchors = {}
        for k in keys:
            a = items[k].get("anchors", {}).get(COMMON_ANCHOR_KEY)
            if a is None:
                a = find_anchor(fill_nan(items[k]["signals"]["pelvis_v_up"]),
                                POLARITY_OVERRIDES["pelvis_v_up"].get(cls, "peak"))
            anchors[k] = int(np.clip(int(a), 0, len(curves[k]) - 1))

    # --- unaligned -------------------------------------------------------- #
    if mode == "unaligned":
        for k in keys:
            out["series"][k] = (np.linspace(0, 1, len(curves[k])), curves[k])
        out["xlabel"] = "normalized time"
        # no meaningful cross-subject mean on a normalized axis with unequal
        # sampling: resample onto a common 0-1 grid for the cohort mean
        grid = np.linspace(0, 1, 101)
        by_coh = defaultdict(list)
        for k in keys:
            by_coh[cohort_of.get(k, "healthy")].append(
                np.interp(grid, np.linspace(0, 1, len(curves[k])), curves[k]))
        for coh, rows in by_coh.items():
            out["means"][coh] = (grid, nanmean_min_n(np.stack(rows)), len(rows))
        return out

    # --- peak-anchored overlays ------------------------------------------- #
    if mode in PEAK_MODES:
        x, M = anchor_overlay([curves[k] for k in keys], [anchors[k] for k in keys], fps)
        for k in keys:
            out["series"][k] = ((np.arange(len(curves[k])) - anchors[k]) / fps, curves[k])
        by_coh = defaultdict(list)
        for i, k in enumerate(keys):
            by_coh[cohort_of.get(k, "healthy")].append(M[i])
        for coh, rows in by_coh.items():
            out["means"][coh] = (x, nanmean_min_n(np.stack(rows)), len(rows))
        out["vline"] = 0.0
        out["xlim"] = support_xlim(x, M, MIN_SUBJECTS)
        out["xlabel"] = "t - t_anchor (s)"
        return out

    # --- DTW modes -------------------------------------------------------- #
    ref_key = pick_reference(items, cohort_of)
    out["ref_key"] = ref_key
    feat_channels = (channel,) if mode == "peak_own_dtw" else DTW_FEATURE_CHANNELS
    ref_feat = feature_matrix(items[ref_key]["signals"], feat_channels)
    n_ref = len(ref_feat)
    x = np.arange(n_ref) / fps

    ref_anchor = None
    if mode in ("peak_own_dtw", "peak_common_dtw"):
        ref_anchor = anchors[ref_key]
        out["vline"] = ref_anchor / fps

    ref_id = _event_id(ref_key, items[ref_key])
    by_coh = defaultdict(list)
    for k in keys:
        feat = feature_matrix(items[k]["signals"], feat_channels)
        ck = (feat_channels, ref_id, _event_id(k, items[k]))
        if mode == "dtw":
            y = warp_to_ref(curves[k], ref_feat, feat, cache_key=ck)
        else:
            y, _ = two_sided_dtw(curves[k], feat, ref_feat, anchors[k], ref_anchor,
                                 cache_key=ck)
        out["series"][k] = (x, y)
        by_coh[cohort_of.get(k, "healthy")].append(y)
    for coh, rows in by_coh.items():
        out["means"][coh] = (x, nanmean_min_n(np.stack(rows)), len(rows))
    out["xlabel"] = "t (s, ref timeline)"
    return out


# --------------------------------------------------------------------------- #
# self-test
# --------------------------------------------------------------------------- #
def _synth(n, centre_frac, width, amp, sign=1.0, base=10.0, noise=0.0, seed=0):
    """Gaussian bump (sign=+1) or dent (sign=-1) on a flat baseline."""
    t = np.arange(n, dtype=np.float64)
    c = centre_frac * (n - 1)
    y = base + sign * amp * np.exp(-0.5 * ((t - c) / width) ** 2)
    if noise:
        y = y + np.random.default_rng(seed).normal(0, noise, n)
    return y


def _self_test(verbose=True):
    rng = np.random.default_rng(0)
    ok = []

    def check(name, cond, extra=""):
        ok.append(bool(cond))
        if verbose:
            print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' — ' + extra) if extra else ''}")

    # ---- synthetic populations: shifted / stretched gaussians --------------
    peak_curves, dent_curves = [], []
    for i in range(10):
        n = int(rng.integers(60, 120))
        cf = float(rng.uniform(0.35, 0.65))
        w = float(rng.uniform(n / 14, n / 7))
        peak_curves.append(_synth(n, cf, w, 20.0, +1.0, noise=0.05, seed=i))
        dent_curves.append(_synth(n, cf, w, 20.0, -1.0, base=170.0, noise=0.05, seed=100 + i))

    pol, agr = decide_polarity(peak_curves, "synthPeak", "sit2stand")
    check("decide_polarity(peak population) == peak", pol == "peak" and agr >= 0.7,
          f"got {pol} agr={agr:.2f}")
    pol_d, agr_d = decide_polarity(dent_curves, "synthDent", "sit2stand")
    check("decide_polarity(dent population) == dent", pol_d == "dent" and agr_d >= 0.7,
          f"got {pol_d} agr={agr_d:.2f}")

    mix = peak_curves[:5] + dent_curves[:5]
    pol_m, _ = decide_polarity(mix, "synthMix", "sit2stand")
    check("decide_polarity(50/50 population) == mixed", pol_m == "mixed", f"got {pol_m}")

    check("override hipL -> dent", decide_polarity(peak_curves, "hipL", "sit2stand")[0] == "dent")
    check("override pelvis_v_up sit2stand -> peak",
          decide_polarity(dent_curves, "pelvis_v_up", "sit2stand")[0] == "peak")
    check("override pelvis_v_up stand2sit -> dent",
          decide_polarity(peak_curves, "pelvis_v_up", "stand2sit")[0] == "dent")
    check("override pelvis_v_up turn -> abs",
          decide_polarity(peak_curves, "pelvis_v_up", "turn")[0] == "abs")

    # ---- find_anchor excludes the edges ------------------------------------
    edge = np.array([99.0, 1.0, 2.0, 3.0, 98.0])
    check("find_anchor ignores first/last frame", find_anchor(edge, "peak") == 3,
          f"got {find_anchor(edge, 'peak')}")
    for y in peak_curves:
        a = find_anchor(y, "peak")
        if not (a == int(np.argmax(y)) and 0 < a < len(y) - 1):
            check("find_anchor(peak) == argmax", False)
            break
    else:
        check("find_anchor(peak) == argmax for all peak curves", True)
    for y in dent_curves:
        a = find_anchor(y, "dent")
        if not (a == int(np.argmin(y)) and 0 < a < len(y) - 1):
            check("find_anchor(dent) == argmin", False)
            break
    else:
        check("find_anchor(dent) == argmin for all dent curves", True)

    # ---- anchor_overlay: anchored sample sits at x = 0 ---------------------
    anch = [find_anchor(y, "peak") for y in peak_curves]
    x, M = anchor_overlay(peak_curves, anch, FPS)
    i0 = int(np.argmin(np.abs(x)))
    check("anchor_overlay x has an exact zero", np.isclose(x[i0], 0.0))
    col = M[:, i0]
    exact = all(np.isclose(col[i], peak_curves[i][anch[i]]) for i in range(len(peak_curves)))
    check("anchor_overlay column at x=0 == each curve's extremum", exact)
    maxima = [np.nanmax(y) for y in peak_curves]
    check("x=0 column equals the curve maxima",
          all(np.isclose(col[i], maxima[i]) for i in range(len(peak_curves))))
    check("anchor_overlay row lengths preserved (no NaN inside the support)",
          all(np.isfinite(M[i]).sum() == len(peak_curves[i]) for i in range(len(peak_curves))))
    cm = nanmean_min_n(M, MIN_SUBJECTS)
    check("cohort nanmean is NaN where n < 3",
          np.all(np.isnan(cm[np.isfinite(M).sum(0) < MIN_SUBJECTS])) and np.isfinite(cm[i0]))

    # ---- support_xlim clips the outlier-stretched grid ---------------------
    xl = support_xlim(x, M, MIN_SUBJECTS)
    okc = np.flatnonzero(np.isfinite(M).sum(0) >= MIN_SUBJECTS)
    check("support_xlim brackets the n>=3 support",
          xl is not None and xl[0] < x[okc[0]] and xl[1] > x[okc[-1]])
    check("support_xlim is no wider than the padded full grid",
          xl[0] >= x[0] - 0.05 * (x[-1] - x[0]) and xl[1] <= x[-1] + 0.05 * (x[-1] - x[0]))
    # one 10x-long outlier must not stretch the view
    long_one = _synth(20 * len(peak_curves[0]), 0.5, 40, 20.0)
    xo, Mo = anchor_overlay(peak_curves + [long_one],
                            anch + [find_anchor(long_one, "peak")], FPS)
    xlo = support_xlim(xo, Mo, MIN_SUBJECTS)
    check("support_xlim ignores a lone 20x-long outlier",
          (xlo[1] - xlo[0]) < 0.25 * (xo[-1] - xo[0]),
          f"view {xlo[1] - xlo[0]:.1f}s of grid {xo[-1] - xo[0]:.1f}s")
    check("support_xlim returns None when nothing reaches n>=3",
          support_xlim(x, M[:2], MIN_SUBJECTS) is None)

    # dent overlay
    anch_d = [find_anchor(y, "dent") for y in dent_curves]
    xd, Md = anchor_overlay(dent_curves, anch_d, FPS)
    j0 = int(np.argmin(np.abs(xd)))
    check("dent overlay: x=0 column equals the curve minima",
          all(np.isclose(Md[i, j0], np.nanmin(dent_curves[i])) for i in range(len(dent_curves))))

    # ---- two_sided_dtw ------------------------------------------------------
    ref = peak_curves[0]
    ref_a = find_anchor(ref, "peak")
    ref_feat = ref[:, None]
    lens_ok, anchor_ok, maxerr = True, True, 0.0
    for y in peak_curves[1:]:
        a = find_anchor(y, "peak")
        w, ra = two_sided_dtw(y, y[:, None], ref_feat, a, ref_a)
        lens_ok &= (len(w) == len(ref)) and (ra == ref_a)
        maxerr = max(maxerr, abs(w[ref_a] - y[a]))
        anchor_ok &= abs(w[ref_a] - y[a]) < 1.0
    check("two_sided_dtw output has reference length", lens_ok)
    check("two_sided_dtw maps the anchor onto ref_anchor", anchor_ok,
          f"max |w[ref_a] - y[a]| = {maxerr:.4f}")

    # anchor at the very first / last frame (degenerate segments)
    n = 40
    y = _synth(n, 0.02, 5, 20.0)
    w, _ = two_sided_dtw(y, y[:, None], ref_feat, 1, ref_a)
    check("two_sided_dtw handles a 2-frame pre segment", len(w) == len(ref))
    y2 = _synth(n, 0.98, 5, 20.0)
    w2, _ = two_sided_dtw(y2, y2[:, None], ref_feat, n - 2, ref_a)
    check("two_sided_dtw handles a 1-frame post segment", len(w2) == len(ref))
    w3, _ = two_sided_dtw(ref, ref_feat, ref_feat, ref_a, ref_a)
    check("two_sided_dtw is the identity on the reference itself",
          np.allclose(w3, ref, atol=1e-9))

    # ---- warp_to_ref / dtw_path sanity -------------------------------------
    p = dtw_path(ref_feat, peak_curves[1][:, None])
    check("dtw_path starts at (0,0) and ends at (n-1,m-1)",
          p[0] == (0, 0) and p[-1] == (len(ref) - 1, len(peak_curves[1]) - 1))
    check("warp_to_ref returns the reference length",
          len(warp_to_ref(peak_curves[1], ref_feat, peak_curves[1][:, None])) == len(ref))

    # ---- align_panel end-to-end on a fake group ----------------------------
    items, cohort_of = {}, {}
    for i, y in enumerate(peak_curves):
        n = len(y)
        sig = {"hipL": _synth(n, 0.5, n / 8, -60.0, base=170.0),
               "hipR": _synth(n, 0.5, n / 8, -60.0, base=170.0),
               "pelvis_v_up": _synth(n, 0.45, n / 10, 0.6, base=0.0),
               "synthPeak": y}
        items[f"s{i:02d}"] = {"signals": sig,
                              "anchors": {COMMON_ANCHOR_KEY: int(np.argmax(sig["pelvis_v_up"]))}}
        cohort_of[f"s{i:02d}"] = "healthy" if i % 3 else "stroke"
    for mode in MODES:
        r = align_panel(items, cohort_of, mode, "synthPeak", "sit2stand")
        good = len(r["series"]) == len(items) and all(
            len(xx) == len(yy) for xx, yy in r["series"].values())
        check(f"align_panel[{mode}] returns consistent series", good)
    r = align_panel(items, cohort_of, "peak_own", "synthPeak", "sit2stand")
    check("align_panel[peak_own] votes peak", r["polarity"] == "peak")
    check("align_panel[peak_own] puts every extremum at x=0",
          all(np.isclose(xx[np.argmin(np.abs(xx))], 0.0)
              and np.isclose(yy[np.argmin(np.abs(xx))], np.nanmax(yy))
              for xx, yy in r["series"].values()))
    for mode in DTW_MODES:
        r = align_panel(items, cohort_of, mode, "synthPeak", "sit2stand")
        feat_ch = "synthPeak" if mode == "peak_own_dtw" else "hipL"
        nref = len(items[r["ref_key"]]["signals"][feat_ch])
        check(f"align_panel[{mode}] all curves have the reference length ({nref})",
              all(len(yy) == nref for _, yy in r["series"].values()))
    r = align_panel(items, cohort_of, "peak_own", "hipL", "sit2stand")
    check("align_panel[peak_own] on hipL uses the dent override", r["polarity"] == "dent")

    # ---- NaN robustness -----------------------------------------------------
    yn = peak_curves[1].copy()
    yn[5:8] = np.nan
    check("fill_nan removes NaN", np.isfinite(fill_nan(yn)).all())
    check("find_anchor tolerates NaN", 0 < find_anchor(yn, "peak") < len(yn) - 1)

    print(f"\nalignment self-test: {sum(ok)}/{len(ok)} checks passed")
    return all(ok)


if __name__ == "__main__":
    import sys
    sys.exit(0 if _self_test() else 1)
