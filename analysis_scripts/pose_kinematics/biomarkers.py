"""Per-frame biomarker signal library for metrabs SMPL-24 poses (T,24,3) in mm at 30 fps.

Two provenances are kept side by side, deliberately:

* PAPER (hotasTUG draft, draft.docx) -- interior joint angles and AP/LR
  trunk lean, computed on 5-frame **boxcar**-smoothed joint positions.  ``hipL/hipR``,
  ``kneeL/kneeR/kneeMean``, ``leanAP/leanLR``.  Unchanged from ``extract_align_transitions.py``.
* NOTEBOOK (tinetti_kinematic.ipynb, cells 10/14/16) -- everything else.  Its
  smoothing convention is a 5-frame running **median** (``moving_average_nan``) and its
  derivatives are ``nan_gradient_1d`` (linear interpolation across NaN, then np.gradient).
  Velocity-type recipe: median-smooth the position -> gradient -> median-smooth the result.

Signals are computed once for the WHOLE recording so that interval slices keep clean edges
(no derivative artefacts introduced by cutting first).  ``interval_signals`` then slices and
adds the four quantities that are only defined relative to an interval start.

Frames of reference.  ``world_up`` is the calibrated up vector in camera coordinates.
"Heading" is the horizontal orientation of the shoulder (or hip) left-right axis about
world-up: ``R - L``, projected perpendicular to up, normalised.  Heading rotation is the
signed angle to the recording's first valid axis, unwrapped; heading velocity is its
derivative.  Because unwrapping only depends on consecutive differences, the rotation of an
interval is exactly ``heading[a:b] - heading[a]`` -- no re-integration of a smoothed
velocity is involved.

Units: pelvis_h mm, pelvis_v_up m/s, trunk_com_speed m/s, foot separations mm, curvature
1/mm, all angles deg, heading velocities deg/s.
"""
import numpy as np

FPS = 30.0
SMOOTH_W = 5                 # paper boxcar window (frames)
NB_SMOOTH_W = 5              # notebook running-median window (frames)
CURVATURE_SPEED_EPS = 1e-8   # TURN_TS_CURVATURE_SPEED_EPS

# ---------------------------------------------------------------- SMPL-24 keypoints
SMPL24 = {"pelvis": 0, "left_hip": 1, "right_hip": 2, "spine1": 3, "left_knee": 4,
          "right_knee": 5, "spine2": 6, "left_ankle": 7, "right_ankle": 8, "spine3": 9,
          "left_foot": 10, "right_foot": 11, "neck": 12, "left_collar": 13,
          "right_collar": 14, "head": 15, "left_shoulder": 16, "right_shoulder": 17}
PELVIS, L_HIP, R_HIP = 0, 1, 2
L_KNEE, R_KNEE, L_ANKLE, R_ANKLE, NECK = 4, 5, 7, 8, 12

# notebook cell 10 (trunk lean)
LOWER_TRUNK_KPS = [SMPL24["pelvis"], SMPL24["left_hip"], SMPL24["right_hip"]]
UPPER_TRUNK_KPS = [SMPL24["spine3"], SMPL24["neck"],
                   SMPL24["left_shoulder"], SMPL24["right_shoulder"]]
LEFT_BODY_KPS = [SMPL24["left_hip"], SMPL24["left_shoulder"]]
RIGHT_BODY_KPS = [SMPL24["right_hip"], SMPL24["right_shoulder"]]
# notebook cell 14 (turn time series)
TURN_TS_TRUNK_COM_KPS = [SMPL24["pelvis"], SMPL24["left_hip"], SMPL24["right_hip"],
                         SMPL24["spine1"], SMPL24["spine2"], SMPL24["spine3"],
                         SMPL24["neck"], SMPL24["left_collar"], SMPL24["right_collar"],
                         SMPL24["left_shoulder"], SMPL24["right_shoulder"]]

# whole-recording signals (order = pkl meta["signals"] prefix)
WHOLE_SIGNALS = ["hipL", "hipR", "kneeL", "kneeR", "kneeMean", "leanAP", "leanLR",
                 "nbLeanAP", "nbLeanLR", "nbLeanTotal", "pelvis_h", "pelvis_v_up",
                 "trunk_com_speed", "shoulder_headvel", "hip_headvel",
                 "shoulder_hip_torsion", "foot_sep_LR", "foot_sep_AP", "pelvis_path_curv"]
INTERVAL_SIGNALS = ["pelvis_h_rel", "shoulder_rot", "hip_rot", "vert_progress_pct"]
# full per-event signal list, order per briefs/PKL_SCHEMA.md
SIGNALS = ["hipL", "hipR", "kneeL", "kneeR", "kneeMean", "leanAP", "leanLR",
           "nbLeanAP", "nbLeanLR", "nbLeanTotal",
           "pelvis_h", "pelvis_h_rel", "pelvis_v_up", "trunk_com_speed",
           "shoulder_headvel", "hip_headvel", "shoulder_rot", "hip_rot",
           "shoulder_hip_torsion", "foot_sep_LR", "foot_sep_AP",
           "pelvis_path_curv", "vert_progress_pct"]
assert set(SIGNALS) == set(WHOLE_SIGNALS) | set(INTERVAL_SIGNALS)

SIGNAL_DEFS = {
    "hipL": "paper interior angle thigh vs trunk-up (neck-pelvis), left; 180=extended (deg)",
    "hipR": "paper interior angle thigh vs trunk-up (neck-pelvis), right; 180=extended (deg)",
    "kneeL": "paper interior angle at (hip,knee,ankle), left; 180=extended (deg)",
    "kneeR": "paper interior angle at (hip,knee,ankle), right; 180=extended (deg)",
    "kneeMean": "mean of kneeL and kneeR (deg)",
    "leanAP": "paper lean: trunk axis vs world-up, anterior-posterior component, +forward (deg)",
    "leanLR": "paper lean: trunk axis vs world-up, left-right component, +right (deg)",
    "nbLeanAP": "notebook trunk lean (lower->upper trunk centroid axis), AP component (deg)",
    "nbLeanLR": "notebook trunk lean, LR component, + toward skeleton right (deg)",
    "nbLeanTotal": "notebook trunk lean, total tilt from world-up, unsigned (deg)",
    "pelvis_h": "pelvis keypoint projected on world-up (mm)",
    "pelvis_h_rel": "pelvis_h minus its value at the interval start (mm)",
    "pelvis_v_up": "upward pelvis velocity, notebook recipe on pelvis_h, + = rising (m/s)",
    "trunk_com_speed": "speed of the 11-keypoint trunk centroid, median-smoothed (m/s)",
    "shoulder_headvel": "d/dt unwrapped shoulder left-right axis heading about world-up (deg/s); "
                        "turn events: sign-normalised so + = direction of the turn",
    "hip_headvel": "d/dt unwrapped hip left-right axis heading about world-up (deg/s); "
                   "turn events: sign-normalised so + = direction of the turn",
    "shoulder_rot": "cumulative unwrapped shoulder heading rotation since interval start (deg); "
                    "turn events: sign-normalised so + = direction of the turn",
    "hip_rot": "cumulative unwrapped hip heading rotation since interval start (deg); "
               "turn events: sign-normalised so + = direction of the turn",
    "shoulder_hip_torsion": "signed angle from hip LR axis to shoulder LR axis about world-up (deg); "
                            "turn events: sign-normalised so + = shoulders lead in the turn direction",
    "foot_sep_LR": "(right foot - left foot) . body LR axis (mm)",
    "foot_sep_AP": "(left foot - right foot) . body AP axis (mm)",
    "pelvis_path_curv": "curvature of the pelvis horizontal path, median-smoothed (1/mm)",
    "vert_progress_pct": "pelvis-height progress within the interval: sit2stand = ascent %, "
                         "stand2sit / turn = descent %, 0-100",
}


# ---------------------------------------------------------------- notebook primitives
def moving_average_nan(trace, window_frames=NB_SMOOTH_W):
    """Notebook cell 10: running MEDIAN over a centred window, ignoring NaN."""
    trace = np.asarray(trace, dtype=float)
    window_frames = int(window_frames)
    if window_frames <= 1:
        return trace.copy()
    smoothed = np.full_like(trace, np.nan, dtype=float)
    n = len(trace)
    half_before, half_after = (window_frames - 1) // 2, window_frames // 2
    for i in range(n):
        v = trace[max(0, i - half_before):min(n, i + half_after + 1)]
        v = v[np.isfinite(v)]
        if v.size:
            smoothed[i] = np.median(v)
    return smoothed


def nan_gradient_1d(trace, dt):
    """Notebook cell 10: gradient after linear interpolation across NaN."""
    trace = np.asarray(trace, dtype=float).squeeze()
    grad = np.full_like(trace, np.nan, dtype=float)
    finite = np.isfinite(trace)
    if np.sum(finite) < 2:
        return grad
    x = np.arange(len(trace), dtype=float) * dt
    filled = trace.copy()
    filled[~finite] = np.interp(x[~finite], x[finite], trace[finite])
    grad[:] = np.gradient(filled, dt, edge_order=2 if len(filled) >= 3 else 1)
    return grad


def ts_nan_gradient_1d(trace, dt):
    """Notebook cell 14 variant: as above but NaN samples stay NaN."""
    trace = np.asarray(trace, dtype=float).reshape(-1)
    out = np.full_like(trace, np.nan, dtype=float)
    finite = np.isfinite(trace)
    if trace.size < 2 or np.sum(finite) < 2:
        return out
    x = np.arange(trace.size, dtype=float)
    interp = np.interp(x, x[finite], trace[finite])
    out = np.gradient(interp, dt, edge_order=2 if trace.size >= 3 else 1)
    out[~finite] = np.nan
    return out


def unit_vector(vec):
    vec = np.asarray(vec, dtype=float).reshape(-1)
    n = np.linalg.norm(vec)
    if not np.isfinite(n) or n <= 0:
        raise ValueError(f"invalid vector norm {n}")
    return vec / n


def normalize_rows(vectors):
    v = np.asarray(vectors, dtype=float)
    if v.ndim == 1:
        v = v[None, :]
    out = np.full_like(v, np.nan, dtype=float)
    norms = np.linalg.norm(v, axis=1)
    ok = np.isfinite(norms) & (norms > 0)
    out[ok] = v[ok] / norms[ok, None]
    return out


def project_out_axis(vectors, axis):
    v = np.asarray(vectors, dtype=float)
    axis = unit_vector(axis)
    if v.ndim == 1:
        return v - np.dot(v, axis) * axis
    return v - (v @ axis)[:, None] * axis[None, :]


def fill_invalid_rows(rows):
    """Forward-fill non-finite rows (backward-fill the leading block)."""
    rows = np.asarray(rows, dtype=float).copy()
    if rows.ndim == 1:
        rows = rows[None, :]
    valid = np.flatnonzero(np.all(np.isfinite(rows), axis=1))
    if valid.size == 0:
        return rows
    first = int(valid[0])
    rows[:first] = rows[first]
    last_valid = rows[first].copy()
    for i in range(first + 1, len(rows)):
        if np.all(np.isfinite(rows[i])):
            last_valid = rows[i].copy()
        else:
            rows[i] = last_valid
    return rows


def nanmean_keypoints(pose, kps):
    pose = np.asarray(pose, dtype=float)
    pts = pose[:, list(kps), :]
    valid = np.all(np.isfinite(pts), axis=2)
    out = np.full((pose.shape[0], 3), np.nan, dtype=float)
    for i in range(pose.shape[0]):
        if np.any(valid[i]):
            out[i] = np.nanmean(pts[i, valid[i]], axis=0)
    return out


def foot_points(pose, foot_kp, ankle_kp):
    """Foot keypoint with the ankle substituted where the foot is not finite."""
    foot = np.asarray(pose[:, foot_kp, :], dtype=float).copy()
    ankle = np.asarray(pose[:, ankle_kp, :], dtype=float)
    use_ankle = ~np.all(np.isfinite(foot), axis=1)
    foot[use_ankle] = ankle[use_ankle]
    return foot


def signed_angle_deg(reference_axes, target_axes, up):
    """Signed angle reference->target measured about ``up`` (right-hand rule), deg."""
    ref = np.atleast_2d(np.asarray(reference_axes, dtype=float))
    tgt = np.atleast_2d(np.asarray(target_axes, dtype=float))
    up = unit_vector(up)
    if len(ref) == 1 and len(tgt) > 1:
        ref = np.repeat(ref, len(tgt), axis=0)
    if len(tgt) == 1 and len(ref) > 1:
        tgt = np.repeat(tgt, len(ref), axis=0)
    cross_term = np.sum(np.cross(ref, tgt) * up[None, :], axis=1)
    dot_term = np.sum(ref * tgt, axis=1)
    ang = np.degrees(np.arctan2(cross_term, dot_term))
    bad = (~np.all(np.isfinite(ref), axis=1) | ~np.all(np.isfinite(tgt), axis=1)
           | ~np.isfinite(cross_term) | ~np.isfinite(dot_term))
    ang[bad] = np.nan
    return ang


def rotation_from_start_deg(projected_unit_axes, up):
    """Unwrapped signed rotation of a horizontal unit axis relative to its first valid frame."""
    axes = fill_invalid_rows(projected_unit_axes)
    valid = np.flatnonzero(np.all(np.isfinite(axes), axis=1))
    if valid.size == 0:
        return np.full(len(axes), np.nan)
    first = int(valid[0])
    ang = signed_angle_deg(axes[first], axes, up)
    out = np.full_like(ang, np.nan, dtype=float)
    finite = np.isfinite(ang)
    if np.any(finite):
        out[finite] = np.degrees(np.unwrap(np.radians(ang[finite])))
        out = out - out[first]
    return out


def horizontal_fallback_axis(up):
    up = unit_vector(up)
    cand = min([np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])],
               key=lambda c: abs(np.dot(c, up)))
    return unit_vector(project_out_axis(cand, up))


def path_basis(body_lr_unit, up):
    """Fixed horizontal (AP, LR) basis anchored on the first valid body LR axis."""
    up = unit_vector(up)
    valid = np.flatnonzero(np.all(np.isfinite(body_lr_unit), axis=1))
    lr = unit_vector(body_lr_unit[int(valid[0])]) if valid.size else horizontal_fallback_axis(up)
    ap = np.cross(up, lr)
    if not np.all(np.isfinite(ap)) or np.linalg.norm(ap) <= 1e-8:
        lr = horizontal_fallback_axis(up)
        ap = np.cross(up, lr)
    ap = unit_vector(ap)
    return ap, unit_vector(np.cross(ap, up))


def project_path_2d(points_xyz, up, path_ap_axis, path_lr_axis):
    points_xyz = np.asarray(points_xyz, dtype=float)
    horizontal = project_out_axis(points_xyz, up)
    valid = np.flatnonzero(np.all(np.isfinite(horizontal), axis=1))
    coords = np.full((len(points_xyz), 2), np.nan, dtype=float)
    if valid.size == 0:
        return coords
    rel = horizontal - horizontal[int(valid[0])][None, :]
    coords[:, 0] = rel @ path_ap_axis
    coords[:, 1] = rel @ path_lr_axis
    coords[~np.all(np.isfinite(points_xyz), axis=1)] = np.nan
    return coords


def path_curvature_2d(coords_2d, dt):
    vx = ts_nan_gradient_1d(coords_2d[:, 0], dt)
    vy = ts_nan_gradient_1d(coords_2d[:, 1], dt)
    ax = ts_nan_gradient_1d(vx, dt)
    ay = ts_nan_gradient_1d(vy, dt)
    speed_sq = vx ** 2 + vy ** 2
    denom = speed_sq ** 1.5
    curv = np.full(len(coords_2d), np.nan, dtype=float)
    ok = (np.isfinite(vx) & np.isfinite(vy) & np.isfinite(ax) & np.isfinite(ay)
          & np.isfinite(denom) & (speed_sq > CURVATURE_SPEED_EPS ** 2))
    curv[ok] = np.abs(vx[ok] * ay[ok] - vy[ok] * ax[ok]) / denom[ok]
    return curv


def compute_trunk_lean_from_pose(pose, up):
    """Notebook cell 10 ``compute_trunk_lean_from_pose`` (smoothed AP/LR/total, deg)."""
    up = unit_vector(up)
    lower = nanmean_keypoints(pose, LOWER_TRUNK_KPS)
    upper = nanmean_keypoints(pose, UPPER_TRUNK_KPS)
    left = nanmean_keypoints(pose, LEFT_BODY_KPS)
    right = nanmean_keypoints(pose, RIGHT_BODY_KPS)

    trunk_unit = normalize_rows(upper - lower)
    body_lr_unit = normalize_rows(project_out_axis(right - left, up))
    valid_lr = np.all(np.isfinite(body_lr_unit), axis=1)
    if np.any(valid_lr):
        mean_lr = np.nanmean(body_lr_unit[valid_lr], axis=0)
        if np.all(np.isfinite(mean_lr)) and np.linalg.norm(mean_lr) > 1e-8:
            mean_lr = unit_vector(mean_lr)
            align = np.sum(body_lr_unit * mean_lr[None, :], axis=1)
            flip = np.isfinite(align) & (align < 0)
            body_lr_unit[flip] = -body_lr_unit[flip]
    body_ap_unit = normalize_rows(np.cross(up[None, :], body_lr_unit))

    vert = trunk_unit @ up
    lr_c = np.sum(trunk_unit * body_lr_unit, axis=1)
    ap_c = np.sum(trunk_unit * body_ap_unit, axis=1)
    lr_deg = np.degrees(np.arctan2(lr_c, vert))
    ap_deg = np.degrees(np.arctan2(ap_c, vert))
    tot_deg = np.degrees(np.arctan2(np.sqrt(lr_c ** 2 + ap_c ** 2), vert))
    return (moving_average_nan(ap_deg), moving_average_nan(lr_deg),
            moving_average_nan(tot_deg))


# ---------------------------------------------------------------- paper primitives
def smooth(x, w=SMOOTH_W):
    """Paper 5-frame boxcar with edge replication (from extract_align_transitions.py)."""
    pad = w // 2
    xp = np.concatenate([x[:1].repeat(pad, 0), x, x[-1:].repeat(pad, 0)], axis=0)
    k = np.ones(w) / w
    flat = xp.reshape(len(xp), -1)
    res = np.empty((len(x), flat.shape[1]))
    for c in range(flat.shape[1]):
        res[:, c] = np.convolve(flat[:, c], k, mode="valid")
    return res.reshape(x.shape)


def interior_angle(v1, v2):
    n1 = np.linalg.norm(v1, axis=1)
    n2 = np.linalg.norm(v2, axis=1)
    cos = np.einsum("ij,ij->i", v1, v2) / np.clip(n1 * n2, 1e-9, None)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def angle_series(pose, world_up=None):
    """Paper angles/lean, unchanged maths: interior hip/knee angles + AP/LR trunk lean.

    ``world_up`` is the calibrated up vector; falls back to the mean trunk direction.
    """
    p = smooth(pose.astype(np.float64))
    trunk_up = p[:, NECK] - p[:, PELVIS]
    out = {}
    for side, hip, knee, ank in (("L", L_HIP, L_KNEE, L_ANKLE),
                                 ("R", R_HIP, R_KNEE, R_ANKLE)):
        out[f"hip{side}"] = interior_angle(p[:, knee] - p[:, hip], trunk_up)
        out[f"knee{side}"] = interior_angle(p[:, hip] - p[:, knee], p[:, ank] - p[:, knee])
    out["kneeMean"] = 0.5 * (out["kneeL"] + out["kneeR"])

    u = unit_vector(world_up) if world_up is not None else unit_vector(trunk_up.mean(0))
    t = trunk_up / np.linalg.norm(trunk_up, axis=1, keepdims=True)
    r = p[:, R_HIP] - p[:, L_HIP]
    r = r - np.outer(r @ u, u)
    r = r / np.clip(np.linalg.norm(r, axis=1, keepdims=True), 1e-9, None)
    f = np.cross(np.broadcast_to(u, r.shape), r)          # forward = up x right
    out["leanAP"] = np.degrees(np.arctan2(np.einsum("ij,ij->i", t, f), t @ u))
    out["leanLR"] = np.degrees(np.arctan2(np.einsum("ij,ij->i", t, r), t @ u))
    return out


# ---------------------------------------------------------------- whole-recording signals
def compute_signals(pose, world_up, fps=FPS):
    """All whole-recording signals for one pose array.

    Returns ``{name: (T,) float64}`` containing every name in ``WHOLE_SIGNALS`` plus three
    private helper traces used by ``interval_signals`` (keys prefixed with ``_``):
    ``_shoulder_head_deg`` / ``_hip_head_deg`` (unwrapped headings from recording start) and
    ``_pelvis_h_smooth`` (median-smoothed pelvis height).
    """
    pose = np.asarray(pose, dtype=np.float64)
    up = unit_vector(world_up)
    dt = 1.0 / float(fps)
    T = len(pose)

    sig = dict(angle_series(pose, up))
    sig["nbLeanAP"], sig["nbLeanLR"], sig["nbLeanTotal"] = compute_trunk_lean_from_pose(pose, up)

    # pelvis height and upward velocity (notebook recipe: smooth -> gradient -> smooth)
    pelvis_h = pose[:, PELVIS, :] @ up
    pelvis_h_smooth = moving_average_nan(pelvis_h)
    sig["pelvis_h"] = pelvis_h
    sig["pelvis_v_up"] = moving_average_nan(nan_gradient_1d(pelvis_h_smooth, dt)) / 1000.0

    # trunk-COM speed
    trunk_com = nanmean_keypoints(pose, TURN_TS_TRUNK_COM_KPS)
    vel = np.column_stack([ts_nan_gradient_1d(trunk_com[:, d], dt) for d in range(3)])
    speed = np.linalg.norm(vel, axis=1)
    speed[~np.all(np.isfinite(vel), axis=1)] = np.nan
    sig["trunk_com_speed"] = moving_average_nan(speed) / 1000.0

    # heading axes: R - L, projected horizontal, unit
    sh_lr = fill_invalid_rows(normalize_rows(project_out_axis(
        pose[:, SMPL24["right_shoulder"]] - pose[:, SMPL24["left_shoulder"]], up)))
    hp_lr = fill_invalid_rows(normalize_rows(project_out_axis(
        pose[:, R_HIP] - pose[:, L_HIP], up)))
    sh_head = rotation_from_start_deg(sh_lr, up)
    hp_head = rotation_from_start_deg(hp_lr, up)
    sig["shoulder_headvel"] = moving_average_nan(ts_nan_gradient_1d(sh_head, dt))
    sig["hip_headvel"] = moving_average_nan(ts_nan_gradient_1d(hp_head, dt))
    sig["shoulder_hip_torsion"] = signed_angle_deg(hp_lr, sh_lr, up)

    # body axes (participant sides, no hemisphere flip -- notebook turn convention)
    left_side = nanmean_keypoints(pose, LEFT_BODY_KPS)
    right_side = nanmean_keypoints(pose, RIGHT_BODY_KPS)
    body_lr = fill_invalid_rows(normalize_rows(project_out_axis(right_side - left_side, up)))
    bad = ~np.all(np.isfinite(body_lr), axis=1)
    body_lr[bad] = sh_lr[bad]
    body_lr = fill_invalid_rows(body_lr)
    body_ap = fill_invalid_rows(normalize_rows(np.cross(up[None, :], body_lr)))

    lf = foot_points(pose, SMPL24["left_foot"], SMPL24["left_ankle"])
    rf = foot_points(pose, SMPL24["right_foot"], SMPL24["right_ankle"])
    sig["foot_sep_LR"] = np.sum((rf - lf) * body_lr, axis=1)
    sig["foot_sep_AP"] = np.sum((lf - rf) * body_ap, axis=1)

    ap_axis, lr_axis = path_basis(body_lr, up)
    pelvis_2d = project_path_2d(pose[:, PELVIS, :], up, ap_axis, lr_axis)
    sig["pelvis_path_curv"] = moving_average_nan(path_curvature_2d(pelvis_2d, dt))

    sig["_shoulder_head_deg"] = sh_head
    sig["_hip_head_deg"] = hp_head
    sig["_pelvis_h_smooth"] = pelvis_h_smooth

    for k in WHOLE_SIGNALS:
        sig[k] = np.asarray(sig[k], dtype=np.float64).reshape(T)
    return sig


# ---------------------------------------------------------------- per-interval
def _first_finite(x):
    idx = np.flatnonzero(np.isfinite(x))
    return float(x[idx[0]]) if idx.size else np.nan


def _last_finite(x):
    idx = np.flatnonzero(np.isfinite(x))
    return float(x[idx[-1]]) if idx.size else np.nan


def _extremum_idx(x, mode):
    """Index of max / min / max-abs of ``x``, ignoring the first and last frame.

    Edge frames are excluded because gradient-derived signals have edge artefacts there.
    Returns 0 if the interior is entirely NaN.
    """
    n = len(x)
    lo, hi = (1, n - 1) if n >= 3 else (0, n)
    seg = np.asarray(x[lo:hi], dtype=float)
    if seg.size == 0 or not np.any(np.isfinite(seg)):
        return 0
    if mode == "max":
        j = int(np.nanargmax(seg))
    elif mode == "min":
        j = int(np.nanargmin(seg))
    else:
        j = int(np.nanargmax(np.abs(seg)))
    return lo + j


def _progress_pct(h_smooth, cls):
    """Notebook descent/ascent percentage of the pelvis-height range within the interval."""
    out = np.full(len(h_smooth), np.nan, dtype=float)
    valid = np.isfinite(h_smooth)
    if not np.any(valid):
        return out
    hmax, hmin = float(np.nanmax(h_smooth)), float(np.nanmin(h_smooth))
    rng = hmax - hmin
    if rng <= 1e-8:
        out[valid] = 0.0
        return out
    if cls == "sit2stand":
        out[valid] = 100.0 * (h_smooth[valid] - hmin) / rng      # ascent %
    else:
        out[valid] = 100.0 * (hmax - h_smooth[valid]) / rng      # descent %
    return np.clip(out, 0.0, 100.0)


def interval_signals(sig, cls, a, b, fps=FPS):
    """Slice ``[a:b)`` of the whole-recording signals + the interval-relative quantities.

    Returns ``{"signals": {name: (n,) float64}, "anchors": {...}, "scalars": {...}}``.
    ``anchors`` are LOCAL indices into the slice; scalar frame fields are GLOBAL frames.
    """
    n = b - a
    out = {k: np.asarray(sig[k][a:b], dtype=np.float64).copy() for k in WHOLE_SIGNALS}
    out["pelvis_h_rel"] = out["pelvis_h"] - _first_finite(out["pelvis_h"])
    out["shoulder_rot"] = sig["_shoulder_head_deg"][a:b] - sig["_shoulder_head_deg"][a]
    out["hip_rot"] = sig["_hip_head_deg"][a:b] - sig["_hip_head_deg"][a]
    # Turn direction differs between subjects (about 50/50 left/right), so for turn events the
    # heading-type signals are sign-normalised: turn_direction = sign of the net shoulder
    # rotation (+1 = counter-clockwise about world-up, -1 = clockwise), and every heading signal
    # is multiplied by it so that + always means "in the direction of the turn".  Without this,
    # signed cohort means cancel to ~0.  Non-turn events are left untouched (turn_direction = 0).
    turn_direction = 0
    if cls == "turn":
        net = _last_finite(out["shoulder_rot"])
        turn_direction = 1 if (np.isfinite(net) and net >= 0) else -1
        for k in ("shoulder_rot", "hip_rot", "shoulder_headvel", "hip_headvel",
                  "shoulder_hip_torsion"):
            out[k] = out[k] * turn_direction
    h_smooth = sig["_pelvis_h_smooth"][a:b]
    out["vert_progress_pct"] = _progress_pct(h_smooth, cls)

    # ---- anchors: the common peak used by the peak-aligned plots
    if cls == "sit2stand":
        anchor = _extremum_idx(out["pelvis_v_up"], "max")
    elif cls == "stand2sit":
        anchor = _extremum_idx(out["pelvis_v_up"], "min")
    else:
        anchor = _extremum_idx(out["shoulder_headvel"], "absmax")
    anchors = {"pelvis_v_up_peak": int(anchor)}

    # ---- scalars
    pv_mode = {"sit2stand": "max", "stand2sit": "min"}.get(cls, "absmax")
    pv_i = _extremum_idx(out["pelvis_v_up"], pv_mode)
    hip_mean = 0.5 * (out["hipL"] + out["hipR"])

    rot = out["shoulder_rot"]
    hit = np.flatnonzero(np.isfinite(rot) & (np.abs(rot) >= 170.0))
    prog = out["vert_progress_pct"]
    p50 = np.flatnonzero(np.isfinite(prog) & (prog >= 50.0))

    scalars = {
        "duration_s": n / float(fps),
        "peak_pelvis_v_up": float(out["pelvis_v_up"][pv_i]),
        "peak_pelvis_v_up_frame": int(a + pv_i),
        "min_hip": _nanmin(hip_mean),
        "min_knee": _nanmin(out["kneeMean"]),
        "max_leanAP": _nanmax(out["leanAP"]),
        "max_nbLeanTotal": _nanmax(out["nbLeanTotal"]),
        "max_trunk_com_speed": _nanmax(out["trunk_com_speed"]),
        "total_shoulder_rot": _last_finite(out["shoulder_rot"]),
        "total_hip_rot": _last_finite(out["hip_rot"]),
        "turn_direction": turn_direction,
        "max_abs_shoulder_headvel": _nanmax(np.abs(out["shoulder_headvel"])),
        "time_to_170deg_s": (float(hit[0]) / float(fps)) if hit.size else None,
        "progress50_frame": int(a + p50[0]) if p50.size else None,
    }
    return {"signals": out, "anchors": anchors, "scalars": scalars}


def _nanmin(x):
    return float(np.nanmin(x)) if np.any(np.isfinite(x)) else float("nan")


def _nanmax(x):
    return float(np.nanmax(x)) if np.any(np.isfinite(x)) else float("nan")
