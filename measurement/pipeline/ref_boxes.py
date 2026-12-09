"""Reference identity boxes of the patient, used by stage (e) `subject_id.py`.

File contract: <ref-box-dir>/<video_stem>_<role>_bbox_dat.pkl
  a pickled numpy array of shape (n_frames, 4, 2): 4 corners (TL, TR, BL, BR) as (x, y) in native
  video pixels, frame-aligned with the video. A frame where the person is absent is all-zero.
  Only `role = "patient"` is read. The boxes need not cover every frame: subject_id.py samples a
  handful of reference crops from the frames that are present.
"""
import os
import pickle

import numpy as np

REF_BOX_DIR = os.environ.get("MCT_REF_BOX_DIR", "")


def load_ref_track(video_stem, role, ref_box_dir=None):
    """-> {frame:int -> [x1,y1,x2,y2]} for present (non-all-zero) frames."""
    d = ref_box_dir or REF_BOX_DIR
    if not d:
        raise RuntimeError("no reference-box dir: pass --ref-box-dir or set MCT_REF_BOX_DIR")
    p = os.path.join(d, f"{video_stem}_{role}_bbox_dat.pkl")
    with open(p, "rb") as fh:
        a = np.asarray(pickle.load(fh))                   # (F,4,2)
    out = {}
    for f in range(a.shape[0]):
        c = a[f]
        if (c == 0).all():                                # absent sentinel
            continue
        x1, y1 = int(c[:, 0].min()), int(c[:, 1].min())
        x2, y2 = int(c[:, 0].max()), int(c[:, 1].max())
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        out[f] = [x1, y1, x2, y2]
    return out


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.0
