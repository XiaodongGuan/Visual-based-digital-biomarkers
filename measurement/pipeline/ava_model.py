"""SlowFast AVA-80 model helpers used by stage (f) `route1_slowfast.py`.

  build_ava_model(device) -> (model, clip_len, frame_interval, img_norm)
  load_label_map(path)    -> {class_id: name}
  traj_box_at(...)        -> a trajectory's box at frame f (observed or linearly interpolated)
"""
import os
# Pin BLAS/OMP threads BEFORE importing numpy/torch (many tiny numpy ops; multi-threaded BLAS
# only adds overhead).
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import bisect

import mmengine
import numpy as np
import torch
from mmengine.runner import load_checkpoint

from mmaction.registry import MODELS
from mmaction.utils import get_str_type

import config as C

torch.set_num_threads(1)


def traj_box_at(frames_dict, sorted_fids, f):
    """Box for a trajectory at frame f: observed, or linear-interp within span, else None."""
    if f in frames_dict:
        return frames_dict[f]
    if f < sorted_fids[0] or f > sorted_fids[-1]:
        return None
    j = bisect.bisect_left(sorted_fids, f)
    f0, f1 = sorted_fids[j - 1], sorted_fids[j]
    b0, b1 = frames_dict[f0], frames_dict[f1]
    a = (f - f0) / (f1 - f0)
    return [b0[k] + a * (b1[k] - b0[k]) for k in range(4)]


def build_ava_model(device):
    cfg = mmengine.Config.fromfile(C.AVA_CONFIG)
    try:
        cfg["model"]["test_cfg"]["rcnn"] = dict(action_thr=0)
    except KeyError:
        pass
    cfg.model.backbone.pretrained = None
    model = MODELS.build(cfg.model)
    load_checkpoint(model, C.AVA_CHECKPOINT, map_location="cpu")
    model.to(device).eval()
    sampler = [x for x in cfg.val_pipeline
               if get_str_type(x["type"]) == "SampleAVAFrames"][0]
    img_norm = dict(mean=np.array(cfg.model.data_preprocessor.mean),
                    std=np.array(cfg.model.data_preprocessor.std), to_rgb=False)
    return model, sampler["clip_len"], sampler["frame_interval"], img_norm


def load_label_map(path):
    lines = [x.strip().split(": ") for x in open(path).readlines()]
    return {int(x[0]): x[1] for x in lines}
