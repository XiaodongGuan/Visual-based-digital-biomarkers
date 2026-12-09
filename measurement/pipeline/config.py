"""Paths and device for the measurement pipeline.

Every path is set by an environment variable (see ../README.md). Defaults are relative to this
package so a plain checkout works once the third-party trees and weights are placed as described.
"""
import os

PIPELINE_DIR = os.path.dirname(os.path.abspath(__file__))
PACKAGE_DIR = os.path.dirname(PIPELINE_DIR)


def _env(var, default):
    return os.environ.get(var, default)


# --- OpenMMLab mmaction2 source tree (v1.2.0, installed editable into the `openmmlab` env) ---
MMACTION2_ROOT = _env("MCT_MMACTION2_ROOT", os.path.join(PACKAGE_DIR, "third_party", "mmaction2"))
CKPT_DIR = _env("MCT_CKPT_DIR", os.path.join(MMACTION2_ROOT, "checkpoints"))

# --- Stage (f): AVA-80 SlowFast, given-box RoIAlign ---
AVA_CONFIG = os.path.join(
    MMACTION2_ROOT,
    "configs/detection/slowfast/"
    "slowfast_r50-k400-pre-temporal-max-focal-alpha3-gamma1_8xb6-8x8x1-cosine-10e_ava22-rgb.py",
)
AVA_CHECKPOINT = os.path.join(
    CKPT_DIR,
    "slowfast_r50-k400-pre-temporal-max-focal-alpha3-gamma1_8xb6-8x8x1-cosine-10e_ava22-rgb_20220906-dd59e26f.pth",
)
AVA_LABEL_MAP = os.path.join(MMACTION2_ROOT, "tools/data/ava/label_map.txt")

# --- Stages (b)/(e): CLIP-ReID person re-identification weight (boxmot) ---
CLIPREID_WEIGHT = _env("MCT_CLIPREID_WEIGHT", os.path.join(PACKAGE_DIR, "weights", "clip_market1501.pt"))

# --- Outputs ---
RESULTS_DIR = _env("MCT_RESULTS_DIR", os.path.join(PACKAGE_DIR, "results"))

DEVICE = _env("MCT_DEVICE", "cuda:0")
