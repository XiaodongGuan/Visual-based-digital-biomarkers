"""Shared helpers for both CV inference pipelines: video probing, hashing,
label mapping (native -> our {walk,stand,sit} set), VRAM/timing, JSON emit.

The JSON schema is intentionally identical across Path A (AVA) and Path B (NTU)
so results are directly comparable and downstream tooling is model-agnostic.
"""
import hashlib
import json
import os
import time

import cv2


# ---------------------------------------------------------------------------
# Label mapping: native label -> our target set {walk, stand, sit}.
# `turn` is NOT a native class in AVA-80 or NTU-60
# so it is never produced here -> left null by design.
# ---------------------------------------------------------------------------
TARGET_LABELS = ["walk", "stand", "sit"]

# AVA-80: exact (case-insensitive) native-name match.
AVA_MAP = {
    "walk": "walk",
    "stand": "stand",
    "sit": "sit",
}


def map_ava_label(native_name):
    return AVA_MAP.get(native_name.strip().lower())


def map_ntu_label(native_name):
    """NTU-60 has no generic locomotion classes; map by substring.
    Order matters: check walk, then stand, then sit so that
    'standing up (from sitting position)' -> stand and 'sitting down' -> sit.
    Catches: walking towards/apart -> walk; standing up -> stand; sitting down -> sit.
    """
    n = native_name.strip().lower()
    if "walk" in n:
        return "walk"
    if "stand" in n:
        return "stand"
    if "sit" in n:
        return "sit"
    return None


# ---------------------------------------------------------------------------
# Video probing + hashing
# ---------------------------------------------------------------------------
def probe_video(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return {
        "fps": round(fps, 6),
        "num_frames": num_frames,
        "duration_sec": round(num_frames / fps, 4) if fps else None,
        "width": width,
        "height": height,
    }


def md5_file(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def video_id_from_path(path):
    """The key every stage uses for a video: its file stem (e.g. /data/clip01.mp4 -> clip01).
    Give videos unique stems within one output directory."""
    return os.path.splitext(os.path.basename(path))[0]


# ---------------------------------------------------------------------------
# GPU peak-VRAM + wall-clock measurement
# ---------------------------------------------------------------------------
class GpuTimer:
    """Context manager: resets CUDA peak-memory stats on enter, records
    wall-clock + peak allocated/reserved MiB on exit."""

    def __init__(self, device="cuda:0"):
        self.device = device
        self.wall_sec = None
        self.vram_peak_alloc_mb = None
        self.vram_peak_reserved_mb = None

    def __enter__(self):
        import torch

        self._torch = torch
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        torch = self._torch
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
            self.vram_peak_alloc_mb = round(
                torch.cuda.max_memory_allocated(self.device) / 1024 / 1024, 1
            )
            self.vram_peak_reserved_mb = round(
                torch.cuda.max_memory_reserved(self.device) / 1024 / 1024, 1
            )
        self.wall_sec = round(time.perf_counter() - self._t0, 3)
        return False


def write_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
    return path
