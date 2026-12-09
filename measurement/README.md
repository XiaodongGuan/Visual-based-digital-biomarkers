# measurement — video to temporal segmentation

This folder holds the code that turns one clinical-assessment video into a temporal
segmentation of the patient's activity: **walk / stand / sit**, the transitions
**sit2stand / stand2sit**, and **turn**.

It covers detection, tracking, patient identification, action recognition and post-processing.
It holds **no data**: no videos, annotations, results, patient information or model weights.

## Pipeline

```
video.mp4
  │ (a) track       sam_track_v4.py     SAM 3.1, concept prompt "person" → per-person masklets/boxes
  │ (b) reid        extract_reid.py     CLIP-ReID embedding of each tracklet crop
  │ (c) stitch      stitch_gta.py       GTA-link appearance stitching + DBSCAN split → person trajectories
  │ (e) subject     subject_id.py       which trajectory is the patient (few-shot match to reference boxes)
  │ (f) route1      route1_slowfast.py  SlowFast AVA-80 on the patient box → walk / stand / sit windows
  │     pose        pose_hrnet.py       HRNet-W32 COCO-17 keypoints inside the patient box
  │     trans_rule  trans_rule.py       sit2stand / stand2sit at route1's sit↔stand boundaries (rule)
  │     trans_ava   trans_ava.py        sit2stand from AVA "get up" scores (no new inference)
  │     trans_ntu   trans_ntu.py        sit2stand / stand2sit via PoseC3D NTU-60 on the keypoints
  │     turn_geom   turn_geom.py        turn from box-centroid heading (+ shoulder orientation if pose exists)
  ▼     segments    export_segments.py  all of the above → one segment table (JSON + CSV)
```

There is no stage (d). It was an optional step that merged identities with a remote VLM, and it is
not part of this package.

| file | role |
|---|---|
| `run_measurement.sh` | runs every stage on one video, in order; resumable |
| `pipeline/config.py` | model paths, device and output root (all set by environment variables) |
| `pipeline/common.py` | video probing, label mapping, GPU timer |
| `pipeline/ref_boxes.py` | loads the patient reference boxes for stage (e) |
| `pipeline/ava_model.py` | SlowFast AVA model builder for stage (f) |
| `pipeline/third_party/gta_link/` | `Tracklet.py`, `refine_tracklets.py` from [gta-link](https://github.com/sjc042/gta-link) (MIT) |
| `envs/*.yml` | the three conda environments (pinned) |

## Inputs

1. **Video**: one `.mp4`. Its file stem is the video id in every output file name.
2. **Patient reference boxes**: `<REF_BOX_DIR>/<stem>_patient_bbox_dat.pkl`. This is a pickled
   numpy array of shape `(n_frames, 4, 2)` that holds the 4 box corners (x, y) in video pixels.
   Use all zeros on frames where the patient is absent. Stage (e) samples only a few of these
   boxes (5 by default) as reference crops, so you do not need a box on every frame.

## Setup

Three conda environments are needed because their torch and python versions conflict:

| env | stages | key packages |
|---|---|---|
| `sam3` | (a) | python 3.12, torch 2.7.1+cu126, `sam3` (editable) |
| `silvertraj` | (b) (c) (e) turn_geom | python 3.10, torch 2.2.2+cu121, boxmot 11.0.9 |
| `openmmlab` | (f) pose trans_ntu | python 3.8, torch 2.4.1, mmcv 2.2.0, mmdet 3.2.0, mmaction2 1.2.0, mmpose 1.2.0 |

```bash
conda env create -f envs/sam3.yml
conda env create -f envs/silvertraj.yml
conda env create -f envs/openmmlab.yml

# SAM 3.1 (facebookresearch/sam3). The weights repo facebook/sam3.1 on HuggingFace is gated:
# accept the licence, then `huggingface-cli login` once.
git clone https://github.com/facebookresearch/sam3 third_party/sam3
conda run -n sam3 pip install -e third_party/sam3

# mmaction2 v1.2.0 + mmpose (top-down HRNet)
git clone -b v1.2.0 https://github.com/open-mmlab/mmaction2 third_party/mmaction2
conda run -n openmmlab pip install -e third_party/mmaction2
conda run -n openmmlab mim install mmpose==1.2.0
```

Download these weights from the public model zoos:

| weight | put it at | used by |
|---|---|---|
| `slowfast_r50-k400-pre-temporal-max-focal-alpha3-gamma1_8xb6-8x8x1-cosine-10e_ava22-rgb_20220906-dd59e26f.pth` | `third_party/mmaction2/checkpoints/` | (f), trans_ava |
| `slowonly_r50_8xb16-u48-240e_ntu60-xsub-keypoint_20220815-38db104b.pth` | `third_party/mmaction2/checkpoints/` | trans_ntu |
| `hrnet_w32_coco_256x192-c78dce93_20200708.pth` | `third_party/mmaction2/checkpoints/` | pose |
| `clip_market1501.pt` (boxmot CLIP-ReID) | `weights/` | (b) (e) |

You can move any of these with environment variables: `MCT_MMACTION2_ROOT`, `MCT_CKPT_DIR`,
`MCT_CLIPREID_WEIGHT` and `MCT_DEVICE` (see `pipeline/config.py`).

## Run

```bash
VIDEO=/path/to/clip.mp4 REF_BOX_DIR=/path/to/ref_boxes OUT=/path/to/out \
    ./run_measurement.sh            # all stages
./run_measurement.sh route1 pose    # or only some stages (same env variables)
```

The script skips any stage whose output already exists. Delete that output to run the stage again.
If SAM runs out of GPU memory, stage (a) retries automatically with a smaller window
(1000 → 500 → 250 frames).

## Output

`$OUT/segments/<stem>.csv` (and `.json`) has one row per segment:

| source | label | start_f | end_f | start_s | end_s |
|---|---|---|---|---|---|
| route1 | walk / stand / sit | … | … | … | … |
| trans_rule, trans_ntu | sit2stand / stand2sit | | | | |
| trans_ava | sit2stand | | | | |
| turn_geom | turn | | | | |

Frames are 0-based, and `end_f` is inclusive. The per-stage JSON files under `$OUT/<stage>/`
hold the full detail: per-window scores, parameters and diagnostics.

How to read the sources:

- Frames that no segment covers are **unpredicted**. They are not a negative prediction.
- The three transition sources are separate predictors. Compare them; do not merge them.
  `trans_rule` is a rule placed on route1's boundaries, not an independent model.
- `trans_ntu` segments are merged sliding windows. Their boundaries are wider than the true
  transition.
- Pose is top-down: it trusts the patient box. If the box also contains another person, the
  keypoints can land on the wrong body, and nothing reports it.

## Fixed parameters

All thresholds were fixed before scoring and are not tuned per video:

- SAM: prompt `"person"`, 720 p frames, grounding batch 2.
- GTA-link: merge distance 0.4, DBSCAN eps 0.45, min_samples 5, min_len 50.
- Subject ID: K = 8 samples, 5 references, 72 px crop floor, disjoint reference gap 150 frames.
- SlowFast: 32 × 2 frame clip, stride 16, action threshold 0.4, majority vote.
- `trans_rule` windows: 2.42 s (sit2stand) and 3.32 s (stand2sit), centred on the boundary.
- `trans_ntu`: 72-frame window, stride 16, threshold 0.4.
- `turn_geom`: heading change > 90°, moving floor 0.0011 box-heights per frame.

The docstring at the top of each script explains its parameters.
