# Visual-based digital biomarkers

Code for the measurement of the Timed Up and Go (TUG) test from video, in stroke patients and healthy controls.
The code finds the TUG phases in a clinical-assessment video and computes kinematic biomarkers for each phase.

This repository contains the code and the 3D pose data of the study. It contains no videos, annotations,
clinical data, results or model weights.

## Folders

| Folder | What it does | Details |
|---|---|---|
| [`measurement/`](measurement/) | Video to temporal segmentation. Detects and tracks the people in one video, identifies the patient, and labels each frame as walk, stand or sit. It also finds the transitions (sit-to-stand, stand-to-sit) and the turns. Output: one segment table (JSON and CSV) for each video. | [`measurement/README.md`](measurement/README.md) |
| [`analysis_scripts/`](analysis_scripts/) | Biomarkers and statistics. Computes the kinematic signals and biomarkers of each TUG phase from 3D pose, scores the automatic segmentation against the manual annotation, compares patients with controls, and makes the tables and figures of the manuscript. | [`analysis_scripts/README.md`](analysis_scripts/README.md) |
| [`data/`](data/) | 3D pose (MeTRAbs, SMPL-24) of the 69 recordings that the manuscript analyses (52 controls, 17 patients), and the vertical direction of each camera. | [`data/README.md`](data/README.md) |

## How the two folders connect

```
video ──► measurement/ ──► segments (walk / stand / sit, transitions, turns)
                                      │
3D pose (MeTRAbs) ────────────────────┤
manual phase annotation ──────────────┤
clinical scores (Tinetti, NIHSS, …) ──┤
                                      ▼
                              analysis_scripts/ ──► biomarkers, scores, tables, figures
```

- `measurement/` runs on one video at a time and needs a GPU. It uses three conda environments
  (`measurement/envs/`).
- `analysis_scripts/` reads the outputs of the whole cohort.
- The 3D pose estimation (MeTRAbs) is a separate step and is not in this repository.

## Before you run the code

- **`measurement/`**: set the inputs and outputs with environment variables (`VIDEO`, `REF_BOX_DIR`, `OUT`;
  model paths with `MCT_*`). Install the third-party code and weights as described in
  `measurement/README.md`.
- **`analysis_scripts/`**: the paths are placeholders such as `/path/to/project`. Set them in
  `tug_pipeline/tug_common.py` and at the top of `pose_kinematics/extract_transitions.py`. The data file
  names and session names are neutral names; give your own files these names, or change the names in the
  code.
- The scoring scripts in `analysis_scripts/tug_pipeline/` import two modules of the original tracking code
  base (`action_gt` and `score_actions`), which are not in this repository.

## Data and privacy

The videos, annotations and clinical data are not shared. The 3D pose data in [`data/`](data/) contain no
images, clinical scores or demographic data. Before publication, all data, local paths, data file names,
recording dates and participant details were removed from the code. Participants keep only their
sequential study codes (`subjectNNN`, `patientNNN`), which the code uses to find files.

## License

MIT (see [`LICENSE`](LICENSE)). `measurement/pipeline/third_party/gta_link/` comes from
[gta-link](https://github.com/sjc042/gta-link) and keeps its own MIT license.
