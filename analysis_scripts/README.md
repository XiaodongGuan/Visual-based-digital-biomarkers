# analysis_scripts

Analysis code of the visual-based digital biomarker study of the Timed Up and Go (TUG) test in stroke patients and
controls. The code reads 3D pose (MeTRAbs), manual phase annotations and clinical scores. It computes kinematic
biomarkers of the TUG phases, compares patients with controls, and makes the tables and figures of the manuscript.

This folder contains code only. It contains no data, no videos, no participant information and no results.

## Contents

| Folder | Content |
|---|---|
| `pose_kinematics/` | Extraction of the per-event kinematic signals and biomarkers from the 3D pose (`extract_transitions.py`, `events.py`, `alignment.py`, `biomarkers.py`), checks (`validate_json.py`, `gt_window_offset_check.py`), plots and schematics. Run order: `run_all.sh`. |
| `tug_pipeline/` | Scoring of the automatic phase detection inside the TUG window (`score_tug_only.py`, `tug_dcb_filter.py`, `collect_tug*.py`, `turn_rot.py`, `turn_extent.py`), the shared settings (`tug_common.py`), and the generation of the manuscript tables and figures (`make_tables.py`, `make_figures.py`, `build_*.py`). |
| `tug_pipeline/checks/` | Supplementary analyses: unsupervised separation and TabPFN classification of the biomarkers, age-conditioned t-SNE (ct-SNE), biomarker–TUG and clinical-score correlations, gait checks, IMU vertical checks. |
| `tug_pipeline/gtbox/` | Helper scripts for the run with the precomputed participant box. |
| `notebook/` | The original Tinetti-kinematics notebook (outputs removed), a runner for it, and the script that makes the standard skeleton. |

## What was removed

- All data, outputs and notebook outputs.
- Absolute paths, machine names and user names. Paths are placeholders such as `/path/to/project`; set them in
  `tug_common.py` and at the top of `pose_kinematics/extract_transitions.py` before a run.
- Data file names and recording dates. Annotation sheets are `annotations_controls.csv` and
  `annotations_patients.csv`; the clinical sheets are `patient_info.csv` and `age_sheet.csv`; the recording sessions
  are `session1`, `session2` and `session3`.
- Clinical facts and measured values of individual participants in comments. Participants keep only their
  sequential study codes (`subjectNNN`, `patientNNN`), which the code uses to find files.
- `make_tables.PX_AGE_CHANGED` is empty: it held clinical values.

## Requirements

Python 3.10 or later with numpy, scipy, pandas, matplotlib, scikit-learn, torch, tabpfn, threadpoolctl, nbformat and
nbclient. The tracking, identification and action-recognition stage (`cv_pipeline`: modules `action_gt` and
`score_actions`) is a separate code base and is not in this folder.
