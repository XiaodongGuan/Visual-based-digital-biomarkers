# 3D pose data

This folder contains the 3D pose of every recording that the manuscript analyses: 52 healthy controls and
17 acute stroke patients, one side-view recording each, 69 recordings in total.

It contains pose only. It contains no videos, images, annotations, clinical scores or demographic data.

## Folders

| Folder | Participants | Files |
|---|---|---|
| `pose3d_smpl24/session1/` | Healthy controls, first recording session | 19 |
| `pose3d_smpl24/session2/` | Healthy controls, second recording session | 33 |
| `pose3d_smpl24/session3/` | Stroke patients | 17 |
| `pose3d_smpl24/camera_up_vectors.json` | Vertical direction of the camera of each recording | 1 |

Participants keep their sequential study codes (`subjectNNN` for controls, `patientNNN` for patients). These
codes are the codes that the analysis code uses.

The 4 controls that the manuscript excludes are not in this folder.

## Pose files

File name: `<code>_<camera>_patient_pose3d_mtx.npy`. The word `patient` in the file name is the role of
the tracked person (the participant, not the therapist). It occurs in the file names of controls too.

Each file is one NumPy array:

- Shape `(T, 24, 3)`: `T` frames, 24 joints, 3 coordinates.
- Data type `float32`.
- Unit: millimetres.
- Coordinate frame: the colour camera of the recording. +X is right, +Y is down, +Z is forward (away from the
  camera).
- Frame rate: 30 frames per second.
- Each file covers the whole recording, not only the TUG.

Load a file with `numpy.load(path)`.

The pose was estimated with MeTRAbs (model `metrabs_eff2l_y4`, SMPL-24 joint set, default 55° field of view,
5 test-time augmentations, no camera intrinsics). For control `session2/subject023_chd001`, the pose was
estimated again in a corrected person box, with the same model and settings: in the original box, the
person box stayed on a coat on the floor after frame 456.

### Joint order (SMPL-24)

| Index | Joint | Index | Joint | Index | Joint |
|---|---|---|---|---|---|
| 0 | pelvis | 8 | right ankle | 16 | left shoulder |
| 1 | left hip | 9 | spine 3 | 17 | right shoulder |
| 2 | right hip | 10 | left foot | 18 | left elbow |
| 3 | spine 1 | 11 | right foot | 19 | right elbow |
| 4 | left knee | 12 | neck | 20 | left wrist |
| 5 | right knee | 13 | left collar | 21 | right wrist |
| 6 | spine 2 | 14 | right collar | 22 | left hand |
| 7 | left ankle | 15 | head | 23 | right hand |

## Camera up vectors

`camera_up_vectors.json` gives, for each recording (`<session>/<code>_<camera>`), a unit vector that points
up, in the same camera coordinate frame as the pose. The manuscript uses this vector as the vertical axis.

The vector comes from the mean accelerometer reading of the camera while it stood still. The reading was
changed from the accelerometer axes into the colour-camera axes, `up = (-acc_y, +acc_z, -acc_x)`, and then
normalised to length 1.

## Use with the analysis code

`analysis_scripts/pose_kinematics/extract_transitions.py` reads the pose from
`<DATA>/metrabs_pose_data/pose_data_study_smpl24/<session>_study/`. To use these files, set `POSE_ROOT` to
this folder, or copy `session1/`, `session2/` and `session3/` to `session1_study/`, `session2_study/` and
`session3_study/`.
