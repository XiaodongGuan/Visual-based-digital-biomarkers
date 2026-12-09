"""Regenerate the CPD reference template used by cell 8.

The original stdFemale_anatomicalPosition_smpl24_originKP0_3d.npy was not in the
project, so it is rebuilt here from SMPL_Family/SMPL_python_v.1.1.0 (female,
zero betas).  SMPL's rest pose is a T-pose; anatomical position adducts the arms
to the sides, so the shoulder joints are rotated in the frontal plane, leaving
ABDUCT degrees of clearance from the trunk.

Output convention matches the raw metrabs pose data (and the template plotted in
the notebook's stored cell-21 figure):
    X lateral, Y vertical pointing DOWN, Z depth; millimetres; origin at KP0 (pelvis).
"""
import numpy as np, torch, smplx, os

MODEL_PATH = '/path/to/project/XG_hotasTUG/SMPL_Family/SMPL_python_v.1.1.0'
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   'stdFemale_anatomicalPosition_smpl24_originKP0_3d.npy')
ABDUCT = 12.0   # degrees of arm abduction; matched to the stored cell-21 figure

model = smplx.create(model_path=MODEL_PATH, model_type='smpl', gender='female',
                     use_pca=False, num_betas=10, batch_size=1)
betas, orient = torch.zeros(1, 10), torch.zeros(1, 1, 3)

rest = model(betas=betas, global_orient=orient, body_pose=torch.zeros(1, 23, 3),
             return_verts=False).joints[0, :24].detach().numpy()

def frontal_angle(a, b):
    v = rest[b] - rest[a]
    return np.degrees(np.arctan2(v[1], v[0]))

wrap = lambda a: (a + 180.0) % 360.0 - 180.0
body_pose = torch.zeros(1, 23, 3)
body_pose[0, 15, 2] = np.radians(wrap(-(90.0 - ABDUCT) - frontal_angle(16, 18)))   # L_shoulder
body_pose[0, 16, 2] = np.radians(wrap((180.0 + 90.0 - ABDUCT) - frontal_angle(17, 19)))  # R_shoulder

J = model(betas=betas, global_orient=orient, body_pose=body_pose,
          return_verts=False).joints[0, :24].detach().numpy()

J = (J - J[0]) * np.array([1.0, -1.0, 1.0]) * 1000.0   # pelvis origin, Y down, metres -> mm
np.save(OUT, J)
print('wrote', OUT)
print('X %.0f..%.0f  Y %.0f..%.0f  Z %.0f..%.0f mm' %
      (J[:,0].min(), J[:,0].max(), J[:,1].min(), J[:,1].max(), J[:,2].min(), J[:,2].max()))
print('pelvis', J[0].round(0), 'head', J[15].round(0), 'L hand', J[22].round(0), 'L foot', J[10].round(0))
