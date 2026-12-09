"""Execute the Tinetti/pycpd notebook headlessly and export its figures.

Cells that depend on assets missing from this project are skipped by index and
replaced with a short marker in the executed copy, so the run gets as far as the
available data allows instead of aborting at the first missing file.

usage:  python run_notebook.py [--with-grid]
"""
import json, sys, os, base64, copy, time

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, 'tinetti_pycpd.ipynb')
DST = os.path.join(ROOT, 'tinetti_pycpd.ipynb')
FIGDIR = os.path.join(ROOT, 'figures')

# --- cells that cannot run here -------------------------------------------
BLOCKED = {
    71: 'needs allKP_clip_mtx_..._sideCART_cliffData.pkl (produced by the sideCART notebook, not in this project)',
    72: 'needs allKP_clip_mtx_cliff from cell 71',
    74: 'needs allKP_clip_mtx_cliff from cell 71',
    75: 'part of the blocked SMPL/CLIFF section; also switches to the widget backend',
    77: 'part of the blocked SMPL/CLIFF section (smplx import comes from cell 75)',
    79: 'needs allKP_clip_mtx_cliff from cell 71',
}
GRID = {
    83: 'the 84-run theta/perplexity/alpha sweep (hours) - run with --with-grid',
    88: 'plots rev_ctsne_results_mtx from the cell 83 sweep',
    89: 'plots rev_ctsne_results_mtx from the cell 83 sweep',
    91: 'plots rev_ctsne_results_mtx from the cell 83 sweep',
}
if '--with-grid' not in sys.argv:
    BLOCKED.update(GRID)

import nbformat
from nbclient import NotebookClient
run_nb = nbformat.read(SRC, as_version=4)      # normalises 'source' to plain strings

for idx, reason in BLOCKED.items():
    c = run_nb.cells[idx]
    assert c.cell_type == 'code', idx
    c.source = (f'# [skipped by run_notebook.py] {reason}\n'
                f'print("cell {idx} skipped: {reason}")\n')
    c.outputs = []

# the widget backend has no renderer in a headless run
for c in run_nb.cells:
    if c.cell_type == 'code':
        c.source = c.source.replace('%matplotlib widget', '%matplotlib inline')

print(f'executing {len(run_nb.cells)} cells; skipping {sorted(BLOCKED)}', flush=True)
t0 = time.time()
client = NotebookClient(run_nb, timeout=7200, kernel_name='hotasTUG',
                        allow_errors=True, resources={'metadata': {'path': ROOT}})
client.execute()
print(f'execution finished in {(time.time()-t0)/60:.1f} min', flush=True)

nbformat.write(run_nb, DST)
print('wrote', DST)

# --- report failures and export figures -----------------------------------
fails = []
os.makedirs(FIGDIR, exist_ok=True)
nfig = 0
for i, c in enumerate(run_nb.cells):
    if c.get('cell_type') != 'code':
        continue
    for o in c.get('outputs', []):
        if o.get('output_type') == 'error':
            fails.append((i, o.get('ename'), (o.get('evalue') or '')[:160]))
        img = (o.get('data') or {}).get('image/png')
        if img:
            nfig += 1
            p = os.path.join(FIGDIR, f'cell{i:03d}_{nfig:02d}.png')
            open(p, 'wb').write(base64.b64decode(img if isinstance(img, str) else ''.join(img)))

print(f'\nexported {nfig} figures to {FIGDIR}')
if fails:
    print(f'\n{len(fails)} cell(s) raised:')
    for i, en, ev in fails:
        print(f'  cell {i:3d}  {en}: {ev}')
else:
    print('\nno cell raised an error')
