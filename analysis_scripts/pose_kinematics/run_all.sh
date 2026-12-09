#!/usr/bin/env bash
# Full transition_align_work v2 pipeline: extract -> validate JSON -> plots.
# Usage: bash run_all.sh            (from any directory)
set -euo pipefail
cd "$(dirname "$0")"
PY=python

echo "== 1/4 extract signals, events, pkl + master JSON"
$PY extract_transitions.py

echo "== 2/4 validate transitions_biomarkers.json"
$PY validate_json.py

echo "== 3/4 GT window sanity (pelvis-velocity extremum vs GT window)"
$PY gt_window_offset_check.py

echo "== 4/4 plots (all alignment modes, all families, all sources)"
$PY -u plot_transitions.py "$@"
echo "done"
