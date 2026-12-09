#!/usr/bin/env bash
# Gold-box ceiling of the SlowFast walking stage on window T (2026-09-21), Linux box only.
#   bash gtbox_oracle_T.sh build    derived manifest, substrate + subject-ID docs from the gold boxes, checks
#   bash gtbox_oracle_T.sh route1   SlowFast on the 52 side-view roster videos with the gold boxes (GPU, ~1 h, background)
#   bash gtbox_oracle_T.sh score    score the oracle predictions on window T and collect tables/gtbox_oracle_T.json
# Everything is written under packed_clean_localdata/tug_only_scores/gtbox/; corpus_local and packed_clean are read only.
set -euo pipefail
P=$HOME/data_root/projects
CV=$P/packed_clean/project/cv_pipeline
GB=$P/packed_clean_localdata/tug_only_scores/gtbox
MT=$P/XG_hotasTUG/manuscript_tex
PY=$HOME/miniconda3/envs/silvertraj/bin/python
BASEPY=$HOME/miniconda3/envs/silvertraj/bin/python   # gtbox_ceiling.py needs numpy; the base env has none
export MCT_RESULTS_DIR=$GB/results
export MCT_MMACTION2_ROOT=$P/packed_clean/mmaction2
export MCT_DATA_ROOT=$P/mct_autoanno/packed/data
export MCT_GT_CSV=$P/packed_clean/data/annotations_controls.csv   # = tug_common.GT_CSV_HEALTHY (v0 until 2026-12-02)
# the openmmlab env's mmaction develop-install points at a mount that no longer exists (easy-install.pth);
# the bundle carries its own copy, so put it first on the path for the route1 subprocess
export PYTHONPATH=$P/packed_clean/mmaction2${PYTHONPATH:+:$PYTHONPATH}
case "${1:-build}" in
  build)
    mkdir -p "$GB/results/corpus"
    $PY "$MT/scripts/linux/gtbox_manifest.py"
    ln -sfn "$P/packed_clean_localdata/corpus_local/results/corpus/subject_id" "$GB/results/corpus/subject_id"
    ln -sfn "$P/packed_clean_localdata/corpus_local/results/corpus/silver_pre_vlm" "$GB/results/corpus/silver_pre_vlm"
    cd "$CV"
    $BASEPY gtbox_ceiling.py --check-paths
    $BASEPY gtbox_ceiling.py --verify
    $BASEPY gtbox_ceiling.py
    ls "$GB/results/corpus/gtbox/silver" | wc -l ;;
  route1)
    cd "$CV"
    nohup $BASEPY gtbox_ceiling.py --route1 > "$GB/route1.log" 2>&1 &
    echo "route1 started in the background, pid $!, log $GB/route1.log" ;;
  score)
    cd "$CV"
    $PY "$MT/scripts/score_tug_only.py" --one healthy T v1 "$GB/results/corpus/gtbox/route1_preds/majority" \
        --manifest "$GB/results/corpus/manifest.json" --out "$GB/scores/healthy/T/action_scores_v1_route1" \
        --classes walk stand sit
    $PY "$MT/scripts/linux/gtbox_collect.py" ;;
  *) echo "usage: $0 build|route1|score"; exit 2 ;;
esac
