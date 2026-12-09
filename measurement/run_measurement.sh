#!/usr/bin/env bash
# =============================================================================
# run_measurement.sh -- one video in, temporal segmentation out.
#
#   VIDEO=/path/to/clip.mp4 REF_BOX_DIR=/path/to/ref_boxes OUT=/path/to/out \
#       ./run_measurement.sh [all | <stage> ...]
#
# Stages, in order (each is skipped if its output already exists; delete it to re-run):
#   track       (a) SAM 3.1 "person" detection + tracking      env sam3        GPU
#   reid        (b) CLIP-ReID embedding of every tracklet       env silvertraj  GPU
#   stitch      (c) GTA-link appearance stitching + DBSCAN split env silvertraj
#   subject     (e) patient identification vs reference boxes   env silvertraj  GPU
#   route1      (f) SlowFast AVA walk / stand / sit             env openmmlab   GPU
#   pose            HRNet COCO-17 keypoints on the patient box  env openmmlab   GPU
#   trans_rule      sit2stand / stand2sit from (f) boundaries   python (stdlib)
#   trans_ava       sit2stand from AVA "get up"                 python (stdlib)
#   trans_ntu       sit2stand / stand2sit via PoseC3D NTU-60    env openmmlab   GPU
#   turn_geom       turn from box geometry (+ pose)             env silvertraj
#   segments        merge everything into one segment table     python (stdlib)
#
# Inputs:
#   VIDEO        the .mp4. Its stem is the video id used for every output file.
#   REF_BOX_DIR  directory with <stem>_patient_bbox_dat.pkl  (see pipeline/ref_boxes.py)
#   OUT          output root (created)
# Optional:
#   CONDA        conda executable (default: `conda` on PATH)
#   PY           plain python >= 3.8 for the stdlib stages (default: python3)
#   MCT_MMACTION2_ROOT, MCT_CLIPREID_WEIGHT, MCT_DEVICE   see pipeline/config.py
# =============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIPE="$HERE/pipeline"

VIDEO="${VIDEO:?set VIDEO to the .mp4}"
REF_BOX_DIR="${REF_BOX_DIR:?set REF_BOX_DIR to the dir with <stem>_patient_bbox_dat.pkl}"
OUT="${OUT:?set OUT to the output root}"
CONDA="${CONDA:-conda}"
PY="${PY:-python3}"

VIDEO="$(realpath -s "$VIDEO")"   # -s: keep a symlink's own name (the stem is the video id)
REF_BOX_DIR="$(realpath "$REF_BOX_DIR")"
mkdir -p "$OUT"; OUT="$(realpath "$OUT")"
VID="$(basename "${VIDEO%.*}")"

export MCT_RESULTS_DIR="$OUT"
export MCT_REF_BOX_DIR="$REF_BOX_DIR"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

TRACK="$OUT/sam_track"; REID="$OUT/reid"; SILVER="$OUT/silver"; SUBJ="$OUT/subject_id"
RAW="$OUT/route1_slowfast"; PRED="$OUT/route1_preds"; POSE="$OUT/pose_hrnet"

say()  { printf '\n\033[1m== %s: %s\033[0m\n' "$VID" "$*"; }
have() { [[ -s "$1" ]]; }
crun() { local env="$1"; shift; (cd "$PIPE" && "$CONDA" run --no-capture-output -n "$env" python "$@"); }
prun() { (cd "$PIPE" && "$PY" "$@"); }

# Fixed parameters (not tuned per video).
SAM_ARGS=(--downscale-h 720 --grounding-batch 2)
WINDOW_LADDER=(1000 500 250)      # SAM frames per session; falls back only on CUDA OOM
GTA_ARGS=(--base-tracker "SAM 3.1 concept(person)" --extractor-tag clip_market1501
          --eps 0.45 --min-samples 5 --min-len 50)

stage_track() {
  have "$TRACK/$VID.tracks.npz" && return 0
  say "track (SAM 3.1)"
  local win log
  log="$(mktemp)"
  for win in "${WINDOW_LADDER[@]}"; do
    if crun sam3 sam_track_v4.py --video "$VIDEO" --vid "$VID" --out-dir "$TRACK" \
         --frames-cache "$TRACK/_frames" --window "$win" "${SAM_ARGS[@]}" 2>&1 | tee "$log"; then
      rm -f "$log"; return 0          # pipefail: true only if the python step succeeded
    fi
    grep -qiE "out of memory|OutOfMemoryError" "$log" || { rm -f "$log"; return 1; }
    echo "  CUDA OOM at window=$win -> retrying with a smaller window"
  done
  rm -f "$log"; return 1
}

stage_reid() {
  have "$REID/$VID.pkl" && return 0
  say "reid (CLIP-ReID)"
  crun silvertraj extract_reid.py --video "$VIDEO" --track-dir "$TRACK" --out-dir "$REID" \
       --model clipreid
}

stage_stitch() {
  have "$SILVER/$VID.json" && return 0
  say "stitch (GTA-link)"
  crun silvertraj stitch_gta.py --video "$VIDEO" --track-dir "$TRACK" --reid-dir "$REID" \
       --out-dir "$SILVER" "${GTA_ARGS[@]}"
}

stage_subject() {
  have "$SUBJ/disjoint/$VID.json" && return 0
  say "subject (patient identification)"
  crun silvertraj subject_id.py --video "$VIDEO" --ref-mode disjoint --silver-dir "$SILVER" \
       --out-dir "$SUBJ" --ref-box-dir "$REF_BOX_DIR" --no-summary
}

stage_route1() {
  have "$PRED/majority/$VID.json" && return 0
  say "route1 (SlowFast AVA walk/stand/sit)"
  crun openmmlab route1_slowfast.py --video "$VIDEO" --silver-dir "$SILVER" \
       --subject-id-dir "$SUBJ/disjoint" --raw-dir "$RAW" --pred-dir "$PRED" \
       --name-by video_id --save-all-scores
}

stage_pose() {
  have "$POSE/$VID.json" && return 0
  say "pose (HRNet)"
  crun openmmlab pose_hrnet.py --video "$VIDEO" --silver-dir "$SILVER" \
       --subject-id-dir "$SUBJ/disjoint" --out-dir "$POSE" --name-by video_id
}

stage_trans_rule() {
  have "$OUT/trans_rule/$VID.json" && return 0
  say "trans_rule"
  prun trans_rule.py --video "$VIDEO" --pred-dir "$PRED/majority" \
       --out-dir "$OUT/trans_rule" --name-by video_id
}

stage_trans_ava() {
  have "$OUT/trans_ava/$VID.json" && return 0
  say "trans_ava"
  prun trans_ava.py --video "$VIDEO" --raw-dir "$RAW" --out-dir "$OUT/trans_ava" --name-by video_id
}

stage_trans_ntu() {
  have "$OUT/trans_ntu/$VID.json" && return 0
  say "trans_ntu (PoseC3D)"
  crun openmmlab trans_ntu.py --video "$VIDEO" --pose-dir "$POSE" \
       --out-dir "$OUT/trans_ntu" --name-by video_id
}

stage_turn_geom() {
  have "$OUT/turn_geom/$VID.json" && return 0
  say "turn_geom"
  local extra=()
  have "$POSE/$VID.json" && extra=(--pose-dir "$POSE")
  crun silvertraj turn_geom.py --video "$VIDEO" --silver-dir "$SILVER" \
       --subject-id-dir "$SUBJ/disjoint" --out-dir "$OUT/turn_geom" --name-by video_id "${extra[@]}"
}

stage_segments() {
  say "segments"
  prun export_segments.py --vid "$VID" --out "$OUT"
}

ALL=(track reid stitch subject route1 pose trans_rule trans_ava trans_ntu turn_geom segments)
if [[ $# -eq 0 || "$1" == "all" ]]; then STAGES=("${ALL[@]}"); else STAGES=("$@"); fi
for s in "${STAGES[@]}"; do
  declare -F "stage_$s" >/dev/null || { echo "unknown stage: $s (choose from: ${ALL[*]})" >&2; exit 2; }
  "stage_$s"
done
echo -e "\nDone: $OUT/segments/$VID.csv"
