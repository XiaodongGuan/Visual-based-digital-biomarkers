"""Re-score the existing pipeline predictions on TUG-only windows with the pipeline scorer unchanged.

The scorer (packed_clean/project/cv_pipeline/score_actions.py) is driven through its own main(); the TUG
label sets (every phase outside the window = IGNORE) are registered at run time by tug_common.register.
Nothing is re-run through any network and no committed scoreboard is touched.

Modes
  --run     the 2026-09-12 audit runs: committed manifests, windows W / A / B, original predictions
            -> packed_clean_localdata/tug_only_scores/<cohort>/<W|A|B>/
  --final   the manuscript runs (2026-09-15): roster manifests without the excluded videos
            (tug_common.write_roster_manifest), window T with the don't-care-bout-filtered predictions
            (tug_dcb_filter.py) and window W with the original predictions on the same roster
            -> packed_clean_localdata/tug_only_scores/final/<cohort>/<T|W>/; plus <cohort>/Wcheck/ scored
            from the identity re-encodings (byte-identity check of the densification)
  --one <cohort> <window> <fam> <pred_dir> --manifest M --out O [--classes ...]   one scorer run

Run with cwd = the scorer's directory (it imports config.py from cwd); MCT_GT_CSV is set here before the
scorer's config is imported.
"""
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tug_common as tc  # noqa: E402

OUT_ROOT = os.path.join(tc.LOCAL, "tug_only_scores")
PY = sys.executable

# (tag, taxonomy family, prediction dir under results/ or, for tc.RAW_DETECTORS, under tc.RAW; --classes or None)
RUNS = [
    ("v1_route1", "v1", "route1_preds/majority", ["walk", "stand", "sit"]),
    ("v2_trans_rule_scoped", "v2", "trans_rule", ["sit2stand", "stand2sit"]),
    ("v2_trans_ntu_scoped", "v2", "trans_ntu", ["sit2stand", "stand2sit"]),
    ("v2_trans_ava_scoped", "v2", "trans_ava", ["sit2stand"]),
    ("v2_turn_geom_scoped", "v2", "turn_geom", ["turn"]),
    ("v2_turn_rot_scoped", "v2", "turn_rot", ["turn"]),
    ("v2_trans_rule_full", "v2", "trans_rule", None),
    ("v2_trans_ntu_full", "v2", "trans_ntu", None),
    ("v2_trans_ava_full", "v2", "trans_ava", None),
    ("v2_turn_geom_full", "v2", "turn_geom", None),
    ("v2_turn_rot_full", "v2", "turn_rot", None),
]


def one(cohort, window, fam, pred_dir, classes, out, manifest):
    """Run the scorer once in this interpreter (it mutates module state: one run per process)."""
    os.environ["MCT_GT_CSV"] = tc.COHORTS[cohort]["gt_csv"]   # read by config.py at import time
    tc.register(window)
    import score_actions
    argv = ["score_actions.py", "--taxonomy", tc.taxonomy_name(fam, window), "--pred", pred_dir,
            "--manifest", manifest, "--out", out]
    if classes:
        argv += ["--classes"] + classes
    sys.argv = argv
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out + ".txt", "w") as fh:
        so = sys.stdout
        sys.stdout = fh
        try:
            score_actions.main()
        finally:
            sys.stdout = so


def _job(cohort, window, fam, pred_dir, classes, out, manifest):
    cmd = [PY, os.path.abspath(__file__), "--one", cohort, window, fam, pred_dir, "--manifest", manifest, "--out", out]
    if classes:
        cmd += ["--classes"] + classes
    return cmd


def run_jobs(jobs):
    print(f"{len(jobs)} runs", flush=True)
    for i, (label, cmd) in enumerate(jobs, 1):
        r = subprocess.run(cmd, cwd=tc.CV, capture_output=True, text=True)
        status = "ok" if r.returncode == 0 else f"FAIL rc={r.returncode}: {r.stderr[-600:]}"
        print(f"[{i}/{len(jobs)}] {label}: {status}", flush=True)


def run_all():
    jobs = []
    for cohort, cfg in tc.COHORTS.items():
        for window in ("W", "A", "B"):
            for tag, fam, pred, classes in RUNS:
                out = os.path.join(OUT_ROOT, cohort, window, f"action_scores_{tag}")
                if os.path.exists(out + ".json"):
                    continue
                jobs.append((f"{cohort} {window} {tag}",
                             _job(cohort, window, fam, tc.pred_root(cohort, pred), classes, out, cfg["manifest"])))
    run_jobs(jobs)


def run_final(force=False):
    jobs = []
    for cohort, cfg in tc.COHORTS.items():
        manifest = tc.roster_manifest_path(cohort)
        assert os.path.exists(manifest), f"run tug_common.py first: {manifest}"
        for window in ("T", "W", "Wcheck"):
            for tag, fam, pred, classes in RUNS:
                if window == "Wcheck" and pred.startswith("route1"):
                    continue
                det = os.path.basename(pred)
                if window == "T" and not pred.startswith("route1"):
                    pred_dir = os.path.join(tc.FINAL, cohort, "preds_T", det)
                elif window == "Wcheck":
                    pred_dir = os.path.join(tc.FINAL, cohort, "preds_W_check", det)
                else:
                    pred_dir = tc.pred_root(cohort, pred)
                assert os.path.isdir(pred_dir), pred_dir
                out = os.path.join(tc.FINAL, cohort, window, f"action_scores_{tag}")
                if os.path.exists(out + ".json") and not force:
                    continue
                jobs.append((f"{cohort} {window} {tag}",
                             _job(cohort, "W" if window == "Wcheck" else window, fam, pred_dir, classes, out, manifest)))
    run_jobs(jobs)


if __name__ == "__main__":
    if "--run" in sys.argv:
        run_all()
    elif "--final" in sys.argv:
        run_final(force="--force" in sys.argv)
    elif "--one" in sys.argv:
        i = sys.argv.index("--one")
        cohort, window, fam, pred_dir = sys.argv[i + 1:i + 5]
        manifest = sys.argv[sys.argv.index("--manifest") + 1]
        out = sys.argv[sys.argv.index("--out") + 1]
        classes = sys.argv[sys.argv.index("--classes") + 1:] if "--classes" in sys.argv else None
        one(cohort, window, fam, pred_dir, classes, out, manifest)
    else:
        print(__doc__)
