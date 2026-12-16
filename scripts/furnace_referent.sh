#!/usr/bin/env bash
# Use the v0.1a calibration and a separately pinned symbol comparison.
set -euo pipefail
if (( $# > 1 )) || [[ $# == 1 && ${1:-} != --dispatch ]]; then
  echo "Usage: $0 [--dispatch]" >&2
  exit 2
fi
cd "$(dirname "$0")/.."
pilot=20261215T133657Z-ef050219fcd4-pilot
parent=20261216T042156Z-9f7debf25492-symbol

preflight_referent() {
  bash scripts/furnace_position.sh | sed '/^Preflight only\. To run /d'
  spiral-peer run --dir "work/sr-field-language/jobs/$parent/analysis" -- bash -ec '
    echo "a5cb844b7e4d764b6b5201321b7a9aa462ae3d79d04e2b99a748de153fe3363e  complete.json" | sha256sum -c -
    for f in matched.jsonl summary.json; do test -s "$f"; done
  '
}

if (( $# == 0 )); then
  preflight_referent
  printf 'Preflight only. To run referent with %s, use %s --dispatch\n' "$parent" "$0"
  exit 0
fi
rev=$(git rev-parse --verify HEAD)
changes=$(git status --porcelain --untracked-files=normal)
if [[ -n $changes ]]; then
  echo 'Dispatch needs a clean checkout. Only committed HEAD is archived.' >&2
  exit 2
fi
preflight_referent
job="$(date -u +%Y%m%dT%H%M%SZ)-${rev:0:12}-referent"
remote="work/sr-field-language/jobs/$job"
local_dir="runs/$job"
mkdir -p runs
mkdir "$local_dir"
git archive --format=tar.gz -o "$local_dir/source.tar.gz" "$rev"
spiral-peer run -- mkdir "$remote"
printf 'Remote job %s\n' "$remote"
spiral-peer push "$local_dir/source.tar.gz" "$remote/"

run_referent_stage() {
  spiral-peer run --dir "$remote" -- bash -ec '
    unset HF_TOKEN HUGGING_FACE_HUB_TOKEN PYTHONPATH
    export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PATH="$HOME/work/sr-field-language/.venv/bin:$PATH"
    exec bash -seu -o pipefail -- "$@"
  ' referent "$pilot" "$parent" "$rev"
}

run_referent_stage <<'PREPARE'
printf '%s\n' "$1" > calibration_job.txt
printf '%s\n' "$2" > parent_job.txt
printf '%s\n' "$3" > commit.txt
mkdir src
tar -xzf source.tar.gz -C src
cd src
python -m pytest -q 2>&1 | tee ../tests.log
python scripts/cache_models.py 2>&1 | tee ../cache.log
python -m field_language.referent.prepare ../run 2>&1 | tee ../prepare.log
mv ../run/offline ../sealed
PREPARE

preflight_referent
run_referent_stage <<'OBSERVE'
cd src
test -d ../sealed
test ! -e ../run/offline
python -u -m field_language.referent.observe ../run "../../$1/run/runtime" 2>&1 | tee ../observe.log
test -f ../run/runtime/complete.json
mv ../sealed ../run/offline
python -m field_language.referent.analyze ../run "../../$2/analysis" ../analysis 2>&1 | tee ../analyze.log
cd ..
test -f analysis/complete.json
tar -czf report.tar.gz --exclude='*.npy' --exclude='*.npz' --exclude='*.html' \
  commit.txt *_job.txt *.log run/plan.json run/inputs run/offline run/runtime/*.json* analysis
OBSERVE
spiral-peer pull "$remote/report.tar.gz" "$local_dir/"
tar -xzf "$local_dir/report.tar.gz" -C "$local_dir"
printf 'Local reports %s/analysis/\nFull arrays on Furnace %s/run/runtime/\n' "$local_dir" "$remote"
