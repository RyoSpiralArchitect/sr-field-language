#!/usr/bin/env bash
# v0.1b uses the single v0.1a pilot pinned in position/design.py.
set -euo pipefail
if (( $# > 1 )) || [[ $# == 1 && ${1:-} != --dispatch ]]; then
  echo "Usage: $0 [--dispatch]" >&2
  exit 2
fi
parent=20261215T133657Z-ef050219fcd4-pilot
cd "$(dirname "$0")/.."

preflight_position() {
  # Reuse the read-only load, NVML and direct CUDA checks. Hide the axes command.
  bash scripts/furnace_axes.sh "$parent" | sed '/^Preflight only\. To run /d'
  spiral-peer run -- bash -s -- "$parent" <<'CHECK'
set -euo pipefail
jobs=$HOME/work/sr-field-language/jobs
runtime=$jobs/$1/run/runtime
test -r "$runtime/bridge.npz"
test -r "$runtime/manifest.json"
available=$(df -Pk "$jobs" | awk 'END {print $4}')
test "$available" -ge 5242880 || { echo "Need 5 GiB for first and forced logits." >&2; exit 1; }
CHECK
}

if (( $# == 0 )); then
  preflight_position
  printf 'Preflight only. To run v0.1b with pilot %s, use %s --dispatch\n' "$parent" "$0"
  exit 0
fi
rev=$(git rev-parse --verify HEAD)
changes=$(git status --porcelain --untracked-files=normal)
if [[ -n $changes ]]; then
  echo 'Dispatch needs a clean checkout. Only committed HEAD is archived.' >&2
  exit 2
fi
preflight_position
job="$(date -u +%Y%m%dT%H%M%SZ)-${rev:0:12}-position"
remote="work/sr-field-language/jobs/$job"
local_dir="runs/$job"
mkdir -p runs
mkdir "$local_dir"
git archive --format=tar.gz -o "$local_dir/source.tar.gz" "$rev"
spiral-peer run -- mkdir "$remote"
printf 'Remote job %s\n' "$remote"
spiral-peer push "$local_dir/source.tar.gz" "$remote/"

# Both stages run in fresh shells with the same project environment.
run_position_stage() {
  spiral-peer run --dir "$remote" -- bash -ec '
    unset HF_TOKEN HUGGING_FACE_HUB_TOKEN PYTHONPATH
    export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    export PATH="$HOME/work/sr-field-language/.venv/bin:$PATH"
    exec bash -s -- "$@"
  ' position "$parent" "$rev"
}

run_position_stage <<'PREPARE'
set -euo pipefail
printf '%s\n' "$1" > parent_job.txt
printf '%s\n' "$2" > commit.txt
mkdir src
tar -xzf source.tar.gz -C src
cd src
python -m pytest -q 2>&1 | tee ../tests.log
python scripts/cache_models.py 2>&1 | tee ../cache.log
python -m field_language.position.prepare ../run 2>&1 | tee ../prepare.log
mv ../run/offline ../sealed
PREPARE

preflight_position
run_position_stage <<'OBSERVE'
set -euo pipefail
cd src
test -d ../sealed
test ! -e ../run/offline
python -u -m field_language.position.observe ../run "../../$1/run/runtime" 2>&1 | tee ../observe.log
test -f ../run/runtime/complete.json
mv ../sealed ../run/offline
python -m field_language.position.analyze ../run ../analysis 2>&1 | tee ../analyze.log
cd ..
test -f analysis/complete.json
tar -czf report.tar.gz --exclude='*.npy' --exclude='*.npz' \
  commit.txt parent_job.txt *.log run/plan.json run/inputs run/offline run/runtime/*.json* analysis
OBSERVE
spiral-peer pull "$remote/report.tar.gz" "$local_dir/"
tar -xzf "$local_dir/report.tar.gz" -C "$local_dir"
printf 'Local reports %s/analysis/\nFull arrays on Furnace %s/run/runtime/\n' "$local_dir" "$remote"
