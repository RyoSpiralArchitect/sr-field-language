#!/usr/bin/env bash
# Without --dispatch this only checks Furnace and the existing pilot.
set -euo pipefail
dispatch=no
if [[ ${1:-} == --dispatch ]]; then
  dispatch=yes
  shift
fi
if [[ $# != 1 || ! $1 =~ ^[0-9]{8}T[0-9]{6}Z-[a-f0-9]{12}-pilot$ ]]; then
  echo "Usage: $0 [--dispatch] YYYYMMDDTHHMMSSZ-xxxxxxxxxxxx-pilot" >&2
  exit 2
fi
parent=$1
cd "$(dirname "$0")/.."
rev=$(git rev-parse --verify HEAD)
if [[ $dispatch == yes ]]; then
  changes=$(git status --porcelain --untracked-files=normal)
  if [[ -n $changes ]]; then
    echo 'Dispatch needs a clean checkout. Only committed HEAD is archived.' >&2
    exit 2
  fi
fi

spiral-peer status
spiral-peer run -- bash -s -- "$parent" <<'CHECK'
set -euo pipefail
base=$(realpath -e "$HOME/work/sr-field-language")
old=$base/jobs/$1/run
test -x "$base/.venv/bin/python"
test "$(realpath -e "$old")" = "$old"
test -f "$old/plan.json"
test -d "$old/inputs"
test -f "$old/runtime/complete.json"
test -d "$old/offline"
df -h "$base/jobs"
cores=$(nproc)
awk -v cores="$cores" '$1 >= cores {print "Furnace CPU load too high"; exit 1}' /proc/loadavg
available=$(df -Pk "$base/jobs" | awk 'END {print $4}')
test "$available" -ge 3145728 || { echo "Need 3 GiB for two branches." >&2; exit 1; }
CHECK
check_gpu() {
  spiral-peer run -- bash -s <<'GPU'
set -euo pipefail
if apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader); then
  if [[ -n $apps ]]; then echo 'Furnace GPU is busy.' >&2; exit 1; fi
else
  echo 'NVML unavailable. Checking CUDA directly with the project environment.' >&2
fi
"$HOME/work/sr-field-language/.venv/bin/python" - <<'PYGPU'
import torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA unavailable")
free, total = torch.cuda.mem_get_info()
print(torch.cuda.get_device_name(), free, "bytes free of", total)
if free < 0.95 * total:
    raise SystemExit("GPU already in use")
PYGPU
GPU
}
check_gpu
if [[ $dispatch == no ]]; then
  printf 'Preflight only. To run %s, use %s --dispatch %s\n' "$rev" "$0" "$parent"
  exit 0
fi

job="$(date -u +%Y%m%dT%H%M%SZ)-${rev:0:12}-axes"
remote="work/sr-field-language/jobs/$job"
local_dir="runs/$job"
mkdir -p runs
mkdir "$local_dir"
printf '%s\n' "$rev" > "$local_dir/commit.txt"
printf '%s\n' "$parent" > "$local_dir/parent_job.txt"
git archive --format=tar.gz -o "$local_dir/source.tar.gz" "$rev"
spiral-peer run -- mkdir "$remote"
printf 'Remote job %s\n' "$remote"
spiral-peer push "$local_dir/source.tar.gz" "$remote/"
spiral-peer run --dir "$remote" -- bash -s -- "$parent" "$rev" <<'RUN'
set -euo pipefail
base=$(realpath -e "$HOME/work/sr-field-language")
old=$base/jobs/$1/run
printf '%s\n' "$2" > commit.txt
printf '%s\n' "$1" > parent_job.txt
mkdir src base
tar -xzf source.tar.gz -C src
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN PYTHONPATH
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PATH="$base/.venv/bin:$PATH"
cd src
python -m pytest -q
python scripts/cache_models.py
# No link to the parent's sealed labels in the observer input directory.
ln -s "$old/plan.json" "$old/inputs" "$old/runtime" ../base/
RUN
check_gpu
spiral-peer run --dir "$remote" -- bash -s -- "$parent" <<'RUN'
set -euo pipefail
base=$(realpath -e "$HOME/work/sr-field-language")
old=$base/jobs/$1/run
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN PYTHONPATH
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PATH="$base/.venv/bin:$PATH"
cd src
python -m field_language.axes.observe ../base ../observed
python -m field_language.axes.analyze "$old" ../observed ../analysis
cd ..
test -f observed/complete.json
test -f analysis/complete.json
tar -czf report.tar.gz observed/*.json* analysis/evaluation.csv analysis/*.json*
RUN
spiral-peer pull "$remote/report.tar.gz" "$local_dir/"
tar -xzf "$local_dir/report.tar.gz" -C "$local_dir"
printf 'Local reports %s/analysis/\nFull arrays on Furnace %s/observed/\n' "$local_dir" "$remote"
