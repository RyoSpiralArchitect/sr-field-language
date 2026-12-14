#!/usr/bin/env bash
# Dispatch exactly HEAD as a read-only source snapshot. Never reuse a run directory.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
profile=${1:-smoke}
case "$profile" in smoke|pilot) ;; *) echo 'Expected smoke or pilot' >&2; exit 2 ;; esac
if [[ -n "$(git status --porcelain --untracked-files=normal)" ]]; then
  echo 'Local checkout differs from HEAD. This launcher only sends a committed snapshot.' >&2
  exit 2
fi
spiral-peer status
rev=$(git rev-parse HEAD)
job="$(date -u +%Y%m%dT%H%M%SZ)-${rev:0:12}-$profile"
base=work/sr-field-language
remote="$base/jobs/$job"
local_dir="runs/$job"
mkdir -p runs
mkdir "$local_dir"
git archive --format=tar.gz -o "$local_dir/source.tar.gz" "$rev"
spiral-peer run -- bash -ec "test -x $base/.venv/bin/python && mkdir -p $base/jobs && mkdir $remote"
spiral-peer push "$local_dir/source.tar.gz" "$remote/"
printf 'Remote job %s\n' "$remote"
spiral-peer run -- bash -ec "
  cd $remote
  mkdir src
  tar xzf source.tar.gz -C src
  echo $rev > commit.txt
  export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
  export PATH=\"\$PWD/../../.venv/bin:\$PATH\"
  cd src
  python scripts/cache_models.py
  python -m field_language prepare --profile $profile --out ../run
  mv ../run/offline ../sealed
  python -m field_language observe --out ../run --backend hf --device cuda
  mv ../sealed ../run/offline
  python -m field_language analyze --out ../run
  cd ..
  tar czf report.tar.gz commit.txt run/plan.json run/runtime/manifest.json run/runtime/complete.json run/analysis
"
spiral-peer pull "$remote/report.tar.gz" "$local_dir/"
tar -xzf "$local_dir/report.tar.gz" -C "$local_dir"
cat "$local_dir/run/analysis/report.md"
printf '\nLocal report %s/run/analysis/report.md\nFull arrays on Furnace %s/run/runtime/\n' "$local_dir" "$remote"
