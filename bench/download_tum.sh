#!/usr/bin/env bash
# Fetch the three TUM RGB-D sequences from the official site into $BENCH_ROOT/data.
# Data: Sturm et al., "A Benchmark for the Evaluation of RGB-D SLAM Systems", IROS 2012.
set -euo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
mkdir -p "$BENCH_ROOT/data" && cd "$BENCH_ROOT/data"
for s in freiburg1_xyz freiburg3_walking_xyz freiburg3_sitting_xyz; do
  name="rgbd_dataset_$s"
  [ -f "$name/.complete" ] && { echo "$name present"; continue; }
  curl -fL --retry 3 -sS -o "$name.tgz" "https://cvg.cit.tum.de/rgbd/dataset/${s%%_*}/$name.tgz"
  tar -xzf "$name.tgz" && rm "$name.tgz" && touch "$name/.complete"
  echo "$name extracted"
done
