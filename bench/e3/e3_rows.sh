#!/bin/bash
# e3_rows.sh - the four base rows (m0..m3): greedy/sampling x drafter off/on. Run from the repo root on the host
# that has the model: IMG=<image tag> MODEL_DIR=<dir holding the .vlt and the .e3> bash bench/e3/e3_rows.sh
# Rows m4/m5 (4 threads, 4 pins) are the same arms with -e TH=4 -e VELTRA_PIN=0,1,2,3.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
IMG=${IMG:?set IMG to the image built from this tree (see bench/Dockerfile.ref)}
MODEL_DIR=${MODEL_DIR:?set MODEL_DIR to the directory holding qwen4-35b-a3b-q4kxl.vlt}
OUT=${OUT:-$HERE/out}
source "$HERE/arms.sh"
E3=$HERE/$(basename "$E3")     # the .e3 drafter is expected next to this script
row() {
  local name=$1; shift
  mkdir -p "$OUT/$name"
  docker run --rm --name "e3-$name" --entrypoint bash \
    -v "$MODEL_DIR:/models:ro" -v "$HERE:/e3" -v "$OUT/$name:/e3/out" "$@" "$IMG" /e3/row_gen.sh \
    > "$OUT/$name.log" 2>&1
  echo "== row $name finished $(date)"
}
row m0 "${STACK[@]}" -e TEMP=0 -e SEED= -e E3=
row m1 "${STACK[@]}" "${TREE[@]}" -e TEMP=0 -e SEED= -e "E3=$E3"
row m2 "${STACK[@]}" "${TREE[@]}" "${SAMP[@]}" -e TEMP=0.7 -e SEED=42 -e "E3=$E3"
row m3 "${STACK[@]}" "${SAMP[@]}" -e TEMP=0.7 -e SEED=42 -e E3=
echo "ALL ROWS DONE $(date)"
