#!/bin/bash
# e3_samp_rows.sh - the sampling arms of the feature branch (s0/s1/s2 + the greedy regression row g1).
#   s0  sampling baseline on the same build (drafter file present, drafter off)
#   s1  sampling + EAGLE-3 tree at the greedy pins (VELTRA_EAGLE3_SAMP=1, MTP root candidates on)
#   s2  sampling + EAGLE-3 tree, EAGLE-3 alone (VELTRA_EAGLE3_SAMP_MTP=0)
#   g1  greedy + EAGLE-3 tree, against out-m1: text md5 is the regression proof
# The s3/s4/s5 rows of SAMPLING_RESULTS.md are arm s1 with the *_SAMP pins of §3/§5 substituted
# (s4: Q4_TREE_KMAX_SAMP=6, RTH_SAMP=0.30, CTH_SAMP=0.35; s5: KMAX_SAMP=10, 0.22/0.22, DEPTH_SAMP=7).
# Usage as in e3_rows.sh.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
IMG=${IMG:?image tag}
MODEL_DIR=${MODEL_DIR:?directory holding the .vlt}
OUT=${OUT:-$HERE/out}
source "$HERE/arms.sh"
E3=$HERE/$(basename "$E3")
row() {
  local name=$1; shift
  mkdir -p "$OUT/$name"
  docker run --rm --name "e3-$name" --entrypoint bash \
    -v "$MODEL_DIR:/models:ro" -v "$HERE:/e3" -v "$OUT/$name:/e3/out" "$@" "$IMG" /e3/row_gen.sh \
    > "$OUT/$name.log" 2>&1
  echo "== row $name finished $(date)"
}
row s0 "${STACK[@]}" "${SAMP[@]}" -e TEMP=0.7 -e SEED=42 -e E3=
row s1 "${STACK[@]}" "${TREE[@]}" "${SAMP[@]}" -e VELTRA_EAGLE3_SAMP=1 -e TEMP=0.7 -e SEED=42 -e "E3=$E3"
row s2 "${STACK[@]}" "${TREE[@]}" "${SAMP[@]}" -e VELTRA_EAGLE3_SAMP=1 -e VELTRA_EAGLE3_SAMP_MTP=0 -e TEMP=0.7 -e SEED=42 -e "E3=$E3"
row g1 "${STACK[@]}" "${TREE[@]}" -e TEMP=0 -e SEED= -e "E3=$E3"
echo "E3 SAMP ROWS DONE $(date)"
