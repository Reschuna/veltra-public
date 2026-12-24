#!/bin/bash
# row_gen.sh — inside container; env: TEMP SEED E3 (empty|path); writes /e3/out/<prompt>_<rep>.json
set -eu
for rep in 1 2 3; do
  for p in code math text long; do
    ARGS=(--model /models/qwen4-35b-a3b-q4kxl.vlt --ids "$(cat /e3/ids_$p.txt)" --n 256
          --threads "${TH:-8}" --ctx 16384 --temp "$TEMP" --apex --moe-k 5 --thinking 0
          --adaptive-draft --mtp 1 --mtp-k 1)
    [ -n "$SEED" ] && ARGS+=(--seed "$SEED")
    [ -n "$E3" ]   && ARGS+=(--eagle3-draft "$E3")
    if ! veltra-gen "${ARGS[@]}" > "/e3/out/${p}_${rep}.json" 2>"/e3/out/${p}_${rep}.err"; then
      echo "FAIL $p rep$rep"; tail -3 "/e3/out/${p}_${rep}.err"
    else
      echo "done $p rep$rep $(grep -o '"tokens_per_s":[0-9.]*' /e3/out/${p}_${rep}.json)"
    fi
  done
done
