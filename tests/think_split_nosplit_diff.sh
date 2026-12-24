#!/bin/bash
# Regressions-Beweis: ohne Split muss der Server byte-identisch antworten wie vor dem Patch.
#   bash tests/think_split_nosplit_diff.sh <out dir> <patchierter Port> <Baseline-Port>
# Der Baseline-Port laeuft auf einem Build OHNE den Think-Split (gleicher Engine-Stand, gleiche ENVs,
# gleiches Modell, gleiche config.json, greedy). Vergleich: content, finish_reason, Token-Zaehlungen.
# Dient nur der Messung - beide Server müssen dieselbe Instanz-Konfiguration fahren, sonst vergleicht
# man zwei verschiedene Setups.
set -u
OUT=$1; NEW=${2:-8084}; OLD=${3:-8082}
mkdir -p "$OUT"
MODEL=$(curl -s -m 20 "localhost:$NEW/v1/models" | sed -n 's/.*"id":"\([^"]*\)".*/\1/p' | head -1)
PROMPTS=("Ein Zug faehrt 60 km/h und braucht 2,5 Stunden bis zum Ziel. Wie weit ist es?" "Nenne drei Gründe, warum Wasser bei 0 Grad gefriert." "Was ist die Hauptstadt von Peru? Antworte kurz.")
B=$(mktemp)
for i in 0 1 2; do
  python3 -c '
import json, sys
print(json.dumps({"model": sys.argv[1],
                  "messages": [{"role": "user", "content": sys.argv[2]}],
                  "temperature": 0, "max_tokens": 200, "stream": sys.argv[3] == "true"}))' \
    "$MODEL" "${PROMPTS[$i]}" false > "$B"
  curl -s -m 300 "localhost:$NEW/v1/chat/completions" -H 'Content-Type: application/json' --data @"$B" \
    > "$OUT/nosplit_new_$i.json"
  curl -s -m 300 "localhost:$OLD/v1/chat/completions" -H 'Content-Type: application/json' --data @"$B" \
    > "$OUT/nosplit_old_$i.json"
  python3 -c '
import json, sys
new = json.load(open(sys.argv[1])); old = json.load(open(sys.argv[2]))
ch_new = new["choices"][0]; ch_old = old["choices"][0]
same = (ch_new["message"]["content"] == ch_old["message"]["content"]
        and ch_new["finish_reason"] == ch_old["finish_reason"]
        and new["usage"]["completion_tokens"] == old["usage"]["completion_tokens"]
        and new["usage"]["prompt_tokens"] == old["usage"]["prompt_tokens"])
extra = "reasoning_content" in ch_new["message"]
print("case %s: content_equal=%s finish_equal=%s tokens %s/%s vs %s/%s reasoning_field_present=%s"
      % (sys.argv[3], ch_new["message"]["content"] == ch_old["message"]["content"],
         ch_new["finish_reason"] == ch_old["finish_reason"],
         old["usage"]["prompt_tokens"], old["usage"]["completion_tokens"],
         new["usage"]["prompt_tokens"], new["usage"]["completion_tokens"], extra))
' "$OUT/nosplit_new_$i.json" "$OUT/nosplit_old_$i.json" "$i"
done
rm -f "$B"
