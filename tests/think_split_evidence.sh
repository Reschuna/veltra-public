#!/bin/bash
# Rohprotokolle des Think-Splits gegen einen veltra-Server mit thinking-Modell (Default-Port 8083).
#   bash tests/think_split_evidence.sh <out dir> [port]
# Laeuft auf dem Host, auf dem der Server laeuft (auf der NAS z.B. gegen den Testcontainer auf 8083 -
# die Prod-Instanz auf 8082 wird bewusst nicht angefasst). Beweise ins Repo legen: benchmarks/results/.
# Erwartung: die ersten SSE-Chunks tragen delta.reasoning_content, delta.content erst nach dem </think>;
# non-stream liefert message.content ohne Denkblock plus message.reasoning_content; stream_maxtokens40
# endet bei length mit Denktext und leerem content (Block offen bei max_tokens).
set -u
OUT=$1; PORT=${2:-8083}
mkdir -p "$OUT"
MODEL=$(curl -s -m 20 "localhost:$PORT/v1/models" | sed -n 's/.*"id":"\([^"]*\)".*/\1/p' | head -1)
PROMPT="Ein Zug faehrt 60 km/h und braucht 2,5 Stunden bis zum Ziel. Wie weit ist es? Erklaere deinen Rechenweg."
BODY=$(mktemp)
body() {   # body <max_tokens> <stream:true|false>
  python3 -c '
import json, sys
print(json.dumps({"model": sys.argv[1],
                  "messages": [{"role": "user", "content": sys.argv[2]}],
                  "temperature": 0, "max_tokens": int(sys.argv[3]),
                  "stream": sys.argv[4] == "true"}))' "$MODEL" "$PROMPT" "$1" "$2" > "$BODY"
}

body 400 false
echo "== request body (non-stream) =="; cat "$BODY"
curl -s -m 300 "localhost:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
  --data @"$BODY" > "$OUT/nonstream.json"

body 400 true
echo "== request body (stream) =="; cat "$BODY"
curl -s -N -m 300 "localhost:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
  --data @"$BODY" > "$OUT/stream.sse"

body 40 true
curl -s -N -m 300 "localhost:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
  --data @"$BODY" > "$OUT/stream_maxtokens40.sse"
rm -f "$BODY"
echo "== files =="; ls -l "$OUT"
