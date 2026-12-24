# Think-Split gegen ein denkendes Modell (NAS, 24.12.2026)

Modell: Qwen4-35B-A3B (`qwen4-35b-a3b-q4kxl-mtpfcf16.vlt`). Start wie Produktion: `serve --threads 8
--ctx 32768`, ENVs `VELTRA_MTP_SAMP=1 VELTRA_SAMP_SCREEN=1 VELTRA_DN_F16=1 VELTRA_DN_NT=0
VELTRA_ADAPT_KMAX=4 VELTRA_APEX_MEMCHECK=0`, config.json aus der Prod-Datenbank. Wiederholbar mit
`bash tests/think_split_evidence.sh <out> <port>`.

## Erste Runde (Image think-586ad4e, Testcontainer 8083): der Split griff nicht

`stream.sse`, `nonstream.json`, `stream_maxtokens40.sse` - hier ist alles Denktext, `content` bleibt leer:

    nonstream.json   content ""   |  reasoning_content voll  |  thinking_tokens 317 == completion 317
    stream.sse       315 Chunks mit delta.reasoning_content, content nur im Rollen-Chunk
    maxtokens40      finish_reason length, kein content

Diese drei Dateien sind die Fassung VOR dem Fix und bleiben als Beleg fuer den Fehler liegen. Zwei
Ursachen, beide gemessen, nicht vermutet:

1. Die Think-Tags dieses Modells sind added (special) tokens, und der Engine-Detokenizer ueberspringt
   Special-Tokens. Das Schluss-Tag erreichte die Textebene nie, der im Prompt geoeffnete Block blieb fuer
   den Spalter bis zum letzten Token offen. Bewiesen mit einem A/B gegen dasselbe Modell: ein 8-Zeichen-
   Stopstring (gleich gueltig, harmlos oder das Tag) kostete in beiden Faellen exakt 7 Zeichen Ausgabe -
   der Stop traf nie, die 7 Zeichen waren schon der zweite Fehler.
2. `finish_text()` warf mit aktivem Split den Text weg, den der Stop-Filter am Ende der Generierung
   freigibt: genau die letzten `len(stop)-1` Zeichen jeder Antwort mit Stopstring.

## Zweite Runde (Image think-b42bd4c): getrennt, so wie llama.cpp es liefert

Der Betreiber-Test (Screenshot vom 24.12., pi auf dem Laptop, Modell `cluster/qwen4-35b-a3b-server`,
Thinking `medium`): die Denkschritte stehen als eigene, eingeklappte Gruppe (`4 thinking * 1374 chars`) und
kursiv unter der Eingabe, die Antwort gewoehnlich darunter. Dieselbe Szene vor dem Fix: Denktext als
normaler Antworttext, keine Thinking-Gruppe.

Pi-Pfad ueber Controller und LiteLLM (`pi_path_stream.sse`, `pi_path_nonstream.json`):

    nonstream:  content 474 Zeichen  |  reasoning_content 273 Zeichen
                completion 324, thinking_tokens 107
    stream:     Denktext in delta.reasoning_content, Antwort ab dem Blockende in delta.content

Derselbe Request, den die erste Runde als 324/324 Denktokens meldete, zaehlt jetzt 107 Denk-Token von 324.
Der Vergleichsfall llama.cpp auf dem Laptop spaltet denselben Prompt an derselben Stelle (reasoning 472 /
content 407 Zeichen, boundary zwischen englischem Meta-Denken und deutscher Loesung).

## nosplit-regression-2026-12-24/ (Kriterium 3, zweimal gemessen)

`nosplit_old_*.json` = laufende Produktion vor dem Patch (`0.3.21-e3samp`, Port 8082, 24.12. 01:45).
`nosplit_new_*.json` = derselbe Patch mit `--reasoning-split 0` auf dem Think-Image (Port 8084, 24.12.
02:15, also nach dem Fix). Greedy, 3 Prompts, `bash tests/think_split_nosplit_diff.sh`:

    case 0 content_equal=True tokens 110 vs 110 reasoning_field=False
    case 1 content_equal=True tokens 200 vs 200 reasoning_field=False
    case 2 content_equal=True tokens  26 vs  26 reasoning_field=False

Byte-identische Antworten, identische Token-Zaehlungen, kein reasoning-Feld: der Fluchtweg ohne Split
veraendert nichts am Verhalten von vor dem Patch.

## Pi zeigt einen Thinking-Block (Kriterium 2)

`pi --mode json --print --no-session --model cluster/scout:medium` gegen den Cluster-Pfad auf dem
Think-Image: die Ereignisfolge traegt `thinking_start`, 36x `thinking_delta`, `thinking_end` und danach
`text_start` / `text_delta` / `text_end` fuer die Antwort. Vor dem Fix gab es dieselben Thinking-Ereignisse
nur, ohne dass in `content` etwas stand.
