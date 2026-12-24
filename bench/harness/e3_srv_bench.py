#!/usr/bin/env python3
# Serve bank for comparing speculative arms through veltra-server: 4 cells x {greedy, T=0.7} x reps.
# Client is curl - python urllib gets its connection reset by the server. Usage: e3_srv_bench.py [port] [reps] [out_dir]
import json, os, subprocess, sys, time, hashlib, statistics
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8082
REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 2
# argv[3]: a directory - every request is then archived as <cell>_T<temp>_rep<n>.json (the raw rows
# behind benchmarks/results/*/raw/serve-*); without it only the summary is printed.
OUT = sys.argv[3] if len(sys.argv) > 3 else ""
CODE = ("Schreibe eine Python-Funktion `parse_schedule(text)` die Zeilen wie 'Mo 08:15-09:00 Raum A' "
        "parsen, Ueberschneidungen melden und die Ausgabe als Liste von Dicts zurueckgeben. "
        "Erklaere die Wahl der Datenstrukturen und gib Tests mit.")
MATH = ("Zeige Schritt fuer Schritt, warum die Fourier-Reihe einer Saegezahnfunktion nur ungerade "
        "Harmonische enthaelt, und leite die Koeffizienten 2/(pi k) her. Diskutiere Gibbs.")
TEXT = ("Erzaehle eine kurze Geschichte von einer Nachtwache in einem verlassenen Bahnhofsgebaeude, "
        "atmosphaerisch, drei Absaetze, mit einem unerwarteten Schluss.")
LONG = ("Du bist technischer Gutachter. Bewerte die Projektbeschreibung, nenne Risiken, fehlende "
        "Annahmen, Verbesserungspunkte. " +
        ("Das System sammelt Sensordaten von 4000 Kraenen in vier Lagern. Jedes Geraet sendet alle 30 Sekunden "
         "ein Paket mit 14 Messgroessen. Die Gateway-Software puffert lokal bis zu 48 Stunden, bevor sie "
         "verwirft. Ein Kafka-Topic nimmt alles an, ein Verbraucher groupiert nach Lager und Tag. Die "
         "Auswertung laeuft stuendlich in Python. Der Betrieb moechte Warnungen binnen zwei Minuten. ") * 4)
CELLS = {"code": CODE, "math": MATH, "text": TEXT, "long": LONG}

def ask(cell, temp, seed=42, mx=256):
    body = json.dumps({"messages": [{"role": "user", "content": cell}], "temperature": temp,
                       "max_tokens": mx, "seed": seed, "cache_seed": 0})
    t0 = time.time()
    out = subprocess.run(["curl", "-s", "-m", "600", f"http://localhost:{PORT}/v1/chat/completions",
                          "-H", "Content-Type: application/json", "-d", body],
                         capture_output=True, text=True).stdout
    wall = time.time() - t0
    d = json.loads(out)
    c = d["choices"][0]["message"]["content"]
    return wall, d["usage"]["completion_tokens"], hashlib.md5(c.encode()).hexdigest()

if OUT:
    os.makedirs(OUT, exist_ok=True)
res, md5s = {}, {}
for rep in range(1, REPS + 1):
    for name, cell in CELLS.items():
        for temp in (0, 0.7):
            w, n, h = ask(cell, temp)
            if OUT:
                with open(f"{OUT}/{name}_T{temp}_rep{rep}.json", "w") as f:
                    json.dump({"cell": name, "temperature": temp, "rep": rep, "seed": 42, "max_tokens": 256,
                               "completion_tokens": n, "wall_s": round(w, 3), "tok_s": round(n / w, 3), "content_md5": h}, f)
            res.setdefault((name, temp), []).append(n / w)
            md5s.setdefault((name, temp), set()).add(h)
            print(f"rep{rep} {name:5s} T={temp} tok={n} wall={w:5.2f} tok/s={n/w:6.2f}", flush=True)
print("--- tok/s pro Zelle ---")
for (name, temp), v in sorted(res.items()):
    print(f"{name:5s} T={temp}: {statistics.mean(v):6.2f}  md5_variants={len(md5s[(name,temp)])}")
for temp in (0, 0.7):
    allv = [x for (n, t), v in res.items() if t == temp for x in v]
    print(f"MEAN T={temp}: {statistics.mean(allv):.2f}")
