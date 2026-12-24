#!/usr/bin/env python3
"""Report for the EAGLE-3-under-sampling rows (see benchmarks/results/eagle3-sampling-*/).

Reads the veltra-gen JSON files of one or more row directories (each file: one prompt x rep) and prints
per-prompt median decode tok/s, the mean over prompts, and the draft/acceptance counters. With two
directories given, also reports the longest common token prefix per prompt+rep: with correct
acceptance the sampled arms agree with the reference arm at least through the first pass (the rng
streams diverge at the next pass boundary, and a batched verify pass is not bit-identical to a
single-token forward, so an occasional early difference is expected - a systematic one is not).

  python3 benchmarks/harness/e3_row_report.py DIR [DIR ...] [--ref DIR]
"""
import argparse, glob, json, os, statistics, sys


def load(d):
    runs = {}
    for f in sorted(glob.glob(os.path.join(d, "*.json"))):
        name = os.path.basename(f)[:-5]
        try:
            runs[name] = json.load(open(f))
        except Exception as e:
            print("  unreadable %s: %s" % (f, e))
    return runs


def report(name, runs):
    per = {}
    for k, j in runs.items():
        p = k.rsplit("_", 1)[0]
        per.setdefault(p, []).append(j["stats"]["tokens_per_s"])
    if not per:
        print("%-4s (no runs)" % name)
        return
    meds = {p: statistics.median(v) for p, v in per.items()}
    acc = sum(j["stats"]["accepted"] for j in runs.values())
    dra = sum(j["stats"]["drafted"] for j in runs.values())
    vp = sum(j["stats"]["verify_passes"] for j in runs.values())
    gen = sum(j["stats"]["generated_tokens"] for j in runs.values())
    e3d = sum(j["stats"].get("eagle3_drafted", 0) for j in runs.values())
    e3a = sum(j["stats"].get("eagle3_accepted", 0) for j in runs.values())
    row = " ".join("%s %.2f" % (p, meds[p]) for p in sorted(meds))
    print("%-4s mean %6.2f tok/s | %s | drafted %d accepted %d (accept/pass %.2f) | e3 %d/%d | gen %d passes %d"
          % (name, statistics.mean(meds.values()), row, dra, acc, acc / max(vp, 1), e3a, e3d, gen, vp))


def prefixes(ref, other):
    same = diff = 0
    lens = []
    for k in sorted(set(load(ref)) & set(load(other))):
        a = load(ref)[k]["tokens"]; b = load(other)[k]["tokens"]
        n = 0
        while n < min(len(a), len(b)) and a[n] == b[n]:
            n += 1
        lens.append((k, n))
        if n == 0:
            diff += 1
        else:
            same += 1
    print("prefix agreement %s vs %s: %d/%d runs share the first token" % (ref, other, same, same + diff))
    for k, n in sorted(lens, key=lambda x: -x[1])[:12]:
        print("   %-12s common prefix %d tokens" % (k, n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--ref", default=None, help="reference row to compare token prefixes against")
    a = ap.parse_args()
    for d in a.dirs:
        report(os.path.basename(d.rstrip("/")), load(d))
    if a.ref:
        for d in a.dirs:
            if d != a.ref:
                prefixes(a.ref, d)
    return 0


if __name__ == "__main__":
    sys.exit(main())
