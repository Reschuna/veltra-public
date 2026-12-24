#!/usr/bin/env python3
"""Sampling with speculation must not change the output distribution (temperature > 0).

Same prompt, same seed set, drafts off vs drafts on; the generated ids are pooled over many
seeds and the two marginals are compared by total-variation distance. The tolerance is not a
guess: the same distance is measured between two disjoint seed blocks of the draft-free arm -
that is the sampling noise floor of the very same statistic - and the spec arm must stay inside
4x of it (plus a 0.01 floor).

Arms at temperature 0.7:
  off     --spec 0                     plain sampling, the reference distribution
  ngram   --spec 1 --ngram 1           copy drafts only -> one-hot acceptance: accept d with p(d),
                                       on rejection draw (p - 1_d)+ renormalized (the same rule the
                                       EAGLE-3 tree walk under sampling applies per node)
  neural  --spec 1 --draft-mode neural neural drafts carrying their sparse q -> accept with min(1, p/q)

The Q4 tree walk itself needs a hybrid model plus an .e3 drafter, so it cannot run on the CI
models; its distribution is checked on the real model (benchmarks/results/*).

  python3 tests/samp_neutrality.py --bin build --model tests/ci_models/ci_moe.vlt [--seeds 60]
"""
import argparse, collections, json, subprocess, sys, os

# a prompt with a repeated 12-token pattern: the n-gram index then proposes long copy drafts, so
# the one-hot accept + residual draw runs on nearly every pass
PAT = [7, 11, 23, 5, 19, 31, 13, 17, 3, 29, 41, 43]
IDS = ",".join(str(t) for t in PAT * 12)


def run(bin, model, n, seed, extra):
    cmd = [os.path.join(bin, "veltra-gen"), "--model", model, "--threads", "4", "--ids", IDS,
           "--n", str(n), "--temp", "0.7", "--seed", str(seed), "--spec", extra[0]] + extra[1:]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        sys.exit("veltra-gen failed (%s): %s" % (" ".join(extra), p.stderr.strip()[-300:]))
    return json.loads(p.stdout)["tokens"]


def pool(bin, model, n, seeds, extra):
    c = collections.Counter()
    for s in seeds:
        c.update(run(bin, model, n, s, extra))
    return c


def hist(c):
    tot = sum(c.values())
    return {k: v / tot for k, v in c.items()}, tot


def tv(a, b):
    keys = set(a) | set(b)
    return 0.5 * sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in keys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="build")
    ap.add_argument("--model", required=True)
    ap.add_argument("--seeds", type=int, default=60)
    ap.add_argument("--n", type=int, default=96)
    a = ap.parse_args()

    fails = 0
    for rl, rsamp in (("temp", []), ("top-k8", ["--top-k", "8"])):
        off = hist(pool(a.bin, a.model, a.n, range(1, a.seeds + 1), ["0"] + rsamp))
        ref = hist(pool(a.bin, a.model, a.n, range(1000, 1000 + a.seeds), ["0"] + rsamp))
        floor = tv(ref[0], off[0])
        for label, extra in (("ngram", ["--ngram", "1"]), ("neural", ["--draft-mode", "neural"])):
            spec = hist(pool(a.bin, a.model, a.n, range(1, a.seeds + 1), ["1"] + rsamp + extra))
            d, n_off, n_spec = tv(off[0], spec[0]), off[1], spec[1]
            bound = max(0.01, 4.0 * floor)
            status = "ok  " if d <= bound else "FAIL"
            print("%s sampling %s/%s: tv(spec,plain)=%.4f noise_floor=%.4f bound=%.4f samples=%d/%d"
                  % (status, label, rl, d, floor, bound, n_spec, n_off))
            if d > bound:
                fails += 1
    return fails


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
