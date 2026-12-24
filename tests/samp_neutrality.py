#!/usr/bin/env python3
"""Sampling with speculation must not change the output distribution (temperature > 0).

Same prompt, same seed set, drafts off vs drafts on; the generated ids are pooled over many seeds and the two
arm are compared with a G-test (log-likelihood ratio for homogeneity) at p = 1e-4. Two-sample TV distance was
the first attempt and is not usable here: on these small random-weight CI models the support is ~1000 ids and
7,680 samples, where the *expected* TV between two blocks of the SAME distribution is already ~0.1 - so a bound
of 4x that floor accepts any bias up to about 3x the noise. The G-test uses the counts, not the total variation,
and the run reports its own power (--no-power turns the measurement off): the smallest injected distortion it
rejects. These CI models are small random-weight models, so their support is wide (top-10 ids carry ~13% of the
mass) and the honest limit at 240 seeds x 112 tokens is a few percent of the total probability misplaced onto a
single id. A gross break (residual without the subtraction, accept test inverted) moves much more than that.

Arms at temperature 0.7:
  off     --spec 0                     plain sampling, the reference distribution
  ngram   --spec 1 --ngram 1           copy drafts only -> one-hot acceptance: accept d with p(d),
                                       on rejection draw (p - 1_d)+ renormalized (the same rule the
                                       EAGLE-3 tree walk under sampling applies per node)
  neural  --spec 1 --draft-mode neural neural drafts carrying their sparse q -> accept with min(1, p/q)

Both arms must also report drafted > 0 and accepted > 0: a gate that silently refuses the drafts at T>0 makes
every distribution test pass with tv = 0, which is the exact regression this covers.

The Q4 tree walk (the hybrid Qwen4 verifier) needs a hybrid model plus an .e3 drafter - the tree verify is
hybrid-only, so it cannot run on the CI models; its distribution is checked on the real model
(benchmarks/results/*). What this file does cover is the acceptance rule the tree applies per node: one-hot
accept of a proposed id plus a draw from the residual. The algebra of that rule itself is pinned without a
model in veltra-selftest (run_spec_step_selftest).

Usage: samp_neutrality.py --bin <bin_dir> --model <model.vlt> [--seeds N] [--n N] [--no-power]
"""
import argparse, collections, json, math, os, random, subprocess, sys

IDS = "[10,200,3,77,4,9,5,120,64,31,8,8,900,17,2,2,45,6,7,7,11,13,21,3,99,4,6,6,25,51,7,7]"


def run(bin, model, n, seed, extra):
    cmd = [os.path.join(bin, "veltra-gen"), "--model", model, "--threads", "4", "--ids", IDS,
           "--n", str(n), "--temp", "0.7", "--seed", str(seed), "--spec", extra[0]] + extra[1:]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        sys.exit("veltra-gen failed (%s): %s" % (" ".join(extra), p.stderr.strip()[-300:]))
    return json.loads(p.stdout)


def pool(bin, model, n, seeds, extra):
    """Pooled token histogram plus the draft counters of the same runs."""
    c, drafted, accepted = collections.Counter(), 0, 0
    for s in seeds:
        j = run(bin, model, n, s, extra)
        c.update(j["tokens"])
        drafted += j["stats"].get("drafted", 0)
        accepted += j["stats"].get("accepted", 0)
    return c, drafted, accepted


def bucket(c1, c2, min_count=200):
    """Ids carrying real mass, plus one cell for the thin tail. A chi-square/G approximation is only valid for
    cells with an expected count of a few; the CI models spread ~25k tokens over ~1000 ids, so most cells would
    hold 1-2 tokens and the statistic would be inflated (which is exactly how the control pair got flagged)."""
    keys = sorted(set(c1) | set(c2), key=lambda i: -(c1.get(i, 0) + c2.get(i, 0)))
    head, tail1, tail2 = {}, 0, 0
    for i in keys:
        if c1.get(i, 0) + c2.get(i, 0) >= min_count: head[i] = None
        else: tail1 += c1.get(i, 0); tail2 += c2.get(i, 0)
    b1 = {i: c1.get(i, 0) for i in head}; b1[-1] = tail1
    b2 = {i: c2.get(i, 0) for i in head}; b2[-1] = tail2
    return b1, b2


def g_test(c1, c2, min_count=200):
    """2-sample G-test over bucketed counts; returns (G, df)."""
    c1, c2 = bucket(c1, c2, min_count)
    n1, n2 = sum(c1.values()), sum(c2.values())
    ids = [i for i in c1 if c1[i] + c2[i] > 0]
    g = 0.0
    for i in ids:
        a, b = c1[i], c2[i]
        t = a + b
        e1 = t * n1 / (n1 + n2)
        e2 = t - e1
        if a: g += a * math.log(a / e1)
        if b: g += b * math.log(b / e2)
    return 2.0 * g, len(ids) - 1


def chi2_crit(df, z=3.719):
    """chi-square critical value at p ~ 1e-4 (Wilson-Hilferty)."""
    return df * (1.0 - 2.0 / (9 * df) + z * math.sqrt(2.0 / (9 * df))) ** 3


def tv(c1, c2):
    keys = set(c1) | set(c2)
    n1, n2 = sum(c1.values()), sum(c2.values())
    return 0.5 * sum(abs(c1.get(k, 0) / n1 - c2.get(k, 0) / n2) for k in keys)


def power_check(ref, rng):
    """Smallest known distortion of the reference distribution that this sample size still rejects.

    The injection is the realistic failure shape, not a generic tilt: one id at the head of the support ends up
    carrying `frac` of ALL probability too much (taken from the rest of the support) - a residual that forgot to
    subtract q, or an accept test that fires too often, misplaces mass exactly like that. Returns
    (fraction, G/df) for the smallest fraction that is rejected; None means even 10% slips through.
    """
    ids = sorted(ref, key=lambda i: -ref[i])
    if len(ids) < 8:
        return None
    n, a = sum(ref.values()), ids[0]
    for frac in (0.01, 0.02, 0.05, 0.10):
        w = {i: float(ref[i]) for i in ids}
        moved = frac * sum(w.values())
        for i in ids:
            if i != a: w[i] -= moved * ref[i] / (sum(ref.values()) - ref[a])
        w[a] = ref[a] + moved
        tot = sum(w.values())
        cum, acc = [], 0.0
        for i in ids:
            acc += max(w[i], 0.0) / tot; cum.append((acc, i))
        tilted = collections.Counter()
        for _ in range(n):
            u, lo, hi = rng.random() * cum[-1][0], 0, len(cum) - 1
            while lo < hi:
                mid = (lo + hi) // 2
                if cum[mid][0] < u: lo = mid + 1
                else: hi = mid
            tilted[cum[lo][1]] += 1
        g, df = g_test(ref, tilted)
        if g > chi2_crit(df):
            return frac, g / df
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--seeds", type=int, default=240)
    ap.add_argument("--n", type=int, default=112)
    ap.add_argument("--no-power", dest="power", default=True, action="store_false", help="skip the power measurement")
    a = ap.parse_args()

    fails = 0
    for rsamp, label in ((["--temp", "0.7"], "temp"), (["--temp", "0.7", "--top-k", "8"], "top-k8")):
        # two disjoint seed blocks of the SAME arm: their difference is the noise floor and the control must not be
        # flagged; the reference arm is their union, so the control costs no extra runs.
        seeds = list(range(1, a.seeds + 1))
        half = len(seeds) // 2
        c1, _, _ = pool(a.bin, a.model, a.n, seeds[:half], ["0"] + rsamp)
        c2, _, _ = pool(a.bin, a.model, a.n, seeds[half:], ["0"] + rsamp)
        plain = c1 + c2
        gc, dfc = g_test(c1, c2)
        critc = chi2_crit(dfc)
        if gc > critc:
            print("FAIL %s: control pair of plain-sampling seed blocks differs (G/df %.1f > %.1f)" % (label, gc / dfc, critc / dfc))
            fails += 1
        else:
            print("info %s: control (two seed blocks of the same arm) G/df %.1f, limit %.1f, df %d" % (label, gc / dfc, critc / dfc, dfc))
        if a.power:
            pw = power_check(plain, random.Random(0xC0FFEE))
            if pw is None or pw[0] > 0.05:
                print("FAIL %s: sample size too small to detect 5%% of all mass misplaced onto one id" % label)
                fails += 1
            else:
                print("info %s: rejects %.0f%% of all mass misplaced onto one head id (G/df %.1f)" % (label, 100 * pw[0], pw[1]))
        for name, extra in (("ngram", ["--ngram", "1"]), ("neural", ["--draft-mode", "neural"])):
            spec, drafted, accepted = pool(a.bin, a.model, a.n, seeds, ["1"] + rsamp + extra)
            g, df = g_test(plain, spec)
            crit = chi2_crit(df)
            detail = "G/df=%.1f limit/df=%.1f tv=%.3f n=%d/%d drafts=%d/%d" % (
                g / df, crit / df, tv(plain, spec), sum(plain.values()), sum(spec.values()), drafted, accepted)
            if drafted == 0 or accepted == 0:
                print("FAIL %s %s: no drafts proposed/accepted (%s) - speculation was bypassed at T>0" % (label, name, detail))
                fails += 1
            elif g > crit:
                print("FAIL %s %s: sampling distribution moved (%s)" % (label, name, detail))
                fails += 1
            else:
                print("ok   %s %s: %s" % (label, name, detail))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
