# EAGLE-3 under temperature sampling (NAS, Ryzen 7 5800X) — 2026-12-22

Branch `feat/eagle3-sampling`, image `veltra:e3samp-9efdb0c` (branch head `9efdb0c`, built on the NAS
with `bench/Dockerfile.ref`). Model `qwen4-35b-a3b-q4kxl.vlt` (41.9 GB), drafter
`qwen4_eagle3_v5_d_v32768_i2560.e3` (37.31 MB, SHA-256 `cd917009…ec3d`). The production container on
port 8082 was running the whole time and was not touched; the rows are `veltra-gen` rows in
throwaway containers, i.e. gen-path numbers like the `m*` rows in
[../nas-update-2026-12-18/E3_RESULTS.md](../nas-update-2026-12-18/E3_RESULTS.md), not server numbers.

Method: the `STACK` + `TREE` + `SAMP` env stack of [`../../../bench/e3/arms.sh`](../../../bench/e3/arms.sh)
(and `bench/e3/e3_rows.sh` / `e3_samp_rows.sh`, which name the rows), 4 prompts (code / math / de-text /
log-summarise), `n=256`, `temp=0.7`, `DG_WARM=1`, 3 reps, median per prompt, mean over prompts, seed
per row as labelled. Rows differ only in the envs listed. The same rows at two or three seeds give
the paired deltas at the bottom — the seed-to-seed spread of these cells is ±3 %, so single-row
comparisons are not evidence.

| row | config | mean tok/s | tok/verify-pass | accepted/pass | EAGLE-3 accepted/drafted |
|---|---|---:|---:|---:|---:|
| m3 | old build `0.3.20-524merge`, sampling, no drafter | 33.05 | 1.74 | 0.74 | — |
| m2 | old build, sampling, drafter file + tree envs (drafter was refused by the greedy gate) | 33.62 | 1.76 | 0.76 | — |
| s0 / s0b / s0c | **new build**, sampling, drafter file present, `VELTRA_EAGLE3_SAMP` unset (seed 42 / 7 / 123) | 32.70 / 33.86 / 33.08 | 1.74 / 1.75 / 1.72 | 0.74 / 0.75 / 0.72 | — |
| s1 / s1b | `VELTRA_EAGLE3_SAMP=1`, tree at the **greedy pins** (`KMAX=4`, `RTH=0.40`, `CTH=0.43`) | 33.82 / 33.15 | 1.78 / 1.76 | 0.78 / 0.76 | 633/1506, 582/1458 (41 %) |
| s3 / s3b | s1 but tighter tree for sampling (`Q4_TREE_KMAX_SAMP=3`, `_DEPTH_SAMP=3`) | 34.10 / 33.05 | 1.79 / 1.73 | 0.79 / 0.73 | 609/1332, 567/1425 |
| s4 / s4b2 / s4c | s1 but **wider** tree for sampling (`_KMAX_SAMP=6`, `_RTH_SAMP=0.30`, `_CTH_SAMP=0.35`) | **35.17 / 34.23 / 33.14** | 1.91 / 1.86 / 1.79 | 0.91 / 0.86 / 0.79 | 750/1869, 687/1842, 726/2025 (38 %) |
| s5 / s5b | wider still (`_KMAX_SAMP=10`, `_RTH_SAMP=0.22`, `_CTH_SAMP=0.22`, `_DEPTH_SAMP=7`) | 32.56 / 33.74 | 1.95 / 1.96 | 0.95 / 0.96 | 849/2844, 840/2634 (30 %) |
| s2 | s1 with `VELTRA_EAGLE3_SAMP_MTP=0` (EAGLE-3 alone, no MTP root candidates) | 31.85 | 1.56 | 0.56 | 1092/1824 (60 %) |
| g1 | new build, **greedy**, drafter + tree (regression row against m1) | 36.23 | 1.85 | 0.85 | 699/1431 (49 %) |

## 1. The drafter runs at `temp=0.7` (criterion 1)

The refusal line is gone; instead, per request:

```
[eagle3-l3] request: slot=0 prompt=45 cached=0 sampling T=0.70 -> drafter ON (VELTRA_EAGLE3_SAMP=1, MTP roots on)
...
[eagle3-l3] sampling=1 verify_passes=97 generated=256 e3_drafted=163 e3_accepted=88 accept_per_pass=1.64 draft_ms=112.5 catchup_ms=33.8 steps=199
```

## 2. Correctness (criterion 2, plus greedy regression = criterion 4)

* **Greedy bit-identical:** g1 vs m1 (old build, same config) — 12/12 runs have md5-identical token
  arrays over the full 256 tokens, and identical counters (2535 drafted, 1410 accepted, 1662 verify
  passes, EAGLE-3 699/1431). 36.23 vs 36.48 tok/s is machine noise.
* **Feature off changes nothing:** s0 vs m3 — 12/12 runs md5-identical token arrays, identical counters
  (2502 drafted / 1305 accepted / 1767 passes). The new build behaves exactly like the old one while
  `VELTRA_EAGLE3_SAMP` is unset.
* **Acceptance is exact, paired-seed evidence on the real model.** One emitted token costs exactly one
  rng draw in both arms, and every tree-arm token is drawn from a verified target row, so with correct
  acceptance the two arms stay in lockstep until the logits stop being bit-identical (a batched tree
  verify pass is not bit-identical to a single-token forward). Common prefix of the 256 generated
  tokens, reference arm (no drafter) vs tree arm, same prompt and seed:

  | prompt | s0 vs s1 (seed 42) | s0b vs s1b (seed 7) |
  |---|---|---|
  | code | 3, 3, 3 | 12, 12, 12 |
  | text | 7, 7, 7 | 3, 3, 3 |
  | math | 8, 8, 8 | 13, 13, 13 |
  | long | 26, 26, 26 | 42, 42, 42 |

  24/24 run pairs share the first token, most share 3-42 tokens. A wrong rule (accept the proposal
  unconditionally, a missing residual draw, a truncated `q`) breaks the agreement at token 1 or 2 at
  `temp=0.7` instead.
* **Algebraic check in CI:** the accept/residual step is `lb::spec_step` and `veltra-selftest` runs it 400k
  times per arm against a fixed distribution (`run_spec_step_selftest`): with `d ~ q`, the emitted histogram
  must equal `p` and the accept rate must equal `sum min(p,q)`, for a one-hot draft and two sparse-`q` shapes
  (`q` sharper and flatter than `p`). Observed max deviation 0.0009, accept rate 0.2301 / 0.2308. Deleting the
  one-hot subtraction in the residual makes 16 ids fail — verified by mutating the code, not by trusting the test.
* **Statistical check in CI:** `tests/samp_neutrality.py` compares the pooled token marginal at `temp=0.7`
  (and at `top_k=8`) with drafts on vs off over 240 seeds — one-hot copy drafts and neural drafts carrying their
  sparse `q` — with a two-sample G-test at p = 1e-4 over bucketed counts. All four arms pass (G/df 0.3-1.6
  against a limit of 1.9; the control pair of two seed blocks of the same arm sits at 0.8-2.0). Both spec arms
  must report `drafted > 0` and `accepted > 0`, because a gate that silently refuses drafts at T>0 passes every
  distribution test. The run also measures its own power and fails if it degrades: at this sample size it
  rejects 1% of all probability misplaced onto one id of the head. (The first version compared total variation
  against 4x the noise floor, which on these wide-support random-weight models accepts any bias up to ~3x the
  noise — that bound was replaced, not tightened.)
* **Refactor parity:** the acceptance rule moved into `lb::spec_step` without changing behaviour — 20 paired
  `veltra-gen` runs (both CI models, greedy and `temp=0.7`, drafts off / n-gram / neural-with-`q`, three seeds)
  are token-identical between the binary built at `8799e70` and the one with the extraction.
* The tree walk itself cannot run in CI: tree verification needs a hybrid model plus an `.e3` drafter, and the
  CI models are neither (`TREE_SELFTEST` says so since `8799e70`). Its distribution rests on the algebra above,
  the agreement check in the first bullet, and the real-model rows below.
* `ci_checks.sh build tests/ci_models` on the PC: 0 failures (greedy token-exactness checks included).

## 3. Throughput (criterion 3): it runs, the gain at `temp=0.7` is small

Paired comparison per seed and cell, wide tree (s4 family) against the drafter-free baseline (s0 family):

| seed | code | math | text | long | cell mean |
|---|---:|---:|---:|---:|---:|
| 42 | +12.1 % | +10.7 % | +0.5 % | +3.6 % | +6.8 % |
| 7 | +7.1 % | −4.4 % | +3.7 % | −1.3 % | +1.3 % |
| 123 | −0.3 % | +7.1 % | −5.8 % | −2.2 % | −0.3 % |

Over the 12 paired cells: **mean +2.6 %, median +2.1 %, 7 of 12 positive**, range −5.8 % to +12.1 %;
the mean of the cell medians goes 33.21 → 34.18 tok/s (+2.9 %). Accepted tokens per verify pass rise
1.72-1.75 → 1.79-1.91. With the tree left at the greedy pins (s1) the effect is inside the noise
(+1.1 % at seed 42, −0.7 % at seed 7, mean +0.2 %) — the greedy thresholds are too tight for sampling,
and opening them a little (`KMAX 6`, `RTH/CTH 0.30/0.35`) is what produces the gain. Opening them
further (s5: `KMAX 10`, `0.22/0.22`, depth 7) cancels out (−0.4 % at both seeds): the verify pass gets
more expensive faster than the acceptance of the extra drafts pays.

EAGLE-3 **alone** (s2, no MTP root candidates) is 2.6 % below the baseline although its own drafts are
accepted more often (60 % vs 38 %): the MTP head's root is a cheap and useful extra proposal, EAGLE-3's
own root alone is not enough. Keeping both in the tree is the default
(`VELTRA_EAGLE3_SAMP_MTP=1`).

For orientation: greedy with the same drafter is 36.2-36.5 tok/s with 49 % drafter acceptance;
sampling reaches 38-41 % acceptance, which is why the win stays far below the +5 % of greedy.

## 4. Arm B (draw the draft from the drafter's `q`, accept with `min(1, p/q)`) was not taken

A is already positive and B measured ~10 % slower than A for the MTP head on 17.12. at equal
acceptance (a sampled draft costs a more expensive pass); s2 shows the same shape from the other side.
`VELTRA_EAGLE3_SAMP_MTP=0` stays in the code as the switch that made that measurable.

## 5. Recommendation (not baked into code defaults)

The `*_SAMP` overrides default to the greedy pins, so nothing changes silently. On this box and model
the sampling config that measured best is:

```sh
VELTRA_EAGLE3_SAMP=1 VELTRA_Q4_TREE_KMAX_SAMP=6 VELTRA_Q4_TREE_RTH_SAMP=0.30 VELTRA_Q4_TREE_CTH_SAMP=0.35
```

Expect ~+3 % mean at `temp=0.7` with a wide per-cell spread, not the +5 % of greedy.

Read §7 before using this on a served launch: on the production container these same pins measured **−10 %**,
and the drafter is off in production because of it. The recommendation above is for the `veltra-gen` path.

## 6. Caveats and loose ends

* Rows s3b and s4b (first run) overlapped with another container on the NAS and are kept only as
  context; s4b2 is the clean rerun used above (identical counters to s4b, so the overlap cost ~1 %
  throughput and nothing else).
* Two delegated correctness reviews of the first commit did not complete (one child died with
  `503 no_ready_model`, the retry timed out). A review pass on the merged branch did complete on 22.12. and
  found the real trap: `VELTRA_EAGLE3_SAMP=1` without `VELTRA_MTP_SAMP>0` drafted nothing while logging
  "drafter ON" and growing the drafter's aux rows (~25 KB/token) — fixed in `64a1b67`, which also pinned the
  acceptance algebra and replaced the too-loose TV bound of the neutrality test. What remains untested by
  automation is the tree walk as a whole (needs a hybrid CI model). The correctness claim rests on the
  in-session reading of the tree verifier (`hyb_commit_path` compacts KV along the winning path, K/V slots are
  written at `start + row` while RoPE uses `start + depth`), the selftest above, and the measurements in §2.
* The +2.6 % in §3 is the best of five pin sets chosen on the same three seeds, and 12 paired cells with
  sd ≈ 5.8 % give t ≈ 1.5 — the sign of the mean is not solid at that sample size, only the size of the effect
  (single-digit percent, not the +5 % of greedy) is.
* The server flag `--eagle3-draft` was added on 2026-12-22 (main `ae6061f`), so these numbers can now
  also be produced by a served model — see §7 for what that did to production.

## 7. Production check on the server path (2026-12-22, negative)

Deployed as image `0.3.21-e3samp` (main `4864f69`) on the NAS and measured with a served four-cell bank
(code / math / text / long, 256 tokens, seeds pinned, 2 reps, greedy and `temp=0.7`), mean tok/s per arm:

| arm | greedy | temp 0.7 |
|---|---|---|
| no drafter (what stays deployed) | **31.52** | **31.03** |
| drafter + tree, wide sampling pins (§5) | 28.32 | 28.01 |
| drafter + tree, greedy bench pins | 29.36 | 30.35 |
| drafter + tree, sampling drafting off | 28.13 | 31.27 |
| drafter + tree, code default pins | 28.89 | 29.54 |
| **same pair re-measured with archived raw rows** | **28.77** | **27.86** (baseline of that block: 31.60 / 31.77) |

The last row is the pair that now exists as per-request JSON
([raw/serve-2026-12-22/](raw/serve-2026-12-22/)): production launch measured with the drafter off (31.60
greedy / 31.77 at `temp=0.7`), app updated to `--eagle3-draft` + `VELTRA_Q4_TREE=1` + the §5 pins, measured
again (28.77 / 27.86) — **−9.0 % greedy, −12.3 % sampling**, per cell −5.1 % to −22.5 %. Acceptance counters
from the same run: greedy 65 accepted of 140 drafted (0.75/pass), `temp=0.7` 78 of 184 (1.29/pass), with
160-180 ms of draft time per 256-token request. Greedy text md5 identical between the two arms; after
restoring the drafter-free compose, all four greedy cells reproduced the off rows bit-for-bit.

The tree costs 6.8-10.8 % at greedy here (and −9.7 % to +0.8 % at `temp=0.7`, one arm slightly above
the baseline) instead of paying — but **not because of the model file**. Re-running the same
container recipe with the *gen* settings (same `.e3`, same tree pins, model `qwen4-35b-a3b-q4kxl.vlt`,
`--ctx 16384`, gen ENV stack, no `config.json`) and then with the **production model file**
`qwen4-35b-a3b-q4kxl-mtpfcf16.vlt`, both as on/off pairs inside one throwaway container on port 8098:

| settings (throwaway container, port 8098) | greedy without | greedy with | sampling without | sampling with |
|---|---|---|---|---|
| `q4kxl.vlt`, ctx 16384, gen stack | 22.98 | 25.94 (+12.9 %) | 25.37 | 26.51 (+4.5 %) |
| `q4kxl-mtpfcf16.vlt`, ctx 16384, gen stack | 23.76 | 27.39 (+15.3 %) | 26.85 | 27.66 (+3.0 %) |

So the win survives the fcf16 model file; what kills it is the **production launch**. Two more arms on
production itself: a narrower, MTP-first tree (`Q4_TREE_FAST=0.95` so the tree roots at the MTP token
while its p is high, `Q4_TREE_ADAPT=1`, `KMAX 2`, `DEPTH 3`, sampling pins tighter than greedy) gave
28.23 / 29.05, and the same config at `--ctx 16384` gave 29.36 / 29.78 — against 31.06 / 30.47 for the
same launch **without** the drafter at `--ctx 16384`. Context size is not the driver either.

What is still open: the prod launch differs from the gen stack in the presets the CLI adds from
`config.json` (`--prefix-cache-mb 32`, `prompt_cache_mb 2048`, tuning) and in the ENVs the bank set
explicitly while production relies on code defaults (`VELTRA_HCW_F1..F6`, `VELTRA_HCW_MIX`,
`VELTRA_HYBRID_NG_FIRST/MATCH/EMA/KMAX/LONG_MATCH/PRE`). Those change the cost of a plain MTP pass, and
the no-drafter arm is much stronger on the prod launch (23-24 tok/s baseline in the container against
31 tok/s on prod). The drafter therefore stays off in production; the question is which of those knobs
makes plain MTP there strong enough that the tree cannot pay for its extra candidates.

Follow-up on 2026-12-22, because "then run production with the bench settings" was the obvious next ask:

| arm (production container, ctx 32768 unless stated) | greedy | temp 0.7 |
|---|---|---|
| bench ENV stack (`HCW_F1..F6`, `HCW_MIX`, `HYBRID_NG_*`, `HYBRID_KMAX`, `SCREEN1_*`, `MTP_K*`), no drafter | 30.46 | 31.60 |
| same stack **plus** the tree with the pins that won in the throwaway container | 29.09 | 29.59 |
| throwaway container, bench launch, prod file, ctx 16384, **plus** the prod presets from `config.json` | 26.16 | 26.10 |
| the G2 launch above, with an idle second container holding the same model resident | 29.08 | 30.29 |
| the G2 launch above, without that second container | 28.91 | 30.04 |
| untouched production launch (no drafter), four repeats in one day | 31.52 / 30.84 / 31.16 / 30.82 | 31.03 / 30.97 / 31.29 / 30.83 |

So the bench ENV stack is worth nothing on the production launch (within the day's spread), and with it the
tree still loses. The container's low baseline is only partly the missing presets (26.2 with them against
23.8 without); an idle second instance costs ~nothing (29.08 / 30.29 against 28.91 / 30.04, same launch).
The unmodified production launch repeats at 30.8-31.5 greedy in one day (±1 %) — the 28.9 figure first read
as a reference was itself a drafter-on arm, which is why every arm above carries its own paired reference.
The pattern holds either way: the tree costs 6-10 % on the production launch and pays only on the slower
bench launch.

Re-enabling it is one flag plus two ENVs:
`--eagle3-draft /models/qwen4_eagle3_v5_d_v32768_i2560.e3`, `VELTRA_Q4_TREE=1` (and
`VELTRA_EAGLE3_SAMP=1` for `temp > 0`).

With the flag off, the new build is bit-identical to the old image on the served path: greedy and
`temp=0.7` (seed 42, 128 tokens) both reproduce `0.3.20-524merge` exactly (md5 `9175daa4…` / `eb0451e1…`),
3.64 s / 3.58 s against 3.64 s / 3.59 s before the deploy. The acceptance counters of a drafter-on arm look
healthy (`e3_drafted=135 e3_accepted=69`, 1.05 accepted per pass) — the loss is cost per pass, not broken
acceptance.
