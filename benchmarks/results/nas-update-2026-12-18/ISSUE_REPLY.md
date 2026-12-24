Ran the EAGLE-3 drafter on the 5800X. Drafter SHA-256 verified (`cd917009...ec3d`), build = `524c476` + our patches merged, `veltra-gen --ctx 16384 --apex --moe-k 5 --adaptive-draft --mtp 1 --mtp-k 1 --eagle3-draft ...`, README v5 env stack with the pins adapted to this box (physical cores, 8 prefill workers), `DG_WARM=1`, 4 fixed prompts x 3 reps at n=256, median per prompt, mean across prompts. Model = the same UD-Q4_K_XL `.vlt` as in the report.

| config | mean tok/s | code | math | text | long |
|---|---:|---:|---:|---:|---:|
| v5 env stack, adaptive-draft MTP, 8T, **no drafter** | 34.70 | 42.99 | 35.63 | 27.26 | 32.94 |
| **+ EAGLE-3 v5_bigft + Q4_TREE, 8T, greedy** | **36.48** | 44.50 | 40.37 | 27.41 | 33.63 |
| EAGLE-3 + tree env + our sampling patches, T=0.7 | 33.62 | 37.69 | 39.71 | 25.69 | 31.41 |
| same without tree/EAGLE-3 env, sampling patches, T=0.7 | 33.05 | 38.10 | 38.58 | 25.25 | 30.27 |
| 4 compute threads + 8 prefill workers + EAGLE-3, greedy | 34.62 | 40.12 | 38.30 | 27.27 | 32.78 |
| 4 compute threads + 8 prefill workers, no drafter, greedy | 33.49 | 39.69 | 37.39 | 26.94 | 31.43 |

What transfers and what does not:
- The drafter works on Zen 3 + DDR4-3200 + UD-Q4_K_XL: **+5 %** greedy decode (34.70 -> 36.48), acceptance 699/1431 drafted (49 %). Smaller than your +10 % on de-1.
- The 4T/8P split you suggested is slightly **worse than plain 8T** for decode here (34.62 vs 36.48 with drafter; 4T without drafter: 33.49, so the drafter is +3.4 % at 4T and +5.1 % at 8T) - this box has more bandwidth per thread than the de-1, the tuner's 4T pick wins on prefill/pp, not tg.
- One L3 guess from your list holds, the other does not: de-1's 3900 has 2 CCDs x 32 MiB L3 (not one 64 MiB), and the drafter is 37.31 MB, so it does not fit an L3 slice on either machine. On this 5800X (single CCD, 32 MiB L3, ~44 GB/s) the win is smaller than on de-1 - consistent with the drafter streaming from DRAM here too, just faster.
- Note on comparability: the gen-path rows above (34.7-36.5 greedy) and the server rows in the report (`after`: 29.5-34.2 greedy) use different prompt sets and harnesses; the like-for-like statement I can make is internal to this table: drafter = +5.1 % at 8T, +3.4 % at 4T.
- The v5 env stack on the SERVER, same image/prompts as the report's `after` row: greedy decode 32.87/34.64/33.13 at ctx 65/527/2091 (vs 31.80/34.20/29.47 without) and pp 139.5/187.7/187.7 (vs 108.0/165.7/178.3) - the envs help mainly at long context and prefill. Under sampling they cost ~6 %: 34.24 vs 36.46 tok/s mean. Production keeps them off for now.
- Under sampling (`temp=0.7`) the EAGLE-3 path is still bypassed by the greedy gate, so `m2 ~= m3`: the drafter is dead weight at temperature today, our sampling patches carry the drafts instead (~33 tok/s). Making the tree verifier sampling-aware (same one-hot `min(1, p/q)` + residual `(p-1_{x_d})+` rule) would be the next step on our side.

One correction to my report: `VELTRA_ADAPT_KMAX` is an upstream knob (default 14) that we merely set to 4 - it was listed among our patches by mistake. The sampling trio is `VELTRA_MTP_SAMP` / `VELTRA_SAMP_SCREEN` / `MTP_QTEMP`.

Math check you asked about: yes - on rejection the residual is exactly `(p - 1_{x_d})+` renormalized (one-hot: zero out `x_d`, re-sum, sample); with `MTP_SAMP=2` the sparse `q` gives `max(p-q,0)`. Accept is `u < min(1, p(x_d)/q(x_d))`.

PRs opened (all rebased on current upstream tip `a2f8f29`, each built + `tests/ci_checks.sh` green):

- #11 - chunked f16 rows for the fused linear kernels
- #12 - `--mtp-fc f16`
- #13 - MTP under sampling (A/B modes) + screened head for sampling
- #14 - `VELTRA_BODY_MB` knob for the inference body limit
- #15 - complete Qwen4 vision path
