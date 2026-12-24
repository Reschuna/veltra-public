# EAGLE-3 v5_bigft on the Ryzen 7 5800X (NAS), 2026-12-20

Model: qwen4-35b-a3b-q4kxl.vlt (UD-Q4_K_XL .vlt, 41.9 GB). Drafter: qwen4_eagle3_v5_d_v32768_i2560.e3,
SHA-256 cd917009...ec3d verified. Build: merged tree (upstream 524c476 + our patches), image veltra:0.3.20-524merge.
Method: veltra-gen, ctx 16384, --apex --moe-k 5 --adaptive-draft --mtp 1 --mtp-k 1, DG_WARM=1,
4 prompts (code/math/de-text/log-summarise), n=256, 3 reps, median per prompt, mean across prompts.
Env = README v5_lossless stack with 5800X pins (physical cores 0-7, prefill workers 8).

| row | config | mean tok/s | code | math | text | long |
|---|---|---:|---:|---:|---:|---:|
| m0 | v5 env stack, adaptive-draft MTP, 8T, no drafter | 34.70 | 42.99 | 35.63 | 27.26 | 32.94 |
| m1 | + EAGLE-3 v5_bigft + Q4_TREE, 8T, greedy | 36.48 | 44.50 | 40.37 | 27.41 | 33.63 |
| m4 | 4 compute threads + 8 prefill workers + EAGLE-3, greedy | 34.62 | 40.12 | 38.30 | 27.27 | 32.78 |
| m2 | EAGLE-3 flags + tree env + our sampling (T=0.7, seed 42) | 33.62 | 37.69 | 39.71 | 25.69 | 31.41 |
| m3 | same without tree/eagle3 env, our sampling (T=0.7) | 33.05 | 38.10 | 38.58 | 25.25 | 30.27 |
| m5 | 4T, no drafter (control) | 33.49 | 40.46 | 33.98 | 27.08 | 32.47 |

Findings:
- EAGLE-3 transfers to Zen 3 + DDR4-3200 + UD-Q4_K_XL: +5% greedy decode (34.70 -> 36.48 at 8T);
  acceptance 699/1431 drafted (49%), 0.49 accepted tokens/step.
- Methodology note: the gen-path numbers here are not directly comparable to the server rows in
  REPORT.md. Like-for-like follow-up (same server, image mods-2d3def6, same prompts/reps as the
  `after` row, v5 envs ON, no tree/eagle): greedy 32.87/34.64/33.13 at ctx 65/527/2091 (after row:
  31.80/34.20/29.47), pp 139.5/187.7/187.7 (after: 108.0/165.7/178.3); sampling mean 34.24
  (after: 36.46). Envs: +long-ctx greedy and pp, -6% sampling. Rows: out-mods-v5, out-samp-mods-v5.
- The 4T/8P tuned split is slightly slower than 8T for decode on this box (34.62 vs 36.48 with drafter).
- The EAGLE-3 path is still greedy-gated (speculative.cpp: if eagle3_draft && greedy && top_p>=1 && top_k<=0);
  with T=0.7 it is bypassed and the MTP-sampling patches carry the drafts (m2 ~= m3, both ~33).
- Under sampling the v5 HCW/hybrid env stack is slightly negative vs our old config on the server
  (33.0-33.6 vs 36.46) - the hybrid thresholds appear greedy-calibrated.
