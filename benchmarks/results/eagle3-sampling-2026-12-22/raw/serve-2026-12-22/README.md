# Serve-path rows, 2026-12-22 (production container, raw rows)

The pair behind §7 of `SAMPLING_RESULTS.md`, measured on the production app (`veltra-qwen4`, image
`veltra:0.3.21-e3samp`, `--ctx 32768`, 8 threads, APEX + MTP on) with
`bench/harness/e3_srv_bench.py 8082 2 <out_dir>`. One JSON per request: cell, temperature, rep, seed 42,
`max_tokens` 256, completion tokens, wall time, tok/s and the md5 of the generated text. `bank.log` holds
both runs' per-request output plus the drafter counters from the container log.

| arm | what changed |
|---|---|
| `off/` | production as deployed: no `--eagle3-draft`, `VELTRA_Q4_TREE` unset |
| `on/` | `--eagle3-draft /models/qwen4_eagle3_v5_d_v32768_i2560.e3`, `VELTRA_Q4_TREE=1`, `VELTRA_EAGLE3_SAMP=1` and the wide sampling pins of §5 (`Q4_TREE_KMAX_SAMP=6`, `_RTH_SAMP=0.30`, `_CTH_SAMP=0.35`) |

Two app updates (off → on), each measured after the app reached RUNNING with a warm-up request in between.

| cell | temp | off tok/s | on tok/s | delta |
|---|---:|---:|---:|---:|
| code | 0 | 34.90 | 30.28 | −13.2 % |
| math | 0 | 34.56 | 32.30 | −6.5 % |
| text | 0 | 32.49 | 30.82 | −5.1 % |
| long | 0 | 24.47 | 21.67 | −11.5 % |
| **mean greedy** | | **31.60** | **28.77** | **−9.0 %** |
| code | 0.7 | 33.36 | 27.02 | −19.0 % |
| math | 0.7 | 35.46 | 27.48 | −22.5 % |
| text | 0.7 | 33.04 | 31.85 | −3.6 % |
| long | 0.7 | 25.20 | 25.08 | −0.5 % |
| **mean temp 0.7** | | **31.77** | **27.86** | **−12.3 %** |

Drafter counters (one request of each temperature, from the container log): greedy
`e3_drafted=140 e3_accepted=65` (0.75 per verify pass), `temp=0.7` `e3_drafted=184 e3_accepted=78`
(1.29 per pass), with 160-180 ms of draft time per 256-token request. The acceptance is healthy - the loss
is in what the extra candidates cost, not in the drafter proposing junk.

Greedy text stays bit-identical between the arms (`code` cell md5 `2aacfc0a…` in both); at `temp=0.7` the
texts differ (`e4b60696…` vs `10a3aadc…`) because the rng advances per visited tree node — the marginal is
unchanged, the stream is not.

Earlier serve arms of §7 (greedy bench pins, sampling drafting off, code default pins, narrow MTP-first tree)
are archived as means only: their per-cell JSON was cleaned off the bench host before this pair existed.
