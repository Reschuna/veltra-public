# Ryzen 7 5800X Benchmark + Non Greedy MTP & Vision integration — before/after the 524c476 update

> **Disclaimer:** the benchmarking, patches, upstream merges and this report were done by my local AI Agent (Qwen3.8-flash-next IQ3_S), 
>not by me personally; I only set the goals and reviewed the results. Sorry in advance for any errors.

## Setup

- Machine: TrueNAS SCALE Home Server, AMD Ryzen 7 5800X (8 cores / 16 threads, Zen 3, AVX2, 32 MiB L3), 62 GiB
  DDR4-3200, rest of the box idle during testing.
- Model (identical for all rows): `qwen4-35b-a3b-q4kxl.vlt`, 41.9 GB, Qwen4-35B-A3B exported with the
  repo's `python/export_qwen4_stream.py` from the Unsloth UD-Q4_K_XL GGUF.
- Greedy speed: `benchmarks/harness/speed_bench.py` via `with_server.sh` (from the 524c476 tree, so one
  identical harness for every row), 3 repetitions, greedy, `n=128`, prompt ≈ 65 / 527 / 2091 tokens;
  table shows the median.
- Quality: `benchmarks/eval_public/run_eval.py` (160 tasks, greedy). Engine in Docker; the code-task
  sandbox runs on the NAS host with the documented `systemd-run` backend (`self_test` fully green).
- All rows: `VELTRA_APEX_MEMCHECK=0` (the RAM-fit check refuses on ZFS boxes although the model is
  mmap-able). Peak RSS: `VmHWM` of the speed server / `docker stats` during the eval (GiB).

## Benchmark Rows

| row | content |
|---|---|
| **before** | our previous build: upstream `864239d` + the patches described below, with our normal settings: `veltra serve --threads 8 --ctx 32768 --apex` plus `VELTRA_MTP_SAMP=1 VELTRA_SAMP_SCREEN=1 VELTRA_ADAPT_KMAX=4` |
| **stock** | fresh upstream `524c476`, out of the box: `veltra serve <model>`, no config.json, nothing tuned |
| **CPU tuning** | same stock image, `veltra tune` run once first. Picked: 4 compute threads + 8 prefill workers, pinned to physical cores, prompt cache 1984 MiB (sweep: 44.1 / 41.3 / 40.2 GB/s at 4 / 8 / 16 threads) |
| **after** | the same patches merged into `524c476` (merge commit `2d3def6`; one trivial `ForwardOpts` conflict in `speculative.cpp`, both sides kept), run with the same settings as *before* |

## Greedy decode (tok/s, median of 3)

| row | ctx 65 | ctx 527 | ctx 2091 | pp tok/s (65/527/2091) | peak RSS speed | peak RSS eval |
|---|---:|---:|---:|---|---:|---:|
| before | 29.72 | 31.71 | 27.24 | 98.9 / 157.2 / 166.8 | 14.2 | — |
| stock 524c476 | 21.70 | 23.54 | 21.84 | 126.7 / 140.1 / 144.2 | 16.9 | 13.3 |
| stock + `veltra tune` | 30.27 | 33.53 | 29.41 | 154.7 / 184.5 / 185.7 | 15.9 | 9.2 |
| after | **31.80** | **34.20** | **29.47** | 108.0 / 165.7 / 178.3 | 14.9 | 10.7 |

(*before*: the eval-row RSS sampler was added after that run, so the value was not captured.)

## Quality — eval_public, 160 tasks, greedy

| row | total | math | code | json | long | wall |
|---|---:|---:|---:|---:|---:|---:|
| before | 99 | 39 | 24 | 3 | 33 | 1281 s |
| stock | 109 | 39 | 31 | 4 | 35 | 1592 s |
| stock + tune | 100 | 40 | 22 | 1 | 37 | 1346 s |
| after | 99 | 39 | 24 | 3 | 33 | 1200 s |

## Non-greedy decode

Same server settings as the greedy rows, but sampling: `temperature=0.7`, fixed seed, 256 max tokens,
4 prompts (write-a-function, step-by-step math, long German text, ~500-token log + question) × 3
repetitions; decode rate read from the server's own `timings` per request (12 requests per row, mean):

| row | code | math | text | long | **mean tok/s** |
|---|---:|---:|---:|---:|---:|
| stock 524c476 | 16.34 | 17.10 | 16.87 | 17.40 | **16.66** |
| before (our patches) | 30.48 | 33.99 | 28.31 | 41.51 | **33.91** |
| after (our patches on 524c476) | 34.83 | 37.19 | 29.46 | 44.46 | **36.46** |

The patches behind that (env-gated with `VELTRA_` unless noted), on top of the existing MTP /
`--adaptive-draft` machinery:

- `VELTRA_MTP_SAMP=1` — MTP drafting under sampling (upstream drafting currently runs on greedy passes only);
  source of the 16.7 → 33.9 tok/s jump. One-hot acceptance beat draft-distribution + `min(1,p/q)` by
  ~10 % (29.1 vs 26.5 tok/s, ahead in 3 of 4 cells, equal acceptance) and is what runs. Verify keeps
  `q` sparse (no dense vocab buffer per draft), adaptive depth charges flat verify costs with relaxed
  thresholds, and a `MTP_QTEMP` knob scales the draft-vs-verify temperature term.
- `VELTRA_SAMP_SCREEN=1` — sampling uses the screened head (the 4-bit screen + int8 re-rank built by
  `--screen-head`, which `--apex` enables) instead of the full int8 head (~vocab×hidden bytes per
  position) every pass. Sampling sees only survivor rows (rejected rows are −inf) — a small distortion
  around the rejected mass: 40 same-seed prompt pairs with vs without the flag, 40/40 identical texts.
  Greedy output stays bit-identical to `--mtp 0`.
- `VELTRA_ADAPT_KMAX=4` — this one is upstream's own knob (default 14); our deployment just sets it to 4.
  Unbounded, the adaptive logic drafts into long, expensive chains. Paired: +3–5 tok/s.
- Converter `--mtp-fc f16` — store the MTP fusion projections (`fc_emb`/`fc_hid`) as f16 instead of n4
  (rel. MSE 0.22 → 0): +3–4 acceptance points on two quantizations, greedy still bit-identical. Our
  daily-driver file uses it; bench rows use the plain export so all rows share one model file.
- `linear_forward` f16 row chunking (~4 rows per task instead of one atomic task per row): the 2048
  atomic increments on the MTP fc projections cost milliseconds per pass.
- Deployment runs `--apex` (top-5 routing) — changes answers vs native top-8, kept for the decode
  gain; likely why the *before* / *after* eval rows score 99 vs stock 109/100. Noise reference: the
  same stock binary scores 109 at 8 threads and 100 at 4 threads, so <~10 tasks on this set is noise.

## Vision

Native Qwen4 vision encoder inside the engine (no external vision server): a ViT — patch embedding, 27
transformer blocks, M-RoPE positions, 2×2 merger — with weights re-exported byte-identically from the
`mmproj` GGUF into a `*.visual.vlt` sidecar next to the model (`export_qwen4_visual.py`, 334 `vis.*`
tensors + metadata). The sidecar is auto-detected by the model stem (`VELTRA_VISION_SIDECAR` overrides)
and lazy-loaded on the first image, ~0.9 GiB. Requests use OpenAI `image_url` data URIs; the server
inserts `<|vision_start|><|image_pad|><|vision_end|>` and overlays the image embeddings at the
`image_pad` positions during prefill. Batch mode rejects images. `veltra-vision-probe` encodes one
image from the sidecar — that was the parity harness against PyTorch stats.

Encoder kernels (AVX2/FMA, llama.cpp-style): register-blocked GEMM, `[M/16][K][16]` panel-packed
weights (TLB fix), head-major QKV planes, QK^T and PV as panel GEMMs, AVX2 softmax, `exp256`-based
vectorized gelu, L2-guarded T-chunked GEMM, attention tasks split by (q-chunk, head). Measured on this
5800X with the *after* build:

| image | vision tokens | encoder | request wall (incl. a 64-token answer) |
|---|---:|---:|---:|
| 448×448 | 196 | 0.89 s | 8.3 s |
| 896×896 | 784 | 4.82 s | 14.1 s |

The first working (scalar) encoder took 147.9 s for 896² here — the kernel work is worth ~30×. Two
reader-side bugs cost more time than the kernels: GGUF tensor dims are the reversed PyTorch shapes
(flat memory is `[out][in]` row-major → patch-conv weights must be transposed to `[kh][kw][c][out]` at
load), and f32/bf16 tensors must be reinterpreted byte-wise on export, not numerically converted.

Gotcha: `engine/http.h` caps the request body at **1 MiB** (HTTP 413) — upstream stock, present in
`524c476`, we never touched `http.h`. A photographic 896² PNG (~1.5 MB base64) is refused, a synthetic
smooth-gradient one (193 KB) passes; real photos at 896² need JPEG/downscale or a higher cap on
`/v1/chat/completions`.