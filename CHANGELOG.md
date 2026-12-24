# Changelog

## Unreleased: thinking models deliver `reasoning_content`

- The OpenAI-compatible server splits the `<think>…</think>` block of thinking templates (Qwen3, Qwen3.5/3.6, Qwen4, Granite; `--thinking 1`, the default) out of the answer: streaming carries it in `delta.reasoning_content`, the JSON reply in `message.reasoning_content`, and `content` holds only the answer. Clients that render reasoning separately show a thinking block instead of raw tag text.
- `completion_tokens` and `finish_reason` are unchanged (they count every token); `x_telemetry` and `timings` additionally report `thinking_tokens`. New flag `--reasoning-split [0|1]` (default `1`; `0` = legacy: everything stays in `content`). `--thinking 0` and templates without a think block are byte-identical to before.
- Return path: an assistant message may carry `reasoning_content` (or `reasoning`/`reasoning_text`); the Qwen template feeds it back into the think block of the prompt, so the model keeps its own reasoning in context.
- Fixed on the real model (Qwen4-35B-A3B, NAS): the split did nothing there — every token landed in `reasoning_content` and `content` stayed empty (`thinking_tokens 317 == completion_tokens 317`). These models carry the think tags as added (special) tokens and the engine detokenizes with special tokens skipped, so the closing tag never reached the text layer and the block opened by the prompt stayed open forever. The server now restores the tag text from the token id its callback carries (single-id tags only; a model that encodes the tag as plain text already has it in the text). Measured after the fix, same request: 107 thinking tokens of 324, answer in `content` — the same boundary llama.cpp produces for the same prompt.
- Fixed in the same pass: with the split active, `finish_text()` discarded the text the stop filter released at end of generation, i.e. the last `len(stop)-1` characters of every reply that used a stop string (A/B on the model: any 8-character stop cost exactly 7 characters). It now goes through the splitter, which also covers a tag sitting exactly on that boundary.
- Unit tests for the splitter and the template mapping run in `veltra-selftest` (tags across chunk boundaries, UTF-8 splits, unterminated blocks at `max_tokens`, archs without think blocks, think-like text in user messages untouched); `tests/ci_checks.sh` reports them as their own line.

## Unreleased: EAGLE-3 drafting under temperature sampling (`VELTRA_EAGLE3_SAMP`)

- The L3 EAGLE-3 drafter (`--eagle3-draft`) was refused on sampling requests (`greedy && top_p>=1 && top_k<=0`), so at `temp > 0` the MTP head carried the drafts alone. With `VELTRA_EAGLE3_SAMP=1` the drafter proposes there too, and the `VELTRA_Q4_TREE` walk follows the *drawn* target token instead of the row's argmax: every emitted token is a fresh draw from a verified target row (the tree path to a node is the committed prefix), which is the one-hot speculative rule on a tree — the output marginal stays plain sampling, the text is not identical to a draft-free run at the same seed because the rng advances per visited node. Greedy paths are untouched. `VELTRA_EAGLE3_SAMP_MTP=0` runs EAGLE-3 alone instead of keeping the MTP root candidates. The greedy-calibrated pruning pins get sampling overrides (`VELTRA_Q4_TREE_RTH_SAMP` / `_CTH_SAMP` / `_KMAX_SAMP` / …, `VELTRA_EAGLE3_STOP_SAMP` / `_CUM_SAMP`).
- The acceptance rule is now one function (`lb::spec_step`) and `veltra-selftest` pins its algebra without a model: draw `d ~ q`, apply the step 400k times, require the emitted histogram to equal `p` and the accept rate to equal `sum min(p, q)` (one-hot draft, plus `q` sharper and flatter than `p`). New CI check `tests/samp_neutrality.py` covers the same rule end to end at `temp 0.7` and `top_k=8` with a two-sample G-test at p = 1e-4, a control pair of two seed blocks of the reference arm, and a measured power statement (it rejects 1 % of all probability misplaced onto one head id at 240 seeds x 112 tokens, and fails the run if that degrades). Both spec arms must also show `drafted > 0` and `accepted > 0` — a gate that quietly refuses drafts at `temp > 0` passes every distribution test.
- Fixed the trap the review found: `VELTRA_EAGLE3_SAMP=1` without `VELTRA_MTP_SAMP > 0` drafted nothing (the verify pass needs an active MTP head at `temp > 0`) while logging `drafter ON` and growing the drafter's per-slot aux rows, ~25 KB per token. The gate now requires the hybrid model and an active MTP head and prints what is missing. `TREE_SELFTEST` on a non-hybrid model aborted with `hyb_commit_path: invalid n_keep`; it now reports that the hook needs the Q4 verifier and skips.
- Measured on Qwen4-35B-A3B (NAS, `temp=0.7`, three seeds, four prompt cells): with the greedy tree pins the effect is inside the spread; with a wider sampling tree (`VELTRA_Q4_TREE_KMAX_SAMP=6`, `_RTH_SAMP=0.30`, `_CTH_SAMP=0.35`) +2.6 % mean over the 12 paired cells, and greedy rows stay bit-identical. Data: [benchmarks/results/eagle3-sampling-2026-12-22/SAMPLING_RESULTS.md](benchmarks/results/eagle3-sampling-2026-12-22/SAMPLING_RESULTS.md).
- `--eagle3-draft FILE` now exists on the server too (`veltra-server`, and `veltra serve` forwards it): before it was a `veltra-gen` flag only, a served model could not use the L3 drafter at all. Server-wide by design — no request field, because a client must not pick a file path — and the path is checked at startup so a typo fails loudly instead of running without the drafter. `/api/engine-info` reports `eagle3_draft`.
- Measured on the served path (NAS, 2026-12-22, four-cell bank): the tree is **negative** on the `-mtpfcf16` model file — 31.52 tok/s greedy and 31.03 at `temp=0.7` without the drafter, against 28.1-29.4 / 28.0-31.3 with it across five pin settings (a narrow MTP-first tree: 28.23 / 29.05). In a throwaway container with the bench launch settings the same flag on the **same** model file paid (+15.3 % greedy, +3.0 % sampling), so the loss belongs to the served launch configuration, not to the model or the context size (the narrow tree still lost at `--ctx 16384`: 29.36 / 29.78 against 31.06 / 30.47 without the drafter). With the flag off the new build is bit-identical to the old image for greedy *and* sampled requests. Table and both paired arms: [SAMPLING_RESULTS.md §7](benchmarks/results/eagle3-sampling-2026-12-22/SAMPLING_RESULTS.md).

## Unreleased: community pull requests #11 to #16

- MTP drafting under sampling (`VELTRA_MTP_SAMP`) and a screened head under sampling (`VELTRA_SAMP_SCREEN`), both off by default (#13, @Reschuna). Fixed while merging: the draft distribution is now stored completely, otherwise the output distribution was biased.
- Experimental Qwen4 image input through a `*.visual.vlt` sidecar (#15, @Reschuna). Fixed while merging: a heap buffer overflow in the image resize, plus limits on image size and count.
- `VELTRA_BODY_MB` (#14), `--mtp-fc f16` for the Qwen4 converter (#12) and row chunking for f16 `linear_forward` (#11), all by @Reschuna.
- Fixed a use-after-scope in the hybrid prefix cache snapshot (#16, @YacineSot).

## Unreleased: `veltra_v5_lossless` (Qwen4-35B-A3B 38.48 tok/s) & `de-1` benchmarks

- **Qwen4-35B-A3B `veltra_v5_lossless`:** Ported L3-resident EAGLE-3 drafter (`--eagle3-draft`), tree-aware DeltaNet/PLE/Attention/QSA verifier (`VELTRA_Q4_TREE`), parallel 2-level `lm_head` screening, wide-batch AVX2 nibble kernels (`NIB_WIDE`), fused `quant_ts`, `HCW_F1..F6` fusions, and `v7B` grouped-head attention (`38.48 tok/s` mean / `57.34` edit / `33.73` long_ctx, `14/14` bit-exact MD5 parity vs `8.77-12.74 tok/s` `llama.cpp`).
- **Benchmarks & Charts:** Added [benchmarks/de1_results.json](benchmarks/de1_results.json), [scripts/generate_charts.py](scripts/generate_charts.py), and 300-DPI PNG charts in `docs/charts/`.

## 0.3.x: easier to use, honestly documented

**New: the `veltra` command grows into a complete front end** ([docs/SETUP.md](docs/SETUP.md))
- `veltra convert <hf_dir> -o model.vlt`: Hugging Face checkpoint to `.vlt` for Qwen3 (built in), Qwen3-30B-A3B and Qwen3.6-35B-A3B (Python converters, chosen from `model_type`), with a dependency check, a free-disk
  check, progress, and verification of the output ([docs/CONVERSION.md](docs/CONVERSION.md)).
- `veltra run|serve [MODEL] [--verbose]`: the model can be a positional argument; `--verbose` prints the machine, the model family, the defaults added and the full command line.
- `veltra tune --json` prints the profile; `veltra tune --help`. The tuner now also reports the transparent-huge-page mode ([docs/CPU_TUNING.md](docs/CPU_TUNING.md)).
- Model-aware defaults: Qwen3.6 (hybrid MoE with an MTP block) starts with `--mtp 1 --mtp-k 6`, and with `--apex-exact` also `--moe-k 8` (native top-8 routing). Explicit flags always win.
- RAM fit check before start-up ("will page" / "tight").
- Version string is now 0.3.0, matching the release notes.
- **Qwen4-35B-A3B** (issue #5): the `qwen4` architecture (4-stream gated residual, PLE n-gram table, sparse attention, DeltaNet, MTP block), `veltra convert` for `model_type qwen4_moe`
  (`python/export_qwen4_stream.py`; a 1-layer run is byte-identical to the development build's file, the full conversion was not run for this release; `-- --max-layers N` is a debug switch), and `docs/qwen4_35b_contract.md`.
- `VELTRA_OUTL=c` sparse outlier residual in the AVX2 nibble kernel (default off; `veltra run` sets 5 for Qwen4), `QPAD`.
- `--adaptive-draft` (MTP draft length per pass: early stop / deep push up to 14), `VELTRA_ADAPT_NGRAM`, `VELTRA_ADAPT_*`, `VELTRA_MTP_MCOST_Q4`, `--profile-drafter`.
- Continuous batching for hybrid models (`--batch-sched N`, default off), batched f16 DeltaNet state, bit-exact decode speed-ups.
- Model-aware defaults for Qwen4, and `--adaptive-draft` for Qwen4 and for Qwen3.6 except with `--apex-exact` (5% slower there); environment variables that are already set (`VELTRA_*` or `LB_*`) are never overridden.

**Fixed**
- `VELTRA_PIN` ranges such as `0-11` were read as CPU 0 (every thread on one core); they are now expanded.
- `python/grid_lbt.py` was missing, so `nibble_lbt.py` and with it the Qwen3-30B-A3B and Qwen3.6 converters stopped with `ModuleNotFoundError`.
- The converter dependency list: the MoE converters need `numpy` and `torch` (not the `safetensors` package); the Qwen3.6 converter no longer needs the POSIX-only `resource` module (it only logged peak memory), so native Windows is no longer blocked by it; not yet run on Windows.

**Docs**
- New: [docs/SETUP.md](docs/SETUP.md), [docs/CONFIG.md](docs/CONFIG.md), [docs/CPU_TUNING.md](docs/CPU_TUNING.md), [docs/CONVERSION.md](docs/CONVERSION.md), [TODO_PORT_TO_PUBLIC.md](TODO_PORT_TO_PUBLIC.md).
- README: quickstart, "How to run Qwen3.6-35B-A3B and Qwen4-35B-A3B" (issue #5), a hardware table, Qwen4 numbers labelled R&D, "lossless" always stated relative to something.
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md): stable results separated from R&D; new 162-real-task comparison with llama.cpp (2.99x top-8, 3.38x top-5, equal pass rates); harness in `benchmarks/tasktest/`.

**Correction to 0.3.0:** the notes below name `NIB_MULTI=16`, `IQ3_IDX=2`, `QPAD` and `OUTL=5` as engine upgrades and give Qwen4-35B-A3B results. When 0.3.0 was published none of these names existed in this source tree and
the `qwen4` architecture could not be loaded by it. `QPAD`, `OUTL`, `IQ3_IDX` (compile-time, opt-in) and `qwen4` are now in the tree; `NIB_MULTI` is not. The Qwen4 numbers are R&D numbers that were not re-measured
([TODO_PORT_TO_PUBLIC.md](TODO_PORT_TO_PUBLIC.md)). Measured on this tree, `--adaptive-draft` reproduces the non-drafting output exactly on both models but is not faster on Qwen3.6 in exact mode ([docs/BENCHMARKS.md](docs/BENCHMARKS.md)).

## 0.3.0: APEX (Hybrid DeltaNet + MoE — Qwen3.6-35B & Qwen4-35B)

**Headline verified results (AMD Ryzen 9 3900, 12c/24t, DDR4-2666, CPU-only, 3-rep median):**
- **`Qwen3.6-35B-A3B` (`--apex` Top-5 + MTP-k=6):** **52.16 tok/s avg / 58.38 tok/s peak** (`59.28 tok/s` live HTTP burst; **4.19×** vs `llama.cpp` `12.44 tok/s`), `pp512 = 188.07 tok/s` (**1.91×**), Peak RSS `7.47 GB` (**-38%**), REAL chat `39.55 tok/s`, `wiki.test.raw` 16×512 PPL `9.5453` (`6/6` bit-exact parity vs `--apex --mtp 0`).
- **`Qwen3.6-35B-A3B` (`--apex --moe-k 6` + MTP-k=6):** **48.08 tok/s avg / 54.32 tok/s peak** (**3.86×**), `pp512 = 176.57 tok/s`, Peak RSS `7.96 GB`, REAL chat `40.52 tok/s`, PPL `9.5338`.
- **`Qwen3.6-35B-A3B` (Native Top-8 `--apex-exact --moe-k 8` + MTP-k=6):** **44.74 tok/s avg / 49.68 tok/s peak** (**3.60×**), `pp512 = 155.69 tok/s` (**1.58×**), Peak RSS `8.66 GB`, REAL chat `35.74 tok/s`, PPL `8.7787` (**6/6** bit-exact parity vs `--mtp 0`).
- **`Qwen4-35B-A3B` Heavy Class (`37.54 GB`):** **32.88 tok/s** single-stream (`T=1`, 9 pinned cores) and **67.7 tok/s live / 74.9 tok/s offline** 16-stream batched decode (`68.86 tok/s` at 8 streams).

**Engine & Kernels:**
- Native Multi-Token Prediction (`--mtp 1 --mtp-k 6`) with L3-resident draft screening (`MTP_SCREEN_V=32768`), `QPAD`, parallel plane-2 prep, `NIB_MULTI=16` fused nibble MoE, and `IQ3_IDX=2` AVX2 kernels.
- Batched `f16` DeltaNet state (`VELTRA_DN_F16=1`) with batch-aware non-temporal stores (`VELTRA_DN_NT`) and `OUTL=5` sparse outlier residuals for `Qwen4-35B-A3B`.

**Transparency:**
- `--apex` (top-5 experts with `rc3_nrm=6` top-6 renormalization) and `--apex --moe-k 6` (top-6 experts) reduce active experts below native top-8 and **are not lossless** relative to native top-8 (`wiki.test.raw` PPL `9.5453` / `9.5338` vs `8.7787` native top-8 and `8.0049` `llama.cpp`).

## 0.2.0: APEX (release candidate)

**New: APEX presets for Qwen3-30B-A3B** ([docs/APEX.md](docs/APEX.md)).
- `--apex`: the fastest measured setting.  **Changes answers**, like
  `--pareto-max`: top 5 instead of 8 routed experts per token (kept experts use the router weights of the top 6), EAGLE-3 drafts with a
  screened draft output layer, diff-tracking copy drafts. Internal quality run: 148 of 160 tasks (`--pareto-max`: 147).
- `--apex-exact`: lossless speed-up of `--pareto-max`: the same greedy tokens, faster through EAGLE-3 drafts.
- `--apex-eagle FILE`, `--apex-tune`, `--apex-dtc 0|1`, `veltra-gen --apex-info`.
- EAGLE-3 drafter: `scripts/eagle_convert.py` converts the published MIT-licensed head (pinned revision). No drafter weights are shipped.

**Engine**
- Expert pipeline without a barrier between gate/up and down projections (FLOW), padded thread-pool control words, batched router passes in
  verify passes, a pre-scaled Q2_K kernel (bit-identical; new self-test), adaptive prompt-lookup chains with one shared screened head scan
  per verify pass.
- Per-machine verify-cost timing table: measured on the first greedy answer (about 1.5 s), cached in the data folder, updated while
  running; built-in fallback. It is a timing table, not a model calibration.
- Hybrid DeltaNet models: a rejected speculative draft now rolls the recurrent state back in one pass (read the committed buffer, write the new one)
  instead of copying the whole state first. Identical output (checked on greedy `--mtp 1` answers and in the self-test); about 5% faster on Qwen3.6-35B-A3B with `--apex --mtp 1`.
- Prompt cache for hybrid DeltaNet models: a request that extends the previous prompt of its conversation reads only the new tokens (about 10x less
  prefill per agent step on Qwen3.6-35B-A3B, identical answers; `VELTRA_PREFIX_CACHE=0` turns it off, see docs/ENGINE.md).
- APEX thread default: physical cores, performance cores only on Intel hybrid CPUs, no pinning; `--threads` wins.
- Free-RAM check before an APEX model is loaded (`VELTRA_APEX_MEMCHECK=0` skips it).
- Runtime ISA dispatch also in the drafter: CPUs without AVX2 fall back to plain code instead of stopping.
- Windows: `scripts/zig*.cmd` wrappers for the zig toolchain file; the core library links `ws2_32`, `shell32` and `psapi`.

**Not included** (research code that stayed out of the release): profilers and per-pass traces, the KL probe, bench modes, bulk
verification of long copy drafts, verify-pass expert caps, union-aware routing, hot draft-head blocks, a sparse drafter MLP, splice and
target gates, an expected-value stop rule.

**Known limits**
- Measured on one desktop only (Ryzen 9 3900, DDR4, 8 threads); laptop and ARM numbers are not measured.
- The CPU fallback without AVX2 is compiled and reviewed, but was not run on such a CPU.
- The 160-task quality figure comes from the research build; the release build was checked for identical tokens, not re-scored.

## 0.1.0
First public release: CPU engine, OpenAI-compatible server, Windows desktop app, `--pareto-max` (beta).
