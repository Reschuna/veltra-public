# bench/e3 — how the EAGLE-3 rows were produced

Everything a reviewer needs to re-measure the numbers in
`benchmarks/results/eagle3-sampling-2026-12-22/SAMPLING_RESULTS.md` on a machine that has the model.

| file | what it is |
|---|---|
| `arms.sh` | the `STACK` / `TREE` / `SAMP` ENV arrays that define every row (greedy-calibrated pins) |
| `e3_rows.sh` | base rows `m0..m3` (greedy/sampling × drafter off/on), `m4/m5` = same with 4 threads/4 pins |
| `e3_samp_rows.sh` | sampling arms `s0/s1/s2` + greedy regression row `g1`; §3/§5 of the results name the `*_SAMP` pins for `s3/s4/s5` |
| `row_gen.sh` | runs inside the container: 4 prompts × 3 reps × 256 tokens through `veltra-gen`, one JSON per cell |
| `ids_{code,math,text,long}.txt` | the prompt bank as token-id lists (fixed, so rows are comparable across builds) |
| `../Dockerfile.ref` | the image the rows ran in (Release build of this tree, four binaries copied to `/usr/local/bin`) |

Run from the repo root on the model host:

```sh
docker build -t veltra:e3 -f bench/Dockerfile.ref .
IMG=veltra:e3 MODEL_DIR=/path/to/model/dir bash bench/e3/e3_samp_rows.sh
python3 benchmarks/harness/e3_row_report.py out/s1 out/s2 --ref out/s0   # means, acceptance, tok/verify-pass, prefix agreement
```

The drafter file (`qwen4_eagle3_v5_d_v32768_i2560.e3`, 37.31 MB, sha256 `cd917009…`) is expected next to
these scripts; it is a converted EAGLE-3 head, not part of this repository.

The rows in `raw/` were produced on the NAS from these scripts (`out-<name>` = `$OUT/<name>` there); the
serve-path rows of §7 are archived as means only - see `raw/README.md` and `bench/harness/e3_srv_bench.py`.
