# Raw rows (veltra-gen JSON, one file per prompt x rep)

Naming: `out-<row>`, configs are described in ../SAMPLING_RESULTS.md. Same model, `temp=0.7`, `n=256`,
`DG_WARM=1`, 3 reps. Seed per row:

| dir | drafter | tree thresholds | seed |
|---|---|---|---|
| `out-m1` `out-m2` `out-m3` | old build `0.3.20-524merge` (greedy / refused-under-sampling / none) | greedy pins | m1 greedy, m2/m3 seed 42 |
| `out-s0` `out-s0b` `out-s0c` | file present, `VELTRA_EAGLE3_SAMP` unset | — | 42 / 7 / 123 |
| `out-s1` `out-s1b` | `VELTRA_EAGLE3_SAMP=1` | greedy pins (`KMAX 4`, `RTH 0.40`, `CTH 0.43`) | 42 / 7 |
| `out-s3` `out-s3b` | `VELTRA_EAGLE3_SAMP=1` | `Q4_TREE_KMAX_SAMP=3`, `_DEPTH_SAMP=3` | 42 / 7 |
| `out-s4` `out-s4b` `out-s4b2` `out-s4c` | `VELTRA_EAGLE3_SAMP=1` | `Q4_TREE_KMAX_SAMP=6`, `_RTH_SAMP=0.30`, `_CTH_SAMP=0.35` | 42 / 7 / 7 / 123 |
| `out-s5` `out-s5b` | `VELTRA_EAGLE3_SAMP=1` | `KMAX_SAMP=10`, `RTH_SAMP=0.22`, `CTH_SAMP=0.22`, `DEPTH_SAMP=7` | 42 / 7 |
| `out-s2` | `VELTRA_EAGLE3_SAMP=1`, `VELTRA_EAGLE3_SAMP_MTP=0` | greedy pins | 42 |
| `out-g1` | new build, greedy (`temp=0`), drafter + tree | greedy pins | greedy (no seed) |

`s4b` overlapped with another container on the NAS (contaminated, kept for completeness); `s4b2` is the
clean rerun used in the tables.

Serve-path rows (the prod-launch comparison in SAMPLING_RESULTS.md §7) are archived as means only: they were
measured through `veltra-server` on the production host and their per-cell JSON was cleaned off the NAS with
the test containers. Reproduce them with `bench/harness/e3_srv_bench.py <port> <reps>` against a launch built
from this tree (the gen-path rows above come from `bench/e3/e3_rows.sh` / `e3_samp_rows.sh`), with `--eagle3-draft <path>` plus the ENV pins from §5 in the serve command. The harness also
prints the 128-token probe line, which pins the launch's output md5 across arms.
