Matches Lloyd@25 on Track B (median rel_mse -0.008%) in 6.89 s and 1.0 epoch on one T4, against 2,303 s and 25 epochs for Lloyd@25 on the same GPU.

## Result (Track B, attached notebook, version 3 output)

`harness.evaluate` on Track B, 3 runs (seeds 1000-1002), one T4:

| | seed 1000 | seed 1001 | seed 1002 | median |
|---|---|---|---|---|
| time of fit() | 6.80 s | 6.89 s | 6.97 s | **6.89 s** |
| epochs | 1.000 | 1.000 | 1.000 | **1.000** |
| rel_mse | -0.008% | +0.069% | -0.033% | **-0.008%** |

Track B was built with the kit's own `prepare_data.py` in my public notebook `kmeans-race-prep` (Lloyd@25 reference: test MSE 0.34163, 2,303 s per run on a T4). Results move between sessions because float atomics change the EMA path: the same code gave 3-seed medians of -0.008% (dev session), +0.021% (notebook version 2) and -0.008% (version 3), with the worst seed at +0.069%. Peak GPU memory in the notebook process: 8.8 GiB (harness data included).

## Method

This is e-means as the paper describes it (arXiv:2611.09501), written by hand without its code: each centroid is a running sum S and count N, both decayed every batch (`S <- (1-a)S + a*s`, `N <- (1-a)N + a*n`, `C = S/N`); batch size and starting step a0 from the paper's Table 2 laws (the "knee / 8" batch law, constant 0.0044, not rounded to a power of two: B = 46,722); cosine decay of a to `0.1*a0`; dead clusters revived by splitting the largest ones; the output is the paper's last-epoch mean. What I changed:

1. **Every vector is read exactly once.** `stream.sample(n)` returns all n vectors in random order (1 epoch). All passes then run in GPU memory.
2. **Warm-up on half, finish on all.** Two shuffled EMA passes over a random half (revival on), then one shuffled pass over all n that continues the same schedule and sums the assignments. Compute is 2 assignment passes over n, against 25 for Lloyd@25 (the paper reports 1.4 single-pass epochs for a similar setting).
3. **An int8 tensor-core assign kernel for the T4** (below).

Initial pseudo-count `1e-4*B/k` (a count of 1 gave 4x the error on Track A).

## The assign kernel

Nearest-centroid search is almost all of the time. The paper's kernels (its Appendix L) are CuTe kernels using BF16/FP8/INT8 that scan centroids in blocks and keep the nearest so far; the T4 has no BF16 or FP8, so I wrote an sm_75 version in CUDA with inline PTX `mma.sync`, compiled at `prepare()` with NVRTC through CuPy and checked against torch; if that fails it falls back to torch matmul (about 10x slower). 128 points x 128 centroids per tile, centroid tiles double-buffered in shared memory (`ldmatrix`), `dist = |c|^2/2 - x.c` with a running argmin in registers. The n x k distance matrix is never written. The default is **int8**: per-row symmetric scales, `m8n8k16.s8.s32`, `dist = |c|^2/2 - sx*sc*<qx,qc>` (the norm uses the fp32 centroid). An fp16 version is kept as an option. The kernel path needs d = 96 and k divisible by 128.

The notebook's last cell measures the paths on 1M real Track B vectors with k = 65,536 centroids taken from data rows plus small noise (not trained centroids):

| path | time | throughput | agrees with fp32 argmin | assignment MSE |
|---|---|---|---|---|
| int8 kernel (default) | 302 ms | 41.6 TOPS (about a third of T4 int8 peak) | 98.08% | +0.005% |
| fp16 kernel | 450 ms | 28.0 TFLOPS | 99.91% | +0.000% |
| torch fp16 matmul + argmin | 2,912 ms | 4.3 TFLOPS | 99.59% | +0.000% |

The torch row writes a distance block and then runs argmin, so it is limited by memory traffic. At the 1.5-epoch configuration int8 gave +0.174% (3-seed median) in 5.91 s against fp16's +0.127% (seed 1000) in 9.33 s.

## What I tried (Track B; seed 1000 unless "3 seeds")

| variant | epochs | rel MSE | time |
|---|---|---|---|
| sample(0.5n) warm-up, final pass re-read with next_batch, default batch law (3 seeds) | 1.5 | +0.174% | 5.91 s |
| same, fp16 kernel | 1.5 | +0.127% | 9.33 s |
| same, warm-up on 0.1-0.4 of n | 1.1-1.4 | +1.08% to +0.21% (fail) | 4.2-5.4 s |
| same, knee/8 batch law (3 seeds) | 1.5 | +0.016% | 7.20 s |
| same, knee/8 batch law, warm-up 0.4n (3 seeds) | 1.4 | +0.120% | 6.31 s |
| **read once: sample(n), all in memory (final; dev session, 3 seeds)** | **1.0** | **-0.008%** | **7.13 s** |
| read once, sample(0.9n) / (0.8n) / (0.7n) | 0.9 / 0.8 / 0.7 | +0.143% / +0.260% / +0.457% | 6.1-6.6 s |

Each row is a change to the `CFG` constants in the attached file (`fw`, `wfrac`, `batch_law`, `i8`). I stopped at 1.0 epoch: 0.9 passes on one seed, but its margin (0.06 points) is close to the session-to-session drift, and a gate miss would drop the entry from both rankings.

Not tried, for lack of time: IVF or two-level assignment (the kit allows it; it would cut the 2 brute-force passes), more in-memory passes at fewer than 1.0 epochs, the paper's slow-EMA finalisation, and int4 `mma`.

## Notes

- Data is read only through `stream` (`sample` only). `prepare()` gets no data: it compiles the kernels, prints which assign path is active, and runs `fit()` once on random Gaussian vectors to warm up every code path. Nothing is cached between runs.
- No k-means libraries (torch, CuPy, NumPy only); all hyperparameters are constants.
- Built by Touko Ursin with AI agents (Claude). Solution code under the MIT licence; the file is in the attached public notebook.
