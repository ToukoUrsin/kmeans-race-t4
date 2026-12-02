## Result (Track B, attached notebook, version 2 output)

`harness.evaluate` on Track B, 3 runs (seeds 1000-1002), one T4:

| | seed 1000 | seed 1001 | seed 1002 | median |
|---|---|---|---|---|
| time of fit() | 6.80 s | 7.12 s | 7.21 s | **7.12 s** |
| epochs | 1.000 | 1.000 | 1.000 | **1.000** |
| rel_mse | -0.008% | +0.021% | +0.047% | **+0.021%** |

Track B was built with the kit's own `prepare_data.py` in my public notebook `kmeans-race-prep` (Lloyd@25 reference: test MSE 0.34163, 2,303 s per run on a T4). The same seed moves by up to about 0.08 percentage points between sessions (float atomics change the EMA path; seed 1002 gave -0.033% in a dev run), so the median sits about 0.18 points under the +0.2% gate.

## Method

This is e-means as the paper describes it (arXiv:2611.09501), written by hand without its code: each centroid is a running sum S and count N, both decayed every batch (S <- (1-a)S + a*s, N <- (1-a)N + a*n, C = S/N); batch size and starting step a0 from the paper's scaling laws (the smaller "quality" batch law, about 46k vectors here); cosine decay of a to 0.1*a0; dead clusters revived by splitting the largest ones; the output is each cluster's mean over a final pass. What I changed:

1. **Every vector is read exactly once.** `stream.sample(n)` returns all n vectors in random order (1 epoch). All passes then run in GPU memory.
2. **Warm-up on half, finish on all.** Two shuffled EMA passes over a random half (revival on), then one shuffled pass over all n that continues the same schedule and sums the assignments. Assignments in that pass are made against centroids that still move, so it is the mean of each cluster's final-pass assignments, not a fixed-centroid Lloyd step. Revival runs only in the warm-up.
3. **A hand-written assign kernel.** Compute is 2 assignment passes over n, against 25 for Lloyd@25.

Initial pseudo-count 1e-4*B/k (a count of 1 gave about 4x the error at 1.5 epochs on Track A: +2.7% vs +0.64%).

## The assign kernel

Nearest-centroid search is almost all of the time. I wrote it in CUDA with inline PTX `mma.sync`, compiled at `prepare()` with NVRTC through CuPy (offline, about 1 s) and checked against torch on random data; if that fails it falls back to torch matmul. 256 threads, 128 points x 128 centroids per tile, point fragments kept in registers, centroid tiles double-buffered in shared memory (`ldmatrix`), dist = |c|^2/2 - x.c with a running argmin in registers. The n x k distance matrix is never written. The default is **int8** (per-row symmetric scales, `m8n8k16.s8.s32`, dist = |c|^2/2 - sx*sc*<qx,qc>); an fp16 version is kept as an option.

The notebook's last cell measures the paths on 1M real Track B vectors, k = 65,536:

| path | time | throughput | agrees with fp32 argmin | assignment MSE |
|---|---|---|---|---|
| int8 kernel (default) | 309 ms | 40.7 TOPS | 98.08% | +0.005% |
| fp16 kernel | 456 ms | 27.6 TFLOPS | 99.91% | +0.000% |
| torch fp16 matmul + argmin | 3,024 ms | 4.2 TFLOPS | 99.59% | +0.000% |

End to end (one seed), int8 cost about 0.03 points of rel_mse and saved about 3.5 s on Track B.

## What I tried (Track B, seed 1000 unless "3 seeds")

| variant | epochs | rel MSE | time |
|---|---|---|---|
| sample(0.5n) warm-up, final pass re-read with next_batch, default batch law (3 seeds) | 1.5 | +0.174% | 5.91 s |
| same, fp16 kernel | 1.5 | +0.127% | 9.33 s |
| same, warm-up on 0.1-0.4 of n | 1.1-1.4 | +1.08% to +0.21% (fail) | 4.2-5.4 s |
| same, small-batch law (3 seeds) | 1.5 | +0.016% | 7.20 s |
| same, small-batch law, warm-up 0.4n (3 seeds) | 1.4 | +0.120% | 6.31 s |
| **read once: sample(n), all in memory (final, 3 seeds)** | **1.0** | **-0.008%** | **7.13 s** |
| read once, sample(0.9n) / (0.8n) / (0.7n) | 0.9 / 0.8 / 0.7 | +0.143% / +0.260% / +0.457% | 6.1-6.6 s |
| read once, sample(n), warm-up on 0.4n | 1.0 | +0.136% | 6.71 s |

I stopped at 1.0 epoch: 0.9 passes on one seed, but its margin (0.06 points) is close to the same-seed noise, and a gate miss would drop the entry from both rankings.

Lessons from Track A (950k x 96, k = 16,384): EMA updates over `full_pass` order are biased (storage order has locality; +2.8% to +4.4%); one dev run without revival lost 2.9%; the final mean must count each vector once.

## Notes

- Data is read only through `stream` (`sample` only). `prepare()` gets no data: it compiles the kernels, prints which assign path is active, and runs `fit()` once on random Gaussian vectors to warm up every code path. Nothing is cached between runs.
- No k-means libraries; only torch, CuPy (NVRTC) and NumPy. All hyperparameters are constants in the file.
- Built by Touko Ursin with AI agents (Claude). Solution code under the MIT licence; the file is in the attached public notebook.
