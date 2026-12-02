# k-means race: sample warm-up EMA k-means + fused tensor-core assign (T4)

Entry for the Kaggle community hackathon "k-means Race: Beat Lloyd@25 Faster".
Built by Touko Ursin with AI agents (Claude). MIT licence.

`src/final/solution_toukoursin.py` is the submitted solution (`prepare(d, k, device)` + `fit(stream, k, seed)`).

## Method
1. Read every vector exactly once: `stream.sample(n)` (1 epoch); all passes run in GPU memory.
2. Two shuffled passes of mini-batch EMA k-means over a random half, then one shuffled pass over all n continuing the same schedule while summing assignments; return each cluster's mean over that pass.

EMA update per batch: S <- (1-a)S + a*s, N <- (1-a)N + a*n, C = S/N; batch size ("quality" law) and starting step from the e-means paper's scaling laws (arXiv:2611.09501; no code from it), cosine decay of the step, dead clusters revived by splitting large ones during warm-up.

Nearest-centroid search is a hand-written CUDA kernel for sm_75 (inline PTX `mma.sync`; default int8 `m8n8k16` with per-row scales, fp16 `m16n8k8` as an option; 128x128 tiles, double-buffered centroid tiles, running argmin in registers; the n x k distance matrix is never stored). It is compiled at `prepare()` time with NVRTC via CuPy and checked against torch; if that fails the code falls back to torch matmul.

## Result
Track B (9.9M x 96, k = 65,536), one T4, kit harness, seeds 1000-1002 (notebook version 3): median 6.89 s, 1.000 epochs, median rel_mse -0.008%, worst +0.069% (gate +0.2%); peak GPU memory 8.8 GiB. Lloyd@25 on the same GPU: 2,303 s and 25 epochs.
Notebook: https://www.kaggle.com/code/toukoursin/k-means-race-solution-toukoursin
