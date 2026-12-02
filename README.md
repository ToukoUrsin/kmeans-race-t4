# k-means race: sample warm-up EMA k-means + fused tensor-core assign (T4)

Entry for the Kaggle community hackathon "k-means Race: Beat Lloyd@25 Faster".
Built by Touko Ursin with AI agents (Claude). MIT licence.

`src/final/solution_toukoursin.py` is the submitted solution (`prepare(d, k, device)` + `fit(stream, k, seed)`).

## Method
1. Read a random sample of W*n vectors once (`stream.sample`) and run P shuffled passes of mini-batch EMA k-means over it (passes over the sample cost time, not epochs).
2. One shuffled pass over all n vectors (`stream.next_batch`) continuing the same EMA schedule, while summing every vector's assignment.
3. Return the exact per-cluster mean over that final pass.

EMA update per batch: S <- (1-a)S + a*s, N <- (1-a)N + a*n, C = S/N; batch size and starting step from the e-means paper's scaling laws (arXiv:2611.09501; no code from it), cosine decay of the step, dead clusters revived by splitting large ones.

Nearest-centroid search is one CUDA kernel for sm_75 (`mma.sync.m16n8k8` fp16 -> fp32, 128x128 tiles, double-buffered centroid tiles, running argmin in registers; the n x k distance matrix is never stored). It is compiled at `prepare()` time with NVRTC via CuPy and checked against torch; if that fails the code falls back to torch matmul.

## Results
See `RESULTS.md`.
