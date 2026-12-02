"""
Touko Ursin - k-means race solution: EMA mini-batch k-means with a fused fp16 assign kernel.

Method (written by hand from the e-means paper's description, arXiv:2611.09501; no code copied):
  * random init from stream.sample(k)
  * mini-batches from stream.next_batch(B); each centroid is a running sum / running count,
    both decayed by (1 - alpha) every batch (EMA), alpha cosine-annealed alpha0 -> 0.1 alpha0
  * batch size and alpha0 from the paper's published scaling laws
  * small clusters are revived by splitting large ones
  * finish on the exact mean of each cluster's assignments over the last epoch
  * nearest-centroid search: one Triton kernel (fp16 tensor-core dot, fp32 accumulate,
    running argmin in registers, the n x k distance matrix is never written)
"""
import math
import os

import torch

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:  # pragma: no cover
    HAVE_TRITON = False

CFG = dict(
    epochs=float(os.environ.get("KR_EPOCHS", "1.5")),
    batch_law=os.environ.get("KR_BATCH", "default"),   # default | quality | <int>
    alpha_mult=float(os.environ.get("KR_AMULT", "1.0")),
    revive=int(os.environ.get("KR_REVIVE", "1")),
    revive_every=int(os.environ.get("KR_RE", "4")),
    revive_thr=float(os.environ.get("KR_RT", "0.05")),
    final_mean=int(os.environ.get("KR_FINAL", "1")),
    assign=os.environ.get("KR_ASSIGN", "torch"),
    amin=float(os.environ.get("KR_AMIN", "0.1")),
    n0=float(os.environ.get("KR_N0", "1.0")),
    final_frac=float(os.environ.get("KR_FFRAC", "1.0")),
    mode=os.environ.get("KR_MODE", "sample"),          # sample | stream
    wfrac=float(os.environ.get("KR_W", "0.2")),         # warm-up sample, fraction of n (counted once)
    wpasses=float(os.environ.get("KR_P", "2.0")),       # passes over the warm-up sample (free in epochs)
    wbatch=os.environ.get("KR_WB", "default"),
    famult=float(os.environ.get("KR_FA", "0.0")),       # EMA step during the final full pass (x alpha0 of warm-up end)
    fbatch=int(os.environ.get("KR_FB", "262144")),
    fpass=int(os.environ.get("KR_FPASS", "0")),         # stream mode: last epoch = one full_pass (every vector once)
    fout=os.environ.get("KR_FOUT", "mean"),             # mean | ema | mix
)

_CU_SRC = r"""
// Fused nearest-centroid search for d = 96 on sm_75 (T4): fp16 tensor-core mma (fp32 accumulate)
// plus a running argmin in registers. The n x k distance matrix is never written to memory.
// Block = 256 threads (8 warps), 128 points x 128 centroids per tile, warps 4 (rows) x 2 (cols).
#define LD 104
__device__ __forceinline__ unsigned smem_u32(const void* p) {
    unsigned a;
    asm volatile("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(a) : "l"(p));
    return a;
}
__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mma1688(float* c, unsigned a0, unsigned a1, unsigned b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b0));
}
__device__ __forceinline__ void better(float& bv, int& bi, float v, int i) {
    if (v < bv || (v == bv && i < bi)) { bv = v; bi = i; }
}

extern "C" __global__ void __launch_bounds__(256, 1)
assign_mma(const unsigned short* __restrict__ X, const unsigned short* __restrict__ C,
           const float* __restrict__ H, int* __restrict__ out_idx, float* __restrict__ out_val,
           int n, int k)
{
    extern __shared__ __align__(16) unsigned char smem[];
    unsigned short* buf0 = (unsigned short*)smem;
    unsigned short* buf1 = buf0 + 128 * LD;
    float* Hs0 = (float*)(buf1 + 128 * LD);
    float* Hs1 = Hs0 + 128;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 1, wn = warp & 1;
    const int row0 = blockIdx.x * 128;

    #pragma unroll
    for (int i = 0; i < 6; i++) {
        int c = tid + i * 256, r = c / 12, cc = c % 12;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (row0 + r < n) v = *(const uint4*)(X + (size_t)(row0 + r) * 96 + cc * 8);
        *(uint4*)(buf0 + r * LD + cc * 8) = v;
    }
    __syncthreads();
    unsigned a[2][12][2];
    #pragma unroll
    for (int mt = 0; mt < 2; mt++) {
        #pragma unroll
        for (int ks = 0; ks < 12; ks += 2) {
            int q = lane >> 3;
            int r = wm * 32 + mt * 16 + (q & 1) * 8 + (lane & 7);
            int kk = (ks + (q >> 1)) * 8;
            ldsm4(a[mt][ks][0], a[mt][ks][1], a[mt][ks + 1][0], a[mt][ks + 1][1], smem_u32(buf0 + r * LD + kk));
        }
    }
    __syncthreads();

    float bv[4]; int bi[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) { bv[i] = 3.0e38f; bi[i] = 0; }
    const int ntiles = k >> 7;
    uint4 st[6]; float hst = 0.f;
    #pragma unroll
    for (int i = 0; i < 6; i++) {
        int c = tid + i * 256, r = c / 12, cc = c % 12;
        st[i] = *(const uint4*)(C + (size_t)r * 96 + cc * 8);
    }
    if (tid < 128) hst = H[tid];
    #pragma unroll
    for (int i = 0; i < 6; i++) {
        int c = tid + i * 256, r = c / 12, cc = c % 12;
        *(uint4*)(buf0 + r * LD + cc * 8) = st[i];
    }
    if (tid < 128) Hs0[tid] = hst;
    __syncthreads();

    for (int t = 0; t < ntiles; t++) {
        unsigned short* cb = (t & 1) ? buf1 : buf0;
        float* hb = (t & 1) ? Hs1 : Hs0;
        const bool more = (t + 1) < ntiles;
        if (more) {
            const unsigned short* src = C + (size_t)(t + 1) * 128 * 96;
            #pragma unroll
            for (int i = 0; i < 6; i++) {
                int c = tid + i * 256, r = c / 12, cc = c % 12;
                st[i] = *(const uint4*)(src + (size_t)r * 96 + cc * 8);
            }
            if (tid < 128) hst = H[(t + 1) * 128 + tid];
        }
        #pragma unroll
        for (int np = 0; np < 8; np += 2) {
            unsigned b[2][12];
            #pragma unroll
            for (int j = 0; j < 2; j++) {
                int r = wn * 64 + (np + j) * 8 + (lane & 7);
                #pragma unroll
                for (int ks = 0; ks < 12; ks += 4) {
                    int kk = (ks + (lane >> 3)) * 8;
                    ldsm4(b[j][ks], b[j][ks + 1], b[j][ks + 2], b[j][ks + 3], smem_u32(cb + r * LD + kk));
                }
            }
            float acc[2][2][4];
            #pragma unroll
            for (int mt = 0; mt < 2; mt++)
                #pragma unroll
                for (int j = 0; j < 2; j++)
                    #pragma unroll
                    for (int e = 0; e < 4; e++) acc[mt][j][e] = 0.f;
            #pragma unroll
            for (int ks = 0; ks < 12; ks++)
                #pragma unroll
                for (int mt = 0; mt < 2; mt++)
                    #pragma unroll
                    for (int j = 0; j < 2; j++)
                        mma1688(acc[mt][j], a[mt][ks][0], a[mt][ks][1], b[j][ks]);
            #pragma unroll
            for (int j = 0; j < 2; j++) {
                int col = wn * 64 + (np + j) * 8 + (lane & 3) * 2;
                float2 h = *(const float2*)(hb + col);
                int g = t * 128 + col;
                #pragma unroll
                for (int mt = 0; mt < 2; mt++) {
                    float d0 = h.x - acc[mt][j][0], d1 = h.y - acc[mt][j][1];
                    float d2 = h.x - acc[mt][j][2], d3 = h.y - acc[mt][j][3];
                    if (d0 < bv[mt * 2]) { bv[mt * 2] = d0; bi[mt * 2] = g; }
                    if (d1 < bv[mt * 2]) { bv[mt * 2] = d1; bi[mt * 2] = g + 1; }
                    if (d2 < bv[mt * 2 + 1]) { bv[mt * 2 + 1] = d2; bi[mt * 2 + 1] = g; }
                    if (d3 < bv[mt * 2 + 1]) { bv[mt * 2 + 1] = d3; bi[mt * 2 + 1] = g + 1; }
                }
            }
        }
        if (more) {
            unsigned short* nb = (t & 1) ? buf0 : buf1;
            float* nh = (t & 1) ? Hs0 : Hs1;
            #pragma unroll
            for (int i = 0; i < 6; i++) {
                int c = tid + i * 256, r = c / 12, cc = c % 12;
                *(uint4*)(nb + r * LD + cc * 8) = st[i];
            }
            if (tid < 128) nh[tid] = hst;
        }
        __syncthreads();
    }
    // reduce over the 4 lanes of a quad (same rows, different columns)
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        #pragma unroll
        for (int off = 1; off <= 2; off <<= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv[i], off);
            int oi = __shfl_xor_sync(0xffffffffu, bi[i], off);
            better(bv[i], bi[i], ov, oi);
        }
    }
    float* rv = (float*)smem;
    int* ri = (int*)(rv + 128);
    if (wn == 1 && (lane & 3) == 0) {
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int r = wm * 32 + (i >> 1) * 16 + (i & 1) * 8 + (lane >> 2);
            rv[r] = bv[i]; ri[r] = bi[i];
        }
    }
    __syncthreads();
    if (wn == 0 && (lane & 3) == 0) {
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int r = wm * 32 + (i >> 1) * 16 + (i & 1) * 8 + (lane >> 2);
            float v = bv[i]; int id = bi[i];
            better(v, id, rv[r], ri[r]);
            if (row0 + r < n) {
                out_idx[row0 + r] = id;
                if (out_val) out_val[row0 + r] = v;
            }
        }
    }
}

"""
_SMEM = 2 * 128 * 104 * 2 + 2 * 128 * 4
_MMA = {}


def _mma_ok():
    return _MMA.get("ok", False)


def _mma_build(device):
    """Compile the CUDA kernel with NVRTC (through CuPy) and check it against torch on random data."""
    if "ok" in _MMA:
        return _MMA["ok"]
    _MMA["ok"] = False
    try:
        import cupy as cp
        import numpy as np
        mod = cp.RawModule(code=_CU_SRC, options=("--std=c++14",))
        f = mod.get_function("assign_mma")
        f.max_dynamic_shared_size_bytes = _SMEM
        _MMA.update(cp=cp, np=np, f=f)
        g = torch.Generator(device=device).manual_seed(1)
        x = torch.randn(1000, 96, device=device, generator=g)
        C = torch.randn(1024, 96, device=device, generator=g)
        H = 0.5 * (C * C).sum(1)
        xh, Ch = x.half(), C.half()
        a = _assign_mma_raw(xh, Ch, H)
        ref = (H[None, :] - xh.float() @ Ch.float().t()).argmin(1)
        _MMA["ok"] = bool((a.long() == ref).float().mean().item() > 0.99)
    except Exception as e:  # no CuPy / NVRTC: fall back to torch
        _MMA["err"] = repr(e)
    return _MMA["ok"]


def _assign_mma_raw(xh, Ch, H, val=None):
    cp, np, f = _MMA["cp"], _MMA["np"], _MMA["f"]
    n, k = xh.shape[0], Ch.shape[0]
    out = torch.empty(n, dtype=torch.int32, device=xh.device)
    vptr = cp.asarray(val) if val is not None else np.uint64(0)
    with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
        f(((n + 127) // 128,), (256,),
          (cp.asarray(xh), cp.asarray(Ch), cp.asarray(H), cp.asarray(out), vptr, np.int32(n), np.int32(k)),
          shared_mem=_SMEM)
    return out


if HAVE_TRITON:
    @triton.jit
    def _assign_kernel(X, CT, H, OUT, n, k,
                       sx, sct,
                       BM: tl.constexpr, BN: tl.constexpr, D0: tl.constexpr, D1: tl.constexpr):
        pid = tl.program_id(0)
        rows = pid * BM + tl.arange(0, BM)
        rmask = rows < n
        d0 = tl.arange(0, D0)
        d1 = D0 + tl.arange(0, D1)
        x0 = tl.load(X + rows[:, None] * sx + d0[None, :], mask=rmask[:, None], other=0.0)
        x1 = tl.load(X + rows[:, None] * sx + d1[None, :], mask=rmask[:, None], other=0.0)
        best = tl.full((BM,), float("inf"), tl.float32)
        bidx = tl.zeros((BM,), tl.int32)
        for j in range(0, k, BN):
            cols = j + tl.arange(0, BN)
            c0 = tl.load(CT + d0[:, None] * sct + cols[None, :])
            c1 = tl.load(CT + d1[:, None] * sct + cols[None, :])
            h = tl.load(H + cols)
            dot = tl.dot(x0, c0) + tl.dot(x1, c1)
            dist = h[None, :] - dot
            m = tl.min(dist, axis=1)
            am = tl.argmin(dist, axis=1).to(tl.int32) + j
            upd = m < best
            best = tl.where(upd, m, best)
            bidx = tl.where(upd, am, bidx)
        tl.store(OUT + rows, bidx, mask=rmask)


_KCFG = dict(BM=64, BN=128, num_warps=4, num_stages=1)
_CONFIGS = [(64, 64, 4, 1), (64, 128, 4, 1), (128, 64, 4, 1), (128, 64, 8, 1), (128, 128, 8, 1),
            (64, 128, 4, 2), (128, 64, 4, 2), (64, 64, 4, 2), (64, 256, 8, 1), (256, 64, 8, 1), (128, 128, 4, 1)]
_TRITON_OK = [HAVE_TRITON]


def _assign_triton(xh, CT, H, out=None):
    n = xh.shape[0]
    k = CT.shape[1]
    if out is None:
        out = torch.empty(n, device=xh.device, dtype=torch.int32)
    d = xh.shape[1]
    D0 = 64 if d >= 64 else d
    D1 = d - D0
    BM, BN = _KCFG["BM"], _KCFG["BN"]
    grid = (triton.cdiv(n, BM),)
    _assign_kernel[grid](xh, CT, H, out, n, k, xh.stride(0), CT.stride(0),
                         BM=BM, BN=BN, D0=D0, D1=D1,
                         num_warps=_KCFG["num_warps"], num_stages=_KCFG["num_stages"])
    return out


def _assign_torch(xh, CT, H, out=None, chunk=8192):
    n = xh.shape[0]
    res = torch.empty(n, device=xh.device, dtype=torch.int64)
    for s in range(0, n, chunk):
        dist = torch.addmm(H.half()[None, :], xh[s:s + chunk], CT, beta=1, alpha=-1)
        res[s:s + chunk] = dist.argmin(1)
    return res


class IVF:
    """Approximate nearest-centroid search, written for this race.
    G centres = a random subset of the current centroids. Each centre keeps its L nearest
    centroids as candidates. A point goes to its nearest centre (small dense GEMM), then is
    compared only with that centre's L candidates (batched tensor-core GEMM, padded groups)."""

    def __init__(self, k, d, device, G=1024, L=1024, cap_mult=2.0, seed=0):
        self.k, self.d, self.G, self.L, self.cap_mult = k, d, G, L, cap_mult
        g = torch.Generator(device=device).manual_seed(seed + 17)
        self.cidx = torch.randperm(k, device=device, generator=g)[:G]
        self.overflow = 0
        self.points = 0

    def refresh(self, C, CT, H):
        Cc = C[self.cidx]                                  # (G, d)
        self.CcT = Cc.t().contiguous().half()              # (d, G)
        self.Hc = 0.5 * (Cc * Cc).sum(1)                   # (G,)
        dd = torch.addmm(H.half()[None, :], Cc.half(), CT, beta=1, alpha=-1)   # (G, k)
        self.cand = torch.topk(dd, self.L, dim=1, largest=False, sorted=False).indices  # (G, L)
        Ch = C.half()
        self.CgT = Ch[self.cand].transpose(1, 2).contiguous()     # (G, d, L)
        self.Hg = H[self.cand].half().unsqueeze(1)                 # (G, 1, L)

    def assign(self, xh, CT, H):
        B = xh.shape[0]
        G = self.G
        grp = _assign_torch(xh, self.CcT, self.Hc)               # (B,) nearest centre
        order = torch.argsort(grp)
        gs = grp[order]
        counts = torch.bincount(gs, minlength=G)
        offs = torch.cumsum(counts, 0) - counts
        rank = torch.arange(B, device=xh.device) - offs[gs]
        cap = int(math.ceil(self.cap_mult * B / G / 8.0) * 8)
        valid = rank < cap
        slot = gs * cap + rank
        out = torch.empty(B, device=xh.device, dtype=torch.int64)
        vs = slot[valid]
        vo = order[valid]
        Xp = torch.zeros(G * cap, self.d, device=xh.device, dtype=torch.float16)
        Xp[vs] = xh[vo]
        Xp = Xp.view(G, cap, self.d)
        gc = max(1, (1 << 28) // (cap * self.L))           # groups per chunk (~512 MB fp16 dist)
        res = torch.empty(G, cap, device=xh.device, dtype=torch.int64)
        for g0 in range(0, G, gc):
            g1 = min(G, g0 + gc)
            dist = torch.baddbmm(self.Hg[g0:g1], Xp[g0:g1], self.CgT[g0:g1], beta=1, alpha=-1)
            loc = dist.argmin(2)                                   # (g, cap)
            res[g0:g1] = torch.gather(self.cand[g0:g1], 1, loc)
        out[vo] = res.view(-1)[vs]
        inv = (~valid).nonzero().squeeze(1)
        n_over = int(inv.numel())
        self.overflow += n_over
        self.points += B
        if n_over:
            oo = order[inv]
            out[oo] = _assign_torch(xh[oo], CT, H)
        return out


def assign(xh, CT, H, Ch=None):
    if CFG["assign"] == "mma" and _mma_ok() and Ch is not None and Ch.shape[0] % 128 == 0 and xh.shape[1] == 96:
        return _assign_mma_raw(xh.contiguous(), Ch, H).long()
    if CFG["assign"] == "triton" and _TRITON_OK[0] and xh.shape[1] == 96:
        return _assign_triton(xh, CT, H).long()
    return _assign_torch(xh, CT, H)


def _prep_centroids(C):
    CT = C.t().contiguous().half()          # (d, k) fp16
    H = 0.5 * (C * C).sum(1)                # (k,) fp32  ||c||^2 / 2
    return CT, H


def prepare(d, k, device):
    """Compile kernels on RANDOM data (no training data touched)."""
    if CFG["assign"] == "mma":
        _mma_build(device)
        return
    if CFG["assign"] != "triton" or not HAVE_TRITON or d != 96:
        _TRITON_OK[0] = False
        return
    import time
    g = torch.Generator(device=device).manual_seed(0)
    x = torch.randn(131072, d, device=device, generator=g).half()
    C = torch.randn(k, d, device=device, generator=g)
    CT, H = _prep_centroids(C)
    best = None
    for BM, BN, nw, ns in _CONFIGS:
        if k % BN:
            continue
        _KCFG.update(BM=BM, BN=BN, num_warps=nw, num_stages=ns)
        try:
            _assign_triton(x[:4096], CT, H)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(2):
                _assign_triton(x, CT, H)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
        except Exception:
            continue
        if best is None or dt < best[0]:
            best = (dt, (BM, BN, nw, ns))
    if best is None:
        _TRITON_OK[0] = False
        return
    BM, BN, nw, ns = best[1]
    _KCFG.update(BM=BM, BN=BN, num_warps=nw, num_stages=ns)
    _KCFG["picked"] = best


def _batch_size(n, k, T):
    law = CFG["batch_law"]
    if law == "default":
        B = 0.035 * k ** 0.13 * n ** 0.88 * T ** 0.81
    elif law == "quality":
        B = 0.0044 * k ** 0.13 * n ** 0.88 * T ** 0.81
    else:
        B = float(law)
    return int(max(1024, min(n, B)))


def _alpha0(n, k, B, T):
    return min(1.0, 0.824 * k ** -0.46 * B ** 0.90 * n ** -0.45 * T ** -0.11 * CFG["alpha_mult"])


def fit(stream, k, seed):
    if CFG["mode"] == "sample":
        return _fit_sample(stream, k, seed)
    return _fit_stream(stream, k, seed)


def _centroid_inputs(C):
    if CFG["assign"] == "mma" and _mma_ok():
        return None, 0.5 * (C * C).sum(1), C.half()
    CT, H = _prep_centroids(C)
    return CT, H, None


def _fit_sample(stream, k, seed):
    """Warm-up passes over a random sample (read once), then exactly one shuffled pass over all data.
    One EMA schedule (cosine) runs across both phases; the result is the exact mean of the final pass."""
    torch.manual_seed(seed)
    n, d, dev = stream.n, stream.d, stream.device
    if CFG["assign"] == "mma":
        _mma_build(dev)
    m = int(min(n, max(2 * k, CFG["wfrac"] * n)))
    P = CFG["wpasses"]
    Teq = 1.0 + P * m / n                                  # passes of compute, for the scaling laws
    B = _batch_size(n, k, Teq)
    a0 = _alpha0(n, k, B, Teq)
    Xs = stream.sample(m)                                  # m / n epochs
    Xs = Xs.float() if Xs.dtype != torch.float32 else Xs
    gen = torch.Generator(device=dev).manual_seed(seed + 1)
    C = Xs[:k].clone()                                     # random distinct vectors
    steps_w = int(round(P * m / B))
    steps_f = int(math.ceil(n / B))
    steps = steps_w + steps_f
    N0 = CFG["n0"] * B / k
    S = C * N0
    N = torch.full((k,), N0, device=dev, dtype=torch.float32)
    Sf = torch.zeros_like(C)
    Nf = torch.zeros(k, device=dev, dtype=torch.float32)
    s = torch.empty_like(C)
    cnt = torch.empty(k, device=dev, dtype=torch.float32)
    ones = torch.ones(B, device=dev, dtype=torch.float32)
    Xh = Xs.half()
    perm = torch.randperm(m, device=dev, generator=gen)
    pos = 0
    am = CFG["amin"]
    seen = 0
    for t in range(steps):
        alpha = a0 * (am + (1 - am) * 0.5 * (1 + math.cos(math.pi * t / max(1, steps - 1))))
        if t < steps_w:
            if pos + B > m:
                perm = torch.randperm(m, device=dev, generator=gen)
                pos = 0
            idx = perm[pos:pos + B]
            pos += B
            xf, xh = Xs[idx], Xh[idx]
        else:
            if seen >= n:
                break
            x = stream.next_batch(min(B, n - seen))
            seen += int(x.shape[0])
            xf = x.float() if x.dtype != torch.float32 else x
            xh = xf.half()
        CT, H, Ch = _centroid_inputs(C)
        a = assign(xh, CT, H, Ch)
        s.zero_().index_add_(0, a, xf)
        cnt.zero_().index_add_(0, a, ones[:a.shape[0]])
        if t >= steps_w:
            Sf += s
            Nf += cnt
        S.mul_(1 - alpha).add_(s, alpha=alpha)
        N.mul_(1 - alpha).add_(cnt, alpha=alpha)
        if CFG["revive"] and t < steps_w and t % CFG["revive_every"] == CFG["revive_every"] - 1:
            _revive(S, N, k, B)
        C = S / N.clamp_min(1e-12)[:, None]
    while seen < n:                                        # safety: finish the pass
        x = stream.next_batch(min(B, n - seen))
        seen += int(x.shape[0])
        xf = x.float()
        CT, H, Ch = _centroid_inputs(C)
        a = assign(xf.half(), CT, H, Ch)
        Sf.index_add_(0, a, xf)
        Nf.index_add_(0, a, ones[:a.shape[0]])
    if CFG["fout"] == "ema":
        return C
    nz = Nf > 0
    return torch.where(nz[:, None], Sf / Nf.clamp_min(1)[:, None], C)


def _fit_stream(stream, k, seed):
    torch.manual_seed(seed)
    n, d, dev = stream.n, stream.d, stream.device
    if CFG["assign"] == "mma":
        _mma_build(dev)
    T = CFG["epochs"]
    B = _batch_size(n, k, T)
    a0 = _alpha0(n, k, B, T)
    nb_epoch = int(math.ceil(n / B))
    if CFG["fpass"]:
        warm = max(0, int(round((T - 1.0) * n / B)))
        steps = warm + nb_epoch
        final_from = warm
    else:
        steps = max(1, int(round(T * n / B)))
        final_from = max(0, steps - int(math.ceil(CFG["final_frac"] * n / B)))

    C = stream.sample(k).float().clone()
    N0 = CFG["n0"] * B / k
    N = torch.full((k,), N0, device=dev, dtype=torch.float32)
    S = C * N0
    Sf = torch.zeros_like(C)
    Nf = torch.zeros(k, device=dev, dtype=torch.float32)
    s = torch.empty_like(C)
    cnt = torch.empty(k, device=dev, dtype=torch.float32)
    ones = torch.ones(B, device=dev, dtype=torch.float32)
    fp = stream.full_pass(B) if CFG["fpass"] else None
    am = CFG["amin"]
    for t in range(steps):
        alpha = a0 * (am + (1 - am) * 0.5 * (1 + math.cos(math.pi * t / max(1, steps - 1))))
        if fp is not None and t >= final_from:
            x = next(fp, None)
            if x is None:
                break
        else:
            x = stream.next_batch(B)
        xf = x.float() if x.dtype != torch.float32 else x
        CT, H, Ch = _centroid_inputs(C)
        a = assign(xf.half(), CT, H, Ch)
        s.zero_().index_add_(0, a, xf)
        cnt.zero_().index_add_(0, a, ones[:a.shape[0]])
        if t >= final_from:
            Sf += s
            Nf += cnt
        S.mul_(1 - alpha).add_(s, alpha=alpha)
        N.mul_(1 - alpha).add_(cnt, alpha=alpha)
        if CFG["revive"] and t < final_from and t % CFG["revive_every"] == CFG["revive_every"] - 1:
            _revive(S, N, k, B)
        C = S / N.clamp_min(1e-12)[:, None]
    if fp is not None:
        for x in fp:   # drain (only if the schedule ended early; normally empty)
            xf = x.float()
            CT, H, Ch = _centroid_inputs(C)
            a = assign(xf.half(), CT, H, Ch)
            Sf.index_add_(0, a, xf)
            Nf.index_add_(0, a, ones[:a.shape[0]])
    if not CFG["final_mean"] or CFG["fout"] == "ema":
        return C
    nz = Nf > 0
    Cm = torch.where(nz[:, None], Sf / Nf.clamp_min(1)[:, None], C)
    if CFG["fout"] == "mix":
        return 0.5 * (Cm + C)
    return Cm


def _revive(S, N, k, B):
    """Split the biggest clusters into the ones whose running count fell far below average."""
    thr = CFG["revive_thr"] * B / k
    dead = (N < thr).nonzero().squeeze(1)
    m = int(dead.numel())
    if m == 0:
        return
    big = torch.topk(N, m).indices
    cb = S[big] / N[big, None]
    eps = 1e-3 * cb.norm(dim=1, keepdim=True)
    noise = torch.randn_like(cb) * eps / math.sqrt(cb.shape[1])
    half = 0.5 * N[big]
    S[big] = (cb + noise) * half[:, None]
    S[dead] = (cb - noise) * half[:, None]
    N[big] = half
    N[dead] = half
