"""
k-means race solution by Touko Ursin (built with AI agents, Claude). MIT licence.

Method: e-means-style EMA mini-batch k-means, written by hand from the description in the e-means
paper (arXiv:2611.09501; no code from it): each centroid is a running sum S and count N, both decayed
by (1 - alpha) every batch, C = S / N; batch size and alpha0 from the paper's scaling laws; cosine
decay of alpha; dead clusters revived by splitting big ones; the result is the mean of each cluster's
assignments over a final pass in which every vector is counted once.
What is specific to this entry:
  1. Every vector is read exactly once: X = stream.sample(n) (1 epoch). All passes run in GPU memory.
  2. Warm-up: 2 shuffled EMA passes over a random half of X (revival on), then one shuffled pass over
     all of X continuing the same schedule, summing the assignments for the final mean. Compute is
     2 assignment passes over n.
  3. Nearest-centroid search is a hand-written CUDA kernel for the T4 (inline PTX mma.sync, running
     argmin in registers, the n x k distance matrix is never stored). Default: int8 with per-row
     symmetric scales (m8n8k16 s8 -> s32), dist = |c|^2/2 - sx*sc*<qx,qc>; an fp16 version (m16n8k8)
     is kept as an option. Compiled at prepare() time with NVRTC via CuPy and checked against torch;
     falls back to torch matmul if that fails.
"""
import math

import torch

CFG = dict(
    fw=1.0,             # read fw * n vectors once with stream.sample (fw = 1: every vector exactly once = 1 epoch)
    wfrac=0.5,          # warm-up on the first wfrac * n rows of that sample (a random subset)
    wpasses=2.0,        # shuffled EMA passes over the warm-up subset
    amin=0.1,           # step decays (cosine) from alpha0 to amin * alpha0
    n0=0.0001,          # initial pseudo-count, x B / k
    batch_law="quality",  # batch-size law from the paper: "default" (larger) or "quality" (about 8x smaller)
    alpha_mult=1.0,
    revive=1,           # revive dead clusters during warm-up by splitting the biggest ones
    revive_every=4,
    revive_thr=0.05,
    i8=2,               # int8 assign kernel: 0 off (fp16 kernel), 1 warm-up only, 2 everywhere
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


// int8 variant (mma.sync m8n8k16 s8 -> s32): x ~ xs * qx, c ~ cs * qc (per-row scales), dist = h - xs*cs*<qx,qc>.
#define LDB 112
__device__ __forceinline__ void ldsm2(unsigned& r0, unsigned& r1, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(addr));
}
__device__ __forceinline__ void mma8816(int* c, unsigned a, unsigned b) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(c[0]), "+r"(c[1]) : "r"(a), "r"(b));
}
extern "C" __global__ void __launch_bounds__(256, 2)
assign_i8(const signed char* __restrict__ X, const float* __restrict__ XS,
          const signed char* __restrict__ C, const float* __restrict__ CS, const float* __restrict__ H,
          int* __restrict__ out_idx, int n, int k)
{
    extern __shared__ __align__(16) unsigned char smem[];
    unsigned char* buf0 = smem;
    unsigned char* buf1 = smem + 128 * LDB;
    float* Hs0 = (float*)(smem + 2 * 128 * LDB);
    float* Hs1 = Hs0 + 128;
    float* Cs0 = Hs1 + 128;
    float* Cs1 = Cs0 + 128;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 1, wn = warp & 1;
    const int row0 = blockIdx.x * 128;
    #pragma unroll
    for (int i = 0; i < 3; i++) {
        int c = tid + i * 256, r = c / 6, cc = c % 6;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (row0 + r < n) v = *(const uint4*)(X + (size_t)(row0 + r) * 96 + cc * 16);
        *(uint4*)(buf0 + r * LDB + cc * 16) = v;
    }
    __syncthreads();
    unsigned a[4][6];
    #pragma unroll
    for (int ks = 0; ks < 6; ks++) {
        int r = wm * 32 + (lane >> 3) * 8 + (lane & 7);
        ldsm4(a[0][ks], a[1][ks], a[2][ks], a[3][ks], smem_u32(buf0 + r * LDB + ks * 16));
    }
    float xr[4];
    #pragma unroll
    for (int mt = 0; mt < 4; mt++) {
        int r = row0 + wm * 32 + mt * 8 + (lane >> 2);
        xr[mt] = (r < n) ? XS[r] : 0.f;
    }
    __syncthreads();
    float bv[4]; int bi[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) { bv[i] = 3.0e38f; bi[i] = 0; }
    const int ntiles = k >> 7;
    uint4 st[3]; float hst = 0.f, cst = 0.f;
    #pragma unroll
    for (int i = 0; i < 3; i++) {
        int c = tid + i * 256, r = c / 6, cc = c % 6;
        st[i] = *(const uint4*)(C + (size_t)r * 96 + cc * 16);
    }
    if (tid < 128) { hst = H[tid]; cst = CS[tid]; }
    #pragma unroll
    for (int i = 0; i < 3; i++) {
        int c = tid + i * 256, r = c / 6, cc = c % 6;
        *(uint4*)(buf0 + r * LDB + cc * 16) = st[i];
    }
    if (tid < 128) { Hs0[tid] = hst; Cs0[tid] = cst; }
    __syncthreads();
    for (int t = 0; t < ntiles; t++) {
        unsigned char* cb = (t & 1) ? buf1 : buf0;
        float* hb = (t & 1) ? Hs1 : Hs0;
        float* sb = (t & 1) ? Cs1 : Cs0;
        const bool more = (t + 1) < ntiles;
        if (more) {
            const signed char* src = C + (size_t)(t + 1) * 128 * 96;
            #pragma unroll
            for (int i = 0; i < 3; i++) {
                int c = tid + i * 256, r = c / 6, cc = c % 6;
                st[i] = *(const uint4*)(src + (size_t)r * 96 + cc * 16);
            }
            if (tid < 128) { hst = H[(t + 1) * 128 + tid]; cst = CS[(t + 1) * 128 + tid]; }
        }
        #pragma unroll
        for (int np = 0; np < 8; np += 2) {
            unsigned b[2][6];
            #pragma unroll
            for (int j = 0; j < 2; j++) {
                int r = wn * 64 + (np + j) * 8 + (lane & 7);
                ldsm4(b[j][0], b[j][1], b[j][2], b[j][3], smem_u32(cb + r * LDB + (lane >> 3) * 16));
                ldsm2(b[j][4], b[j][5], smem_u32(cb + r * LDB + (4 + ((lane >> 3) & 1)) * 16));
            }
            int acc[4][2][2];
            #pragma unroll
            for (int mt = 0; mt < 4; mt++)
                #pragma unroll
                for (int j = 0; j < 2; j++) { acc[mt][j][0] = 0; acc[mt][j][1] = 0; }
            #pragma unroll
            for (int ks = 0; ks < 6; ks++)
                #pragma unroll
                for (int mt = 0; mt < 4; mt++)
                    #pragma unroll
                    for (int j = 0; j < 2; j++)
                        mma8816(acc[mt][j], a[mt][ks], b[j][ks]);
            #pragma unroll
            for (int j = 0; j < 2; j++) {
                int col = wn * 64 + (np + j) * 8 + (lane & 3) * 2;
                float2 h = *(const float2*)(hb + col);
                float2 cs = *(const float2*)(sb + col);
                int g = t * 128 + col;
                #pragma unroll
                for (int mt = 0; mt < 4; mt++) {
                    float d0 = h.x - (xr[mt] * cs.x) * (float)acc[mt][j][0];
                    float d1 = h.y - (xr[mt] * cs.y) * (float)acc[mt][j][1];
                    if (d0 < bv[mt]) { bv[mt] = d0; bi[mt] = g; }
                    if (d1 < bv[mt]) { bv[mt] = d1; bi[mt] = g + 1; }
                }
            }
        }
        if (more) {
            unsigned char* nb = (t & 1) ? buf0 : buf1;
            float* nh = (t & 1) ? Hs0 : Hs1;
            float* ns = (t & 1) ? Cs0 : Cs1;
            #pragma unroll
            for (int i = 0; i < 3; i++) {
                int c = tid + i * 256, r = c / 6, cc = c % 6;
                *(uint4*)(nb + r * LDB + cc * 16) = st[i];
            }
            if (tid < 128) { nh[tid] = hst; ns[tid] = cst; }
        }
        __syncthreads();
    }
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
            int r = wm * 32 + i * 8 + (lane >> 2);
            rv[r] = bv[i]; ri[r] = bi[i];
        }
    }
    __syncthreads();
    if (wn == 0 && (lane & 3) == 0) {
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int r = wm * 32 + i * 8 + (lane >> 2);
            float v = bv[i]; int id = bi[i];
            better(v, id, rv[r], ri[r]);
            if (row0 + r < n) out_idx[row0 + r] = id;
        }
    }
}
"""

_SMEM = 2 * 128 * 104 * 2 + 2 * 128 * 4
_SMEM8 = 2 * 128 * 112 + 4 * 128 * 4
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
        _MMA.update(cp=cp, np=np, f=f, f8=mod.get_function("assign_i8"))
        g = torch.Generator(device=device).manual_seed(1)
        x = torch.randn(1000, 96, device=device, generator=g)
        C = torch.randn(1024, 96, device=device, generator=g)
        H = 0.5 * (C * C).sum(1)
        xh, Ch = x.half(), C.half()
        a = _assign_mma_raw(xh, Ch, H)
        ref = (H[None, :] - xh.float() @ Ch.float().t()).argmin(1)
        _MMA["ok"] = bool((a.long() == ref).float().mean().item() > 0.99)
        xq, xs = _quant(x)
        cq, cs = _quant(C)
        a8 = _assign_i8_raw(xq, xs, cq, cs, H)
        _MMA["ok8"] = bool((a8.long() == ref).float().mean().item() > 0.97)
    except Exception as e:  # no CuPy / NVRTC: fall back to torch
        _MMA["err"] = repr(e)
    return _MMA["ok"]


def _assign_mma_raw(xh, Ch, H):
    cp, np, f = _MMA["cp"], _MMA["np"], _MMA["f"]
    n, k = xh.shape[0], Ch.shape[0]
    out = torch.empty(n, dtype=torch.int32, device=xh.device)
    with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
        f(((n + 127) // 128,), (256,),
          (cp.asarray(xh), cp.asarray(Ch), cp.asarray(H), cp.asarray(out), np.uint64(0), np.int32(n), np.int32(k)),
          shared_mem=_SMEM)
    return out


def _quant(x, chunk=1 << 20):
    """Symmetric per-row int8: x ~ s * q. Chunked so the temporaries stay small (about 0.4 GB per chunk)."""
    n = x.shape[0]
    q = torch.empty(x.shape, dtype=torch.int8, device=x.device)
    s = torch.empty(n, dtype=torch.float32, device=x.device)
    for i in range(0, n, chunk):
        xc = x[i:i + chunk]
        sc = xc.abs().amax(1).clamp_min(1e-12) / 127.0
        q[i:i + chunk] = torch.round(xc / sc[:, None]).to(torch.int8)
        s[i:i + chunk] = sc
    return q, s


def _assign_i8_raw(xq, xs, cq, cs, H):
    cp, np, f = _MMA["cp"], _MMA["np"], _MMA["f8"]
    n, k = xq.shape[0], cq.shape[0]
    out = torch.empty(n, dtype=torch.int32, device=xq.device)
    with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
        f(((n + 127) // 128,), (256,),
          (cp.asarray(xq), cp.asarray(xs), cp.asarray(cq), cp.asarray(cs), cp.asarray(H), cp.asarray(out),
           np.int32(n), np.int32(k)), shared_mem=_SMEM8)
    return out


def _assign_torch(xh, Ch, H, chunk=8192):
    CT = Ch.t()
    Hh = H.half()[None, :]
    res = torch.empty(xh.shape[0], device=xh.device, dtype=torch.int64)
    for s in range(0, xh.shape[0], chunk):
        res[s:s + chunk] = torch.addmm(Hh, xh[s:s + chunk], CT, beta=1, alpha=-1).argmin(1)
    return res


def assign(xh, Ch, H):
    """Index of the nearest centroid: argmin_j ||c_j||^2 / 2 - x . c_j  (fp16 inputs, fp32 accumulate)."""
    if _mma_ok() and Ch.shape[0] % 128 == 0 and xh.shape[1] == 96:
        return _assign_mma_raw(xh.contiguous(), Ch, H).long()
    return _assign_torch(xh, Ch, H)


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


class _RandomStream:
    """Random vectors with the stream interface; used only by prepare() to warm up every code path."""

    def __init__(self, n, d, device):
        g = torch.Generator(device=device).manual_seed(0)
        self.X = torch.randn(n, d, device=device, generator=g)
        self.n, self.d, self.device, self.pos = n, d, device, 0

    def sample(self, m):
        return self.X[torch.randperm(self.n, device=self.device)[:m]]

    def next_batch(self, B):
        if self.pos >= self.n:
            self.pos = 0
        x = self.X[self.pos:self.pos + B]
        self.pos += x.shape[0]
        return x


def prepare(d, k, device):
    """Not timed, gets no data: compile the kernel and run the whole fit() once on random vectors."""
    ok = _mma_build(device)
    print("solution_toukoursin: assign path =", ("int8 mma" if _MMA.get("ok8") and CFG["i8"] else "fp16 mma") if ok
          else "torch fallback (%s)" % _MMA.get("err"), flush=True)
    try:
        fit(_RandomStream(max(4 * k, 65536), d, device), k, 0)
        torch.cuda.synchronize(device)
    except Exception as e:
        print("solution_toukoursin: warm-up fit failed:", repr(e)[:200], flush=True)


def fit(stream, k, seed):
    torch.manual_seed(seed)
    n, dev = stream.n, stream.device
    _mma_build(dev)
    m = int(min(n, max(2 * k, CFG["wfrac"] * n)))
    inmem = CFG["fw"] > 0
    mf = int(min(n, max(m, CFG["fw"] * n))) if inmem else m
    P = CFG["wpasses"]
    Teq = 1.0 + P * m / n                                  # passes of compute, for the scaling laws
    B = _batch_size(n, k, Teq)
    a0 = _alpha0(n, k, B, Teq)
    Xs = stream.sample(mf)                                 # mf / n epochs, read once
    Xs = Xs.float() if Xs.dtype != torch.float32 else Xs
    use8 = CFG["i8"] > 0 and _mma_ok() and _MMA.get("ok8", False) and k % 128 == 0 and stream.d == 96
    Xh = None if (use8 and CFG["i8"] == 2) else Xs.half()
    if use8:
        Xq, Xqs = _quant(Xs)
    gen = torch.Generator(device=dev).manual_seed(seed + 1)
    C = Xs[:k].clone()                                     # init: k random distinct vectors
    steps_w = int(round(P * m / B))
    nf = mf if inmem else n                                # size of the final exact pass
    steps = steps_w + int(math.ceil(nf / B))
    N0 = CFG["n0"] * B / k
    S = C * N0
    N = torch.full((k,), N0, device=dev, dtype=torch.float32)
    Sf = torch.zeros_like(C)                               # sums over the final full pass
    Nf = torch.zeros(k, device=dev, dtype=torch.float32)
    s = torch.empty_like(C)
    cnt = torch.empty(k, device=dev, dtype=torch.float32)
    ones = torch.ones(B, device=dev, dtype=torch.float32)
    perm = torch.randperm(m, device=dev, generator=gen)
    pos, seen, am = 0, 0, CFG["amin"]
    for t in range(steps):
        alpha = a0 * (am + (1 - am) * 0.5 * (1 + math.cos(math.pi * t / max(1, steps - 1))))
        if t < steps_w:                                    # phase 1: passes over the sample
            if pos + B > m:
                perm = torch.randperm(m, device=dev, generator=gen)   # warm-up uses the first m rows (a random subset)
                pos = 0
            idx = perm[pos:pos + B]
            pos += B
            xf = Xs[idx]
            xh = Xh[idx] if Xh is not None else None
            if use8:
                xq, xqs = Xq[idx], Xqs[idx]
        elif inmem:                                        # phase 2 (in memory): one shuffled pass over all mf rows
            if seen >= nf:
                break
            if seen == 0:
                fperm = torch.randperm(mf, device=dev, generator=gen)
            idx = fperm[seen:seen + B]
            seen += int(idx.shape[0])
            xf = Xs[idx]
            if use8 and CFG["i8"] == 2:
                xq, xqs = Xq[idx], Xqs[idx]
            else:
                xh = Xs[idx].half()
        else:                                              # phase 2: one pass over all data
            if seen >= n:
                break
            x = stream.next_batch(min(B, n - seen))
            seen += int(x.shape[0])
            xf = x.float() if x.dtype != torch.float32 else x
            if use8 and CFG["i8"] == 2:
                xq, xqs = _quant(xf)
            else:
                xh = xf.half()
        H = 0.5 * (C * C).sum(1)
        if use8 and (t < steps_w or CFG["i8"] == 2):
            cq, cqs = _quant(C)
            a = _assign_i8_raw(xq, xqs, cq, cqs, H).long()
        else:
            a = assign(xh, C.half(), H)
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
    while not inmem and seen < n:                          # safety: finish the pass
        x = stream.next_batch(min(B, n - seen))
        seen += int(x.shape[0])
        xf = x.float()
        a = assign(xf.half(), C.half(), 0.5 * (C * C).sum(1))
        Sf.index_add_(0, a, xf)
        Nf.index_add_(0, a, ones[:a.shape[0]])
    nz = Nf > 0
    return torch.where(nz[:, None], Sf / Nf.clamp_min(1)[:, None], C)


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
