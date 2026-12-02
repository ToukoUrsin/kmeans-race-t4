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
