// Llama-3.2 decode kernels (single-token / batch=1). Weights are F16, math F32.
// Compiled to a cubin and driven from the C forward pass via direct ioctls.
#include <cuda_fp16.h>

// Warp cooperative GEMV of one weight row (n_in F16) against x (float), with
// int4 (8-wide) coalesced loads and a shuffle reduction. The full dot product
// ends up in lane 0 (other lanes hold partials). n_in must be a multiple of 8.
__device__ __forceinline__ float warp_gemv(const half *Wrow, const float4 *x4, int n8, int lane)
{
    const int4 *r = (const int4 *)Wrow;
    float acc = 0.f;
    for (int i = lane; i < n8; i += 32) {
        int4 wi = r[i];
        const half2 *h = (const half2 *)&wi;
        float4 xa = x4[2 * i], xb = x4[2 * i + 1];
        float2 a0 = __half22float2(h[0]), a1 = __half22float2(h[1]);
        float2 a2 = __half22float2(h[2]), a3 = __half22float2(h[3]);
        acc += a0.x * xa.x + a0.y * xa.y + a1.x * xa.z + a1.y * xa.w
             + a2.x * xb.x + a2.y * xb.y + a3.x * xb.z + a3.y * xb.w;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    return acc;
}

extern "C" {

// x[i] = token_embd[tok*dim + i]
__global__ void embed(float *x, const half *emb, int tok, int dim)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) x[i] = __half2float(emb[(long)tok * dim + i]);
}

// RMSNorm: out = x * w / sqrt(mean(x^2)+eps). One warp (launch 32x1), lanes
// stride x with a shuffle reduction — no shared memory needed.
__global__ void rmsnorm(float *out, const float *x, const float *w, int dim, float eps)
{
    int lane = threadIdx.x & 31;
    float ss = 0.f;
    for (int i = lane; i < dim; i += 32) ss += x[i] * x[i];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    ss = __shfl_sync(0xffffffffu, ss, 0);   /* broadcast the total */
    float r = rsqrtf(ss / dim + eps);
    for (int i = lane; i < dim; i += 32) out[i] = x[i] * r * w[i];
}

// GEMV: out[o] = sum_i W[o*n_in+i] * x[i], W is F16 row-major [n_out][n_in].
// One warp per output row. Each lane reads 8 F16 weights at a time (one int4 =
// 16 B, so 32 lanes = a 512 B coalesced burst) and 8 matching x floats, giving
// high memory-level parallelism, then a warp-shuffle reduction. Requires
// n_in % 8 == 0. Launch with blockDim a multiple of 32 and n_out*32 threads.
// out[o] = W[o]·x. One warp per output row. Launch n_out*32 threads.
__global__ void matvec(float *out, const half *W, const float *x, int n_out, int n_in)
{
    int o = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (o >= n_out) return;
    float acc = warp_gemv(W + (long)o * n_in, (const float4 *)x, n_in >> 3, lane);
    if (lane == 0) out[o] = acc;
}

// out[o] += W[o]·x — folds a residual add into the projection (saves a kernel).
__global__ void matvec_acc(float *out, const half *W, const float *x, int n_out, int n_in)
{
    int o = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (o >= n_out) return;
    float acc = warp_gemv(W + (long)o * n_in, (const float4 *)x, n_in >> 3, lane);
    if (lane == 0) out[o] += acc;
}

// Fused Q/K/V projection: one launch produces q (n_q rows), k and v (n_kv rows
// each) from the same input. Warp index selects which matrix/row.
__global__ void qkv(float *q, float *k, float *v, const half *Wq, const half *Wk, const half *Wv,
                    const float *x, int n_q, int n_kv, int n_in)
{
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (row >= n_q + 2 * n_kv) return;
    const half *W; float *out; int o;
    if (row < n_q)            { W = Wq; out = q; o = row; }
    else if (row < n_q + n_kv){ W = Wk; out = k; o = row - n_q; }
    else                      { W = Wv; out = v; o = row - n_q - n_kv; }
    float acc = warp_gemv(W + (long)o * n_in, (const float4 *)x, n_in >> 3, lane);
    if (lane == 0) out[o] = acc;
}

// Fused FFN gate+up+SwiGLU: hb[o] = silu(Wg[o]·x) * (Wu[o]·x), one launch.
__global__ void ffn(float *hb, const half *Wg, const half *Wu, const float *x, int n_ff, int n_in)
{
    int o = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (o >= n_ff) return;
    const float4 *x4 = (const float4 *)x;
    int n8 = n_in >> 3;
    float ga = warp_gemv(Wg + (long)o * n_in, x4, n8, lane);
    float ua = warp_gemv(Wu + (long)o * n_in, x4, n8, lane);
    if (lane == 0) hb[o] = (ga / (1.0f + expf(-ga))) * ua;
}

// RoPE (llama.cpp NORM: interleaved consecutive pairs). In-place over nh heads.
__global__ void rope(float *vec, int nh, int hd, int pos, float theta)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half = hd / 2;
    if (idx >= nh * half) return;
    int h = idx / half, j = idx % half;
    float freq = powf(theta, -2.0f * j / hd);
    float ang = pos * freq, c = cosf(ang), s = sinf(ang);
    float *b = vec + (long)h * hd;
    float x0 = b[2 * j], x1 = b[2 * j + 1];
    b[2 * j]     = x0 * c - x1 * s;
    b[2 * j + 1] = x0 * s + x1 * c;
}

// Append current k,v into the per-layer cache at position `pos`.
__global__ void kv_store(float *kc, float *vc, const float *k, const float *v, int pos, int kvdim)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < kvdim) { kc[(long)pos * kvdim + i] = k[i]; vc[(long)pos * kvdim + i] = v[i]; }
}

// scores[h, t] = scale * dot(q_h, k_cache[t, kvh]) for t in [0..pos].
__global__ void attn_scores(float *scores, const float *q, const float *kc,
                            int pos, int n_heads, int n_kv, int hd, int seqmax, float scale)
{
    int h = blockIdx.x;
    int t = blockIdx.y * blockDim.x + threadIdx.x;
    if (h >= n_heads || t > pos) return;
    int kvh = h / (n_heads / n_kv);
    const float *qh = q + (long)h * hd;
    const float *kt = kc + (long)t * (n_kv * hd) + (long)kvh * hd;
    float acc = 0.f;
    for (int d = 0; d < hd; d++) acc += qh[d] * kt[d];
    scores[(long)h * seqmax + t] = acc * scale;
}

// Softmax over [0..pos] per head. One warp per head (launch n_heads blocks of 32)
// with shuffle max/sum reductions.
__global__ void attn_softmax(float *scores, int pos, int seqmax)
{
    int h = blockIdx.x, lane = threadIdx.x & 31;
    float *s = scores + (long)h * seqmax;
    float mx = -1e30f;
    for (int t = lane; t <= pos; t += 32) mx = fmaxf(mx, s[t]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, o));
    mx = __shfl_sync(0xffffffffu, mx, 0);
    float sum = 0.f;
    for (int t = lane; t <= pos; t += 32) { float e = expf(s[t] - mx); s[t] = e; sum += e; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
    sum = __shfl_sync(0xffffffffu, sum, 0);
    float inv = 1.0f / sum;
    for (int t = lane; t <= pos; t += 32) s[t] *= inv;
}

// out[h, d] = sum_t softmax[h,t] * v_cache[t, kvh, d]. One block per head.
__global__ void attn_out(float *out, const float *scores, const float *vc,
                         int pos, int n_heads, int n_kv, int hd, int seqmax)
{
    int h = blockIdx.x, d = threadIdx.x;
    if (h >= n_heads || d >= hd) return;
    int kvh = h / (n_heads / n_kv);
    const float *s = scores + (long)h * seqmax;
    float acc = 0.f;
    for (int t = 0; t <= pos; t++) acc += s[t] * vc[(long)t * (n_kv * hd) + (long)kvh * hd + d];
    out[(long)h * hd + d] = acc;
}

// x += y
__global__ void add_inplace(float *x, const float *y, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}

// SwiGLU: h[i] = silu(g[i]) * u[i]
__global__ void swiglu(float *h, const float *g, const float *u, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float x = g[i]; h[i] = (x / (1.0f + expf(-x))) * u[i]; }
}

// Fused RoPE(q) + RoPE(k) + KV-cache store in one launch. Threads cover q's
// rotation pairs, then k's pairs (writing the rotated k into the cache), then a
// plain copy of v into the cache.
__global__ void rope_kv(float *q, float *k, const float *v, float *kc, float *vc, int n_heads,
                        int n_kv, int hd, int pos, float theta, int kvd)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half = hd / 2;
    int qp = n_heads * half, kp = n_kv * half;
    if (idx < qp) {
        int h = idx / half, j = idx % half;
        float f = powf(theta, -2.0f * j / hd), c = cosf(pos * f), s = sinf(pos * f);
        float *b = q + (long)h * hd;
        float x0 = b[2 * j], x1 = b[2 * j + 1];
        b[2 * j] = x0 * c - x1 * s;
        b[2 * j + 1] = x0 * s + x1 * c;
    } else if (idx < qp + kp) {
        int l = idx - qp, h = l / half, j = l % half;
        float f = powf(theta, -2.0f * j / hd), c = cosf(pos * f), s = sinf(pos * f);
        float *b = k + (long)h * hd;
        float x0 = b[2 * j], x1 = b[2 * j + 1];
        float r0 = x0 * c - x1 * s, r1 = x0 * s + x1 * c;
        b[2 * j] = r0;
        b[2 * j + 1] = r1;
        float *d = kc + (long)pos * kvd + (long)h * hd;
        d[2 * j] = r0;
        d[2 * j + 1] = r1;
    } else if (idx < qp + kp + kvd) {
        int i = idx - qp - kp;
        vc[(long)pos * kvd + i] = v[i];
    }
}

// Fused flash attention for head_dim==64: one warp per query head, online
// softmax over positions [0..pos], no intermediate scores buffer. Each lane owns
// output dims {lane, lane+32}. Launch n_heads blocks of 32 threads.
__global__ void flash_attn(float *out, const float *q, const float *kc, const float *vc, int pos,
                           int n_heads, int n_kv, int hd, int kvd, float scale)
{
    int h = blockIdx.x, lane = threadIdx.x & 31;
    int kvh = h / (n_heads / n_kv);
    const float *qh = q + (long)h * hd;
    int d0 = lane, d1 = lane + 32;
    float q0 = qh[d0], q1 = qh[d1];
    float m = -1e30f, l = 0.f, a0 = 0.f, a1 = 0.f;
    for (int t = 0; t <= pos; t++) {
        const float *kt = kc + (long)t * kvd + (long)kvh * hd;
        float part = q0 * kt[d0] + q1 * kt[d1];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) part += __shfl_down_sync(0xffffffffu, part, o);
        float s = __shfl_sync(0xffffffffu, part, 0) * scale;
        float mn = fmaxf(m, s);
        float corr = __expf(m - mn), p = __expf(s - mn);
        l = l * corr + p;
        const float *vt = vc + (long)t * kvd + (long)kvh * hd;
        a0 = a0 * corr + p * vt[d0];
        a1 = a1 * corr + p * vt[d1];
        m = mn;
    }
    out[(long)h * hd + d0] = a0 / l;
    out[(long)h * hd + d1] = a1 / l;
}

// argmax over logits -> out[0]. One warp (launch 32x1), shuffle reduction, so the
// CPU reads back a single int instead of the whole logits vector from VRAM.
__global__ void argmax(int *out, const float *logits, int n)
{
    int lane = threadIdx.x & 31;
    float best = -1e30f; int bi = 0;
    for (int i = lane; i < n; i += 32) if (logits[i] > best) { best = logits[i]; bi = i; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float ob = __shfl_down_sync(0xffffffffu, best, o);
        int oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (ob > best) { best = ob; bi = oi; }
    }
    if (lane == 0) out[0] = bi;
}

} // extern "C"
