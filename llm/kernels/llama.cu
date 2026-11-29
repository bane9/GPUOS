// Llama-3.2 decode kernels (single-token / batch=1). Weights are F16, math F32.
// Compiled to a cubin and driven from the C forward pass via direct ioctls.
#include <cuda_fp16.h>

extern "C" {

// x[i] = token_embd[tok*dim + i]
__global__ void embed(float *x, const half *emb, int tok, int dim)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) x[i] = __half2float(emb[(long)tok * dim + i]);
}

// RMSNorm: out = x * w / sqrt(mean(x^2)+eps). Single thread (launch 1x1).
__global__ void rmsnorm(float *out, const float *x, const float *w, int dim, float eps)
{
    if (blockIdx.x || threadIdx.x) return;
    float ss = 0.f;
    for (int i = 0; i < dim; i++) ss += x[i] * x[i];
    float r = rsqrtf(ss / dim + eps);
    for (int i = 0; i < dim; i++) out[i] = x[i] * r * w[i];
}

// GEMV: out[o] = sum_i W[o*n_in+i] * x[i], W is F16 row-major [n_out][n_in].
__global__ void matvec(float *out, const half *W, const float *x, int n_out, int n_in)
{
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= n_out) return;
    const half *row = W + (long)o * n_in;
    float acc = 0.f;
    for (int i = 0; i < n_in; i++) acc += __half2float(row[i]) * x[i];
    out[o] = acc;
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

// Softmax over [0..pos] per head. One thread per head (launch n_heads x 1).
__global__ void attn_softmax(float *scores, int pos, int seqmax)
{
    int h = blockIdx.x * blockDim.x + threadIdx.x;
    float *s = scores + (long)h * seqmax;
    float mx = -1e30f;
    for (int t = 0; t <= pos; t++) mx = fmaxf(mx, s[t]);
    float sum = 0.f;
    for (int t = 0; t <= pos; t++) { float e = expf(s[t] - mx); s[t] = e; sum += e; }
    float inv = 1.0f / sum;
    for (int t = 0; t <= pos; t++) s[t] *= inv;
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

// argmax over logits. One block.
__global__ void argmax(int *out, const float *logits, int n)
{
    __shared__ float bv[1024]; __shared__ int bi[1024];
    float best = -1e30f; int bidx = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) if (logits[i] > best) { best = logits[i]; bidx = i; }
    bv[threadIdx.x] = best; bi[threadIdx.x] = bidx; __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k && bv[threadIdx.x + k] > bv[threadIdx.x]) { bv[threadIdx.x] = bv[threadIdx.x + k]; bi[threadIdx.x] = bi[threadIdx.x + k]; }
        __syncthreads();
    }
    if (threadIdx.x == 0) *out = bi[0];
}

} // extern "C"
