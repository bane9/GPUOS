/* Llama-3.2 GPU forward pass. See forward.h. */
#include "forward.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CEIL_DIV(a, b) (((a) + (b) - 1) / (b))

/* CUDA kernel-argument packing (natural alignment within the param bank). */
typedef struct
{
    uint8_t buf[256];
    uint32_t off;
} args_t;
static void a_reset(args_t *a)
{
    a->off = 0;
}
static void a_ptr(args_t *a, uint64_t v)
{
    a->off = (a->off + 7) & ~7u;
    memcpy(a->buf + a->off, &v, 8);
    a->off += 8;
}
static void a_i32(args_t *a, int32_t v)
{
    a->off = (a->off + 3) & ~3u;
    memcpy(a->buf + a->off, &v, 4);
    a->off += 4;
}
static void a_f32(args_t *a, float v)
{
    a->off = (a->off + 3) & ~3u;
    memcpy(a->buf + a->off, &v, 4);
    a->off += 4;
}

static int upload(nvrm_t *rm, const gguf_ctx_t *g, const char *name, nvbuf_t *out)
{
    const gguf_tensor_t *t = gguf_tensor(g, name);
    if (!t)
    {
        fprintf(stderr, "missing tensor %s\n", name);
        return -1;
    }
    if (nvmem_alloc(rm, t->nbytes, 1, out) != 0)
    {
        fprintf(stderr, "alloc %s failed\n", name);
        return -1;
    }
    memcpy((void *)out->cpu, t->data, t->nbytes);
    nvmem_drop_cpu(out); /* GPU-resident from here on */
    return 0;
}

int llama_load(llama_t *m, nvrm_t *rm, nvcompute_t *cc, const gguf_ctx_t *g, const uint8_t *cubin,
               uint64_t clen)
{
    memset(m, 0, sizeof *m);
    m->rm = rm;
    m->cc = cc;

    llama_cfg_t *c = &m->cfg;
    uint32_t u;
    c->dim = (gguf_meta_u32(g, "llama.embedding_length", &u) == 0) ? u : 2048;
    c->n_layers = (gguf_meta_u32(g, "llama.block_count", &u) == 0) ? u : 16;
    c->n_heads = (gguf_meta_u32(g, "llama.attention.head_count", &u) == 0) ? u : 32;
    c->n_kv = (gguf_meta_u32(g, "llama.attention.head_count_kv", &u) == 0) ? u : 8;
    c->ffn = (gguf_meta_u32(g, "llama.feed_forward_length", &u) == 0) ? u : 8192;
    c->vocab = (gguf_meta_u32(g, "llama.vocab_size", &u) == 0) ? u : 128256;
    c->head_dim = c->dim / c->n_heads;
    c->kv_dim = c->n_kv * c->head_dim;
    c->max_seq = 2048;
    if (gguf_meta_f32(g, "llama.attention.layer_norm_rms_epsilon", &c->eps) != 0)
        c->eps = 1e-5f;
    if (gguf_meta_f32(g, "llama.rope.freq_base", &c->rope_theta) != 0)
        c->rope_theta = 500000.0f;

    /* kernels */
    struct
    {
        nvprog_t *p;
        const char *n;
    } ks[] = {
        {&m->k_embed, "embed"},           {&m->k_rmsnorm, "rmsnorm"},  {&m->k_matvec, "matvec"},
        {&m->k_matvec_acc, "matvec_acc"}, {&m->k_qkv, "qkv"},          {&m->k_ffn, "ffn"},
        {&m->k_rope_kv, "rope_kv"},       {&m->k_flash, "flash_attn"}, {&m->k_argmax, "argmax"},
    };
    for (unsigned i = 0; i < sizeof ks / sizeof ks[0]; i++)
        if (nvprog_load(cc, cubin, clen, ks[i].n, ks[i].p) != 0)
        {
            fprintf(stderr, "load kernel %s failed\n", ks[i].n);
            return -1;
        }

    /* weights */
    if (upload(rm, g, "token_embd.weight", &m->tok_embd))
        return -1;
    if (upload(rm, g, "output_norm.weight", &m->out_norm))
        return -1;
    char nm[64];
    for (uint32_t L = 0; L < c->n_layers; L++)
    {
        llama_layer_t *ly = &m->layers[L];
        struct
        {
            const char *suf;
            nvbuf_t *b;
        } ts[] = {
            {"attn_norm", &ly->attn_norm}, {"attn_q", &ly->wq},      {"attn_k", &ly->wk},
            {"attn_v", &ly->wv},           {"attn_output", &ly->wo}, {"ffn_norm", &ly->ffn_norm},
            {"ffn_gate", &ly->wgate},      {"ffn_up", &ly->wup},     {"ffn_down", &ly->wdown},
        };
        for (unsigned i = 0; i < sizeof ts / sizeof ts[0]; i++)
        {
            snprintf(nm, sizeof nm, "blk.%u.%s.weight", L, ts[i].suf);
            if (upload(rm, g, nm, ts[i].b))
                return -1;
        }
    }

    /* kv cache + scratch */
    uint64_t kvc = (uint64_t)c->n_layers * c->max_seq * c->kv_dim * sizeof(float);
    if (nvmem_alloc(rm, kvc, 0, &m->kcache) || nvmem_alloc(rm, kvc, 0, &m->vcache))
        return -1;
    if (nvmem_alloc(rm, c->dim * 4, 0, &m->x) || nvmem_alloc(rm, c->dim * 4, 0, &m->xn) ||
        nvmem_alloc(rm, c->dim * 4, 0, &m->q) || nvmem_alloc(rm, c->kv_dim * 4, 0, &m->k) ||
        nvmem_alloc(rm, c->kv_dim * 4, 0, &m->v) || nvmem_alloc(rm, c->dim * 4, 0, &m->att) ||
        nvmem_alloc(rm, c->dim * 4, 0, &m->proj) || nvmem_alloc(rm, c->ffn * 4, 0, &m->hg) ||
        nvmem_alloc(rm, c->ffn * 4, 0, &m->hu) || nvmem_alloc(rm, c->ffn * 4, 0, &m->hb) ||
        nvmem_alloc(rm, c->dim * 4, 0, &m->ffout) ||
        nvmem_alloc(rm, (uint64_t)c->n_heads * c->max_seq * 4, 0, &m->scores) ||
        nvmem_alloc(rm, c->vocab * 4, 0, &m->logits) || /* GPU-only now */
        nvmem_alloc(rm, 0x1000, 1, &m->argmax_out))     /* 1 int, CPU-read */
        return -1;
    return 0;
}

static int matvec(llama_t *m, nvbuf_t *out, nvbuf_t *W, nvbuf_t *x, uint32_t n_out, uint32_t n_in)
{
    args_t a;
    a_reset(&a);
    a_ptr(&a, out->gpu_va);
    a_ptr(&a, W->gpu_va);
    a_ptr(&a, x->gpu_va);
    a_i32(&a, (int)n_out);
    a_i32(&a, (int)n_in);
    /* warp (32 threads) per output row; 128-thread blocks = 4 rows/block */
    return nvprog_launch(&m->k_matvec, CEIL_DIV(n_out * 32, 128), 1, 1, 128, 1, 1, a.buf, a.off);
}

/* out += W·x (projection folded with a residual add) */
static int matvec_acc(llama_t *m, nvbuf_t *out, nvbuf_t *W, nvbuf_t *x, uint32_t n_out,
                      uint32_t n_in)
{
    args_t a;
    a_reset(&a);
    a_ptr(&a, out->gpu_va);
    a_ptr(&a, W->gpu_va);
    a_ptr(&a, x->gpu_va);
    a_i32(&a, (int)n_out);
    a_i32(&a, (int)n_in);
    return nvprog_launch(&m->k_matvec_acc, CEIL_DIV(n_out * 32, 128), 1, 1, 128, 1, 1, a.buf,
                         a.off);
}

static int rmsnorm(llama_t *m, nvbuf_t *out, nvbuf_t *x, nvbuf_t *w)
{
    args_t a;
    a_reset(&a);
    a_ptr(&a, out->gpu_va);
    a_ptr(&a, x->gpu_va);
    a_ptr(&a, w->gpu_va);
    a_i32(&a, (int)m->cfg.dim);
    a_f32(&a, m->cfg.eps);
    return nvprog_launch(&m->k_rmsnorm, 1, 1, 1, 32, 1, 1, a.buf, a.off);
}

#define DBG(step)                                                                                  \
    do                                                                                             \
    {                                                                                              \
        if (getenv("LLAMA_DBG"))                                                                   \
            fprintf(stderr, "[decode L%u] %s\n", _L, step);                                        \
    } while (0)

int llama_decode(llama_t *m, int token, int pos)
{
    llama_cfg_t *c = &m->cfg;
    args_t a;
    const uint32_t dim = c->dim, kvd = c->kv_dim, ffn = c->ffn;
    unsigned _L = 99;

    /* batch the whole token's kernels into one GPU submission (one CPU wait). */
    nvcompute_begin(m->cc);

    /* embed */
    DBG("embed");
    a_reset(&a);
    a_ptr(&a, m->x.gpu_va);
    a_ptr(&a, m->tok_embd.gpu_va);
    a_i32(&a, token);
    a_i32(&a, (int)dim);
    if (nvprog_launch(&m->k_embed, CEIL_DIV(dim, 256), 1, 1, 256, 1, 1, a.buf, a.off))
    {
        fprintf(stderr, "embed launch failed\n");
        return -1;
    }

    for (uint32_t L = 0; L < c->n_layers; L++)
    {
        llama_layer_t *ly = &m->layers[L];
        _L = L;
        uint64_t kc = m->kcache.gpu_va + (uint64_t)L * c->max_seq * kvd * 4;
        uint64_t vc = m->vcache.gpu_va + (uint64_t)L * c->max_seq * kvd * 4;

        DBG("attn_norm");
        if (rmsnorm(m, &m->xn, &m->x, &ly->attn_norm))
            return -1;
        DBG("qkv");
        a_reset(&a);
        a_ptr(&a, m->q.gpu_va);
        a_ptr(&a, m->k.gpu_va);
        a_ptr(&a, m->v.gpu_va);
        a_ptr(&a, ly->wq.gpu_va);
        a_ptr(&a, ly->wk.gpu_va);
        a_ptr(&a, ly->wv.gpu_va);
        a_ptr(&a, m->xn.gpu_va);
        a_i32(&a, (int)dim);
        a_i32(&a, (int)kvd);
        a_i32(&a, (int)dim);
        if (nvprog_launch(&m->k_qkv, CEIL_DIV((dim + 2 * kvd) * 32, 128), 1, 1, 128, 1, 1, a.buf,
                          a.off))
            return -1;

        /* fused RoPE(q) + RoPE(k) + KV-cache store */
        DBG("rope_kv");
        a_reset(&a);
        a_ptr(&a, m->q.gpu_va);
        a_ptr(&a, m->k.gpu_va);
        a_ptr(&a, m->v.gpu_va);
        a_ptr(&a, kc);
        a_ptr(&a, vc);
        a_i32(&a, (int)c->n_heads);
        a_i32(&a, (int)c->n_kv);
        a_i32(&a, (int)c->head_dim);
        a_i32(&a, pos);
        a_f32(&a, c->rope_theta);
        a_i32(&a, (int)kvd);
        {
            uint32_t rk_threads = c->n_heads * c->head_dim / 2 + c->n_kv * c->head_dim / 2 + kvd;
            if (nvprog_launch(&m->k_rope_kv, CEIL_DIV(rk_threads, 256), 1, 1, 256, 1, 1, a.buf,
                              a.off))
                return -1;
        }

        /* fused flash attention (scores + softmax + weighted sum of v) */
        float scale = 1.0f / sqrtf((float)c->head_dim);
        DBG("flash_attn");
        a_reset(&a);
        a_ptr(&a, m->att.gpu_va);
        a_ptr(&a, m->q.gpu_va);
        a_ptr(&a, kc);
        a_ptr(&a, vc);
        a_i32(&a, pos);
        a_i32(&a, (int)c->n_heads);
        a_i32(&a, (int)c->n_kv);
        a_i32(&a, (int)c->head_dim);
        a_i32(&a, (int)kvd);
        a_f32(&a, scale);
        if (nvprog_launch(&m->k_flash, c->n_heads, 1, 1, 32, 1, 1, a.buf, a.off))
            return -1;
        /* attn output projection folded with the residual add: x += Wo·att */
        DBG("wo");
        if (matvec_acc(m, &m->x, &ly->wo, &m->att, dim, dim))
            return -1;

        /* FFN: norm, fused gate+up+SwiGLU, then down folded with the residual */
        DBG("ffn_norm");
        if (rmsnorm(m, &m->xn, &m->x, &ly->ffn_norm))
            return -1;
        DBG("ffn");
        a_reset(&a);
        a_ptr(&a, m->hb.gpu_va);
        a_ptr(&a, ly->wgate.gpu_va);
        a_ptr(&a, ly->wup.gpu_va);
        a_ptr(&a, m->xn.gpu_va);
        a_i32(&a, (int)ffn);
        a_i32(&a, (int)dim);
        if (nvprog_launch(&m->k_ffn, CEIL_DIV(ffn * 32, 128), 1, 1, 128, 1, 1, a.buf, a.off))
            return -1;
        DBG("down");
        if (matvec_acc(m, &m->x, &ly->wdown, &m->hb, dim, ffn))
            return -1;
    }

    /* final norm + logits (tied embeddings) */
    if (rmsnorm(m, &m->xn, &m->x, &m->out_norm))
        return -1;
    if (matvec(m, &m->logits, &m->tok_embd, &m->xn, c->vocab, dim))
        return -1;

    /* GPU argmax -> argmax_out[0] (so the CPU reads back one int, not 513 KB) */
    a_reset(&a);
    a_ptr(&a, m->argmax_out.gpu_va);
    a_ptr(&a, m->logits.gpu_va);
    a_i32(&a, (int)c->vocab);
    if (nvprog_launch(&m->k_argmax, 1, 1, 1, 32, 1, 1, a.buf, a.off))
        return -1;

    /* run the whole batch and wait once */
    if (nvcompute_end(m->cc))
        return -1;
    return *(volatile int *)m->argmax_out.cpu;
}

void llama_free(llama_t *m)
{
    nvprog_t *ps[] = {&m->k_embed, &m->k_rmsnorm, &m->k_matvec, &m->k_matvec_acc, &m->k_qkv,
                      &m->k_ffn,   &m->k_rope_kv, &m->k_flash,  &m->k_argmax};
    for (unsigned i = 0; i < sizeof ps / sizeof ps[0]; i++)
        nvprog_free(ps[i]);
    /* VRAM buffers are reclaimed when the RM client is freed at nvrm_close. */
    memset(m, 0, sizeof *m);
}
