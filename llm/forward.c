/* Llama-3.2 GPU forward pass. See forward.h. */
#include "forward.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
        {&m->k_embed, "embed"},          {&m->k_rmsnorm, "rmsnorm"},
        {&m->k_matvec, "matvec"},        {&m->k_rope, "rope"},
        {&m->k_kv, "kv_store"},          {&m->k_scores, "attn_scores"},
        {&m->k_softmax, "attn_softmax"}, {&m->k_attnout, "attn_out"},
        {&m->k_add, "add_inplace"},      {&m->k_swiglu, "swiglu"},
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
        nvmem_alloc(rm, c->vocab * 4, 1, &m->logits))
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
    return nvprog_launch(&m->k_matvec, CEIL_DIV(n_out, 256), 1, 1, 256, 1, 1, a.buf, a.off);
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
    return nvprog_launch(&m->k_rmsnorm, 1, 1, 1, 1, 1, 1, a.buf, a.off);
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
        DBG("q");
        if (matvec(m, &m->q, &ly->wq, &m->xn, dim, dim))
            return -1;
        DBG("k");
        if (matvec(m, &m->k, &ly->wk, &m->xn, kvd, dim))
            return -1;
        DBG("v");
        if (matvec(m, &m->v, &ly->wv, &m->xn, kvd, dim))
            return -1;

        /* rope q and k */
        DBG("rope_q");
        a_reset(&a);
        a_ptr(&a, m->q.gpu_va);
        a_i32(&a, (int)c->n_heads);
        a_i32(&a, (int)c->head_dim);
        a_i32(&a, pos);
        a_f32(&a, c->rope_theta);
        if (nvprog_launch(&m->k_rope, CEIL_DIV(c->n_heads * c->head_dim / 2, 256), 1, 1, 256, 1, 1,
                          a.buf, a.off))
            return -1;
        DBG("rope_k");
        a_reset(&a);
        a_ptr(&a, m->k.gpu_va);
        a_i32(&a, (int)c->n_kv);
        a_i32(&a, (int)c->head_dim);
        a_i32(&a, pos);
        a_f32(&a, c->rope_theta);
        if (nvprog_launch(&m->k_rope, CEIL_DIV(c->n_kv * c->head_dim / 2, 256), 1, 1, 256, 1, 1,
                          a.buf, a.off))
            return -1;

        /* store k,v into cache (use raw gpu addresses for cache slices) */
        DBG("kv_store");
        a_reset(&a);
        a_ptr(&a, kc);
        a_ptr(&a, vc);
        a_ptr(&a, m->k.gpu_va);
        a_ptr(&a, m->v.gpu_va);
        a_i32(&a, pos);
        a_i32(&a, (int)kvd);
        if (nvprog_launch(&m->k_kv, CEIL_DIV(kvd, 256), 1, 1, 256, 1, 1, a.buf, a.off))
            return -1;

        /* attention */
        float scale = 1.0f / sqrtf((float)c->head_dim);
        DBG("scores");
        a_reset(&a);
        a_ptr(&a, m->scores.gpu_va);
        a_ptr(&a, m->q.gpu_va);
        a_ptr(&a, kc);
        a_i32(&a, pos);
        a_i32(&a, (int)c->n_heads);
        a_i32(&a, (int)c->n_kv);
        a_i32(&a, (int)c->head_dim);
        a_i32(&a, (int)c->max_seq);
        a_f32(&a, scale);
        if (nvprog_launch(&m->k_scores, c->n_heads, CEIL_DIV(pos + 1, 256), 1, 256, 1, 1, a.buf,
                          a.off))
            return -1;

        DBG("softmax");
        a_reset(&a);
        a_ptr(&a, m->scores.gpu_va);
        a_i32(&a, pos);
        a_i32(&a, (int)c->max_seq);
        if (nvprog_launch(&m->k_softmax, c->n_heads, 1, 1, 1, 1, 1, a.buf, a.off))
            return -1;

        DBG("attn_out");
        a_reset(&a);
        a_ptr(&a, m->att.gpu_va);
        a_ptr(&a, m->scores.gpu_va);
        a_ptr(&a, vc);
        a_i32(&a, pos);
        a_i32(&a, (int)c->n_heads);
        a_i32(&a, (int)c->n_kv);
        a_i32(&a, (int)c->head_dim);
        a_i32(&a, (int)c->max_seq);
        if (nvprog_launch(&m->k_attnout, c->n_heads, 1, 1, c->head_dim, 1, 1, a.buf, a.off))
            return -1;
        DBG("wo");
        if (matvec(m, &m->proj, &ly->wo, &m->att, dim, dim))
            return -1;
        /* x += proj */
        a_reset(&a);
        a_ptr(&a, m->x.gpu_va);
        a_ptr(&a, m->proj.gpu_va);
        a_i32(&a, (int)dim);
        if (nvprog_launch(&m->k_add, CEIL_DIV(dim, 256), 1, 1, 256, 1, 1, a.buf, a.off))
            return -1;

        /* FFN */
        DBG("ffn_norm");
        if (rmsnorm(m, &m->xn, &m->x, &ly->ffn_norm))
            return -1;
        DBG("gate");
        if (matvec(m, &m->hg, &ly->wgate, &m->xn, ffn, dim))
            return -1;
        DBG("up");
        if (matvec(m, &m->hu, &ly->wup, &m->xn, ffn, dim))
            return -1;
        a_reset(&a);
        a_ptr(&a, m->hb.gpu_va);
        a_ptr(&a, m->hg.gpu_va);
        a_ptr(&a, m->hu.gpu_va);
        a_i32(&a, (int)ffn);
        if (nvprog_launch(&m->k_swiglu, CEIL_DIV(ffn, 256), 1, 1, 256, 1, 1, a.buf, a.off))
            return -1;
        DBG("down");
        if (matvec(m, &m->ffout, &ly->wdown, &m->hb, dim, ffn))
            return -1;
        a_reset(&a);
        a_ptr(&a, m->x.gpu_va);
        a_ptr(&a, m->ffout.gpu_va);
        a_i32(&a, (int)dim);
        if (nvprog_launch(&m->k_add, CEIL_DIV(dim, 256), 1, 1, 256, 1, 1, a.buf, a.off))
            return -1;
    }

    /* final norm + logits (tied embeddings) */
    if (rmsnorm(m, &m->xn, &m->x, &m->out_norm))
        return -1;
    if (matvec(m, &m->logits, &m->tok_embd, &m->xn, c->vocab, dim))
        return -1;

    /* argmax on CPU over the mapped logits buffer */
    volatile float *lg = (volatile float *)m->logits.cpu;
    int best = 0;
    float bv = lg[0];
    for (uint32_t i = 1; i < c->vocab; i++)
        if (lg[i] > bv)
        {
            bv = lg[i];
            best = (int)i;
        }
    return best;
}

void llama_free(llama_t *m)
{
    nvprog_t *ps[] = {&m->k_embed,  &m->k_rmsnorm, &m->k_matvec,  &m->k_rope, &m->k_kv,
                      &m->k_scores, &m->k_softmax, &m->k_attnout, &m->k_add,  &m->k_swiglu};
    for (unsigned i = 0; i < sizeof ps / sizeof ps[0]; i++)
        nvprog_free(ps[i]);
    /* VRAM buffers are reclaimed when the RM client is freed at nvrm_close. */
    memset(m, 0, sizeof *m);
}
