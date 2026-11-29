/* Llama-3.2 forward pass on the GPU via direct driver ioctls. Single-token
 * decode with a KV cache. Backend-agnostic (nv/ runtime + gguf). */
#ifndef GPUOS_FORWARD_H
#define GPUOS_FORWARD_H

#include "gguf.h"
#include "nv/nvchan.h"
#include "nv/nvcompute.h"
#include "nv/nvmem.h"
#include "nv/nvrm.h"
#include <stdint.h>

typedef struct
{
    uint32_t dim, n_layers, n_heads, n_kv, head_dim, kv_dim, ffn, vocab, max_seq;
    float eps, rope_theta;
} llama_cfg_t;

typedef struct
{
    nvbuf_t attn_norm, wq, wk, wv, wo, ffn_norm, wgate, wup, wdown;
} llama_layer_t;

typedef struct
{
    nvrm_t *rm;
    nvcompute_t *cc;
    llama_cfg_t cfg;

    /* kernels */
    nvprog_t k_embed, k_rmsnorm, k_matvec, k_rope, k_kv, k_scores, k_softmax, k_attnout, k_add,
        k_swiglu, k_argmax, k_matvec_acc, k_qkv, k_ffn, k_rope_kv, k_flash;

    /* weights (VRAM) */
    nvbuf_t tok_embd, out_norm;
    llama_layer_t layers[32];

    /* kv cache + scratch (VRAM) */
    nvbuf_t kcache, vcache; /* [n_layers * max_seq * kv_dim] */
    nvbuf_t x, xn, q, k, v, att, proj, hg, hu, hb, ffout, scores, logits;
    nvbuf_t argmax_out; /* 1 int, CPU-mapped: GPU argmax result */
} llama_t;

/* Load model weights from a parsed GGUF and build the kernels. 0 on success. */
int llama_load(llama_t *m, nvrm_t *rm, nvcompute_t *cc, const gguf_ctx_t *g, const uint8_t *cubin,
               uint64_t cubin_len);
void llama_free(llama_t *m);

/* Run one decode step for `token` at position `pos`. Writes logits (CPU-mapped).
 * Returns the argmax token id, or -1 on error. */
int llama_decode(llama_t *m, int token, int pos);

#endif /* GPUOS_FORWARD_H */
