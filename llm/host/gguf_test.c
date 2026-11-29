/* Host test for the GGUF loader: mmap a GGUF and dump model config + tensors.
 * Build: gcc -O2 -I.. gguf_test.c ../gguf.c -o gguf_test
 * Run:   ./gguf_test <model.gguf>
 */
#include "gguf.h"
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static const char *ggml_type_name(uint32_t t)
{
    switch (t)
    {
    case GGML_TYPE_F32:
        return "f32";
    case GGML_TYPE_F16:
        return "f16";
    case GGML_TYPE_Q8_0:
        return "q8_0";
    case GGML_TYPE_Q4_0:
        return "q4_0";
    default:
        return "?";
    }
}

static void show_u32(gguf_ctx_t *c, const char *k)
{
    uint32_t v;
    if (!gguf_meta_u32(c, k, &v))
        printf("  %-40s = %u\n", k, v);
}
static void show_f32(gguf_ctx_t *c, const char *k)
{
    float v;
    if (!gguf_meta_f32(c, k, &v))
        printf("  %-40s = %g\n", k, v);
}
static void show_tensor(gguf_ctx_t *c, const char *n)
{
    const gguf_tensor_t *t = gguf_tensor(c, n);
    if (!t)
    {
        printf("  %-28s MISSING\n", n);
        return;
    }
    printf("  %-28s type=%-4s dims=[", n, ggml_type_name(t->type));
    for (uint32_t d = 0; d < t->n_dims; d++)
        printf("%llu%s", (unsigned long long)t->dims[d], d + 1 < t->n_dims ? "," : "");
    printf("] off=%llu bytes=%llu\n", (unsigned long long)t->offset, (unsigned long long)t->nbytes);
}

int main(int argc, char **argv)
{
    if (argc < 2)
    {
        fprintf(stderr, "usage: %s model.gguf\n", argv[0]);
        return 1;
    }
    int fd = open(argv[1], O_RDONLY);
    if (fd < 0)
    {
        perror("open");
        return 1;
    }
    struct stat st;
    fstat(fd, &st);
    void *img = mmap(0, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (img == MAP_FAILED)
    {
        perror("mmap");
        return 1;
    }

    gguf_ctx_t c;
    if (gguf_parse(&c, img, st.st_size, (void *(*)(unsigned long))malloc))
    {
        fprintf(stderr, "gguf_parse failed\n");
        return 1;
    }
    printf("GGUF v%u: %llu tensors, %llu metadata kv, data_off=%llu align=%u\n", c.version,
           (unsigned long long)c.n_tensors, (unsigned long long)c.n_kv,
           (unsigned long long)c.data_off, c.alignment);

    const char *s;
    uint32_t sl;
    if (!gguf_meta_str(&c, "general.architecture", &s, &sl))
        printf("  arch = %.*s\n", sl, s);
    printf("--- config ---\n");
    show_u32(&c, "llama.block_count");
    show_u32(&c, "llama.embedding_length");
    show_u32(&c, "llama.attention.head_count");
    show_u32(&c, "llama.attention.head_count_kv");
    show_u32(&c, "llama.feed_forward_length");
    show_u32(&c, "llama.context_length");
    show_u32(&c, "llama.vocab_size");
    show_f32(&c, "llama.attention.layer_norm_rms_epsilon");
    show_f32(&c, "llama.rope.freq_base");

    printf("--- key tensors ---\n");
    show_tensor(&c, "token_embd.weight");
    show_tensor(&c, "blk.0.attn_norm.weight");
    show_tensor(&c, "blk.0.attn_q.weight");
    show_tensor(&c, "blk.0.attn_k.weight");
    show_tensor(&c, "blk.0.attn_v.weight");
    show_tensor(&c, "blk.0.attn_output.weight");
    show_tensor(&c, "blk.0.ffn_gate.weight");
    show_tensor(&c, "blk.0.ffn_up.weight");
    show_tensor(&c, "blk.0.ffn_down.weight");
    show_tensor(&c, "output_norm.weight");
    show_tensor(&c, "output.weight");
    return 0;
}
