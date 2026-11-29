/* Run Llama-3.2-1B in ring 0 on the GPU. Reads the GGUF weights + cubin from the
 * UEFI boot volume, parses, tokenizes a prompt, runs the GPU forward pass with a
 * KV cache, and prints the greedily-decoded reply. Mirrors llm/host/chat.c but
 * with GPUOS file I/O and console output (no mmap / fopen / printf). */
#include "forward.h"
#include "gguf.h"
#include "tokenizer.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

extern int nv_printf(unsigned int level, const char *fmt, ...);
extern void gpuos_console_puts(const char *s);
/* Whole-file read from the boot ESP (src/gpuos_host.c). ASCII name. */
extern int gpuos_read_file(const char *name, void **buf, unsigned long long *size);

#define GGUF_NAME "Llama-3.2-1B-Instruct-F16.gguf"
#define CUBIN_NAME "llama.cubin"
#define PROMPT "What is the capital of France?"
#define MAX_NEW 64

static void *amalloc(unsigned long n)
{
    return malloc(n);
}

static int push(int *ids, int n, int cap, int v)
{
    if (n < cap)
        ids[n] = v;
    return n + 1;
}

/* Print a (possibly non-NUL-terminated) token string to the console. */
static void emit(const char *s, int len)
{
    char b[512];
    int k = (len > 0 && len < (int)sizeof(b) - 1) ? len : 0;
    if (k)
        memcpy(b, s, k);
    b[k] = 0;
    gpuos_console_puts(b);
}

int gpuos_run_llm(void)
{
    void *img = 0, *cubin = 0;
    unsigned long long isz = 0, clen = 0;
    static gguf_ctx_t g;
    static nvrm_t rm;
    static nvchan_t ch;
    static nvcompute_t cc;
    static llama_t m;
    tokenizer_t *tk;
    int cap = 4096, n = 0, c, pos = 0, next = -1, gen = 0;
    int *ids, tmp[1024];
    int SH, EH, EOT, BOS, EOTX;

    nv_printf(0, "[gpuos] llm: reading %s from boot volume...\n", GGUF_NAME);
    if (gpuos_read_file(GGUF_NAME, &img, &isz))
    {
        nv_printf(0, "[gpuos] llm: read GGUF FAILED\n");
        return -1;
    }
    nv_printf(0, "[gpuos] llm: GGUF = %llu MiB\n", isz >> 20);
    if (gpuos_read_file(CUBIN_NAME, &cubin, &clen))
    {
        nv_printf(0, "[gpuos] llm: read cubin FAILED\n");
        return -1;
    }

    if (gguf_parse(&g, img, isz, amalloc))
    {
        nv_printf(0, "[gpuos] llm: gguf_parse FAILED\n");
        return -1;
    }
    tk = tok_create(&g);
    if (!tk)
    {
        nv_printf(0, "[gpuos] llm: tok_create FAILED\n");
        return -1;
    }

    if (nvrm_open(&rm, 0) || nvchan_open(&rm, &ch) || nvcompute_init(&ch, &cc))
    {
        nv_printf(0, "[gpuos] llm: GPU init FAILED (status 0x%x)\n", rm.last_status);
        return -1;
    }
    nv_printf(0, "[gpuos] llm: loading Llama-3.2-1B into VRAM...\n");
    if (llama_load(&m, &rm, &cc, &g, cubin, clen))
    {
        nv_printf(0, "[gpuos] llm: llama_load FAILED\n");
        return -1;
    }

    /* Llama-3 chat template: BOS + user turn + assistant header. */
    SH = tok_special(tk, "<|start_header_id|>");
    EH = tok_special(tk, "<|end_header_id|>");
    EOT = tok_special(tk, "<|eot_id|>");
    BOS = tok_special(tk, "<|begin_of_text|>");
    EOTX = tok_special(tk, "<|end_of_text|>");
    ids = malloc(cap * sizeof(int));
    n = push(ids, n, cap, BOS);
    n = push(ids, n, cap, SH);
    c = tok_encode(tk, "user", tmp, 1024);
    for (int i = 0; i < c; i++)
        n = push(ids, n, cap, tmp[i]);
    n = push(ids, n, cap, EH);
    c = tok_encode(tk, "\n\n", tmp, 1024);
    for (int i = 0; i < c; i++)
        n = push(ids, n, cap, tmp[i]);
    c = tok_encode(tk, PROMPT, tmp, 1024);
    for (int i = 0; i < c; i++)
        n = push(ids, n, cap, tmp[i]);
    n = push(ids, n, cap, EOT);
    n = push(ids, n, cap, SH);
    c = tok_encode(tk, "assistant", tmp, 1024);
    for (int i = 0; i < c; i++)
        n = push(ids, n, cap, tmp[i]);
    n = push(ids, n, cap, EH);
    c = tok_encode(tk, "\n\n", tmp, 1024);
    for (int i = 0; i < c; i++)
        n = push(ids, n, cap, tmp[i]);

    nv_printf(0, "\n[gpuos] prompt: %s\n--- response ---\n", PROMPT);

    /* prefill */
    for (int i = 0; i < n; i++)
    {
        next = llama_decode(&m, ids[i], pos++);
        if (next < 0)
        {
            nv_printf(0, "[gpuos] llm: decode FAILED at prefill %d\n", i);
            return -1;
        }
    }
    /* generate */
    {
        struct timespec t0, t1;
        double sec;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        while (gen < MAX_NEW && next != EOT && next != EOTX)
        {
            int l;
            const char *s = tok_decode(tk, next, &l);
            emit(s, l);
            next = llama_decode(&m, next, pos++);
            if (next < 0)
                break;
            gen++;
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
        gpuos_console_puts("\n--- done ---\n");
        nv_printf(0, "[gpuos] llm: generated %d tokens in %d ms = %d tok/s (gen only); prompt=%d\n",
                  gen, (int)(sec * 1000.0), (sec > 0 && gen) ? (int)(gen / sec) : 0, n);
    }
    return 0;
}
