/* Run Llama-3.2-1B in ring 0 on the GPU. Reads the GGUF weights + cubin from the
 * UEFI boot volume, parses, tokenizes a prompt, runs the GPU forward pass with a
 * KV cache, and prints the greedily-decoded reply. Mirrors llm/host/chat.c but
 * with GPUOS file I/O and console output (no mmap / fopen / printf). */
#include "benchmark.h"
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

/* Append the tokens of C-string `s` to the id buffer. */
static int enc(int *ids, int n, int cap, tokenizer_t *tk, const char *s, int *tmp)
{
    int c = tok_encode(tk, s, tmp, 1024);
    for (int i = 0; i < c; i++)
        n = push(ids, n, cap, tmp[i]);
    return n;
}

/* Interactive input line (UEFI ConIn on GPUOS); see nvhal.h. */
extern int hal_readline(char *buf, int max);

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

    /* Llama-3 chat template specials. */
    SH = tok_special(tk, "<|start_header_id|>");
    EH = tok_special(tk, "<|end_header_id|>");
    EOT = tok_special(tk, "<|eot_id|>");
    BOS = tok_special(tk, "<|begin_of_text|>");
    EOTX = tok_special(tk, "<|end_of_text|>");
    ids = malloc(cap * sizeof(int));
    (void)c;

    gpuos_console_puts("\n=== GPUOS interactive LLM — Llama-3.2-1B on the GPU (ring 0) ===\n");
    gpuos_console_puts("Type a message and press Enter.  '/quit' to exit.\n");

    const int MAX_SEQ = 1900; /* leave headroom under the 2048 KV cache */
    for (;;)
    {
        char line[1024];
        gpuos_console_puts("\n> ");
        int ln = hal_readline(line, (int)sizeof line);
        if (ln < 0)
            break; /* EOF */
        if (ln == 0)
            continue;
        if (!strcmp(line, "/quit") || !strcmp(line, "/exit"))
            break;
        if (!strcmp(line, "[[benchmark]]"))
        {
            llm_benchmark(&m, tk, gpuos_console_puts);
            continue;
        }

        /* Build this user turn + the assistant header (BOS only on a fresh ctx). */
        n = 0;
        if (pos == 0)
            n = push(ids, n, cap, BOS);
        n = push(ids, n, cap, SH);
        n = enc(ids, n, cap, tk, "user", tmp);
        n = push(ids, n, cap, EH);
        n = enc(ids, n, cap, tk, "\n\n", tmp);
        n = enc(ids, n, cap, tk, line, tmp);
        n = push(ids, n, cap, EOT);
        n = push(ids, n, cap, SH);
        n = enc(ids, n, cap, tk, "assistant", tmp);
        n = push(ids, n, cap, EH);
        n = enc(ids, n, cap, tk, "\n\n", tmp);

        /* If the conversation would overflow the KV cache, reset and rebuild. */
        if (pos + n + MAX_NEW > MAX_SEQ)
        {
            gpuos_console_puts("[context full — resetting conversation]\n");
            pos = 0;
            n = 0;
            n = push(ids, n, cap, BOS);
            n = push(ids, n, cap, SH);
            n = enc(ids, n, cap, tk, "user", tmp);
            n = push(ids, n, cap, EH);
            n = enc(ids, n, cap, tk, "\n\n", tmp);
            n = enc(ids, n, cap, tk, line, tmp);
            n = push(ids, n, cap, EOT);
            n = push(ids, n, cap, SH);
            n = enc(ids, n, cap, tk, "assistant", tmp);
            n = push(ids, n, cap, EH);
            n = enc(ids, n, cap, tk, "\n\n", tmp);
        }

        /* Prefill the new tokens into the KV cache. */
        int ok = 1;
        for (int i = 0; i < n; i++)
        {
            next = llama_decode(&m, ids[i], pos++);
            if (next < 0)
            {
                ok = 0;
                break;
            }
        }
        if (!ok)
        {
            nv_printf(0, "[gpuos] llm: decode failed\n");
            break;
        }

        /* Greedily generate the assistant reply. */
        gen = 0;
        struct timespec t0, t1;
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
        /* Close the assistant turn in the KV so the next turn continues cleanly. */
        if (next == EOT || next == EOTX)
            (void)llama_decode(&m, next, pos++);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
        gpuos_console_puts("\n");
        nv_printf(0, "[gpuos] (%d tokens, %d tok/s)\n", gen,
                  (sec > 0 && gen) ? (int)(gen / sec) : 0);
    }
    gpuos_console_puts("\n[gpuos] interactive session ended.\n");
    return 0;
}
