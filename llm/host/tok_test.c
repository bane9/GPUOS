/* Host test: tokenizer encode/decode round-trip + special token lookup. */
#include "gguf.h"
#include "tokenizer.h"
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static void *amalloc(unsigned long n)
{
    return malloc(n);
}

static void show(tokenizer_t *t, const char *text)
{
    int ids[256];
    int n = tok_encode(t, text, ids, 256);
    printf("encode(\"%s\") = %d tokens:", text, n);
    for (int i = 0; i < n; i++)
        printf(" %d", ids[i]);
    printf("\n  decode: \"");
    for (int i = 0; i < n; i++)
    {
        int l;
        const char *s = tok_decode(t, ids[i], &l);
        fwrite(s, 1, l, stdout);
    }
    printf("\"\n");
}

int main(int argc, char **argv)
{
    const char *gpath =
        argc > 1 ? argv[1]
                 : "/tmp/claude-1000/-home-bane-Projects/ae3ae601-9630-459c-b862-6d8725fd1cc0/"
                   "scratchpad/weights/Llama-3.2-1B-Instruct-F16.gguf";
    int fd = open(gpath, O_RDONLY);
    struct stat st;
    fstat(fd, &st);
    void *img = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    gguf_ctx_t g;
    if (gguf_parse(&g, img, st.st_size, amalloc))
    {
        fprintf(stderr, "gguf parse failed\n");
        return 1;
    }
    tokenizer_t *t = tok_create(&g);
    if (!t)
    {
        fprintf(stderr, "tok_create failed\n");
        return 1;
    }

    printf("BOS=%d EOS=%d start_header=%d end_header=%d eot=%d\n",
           tok_special(t, "<|begin_of_text|>"), tok_special(t, "<|end_of_text|>"),
           tok_special(t, "<|start_header_id|>"), tok_special(t, "<|end_header_id|>"),
           tok_special(t, "<|eot_id|>"));
    show(t, "Hello world");
    show(t, "The capital of France is");
    show(t, "def fib(n): return n if n < 2 else fib(n-1)+fib(n-2)");
    show(t, "123 + 456 = 579");
    tok_free(t);
    return 0;
}
