/* Llama-3 tokenizer: GPT-2 byte-level BPE (tokenizer.ggml.model=gpt2,
 * pre=llama-bpe). Encodes text to token ids and decodes ids back to bytes.
 * Reads the vocab + merges from a parsed GGUF. */
#ifndef GPUOS_TOKENIZER_H
#define GPUOS_TOKENIZER_H

#include "gguf.h"
#include <stdint.h>

typedef struct tokenizer tokenizer_t;

/* Build from GGUF metadata. Returns NULL on failure. */
tokenizer_t *tok_create(const gguf_ctx_t *g);
void tok_free(tokenizer_t *t);

/* Look up a token id by its exact vocab string (e.g. "<|begin_of_text|>").
 * Returns -1 if absent. */
int tok_special(tokenizer_t *t, const char *s);

/* Encode plain UTF-8 text (no special tokens) into out[] (capacity cap).
 * Returns the number of tokens, or -1 on overflow. */
int tok_encode(tokenizer_t *t, const char *text, int *out, int cap);

/* Decode one token id to its raw bytes; returns pointer + length (not owned). */
const char *tok_decode(tokenizer_t *t, int id, int *len);

#endif /* GPUOS_TOKENIZER_H */
