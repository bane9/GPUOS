/* Minimal GGUF parser for the GPUOS LLM engine.
 *
 * Operates on an in-memory GGUF image (mmap'd on host, embedded/loaded on
 * GPUOS). Freestanding-friendly: no libc beyond memcpy/strcmp (provided by
 * os_libc on GPUOS, glibc on host). Parses metadata KVs and the tensor table;
 * tensor .data points directly into the image (zero-copy).
 */
#ifndef GPUOS_GGUF_H
#define GPUOS_GGUF_H

#include <stdint.h>

/* ggml tensor data types (subset we need). */
enum
{
    GGML_TYPE_F32 = 0,
    GGML_TYPE_F16 = 1,
    GGML_TYPE_Q8_0 = 8,
    GGML_TYPE_Q4_0 = 2,
};

#define GGUF_MAX_DIMS 4

typedef struct
{
    const char *name; /* not NUL-terminated in image; see name_len */
    uint32_t name_len;
    uint32_t n_dims;
    uint64_t dims[GGUF_MAX_DIMS];
    uint32_t type;    /* GGML_TYPE_* */
    uint64_t offset;  /* from start of data section */
    const void *data; /* resolved pointer into the image */
    uint64_t nbytes;
} gguf_tensor_t;

typedef struct gguf_kv gguf_kv_t;

typedef struct
{
    const uint8_t *base; /* image start */
    uint64_t size;
    uint32_t version;
    uint64_t n_tensors;
    uint64_t n_kv;
    gguf_kv_t *kv;          /* parsed metadata (allocated) */
    gguf_tensor_t *tensors; /* parsed tensor table (allocated) */
    uint64_t data_off;      /* offset of tensor data section */
    uint32_t alignment;
} gguf_ctx_t;

/* Parse. alloc/free are caller-provided (gpuos_alloc on GPUOS, malloc on host)
 * so this stays environment-agnostic. Returns 0 on success. */
int gguf_parse(gguf_ctx_t *ctx, const void *image, uint64_t size, void *(*alloc)(unsigned long));

/* Metadata lookup. Return 0 on success. */
int gguf_meta_u32(const gguf_ctx_t *ctx, const char *key, uint32_t *out);
int gguf_meta_f32(const gguf_ctx_t *ctx, const char *key, float *out);
/* String value: returns ptr+len (not NUL-terminated). */
int gguf_meta_str(const gguf_ctx_t *ctx, const char *key, const char **s, uint32_t *len);

/* Array metadata (e.g. tokenizer.ggml.tokens / .merges / .token_type).
 * Returns 0 and sets *arr_type (GGUF element type), *count, and *ptr (first
 * element). For a GT_STR array each element is u64 length + that many bytes. */
int gguf_meta_arr(const gguf_ctx_t *ctx, const char *key, uint32_t *arr_type, uint64_t *count,
                  const uint8_t **ptr);

/* Tensor lookup by exact name. */
const gguf_tensor_t *gguf_tensor(const gguf_ctx_t *ctx, const char *name);

#endif /* GPUOS_GGUF_H */
