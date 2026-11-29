/* GGUF parser implementation. See gguf.h. */
#include "gguf.h"

/* ---- cursor over the image --------------------------------------------- */
typedef struct
{
    const uint8_t *p;
    const uint8_t *end;
    int err;
} cur_t;

static uint8_t rd8(cur_t *c)
{
    if (c->p + 1 > c->end)
    {
        c->err = 1;
        return 0;
    }
    return *c->p++;
}
static uint16_t rd16(cur_t *c)
{
    uint16_t v = 0;
    if (c->p + 2 > c->end)
    {
        c->err = 1;
        return 0;
    }
    __builtin_memcpy(&v, c->p, 2);
    c->p += 2;
    return v;
}
static uint32_t rd32(cur_t *c)
{
    uint32_t v = 0;
    if (c->p + 4 > c->end)
    {
        c->err = 1;
        return 0;
    }
    __builtin_memcpy(&v, c->p, 4);
    c->p += 4;
    return v;
}
static uint64_t rd64(cur_t *c)
{
    uint64_t v = 0;
    if (c->p + 8 > c->end)
    {
        c->err = 1;
        return 0;
    }
    __builtin_memcpy(&v, c->p, 8);
    c->p += 8;
    return v;
}

/* gguf_string: u64 len + bytes (not NUL-terminated). */
typedef struct
{
    const char *s;
    uint64_t len;
} gstr_t;
static gstr_t rdstr(cur_t *c)
{
    gstr_t g;
    g.len = rd64(c);
    if (c->err || c->p + g.len > c->end)
    {
        c->err = 1;
        g.s = 0;
        g.len = 0;
        return g;
    }
    g.s = (const char *)c->p;
    c->p += g.len;
    return g;
}

/* ---- metadata value model ---------------------------------------------- */
enum
{
    GT_U8 = 0,
    GT_I8,
    GT_U16,
    GT_I16,
    GT_U32,
    GT_I32,
    GT_F32,
    GT_BOOL,
    GT_STR,
    GT_ARR,
    GT_U64,
    GT_I64,
    GT_F64
};

struct gguf_kv
{
    gstr_t key;
    uint32_t type;
    /* scalar payload */
    uint64_t u; /* holds integer/bool, or array count */
    float f;
    double d;
    gstr_t str;
    /* array: subtype + raw pointer to elements (unparsed) */
    uint32_t arr_type;
    const uint8_t *arr_ptr;
};

static int type_size(uint32_t t, uint64_t *sz)
{
    switch (t)
    {
    case GT_U8:
    case GT_I8:
    case GT_BOOL:
        *sz = 1;
        return 0;
    case GT_U16:
    case GT_I16:
        *sz = 2;
        return 0;
    case GT_U32:
    case GT_I32:
    case GT_F32:
        *sz = 4;
        return 0;
    case GT_U64:
    case GT_I64:
    case GT_F64:
        *sz = 8;
        return 0;
    default:
        return -1; /* STR/ARR handled separately */
    }
}

static void rd_value(cur_t *c, uint32_t type, gguf_kv_t *kv)
{
    kv->type = type;
    switch (type)
    {
    case GT_U8:
        kv->u = rd8(c);
        break;
    case GT_I8:
        kv->u = (int8_t)rd8(c);
        break;
    case GT_U16:
        kv->u = rd16(c);
        break;
    case GT_I16:
        kv->u = (int16_t)rd16(c);
        break;
    case GT_U32:
        kv->u = rd32(c);
        break;
    case GT_I32:
        kv->u = (int32_t)rd32(c);
        break;
    case GT_U64:
        kv->u = rd64(c);
        break;
    case GT_I64:
        kv->u = rd64(c);
        break;
    case GT_BOOL:
        kv->u = rd8(c);
        break;
    case GT_F32: {
        uint32_t b = rd32(c);
        __builtin_memcpy(&kv->f, &b, 4);
    }
    break;
    case GT_F64: {
        uint64_t b = rd64(c);
        __builtin_memcpy(&kv->d, &b, 8);
    }
    break;
    case GT_STR:
        kv->str = rdstr(c);
        break;
    case GT_ARR: {
        kv->arr_type = rd32(c);
        kv->u = rd64(c); /* count */
        kv->arr_ptr = c->p;
        /* skip elements */
        if (kv->arr_type == GT_STR)
        {
            for (uint64_t i = 0; i < kv->u && !c->err; i++)
                rdstr(c);
        }
        else
        {
            uint64_t es;
            if (type_size(kv->arr_type, &es))
            {
                c->err = 1;
                break;
            }
            if (c->p + kv->u * es > c->end)
            {
                c->err = 1;
                break;
            }
            c->p += kv->u * es;
        }
    }
    break;
    default:
        c->err = 1;
        break;
    }
}

/* ---- string compare helper (key vs NUL-terminated) --------------------- */
static int gstr_eq(gstr_t g, const char *z)
{
    uint64_t i = 0;
    for (; i < g.len; i++)
    {
        if (z[i] == 0 || g.s[i] != z[i])
            return 0;
    }
    return z[i] == 0;
}

/* ---- ggml type sizing (for tensor byte counts) ------------------------- */
static uint64_t tensor_nbytes(uint32_t type, uint64_t nelem)
{
    switch (type)
    {
    case GGML_TYPE_F32:
        return nelem * 4;
    case GGML_TYPE_F16:
        return nelem * 2;
    case GGML_TYPE_Q8_0:
        return (nelem / 32) * 34; /* 32 vals -> 2(scale)+32 */
    case GGML_TYPE_Q4_0:
        return (nelem / 32) * 18; /* 32 vals -> 2(scale)+16 */
    default:
        return 0;
    }
}

int gguf_parse(gguf_ctx_t *ctx, const void *image, uint64_t size, void *(*alloc)(unsigned long))
{
    cur_t c = {(const uint8_t *)image, (const uint8_t *)image + size, 0};
    __builtin_memset(ctx, 0, sizeof(*ctx));
    ctx->base = (const uint8_t *)image;
    ctx->size = size;
    ctx->alignment = 32;

    if (rd32(&c) != 0x46554747u)
        return -1; /* 'GGUF' */
    ctx->version = rd32(&c);
    ctx->n_tensors = rd64(&c);
    ctx->n_kv = rd64(&c);
    if (c.err)
        return -1;

    ctx->kv = alloc((unsigned long)(ctx->n_kv * sizeof(gguf_kv_t)) + 16);
    if (!ctx->kv)
        return -1;
    for (uint64_t i = 0; i < ctx->n_kv; i++)
    {
        gguf_kv_t *kv = &ctx->kv[i];
        kv->key = rdstr(&c);
        uint32_t t = rd32(&c);
        rd_value(&c, t, kv);
        if (c.err)
            return -1;
        if (gstr_eq(kv->key, "general.alignment") && (t == GT_U32 || t == GT_I32))
            ctx->alignment = (uint32_t)kv->u;
    }

    ctx->tensors = alloc((unsigned long)(ctx->n_tensors * sizeof(gguf_tensor_t)) + 16);
    if (!ctx->tensors)
        return -1;
    for (uint64_t i = 0; i < ctx->n_tensors; i++)
    {
        gguf_tensor_t *t = &ctx->tensors[i];
        gstr_t nm = rdstr(&c);
        t->name = nm.s;
        t->name_len = (uint32_t)nm.len;
        t->n_dims = rd32(&c);
        if (t->n_dims > GGUF_MAX_DIMS)
        {
            c.err = 1;
            break;
        }
        uint64_t nelem = 1;
        for (uint32_t d = 0; d < t->n_dims; d++)
        {
            t->dims[d] = rd64(&c);
            nelem *= t->dims[d];
        }
        t->type = rd32(&c);
        t->offset = rd64(&c);
        t->nbytes = tensor_nbytes(t->type, nelem);
        if (c.err)
            return -1;
    }

    /* Tensor data starts after the table, padded to alignment. */
    uint64_t pos = (uint64_t)(c.p - ctx->base);
    uint64_t a = ctx->alignment ? ctx->alignment : 32;
    ctx->data_off = (pos + a - 1) / a * a;

    for (uint64_t i = 0; i < ctx->n_tensors; i++)
    {
        ctx->tensors[i].data = ctx->base + ctx->data_off + ctx->tensors[i].offset;
    }
    return c.err ? -1 : 0;
}

int gguf_meta_u32(const gguf_ctx_t *ctx, const char *key, uint32_t *out)
{
    for (uint64_t i = 0; i < ctx->n_kv; i++)
        if (gstr_eq(ctx->kv[i].key, key))
        {
            *out = (uint32_t)ctx->kv[i].u;
            return 0;
        }
    return -1;
}
int gguf_meta_f32(const gguf_ctx_t *ctx, const char *key, float *out)
{
    for (uint64_t i = 0; i < ctx->n_kv; i++)
        if (gstr_eq(ctx->kv[i].key, key))
        {
            *out = ctx->kv[i].f;
            return 0;
        }
    return -1;
}
int gguf_meta_str(const gguf_ctx_t *ctx, const char *key, const char **s, uint32_t *len)
{
    for (uint64_t i = 0; i < ctx->n_kv; i++)
        if (gstr_eq(ctx->kv[i].key, key) && ctx->kv[i].type == GT_STR)
        {
            *s = ctx->kv[i].str.s;
            *len = (uint32_t)ctx->kv[i].str.len;
            return 0;
        }
    return -1;
}

int gguf_meta_arr(const gguf_ctx_t *ctx, const char *key, uint32_t *arr_type, uint64_t *count,
                  const uint8_t **ptr)
{
    for (uint64_t i = 0; i < ctx->n_kv; i++)
        if (gstr_eq(ctx->kv[i].key, key) && ctx->kv[i].type == GT_ARR)
        {
            *arr_type = ctx->kv[i].arr_type;
            *count = ctx->kv[i].u;
            *ptr = ctx->kv[i].arr_ptr;
            return 0;
        }
    return -1;
}

static int name_eq(const gguf_tensor_t *t, const char *z)
{
    uint32_t i = 0;
    for (; i < t->name_len; i++)
    {
        if (z[i] == 0 || t->name[i] != z[i])
            return 0;
    }
    return z[i] == 0;
}
const gguf_tensor_t *gguf_tensor(const gguf_ctx_t *ctx, const char *name)
{
    for (uint64_t i = 0; i < ctx->n_tensors; i++)
        if (name_eq(&ctx->tensors[i], name))
            return &ctx->tensors[i];
    return 0;
}
