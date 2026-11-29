/* Llama-3 GPT-2 byte-level BPE tokenizer. See tokenizer.h. */
#include "tokenizer.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ---- simple open-addressing string->int hash map ---- */
typedef struct
{
    const char *key;
    int klen;
    int val;
} hent;
typedef struct
{
    hent *e;
    int cap;
} hmap;

static uint64_t fnv(const char *s, int n)
{
    uint64_t h = 1469598103934665603ULL;
    for (int i = 0; i < n; i++)
    {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}
static void hm_init(hmap *m, int want)
{
    int cap = 16;
    while (cap < want * 2)
        cap <<= 1;
    m->cap = cap;
    m->e = calloc(cap, sizeof(hent));
}
static void hm_put(hmap *m, const char *k, int klen, int v)
{
    uint64_t i = fnv(k, klen) & (m->cap - 1);
    while (m->e[i].key)
    {
        if (m->e[i].klen == klen && memcmp(m->e[i].key, k, klen) == 0)
        {
            m->e[i].val = v;
            return;
        }
        i = (i + 1) & (m->cap - 1);
    }
    m->e[i].key = k;
    m->e[i].klen = klen;
    m->e[i].val = v;
}
static int hm_get(hmap *m, const char *k, int klen)
{
    uint64_t i = fnv(k, klen) & (m->cap - 1);
    while (m->e[i].key)
    {
        if (m->e[i].klen == klen && memcmp(m->e[i].key, k, klen) == 0)
            return m->e[i].val;
        i = (i + 1) & (m->cap - 1);
    }
    return -1;
}

struct tokenizer
{
    int n_vocab;
    char **tok; /* vocab strings (byte-level unicode form) */
    int *tok_len;
    hmap vocab;       /* token string -> id */
    char *merges_buf; /* owns the merge key strings */
    hmap merges;      /* "A B" -> rank */
    char b2u[256][4];
    int b2u_len[256]; /* byte -> UTF-8 of its codepoint */
    int cp2b[0x400];  /* codepoint -> byte (-1 if none) */
};

static void build_byte_maps(tokenizer_t *t)
{
    int cp[256];
    int used[0x400];
    memset(used, 0, sizeof used);
    for (int b = 0; b < 256; b++)
    {
        int printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        cp[b] = printable ? b : -1;
        if (printable)
            used[b] = 1;
    }
    int n = 0;
    for (int b = 0; b < 256; b++)
        if (cp[b] < 0)
        {
            cp[b] = 256 + n;
            n++;
        }
    for (int i = 0; i < 0x400; i++)
        t->cp2b[i] = -1;
    for (int b = 0; b < 256; b++)
    {
        int c = cp[b];
        t->cp2b[c] = b;
        if (c < 0x80)
        {
            t->b2u[b][0] = (char)c;
            t->b2u_len[b] = 1;
        }
        else
        {
            t->b2u[b][0] = (char)(0xC0 | (c >> 6));
            t->b2u[b][1] = (char)(0x80 | (c & 0x3f));
            t->b2u_len[b] = 2;
        }
    }
}

tokenizer_t *tok_create(const gguf_ctx_t *g)
{
    uint32_t at;
    uint64_t cnt;
    const uint8_t *p;
    if (gguf_meta_arr(g, "tokenizer.ggml.tokens", &at, &cnt, &p) != 0 || at != 8)
        return NULL;

    tokenizer_t *t = calloc(1, sizeof *t);
    build_byte_maps(t);
    t->n_vocab = (int)cnt;
    t->tok = calloc(cnt, sizeof(char *));
    t->tok_len = calloc(cnt, sizeof(int));
    hm_init(&t->vocab, (int)cnt);
    const uint8_t *q = p;
    for (uint64_t i = 0; i < cnt; i++)
    {
        uint64_t L;
        memcpy(&L, q, 8);
        q += 8;
        char *s = malloc(L + 1);
        memcpy(s, q, L);
        s[L] = 0;
        q += L;
        t->tok[i] = s;
        t->tok_len[i] = (int)L;
        hm_put(&t->vocab, s, (int)L, (int)i);
    }

    /* merges: array of "A B" strings, rank = index */
    if (gguf_meta_arr(g, "tokenizer.ggml.merges", &at, &cnt, &p) == 0 && at == 8)
    {
        hm_init(&t->merges, (int)cnt);
        /* copy all merge strings into one buffer so keys stay valid */
        const uint8_t *scan = p;
        uint64_t total = 0;
        for (uint64_t i = 0; i < cnt; i++)
        {
            uint64_t L;
            memcpy(&L, scan, 8);
            scan += 8 + L;
            total += L + 1;
        }
        t->merges_buf = malloc(total);
        char *w = t->merges_buf;
        const uint8_t *r = p;
        for (uint64_t i = 0; i < cnt; i++)
        {
            uint64_t L;
            memcpy(&L, r, 8);
            r += 8;
            memcpy(w, r, L);
            w[L] = 0;
            r += L;
            hm_put(&t->merges, w, (int)L, (int)i);
            w += L + 1;
        }
    }
    return t;
}

void tok_free(tokenizer_t *t)
{
    if (!t)
        return;
    for (int i = 0; i < t->n_vocab; i++)
        free(t->tok[i]);
    free(t->tok);
    free(t->tok_len);
    free(t->vocab.e);
    free(t->merges.e);
    free(t->merges_buf);
    free(t);
}

int tok_special(tokenizer_t *t, const char *s)
{
    return hm_get(&t->vocab, s, (int)strlen(s));
}

const char *tok_decode(tokenizer_t *t, int id, int *len)
{
    static char out[512];
    if (id < 0 || id >= t->n_vocab)
    {
        *len = 0;
        return "";
    }
    const char *s = t->tok[id];
    int sl = t->tok_len[id], o = 0;
    for (int i = 0; i < sl && o < (int)sizeof out;)
    {
        int cp, adv;
        unsigned char c = (unsigned char)s[i];
        if (c < 0x80)
        {
            cp = c;
            adv = 1;
        }
        else
        {
            cp = ((c & 0x1f) << 6) | ((unsigned char)s[i + 1] & 0x3f);
            adv = 2;
        }
        int b = (cp < 0x400) ? t->cp2b[cp] : -1;
        if (b >= 0)
            out[o++] = (char)b;
        i += adv;
    }
    *len = o;
    return out;
}

/* ---- pretokenizer (llama-bpe, ASCII-faithful) ---- */
static int is_sp(int c)
{
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}
static int is_let(int c)
{
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= 0x80;
}
static int is_dig(int c)
{
    return c >= '0' && c <= '9';
}
static int is_ln(int c)
{
    return is_let(c) || is_dig(c);
}
static int lc(int c)
{
    return (c >= 'A' && c <= 'Z') ? c + 32 : c;
}

/* length of next pretoken starting at t[i], n = total length */
static int pretok(const char *s, int i, int n)
{
    unsigned char c = (unsigned char)s[i];
    /* rule1: contractions */
    if (c == '\'' && i + 1 < n)
    {
        int a = lc((unsigned char)s[i + 1]);
        if (a == 's' || a == 't' || a == 'm' || a == 'd')
            return 2;
        if (i + 2 < n)
        {
            int b = lc((unsigned char)s[i + 2]);
            if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l'))
                return 3;
        }
    }
    /* rule2: [^\r\n\p{L}\p{N}]? \p{L}+ */
    {
        int pre = (c != '\n' && c != '\r' && !is_ln(c)) ? 1 : 0;
        if (i + pre < n && is_let((unsigned char)s[i + pre]))
        {
            int k = i + pre;
            while (k < n && is_let((unsigned char)s[k]))
                k++;
            return k - i;
        }
    }
    /* rule3: \p{N}{1,3} */
    if (is_dig(c))
    {
        int k = i, cnt = 0;
        while (k < n && is_dig((unsigned char)s[k]) && cnt < 3)
        {
            k++;
            cnt++;
        }
        return k - i;
    }
    /* rule4: ' ?[^\s\p{L}\p{N}]+[\r\n]*' */
    {
        int pre = (c == ' ') ? 1 : 0;
        if (i + pre < n)
        {
            unsigned char d = (unsigned char)s[i + pre];
            if (!is_sp(d) && !is_ln(d))
            {
                int k = i + pre;
                while (k < n)
                {
                    unsigned char e = (unsigned char)s[k];
                    if (!is_sp(e) && !is_ln(e))
                        k++;
                    else
                        break;
                }
                while (k < n && (s[k] == '\n' || s[k] == '\r'))
                    k++;
                return k - i;
            }
        }
    }
    /* whitespace: rule5 \s*[\r\n]+, rule6 \s+(?!\S), rule7 \s+ */
    if (is_sp(c))
    {
        int j = i;
        while (j < n && is_sp((unsigned char)s[j]) && s[j] != '\n' && s[j] != '\r')
            j++;
        if (j < n && (s[j] == '\n' || s[j] == '\r'))
        {
            while (j < n && (s[j] == '\n' || s[j] == '\r'))
                j++;
            return j - i;
        }
        j = i;
        while (j < n && is_sp((unsigned char)s[j]))
            j++;
        if (j < n)
            return (j - i > 1) ? (j - i - 1) : 1; /* leave one space for the next word */
        return j - i;
    }
    return 1;
}

/* ---- BPE over one pretoken chunk ---- */
#define MAXSYM 1024
int tok_encode(tokenizer_t *t, const char *text, int *out, int cap)
{
    int n = (int)strlen(text), no = 0, i = 0;
    while (i < n)
    {
        int clen = pretok(text, i, n);
        /* byte-level encode the chunk into `work`, tracking symbol spans */
        char work[MAXSYM * 4];
        int woff = 0;
        int so[MAXSYM], sl[MAXSYM], ns = 0; /* symbol offset/len within work */
        for (int b = 0; b < clen && ns < MAXSYM; b++)
        {
            unsigned char ch = (unsigned char)text[i + b];
            so[ns] = woff;
            sl[ns] = t->b2u_len[ch];
            memcpy(work + woff, t->b2u[ch], t->b2u_len[ch]);
            woff += t->b2u_len[ch];
            ns++;
        }
        /* greedy merge by rank */
        for (;;)
        {
            int best = -1, bi = -1;
            char key[256];
            for (int k = 0; k + 1 < ns; k++)
            {
                int kl = sl[k] + 1 + sl[k + 1];
                if (kl >= (int)sizeof key)
                    continue;
                memcpy(key, work + so[k], sl[k]);
                key[sl[k]] = ' ';
                memcpy(key + sl[k] + 1, work + so[k + 1], sl[k + 1]);
                int r = hm_get(&t->merges, key, kl);
                if (r >= 0 && (best < 0 || r < best))
                {
                    best = r;
                    bi = k;
                }
            }
            if (bi < 0)
                break;
            /* merge symbols bi and bi+1 (they are contiguous in work) */
            sl[bi] += sl[bi + 1];
            for (int k = bi + 1; k + 1 < ns; k++)
            {
                so[k] = so[k + 1];
                sl[k] = sl[k + 1];
            }
            ns--;
        }
        /* emit ids */
        for (int k = 0; k < ns; k++)
        {
            int id = hm_get(&t->vocab, work + so[k], sl[k]);
            if (id < 0)
                continue; /* shouldn't happen for valid byte-level vocab */
            if (no >= cap)
                return -1;
            out[no++] = id;
        }
        i += clen;
    }
    return no;
}
