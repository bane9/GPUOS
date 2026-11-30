/* Freestanding libc shims for the GPUOS ring-0 LLM engine. Backs the minimal
 * <string.h>/<stdlib.h>/<stdio.h>/<math.h>/<time.h> in gpuos/inc/ with GPUOS
 * primitives. The engine does essentially no float arithmetic on the host side
 * (just the attention scale); everything else is integer/pointer/byte moves. */
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h> /* memset/memcpy declarations (defined in the driver's os_libc) */

/* GPUOS platform hooks (src/gpuos_host.c). */
extern void *gpuos_alloc(unsigned long size);
extern void gpuos_free(void *ptr);
extern void gpuos_console_puts(const char *s);

/* ---- string.h ---- (memcpy/memset come from the driver's os_libc) ---- */
int memcmp(const void *a, const void *b, size_t n)
{
    const unsigned char *x = a, *y = b;
    for (; n--; x++, y++)
        if (*x != *y)
            return *x - *y;
    return 0;
}
size_t strlen(const char *s)
{
    size_t n = 0;
    while (s[n])
        n++;
    return n;
}
int strcmp(const char *a, const char *b)
{
    while (*a && *a == *b)
        a++, b++;
    return (unsigned char)*a - (unsigned char)*b;
}
int strncmp(const char *a, const char *b, size_t n)
{
    for (; n--; a++, b++)
    {
        if (*a != *b)
            return (unsigned char)*a - (unsigned char)*b;
        if (!*a)
            return 0;
    }
    return 0;
}
char *strncpy(char *d, const char *s, size_t n)
{
    size_t i = 0;
    for (; i < n && s[i]; i++)
        d[i] = s[i];
    for (; i < n; i++)
        d[i] = 0;
    return d;
}

/* ---- stdlib.h ---- */
void *malloc(size_t n)
{
    return gpuos_alloc((unsigned long)n);
}
void free(void *p)
{
    gpuos_free(p);
}
void *calloc(size_t nmemb, size_t sz)
{
    size_t n = nmemb * sz;
    void *p = gpuos_alloc((unsigned long)n);
    if (p)
        memset(p, 0, n);
    return p;
}
char *getenv(const char *name)
{
    (void)name;
    return 0; /* no environment in ring 0 (disables debug toggles) */
}

/* ---- math.h ---- (SSE available in the EFI app) ---- */
float sqrtf(float x)
{
    return __builtin_sqrtf(x);
}

/* ---- time.h ---- (rdtsc; ~ns assuming a few-GHz clock — only used for a
 * generous wait-loop timeout and coarse timing, exactness not required) ---- */
#define CLOCK_MONOTONIC 1
struct timespec
{
    long tv_sec;
    long tv_nsec;
};
int clock_gettime(int clk, struct timespec *ts)
{
    /* Use the calibrated TSC clock (gpuos_host.c), not a hardcoded 3 GHz guess.
     * The old tsc/3 assumed a 3 GHz TSC; on a 4.29 GHz part that overstated
     * elapsed time by ~1.43x and understated every tok/s measurement to match. */
    extern unsigned long long gpuos_time_ns(void);
    (void)clk;
    uint64_t ns = gpuos_time_ns();
    ts->tv_sec = (long)(ns / 1000000000ULL);
    ts->tv_nsec = (long)(ns % 1000000000ULL);
    return 0;
}

/* ---- stdio.h ---- */
typedef struct _gpuos_FILE gpuos_FILE;
gpuos_FILE *const gpuos_stderr = 0;

static char *put_str(char *p, char *end, const char *s)
{
    while (*s && p < end)
        *p++ = *s++;
    return p;
}
static char *put_uint(char *p, char *end, uint64_t v, int base, int upper)
{
    char tmp[24];
    int i = 0;
    const char *digs = upper ? "0123456789ABCDEF" : "0123456789abcdef";
    if (v == 0)
        tmp[i++] = '0';
    while (v)
    {
        tmp[i++] = digs[v % base];
        v /= base;
    }
    while (i-- && p < end)
        *p++ = tmp[i];
    return p;
}

static int vsnprintf_min(char *buf, size_t n, const char *fmt, va_list ap)
{
    char *p = buf, *end = buf + (n ? n - 1 : 0);
    for (; *fmt; fmt++)
    {
        if (*fmt != '%')
        {
            if (p < end)
                *p++ = *fmt;
            continue;
        }
        fmt++;
        /* skip width/flags (minimal) */
        while (*fmt >= '0' && *fmt <= '9')
            fmt++;
        if (*fmt == 'l')
            fmt++;
        if (*fmt == 'l')
            fmt++;
        switch (*fmt)
        {
        case 's':
            p = put_str(p, end, va_arg(ap, const char *));
            break;
        case 'd': {
            long v = va_arg(ap, long);
            if (v < 0)
            {
                if (p < end)
                    *p++ = '-';
                v = -v;
            }
            p = put_uint(p, end, (uint64_t)v, 10, 0);
            break;
        }
        case 'u':
            p = put_uint(p, end, va_arg(ap, unsigned long), 10, 0);
            break;
        case 'x':
            p = put_uint(p, end, va_arg(ap, unsigned long), 16, 0);
            break;
        case 'X':
            p = put_uint(p, end, va_arg(ap, unsigned long), 16, 1);
            break;
        case 'p':
            p = put_str(p, end, "0x");
            p = put_uint(p, end, (uint64_t)(uintptr_t)va_arg(ap, void *), 16, 0);
            break;
        case 'c':
            if (p < end)
                *p++ = (char)va_arg(ap, int);
            break;
        case '%':
            if (p < end)
                *p++ = '%';
            break;
        default:
            if (p < end)
                *p++ = *fmt;
            break;
        }
    }
    if (n)
        *p = 0;
    return (int)(p - buf);
}

int snprintf(char *buf, size_t n, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    int r = vsnprintf_min(buf, n, fmt, ap);
    va_end(ap);
    return r;
}

int fprintf(gpuos_FILE *f, const char *fmt, ...)
{
    (void)f;
    char buf[256];
    va_list ap;
    va_start(ap, fmt);
    int r = vsnprintf_min(buf, sizeof buf, fmt, ap);
    va_end(ap);
    gpuos_console_puts(buf);
    return r;
}
