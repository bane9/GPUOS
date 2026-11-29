/* GPUOS: driver console/formatting services.
 *
 * A compact vsnprintf backs os_snprintf, nv_printf and nv_dev_vprintf so the
 * RM core's own log messages reach the GPUOS console during bring-up.
 */
#include "gpuos_host.h"
#include "nv.h"
#include "os-interface.h"
#include "os/os.h"
#include <stdarg.h>

/* ---- compact vsnprintf -------------------------------------------------- */
static void emit(char *buf, NvU32 size, NvU32 *pos, char c)
{
    if (*pos + 1 < size)
        buf[*pos] = c;
    (*pos)++;
}

static void emit_str(char *buf, NvU32 size, NvU32 *pos, const char *s, int width, int left,
                     char pad, int prec)
{
    int len = 0;
    const char *p = s ? s : "(null)";
    while (p[len] && (prec < 0 || len < prec))
        len++;
    if (!left)
        while (len < width--)
            emit(buf, size, pos, pad);
    for (int i = 0; i < len; i++)
        emit(buf, size, pos, p[i]);
    if (left)
        while (len < width--)
            emit(buf, size, pos, ' ');
}

static void emit_num(char *buf, NvU32 size, NvU32 *pos, unsigned long long v, unsigned base,
                     int is_signed, int upper, int width, char pad, int left)
{
    char tmp[32];
    int n = 0, neg = 0;
    const char *digits = upper ? "0123456789ABCDEF" : "0123456789abcdef";
    if (is_signed && (long long)v < 0)
    {
        neg = 1;
        v = (unsigned long long)(-(long long)v);
    }
    if (v == 0)
        tmp[n++] = '0';
    while (v)
    {
        tmp[n++] = digits[v % base];
        v /= base;
    }
    if (neg)
        tmp[n++] = '-';
    if (!left)
        while (n < width--)
            emit(buf, size, pos, pad);
    while (n--)
        emit(buf, size, pos, tmp[n]);
    if (left)
        while (n < width--)
            emit(buf, size, pos, ' ');
}

static NvS32 gpuos_vsnprintf(char *buf, NvU32 size, const char *fmt, va_list ap)
{
    NvU32 pos = 0;
    for (const char *f = fmt; *f; f++)
    {
        if (*f != '%')
        {
            emit(buf, size, &pos, *f);
            continue;
        }
        f++;
        int left = 0, width = 0, lcount = 0, prec = -1;
        char pad = ' ';
        while (*f == '-' || *f == '0')
        {
            if (*f == '-')
                left = 1;
            else
                pad = '0';
            f++;
        }
        while (*f >= '0' && *f <= '9')
        {
            width = width * 10 + (*f - '0');
            f++;
        }
        if (*f == '.')
        { /* precision */
            f++;
            if (*f == '*')
            {
                prec = va_arg(ap, int);
                f++;
            }
            else
            {
                prec = 0;
                while (*f >= '0' && *f <= '9')
                {
                    prec = prec * 10 + (*f - '0');
                    f++;
                }
            }
        }
        while (*f == 'l')
        {
            lcount++;
            f++;
        }
        if (*f == 'z')
        {
            lcount = 2;
            f++;
        }
        switch (*f)
        {
        case 'c':
            emit(buf, size, &pos, (char)va_arg(ap, int));
            break;
        case 's':
            emit_str(buf, size, &pos, va_arg(ap, const char *), width, left, pad, prec);
            break;
        case 'd':
        case 'i': {
            long long v = lcount >= 2   ? va_arg(ap, long long)
                          : lcount == 1 ? va_arg(ap, long)
                                        : va_arg(ap, int);
            emit_num(buf, size, &pos, (unsigned long long)v, 10, 1, 0, width, pad, left);
            break;
        }
        case 'u': {
            unsigned long long v = lcount >= 2   ? va_arg(ap, unsigned long long)
                                   : lcount == 1 ? va_arg(ap, unsigned long)
                                                 : va_arg(ap, unsigned);
            emit_num(buf, size, &pos, v, 10, 0, 0, width, pad, left);
            break;
        }
        case 'x':
        case 'X': {
            unsigned long long v = lcount >= 2   ? va_arg(ap, unsigned long long)
                                   : lcount == 1 ? va_arg(ap, unsigned long)
                                                 : va_arg(ap, unsigned);
            emit_num(buf, size, &pos, v, 16, 0, *f == 'X', width, pad, left);
            break;
        }
        case 'p':
            emit(buf, size, &pos, '0');
            emit(buf, size, &pos, 'x');
            emit_num(buf, size, &pos, (unsigned long long)(NvUPtr)va_arg(ap, void *), 16, 0, 0,
                     width, pad, left);
            break;
        case '%':
            emit(buf, size, &pos, '%');
            break;
        default:
            emit(buf, size, &pos, '%');
            emit(buf, size, &pos, *f);
            break;
        }
    }
    if (size)
        buf[pos < size ? pos : size - 1] = '\0';
    return (NvS32)pos;
}

/* ---- os-interface / nv printf ------------------------------------------- */
NvS32 os_snprintf(char *buf, NvU32 size, const char *fmt, ...)
{
    va_list ap;
    NvS32 r;
    va_start(ap, fmt);
    r = gpuos_vsnprintf(buf, size, fmt, ap);
    va_end(ap);
    return r;
}

int nv_printf(NvU32 debuglevel, const char *printf_format, ...)
{
    char line[512];
    va_list ap;
    int r;
    (void)debuglevel;
    va_start(ap, printf_format);
    r = gpuos_vsnprintf(line, sizeof(line), printf_format, ap);
    va_end(ap);
    gpuos_console_puts(line);
    return r;
}

int nv_dev_vprintf(struct nv_state_t *nv, NV_LOG_LEVEL level, const char *format, va_list ap)
{
    char line[512];
    int r;
    (void)nv;
    (void)level;
    r = gpuos_vsnprintf(line, sizeof(line), format, ap);
    gpuos_console_puts(line);
    return r;
}
