/* GPUOS: os_* string/memory services (os-interface.h). */
#include "os-interface.h"

/* Provided by os_libc.c */
void *memcpy(void *, const void *, unsigned long);
void *memset(void *, int, unsigned long);
unsigned long strlen(const char *);

void *os_mem_copy(void *dst, const void *src, NvU32 length)
{
    return memcpy(dst, src, (unsigned long)length);
}

void *os_mem_set(void *dst, NvU8 c, NvU32 length)
{
    return memset(dst, (int)c, (unsigned long)length);
}

NvS32 os_mem_cmp(const NvU8 *a, const NvU8 *b, NvU32 length)
{
    NvU32 i;
    for (i = 0; i < length; i++)
        if (a[i] != b[i])
            return (NvS32)a[i] - (NvS32)b[i];
    return 0;
}

NvU32 os_string_length(const char *s)
{
    return (NvU32)strlen(s);
}

char *os_string_copy(char *dst, const char *src)
{
    char *r = dst;
    while ((*dst++ = *src++))
    {
    }
    return r;
}

NvS32 os_string_compare(const char *a, const char *b)
{
    while (*a && (*a == *b))
    {
        a++;
        b++;
    }
    return (NvS32)(NvU8)*a - (NvS32)(NvU8)*b;
}

NvU32 os_strtoul(const char *str, char **endp, NvU32 base)
{
    NvU32 val = 0;
    const char *p = str;

    while (*p == ' ' || *p == '\t')
        p++;
    if (base == 0)
    {
        if (p[0] == '0' && (p[1] == 'x' || p[1] == 'X'))
        {
            base = 16;
            p += 2;
        }
        else if (p[0] == '0')
        {
            base = 8;
            p++;
        }
        else
            base = 10;
    }
    else if (base == 16 && p[0] == '0' && (p[1] == 'x' || p[1] == 'X'))
    {
        p += 2;
    }
    for (;;)
    {
        NvU32 digit;
        char c = *p;
        if (c >= '0' && c <= '9')
            digit = (NvU32)(c - '0');
        else if (c >= 'a' && c <= 'f')
            digit = (NvU32)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F')
            digit = (NvU32)(c - 'A' + 10);
        else
            break;
        if (digit >= base)
            break;
        val = val * base + digit;
        p++;
    }
    if (endp)
        *endp = (char *)p;
    return val;
}
