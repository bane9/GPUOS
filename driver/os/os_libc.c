/* GPUOS: minimal freestanding libc primitives.
 *
 * The RM core localizes its own memcpy/memset, but our layer (and gcc's
 * loop-idiom lowering) still needs global mem and str symbols. Provide them.
 */

__attribute__((weak)) void *memcpy(void *d, const void *s, unsigned long n)
{
    unsigned char *dp = d;
    const unsigned char *sp = s;
    while (n--)
        *dp++ = *sp++;
    return d;
}

__attribute__((weak)) void *memmove(void *d, const void *s, unsigned long n)
{
    unsigned char *dp = d;
    const unsigned char *sp = s;
    if (dp < sp)
    {
        while (n--)
            *dp++ = *sp++;
    }
    else
    {
        dp += n;
        sp += n;
        while (n--)
            *--dp = *--sp;
    }
    return d;
}

__attribute__((weak)) void *memset(void *d, int c, unsigned long n)
{
    unsigned char *dp = d;
    while (n--)
        *dp++ = (unsigned char)c;
    return d;
}

__attribute__((weak)) int memcmp(const void *a, const void *b, unsigned long n)
{
    const unsigned char *pa = a, *pb = b;
    while (n--)
    {
        if (*pa != *pb)
            return (int)*pa - (int)*pb;
        pa++;
        pb++;
    }
    return 0;
}

__attribute__((weak)) unsigned long strlen(const char *s)
{
    const char *p = s;
    while (*p)
        p++;
    return (unsigned long)(p - s);
}

__attribute__((weak)) int strcmp(const char *a, const char *b)
{
    while (*a && (*a == *b))
    {
        a++;
        b++;
    }
    return (int)(unsigned char)*a - (int)(unsigned char)*b;
}

__attribute__((weak)) char *strcpy(char *d, const char *s)
{
    char *r = d;
    while ((*d++ = *s++))
    {
    }
    return r;
}
