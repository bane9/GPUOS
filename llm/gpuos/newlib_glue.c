/* GPUOS platform libc glue (newlib retargeting / "libgloss").
 *
 * GPUOS uses newlib as its C library. newlib provides string/stdio/math/etc.;
 * this file supplies the pieces newlib leaves to the platform: malloc (newlib
 * was built -DMALLOC_PROVIDED), the clock, and the handful of POSIX syscalls its
 * reent layer calls. Everything bridges to the GPUOS runtime (src/gpuos_host.c):
 *   gpuos_alloc/free, gpuos_console_puts, gpuos_time_ns, gpuos_read_file.
 *
 * This replaces the old hand-written engine_libc.c and is shared by every engine
 * on the platform (the LLM, Quake, ...).
 */
#include <errno.h>
#include <reent.h>
#include <stdint.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/types.h>
#include <time.h>

extern void *gpuos_alloc(unsigned long size);
extern void gpuos_free(void *p);
extern int gpuos_read_file(const char *name, void **buf, unsigned long long *size);
extern void gpuos_console_puts(const char *s);
extern unsigned long long gpuos_time_ns(void);

/* ---- malloc (newlib built MALLOC_PROVIDED): pool-backed, size-prefixed ----- */
void *malloc(size_t n)
{
    unsigned long *p = (unsigned long *)gpuos_alloc(n + 16);
    if (!p)
        return 0;
    p[0] = n;
    return (char *)p + 16;
}
void free(void *q)
{
    if (q)
        gpuos_free((char *)q - 16);
}
void *calloc(size_t a, size_t b)
{
    size_t n = a * b;
    void *p = malloc(n);
    if (p)
        memset(p, 0, n);
    return p;
}
void *realloc(void *q, size_t n)
{
    if (!q)
        return malloc(n);
    unsigned long old = ((unsigned long *)((char *)q - 16))[0];
    void *p = malloc(n);
    if (p)
        memcpy(p, q, old < n ? old : n);
    free(q);
    return p;
}
void *_malloc_r(struct _reent *r, size_t n)
{
    (void)r;
    return malloc(n);
}
void _free_r(struct _reent *r, void *p)
{
    (void)r;
    free(p);
}
void *_calloc_r(struct _reent *r, size_t a, size_t b)
{
    (void)r;
    return calloc(a, b);
}
void *_realloc_r(struct _reent *r, void *p, size_t n)
{
    (void)r;
    return realloc(p, n);
}

/* ---- clock (POSIX; not in base newlib libc) ------------------------------- */
int clock_gettime(clockid_t clk, struct timespec *ts)
{
    (void)clk;
    unsigned long long ns = gpuos_time_ns();
    ts->tv_sec = (time_t)(ns / 1000000000ull);
    ts->tv_nsec = (long)(ns % 1000000000ull);
    return 0;
}
int gettimeofday(struct timeval *tv, void *tz)
{
    (void)tz;
    if (tv)
    {
        unsigned long long ns = gpuos_time_ns();
        tv->tv_sec = ns / 1000000000ull;
        tv->tv_usec = (ns / 1000ull) % 1000000ull;
    }
    return 0;
}

/* ---- file I/O: whole-file-in-RAM, read once and cached by name ------------
 * gpuos_read_file reads an entire file from the boot volume. Consumers like
 * Quake's pak filesystem reopen the same (184 MB) pak once per asset during a
 * map load, so a read-per-open would re-read hundreds of MB each time and, since
 * the EFI pages are never freed, leak until AllocatePages fails. Instead every
 * distinct file is read once into a name-keyed cache and each open() returns a
 * fresh fd (its own position) over the shared buffer; close() just releases the
 * fd. Buffers live for the program's lifetime (fine: paks stay mapped). */
#define MAXFD 64
#define MAXCACHE 16

typedef struct
{
    char name[64];
    unsigned char *buf;
    long size;
} cfile_t;
static cfile_t g_cache[MAXCACHE];

typedef struct
{
    int used;
    unsigned char *buf;
    long size, pos;
} vfile_t;
static vfile_t g_files[MAXFD];

/* Read `name` (once), returning its cached buffer + size, or 0 on failure. */
static unsigned char *cache_get(const char *name, long *size)
{
    int i;
    for (i = 0; i < MAXCACHE; i++)
        if (g_cache[i].buf && !strcmp(g_cache[i].name, name))
        {
            *size = g_cache[i].size;
            return g_cache[i].buf;
        }
    void *buf = 0;
    unsigned long long sz = 0;
    if (gpuos_read_file(name, &buf, &sz) != 0 || !buf)
        return 0;
    *size = (long)sz;
    for (i = 0; i < MAXCACHE; i++)
        if (!g_cache[i].buf)
        {
            int k = 0;
            for (; name[k] && k < (int)sizeof g_cache[i].name - 1; k++)
                g_cache[i].name[k] = name[k];
            g_cache[i].name[k] = 0;
            g_cache[i].buf = buf;
            g_cache[i].size = (long)sz;
            break;
        }
    /* Cache full: still usable this open, just not retained (rare). */
    return (unsigned char *)buf;
}

int open(const char *path, int flags, ...)
{
    (void)flags;
    const char *name = path, *s;
    for (s = path; *s; s++)
        if (*s == '/' || *s == '\\')
            name = s + 1;
    long size = 0;
    unsigned char *buf = cache_get(name, &size);
    if (!buf)
    {
        errno = ENOENT;
        return -1;
    }
    for (int fd = 3; fd < MAXFD; fd++)
        if (!g_files[fd].used)
        {
            g_files[fd].used = 1;
            g_files[fd].buf = buf;
            g_files[fd].size = size;
            g_files[fd].pos = 0;
            return fd;
        }
    errno = EMFILE;
    return -1;
}
int close(int fd)
{
    if (fd >= 3 && fd < MAXFD && g_files[fd].used)
        g_files[fd].used = 0; /* buffer is cache-owned; do not free */
    return 0;
}
_READ_WRITE_RETURN_TYPE read(int fd, void *dst, size_t n)
{
    if (fd < 3 || fd >= MAXFD || !g_files[fd].used)
        return 0;
    vfile_t *f = &g_files[fd];
    long avail = f->size - f->pos;
    if (avail <= 0)
        return 0;
    if ((long)n > avail)
        n = avail;
    memcpy(dst, f->buf + f->pos, n);
    f->pos += n;
    return n;
}
_READ_WRITE_RETURN_TYPE write(int fd, const void *src, size_t n)
{
    if (fd == 1 || fd == 2)
    {
        char tmp[256];
        size_t i = 0;
        const char *p = src;
        while (i < n)
        {
            size_t k = 0;
            while (i < n && k < sizeof tmp - 1)
                tmp[k++] = p[i++];
            tmp[k] = 0;
            gpuos_console_puts(tmp);
        }
    }
    return n;
}
off_t lseek(int fd, off_t off, int whence)
{
    if (fd < 3 || fd >= MAXFD || !g_files[fd].used)
        return -1;
    vfile_t *f = &g_files[fd];
    long np = (whence == 0) ? off : (whence == 1) ? f->pos + off : f->size + off;
    if (np < 0)
        np = 0;
    if (np > f->size)
        np = f->size;
    f->pos = np;
    return np;
}
int fstat(int fd, struct stat *st)
{
    memset(st, 0, sizeof *st);
    st->st_mode = S_IFREG;
    if (fd >= 3 && fd < MAXFD && g_files[fd].used)
        st->st_size = g_files[fd].size;
    return 0;
}
int isatty(int fd)
{
    return (fd >= 0 && fd <= 2);
}

/* ---- misc stubs newlib references ----------------------------------------- */
int getpid(void)
{
    return 1;
}
int kill(int pid, int sig)
{
    (void)pid;
    (void)sig;
    errno = EINVAL;
    return -1;
}
int link(const char *a, const char *b)
{
    (void)a;
    (void)b;
    errno = EMLINK;
    return -1;
}
int unlink(const char *p)
{
    (void)p;
    return 0;
}
void _exit(int code)
{
    (void)code;
    for (;;)
        __asm__ __volatile__("hlt");
}

static char s_heap[1 << 20];
static char *s_brk = s_heap;
void *_sbrk(ptrdiff_t incr)
{
    char *p = s_brk;
    if (s_brk + incr > s_heap + sizeof s_heap)
    {
        errno = ENOMEM;
        return (void *)-1;
    }
    s_brk += incr;
    return p;
}
