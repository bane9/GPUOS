/* nvcap — LD_PRELOAD interposer to capture what the NVIDIA GL driver produces.
 *
 * Hooks open/ioctl/mmap on /dev/nvidia* so we can see, for a real GL app
 * (quake2-gl), the RM objects the driver allocates (classes: the 3D class, the
 * texture/sampler headers, the shader program buffers, ...) and dump the GPU
 * buffers it CPU-maps — which hold the generated vertex/fragment SASS and the
 * pipeline-state method data. We then reproduce that in GPUOS's 3D class path.
 *
 * Submission uses a usermode doorbell (direct MMIO), not an ioctl, so this does
 * NOT capture the live method-submit order; it captures objects + buffer bytes.
 * Dump all tracked nvidia maps with SIGUSR1 (and at exit).
 *
 *   gcc -shared -fPIC -O2 -o nvcap.so nvcap.c -ldl
 *   NVCAP_DIR=/tmp/nvcap LD_PRELOAD=./nvcap.so __NV_PRIME_RENDER_OFFLOAD=1 \
 *     __GLX_VENDOR_LIBRARY_NAME=nvidia ./quake2-gl
 *   kill -USR1 <pid>    # dump buffers mid-run
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define NV_IOCTL_MAGIC 'F'
#define NV_ESC_RM_ALLOC 0x2B
#define NV_ESC_RM_ALLOC_MEMORY 0x27
#define NV_ESC_RM_MAP_MEMORY 0x4E

static int (*real_ioctl)(int, unsigned long, ...);
static void *(*real_mmap)(void *, size_t, int, int, int, off_t);
static int (*real_munmap)(void *, size_t);
static int (*real_open)(const char *, int, ...);
static int (*real_openat)(int, const char *, int, ...);

/* Skip dumping maps larger than this (framebuffers/heaps); shaders are small.
 * Override with NVCAP_MAXDUMP (bytes). */
static size_t max_dump = 16u << 20;

static pthread_mutex_t lk = PTHREAD_MUTEX_INITIALIZER;
static FILE *logf;

#define MAXFD 1024
static char nv_fd[MAXFD]; /* nv_fd[fd] = 1 if fd is /dev/nvidia* */

#define MAXMAP 4096
static struct
{
    void *addr;
    size_t len;
    int fd;
} maps[MAXMAP];
static int nmaps;

static int alloc_count;

static void ensure(void)
{
    if (!real_ioctl)
    {
        real_ioctl = dlsym(RTLD_NEXT, "ioctl");
        real_mmap = dlsym(RTLD_NEXT, "mmap");
        real_munmap = dlsym(RTLD_NEXT, "munmap");
        real_open = dlsym(RTLD_NEXT, "open");
        real_openat = dlsym(RTLD_NEXT, "openat");
        const char *md = getenv("NVCAP_MAXDUMP");
        if (md)
            max_dump = strtoull(md, 0, 0);
    }
    if (!logf)
    {
        const char *d = getenv("NVCAP_DIR");
        char p[512];
        snprintf(p, sizeof p, "%s/nvcap.log", d ? d : "/tmp");
        logf = fopen(p, "w");
        if (logf)
            setvbuf(logf, 0, _IOLBF, 0);
    }
}

static void dump_all(int sig)
{
    (void)sig;
    const char *d = getenv("NVCAP_DIR");
    if (!d)
        d = "/tmp";
    pthread_mutex_lock(&lk);
    if (logf)
        fprintf(logf, "=== DUMP %d nvidia maps ===\n", nmaps);
    for (int i = 0; i < nmaps; i++)
    {
        if (!maps[i].addr || maps[i].len == 0 || maps[i].len > max_dump)
            continue; /* removed (munmap'd) or too big (framebuffer/heap) */
        char p[512];
        snprintf(p, sizeof p, "%s/map_%03d_%p_%zx.bin", d, i, maps[i].addr, maps[i].len);
        FILE *f = fopen(p, "wb");
        if (f)
        {
            fwrite(maps[i].addr, 1, maps[i].len, f);
            fclose(f);
            if (logf)
                fprintf(logf, "  dumped %s (%zu bytes)\n", p, maps[i].len);
        }
    }
    pthread_mutex_unlock(&lk);
}

static void dump_atexit(void)
{
    dump_all(0);
}

__attribute__((constructor)) static void init(void)
{
    ensure();
    signal(SIGUSR1, dump_all);
    atexit(dump_atexit);
    if (logf)
        fprintf(logf, "nvcap loaded (pid %d)\n", getpid());
}

static void note_open(const char *path, int fd)
{
    if (fd >= 0 && fd < MAXFD && path && strncmp(path, "/dev/nvidia", 11) == 0)
    {
        nv_fd[fd] = 1;
        if (logf)
            fprintf(logf, "open %s -> fd %d\n", path, fd);
    }
}

int open(const char *path, int flags, ...)
{
    ensure();
    mode_t m = 0;
    if (flags & O_CREAT)
    {
        va_list a;
        va_start(a, flags);
        m = va_arg(a, int);
        va_end(a);
    }
    int fd = real_open(path, flags, m);
    note_open(path, fd);
    return fd;
}

int openat(int dfd, const char *path, int flags, ...)
{
    ensure();
    mode_t m = 0;
    if (flags & O_CREAT)
    {
        va_list a;
        va_start(a, flags);
        m = va_arg(a, int);
        va_end(a);
    }
    int fd = real_openat(dfd, path, flags, m);
    note_open(path, fd);
    return fd;
}

int ioctl(int fd, unsigned long request, ...)
{
    ensure();
    va_list a;
    va_start(a, request);
    void *arg = va_arg(a, void *);
    va_end(a);

    int r = real_ioctl(fd, request, arg);

    if (fd >= 0 && fd < MAXFD && nv_fd[fd] && _IOC_TYPE(request) == NV_IOCTL_MAGIC && arg)
    {
        unsigned nr = _IOC_NR(request);
        if (nr == NV_ESC_RM_ALLOC)
        {
            uint32_t *p = (uint32_t *)arg;
            uint32_t parent = p[1], newh = p[2], cls = p[3];
            pthread_mutex_lock(&lk);
            alloc_count++;
            if (logf)
                fprintf(logf, "RM_ALLOC parent=0x%08x new=0x%08x class=0x%04x\n", parent, newh,
                        cls);
            pthread_mutex_unlock(&lk);
        }
        else if (nr == NV_ESC_RM_MAP_MEMORY)
        {
            if (logf)
                fprintf(logf, "RM_MAP_MEMORY (ioctl)\n");
        }
    }
    return r;
}

void *mmap(void *addr, size_t len, int prot, int flags, int fd, off_t off)
{
    ensure();
    void *p = real_mmap(addr, len, prot, flags, fd, off);
    if (p != MAP_FAILED && fd >= 0 && fd < MAXFD && nv_fd[fd] && (prot & PROT_READ))
    {
        pthread_mutex_lock(&lk);
        if (nmaps < MAXMAP)
        {
            maps[nmaps].addr = p;
            maps[nmaps].len = len;
            maps[nmaps].fd = fd;
            nmaps++;
        }
        if (logf)
            fprintf(logf, "mmap fd=%d -> %p len=0x%zx prot=%d\n", fd, p, len, prot);
        pthread_mutex_unlock(&lk);
    }
    return p;
}

int munmap(void *addr, size_t len)
{
    ensure();
    pthread_mutex_lock(&lk);
    for (int i = 0; i < nmaps; i++)
        if (maps[i].addr == addr)
        {
            maps[i].addr = 0; /* drop so exit-dump won't touch freed memory */
            maps[i].len = 0;
        }
    pthread_mutex_unlock(&lk);
    return real_munmap(addr, len);
}
