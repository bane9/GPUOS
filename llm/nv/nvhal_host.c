/* NV HAL — host (Linux) backend. Delivers escapes via ioctl() on /dev/nvidia*,
 * maps via mmap(). This is the "with-OS" side of the benchmark: every escape is
 * a syscall. */
#include "nvhal.h"
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

struct nvhal_dev
{
    int fd;
    nvhal_kind kind;
};

nvhal_dev *nvhal_open(nvhal_kind kind, int gpu_index)
{
    char path[64];
    switch (kind)
    {
    case NVHAL_CTL:
        snprintf(path, sizeof path, "/dev/nvidiactl");
        break;
    case NVHAL_GPU:
        snprintf(path, sizeof path, "/dev/nvidia%d", gpu_index);
        break;
    case NVHAL_UVM:
        snprintf(path, sizeof path, "/dev/nvidia-uvm");
        break;
    default:
        return NULL;
    }
    int fd = open(path, O_RDWR | O_CLOEXEC);
    if (fd < 0)
    {
        fprintf(stderr, "nvhal: open %s: %s\n", path, strerror(errno));
        return NULL;
    }

    nvhal_dev *d = calloc(1, sizeof *d);
    if (!d)
    {
        close(fd);
        return NULL;
    }
    d->fd = fd;
    d->kind = kind;
    return d;
}

void nvhal_close(nvhal_dev *d)
{
    if (!d)
        return;
    if (d->fd >= 0)
        close(d->fd);
    free(d);
}

int nvhal_ioctl(nvhal_dev *d, unsigned nr, void *arg, unsigned argsize)
{
    unsigned long req;
    if (!d)
        return -1;
    if (d->kind == NVHAL_UVM)
        req = nr; /* UVM: caller passes the full UVM_* constant as the request */
    else
        req = _IOC(_IOC_READ | _IOC_WRITE, NV_IOCTL_MAGIC, nr, argsize);
    int r = ioctl(d->fd, req, arg);
    return r < 0 ? -errno : 0;
}

void *nvhal_mmap(nvhal_dev *d, uint64_t offset, uint64_t size, int prot)
{
    int p = ((prot & 1) ? PROT_READ : 0) | ((prot & 2) ? PROT_WRITE : 0);
    void *m = mmap(NULL, size, p, MAP_SHARED, d->fd, (off_t)offset);
    return m == MAP_FAILED ? NULL : m;
}

void nvhal_munmap(void *addr, uint64_t size)
{
    if (addr)
        munmap(addr, size);
}

void *nvhal_alloc(uint64_t size)
{
    void *m = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return m == MAP_FAILED ? NULL : m;
}

void *nvhal_phys_to_virt(uint64_t phys)
{
    return (void *)(uintptr_t)phys; /* unused on host (no sysmem present path) */
}

int nvhal_alloc_console(uint32_t hClient, uint32_t hDevice, uint32_t *phMem)
{
    (void)hClient;
    (void)hDevice;
    (void)phMem;
    return -1; /* no privileged internal RMAPI on the host user path */
}

void nvhal_free(void *addr, uint64_t size)
{
    if (addr)
        munmap(addr, size);
}

int nvhal_is_syscall_transport(void)
{
    return 1;
}

int hal_readline(char *buf, int max)
{
    if (!buf || max <= 0)
        return -1;
    if (!fgets(buf, max, stdin))
        return -1;
    int n = (int)strlen(buf);
    while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r'))
        buf[--n] = 0;
    return n;
}

int nvhal_fd(nvhal_dev *d)
{
    return d ? d->fd : -1;
}
