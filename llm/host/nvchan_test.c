/* Host test: bring up a compute channel and prove it executes host methods by
 * submitting a FIFO semaphore-release pushbuffer and polling for the payload.
 * This is the "the channel runs" milestone (compute kernels come next). */
#include "nv_sdk.h"
#include "nvchan.h"
#include "nvmem.h"
#include "nvrm.h"
#include <stdio.h>
#include <time.h>

/* method header: typ=2 (incrementing), count payload dwords, subc, method>>2 */
static inline uint32_t mh(uint32_t subc, uint32_t mthd, uint32_t count)
{
    return (2u << 28) | (count << 16) | (subc << 13) | (mthd >> 2);
}

int main(void)
{
    nvrm_t rm;
    if (nvrm_open(&rm, 0))
    {
        fprintf(stderr, "nvrm_open failed\n");
        return 1;
    }

    nvchan_t ch;
    int r = nvchan_open(&rm, &ch);
    if (r)
    {
        fprintf(stderr, "nvchan_open failed: step=%d rm_status=0x%x\n", r, rm.last_status);
        return 1;
    }
    printf("channel up: group=0x%08x ctxshare=0x%08x gpfifo=0x%08x compute=0x%08x token=0x%x\n",
           ch.channel_group, ch.ctxshare, ch.gpfifo, ch.compute, ch.work_token);

    /* Semaphore target + pushbuffer, both CPU-mapped VRAM. */
    nvbuf_t sem, pb;
    if (nvmem_alloc(&rm, 0x1000, 1, &sem) != 0)
    {
        fprintf(stderr, "sem alloc failed\n");
        return 1;
    }
    if (nvmem_alloc(&rm, 0x1000, 1, &pb) != 0)
    {
        fprintf(stderr, "pb alloc failed\n");
        return 1;
    }
    volatile uint32_t *semp = (volatile uint32_t *)sem.cpu;
    semp[0] = 0;

    const uint32_t PAYLOAD = 0xCAFEF00Du;
    uint64_t sva = sem.gpu_va;
    volatile uint32_t *q = (volatile uint32_t *)pb.cpu;
    unsigned i = 0;
    q[i++] = mh(0, NVC56F_SEMAPHOREA, 4);
    q[i++] = (uint32_t)(sva >> 32);         /* OFFSET_UPPER */
    q[i++] = (uint32_t)(sva & 0xFFFFFFFCu); /* OFFSET_LOWER (31:2) */
    q[i++] = PAYLOAD;                       /* SEMAPHOREC payload */
    q[i++] = NVC56F_SEMAPHORED_OPERATION_RELEASE | (NVC56F_SEMAPHORED_RELEASE_WFI_DIS << 20) |
             (NVC56F_SEMAPHORED_RELEASE_SIZE_4BYTE << 24);

    printf("submitting %u-dword semaphore release to 0x%llx ...\n", i, (unsigned long long)sva);
    nvchan_submit(&ch, pb.gpu_va, i);

    /* Poll for completion (~2s). */
    struct timespec t0, now;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    int done = 0;
    while (1)
    {
        if (semp[0] == PAYLOAD)
        {
            done = 1;
            break;
        }
        clock_gettime(CLOCK_MONOTONIC, &now);
        double dt = (now.tv_sec - t0.tv_sec) + (now.tv_nsec - t0.tv_nsec) / 1e9;
        if (dt > 2.0)
            break;
    }
    printf("semaphore value = 0x%08x  GPGet=%u GPPut=%u  => %s\n", semp[0], ch.userd->GPGet,
           ch.userd->GPPut, done ? "OK" : "TIMEOUT");

    nvchan_close(&ch);
    nvrm_close(&rm);
    return done ? 0 : 2;
}
