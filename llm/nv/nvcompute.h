/* Compute kernel launch over a GPFIFO channel (Ada / sm_89 / ADA_COMPUTE_A /
 * QMD v03). A cubin is loaded once into a reusable `nvprog`; each launch just
 * patches grid/block + kernel params and dispatches via SEND_PCAS. */
#ifndef GPUOS_NVCOMPUTE_H
#define GPUOS_NVCOMPUTE_H

#include "nvchan.h"
#include "nvelf.h"
#include "nvmem.h"
#include <stddef.h>
#include <stdint.h>

typedef struct
{
    nvchan_t *ch;
    nvrm_t *rm;
    uint32_t gpcs, tpc_per_gpc, sm_per_tpc, warps_per_sm, sm_version;
    nvbuf_t lmem; /* shader local-memory backing (grows as needed) */
    uint32_t lmem_per_tpc;
    nvbuf_t sem; /* completion semaphore (CPU-mapped) */
    uint32_t sem_val;
    nvbuf_t pb;  /* reusable pushbuffer (CPU-mapped) */
    int obj_set; /* SET_OBJECT issued once on the channel */

    /* batched submission: many kernels in one pushbuffer, GPU-serialized, one
     * CPU wait at the end (nvcompute_begin/_end wrap a batch). */
    int batching;
    int batch_setup;      /* per-batch shader-local-mem preamble emitted */
    void *chain_prev;     /* CPU ptr to the previous QMD in the chain (NULL = none) */
    uint32_t pb_n;        /* dword write cursor into pb during a batch */
    nvbuf_t qmd_ring;     /* ring of QMD slots (one per in-flight launch) - active buffer */
    uint32_t qmd_slot_sz; /* bytes per slot */
    uint32_t qmd_slots;   /* number of slots */
    uint8_t *qmd_shadow;  /* cached DRAM staging for QMD ring (single: freed after memcpy) */
    uint32_t next_slot;   /* next free slot in the current batch */

    /* Double-buffered command ring for pipelined (async) submission: the GPU reads
     * ring/pb for frame N while the CPU builds frame N+1 into the other buffer. */
    nvbuf_t qmd_ring_b[2];
    nvbuf_t pb_b[2];
    int cur_buf;           /* which of the two the active qmd_ring/pb point at */
    int pending;           /* an async-submitted batch is in flight */
    uint32_t pending_want; /* sem value that batch releases */
} nvcompute_t;

/* A loaded, launch-ready kernel. */
typedef struct
{
    nvcompute_t *cc;
    nvbuf_t img;         /* program image in VRAM */
    nvbuf_t qmd;         /* QMD + inline constant bank 0 (CPU-mapped) */
    uint32_t qmd_sz;     /* offset of cbank0 within qmd buffer */
    uint32_t param_base; /* offset of kernel params within cbank0 */
    uint32_t prog_size;
    uint8_t qmd_tmpl[0x400]; /* DRAM copy of the template (qmd_sz+param_base bytes);
                              * fill_qmd_slot copies from here, not from UC/WC VRAM */
} nvprog_t;

int nvcompute_init(nvchan_t *ch, nvcompute_t *cc);
void nvcompute_free(nvcompute_t *cc);

/* Read actual GPC + DRAM clocks in MHz (PMUMON). 0 on success. */
int nvcompute_read_clock(nvcompute_t *cc, uint32_t *gpc_mhz, uint32_t *dram_mhz);

/* Batch mode: launches between begin/end are accumulated into one pushbuffer,
 * serialized on the GPU, and awaited once. begin returns 0 on success; end
 * submits + waits and returns 0 on success, <0 on timeout. */
int nvcompute_begin(nvcompute_t *cc);
int nvcompute_end(nvcompute_t *cc);

/* Pipelined submission: submit the current batch WITHOUT waiting (GPU runs it while
 * the CPU builds the next frame into the other buffer), then switch buffers. Call
 * nvcompute_sync() to block on the previously async-submitted batch (e.g. before
 * reusing its buffer). Returns 0 on success. */
int nvcompute_flush_async(nvcompute_t *cc);
int nvcompute_sync(nvcompute_t *cc);

/* Load a kernel from a cubin. 0 on success. */
int nvprog_load(nvcompute_t *cc, const uint8_t *cubin, size_t len, const char *kernel, nvprog_t *p);
void nvprog_free(nvprog_t *p);

/* Launch with grid/block dims; `params`/`params_sz` is the raw CUDA param blob
 * (packed as the kernel expects, placed at its param base). Blocks until done. */
int nvprog_launch(nvprog_t *p, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, uint32_t by,
                  uint32_t bz, const void *params, uint32_t params_sz);

/* Convenience: load + launch (pointer-only args) + free, for one-off kernels. */
int nvcompute_run(nvcompute_t *cc, const uint8_t *cubin, size_t len, const char *kernel,
                  uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, uint32_t by, uint32_t bz,
                  const uint64_t *arg_addrs, int nargs);

#endif /* GPUOS_NVCOMPUTE_H */
