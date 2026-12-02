/* Compute kernel launch. See nvcompute.h. Mirrors the proven direct-ioctl path
 * (tinygrad ops_nv): QMD v03 from cubin metadata, SEND_PCAS launch. */
#include "nvcompute.h"
#include "nv_sdk.h"
#include "qmd_v03.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define SHARED_MEM_WINDOW 0x729400000000ULL
#define LOCAL_MEM_WINDOW 0x729300000000ULL
#define QMD_SZ 0x100u /* round_up(0x40*4, 256) */

#define ALIGN_UP(x, a) (((x) + (a) - 1) & ~((uint64_t)(a) - 1))
#define RND_UP(x, a) ((((x) + (a) - 1) / (a)) * (a))

/* Pack value v into QMD bit-range [lo..hi] (little-endian bit order). */
static void qmd_set(uint8_t *q, int hi, int lo, uint64_t v)
{
    for (int bit = lo; bit <= hi; bit++)
    {
        int b = (int)((v >> (bit - lo)) & 1);
        q[bit >> 3] = (uint8_t)((q[bit >> 3] & ~(1u << (bit & 7))) | (b << (bit & 7)));
    }
}

typedef struct
{
    volatile uint32_t *p;
    uint32_t n;
} pb_t;
static void mhdr(pb_t *pb, uint32_t subc, uint32_t mthd, uint32_t count)
{
    pb->p[pb->n++] = (2u << 28) | (count << 16) | (subc << 13) | (mthd >> 2);
}
static void mval(pb_t *pb, uint32_t v)
{
    pb->p[pb->n++] = v;
}

static uint32_t gr_info(nvrm_t *rm, uint32_t index)
{
    NV2080_CTRL_GR_INFO info;
    memset(&info, 0, sizeof info);
    info.index = index;
    NV2080_CTRL_GR_GET_INFO_PARAMS p;
    memset(&p, 0, sizeof p);
    p.grInfoListSize = 1;
    p.grInfoList = (NvP64)(uintptr_t)&info;
    if (nvrm_control(rm, rm->subdevice, NV2080_CTRL_CMD_GR_GET_INFO, &p, sizeof p) != 0)
        return 0;
    return info.data;
}

/* Request max clocks. On GSP GPUs all clock/VF arbitration lives in GSP firmware;
 * a client raises clocks by issuing a sticky perf boost (what the CUDA driver
 * does on cudaSetDevice: BOOST_TO_MAX + DURATION_INFINITE). One call, sticky
 * until cleared. NOTE: GSP currently accepts this (NV_OK) but does not appear to
 * raise the memory clock under GPUOS -- see the GSP boot-handshake note below;
 * this call is correct and becomes effective once that is addressed. */
/* Request max clocks (what the CUDA driver does on cudaSetDevice). NOTE: on GSP
 * GPUs the clock governor lives in GSP firmware. Under GPUOS, GSP accepts this
 * (NV_OK) but does NOT raise clocks -- verified against PERF_BOOST, RATED_TDP
 * force-lock, AND a faithful replay of the exact perf-limits-set blob that
 * `nvidia-smi -lmc` sends on this same open driver. The blocker is GSP's
 * boot-time handshake (system_info/registry/power-state leaving the arbiter
 * conservative), not the control. This call is correct and becomes effective
 * once that handshake is made faithful. */
/* Read actual GPC + DRAM clocks (MHz) via the PMUMON clock sampler. Returns 0 on
 * success. Clock observability for the GSP-perf investigation. */
static int read_gpu_clock(nvrm_t *rm, uint32_t *gpc_mhz, uint32_t *dram_mhz)
{
    NV2080_CTRL_CLK_PMUMON_CLK_DOMAINS_GET_SAMPLES_PARAMS *p = malloc(sizeof *p);
    if (!p)
        return -1;
    memset(p, 0, sizeof *p);
    int r = nvrm_control(rm, rm->subdevice, NV2080_CTRL_CMD_CLK_PMUMON_CLK_DOMAINS_GET_SAMPLES, p,
                         sizeof *p);
    int ok = -1;
    if (r == 0)
    {
        uint32_t ns = p->super.numSamples;
        if (ns == 0)
            ns = 1; /* some impls fill samples[0] without advancing numSamples */
        for (int i = (int)ns - 1; i >= 0; i--)
        {
            uint32_t g = p->samples[i].gpcClkFreqKHz, d = p->samples[i].dramClkFreqKHz;
            if (g && g != 0xffffffffu)
            {
                *gpc_mhz = g / 1000;
                *dram_mhz = (d != 0xffffffffu) ? d / 1000 : 0;
                ok = 0;
                break;
            }
        }
    }
    free(p);
    return (ok == 0) ? 0 : r ? r : -2;
}

/* GPUOS provides nv_printf; the host build does not. Weak so both link; the
 * clock log is simply skipped on host. */
__attribute__((weak)) int nv_printf(unsigned int, const char *, ...);

static void force_max_clocks(nvrm_t *rm)
{
    NV2080_CTRL_PERF_BOOST_PARAMS b;
    memset(&b, 0, sizeof b);
    b.flags = NV2080_CTRL_PERF_BOOST_FLAGS_CMD_BOOST_TO_MAX | (1u << 4) /* _CUDA_YES */;
    b.duration = NV2080_CTRL_PERF_BOOST_DURATION_INFINITE;
    nvrm_control(rm, rm->subdevice, NV2080_CTRL_CMD_PERF_BOOST, &b, sizeof b);

    uint32_t gpc = 0, dram = 0;
    int cr = read_gpu_clock(rm, &gpc, &dram);
    if (nv_printf)
        nv_printf(0, "[perf] clocks after boost: gpc=%u dram=%u MHz (rd=%d)\n", gpc, dram, cr);
}

int nvcompute_read_clock(nvcompute_t *cc, uint32_t *gpc_mhz, uint32_t *dram_mhz)
{
    return read_gpu_clock(cc->rm, gpc_mhz, dram_mhz);
}

int nvcompute_init(nvchan_t *ch, nvcompute_t *cc)
{
    memset(cc, 0, sizeof *cc);
    cc->ch = ch;
    cc->rm = ch->rm;
    force_max_clocks(cc->rm);
    cc->gpcs = gr_info(cc->rm, NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_GPCS);
    cc->tpc_per_gpc = gr_info(cc->rm, NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_TPC_PER_GPC);
    cc->sm_per_tpc = gr_info(cc->rm, NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_SM_PER_TPC);
    cc->warps_per_sm = gr_info(cc->rm, NV2080_CTRL_GR_INFO_INDEX_MAX_WARPS_PER_SM);
    cc->sm_version = gr_info(cc->rm, NV2080_CTRL_GR_INFO_INDEX_SM_VERSION);
    if (!cc->gpcs || !cc->tpc_per_gpc || !cc->sm_per_tpc || !cc->warps_per_sm)
        return -1;

    /* Completion semaphore in COHERENT SYSMEM (WB, GPU-snooped): wait_sem spins on
     * cc->sem.cpu for the whole GPU window. In VRAM that CPU read goes over BAR1 and
     * is uncached (WC reads don't cache) -> a PCIe round-trip every spin iteration.
     * In sysmem the GPU's RELEASE0 write lands coherently and the CPU spins on an
     * L1-cached line -> zero PCIe reads until completion. Fall back to VRAM if the
     * sysmem path is unavailable (e.g. the host harness, whose sysmem alloc fails). */
    if (nvmem_alloc_sysmem(cc->rm, 0x1000, &cc->sem) != 0 &&
        nvmem_alloc(cc->rm, 0x1000, 1, &cc->sem) != 0)
        return -2;
    *(volatile uint32_t *)cc->sem.cpu = 0;

    /* QMD ring + pushbuffer are DOUBLE-BUFFERED so the GPU can read frame N's ring/pb
     * while the CPU builds frame N+1 into the other buffer (pipelined async submit). */
    cc->qmd_slot_sz = 0x400; /* QMD(0x100) + cbank0 driver region + args */
    cc->qmd_slots = 1024;
    for (int b = 0; b < 2; b++)
    {
        if (nvmem_alloc(cc->rm, 0x40000, 1, &cc->pb_b[b]) != 0)
            return -3;
        if (nvmem_alloc(cc->rm, (uint64_t)cc->qmd_slot_sz * cc->qmd_slots, 1, &cc->qmd_ring_b[b]) !=
            0)
            return -4;
    }
    cc->cur_buf = 0;
    cc->pb = cc->pb_b[0];
    cc->qmd_ring = cc->qmd_ring_b[0];
    cc->qmd_shadow = (uint8_t *)malloc((uint64_t)cc->qmd_slot_sz * cc->qmd_slots);
    if (!cc->qmd_shadow)
        return -5;
    memset(cc->qmd_shadow, 0, (uint64_t)cc->qmd_slot_sz * cc->qmd_slots);
    return 0;
}

static int ensure_lmem(nvcompute_t *cc, uint32_t slm)
{
    uint32_t per_tpc = (uint32_t)RND_UP(
        (uint64_t)RND_UP(slm * 32u, 0x200) * cc->warps_per_sm * cc->sm_per_tpc, 0x8000);
    uint64_t size = (uint64_t)per_tpc * cc->tpc_per_gpc * cc->gpcs;
    if (size == 0)
        size = 0x8000;
    if (cc->lmem.gpu_va && cc->lmem.size >= size)
    {
        if (per_tpc > cc->lmem_per_tpc)
            cc->lmem_per_tpc = per_tpc;
        return 0;
    }
    if (cc->lmem.gpu_va)
        nvmem_free(cc->rm, &cc->lmem);
    if (nvmem_alloc(cc->rm, size, 0, &cc->lmem) != 0)
        return -1;
    cc->lmem_per_tpc = per_tpc ? per_tpc : 0x8000;
    return 0;
}

int nvprog_load(nvcompute_t *cc, const uint8_t *cubin, size_t len, const char *kernel, nvprog_t *p)
{
    nvrm_t *rm = cc->rm;
    nvelf_t e;
    memset(p, 0, sizeof *p);
    p->cc = cc;
    if (nvelf_parse(cubin, len, kernel, &e) != 0)
        return -1;

    /* Upload program image. */
    if (nvmem_alloc(rm, ALIGN_UP(e.image_size, 0x1000) + 0x1000, 1, &p->img) != 0)
    {
        nvelf_free(&e);
        return -2;
    }
    memcpy((void *)p->img.cpu, e.image, e.image_size);
    for (int i = 0; i < e.nrelocs; i++)
    {
        uint64_t v = (p->img.gpu_va + e.relocs[i].sym_off) >> e.relocs[i].shift;
        uint8_t *dst = (uint8_t *)p->img.cpu + e.relocs[i].apply_off;
        if (e.relocs[i].width == 8)
            memcpy(dst, &v, 8);
        else
        {
            uint32_t v32 = (uint32_t)v;
            memcpy(dst, &v32, 4);
        }
    }

    uint32_t slm = (uint32_t)RND_UP(e.lcmem, 32);
    if (ensure_lmem(cc, slm) != 0)
    {
        nvmem_free(rm, &p->img);
        nvelf_free(&e);
        return -3;
    }

    uint32_t cbuf0_sz = e.cbufs[0].valid ? e.cbufs[0].size : e.cbuf0_param_base;
    uint32_t max_args = 1024;
    uint32_t kernargs = (uint32_t)RND_UP((uint64_t)e.cbuf0_param_base + max_args, 256);
    if (nvmem_alloc(rm, ALIGN_UP(QMD_SZ + kernargs, 0x10000), 1, &p->qmd) != 0)
    {
        nvmem_free(rm, &p->img);
        nvelf_free(&e);
        return -4;
    }
    memset((void *)p->qmd.cpu, 0, QMD_SZ + kernargs);
    p->qmd_sz = QMD_SZ;
    p->param_base = e.cbuf0_param_base;
    p->prog_size = e.prog_size;

    uint8_t *q = (uint8_t *)p->qmd.cpu;
    uint32_t *cb0 = (uint32_t *)((uint8_t *)p->qmd.cpu + QMD_SZ);
    uint64_t cb0_gpu = p->qmd.gpu_va + QMD_SZ;

    cb0[6] = (uint32_t)SHARED_MEM_WINDOW;
    cb0[7] = (uint32_t)(SHARED_MEM_WINDOW >> 32);
    cb0[8] = (uint32_t)LOCAL_MEM_WINDOW;
    cb0[9] = (uint32_t)(LOCAL_MEM_WINDOW >> 32);
    cb0[10] = 0xfffdc0;
    cb0[11] = 0;

    uint32_t smem_cfg = (e.shmem <= 32768 ? 32768 : (e.shmem <= 65536 ? 65536 : 102400)) / 4096 + 1;
    qmd_set(q, QMD_QMD_MAJOR_VERSION, 3);
    qmd_set(q, QMD_SM_GLOBAL_CACHING_ENABLE, 1);
    qmd_set(q, QMD_SHARED_MEMORY_SIZE, e.shmem);
    qmd_set(q, QMD_REGISTER_COUNT_V, e.regs);
    qmd_set(q, QMD_SHADER_LOCAL_MEMORY_HIGH_SIZE, slm);
    qmd_set(q, QMD_QMD_GROUP_ID, 0x3f);
    /* We use no textures, and each launch has its own constant-bank slot, so the
     * texture/const invalidates are unnecessary. A per-QMD L1_SYSMEMBAR costs
     * ~100us/launch; the dependent-QMD chain already orders producer→consumer, so
     * a lighter L1_MEMBAR suffices for cross-kernel visibility. */
    qmd_set(q, QMD_INVALIDATE_SHADER_DATA_CACHE, 1);
    qmd_set(q, QMD_API_VISIBLE_CALL_LIMIT, 1);
    qmd_set(q, QMD_SAMPLER_INDEX, 1);
    qmd_set(q, QMD_BARRIER_COUNT, 1);
    qmd_set(q, QMD_CWD_MEMBAR_TYPE, 3 /* L1_MEMBAR */);
    qmd_set(q, QMD_MIN_SM_CONFIG_SHARED_MEM_SIZE, smem_cfg);
    qmd_set(q, QMD_TARGET_SM_CONFIG_SHARED_MEM_SIZE, smem_cfg);
    qmd_set(q, QMD_MAX_SM_CONFIG_SHARED_MEM_SIZE, 0x1a);
    qmd_set(q, QMD_PROGRAM_PREFETCH_SIZE, (e.prog_size >> 8) < 0x1ff ? (e.prog_size >> 8) : 0x1ff);
    qmd_set(q, QMD_SASS_VERSION, ((cc->sm_version & 0xf00) >> 4) | (cc->sm_version & 0xf));

    qmd_set(q, QMD_CONSTANT_BUFFER_SIZE_SHIFTED4(0), cbuf0_sz);
    qmd_set(q, QMD_CONSTANT_BUFFER_VALID(0), 1);
    qmd_set(q, QMD_CONSTANT_BUFFER_ADDR_LOWER(0), (uint32_t)cb0_gpu);
    qmd_set(q, QMD_CONSTANT_BUFFER_ADDR_UPPER(0), (uint32_t)(cb0_gpu >> 32));
    for (int i = 1; i < NVELF_MAX_CBUFS; i++)
        if (e.cbufs[i].valid)
        {
            uint64_t a = p->img.gpu_va + e.cbufs[i].off;
            qmd_set(q, QMD_CONSTANT_BUFFER_SIZE_SHIFTED4(i), e.cbufs[i].size);
            qmd_set(q, QMD_CONSTANT_BUFFER_VALID(i), 1);
            qmd_set(q, QMD_CONSTANT_BUFFER_ADDR_LOWER(i), (uint32_t)a);
            qmd_set(q, QMD_CONSTANT_BUFFER_ADDR_UPPER(i), (uint32_t)(a >> 32));
        }

    uint64_t prog = p->img.gpu_va + e.prog_off;
    qmd_set(q, QMD_PROGRAM_ADDRESS_LOWER, (uint32_t)prog);
    qmd_set(q, QMD_PROGRAM_ADDRESS_UPPER, (uint32_t)(prog >> 32));
    qmd_set(q, QMD_PROGRAM_PREFETCH_ADDR_LOWER_SHIFTED, (uint32_t)(prog >> 8));
    qmd_set(q, QMD_PROGRAM_PREFETCH_ADDR_UPPER_SHIFTED, (uint32_t)(prog >> 8 >> 32));

    /* Mirror the finished template into DRAM once, so per-launch fill reads cached
     * memory instead of doing 132 slow VRAM reads per token (the fill bottleneck). */
    memcpy(p->qmd_tmpl, (void *)p->qmd.cpu, p->qmd_sz + p->param_base);

    nvelf_free(&e);
    return 0;
}

/* Copy the program's template QMD into the next ring slot and patch grid/block,
 * blockDim/gridDim, kernel args, and the constant-bank-0 pointer (-> this slot).
 * Returns the slot's GPU address. */
static uint64_t fill_qmd_slot(nvcompute_t *cc, nvprog_t *p, uint32_t gx, uint32_t gy, uint32_t gz,
                              uint32_t bx, uint32_t by, uint32_t bz, const void *params,
                              uint32_t params_sz, uint8_t **out_base)
{
    uint32_t slot = cc->next_slot++;
    uint8_t *base = cc->qmd_shadow + (uint64_t)slot * cc->qmd_slot_sz; /* build in DRAM */
    uint64_t gpu = cc->qmd_ring.gpu_va + (uint64_t)slot * cc->qmd_slot_sz;
    *out_base = base;

    /* QMD + the cbank0 driver region (windows etc.); args land past param_base.
     * Source is the DRAM mirror (p->qmd_tmpl), not UC/WC VRAM -> fast cached copy. */
    memcpy(base, p->qmd_tmpl, p->qmd_sz + p->param_base);
    qmd_set(base, QMD_CTA_RASTER_WIDTH, gx);
    qmd_set(base, QMD_CTA_RASTER_HEIGHT, gy);
    qmd_set(base, QMD_CTA_RASTER_DEPTH, gz);
    qmd_set(base, QMD_CTA_THREAD_DIMENSION0, bx);
    qmd_set(base, QMD_CTA_THREAD_DIMENSION1, by);
    qmd_set(base, QMD_CTA_THREAD_DIMENSION2, bz);

    uint32_t *cb0 = (uint32_t *)(base + p->qmd_sz);
    cb0[0] = bx;
    cb0[1] = by;
    cb0[2] = bz;
    cb0[3] = gx;
    cb0[4] = gy;
    cb0[5] = gz;
    if (params && params_sz)
        memcpy(base + p->qmd_sz + p->param_base, params, params_sz);

    uint64_t cb0_gpu = gpu + p->qmd_sz;
    qmd_set(base, QMD_CONSTANT_BUFFER_ADDR_LOWER(0), (uint32_t)cb0_gpu);
    qmd_set(base, QMD_CONSTANT_BUFFER_ADDR_UPPER(0), (uint32_t)(cb0_gpu >> 32));
    return gpu;
}

/* One-time (per channel) object + shader-memory-window setup, and per-batch
 * shader-local-memory + cache-invalidate preamble. */
static void emit_preamble(nvcompute_t *cc, pb_t *pb)
{
    if (!cc->obj_set)
    {
        mhdr(pb, 1, NVC6C0_SET_OBJECT, 1);
        mval(pb, ADA_COMPUTE_A);
        /* HW shader local/shared memory windows (else SKEDCHECK17_MEMORY_WINDOW_OVERLAP). */
        mhdr(pb, 1, NVC6C0_SET_SHADER_LOCAL_MEMORY_WINDOW_A, 2);
        mval(pb, (uint32_t)(LOCAL_MEM_WINDOW >> 32));
        mval(pb, (uint32_t)LOCAL_MEM_WINDOW);
        mhdr(pb, 1, NVC6C0_SET_SHADER_SHARED_MEMORY_WINDOW_A, 2);
        mval(pb, (uint32_t)(SHARED_MEM_WINDOW >> 32));
        mval(pb, (uint32_t)SHARED_MEM_WINDOW);
        cc->obj_set = 1;
    }
    mhdr(pb, 1, NVC6C0_SET_SHADER_LOCAL_MEMORY_A, 2);
    mval(pb, (uint32_t)(cc->lmem.gpu_va >> 32));
    mval(pb, (uint32_t)cc->lmem.gpu_va);
    mhdr(pb, 1, NVC6C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A, 3);
    mval(pb, (uint32_t)((uint64_t)cc->lmem_per_tpc >> 32));
    mval(pb, cc->lmem_per_tpc);
    mval(pb, 0xff);
    mhdr(pb, 1, NVC6C0_INVALIDATE_SHADER_CACHES_NO_WFI, 1);
    mval(pb, (1u << 0) | (1u << 4) | (1u << 12));
}

/* Point the previous QMD's dependent slot at `next_gpu` so it launches when the
 * previous finishes — chains kernels back-to-back with no host/pipeline stall. */
static void chain_qmd(uint8_t *prev, uint64_t next_gpu)
{
    qmd_set(prev, QMD_DEPENDENT_QMD0_POINTER, next_gpu >> 8);
    qmd_set(prev, QMD_DEPENDENT_QMD0_ACTION, 1);
    qmd_set(prev, QMD_DEPENDENT_QMD0_PREFETCH, 1);
    qmd_set(prev, QMD_DEPENDENT_QMD0_ENABLE, 1);
}

/* GPUOS runs the RM with polled interrupts: service them while waiting so the
 * job-completion interrupt gets handled. Weak + NULL-checked so the host build
 * (no GPUOS runtime) links and skips it. */
__attribute__((weak)) void gpuos_poll_isr(void);

static inline uint64_t ws_rdtsc(void)
{
    unsigned lo, hi;
    __asm__ __volatile__("lfence; rdtsc" : "=a"(lo), "=d"(hi));
    return ((uint64_t)hi << 32) | lo;
}

/* The completion semaphore is written directly to memory by the GPU's RELEASE0
 * unit -- it becomes visible with no interrupt servicing. So spin on the memory
 * value and only service GSP (rm_isr) occasionally (~30us), to drain async GSP
 * events and surface channel faults before the 10s timeout. Calling rm_isr every
 * spin costs several BAR0 MMIO reads (VM-exits under vfio) for nothing. */
static int wait_sem(nvcompute_t *cc, uint32_t want)
{
    volatile uint32_t *semp = (volatile uint32_t *)cc->sem.cpu;
    struct timespec t0, now;
    uint64_t last_poll = 0;
    const uint64_t POLL_IVL = 90000; /* ~30us @3GHz */
    clock_gettime(CLOCK_MONOTONIC, &t0);
    while (*semp < want)
    {
        uint64_t nowc = ws_rdtsc();
        if (gpuos_poll_isr && nowc - last_poll >= POLL_IVL)
        {
            gpuos_poll_isr();
            last_poll = nowc;
        }
        else
        {
            __asm__ __volatile__("pause");
        }
        clock_gettime(CLOCK_MONOTONIC, &now);
        if ((now.tv_sec - t0.tv_sec) + (now.tv_nsec - t0.tv_nsec) / 1e9 > 10.0)
            return -5;
    }
    return 0;
}

/* Close out the current QMD chain (last QMD releases the completion semaphore) and
 * submit it. Does NOT wait. Returns the released sem value, or 0 if nothing to flush. */
static uint32_t flush_pb_submit(nvcompute_t *cc)
{
    if (!cc->chain_prev)
        return 0;
    uint32_t want = ++cc->sem_val;
    uint8_t *last = (uint8_t *)cc->chain_prev;
    uint64_t sva = cc->sem.gpu_va;
    qmd_set(last, QMD_RELEASE0_ADDRESS_LOWER, (uint32_t)sva);
    qmd_set(last, QMD_RELEASE0_ADDRESS_UPPER, (uint32_t)(sva >> 32));
    qmd_set(last, QMD_RELEASE0_PAYLOAD_LOWER, want);
    qmd_set(last, QMD_RELEASE0_STRUCTURE_SIZE, 2);
    qmd_set(last, QMD_RELEASE0_PAYLOAD64B, 1);
    qmd_set(last, QMD_RELEASE0_ENABLE, 1);

    /* Bulk-copy the DRAM-built QMD chain into the active VRAM ring, then drain the WC
     * write buffers so the GPU sees it before we submit. */
    memcpy((void *)cc->qmd_ring.cpu, cc->qmd_shadow, (uint64_t)cc->next_slot * cc->qmd_slot_sz);
    __sync_synchronize();
    nvchan_submit(cc->ch, cc->pb.gpu_va, cc->pb_n);
    cc->pb_n = 0;
    cc->next_slot = 0;
    cc->batch_setup = 0;
    cc->chain_prev = 0;
    return want;
}

/* Submit the current chain and wait for it (synchronous flush). */
static int flush_pb(nvcompute_t *cc)
{
    uint32_t want = flush_pb_submit(cc);
    if (!want)
        return 0;
    return wait_sem(cc, want);
}

/* Submit the current batch without waiting, then switch to the other command buffer
 * so the next frame's build doesn't clobber the one the GPU is now reading. */
int nvcompute_flush_async(nvcompute_t *cc)
{
    uint32_t want = flush_pb_submit(cc);
    if (want)
    {
        cc->pending = 1;
        cc->pending_want = want;
    }
    cc->cur_buf ^= 1;
    cc->qmd_ring = cc->qmd_ring_b[cc->cur_buf];
    cc->pb = cc->pb_b[cc->cur_buf];
    cc->batching = 0;
    return 0;
}

/* Block until the previously async-submitted batch completes. */
int nvcompute_sync(nvcompute_t *cc)
{
    int r = 0;
    if (cc->pending)
    {
        r = wait_sem(cc, cc->pending_want);
        cc->pending = 0;
    }
    return r;
}

int nvcompute_begin(nvcompute_t *cc)
{
    cc->batching = 1;
    cc->pb_n = 0;
    cc->next_slot = 0;
    cc->batch_setup = 0;
    cc->chain_prev = 0;
    return 0;
}

int nvcompute_end(nvcompute_t *cc)
{
    int r = flush_pb(cc);
    cc->batching = 0;
    return r;
}

int nvprog_launch(nvprog_t *p, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, uint32_t by,
                  uint32_t bz, const void *params, uint32_t params_sz)
{
    nvcompute_t *cc = p->cc;
    int immediate = !cc->batching;
    if (immediate)
    {
        cc->pb_n = 0;
        cc->next_slot = 0;
        cc->batch_setup = 0;
        cc->chain_prev = 0;
    }
    else if (cc->next_slot >= cc->qmd_slots || cc->pb_n + 64 > (cc->pb.size / 4))
    {
        if (flush_pb(cc) != 0)
            return -5; /* chain full: flush, then start a fresh one */
    }

    uint8_t *base;
    uint64_t qmd_gpu = fill_qmd_slot(cc, p, gx, gy, gz, bx, by, bz, params, params_sz, &base);

    pb_t pb = {(volatile uint32_t *)cc->pb.cpu, cc->pb_n};
    if (!cc->batch_setup)
    {
        emit_preamble(cc, &pb);
        cc->batch_setup = 1;
    }
    if (!cc->chain_prev)
    {
        /* head of the chain: dispatch it; the rest are pulled via dependency */
        mhdr(&pb, 1, NVC6C0_SEND_PCAS_A, 1);
        mval(&pb, (uint32_t)(qmd_gpu >> 8));
        mhdr(&pb, 1, NVC6C0_SEND_SIGNALING_PCAS2_B, 1);
        mval(&pb, NVC6C0_SEND_SIGNALING_PCAS2_B_PCAS_ACTION_PREFETCH_SCHEDULE);
    }
    else
    {
        chain_qmd((uint8_t *)cc->chain_prev, qmd_gpu);
    }
    cc->chain_prev = base;
    cc->pb_n = pb.n;

    if (immediate)
        return flush_pb(cc);
    return 0;
}

void nvprog_free(nvprog_t *p)
{
    if (p->img.gpu_va)
        nvmem_free(p->cc->rm, &p->img);
    if (p->qmd.gpu_va)
        nvmem_free(p->cc->rm, &p->qmd);
    memset(p, 0, sizeof *p);
}

int nvcompute_run(nvcompute_t *cc, const uint8_t *cubin, size_t len, const char *kernel,
                  uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, uint32_t by, uint32_t bz,
                  const uint64_t *arg_addrs, int nargs)
{
    nvprog_t p;
    int r = nvprog_load(cc, cubin, len, kernel, &p);
    if (r)
        return r;
    r = nvprog_launch(&p, gx, gy, gz, bx, by, bz, arg_addrs, (uint32_t)nargs * 8u);
    nvprog_free(&p);
    return r;
}

void nvcompute_free(nvcompute_t *cc)
{
    if (cc->lmem.gpu_va)
        nvmem_free(cc->rm, &cc->lmem);
    if (cc->sem.gpu_va)
        nvmem_free(cc->rm, &cc->sem);
    for (int b = 0; b < 2; b++)
    {
        if (cc->pb_b[b].gpu_va)
            nvmem_free(cc->rm, &cc->pb_b[b]);
        if (cc->qmd_ring_b[b].gpu_va)
            nvmem_free(cc->rm, &cc->qmd_ring_b[b]);
    }
    if (cc->qmd_shadow)
        free(cc->qmd_shadow);
    memset(cc, 0, sizeof *cc);
}
