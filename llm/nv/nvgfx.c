/* 3D graphics via the Ada 3D class (ADA_A, 0xC997). See nvgfx.h.
 * Phase 0: object + color target + CLEAR_SURFACE. */
#include "nvgfx.h"
#include <string.h>
#include <time.h>

/* ADA_A class id. */
#define ADA_A 0xC997

/* NVC997 method offsets (bytes) used in Phase 0 — from clc997.h. */
#define M_SET_OBJECT 0x0000
#define M_REPORT_SEMAPHORE_PAYLOAD_LOWER 0x0158 /* then UPPER, ADDR_LO, ADDR_HI, EXECUTE */
#define M_REPORT_SEMAPHORE_EXECUTE 0x0168
#define M_SET_COLOR_TARGET_A(j) (0x0800 + (j) * 64) /* A,B,WIDTH,HEIGHT,FORMAT,MEMORY,3D,PITCH */
#define M_SET_VIEWPORT_CLIP_HORIZONTAL(j) (0x0c00 + (j) * 16) /* H, V */
#define M_SET_COLOR_CLEAR_VALUE(i) (0x0d80 + (i) * 4)
#define M_SET_WINDOW_OFFSET_X 0x0df8         /* X, Y */
#define M_SET_SURFACE_CLIP_HORIZONTAL 0x0ff4 /* H, V */
#define M_SET_CT_SELECT 0x121c
#define M_SET_ZT_SELECT 0x1538
#define M_CLEAR_SURFACE 0x19d0

/* Field values. */
#define FMT_A8R8G8B8 0xCF
#define MEM_BLOCKLINEAR_BH2 0x10 /* BLOCK_HEIGHT=TWO_GOBS(1)<<4, LAYOUT=BLOCKLINEAR(0) */
#define CLEAR_RGBA_EN 0x3C       /* R|G|B|A enable (bits 2..5), Z/stencil off */
/* EXECUTE: OPERATION_RELEASE(0) | PIPELINE_LOCATION_ALL(0xF<<2) | STRUCTURE_SIZE_ONE_WORD(1<<13) */
#define REPORT_EXEC_RELEASE_1W ((0xFu << 2) | (1u << 13))

#define RND_UP(x, a) ((((x) + (a) - 1) / (a)) * (a))

typedef struct
{
    volatile uint32_t *p;
    uint32_t n;
} pb_t;

/* Incrementing method header (type 2), subchannel subc, `count` data dwords. */
static void mhdr(pb_t *pb, uint32_t subc, uint32_t mthd, uint32_t count)
{
    pb->p[pb->n++] = (2u << 28) | (count << 16) | (subc << 13) | (mthd >> 2);
}
static void mval(pb_t *pb, uint32_t v)
{
    pb->p[pb->n++] = v;
}
/* One method + one value (count=1). */
static void m1(pb_t *pb, uint32_t subc, uint32_t mthd, uint32_t v)
{
    mhdr(pb, subc, mthd, 1);
    mval(pb, v);
}

static union {
    float f;
    uint32_t u;
} g_fu;
static uint32_t f2u(float f)
{
    g_fu.f = f;
    return g_fu.u;
}

int nvgfx_init(nvchan_t *ch, nvgfx_t *g, uint32_t w, uint32_t h)
{
    int st;
    memset(g, 0, sizeof *g);
    g->ch = ch;
    g->rm = ch->rm;
    g->rt_w = w;
    g->rt_h = h;
    (void)st;

    /* The 3D object was allocated by nvchan_open_cls(NVGFX_3D_CLASS) before the
     * channel was scheduled (RM rejects adding objects to a running channel). */
    g->obj = ch->compute;
    if (!g->obj)
        return -1;

    if (nvmem_alloc(g->rm, 0x10000, 1, &g->pb) != 0)
        return -2;
    if (nvmem_alloc(g->rm, 0x1000, 1, &g->sem) != 0)
        return -3;
    *(volatile uint32_t *)g->sem.cpu = 0;

    /* Block-linear A8R8G8B8 render target. Over-allocate generously: a uniform
     * clear fills the whole surface regardless of swizzle. */
    uint64_t rt_sz = (uint64_t)RND_UP(w * 4, 256) * RND_UP(h, 128) * 2;
    if (rt_sz < (2u << 20))
        rt_sz = (2u << 20);
    if (nvmem_alloc(g->rm, rt_sz, 1, &g->rt) != 0)
        return -4;
    memset((void *)g->rt.cpu, 0, rt_sz);
    return 0;
}

/* GPUOS polled-ISR hook (weak; host build skips it). */
__attribute__((weak)) void gpuos_poll_isr(void);

static int wait_sem(nvgfx_t *g, uint32_t want)
{
    volatile uint32_t *semp = (volatile uint32_t *)g->sem.cpu;
    struct timespec t0, now;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    while (*semp < want)
    {
        if (gpuos_poll_isr)
            gpuos_poll_isr();
        else
            __asm__ __volatile__("pause");
        clock_gettime(CLOCK_MONOTONIC, &now);
        if ((now.tv_sec - t0.tv_sec) + (now.tv_nsec - t0.tv_nsec) / 1e9 > 10.0)
            return -5;
    }
    return 0;
}

int nvgfx_clear(nvgfx_t *g, float r, float gg, float b, float a)
{
    const uint32_t SUBC = 0; /* 3D on subchannel 0 */
    pb_t pb = {(volatile uint32_t *)g->pb.cpu, 0};
    uint32_t w = g->rt_w, h = g->rt_h;
    uint64_t rt = g->rt.gpu_va;

    if (!g->obj_set)
    {
        m1(&pb, SUBC, M_SET_OBJECT, ADA_A);
        g->obj_set = 1;
    }

    /* Color target 0: A(upper),B(lower),WIDTH,HEIGHT,FORMAT,MEMORY as one burst. */
    mhdr(&pb, SUBC, M_SET_COLOR_TARGET_A(0), 6);
    mval(&pb, (uint32_t)(rt >> 32)); /* A: offset upper */
    mval(&pb, (uint32_t)rt);         /* B: offset lower */
    mval(&pb, w);                    /* WIDTH (pixels) */
    mval(&pb, h);                    /* HEIGHT (pixels) */
    mval(&pb, FMT_A8R8G8B8);         /* FORMAT */
    mval(&pb, MEM_BLOCKLINEAR_BH2);  /* MEMORY: block-linear, 2 gobs high */
    /* THIRD_DIMENSION(0x818)=1, ARRAY_PITCH(0x81c)=whole surface */
    mhdr(&pb, SUBC, M_SET_COLOR_TARGET_A(0) + 0x18, 2);
    mval(&pb, 1);
    mval(&pb, (uint32_t)(g->rt.size >> 2));

    m1(&pb, SUBC, M_SET_CT_SELECT, 1); /* one target, target0=slot0 */
    m1(&pb, SUBC, M_SET_ZT_SELECT, 0); /* no depth target */

    /* Surface clip + viewport clip = full RT. */
    mhdr(&pb, SUBC, M_SET_SURFACE_CLIP_HORIZONTAL, 2);
    mval(&pb, (w << 16) | 0);
    mval(&pb, (h << 16) | 0);
    mhdr(&pb, SUBC, M_SET_VIEWPORT_CLIP_HORIZONTAL(0), 2);
    mval(&pb, (w << 16) | 0);
    mval(&pb, (h << 16) | 0);
    mhdr(&pb, SUBC, M_SET_WINDOW_OFFSET_X, 2);
    mval(&pb, 0);
    mval(&pb, 0);

    /* Clear color (4 floats RGBA) + clear. */
    mhdr(&pb, SUBC, M_SET_COLOR_CLEAR_VALUE(0), 4);
    mval(&pb, f2u(r));
    mval(&pb, f2u(gg));
    mval(&pb, f2u(b));
    mval(&pb, f2u(a));
    m1(&pb, SUBC, M_CLEAR_SURFACE, CLEAR_RGBA_EN);

    /* Report-semaphore release so the CPU can wait. */
    uint32_t want = ++g->sem_val;
    uint64_t sva = g->sem.gpu_va;
    mhdr(&pb, SUBC, M_REPORT_SEMAPHORE_PAYLOAD_LOWER, 5);
    mval(&pb, want);                   /* PAYLOAD_LOWER */
    mval(&pb, 0);                      /* PAYLOAD_UPPER */
    mval(&pb, (uint32_t)sva);          /* ADDRESS_LOWER */
    mval(&pb, (uint32_t)(sva >> 32));  /* ADDRESS_UPPER */
    mval(&pb, REPORT_EXEC_RELEASE_1W); /* EXECUTE: release, all pipeline, one word */

    __sync_synchronize();
    nvchan_submit(g->ch, g->pb.gpu_va, pb.n);
    return wait_sem(g, want);
}

void nvgfx_free(nvgfx_t *g)
{
    if (g->rt.gpu_va)
        nvmem_free(g->rm, &g->rt);
    if (g->sem.gpu_va)
        nvmem_free(g->rm, &g->sem);
    if (g->pb.gpu_va)
        nvmem_free(g->rm, &g->pb);
    /* g->obj is owned by the channel (freed in nvchan_close). */
    memset(g, 0, sizeof *g);
}
