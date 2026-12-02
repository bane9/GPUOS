/* GPUOS GL backend over the compute rasterizer. See glrast.h.
 *
 * Implements the fixed-function GL 1.1 subset Quake 2 ref_gl uses: matrix stacks,
 * immediate mode (glBegin/glEnd/glVertex/glTexCoord/glColor), vertex arrays,
 * texture objects, and render state. Each glEnd/glDrawArrays transforms + near-
 * clips the primitive on the CPU and launches a rasterizer kernel that does the
 * per-pixel work on the GPU. No GL extensions are advertised, so ref_gl takes the
 * plain core-GL paths (lightmaps via two-pass blend, RGBA textures).
 */
#include <GL/gl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef GL_BGR
#define GL_BGR 0x80E0
#endif
#ifndef GL_BGRA
#define GL_BGRA 0x80E1
#endif
#define GL_TEXTURE0_SGIS 0x835E
#define GL_TEXTURE1_SGIS 0x835F

#include "../llm/kernels/raster_shared.h"
#include "../llm/nv/nvchan.h"
#include "../llm/nv/nvcompute.h"
#include "../llm/nv/nvmem.h"
#include "../llm/nv/nvrm.h"
#include "glrast.h"

/* ------------------------------------------------------------------ GPU side */
extern const unsigned char raster_cubin[];
extern unsigned int raster_cubin_len;
/* The cubin is provided by the platform: host test passes it via glrast_set_cubin;
 * GPUOS links it from the boot volume. Keep a settable pointer. */
static const uint8_t *g_cubin;
static size_t g_cubin_len;
void glrast_set_cubin(const uint8_t *c, size_t n)
{
    g_cubin = c;
    g_cubin_len = n;
}

static nvrm_t rm;
static nvchan_t ch;
static nvcompute_t cc;
static uint64_t g_gpu_busy_ns, g_gpu_busy_frames; /* GPU flush+wait time accumulator */
static uint64_t g_gpu_busy_min_ns = ~0ull;        /* lightest frame (floor) */
static nvprog_t k_clear, k_cleartiles, k_bin, k_rastertiled, k_resolve, k_blend, k_blendtiled;
static nvprog_t k_present; /* GPU present: packed fb -> scanout (no CPU blit) */
static int gpu_ready;

static nvbuf_t b_gbuf, b_fb, b_verts, b_args, b_states, b_tilecount, b_tilelist;
static nvbuf_t b_verts_b[2], b_args_b[2], b_states_b[2]; /* double-buffered geometry */
static int g_buf;                                        /* active geometry buffer (0/1) */
static nvbuf_t b_tilecount2, b_tilelist2;                /* separate tile bins for the blend pass */
static nvbuf_t b_present; /* coherent sysmem: GPU writes frame, CPU reads it cached */
static int tiles_x, tiles_y;
#define MAX_PER_TILE 2048 /* max triangles binned to one 16x16 tile */
static int fb_w, fb_h;
static int frame_resolved;

/* Per-frame draws are batched into one GPU submission (nvcompute_begin/_end) so
 * we wait once per batch instead of once per draw. Because batched launches run
 * later, each draw's args + vertices must live in a RING (a shared buffer would
 * be overwritten before the GPU reads it). Flush (one wait) when a ring fills. */
#define VERT_RING (512 * 1024)     /* xverts (~20 MB) */
#define STATE_RING (VERT_RING / 3) /* one tristate per triangle */
#define ARGS_RING 2048             /* arg slots (draw_args / opaque_batch) */
#define FLUSH_AT 900               /* launches before forcing a flush (< qmd_slots) */
#define ACCUM_CAP 16384            /* max verts in one glBegin/glEnd */

int glrast_gpu_init(void)
{
    if (gpu_ready)
        return 0;
    if (!g_cubin)
    {
        fprintf(stderr, "glrast: no cubin set\n");
        return -1;
    }
    if (nvrm_open(&rm, 0) || nvchan_open(&rm, &ch) || nvcompute_init(&ch, &cc))
    {
        fprintf(stderr, "glrast: GPU init failed 0x%x\n", rm.last_status);
        return -1;
    }
    if (nvprog_load(&cc, g_cubin, g_cubin_len, "clear_gbuf", &k_clear) ||
        nvprog_load(&cc, g_cubin, g_cubin_len, "clear_tiles", &k_cleartiles) ||
        nvprog_load(&cc, g_cubin, g_cubin_len, "bin_tris", &k_bin) ||
        nvprog_load(&cc, g_cubin, g_cubin_len, "raster_tiled", &k_rastertiled) ||
        nvprog_load(&cc, g_cubin, g_cubin_len, "resolve", &k_resolve) ||
        nvprog_load(&cc, g_cubin, g_cubin_len, "raster_blend_tiled", &k_blendtiled) ||
        nvprog_load(&cc, g_cubin, g_cubin_len, "present_blit", &k_present) ||
        nvprog_load(&cc, g_cubin, g_cubin_len, "draw_blend", &k_blend))
    {
        fprintf(stderr, "glrast: kernel load failed\n");
        return -1;
    }
    /* Double-buffered geometry rings: the GPU bins/rasterizes frame N's verts while
     * the CPU transforms+writes frame N+1 into the other set (pipelined submission). */
    for (int b = 0; b < 2; b++)
    {
        nvmem_alloc(&rm, (uint64_t)sizeof(xvert) * VERT_RING, 1, &b_verts_b[b]);
        nvmem_alloc(&rm, (uint64_t)sizeof(draw_args) * ARGS_RING, 1, &b_args_b[b]);
        nvmem_alloc(&rm, (uint64_t)sizeof(tristate) * STATE_RING, 1, &b_states_b[b]);
    }
    g_buf = 0;
    b_verts = b_verts_b[0];
    b_args = b_args_b[0];
    b_states = b_states_b[0];
    gpu_ready = 1;
    return 0;
}

static void gpu_set_fbsize(int w, int h)
{
    if (fb_w == w && fb_h == h)
        return;
    if (b_gbuf.gpu_va)
        nvmem_free(&rm, &b_gbuf);
    if (b_fb.gpu_va)
        nvmem_free(&rm, &b_fb);
    int rcg = nvmem_alloc(&rm, (uint64_t)w * h * 8, 1, &b_gbuf);
    int rcf = nvmem_alloc(&rm, (uint64_t)w * h * 4, 1, &b_fb);
    if (rcg || rcf || !b_gbuf.gpu_va || !b_fb.gpu_va || !b_fb.cpu)
        fprintf(stderr,
                "[glrast] FB ALLOC FAIL gbuf(rc=%d va=0x%llx) fb(rc=%d va=0x%llx cpu=%p) st=0x%x\n",
                rcg, (unsigned long long)b_gbuf.gpu_va, rcf, (unsigned long long)b_fb.gpu_va,
                b_fb.cpu, rm.last_status);
    tiles_x = (w + TILE - 1) / TILE;
    tiles_y = (h + TILE - 1) / TILE;
    int ntiles = tiles_x * tiles_y;
    if (b_tilecount.gpu_va)
        nvmem_free(&rm, &b_tilecount);
    if (b_tilelist.gpu_va)
        nvmem_free(&rm, &b_tilelist);
    if (b_tilecount2.gpu_va)
        nvmem_free(&rm, &b_tilecount2);
    if (b_tilelist2.gpu_va)
        nvmem_free(&rm, &b_tilelist2);
    nvmem_alloc(&rm, (uint64_t)ntiles * 4, 1, &b_tilecount);
    nvmem_alloc(&rm, (uint64_t)ntiles * MAX_PER_TILE * 4, 1, &b_tilelist);
    nvmem_alloc(&rm, (uint64_t)ntiles * 4, 1, &b_tilecount2);
    nvmem_alloc(&rm, (uint64_t)ntiles * MAX_PER_TILE * 4, 1, &b_tilelist2);
    /* coherent sysmem present buffer: GPU copies the frame here, CPU reads cached */
    if (b_present.gpu_va)
        nvmem_free(&rm, &b_present);
    int rcp = nvmem_alloc_sysmem(&rm, (uint64_t)w * h * 4, &b_present);
    if (rcp != 0)
        fprintf(stderr, "[glrast] sysmem present FAILED rc=%d (%s) st=0x%x\n", rcp,
                rcp == -1   ? "NV01_MEMORY_SYSTEM alloc"
                : rcp == -6 ? "RM_MAP_MEMORY_DMA (vaspace)"
                            : "CPU map",
                rm.last_status);
    else
        fprintf(stderr, "[glrast] sysmem present ON: gpu_va=0x%llx phys=0x%llx cpu=%p\n",
                (unsigned long long)b_present.gpu_va, (unsigned long long)b_present.vram_phys,
                b_present.cpu);
    fb_w = w;
    fb_h = h;
}

static draw_args A;     /* staging for clear/blend launches */
static opaque_batch OA; /* staging for the merged opaque launch */

/* GPU present: map the GPU's existing console/scanout surface into a GPU VA (the
 * NV01_MEMORY_FRAMEBUFFER_CONSOLE class) and present with a GPU kernel straight to
 * it, eliminating the CPU framebuffer blit entirely. Falls back to present_cb if
 * the console surface can't be mapped. */
int glrast_no_present;         /* benchmark: skip the present blit (pure raster) */
static int scanout_set;        /* glrast_set_scanout was called */
static int scanout_pitch_px;   /* scanout stride in pixels */
static uint64_t scanout_bytes; /* full scanout surface size for the mapping */
static nvbuf_t b_scanout;      /* GPU VA of the console/scanout surface */
static uint64_t g_rtarget;     /* resolve/blend destination (b_fb, or scanout when fused) */
static int g_rpitch;           /* its stride in px (fb_w packed, or scanout pitch) */
static int scanout_state;      /* 0 untried, 1 active (GPU present), -1 failed */
void glrast_set_scanout(int pitch_px, uint64_t size_bytes)
{
    scanout_pitch_px = pitch_px;
    scanout_bytes = size_bytes;
    scanout_set = 1;
    scanout_state = 0;
}

static int g_batching;  /* inside a nvcompute batch */
static int g_launches;  /* launches since last flush */
static int g_acur;      /* args-ring cursor (slots) */
static uint64_t g_vcur; /* vertex-ring cursor (xverts) */
static uint64_t g_scur; /* state-ring cursor (tristates) */

/* Accumulated-but-not-yet-launched opaque triangles for this batch. */
static int g_otris;        /* count */
static uint64_t g_ovstart; /* vert-ring offset where they begin (xverts) */
static uint64_t g_osstart; /* state-ring offset where they begin (tristates) */
/* Accumulated blend (2D/alpha) triangles — drawn after opaque+resolve. */
static int g_btris;
static uint64_t g_bvstart, g_bsstart;

/* Rasterize the accumulated opaque triangles with the tiled pipeline:
 * clear tile counts -> bin triangles to tiles -> one block per tile shades its
 * pixels against only its tile's triangles. 3 chained launches, concurrent tiles. */
static void flush_opaque(void)
{
    if (g_otris == 0)
        return;
    int ntiles = tiles_x * tiles_y;
    OA.gbuf = b_gbuf.gpu_va;
    OA.w = fb_w;
    OA.h = fb_h;
    OA.ntris = g_otris;
    OA.verts = b_verts.gpu_va + g_ovstart * sizeof(xvert);
    OA.states = b_states.gpu_va + g_osstart * sizeof(tristate);
    OA.tile_count = b_tilecount.gpu_va;
    OA.tile_list = b_tilelist.gpu_va;
    OA.tiles_x = tiles_x;
    OA.tiles_y = tiles_y;
    OA.max_per_tile = MAX_PER_TILE;
    *(opaque_batch *)((draw_args *)b_args.cpu + g_acur) = OA;
    uint64_t argva = b_args.gpu_va + (uint64_t)g_acur * sizeof(draw_args);
    g_acur++;
    g_launches += 2; /* tile_count was zeroed by clear_gbuf at frame start */
    (void)ntiles;
    int bn_bx = 256, bn_gx = (g_otris + bn_bx - 1) / bn_bx;
    nvprog_launch(&k_bin, bn_gx, 1, 1, bn_bx, 1, 1, &argva, sizeof argva);
    nvprog_launch(&k_rastertiled, ntiles, 1, 1, TILE, TILE, 1, &argva, sizeof argva);
    g_otris = 0;
    g_ovstart = g_vcur;
    g_osstart = g_scur;
}

/* Rasterize all accumulated blend triangles with the tiled blend pass (one block
 * per tile, blending its tris in submission order into the framebuffer). Must be
 * called AFTER flush_opaque + resolve (it reads the resolved fb and opaque depth). */
static void flush_blend(void)
{
    if (g_btris == 0)
        return;
    int ntiles = tiles_x * tiles_y;
    OA.gbuf = b_gbuf.gpu_va;
    OA.fb = g_rtarget; /* blend onto the resolve target (b_fb, or scanout when fused) */
    OA.dst_pitch = g_rpitch;
    OA.w = fb_w;
    OA.h = fb_h;
    OA.ntris = g_btris;
    OA.verts = b_verts.gpu_va + g_bvstart * sizeof(xvert);
    OA.states = b_states.gpu_va + g_bsstart * sizeof(tristate);
    OA.tile_count = b_tilecount2.gpu_va; /* blend's own bins (zeroed by clear_gbuf) */
    OA.tile_list = b_tilelist2.gpu_va;
    OA.tiles_x = tiles_x;
    OA.tiles_y = tiles_y;
    OA.max_per_tile = MAX_PER_TILE;
    *(opaque_batch *)((draw_args *)b_args.cpu + g_acur) = OA;
    uint64_t argva = b_args.gpu_va + (uint64_t)g_acur * sizeof(draw_args);
    g_acur++;
    g_launches += 2; /* tile_count2 was zeroed by clear_gbuf at frame start */
    int bn_bx = 256, bn_gx = (g_btris + bn_bx - 1) / bn_bx;
    nvprog_launch(&k_bin, bn_gx, 1, 1, bn_bx, 1, 1, &argva, sizeof argva);
    nvprog_launch(&k_blendtiled, ntiles, 1, 1, TILE, TILE, 1, &argva, sizeof argva);
    g_btris = 0;
    g_bvstart = g_vcur;
    g_bsstart = g_scur;
}

/* End the current batch (one GPU wait), then start a fresh one; reset rings. */
static void batch_flush(void)
{
    if (!g_batching)
        return;
    flush_opaque(); /* don't lose accumulated opaque when the rings reset */
    nvcompute_end(&cc);
    nvcompute_begin(&cc);
    g_launches = 0;
    g_acur = 0;
    g_vcur = 0;
    g_scur = 0;
    g_ovstart = 0;
    g_osstart = 0;
    /* blend is deferred to EndFrame; a mid-frame ring reset must not leave its
     * offsets dangling into reused ring space (one batch/frame in practice). */
    g_btris = 0;
    g_bvstart = 0;
    g_bsstart = 0;
}

/* Flush first if the next draw's verts/states/launches wouldn't fit the rings. */
static void batch_reserve(int extra_verts, int extra_states, int extra_launches)
{
    if (!g_batching)
        return;
    if (g_launches + extra_launches + 3 > FLUSH_AT || g_acur + extra_launches + 3 >= ARGS_RING ||
        g_vcur + (uint64_t)extra_verts > VERT_RING || g_scur + (uint64_t)extra_states > STATE_RING)
        batch_flush();
}

/* Copy the staged args A into the next ring slot; return its GPU VA. */
static uint64_t push_args(void)
{
    draw_args *p = (draw_args *)b_args.cpu + g_acur;
    *p = A;
    uint64_t va = b_args.gpu_va + (uint64_t)g_acur * sizeof(draw_args);
    g_acur++;
    g_launches++;
    return va;
}

/* Full-screen 1D launch, no reserve (caller already reserved). */
static int launch1d_raw(nvprog_t *k)
{
    uint64_t argva = push_args();
    int n = fb_w * fb_h, bx = 256, gx = (n + bx - 1) / bx;
    return nvprog_launch(k, gx, 1, 1, bx, 1, 1, &argva, sizeof argva);
}
/* Standalone 1D launch (clear/resolve outside flush_prim) — reserves a slot. */
static int launch1d(nvprog_t *k)
{
    batch_reserve(0, 0, 1);
    return launch1d_raw(k);
}
/* Per-triangle launch, no reserve (flush_prim reserved verts + 2 launches). */
static int launch_tris(nvprog_t *k, int ntris)
{
    uint64_t argva = push_args();
    return nvprog_launch(k, ntris, 1, 1, 8, 8, 1, &argva, sizeof argva);
}

/* ------------------------------------------------------------------ GL state */
typedef struct
{
    uint32_t name;
    int w, h;
    nvbuf_t buf; /* RGBA 0xAARRGGBB in VRAM */
    int used;
} texobj;
#define MAX_TEX 1024
static texobj textures[MAX_TEX];
static texobj *bound_tex[2]; /* per texture unit (multitexture) */
static int active_tmu;       /* unit selected by qglSelectTextureSGIS */
static uint32_t next_name = 1;

static float mv[32][16];
static float pr[8][16];
static int mv_sp, pr_sp, matmode = GL_MODELVIEW;

static float cur_col[4] = {1, 1, 1, 1};
static float cur_tc[2][2]; /* [tmu][s,t] */

static int tmu_en[2], en_depth = 0, en_blend, en_alpha, depth_write = 1;
static int bsrc = BF_ONE, bdst = BF_ZERO;
static float alpha_ref;
static int texenv_replace; /* else modulate */
static float clearcol[4];
static int vp_x, vp_y, vp_w, vp_h;
static float dr_n = 0, dr_f = 1;

/* immediate mode accumulation */
typedef struct
{
    float x, y, z, u, v, u2, v2, r, g, b, a;
} ivtx;
static ivtx accum[ACCUM_CAP + 8];
static int naccum, prim, in_begin;

/* client arrays */
static const float *va_ptr, *ta_ptr, *ca_ptr;
static int va_stride, ta_stride, ca_stride, va_size, ca_size;
static int ta_on, ca_on, va_on;

/* ------------------------------------------------------------- matrix helpers */
static float *top(void)
{
    return matmode == GL_PROJECTION ? pr[pr_sp] : mv[mv_sp];
}
static void ident(float *m)
{
    memset(m, 0, 64);
    m[0] = m[5] = m[10] = m[15] = 1;
}
static void mul(float *o, const float *a, const float *b)
{ /* column-major o = a*b */
    float t[16];
    for (int c = 0; c < 4; c++)
        for (int r = 0; r < 4; r++)
        {
            float s = 0;
            for (int k = 0; k < 4; k++)
                s += a[k * 4 + r] * b[c * 4 + k];
            t[c * 4 + r] = s;
        }
    memcpy(o, t, 64);
}
static void premul(const float *m)
{
    mul(top(), top(), m);
} /* top = top * m */

/* ------------------------------------------------------------------ textures */
static texobj *find_tex(uint32_t n)
{
    for (int i = 0; i < MAX_TEX; i++)
        if (textures[i].used && textures[i].name == n)
            return &textures[i];
    return 0;
}

/* --------------------------------------------------------------- transform/clip */
typedef struct
{
    float cx, cy, cz, cw, u, v, u2, v2, r, g, b, a;
} cvtx;

static cvtx xform(const ivtx *iv, const float *mvp)
{
    cvtx o;
    float x = iv->x, y = iv->y, z = iv->z;
    o.cx = mvp[0] * x + mvp[4] * y + mvp[8] * z + mvp[12];
    o.cy = mvp[1] * x + mvp[5] * y + mvp[9] * z + mvp[13];
    o.cz = mvp[2] * x + mvp[6] * y + mvp[10] * z + mvp[14];
    o.cw = mvp[3] * x + mvp[7] * y + mvp[11] * z + mvp[15];
    o.u = iv->u;
    o.v = iv->v;
    o.u2 = iv->u2;
    o.v2 = iv->v2;
    o.r = iv->r;
    o.g = iv->g;
    o.b = iv->b;
    o.a = iv->a;
    return o;
}
static cvtx lerp(const cvtx *a, const cvtx *b, float t)
{
    cvtx o;
    o.cx = a->cx + (b->cx - a->cx) * t;
    o.cy = a->cy + (b->cy - a->cy) * t;
    o.cz = a->cz + (b->cz - a->cz) * t;
    o.cw = a->cw + (b->cw - a->cw) * t;
    o.u = a->u + (b->u - a->u) * t;
    o.v = a->v + (b->v - a->v) * t;
    o.u2 = a->u2 + (b->u2 - a->u2) * t;
    o.v2 = a->v2 + (b->v2 - a->v2) * t;
    o.r = a->r + (b->r - a->r) * t;
    o.g = a->g + (b->g - a->g) * t;
    o.b = a->b + (b->b - a->b) * t;
    o.a = a->a + (b->a - a->a) * t;
    return o;
}
#define WMIN 1e-5f
/* Clip a triangle against w>=WMIN (near / behind-eye). Appends resulting screen
 * triangles (xvert*3 each) to `out`, returns triangle count added. */
static int clip_emit(cvtx v0, cvtx v1, cvtx v2, xvert *out, int cap)
{
    cvtx poly[8];
    int n = 0;
    cvtx in[3] = {v0, v1, v2};
    for (int i = 0; i < 3; i++)
    {
        cvtx *cur = &in[i], *nx = &in[(i + 1) % 3];
        /* Clip against the near plane (z >= -w, i.e. z + w >= 0), not just w>0.
         * Clipping only on w leaves geometry between the camera and the near
         * plane, which projects to extreme coords and smears across the screen. */
        float dc = cur->cz + cur->cw, dn = nx->cz + nx->cw;
        int ci = dc >= WMIN, ni = dn >= WMIN;
        if (ci)
            poly[n++] = *cur;
        if (ci != ni)
        {
            float t = (WMIN - dc) / (dn - dc);
            poly[n++] = lerp(cur, nx, t);
        }
    }
    if (n < 3)
        return 0;
    int tris = 0;
    for (int i = 1; i + 1 < n; i++)
    {
        if (tris * 3 + 3 > cap)
            break;
        cvtx tri[3] = {poly[0], poly[i], poly[i + 1]};
        for (int k = 0; k < 3; k++)
        {
            float iw = 1.0f / tri[k].cw;
            float ndcx = tri[k].cx * iw, ndcy = tri[k].cy * iw, ndcz = tri[k].cz * iw;
            xvert *x = &out[tris * 3 + k];
            x->sx = vp_x + (ndcx * 0.5f + 0.5f) * vp_w;
            x->sy = fb_h - (vp_y + (ndcy * 0.5f + 0.5f) * vp_h); /* GL y-up -> top-down fb */
            x->z = dr_n + (ndcz * 0.5f + 0.5f) * (dr_f - dr_n);
            x->invw = iw;
            x->u = tri[k].u;
            x->v = tri[k].v;
            x->u2 = tri[k].u2;
            x->v2 = tri[k].v2;
            x->r = tri[k].r;
            x->g = tri[k].g;
            x->b = tri[k].b;
            x->a = tri[k].a;
        }
        tris++;
    }
    return tris;
}

/* Emit the accumulated primitive as triangles and launch a draw. */
static void flush_prim(void)
{
    if (naccum < 3)
    {
        naccum = 0;
        return;
    }
    float mvp[16];
    mul(mvp, pr[pr_sp], mv[mv_sp]);

    /* Reserve ring space (upper bound: each accum vertex yields <=2 output tris
     * after near-clip -> naccum*6 verts, naccum*2 states) + up to 2 launches
     * (resolve+blend). No flush happens until the next flush_prim. */
    batch_reserve(naccum * 6, naccum * 2, 2);
    int cap = VERT_RING - (int)g_vcur;
    xvert *xv = (xvert *)b_verts.cpu + g_vcur;
    int ntris = 0;
    /* index triples for the primitive type */
    int i = 0;
#define EMIT(a, b, c)                                                                              \
    do                                                                                             \
    {                                                                                              \
        if (ntris * 3 + 6 <= cap)                                                                  \
            ntris += clip_emit(xform(&accum[a], mvp), xform(&accum[b], mvp),                       \
                               xform(&accum[c], mvp), xv + ntris * 3, cap - ntris * 3);            \
    } while (0)
    switch (prim)
    {
    case GL_TRIANGLES:
        for (i = 0; i + 2 < naccum; i += 3)
            EMIT(i, i + 1, i + 2);
        break;
    case GL_TRIANGLE_STRIP:
        for (i = 0; i + 2 < naccum; i++)
            if (i & 1)
                EMIT(i + 1, i, i + 2);
            else
                EMIT(i, i + 1, i + 2);
        break;
    case GL_TRIANGLE_FAN:
    case GL_POLYGON:
        for (i = 1; i + 1 < naccum; i++)
            EMIT(0, i, i + 1);
        break;
    case GL_QUADS:
        for (i = 0; i + 3 < naccum; i += 4)
        {
            EMIT(i, i + 1, i + 2);
            EMIT(i, i + 2, i + 3);
        }
        break;
    default:
        for (i = 0; i + 2 < naccum; i += 3)
            EMIT(i, i + 1, i + 2);
        break;
    }
    naccum = 0;
    if (ntris == 0)
        return;

    static int dbg = -1, dbgpersp, dbgtot;
    if (dbg < 0)
        dbg = getenv("GLRAST_DEBUG") ? 1 : 0;
    if (dbg)
    {
        xvert *q = xv;
        dbgtot++;
        int persp = (q[0].invw < 0.99f || q[0].invw > 1.01f); /* perspective = 3D world */
        if (persp && dbgpersp < 10)
        {
            fprintf(stderr,
                    "[glrast] 3D draw#%d prim=%d ntris=%d blend=%d tex=%d v0(sx=%.1f sy=%.1f "
                    "z=%.3f iw=%.4f) v1(%.1f,%.1f) v2(%.1f,%.1f)\n",
                    dbgtot, prim, ntris, en_blend, (tmu_en[0] && bound_tex[0]), q[0].sx, q[0].sy,
                    q[0].z, q[0].invw, q[1].sx, q[1].sy, q[2].sx, q[2].sy);
            dbgpersp++;
        }
        if (dbgtot % 2000 == 0)
            fprintf(stderr, "[glrast] total draws=%d perspective=%d\n", dbgtot, dbgpersp);
    }

    /* Build draw_args from current state. */
    A.gbuf = b_gbuf.gpu_va;
    A.fb = b_fb.gpu_va;
    A.w = fb_w;
    A.h = fb_h;
    A.verts = b_verts.gpu_va + g_vcur * sizeof(xvert);
    A.ntris = ntris;
    texobj *bt0 = (tmu_en[0] && bound_tex[0]) ? bound_tex[0] : 0; /* base */
    texobj *bt1 = (tmu_en[1] && bound_tex[1]) ? bound_tex[1] : 0; /* lightmap */
    A.tex = bt0 ? bt0->buf.gpu_va : 0;
    A.tex_w = bt0 ? bt0->w : 0;
    A.tex_h = bt0 ? bt0->h : 0;
    A.flags = 0;
    if (bt0)
        A.flags |= RF_TEXTURE | RF_BILINEAR;
    if (bt1)
        A.flags |= RF_TEX2;
    if (texenv_replace)
        A.flags |= RF_REPLACE;
    if (en_alpha)
        A.flags |= RF_ALPHATEST;
    A.alpha_ref = alpha_ref;

    /* Build the per-triangle state and ACCUMULATE into the opaque or blend ring
     * (no per-draw launch). Opaque is rasterized by the tiled pass; blend by the
     * tiled blend pass after resolve. Both collapse to a few launches per frame. */
    /* A draw is an OVERLAY (composited on top after resolve, in submission order)
     * whenever it blends OR has depth-test disabled. 2D HUD/console are drawn with
     * depth disabled (ortho z=0.5); routing them through the depth-tested opaque
     * gbuf would let near 3D geometry (the viewmodel) occlude them. Overlays that
     * don't blend use replace (ONE,ZERO); only depth-tested blends read the gbuf. */
    int overlay = en_blend || !en_depth;
    tristate s;
    s.tex = A.tex;
    s.tex_w = A.tex_w;
    s.tex_h = A.tex_h;
    s.tex2 = bt1 ? bt1->buf.gpu_va : 0;
    s.tex2_w = bt1 ? bt1->w : 0;
    s.tex2_h = bt1 ? bt1->h : 0;
    s.flags = A.flags;
    s.alpha_ref = A.alpha_ref;
    s.blend_src = en_blend ? bsrc : BF_ONE; /* non-blend overlay = replace */
    s.blend_dst = en_blend ? bdst : BF_ZERO;
    s.pad = 0;
    if (overlay && en_depth)
        s.flags |= RF_DEPTHTEST; /* depth-tested transparency (water/glass) */
    tristate *st = (tristate *)b_states.cpu + g_scur;
    for (int t = 0; t < ntris; t++)
        st[t] = s;
    if (overlay)
    {
        if (g_btris == 0)
        {
            g_bvstart = g_vcur;
            g_bsstart = g_scur;
        }
        g_btris += ntris;
    }
    else
    {
        if (g_otris == 0)
        {
            g_ovstart = g_vcur;
            g_osstart = g_scur;
        }
        g_otris += ntris;
    }
    g_vcur += (uint64_t)ntris * 3;
    g_scur += (uint64_t)ntris;
}

/* ===================================================================== qgl API
 * These are the functions ref_gl actually calls; QGL_Init binds the pointers. */

static void GL_MatrixMode(GLenum m)
{
    matmode = m;
}
static void GL_LoadIdentity(void)
{
    ident(top());
}
static void GL_LoadMatrixf(const GLfloat *m)
{
    memcpy(top(), m, 64);
}
static void GL_MultMatrixf(const GLfloat *m)
{
    premul(m);
}
static void GL_PushMatrix(void)
{
    if (matmode == GL_PROJECTION)
    {
        memcpy(pr[pr_sp + 1], pr[pr_sp], 64);
        pr_sp++;
    }
    else
    {
        memcpy(mv[mv_sp + 1], mv[mv_sp], 64);
        mv_sp++;
    }
}
static void GL_PopMatrix(void)
{
    if (matmode == GL_PROJECTION)
    {
        if (pr_sp)
            pr_sp--;
    }
    else if (mv_sp)
        mv_sp--;
}
static void GL_Translatef(GLfloat x, GLfloat y, GLfloat z)
{
    float m[16];
    ident(m);
    m[12] = x;
    m[13] = y;
    m[14] = z;
    premul(m);
}
static void GL_Scalef(GLfloat x, GLfloat y, GLfloat z)
{
    float m[16];
    ident(m);
    m[0] = x;
    m[5] = y;
    m[10] = z;
    premul(m);
}
static void GL_Rotatef(GLfloat ang, GLfloat x, GLfloat y, GLfloat z)
{
    float r = ang * 3.14159265358979f / 180.0f, c = cosf(r), s = sinf(r);
    float len = sqrtf(x * x + y * y + z * z);
    if (len < 1e-8f)
        return;
    x /= len;
    y /= len;
    z /= len;
    float m[16];
    ident(m);
    m[0] = x * x * (1 - c) + c;
    m[1] = y * x * (1 - c) + z * s;
    m[2] = x * z * (1 - c) - y * s;
    m[4] = x * y * (1 - c) - z * s;
    m[5] = y * y * (1 - c) + c;
    m[6] = y * z * (1 - c) + x * s;
    m[8] = x * z * (1 - c) + y * s;
    m[9] = y * z * (1 - c) - x * s;
    m[10] = z * z * (1 - c) + c;
    premul(m);
}
static void GL_Frustum(GLdouble l, GLdouble r, GLdouble b, GLdouble t, GLdouble n, GLdouble f)
{
    float m[16];
    memset(m, 0, 64);
    m[0] = (float)(2 * n / (r - l));
    m[5] = (float)(2 * n / (t - b));
    m[8] = (float)((r + l) / (r - l));
    m[9] = (float)((t + b) / (t - b));
    m[10] = (float)(-(f + n) / (f - n));
    m[11] = -1;
    m[14] = (float)(-2 * f * n / (f - n));
    premul(m);
}
static void GL_Ortho(GLdouble l, GLdouble r, GLdouble b, GLdouble t, GLdouble n, GLdouble f)
{
    float m[16];
    ident(m);
    m[0] = (float)(2 / (r - l));
    m[5] = (float)(2 / (t - b));
    m[10] = (float)(-2 / (f - n));
    m[12] = (float)(-(r + l) / (r - l));
    m[13] = (float)(-(t + b) / (t - b));
    m[14] = (float)(-(f + n) / (f - n));
    premul(m);
}
static void GL_Viewport(GLint x, GLint y, GLsizei w, GLsizei h)
{
    vp_x = x;
    vp_y = y;
    vp_w = w;
    vp_h = h;
}
static void GL_DepthRange(GLclampd n, GLclampd f)
{
    dr_n = (float)n;
    dr_f = (float)f;
}

static void GL_Color4f(GLfloat r, GLfloat g, GLfloat b, GLfloat a)
{
    cur_col[0] = r;
    cur_col[1] = g;
    cur_col[2] = b;
    cur_col[3] = a;
}
static void GL_Color3f(GLfloat r, GLfloat g, GLfloat b)
{
    GL_Color4f(r, g, b, 1);
}
static void GL_Color4fv(const GLfloat *v)
{
    GL_Color4f(v[0], v[1], v[2], v[3]);
}
static void GL_Color3fv(const GLfloat *v)
{
    GL_Color4f(v[0], v[1], v[2], 1);
}
static void GL_Color4ubv(const GLubyte *v)
{
    GL_Color4f(v[0] / 255.f, v[1] / 255.f, v[2] / 255.f, v[3] / 255.f);
}
static void GL_TexCoord2f(GLfloat s, GLfloat t)
{
    cur_tc[0][0] = s;
    cur_tc[0][1] = t;
}
static void GL_TexCoord2fv(const GLfloat *v)
{
    GL_TexCoord2f(v[0], v[1]);
}
/* Multitexture: set texcoord for a specific unit. */
static void GL_MTexCoord2fSGIS(GLenum target, GLfloat s, GLfloat t)
{
    int tmu = (target == GL_TEXTURE1_SGIS) ? 1 : 0;
    cur_tc[tmu][0] = s;
    cur_tc[tmu][1] = t;
}
static void GL_SelectTextureSGIS(GLenum target)
{
    active_tmu = (target == GL_TEXTURE1_SGIS) ? 1 : 0;
}

static void push_vertex(float x, float y, float z)
{
    if (naccum >= ACCUM_CAP)
        return;
    ivtx *p = &accum[naccum++];
    p->x = x;
    p->y = y;
    p->z = z;
    p->u = cur_tc[0][0];
    p->v = cur_tc[0][1];
    p->u2 = cur_tc[1][0];
    p->v2 = cur_tc[1][1];
    p->r = cur_col[0];
    p->g = cur_col[1];
    p->b = cur_col[2];
    p->a = cur_col[3];
}
static void GL_Vertex3f(GLfloat x, GLfloat y, GLfloat z)
{
    push_vertex(x, y, z);
}
static void GL_Vertex2f(GLfloat x, GLfloat y)
{
    push_vertex(x, y, 0);
}
static void GL_Vertex3fv(const GLfloat *v)
{
    push_vertex(v[0], v[1], v[2]);
}
static void GL_Vertex2fv(const GLfloat *v)
{
    push_vertex(v[0], v[1], 0);
}

static void GL_Begin(GLenum mode)
{
    prim = mode;
    naccum = 0;
    in_begin = 1;
}
static void GL_End(void)
{
    in_begin = 0;
    flush_prim();
}

/* vertex arrays */
static void GL_EnableClientState(GLenum c)
{
    if (c == GL_VERTEX_ARRAY)
        va_on = 1;
    else if (c == GL_TEXTURE_COORD_ARRAY)
        ta_on = 1;
    else if (c == GL_COLOR_ARRAY)
        ca_on = 1;
}
static void GL_DisableClientState(GLenum c)
{
    if (c == GL_VERTEX_ARRAY)
        va_on = 0;
    else if (c == GL_TEXTURE_COORD_ARRAY)
        ta_on = 0;
    else if (c == GL_COLOR_ARRAY)
        ca_on = 0;
}
static void GL_VertexPointer(GLint sz, GLenum t, GLsizei st, const GLvoid *p)
{
    (void)t;
    va_size = sz;
    va_stride = st ? st : sz * 4;
    va_ptr = p;
}
static void GL_TexCoordPointer(GLint sz, GLenum t, GLsizei st, const GLvoid *p)
{
    (void)sz;
    (void)t;
    ta_stride = st ? st : 2 * 4;
    ta_ptr = p;
}
static void GL_ColorPointer(GLint sz, GLenum t, GLsizei st, const GLvoid *p)
{
    (void)t;
    ca_size = sz;
    ca_stride = st ? st : sz * 4;
    ca_ptr = p;
}
static void fetch_array(int idx)
{
    if (ta_on && ta_ptr)
    {
        const float *t = (const float *)((const char *)ta_ptr + (size_t)idx * ta_stride);
        cur_tc[0][0] = t[0];
        cur_tc[0][1] = t[1];
    }
    if (ca_on && ca_ptr)
    {
        const float *c = (const float *)((const char *)ca_ptr + (size_t)idx * ca_stride);
        cur_col[0] = c[0];
        cur_col[1] = c[1];
        cur_col[2] = c[2];
        cur_col[3] = ca_size > 3 ? c[3] : 1;
    }
    if (va_on && va_ptr)
    {
        const float *v = (const float *)((const char *)va_ptr + (size_t)idx * va_stride);
        push_vertex(v[0], v[1], va_size > 2 ? v[2] : 0);
    }
}
static void GL_ArrayElement(GLint i)
{
    fetch_array(i);
}
static void GL_DrawArrays(GLenum mode, GLint first, GLsizei count)
{
    prim = mode;
    naccum = 0;
    for (int i = 0; i < count; i++)
        fetch_array(first + i);
    flush_prim();
}

/* state */
static void GL_Enable(GLenum c)
{
    if (c == GL_TEXTURE_2D)
        tmu_en[active_tmu] = 1;
    else if (c == GL_DEPTH_TEST)
        en_depth = 1;
    else if (c == GL_BLEND)
        en_blend = 1;
    else if (c == GL_ALPHA_TEST)
        en_alpha = 1;
}
static void GL_Disable(GLenum c)
{
    if (c == GL_TEXTURE_2D)
        tmu_en[active_tmu] = 0;
    else if (c == GL_DEPTH_TEST)
        en_depth = 0;
    else if (c == GL_BLEND)
        en_blend = 0;
    else if (c == GL_ALPHA_TEST)
        en_alpha = 0;
}
static int map_bf(GLenum f)
{
    switch (f)
    {
    case GL_ZERO:
        return BF_ZERO;
    case GL_ONE:
        return BF_ONE;
    case GL_SRC_ALPHA:
        return BF_SRC_ALPHA;
    case GL_ONE_MINUS_SRC_ALPHA:
        return BF_ONE_MINUS_SRC_ALPHA;
    case GL_DST_COLOR:
        return BF_DST_COLOR;
    case GL_SRC_COLOR:
        return BF_SRC_COLOR;
    case GL_ONE_MINUS_SRC_COLOR:
        return BF_ONE_MINUS_SRC_COLOR;
    case GL_DST_ALPHA:
        return BF_DST_ALPHA;
    }
    return BF_ONE;
}
static void GL_BlendFunc(GLenum s, GLenum d)
{
    bsrc = map_bf(s);
    bdst = map_bf(d);
}
static void GL_AlphaFunc(GLenum f, GLclampf r)
{
    (void)f;
    alpha_ref = r;
}
static void GL_DepthFunc(GLenum f)
{
    (void)f;
}
static void GL_DepthMask(GLboolean m)
{
    depth_write = m;
}
static void GL_ShadeModel(GLenum m)
{
    (void)m;
}
static void GL_CullFace(GLenum m)
{
    (void)m;
}
static void GL_PolygonMode(GLenum a, GLenum b)
{
    (void)a;
    (void)b;
}
static void GL_Scissor(GLint a, GLint b, GLsizei c, GLsizei d)
{
    (void)a;
    (void)b;
    (void)c;
    (void)d;
}
static void GL_TexEnvf(GLenum t, GLenum p, GLfloat v)
{
    (void)t;
    if (p == GL_TEXTURE_ENV_MODE)
        texenv_replace = ((int)v == GL_REPLACE);
}
static void GL_TexEnvi(GLenum t, GLenum p, GLint v)
{
    GL_TexEnvf(t, p, (GLfloat)v);
}

static void GL_ClearColor(GLclampf r, GLclampf g, GLclampf b, GLclampf a)
{
    clearcol[0] = r;
    clearcol[1] = g;
    clearcol[2] = b;
    clearcol[3] = a;
}
static uint32_t pack_col(const float *c)
{
    unsigned R = (unsigned)(c[0] * 255 + 0.5f), G = (unsigned)(c[1] * 255 + 0.5f),
             B = (unsigned)(c[2] * 255 + 0.5f), Aa = (unsigned)(c[3] * 255 + 0.5f);
    if (R > 255)
        R = 255;
    if (G > 255)
        G = 255;
    if (B > 255)
        B = 255;
    if (Aa > 255)
        Aa = 255;
    return (Aa << 24) | (R << 16) | (G << 8) | B;
}
static void GL_Clear(GLbitfield mask)
{
    (void)mask;
    A.gbuf = b_gbuf.gpu_va;
    A.fb = b_fb.gpu_va;
    A.w = fb_w;
    A.h = fb_h;
    A.dst_pitch = fb_w;      /* default: packed b_fb (EndFrame overrides for scanout) */
    g_rtarget = b_fb.gpu_va; /* resolve/blend target; mid-frame ReadPixels uses this default */
    g_rpitch = fb_w;
    A.clear_color = pack_col(clearcol);
    /* clear_gbuf also zeros both tile-count arrays -> no per-pass clear_tiles. */
    A.tile_count = b_tilecount.gpu_va;
    A.tile_count2 = b_tilecount2.gpu_va;
    A.ntiles = tiles_x * tiles_y;
    launch1d(&k_clear);
    frame_resolved = 0;
}

/* textures */
static void GL_GenTextures(GLsizei n, GLuint *out)
{
    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < MAX_TEX; j++)
            if (!textures[j].used)
            {
                textures[j].used = 1;
                textures[j].name = next_name++;
                textures[j].w = textures[j].h = 0;
                textures[j].buf.gpu_va = 0;
                out[i] = textures[j].name;
                break;
            }
    }
}
static void GL_BindTexture(GLenum t, GLuint name)
{
    (void)t;
    texobj **slot = &bound_tex[active_tmu]; /* bind to the active texture unit */
    if (!name)
    {
        *slot = 0;
        return;
    }
    *slot = find_tex(name);
    if (!*slot) /* GL creates the object on first bind; Q2 uses raw texnums */
    {
        for (int j = 0; j < MAX_TEX; j++)
            if (!textures[j].used)
            {
                textures[j].used = 1;
                textures[j].name = name;
                textures[j].w = textures[j].h = 0;
                textures[j].buf.gpu_va = 0;
                *slot = &textures[j];
                if (name >= next_name)
                    next_name = name + 1;
                break;
            }
    }
}
static void GL_DeleteTextures(GLsizei n, const GLuint *names)
{
    for (int i = 0; i < n; i++)
    {
        texobj *o = find_tex(names[i]);
        if (o)
        {
            if (o->buf.gpu_va)
                nvmem_free(&rm, &o->buf);
            o->used = 0;
            if (bound_tex[0] == o)
                bound_tex[0] = 0;
            if (bound_tex[1] == o)
                bound_tex[1] = 0;
        }
    }
}
/* Convert an incoming texture (GL_RGBA/GL_RGB bytes or other) to 0xAARRGGBB. */
static void upload_tex(texobj *o, int w, int h, GLenum format, GLenum type, const void *pix)
{
    if (o->buf.gpu_va && (o->w != w || o->h != h))
        nvmem_free(&rm, &o->buf);
    if (!o->buf.gpu_va || o->w != w || o->h != h)
    {
        /* Allocate WITHOUT a persistent CPU mapping (cpu_access=0): a per-texture
         * mapping would leak one RM fd each (GPUOS_MAXFD), exhausting after a few
         * hundred textures. We map only transiently for the upload below. */
        int rc = nvmem_alloc(&rm, (uint64_t)w * h * 4, 0 /* no persistent CPU map */, &o->buf);
        if (rc != 0 || !o->buf.gpu_va)
        {
            fprintf(stderr, "[glrast] TEX ALLOC FAIL rc=%d w=%d h=%d va=0x%llx st=0x%x\n", rc, w, h,
                    (unsigned long long)o->buf.gpu_va, rm.last_status);
            o->w = o->h = 0;
            return;
        }
        o->w = w;
        o->h = h;
    }
    int mapped_here = 0;
    if (!o->buf.cpu)
    {
        if (nvmem_map_cpu(&rm, &o->buf) != 0)
        {
            fprintf(stderr, "[glrast] TEX MAP FAIL w=%d h=%d st=0x%x\n", w, h, rm.last_status);
            return;
        }
        mapped_here = 1;
    }
    uint32_t *dst = (uint32_t *)o->buf.cpu;
    const uint8_t *s = (const uint8_t *)pix;
    int comps = (format == GL_RGB || format == GL_BGR) ? 3 : 4;
    (void)type;
    if (!pix)
        memset(dst, 0xff, (size_t)w * h * 4);
    else
        for (int i = 0; i < w * h; i++)
        {
            uint8_t r = s[i * comps + 0], g = s[i * comps + 1], b = s[i * comps + 2];
            uint8_t a = comps > 3 ? s[i * comps + 3] : 255;
            dst[i] = ((uint32_t)a << 24) | ((uint32_t)r << 16) | ((uint32_t)g << 8) | b;
        }
    if (mapped_here)
        nvmem_drop_cpu(&o->buf); /* free the RM fd; GPU keeps the VRAM via gpu_va */
}
static void GL_TexImage2D(GLenum tgt, GLint lvl, GLint ifmt, GLsizei w, GLsizei h, GLint border,
                          GLenum fmt, GLenum type, const GLvoid *pix)
{
    (void)tgt;
    (void)ifmt;
    (void)border;
    if (lvl != 0 || !bound_tex[active_tmu])
        return; /* ignore mip levels > 0 for now */
    upload_tex(bound_tex[active_tmu], w, h, fmt, type, pix);
}
static void GL_TexSubImage2D(GLenum tgt, GLint lvl, GLint xo, GLint yo, GLsizei w, GLsizei h,
                             GLenum fmt, GLenum type, const GLvoid *pix)
{
    (void)tgt;
    (void)type;
    texobj *bt = bound_tex[active_tmu];
    if (lvl != 0 || !bt || !bt->buf.gpu_va || !pix)
        return;
    /* Textures hold no persistent CPU map (fd budget); re-map on demand. Kept
     * mapped afterwards: sub-updated textures (lightmaps) are few and updated
     * often, so keeping them avoids per-update map/unmap churn. */
    if (!bt->buf.cpu && nvmem_map_cpu(&rm, &bt->buf) != 0)
        return;
    uint32_t *dst = (uint32_t *)bt->buf.cpu;
    const uint8_t *s = (const uint8_t *)pix;
    int comps = (fmt == GL_RGB || fmt == GL_BGR) ? 3 : 4;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
        {
            int si = (y * w + x) * comps;
            uint8_t r = s[si], g = s[si + 1], b = s[si + 2], a = comps > 3 ? s[si + 3] : 255;
            dst[(yo + y) * bt->w + (xo + x)] =
                ((uint32_t)a << 24) | ((uint32_t)r << 16) | ((uint32_t)g << 8) | b;
        }
}
static void GL_TexParameterf(GLenum a, GLenum b, GLfloat c)
{
    (void)a;
    (void)b;
    (void)c;
}
static void GL_TexParameteri(GLenum a, GLenum b, GLint c)
{
    (void)a;
    (void)b;
    (void)c;
}

/* queries */
static const GLubyte *GL_GetString(GLenum n)
{
    switch (n)
    {
    case GL_VENDOR:
        return (const GLubyte *)"GPUOS";
    case GL_RENDERER:
        return (const GLubyte *)"GPUOS Compute Rasterizer";
    case GL_VERSION:
        return (const GLubyte *)"1.1";
    case GL_EXTENSIONS:
        return (const GLubyte *)"GL_SGIS_multitexture "; /* single-pass lightmaps */
    }
    return (const GLubyte *)"";
}
static GLenum GL_GetError(void)
{
    return GL_NO_ERROR;
}
static void GL_GetFloatv(GLenum n, GLfloat *v)
{
    if (n == GL_MODELVIEW_MATRIX)
        memcpy(v, mv[mv_sp], 64);
    else if (n == GL_PROJECTION_MATRIX)
        memcpy(v, pr[pr_sp], 64);
    else
        v[0] = 0;
}
static void GL_GetIntegerv(GLenum n, GLint *v)
{
    (void)n;
    v[0] = 0;
}
static void GL_Finish(void)
{
    flush_prim();
}
static void GL_Flush(void)
{
}
static void GL_DrawBuffer(GLenum b)
{
    (void)b;
}
static void GL_ClearDepth(GLclampd d)
{
    (void)d;
}
static void GL_ClearStencil(GLint s)
{
    (void)s;
}
static void GL_PixelStorei(GLenum a, GLint b)
{
    (void)a;
    (void)b;
}
static void GL_Hint(GLenum a, GLenum b)
{
    (void)a;
    (void)b;
}
static void GL_ColorMask(GLboolean a, GLboolean b, GLboolean c, GLboolean d)
{
    (void)a;
    (void)b;
    (void)c;
    (void)d;
}
static void GL_PointSize(GLfloat s)
{
    (void)s;
}
static void GL_Finish2(void)
{
}
static void GL_ReadPixels(GLint x, GLint y, GLsizei w, GLsizei h, GLenum fmt, GLenum type,
                          GLvoid *p)
{
    (void)x;
    (void)y;
    (void)fmt;
    (void)type;
    /* return the resolved framebuffer region as RGB(A) bytes */
    flush_opaque();
    if (!frame_resolved)
    {
        launch1d(&k_resolve);
        frame_resolved = 1;
    }
    flush_blend();
    batch_flush(); /* make the resolve actually execute before the CPU reads fb */
    const uint32_t *fb = (const uint32_t *)b_fb.cpu;
    uint8_t *out = (uint8_t *)p;
    for (int row = 0; row < h; row++)
        for (int col = 0; col < w; col++)
        {
            uint32_t c = fb[(fb_h - 1 - (y + row)) * fb_w + (x + col)]; /* GL bottom-up */
            *out++ = (c >> 16) & 0xff;
            *out++ = (c >> 8) & 0xff;
            *out++ = c & 0xff;
        }
}

/* ------------------------------------------------------------- present + GLimp */
static glrast_present_fn present_cb;
void glrast_set_present(glrast_present_fn fn)
{
    present_cb = fn;
}
const uint32_t *glrast_framebuffer(int *w, int *h)
{
    if (w)
        *w = fb_w;
    if (h)
        *h = fb_h;
    return (const uint32_t *)b_fb.cpu;
}

/* GLimp interface ref_gl expects (see port_gl_sdl.c). */
int GLimp_Init(void *a, void *b)
{
    (void)a;
    (void)b;
    return glrast_gpu_init() == 0; /* bring up GPU + kernels on first GL init */
}
void GLimp_Shutdown(void)
{
}
void GLimp_AppActivate(int a)
{
    (void)a;
}
void GLimp_EnableLogging(int a)
{
    (void)a;
}
void GLimp_LogNewFrame(void)
{
}
void GLimp_BeginFrame(float sep)
{
    (void)sep;
    /* Start one batched GPU submission for the whole frame (one wait at EndFrame
     * instead of one per draw). Reset the per-frame rings. */
    if (gpu_ready && !g_batching)
    {
        nvcompute_begin(&cc);
        g_batching = 1;
        g_launches = 0;
        g_acur = 0;
        g_vcur = 0;
        g_scur = 0;
        g_otris = 0;
        g_ovstart = 0;
        g_osstart = 0;
        g_btris = 0;
        g_bvstart = 0;
        g_bsstart = 0;
    }
}
void GLimp_EndFrame(void)
{
    flush_opaque(); /* draw any opaque not yet flushed (frame had no blend) */

    /* Pick the resolve/blend destination. When GPU-direct scanout is available and the
     * render fits it, resolve + blend write STRAIGHT to the display -> one fewer full-
     * screen pass and no b_fb traffic, and present_blit is unnecessary (the fusion).
     * Otherwise resolve to the packed b_fb and present from there (sysmem / CPU), or,
     * in the pure-render benchmark, present nothing. */
    int gpu_present = 0, sysmem_present = 0;
    g_rtarget = b_fb.gpu_va;
    g_rpitch = fb_w;
    if (!glrast_no_present && scanout_set && scanout_state >= 0 && scanout_pitch_px > 0 &&
        gpu_ready)
    {
        uint64_t sh = scanout_bytes / ((uint64_t)scanout_pitch_px * 4);
        if ((uint64_t)fb_w > (uint64_t)scanout_pitch_px || (uint64_t)fb_h > sh)
        {
            static int warned;
            if (!warned)
            {
                warned = 1;
                fprintf(stderr, "[glrast] render %dx%d > scanout %dx%llu -> sysmem present\n", fb_w,
                        fb_h, scanout_pitch_px, (unsigned long long)sh);
            }
            scanout_state = -1;
        }
        else
        {
            if (scanout_state == 0)
            {
                if (nvmem_alloc_console(&rm, scanout_bytes, &b_scanout) == 0)
                {
                    scanout_state = 1;
                    fprintf(stderr,
                            "[glrast] GPU->scanout present ON (console va=0x%llx pitch=%d)\n",
                            (unsigned long long)b_scanout.gpu_va, scanout_pitch_px);
                }
                else
                {
                    scanout_state = -1;
                    fprintf(stderr, "[glrast] console map failed st=0x%x -> sysmem/CPU present\n",
                            rm.last_status);
                }
            }
            if (scanout_state == 1)
            {
                g_rtarget = b_scanout.gpu_va; /* resolve + blend go straight to the display */
                g_rpitch = scanout_pitch_px;
                gpu_present = 1;
            }
        }
    }

    /* Resolve the g-buffer to the target. When there are 2D/blend tris, the blend pass
     * folds the resolve in (it reads the g-buffer as its dst and writes the target), so
     * skip the standalone resolve; otherwise run it. */
    if (g_btris > 0)
    {
        frame_resolved = 1; /* blend will resolve-from-gbuf into the target */
    }
    else if (!frame_resolved)
    {
        A.gbuf = b_gbuf.gpu_va;
        A.fb = g_rtarget;
        A.w = fb_w;
        A.h = fb_h;
        A.dst_pitch = g_rpitch;
        launch1d(&k_resolve);
        frame_resolved = 1;
    }
    flush_blend(); /* folds resolve: reads g-buffer, composites 2D, writes the target */

    /* Not fused to scanout: present b_fb via coherent sysmem (CPU reads it cached). */
    if (!gpu_present && !glrast_no_present && b_present.gpu_va && b_present.cpu && gpu_ready)
    {
        A.src_fb = b_fb.gpu_va;
        A.fb = b_present.gpu_va;
        A.w = fb_w;
        A.h = fb_h;
        A.dst_pitch = fb_w; /* packed */
        launch1d(&k_present);
        sysmem_present = 1;
    }
    /* Submit the frame. g_pipeline=1 pipelines it (wait on the PREVIOUS frame, submit
     * THIS one without waiting, switch ring sets so the next frame's CPU build overlaps
     * this frame's GPU exec). That path has a heavy-load geometry glitch still under
     * investigation, so the default is the serial submit (wait for this frame). */
    static int g_pipeline = 1;
    struct timespec tg0, tg1;
    clock_gettime(CLOCK_MONOTONIC, &tg0);
    if (g_batching && g_pipeline)
    {
        nvcompute_sync(&cc); /* wait on the previous frame's GPU work */
        clock_gettime(CLOCK_MONOTONIC, &tg1);
        nvcompute_flush_async(&cc); /* submit this frame (no wait), switch command buffer */
        g_buf ^= 1;                 /* switch geometry rings in lockstep */
        b_verts = b_verts_b[g_buf];
        b_args = b_args_b[g_buf];
        b_states = b_states_b[g_buf];
        g_batching = 0;
    }
    else if (g_batching)
    {
        nvcompute_end(&cc); /* serial: submit + wait for this frame (known-good) */
        clock_gettime(CLOCK_MONOTONIC, &tg1);
        g_batching = 0;
    }
    else
        clock_gettime(CLOCK_MONOTONIC, &tg1);
    {
        uint64_t dns = (uint64_t)(tg1.tv_sec - tg0.tv_sec) * 1000000000ull +
                       (uint64_t)(tg1.tv_nsec - tg0.tv_nsec);
        g_gpu_busy_ns += dns;
        g_gpu_busy_frames++;
        if (dns < g_gpu_busy_min_ns)
            g_gpu_busy_min_ns = dns;
    }

    static int prof = -1;
    if (prof < 0)
        prof = getenv("GLRAST_PROF") ? 1 : 0;
    if (prof)
    {
        static double gpu_us;
        static int fn;
        double us = (tg1.tv_sec - tg0.tv_sec) * 1e6 + (tg1.tv_nsec - tg0.tv_nsec) / 1e3;
        (void)gpu_us;
        static int maxl;
        static double maxl_us, min_us = 1e30, sum_us;
        static int nsum;
        if (g_acur > maxl)
        {
            maxl = g_acur;
            maxl_us = us;
        }
        if (fn > 60)
        {
            if (us < min_us)
                min_us = us; /* floor: lightest frame (per-frame sync overhead) */
            sum_us += us;
            nsum++;
        }
        if ((++fn % 400) == 0)
        {
            double avg = nsum ? sum_us / nsum : us;
            fprintf(stderr,
                    "[glrast] avg GPU=%.0fus (%.0f fps) | heaviest %.0fus | floor %.0fus | n=%d\n",
                    avg, 1e6 / (avg > 1 ? avg : 1), maxl_us, min_us, nsum);
        }
    }
    /* gpu_present wrote the scanout on the GPU -> no CPU present at all. */
    if (present_cb && !gpu_present && !glrast_no_present)
        present_cb((const uint32_t *)(sysmem_present ? b_present.cpu : b_fb.cpu), fb_w, fb_h);
}
static int force_w, force_h; /* glrast_force_size: pin render res (native FB) */
void glrast_force_size(int w, int h)
{
    force_w = w;
    force_h = h;
}

/* Avg GPU flush+wait time per frame since the last reset (us). Vs total frame time,
 * this tells whether the GPU is the limit or is being starved by CPU-side submit. */
void glrast_gpu_busy_reset(void)
{
    g_gpu_busy_ns = 0;
    g_gpu_busy_frames = 0;
    g_gpu_busy_min_ns = ~0ull;
}
unsigned glrast_gpu_busy_us(void)
{
    return g_gpu_busy_frames ? (unsigned)(g_gpu_busy_ns / 1000 / g_gpu_busy_frames) : 0;
}
unsigned glrast_gpu_busy_min_us(void)
{
    return g_gpu_busy_min_ns == ~0ull ? 0 : (unsigned)(g_gpu_busy_min_ns / 1000);
}

/* Current GPC + DRAM clocks (MHz) via the compute context's PMUMON sampler. Lets the
 * benchmark report the clock the GPU actually holds under sustained render load. */
int glrast_read_clock(unsigned *gpc_mhz, unsigned *dram_mhz)
{
    uint32_t g = 0, d = 0;
    int r = nvcompute_read_clock(&cc, &g, &d);
    *gpc_mhz = g;
    *dram_mhz = d;
    return r;
}
int GLimp_SetMode(int *pw, int *ph, int mode, int fullscreen)
{
    (void)fullscreen;
    /* Standard Quake 2 vid mode table (ref_gl has no ri.Vid_GetModeInfo here, so
     * resolve gl_mode -> resolution locally). Mode <0 or out of range keeps the
     * resolution the engine passed in. */
    static const int modes[][2] = {{320, 240},   {400, 300},   {512, 384},  {640, 480},
                                   {800, 600},   {960, 720},   {1024, 768}, {1152, 864},
                                   {1280, 1024}, {1600, 1200}, {2048, 1536}};
    int w = *pw, h = *ph;
    if (force_w > 0 && force_h > 0) /* GPUOS: render at the native FB size */
    {
        w = force_w;
        h = force_h;
    }
    else if (mode >= 0 && mode < (int)(sizeof(modes) / sizeof(modes[0])))
    {
        w = modes[mode][0];
        h = modes[mode][1];
    }
    if (w <= 0)
        w = 640;
    if (h <= 0)
        h = 480;
    gpu_set_fbsize(w, h);
    ident(mv[0]);
    ident(pr[0]);
    mv_sp = pr_sp = 0;
    vp_x = 0;
    vp_y = 0;
    vp_w = w;
    vp_h = h;
    *pw = w;
    *ph = h;
    return 0; /* rserr_ok */
}

/* ---------------------------------------------------------------- QGL binding */
#define BIND(ptr, fn) (*(void **)&(ptr)) = (void *)(fn)
#include "qgl_ptrs.inc" /* storage for all qgl* pointers (generated from qgl.h) */

int QGL_Init(const char *dll)
{
    (void)dll;
    BIND(qglMatrixMode, GL_MatrixMode);
    BIND(qglLoadIdentity, GL_LoadIdentity);
    BIND(qglLoadMatrixf, GL_LoadMatrixf);
    BIND(qglMultMatrixf, GL_MultMatrixf);
    BIND(qglPushMatrix, GL_PushMatrix);
    BIND(qglPopMatrix, GL_PopMatrix);
    BIND(qglTranslatef, GL_Translatef);
    BIND(qglScalef, GL_Scalef);
    BIND(qglRotatef, GL_Rotatef);
    BIND(qglFrustum, GL_Frustum);
    BIND(qglOrtho, GL_Ortho);
    BIND(qglViewport, GL_Viewport);
    BIND(qglDepthRange, GL_DepthRange);
    BIND(qglColor3f, GL_Color3f);
    BIND(qglColor4f, GL_Color4f);
    BIND(qglColor3fv, GL_Color3fv);
    BIND(qglColor4fv, GL_Color4fv);
    BIND(qglColor4ubv, GL_Color4ubv);
    BIND(qglTexCoord2f, GL_TexCoord2f);
    BIND(qglTexCoord2fv, GL_TexCoord2fv);
    BIND(qglSelectTextureSGIS, GL_SelectTextureSGIS);
    BIND(qglMTexCoord2fSGIS, GL_MTexCoord2fSGIS);
    BIND(qglVertex2f, GL_Vertex2f);
    BIND(qglVertex3f, GL_Vertex3f);
    BIND(qglVertex2fv, GL_Vertex2fv);
    BIND(qglVertex3fv, GL_Vertex3fv);
    BIND(qglBegin, GL_Begin);
    BIND(qglEnd, GL_End);
    BIND(qglEnableClientState, GL_EnableClientState);
    BIND(qglDisableClientState, GL_DisableClientState);
    BIND(qglVertexPointer, GL_VertexPointer);
    BIND(qglTexCoordPointer, GL_TexCoordPointer);
    BIND(qglColorPointer, GL_ColorPointer);
    BIND(qglArrayElement, GL_ArrayElement);
    BIND(qglDrawArrays, GL_DrawArrays);
    BIND(qglEnable, GL_Enable);
    BIND(qglDisable, GL_Disable);
    BIND(qglBlendFunc, GL_BlendFunc);
    BIND(qglAlphaFunc, GL_AlphaFunc);
    BIND(qglDepthFunc, GL_DepthFunc);
    BIND(qglDepthMask, GL_DepthMask);
    BIND(qglShadeModel, GL_ShadeModel);
    BIND(qglCullFace, GL_CullFace);
    BIND(qglPolygonMode, GL_PolygonMode);
    BIND(qglScissor, GL_Scissor);
    BIND(qglTexEnvf, GL_TexEnvf);
    BIND(qglTexEnvi, GL_TexEnvi);
    BIND(qglClearColor, GL_ClearColor);
    BIND(qglClear, GL_Clear);
    BIND(qglGenTextures, GL_GenTextures);
    BIND(qglBindTexture, GL_BindTexture);
    BIND(qglDeleteTextures, GL_DeleteTextures);
    BIND(qglTexImage2D, GL_TexImage2D);
    BIND(qglTexSubImage2D, GL_TexSubImage2D);
    BIND(qglTexParameterf, GL_TexParameterf);
    BIND(qglTexParameteri, GL_TexParameteri);
    BIND(qglGetString, GL_GetString);
    BIND(qglGetError, GL_GetError);
    BIND(qglGetFloatv, GL_GetFloatv);
    BIND(qglGetIntegerv, GL_GetIntegerv);
    BIND(qglFinish, GL_Finish);
    BIND(qglFlush, GL_Flush);
    BIND(qglDrawBuffer, GL_DrawBuffer);
    BIND(qglClearDepth, GL_ClearDepth);
    BIND(qglClearStencil, GL_ClearStencil);
    BIND(qglPixelStorei, GL_PixelStorei);
    BIND(qglHint, GL_Hint);
    BIND(qglColorMask, GL_ColorMask);
    BIND(qglPointSize, GL_PointSize);
    BIND(qglReadPixels, GL_ReadPixels);
    return 1;
}
void QGL_Shutdown(void)
{
}
