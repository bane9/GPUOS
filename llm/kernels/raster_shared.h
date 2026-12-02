/* Shared layout between the rasterizer CUDA kernels and the host/engine that
 * launches them. One args struct per launch, passed by pointer (a single GPU VA),
 * matching nvcompute_run's pointer-arg convention.
 *
 * Pipeline (compute rasterizer for the GPUOS GL backend):
 *   - The GL layer transforms + near-clips vertices on the CPU into `xvert`
 *     (screen space + 1/w + raw attributes).
 *   - Opaque draws accumulate into a 64-bit "gbuf" ((depth<<32)|color) with
 *     atomicMin  -> correct, order-independent hidden-surface removal.
 *   - `resolve` copies gbuf's color to the 32-bit framebuffer.
 *   - Blend draws read-modify-write the 32-bit framebuffer in submission order
 *     (depth-testing against gbuf, no depth write).
 * Colors are 0xAARRGGBB throughout.
 */
#ifndef RASTER_SHARED_H
#define RASTER_SHARED_H

#include <stdint.h>

/* Transformed vertex: screen pixel position, NDC depth [0,1], 1/clip.w for
 * perspective-correct attribute interpolation, texcoord, and RGBA (0..1). */
typedef struct
{
    float sx, sy; /* screen pixels */
    float z;      /* depth in [0,1] (linear in screen space) */
    float invw;   /* 1 / clip.w */
    float u, v;   /* texcoord unit 0 (base) */
    float u2, v2; /* texcoord unit 1 (lightmap, multitexture) */
    float r, g, b, a;
} xvert;

/* flags bits */
#define RF_TEXTURE 0x01   /* sample the bound texture */
#define RF_BILINEAR 0x02  /* bilinear filter (else nearest) */
#define RF_ALPHATEST 0x04 /* discard if frag.a < alpha_ref */
#define RF_DEPTHTEST 0x08 /* test depth */
#define RF_DEPTHWRITE 0x10
#define RF_REPLACE 0x20 /* texenv REPLACE (else MODULATE) */
#define RF_TEX2 0x40    /* multitexture: modulate by a 2nd texture (lightmap) */

/* Blend factors (subset Quake uses). */
#define BF_ZERO 0
#define BF_ONE 1
#define BF_SRC_ALPHA 2
#define BF_ONE_MINUS_SRC_ALPHA 3
#define BF_DST_COLOR 4
#define BF_SRC_COLOR 5
#define BF_ONE_MINUS_SRC_COLOR 6
#define BF_DST_ALPHA 7

typedef struct
{
    uint64_t gbuf; /* opaque: u64 per pixel (depthU32<<32)|colorU32 */
    uint64_t fb;   /* blend/present: u32 per pixel, 0xAARRGGBB */
    int32_t w, h;

    uint64_t verts; /* xvert[3*ntris] (triangle list) */
    int32_t ntris;

    uint64_t tex; /* texture, u32 0xAARRGGBB, or 0 */
    int32_t tex_w, tex_h;

    int32_t flags;
    float alpha_ref;
    int32_t blend_src, blend_dst; /* BF_* (blend kernel only) */
    uint32_t clear_color;         /* clear kernel only */
    /* clear_gbuf also zeros both tile-count arrays (opaque + blend) so the two
     * per-pass clear_tiles launches collapse into this one frame-start kernel. */
    uint64_t tile_count;  /* opaque tile counters, or 0 */
    uint64_t tile_count2; /* blend tile counters, or 0 */
    int32_t ntiles;       /* number of tiles to zero */
    /* present_blit: copy a packed src framebuffer -> the scanout (strided) on the
     * GPU, so there is no CPU VRAM->BAR1 blit. */
    uint64_t src_fb;   /* packed source framebuffer (w*h, 0xAARRGGBB) */
    int32_t dst_pitch; /* scanout stride in pixels (A->fb is the scanout) */
} draw_args;

/* Per-triangle state for the merged opaque batch: one launch rasterizes ALL the
 * frame's opaque triangles concurrently (grid.x = ntris blocks), each reading its
 * own texture/flags. This collapses hundreds of serial per-surface launches into
 * one, which is the big perf win (serial QMD dispatch was the bottleneck). */
typedef struct
{
    uint64_t tex;  /* unit 0 (base), 0 if untextured */
    uint64_t tex2; /* unit 1 (lightmap), 0 if none */
    int32_t tex_w, tex_h;
    int32_t tex2_w, tex2_h;
    int32_t flags; /* RF_TEXTURE|RF_BILINEAR|RF_ALPHATEST|RF_REPLACE|RF_TEX2|RF_DEPTHTEST */
    float alpha_ref;
    int32_t blend_src, blend_dst; /* BF_* (blend tris only) */
    int32_t pad;
} tristate;

#define TILE 16 /* tiled rasterizer: pixels per tile edge */

typedef struct
{
    uint64_t gbuf;
    uint64_t fb; /* for the tiled blend pass */
    int32_t w, h, ntris;
    uint64_t verts;  /* xvert[3*ntris] */
    uint64_t states; /* tristate[ntris] */
    /* tiled rasterizer scratch */
    uint64_t tile_count; /* uint32[ntiles] : tris binned to each tile */
    uint64_t tile_list;  /* uint32[ntiles*max_per_tile] : tri indices per tile */
    int32_t tiles_x, tiles_y, max_per_tile;
    int32_t dst_pitch; /* blend pass: stride (px) of fb; = w for packed, scanout pitch when fused */
} opaque_batch;

#endif
