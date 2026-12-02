/* Compute rasterizer kernels for the GPUOS GL backend. See raster_shared.h.
 *
 * Opaque geometry: ALL the frame's opaque triangles rasterize in ONE launch
 * (draw_opaque_batch, grid.x = ntris blocks running concurrently) with per-
 * triangle state; hidden surfaces resolved by a 64-bit atomicMin on
 * (depth<<32)|color. Blend geometry: per-draw launches (order matters) that
 * read-modify-write the 32-bit framebuffer. One block per triangle sweeps its
 * screen bounding box; perspective-correct attribute interpolation.
 */
#include "raster_shared.h"

typedef struct
{
    float r, g, b, a;
} f4;

__device__ __forceinline__ f4 unpack(unsigned int c)
{
    f4 o;
    o.b = (c & 0xff) / 255.0f;
    o.g = ((c >> 8) & 0xff) / 255.0f;
    o.r = ((c >> 16) & 0xff) / 255.0f;
    o.a = ((c >> 24) & 0xff) / 255.0f;
    return o;
}
__device__ __forceinline__ unsigned int pack(f4 c)
{
    unsigned int R = (unsigned int)(fminf(fmaxf(c.r, 0.f), 1.f) * 255.0f + 0.5f);
    unsigned int G = (unsigned int)(fminf(fmaxf(c.g, 0.f), 1.f) * 255.0f + 0.5f);
    unsigned int B = (unsigned int)(fminf(fmaxf(c.b, 0.f), 1.f) * 255.0f + 0.5f);
    unsigned int A = (unsigned int)(fminf(fmaxf(c.a, 0.f), 1.f) * 255.0f + 0.5f);
    return (A << 24) | (R << 16) | (G << 8) | B;
}

__device__ __forceinline__ int wrap(int i, int n)
{
    i %= n;
    if (i < 0)
        i += n;
    return i;
}

__device__ f4 sample_tex(const unsigned int *tex, int tw, int th, float u, float v, int bilinear)
{
    float fu = u * tw - 0.5f, fv = v * th - 0.5f;
    if (!bilinear)
    {
        int x = wrap((int)floorf(u * tw), tw), y = wrap((int)floorf(v * th), th);
        return unpack(tex[y * tw + x]);
    }
    int x0 = (int)floorf(fu), y0 = (int)floorf(fv);
    float ax = fu - x0, ay = fv - y0;
    f4 c00 = unpack(tex[wrap(y0, th) * tw + wrap(x0, tw)]);
    f4 c10 = unpack(tex[wrap(y0, th) * tw + wrap(x0 + 1, tw)]);
    f4 c01 = unpack(tex[wrap(y0 + 1, th) * tw + wrap(x0, tw)]);
    f4 c11 = unpack(tex[wrap(y0 + 1, th) * tw + wrap(x0 + 1, tw)]);
    f4 o;
    o.r = (c00.r * (1 - ax) + c10.r * ax) * (1 - ay) + (c01.r * (1 - ax) + c11.r * ax) * ay;
    o.g = (c00.g * (1 - ax) + c10.g * ax) * (1 - ay) + (c01.g * (1 - ax) + c11.g * ax) * ay;
    o.b = (c00.b * (1 - ax) + c10.b * ax) * (1 - ay) + (c01.b * (1 - ax) + c11.b * ax) * ay;
    o.a = (c00.a * (1 - ax) + c10.a * ax) * (1 - ay) + (c01.a * (1 - ax) + c11.a * ax) * ay;
    return o;
}

__device__ __forceinline__ float edge(float ax, float ay, float bx, float by, float px, float py)
{
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax);
}

#define PERSP(F) ((b0 * t[0].F * t[0].invw + b1 * t[1].F * t[1].invw + b2 * t[2].F * t[2].invw) / iw)

/* Shade one fragment from barycentric weights + explicit state; 0 if discarded. */
__device__ int shade(int flags, uint64_t tex, int tw, int th, uint64_t tex2, int t2w, int t2h,
                      float aref, const xvert *t, float b0, float b1, float b2, float iw, f4 *out,
                      float *out_z)
{
    float u = PERSP(u), v = PERSP(v);
    f4 vc;
    vc.r = PERSP(r);
    vc.g = PERSP(g);
    vc.b = PERSP(b);
    vc.a = PERSP(a);

    f4 frag = vc;
    if (flags & RF_TEXTURE)
    {
        f4 tc = sample_tex((const unsigned int *)tex, tw, th, u, v, flags & RF_BILINEAR);
        if (flags & RF_REPLACE)
            frag = tc;
        else
        {
            frag.r = tc.r * vc.r;
            frag.g = tc.g * vc.g;
            frag.b = tc.b * vc.b;
            frag.a = tc.a * vc.a;
        }
    }
    if (flags & RF_TEX2) /* multitexture lightmap: modulate by unit 1 */
    {
        float u2 = PERSP(u2), v2 = PERSP(v2);
        f4 lm = sample_tex((const unsigned int *)tex2, t2w, t2h, u2, v2, flags & RF_BILINEAR);
        frag.r *= lm.r;
        frag.g *= lm.g;
        frag.b *= lm.b;
    }
    if ((flags & RF_ALPHATEST) && frag.a < aref)
        return 0;
    *out = frag;
    *out_z = b0 * t[0].z + b1 * t[1].z + b2 * t[2].z;
    return 1;
}

/* Bounding-box sweep of triangle `t` for the block; body runs per covered pixel
 * with (fx,fy,px,py,w0,w1,w2,iw,frag,fz) available. */
#define SWEEP(T, W, H)                                                                              \
    const xvert *t = (T);                                                                           \
    float area = edge(t[0].sx, t[0].sy, t[1].sx, t[1].sy, t[2].sx, t[2].sy);                        \
    if (area == 0.0f)                                                                               \
        return;                                                                                     \
    float inv_area = 1.0f / area;                                                                   \
    int minx = (int)floorf(fminf(fminf(t[0].sx, t[1].sx), t[2].sx));                                \
    int maxx = (int)ceilf(fmaxf(fmaxf(t[0].sx, t[1].sx), t[2].sx));                                 \
    int miny = (int)floorf(fminf(fminf(t[0].sy, t[1].sy), t[2].sy));                                \
    int maxy = (int)ceilf(fmaxf(fmaxf(t[0].sy, t[1].sy), t[2].sy));                                 \
    if (minx < 0)                                                                                   \
        minx = 0;                                                                                   \
    if (miny < 0)                                                                                   \
        miny = 0;                                                                                   \
    if (maxx > (W) - 1)                                                                             \
        maxx = (W) - 1;                                                                             \
    if (maxy > (H) - 1)                                                                             \
        maxy = (H) - 1;                                                                             \
    for (int py = miny + threadIdx.y; py <= maxy; py += blockDim.y)                                 \
        for (int px = minx + threadIdx.x; px <= maxx; px += blockDim.x)                             \
        {                                                                                          \
            float fx = px + 0.5f, fy = py + 0.5f;                                                   \
            float w0 = edge(t[1].sx, t[1].sy, t[2].sx, t[2].sy, fx, fy) * inv_area;                 \
            float w1 = edge(t[2].sx, t[2].sy, t[0].sx, t[0].sy, fx, fy) * inv_area;                 \
            float w2 = edge(t[0].sx, t[0].sy, t[1].sx, t[1].sy, fx, fy) * inv_area;                 \
            if (w0 < 0 || w1 < 0 || w2 < 0)                                                         \
                continue;                                                                          \
            float iw = w0 * t[0].invw + w1 * t[1].invw + w2 * t[2].invw;

#define SWEEP_END }

extern "C" __global__ void clear_gbuf(draw_args *A)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    /* also zero both tile-count arrays here (the first ntiles threads) so the
     * opaque + blend passes need no separate clear_tiles launch. */
    if (i < A->ntiles)
    {
        if (A->tile_count)
            ((unsigned int *)A->tile_count)[i] = 0;
        if (A->tile_count2)
            ((unsigned int *)A->tile_count2)[i] = 0;
    }
    if (i >= A->w * A->h)
        return;
    ((unsigned long long *)A->gbuf)[i] = ((unsigned long long)0xFFFFFFFFu << 32) | A->clear_color;
}

/* ---- Tiled opaque rasterizer: bin triangles to screen tiles, then one block
 * per tile shades each pixel against only its tile's triangles. Big triangles
 * split across tiles (no straggler), each pixel owned by one thread (no atomics).
 */
extern "C" __global__ void clear_tiles(opaque_batch *A)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < A->tiles_x * A->tiles_y)
        ((unsigned int *)A->tile_count)[i] = 0;
}

extern "C" __global__ void bin_tris(opaque_batch *A)
{
    int tri = blockIdx.x * blockDim.x + threadIdx.x;
    if (tri >= A->ntris)
        return;
    const xvert *t = (const xvert *)A->verts + tri * 3;
    int minx = (int)floorf(fminf(fminf(t[0].sx, t[1].sx), t[2].sx));
    int maxx = (int)ceilf(fmaxf(fmaxf(t[0].sx, t[1].sx), t[2].sx));
    int miny = (int)floorf(fminf(fminf(t[0].sy, t[1].sy), t[2].sy));
    int maxy = (int)ceilf(fmaxf(fmaxf(t[0].sy, t[1].sy), t[2].sy));
    if (maxx < 0 || maxy < 0 || minx >= A->w || miny >= A->h)
        return;
    if (minx < 0) minx = 0;
    if (miny < 0) miny = 0;
    if (maxx > A->w - 1) maxx = A->w - 1;
    if (maxy > A->h - 1) maxy = A->h - 1;
    unsigned int *count = (unsigned int *)A->tile_count;
    unsigned int *list = (unsigned int *)A->tile_list;
    int mpt = A->max_per_tile;
    for (int ty = miny / TILE; ty <= maxy / TILE; ty++)
        for (int tx = minx / TILE; tx <= maxx / TILE; tx++)
        {
            int tile = ty * A->tiles_x + tx;
            unsigned int slot = atomicAdd(&count[tile], 1u);
            if (slot < (unsigned)mpt)
                list[(size_t)tile * mpt + slot] = (unsigned int)tri;
        }
}

extern "C" __global__ __launch_bounds__(TILE *TILE, 6) void raster_tiled(opaque_batch *A)
{
    int tilex = blockIdx.x % A->tiles_x;
    int tiley = blockIdx.x / A->tiles_x;
    int px = tilex * TILE + threadIdx.x;
    int py = tiley * TILE + threadIdx.y;
    if (px >= A->w || py >= A->h)
        return;
    int tile = tiley * A->tiles_x + tilex;
    unsigned int cnt = ((unsigned int *)A->tile_count)[tile];
    if (cnt > (unsigned)A->max_per_tile)
        cnt = A->max_per_tile;
    const unsigned int *list = (const unsigned int *)A->tile_list + (size_t)tile * A->max_per_tile;
    float fx = px + 0.5f, fy = py + 0.5f;
    float best_z = 1e30f;
    unsigned int best_color = 0;
    int have = 0;
    for (unsigned int k = 0; k < cnt; k++)
    {
        const xvert *t = (const xvert *)A->verts + list[k] * 3;
        float area = edge(t[0].sx, t[0].sy, t[1].sx, t[1].sy, t[2].sx, t[2].sy);
        if (area == 0.0f)
            continue;
        float ia = 1.0f / area;
        float w0 = edge(t[1].sx, t[1].sy, t[2].sx, t[2].sy, fx, fy) * ia;
        float w1 = edge(t[2].sx, t[2].sy, t[0].sx, t[0].sy, fx, fy) * ia;
        float w2 = edge(t[0].sx, t[0].sy, t[1].sx, t[1].sy, fx, fy) * ia;
        if (w0 < 0 || w1 < 0 || w2 < 0)
            continue;
        float iw = w0 * t[0].invw + w1 * t[1].invw + w2 * t[2].invw;
        const tristate *st = (const tristate *)A->states + list[k];
        f4 frag;
        float fz;
        if (!shade(st->flags, st->tex, st->tex_w, st->tex_h, st->tex2, st->tex2_w, st->tex2_h,
                   st->alpha_ref, t, w0, w1, w2, iw, &frag, &fz))
            continue;
        if (fz < best_z)
        {
            best_z = fz;
            best_color = pack(frag);
            have = 1;
        }
    }
    if (have)
    {
        unsigned int du = (unsigned int)(fminf(fmaxf(best_z, 0.f), 1.f) * 4294967295.0f);
        unsigned long long *p = (unsigned long long *)A->gbuf + (py * A->w + px);
        if (du <= (unsigned int)(*p >> 32)) /* depth-test vs prior content */
            *p = ((unsigned long long)du << 32) | best_color;
    }
}

/* Resolve the g-buffer's packed color to the destination (A->fb, strided by
 * A->dst_pitch), forcing opaque alpha. dst_pitch = w writes packed b_fb; set to the
 * scanout pitch to resolve straight to the display and skip the separate present. */
extern "C" __global__ void resolve(draw_args *A)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= A->w * A->h)
        return;
    int x = i % A->w, y = i / A->w;
    unsigned int c = (unsigned int)(((unsigned long long *)A->gbuf)[i] & 0xffffffffu);
    ((unsigned int *)A->fb)[(size_t)y * A->dst_pitch + x] = c | 0xFF000000u;
}

/* GPU present: copy the packed source framebuffer (A->src_fb, w*h) into the
 * scanout surface (A->fb, strided by A->dst_pitch) entirely on the GPU, so the
 * finished frame reaches the display with no CPU VRAM->BAR1 blit. Force alpha
 * opaque so a display that honors the alpha channel shows the frame. */
extern "C" __global__ void present_blit(draw_args *A)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n = A->w * A->h;
    if (i >= n)
        return;
    int x = i % A->w, y = i / A->w;
    unsigned int c = ((const unsigned int *)A->src_fb)[i];
    ((unsigned int *)A->fb)[(size_t)y * A->dst_pitch + x] = c | 0xFF000000u;
}

__device__ __forceinline__ float bfac(int f, float sa, float da, float sc, float dc)
{
    switch (f)
    {
    case BF_ZERO: return 0.f;
    case BF_ONE: return 1.f;
    case BF_SRC_ALPHA: return sa;
    case BF_ONE_MINUS_SRC_ALPHA: return 1.f - sa;
    case BF_DST_COLOR: return dc;
    case BF_SRC_COLOR: return sc;
    case BF_ONE_MINUS_SRC_COLOR: return 1.f - sc;
    case BF_DST_ALPHA: return da;
    }
    return 1.f;
}

/* Tiled blend: all the frame's blend triangles (2D HUD, alpha surfaces,
 * particles) in ONE launch. One block per tile; each pixel-thread blends the
 * tile's blend-tris in SUBMISSION ORDER (tri index) into the framebuffer, so
 * overlapping translucency composites correctly with no races. */
#define BLEND_TILE_CAP 512
extern "C" __global__ __launch_bounds__(TILE *TILE, 6) void raster_blend_tiled(opaque_batch *A)
{
    int tilex = blockIdx.x % A->tiles_x, tiley = blockIdx.x / A->tiles_x;
    int tile = tiley * A->tiles_x + tilex;
    unsigned int cnt = ((unsigned int *)A->tile_count)[tile];
    if (cnt > (unsigned)A->max_per_tile)
        cnt = A->max_per_tile;

    __shared__ unsigned int s[BLEND_TILE_CAP];
    __shared__ int scnt;
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const unsigned int *list = (const unsigned int *)A->tile_list + (size_t)tile * A->max_per_tile;
    if (tid == 0)
        scnt = cnt < BLEND_TILE_CAP ? (int)cnt : BLEND_TILE_CAP;
    __syncthreads();
    for (int i = tid; i < scnt; i += blockDim.x * blockDim.y)
        s[i] = list[i];
    __syncthreads();
    if (tid == 0) /* sort by tri index = submission order (lists are short) */
        for (int i = 1; i < scnt; i++)
        {
            unsigned int v = s[i];
            int j = i - 1;
            while (j >= 0 && s[j] > v)
            {
                s[j + 1] = s[j];
                j--;
            }
            s[j + 1] = v;
        }
    __syncthreads();

    int px = tilex * TILE + threadIdx.x, py = tiley * TILE + threadIdx.y;
    if (px >= A->w || py >= A->h)
        return;
    unsigned int *fb = (unsigned int *)A->fb;
    size_t fbo = (size_t)py * A->dst_pitch + px; /* write target, strided (packed when dst_pitch=w) */
    float fx = px + 0.5f, fy = py + 0.5f;
    /* Resolve the opaque dst from the g-buffer (GPU-readable), NOT from A->fb: when
     * A->fb is the scanout/console surface it is write-only for the GPU, so reading it
     * back gives garbage. This also folds the resolve into the blend pass. */
    unsigned long long g64 = ((unsigned long long *)A->gbuf)[py * A->w + px];
    unsigned int cur = (unsigned int)(g64 & 0xffffffffu) | 0xFF000000u;
    unsigned int depth_hi = (unsigned int)(g64 >> 32);
    for (int k = 0; k < scnt; k++)
    {
        int tri = s[k];
        const xvert *t = (const xvert *)A->verts + tri * 3;
        float area = edge(t[0].sx, t[0].sy, t[1].sx, t[1].sy, t[2].sx, t[2].sy);
        if (area == 0.0f)
            continue;
        float ia = 1.0f / area;
        float w0 = edge(t[1].sx, t[1].sy, t[2].sx, t[2].sy, fx, fy) * ia;
        float w1 = edge(t[2].sx, t[2].sy, t[0].sx, t[0].sy, fx, fy) * ia;
        float w2 = edge(t[0].sx, t[0].sy, t[1].sx, t[1].sy, fx, fy) * ia;
        if (w0 < 0 || w1 < 0 || w2 < 0)
            continue;
        float iw = w0 * t[0].invw + w1 * t[1].invw + w2 * t[2].invw;
        const tristate *st = (const tristate *)A->states + tri;
        f4 frag;
        float fz;
        if (!shade(st->flags, st->tex, st->tex_w, st->tex_h, st->tex2, st->tex2_w, st->tex2_h,
                   st->alpha_ref, t, w0, w1, w2, iw, &frag, &fz))
            continue;
        if (st->flags & RF_DEPTHTEST)
        {
            unsigned int du = (unsigned int)(fminf(fmaxf(fz, 0.f), 1.f) * 4294967295.0f);
            if (du > depth_hi)
                continue;
        }
        f4 dst = unpack(cur);
        f4 o;
        o.r = frag.r * bfac(st->blend_src, frag.a, dst.a, frag.r, dst.r) +
              dst.r * bfac(st->blend_dst, frag.a, dst.a, frag.r, dst.r);
        o.g = frag.g * bfac(st->blend_src, frag.a, dst.a, frag.g, dst.g) +
              dst.g * bfac(st->blend_dst, frag.a, dst.a, frag.g, dst.g);
        o.b = frag.b * bfac(st->blend_src, frag.a, dst.a, frag.b, dst.b) +
              dst.b * bfac(st->blend_dst, frag.a, dst.a, frag.b, dst.b);
        o.a = 1.0f;
        cur = pack(o);
    }
    fb[fbo] = cur;
}

extern "C" __global__ void draw_blend(draw_args *A)
{
    unsigned int *fb = (unsigned int *)A->fb;
    SWEEP((const xvert *)A->verts + blockIdx.x * 3, A->w, A->h)
    f4 frag;
    float fz;
    if (!shade(A->flags, A->tex, A->tex_w, A->tex_h, 0, 0, 0, A->alpha_ref, t, w0, w1, w2, iw, &frag,
               &fz))
        continue;
    if (A->flags & RF_DEPTHTEST)
    {
        unsigned int du = (unsigned int)(fminf(fmaxf(fz, 0.f), 1.f) * 4294967295.0f);
        unsigned int dd = (unsigned int)(((unsigned long long *)A->gbuf)[py * A->w + px] >> 32);
        if (du > dd)
            continue;
    }
    f4 dst = unpack(fb[py * A->w + px]);
    f4 o;
    o.r = frag.r * bfac(A->blend_src, frag.a, dst.a, frag.r, dst.r) +
          dst.r * bfac(A->blend_dst, frag.a, dst.a, frag.r, dst.r);
    o.g = frag.g * bfac(A->blend_src, frag.a, dst.a, frag.g, dst.g) +
          dst.g * bfac(A->blend_dst, frag.a, dst.a, frag.g, dst.g);
    o.b = frag.b * bfac(A->blend_src, frag.a, dst.a, frag.b, dst.b) +
          dst.b * bfac(A->blend_dst, frag.a, dst.a, frag.b, dst.b);
    o.a = 1.0f;
    fb[py * A->w + px] = pack(o);
    SWEEP_END
}
