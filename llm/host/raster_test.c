/* Host test: the compute rasterizer pipeline on the real GPU.
 * Clears -> draws two opaque textured perspective quads (depth occlusion) ->
 * resolves -> blends a translucent quad on top, then writes out.ppm. */
#include "../kernels/raster_shared.h"
#include "nvchan.h"
#include "nvcompute.h"
#include "nvmem.h"
#include "nvrm.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint8_t *readfile(const char *p, size_t *len)
{
    FILE *f = fopen(p, "rb");
    if (!f)
        return 0;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *b = malloc(n);
    if (!b || fread(b, 1, n, f) != (size_t)n)
    {
        free(b);
        fclose(f);
        return 0;
    }
    fclose(f);
    *len = n;
    return b;
}

static nvrm_t rm;
static nvchan_t ch;
static nvcompute_t cc;
static uint8_t *cubin;
static size_t clen;
static nvbuf_t argbuf;

/* fill the shared args buffer and launch `kernel`. 2D (per-triangle) or 1D. */
static int launch(const char *kernel, draw_args *a, int per_tri, int ntris, int w, int h)
{
    *(draw_args *)argbuf.cpu = *a;
    uint64_t argp[1] = {argbuf.gpu_va};
    if (per_tri)
        return nvcompute_run(&cc, cubin, clen, kernel, ntris, 1, 1, 8, 8, 1, argp, 1);
    int n = w * h, bx = 256, gx = (n + bx - 1) / bx;
    return nvcompute_run(&cc, cubin, clen, kernel, gx, 1, 1, bx, 1, 1, argp, 1);
}

int main(int argc, char **argv)
{
    const char *path = argc > 1 ? argv[1] : "kernels/raster.cubin";
    const int W = 320, H = 240;
    cubin = readfile(path, &clen);
    if (!cubin)
    {
        fprintf(stderr, "cannot read %s\n", path);
        return 1;
    }
    if (nvrm_open(&rm, 0) || nvchan_open(&rm, &ch) || nvcompute_init(&ch, &cc))
    {
        fprintf(stderr, "GPU init failed 0x%x\n", rm.last_status);
        return 1;
    }

    nvbuf_t gbuf, fb, tex, verts;
    nvmem_alloc(&rm, (uint64_t)W * H * 8, 1, &gbuf);
    nvmem_alloc(&rm, (uint64_t)W * H * 4, 1, &fb);
    nvmem_alloc(&rm, 64 * 64 * 4, 1, &tex);
    nvmem_alloc(&rm, sizeof(xvert) * 64, 1, &verts);
    nvmem_alloc(&rm, sizeof(draw_args), 1, &argbuf);

    /* 64x64 checkerboard texture (0xAARRGGBB). */
    uint32_t *tx = (uint32_t *)tex.cpu;
    for (int y = 0; y < 64; y++)
        for (int x = 0; x < 64; x++)
            tx[y * 64 + x] = ((x ^ y) & 8) ? 0xffffdd33 : 0xff2244cc;

    xvert *v = (xvert *)verts.cpu;
    int nt = 0;
#define V(SX, SY, Z, IW, U, VV, R, G, B, A)                                                        \
    do                                                                                             \
    {                                                                                              \
        v[nt].sx = SX;                                                                             \
        v[nt].sy = SY;                                                                             \
        v[nt].z = Z;                                                                               \
        v[nt].invw = IW;                                                                           \
        v[nt].u = U;                                                                               \
        v[nt].v = VV;                                                                              \
        v[nt].r = R;                                                                               \
        v[nt].g = G;                                                                               \
        v[nt].b = B;                                                                               \
        v[nt].a = A;                                                                               \
        nt++;                                                                                      \
    } while (0)

    /* Floor quad, receding (perspective): near edge y=230 invw=1, far edge y=120 invw=0.25. */
    int floor_start = nt / 3;
    V(30, 230, 0.6f, 1.0f, 0, 3, 1, 1, 1, 1);
    V(290, 230, 0.6f, 1.0f, 3, 3, 1, 1, 1, 1);
    V(200, 120, 0.9f, 0.25f, 3, 0, 1, 1, 1, 1);
    V(30, 230, 0.6f, 1.0f, 0, 3, 1, 1, 1, 1);
    V(200, 120, 0.9f, 0.25f, 3, 0, 1, 1, 1, 1);
    V(120, 120, 0.9f, 0.25f, 0, 0, 1, 1, 1, 1);
    int floor_tris = nt / 3 - floor_start;

    /* Near occluder box (closer, textured, greenish tint) over part of the floor. */
    int box_start = nt / 3;
    V(130, 90, 0.3f, 1, 0, 1, 0.4f, 1, 0.4f, 1);
    V(210, 90, 0.3f, 1, 1, 1, 0.4f, 1, 0.4f, 1);
    V(210, 170, 0.3f, 1, 1, 0, 0.4f, 1, 0.4f, 1);
    V(130, 90, 0.3f, 1, 0, 1, 0.4f, 1, 0.4f, 1);
    V(210, 170, 0.3f, 1, 1, 0, 0.4f, 1, 0.4f, 1);
    V(130, 170, 0.3f, 1, 0, 0, 0.4f, 1, 0.4f, 1);
    int box_tris = nt / 3 - box_start;

    /* Translucent red quad (blend) across the middle. */
    int blend_start = nt / 3;
    V(60, 150, 0.1f, 1, 0, 0, 1, 0.1f, 0.1f, 0.5f);
    V(260, 150, 0.1f, 1, 0, 0, 1, 0.1f, 0.1f, 0.5f);
    V(260, 200, 0.1f, 1, 0, 0, 1, 0.1f, 0.1f, 0.5f);
    V(60, 150, 0.1f, 1, 0, 0, 1, 0.1f, 0.1f, 0.5f);
    V(260, 200, 0.1f, 1, 0, 0, 1, 0.1f, 0.1f, 0.5f);
    V(60, 200, 0.1f, 1, 0, 0, 1, 0.1f, 0.1f, 0.5f);
    int blend_tris = nt / 3 - blend_start;

    draw_args a;
    memset(&a, 0, sizeof a);
    a.gbuf = gbuf.gpu_va;
    a.fb = fb.gpu_va;
    a.w = W;
    a.h = H;
    a.tex = tex.gpu_va;
    a.tex_w = 64;
    a.tex_h = 64;
    a.clear_color = 0xff101018;

    int rc = 0;
    rc |= launch("clear_gbuf", &a, 0, 0, W, H);

    /* opaque floor + box: textured, modulate, depth via atomicMin */
    a.verts = verts.gpu_va + (uint64_t)floor_start * 3 * sizeof(xvert);
    a.ntris = floor_tris + box_tris; /* floor and box are contiguous */
    a.flags = RF_TEXTURE | RF_BILINEAR | RF_DEPTHTEST | RF_DEPTHWRITE;
    rc |= launch("draw_opaque", &a, 1, a.ntris, W, H);

    rc |= launch("resolve", &a, 0, 0, W, H);

    /* translucent red: blend SRC_ALPHA/ONE_MINUS_SRC_ALPHA, no texture, depth test */
    a.verts = verts.gpu_va + (uint64_t)blend_start * 3 * sizeof(xvert);
    a.ntris = blend_tris;
    a.flags = RF_DEPTHTEST;
    a.blend_src = BF_SRC_ALPHA;
    a.blend_dst = BF_ONE_MINUS_SRC_ALPHA;
    rc |= launch("draw_blend", &a, 1, a.ntris, W, H);

    if (rc)
    {
        fprintf(stderr, "a launch failed (rc nonzero)\n");
        return 1;
    }

    /* write PPM */
    const uint32_t *px = (const uint32_t *)fb.cpu;
    FILE *f = fopen("out.ppm", "wb");
    fprintf(f, "P6\n%d %d\n255\n", W, H);
    uint32_t nonclear = 0, distinct_hi = 0, seen[16] = {0};
    for (int i = 0; i < W * H; i++)
    {
        uint32_t c = px[i];
        unsigned char rgb[3] = {(c >> 16) & 0xff, (c >> 8) & 0xff, c & 0xff};
        fwrite(rgb, 1, 3, f);
        if (c != 0xff101018)
            nonclear++;
    }
    fclose(f);
    (void)distinct_hi;
    (void)seen;
    printf("wrote out.ppm (%dx%d), non-clear pixels=%u/%u\n", W, H, nonclear, W * H);
    printf("sample: floor(60,210)=0x%08x  box(170,130)=0x%08x  blend(160,175)=0x%08x  "
           "sky(10,10)=0x%08x\n",
           px[210 * W + 60], px[130 * W + 170], px[175 * W + 160], px[10 * W + 10]);
    printf(nonclear > 10000 ? "=== PIPELINE RENDERED (eyeball out.ppm) ===\n"
                            : "=== FAIL: mostly empty ===\n");

    nvcompute_free(&cc);
    nvchan_close(&ch);
    nvrm_close(&rm);
    return nonclear > 10000 ? 0 : 2;
}
