/* GPUOS graphics console — see gpuos_gfx.h. */
#include "gpuos_gfx.h"
#include "gpuos_font8x16.h"
#include <efi.h>
#include <efilib.h>

extern int nv_printf(unsigned int level, const char *fmt, ...);

#define GLYPH_W 8
#define GLYPH_H 16
#define FG 0xFFFFFFFFu /* white; format-agnostic for RGBA/BGRA */
#define BG 0x00000000u

/* Per-monitor vertical nudge, in pixels, applied at blit time (negative = up).
 * Some panels place the scanout origin a pixel or two off at native timing; set
 * this to cancel it. 0 for a perfectly-aligned display; this 3440x1440 ultrawide
 * reads ~1px low, so -1. */
#ifndef GFX_V_OFFSET
#define GFX_V_OFFSET (-1)
#endif

/* Integer font magnification. 0 = auto (resolution/DPI-based); else forced. */
#ifndef GFX_FONT_SCALE
#define GFX_FONT_SCALE 0
#endif

static struct
{
    int ok;                /* a back buffer + target exist */
    int enabled;           /* blits allowed */
    uint32_t *back;        /* RAM back buffer, width*height pixels */
    uint32_t w, h;         /* render dimensions (back buffer) */
    volatile uint32_t *fb; /* active blit target */
    uint32_t fb_pitch_px;  /* target stride in pixels */
    /* original GOP framebuffer, for nv_get_screen_info */
    uint64_t gop_phys;
    uint32_t gop_w, gop_h, gop_depth, gop_pitch_bytes;
    uint64_t gop_size;
    /* text cursor + dirty tracking */
    uint32_t scale; /* integer font magnification */
    uint32_t cols, rows, cx, cy;
    uint32_t dirty_y0, dirty_y1;
} G;

static void mark_dirty(uint32_t y0, uint32_t y1)
{
    if (y0 < G.dirty_y0)
        G.dirty_y0 = y0;
    if (y1 > G.dirty_y1)
        G.dirty_y1 = y1;
}

void gpuos_gfx_init(void)
{
    EFI_GUID gopg = EFI_GRAPHICS_OUTPUT_PROTOCOL_GUID;
    EFI_GRAPHICS_OUTPUT_PROTOCOL *gop = 0, *best = 0;
    uint64_t best_base = 0;
    EFI_HANDLE *handles = 0;
    UINTN count = 0;

    /* There can be several GOP instances (e.g. OVMF's emulated FB at a low
     * address AND the discrete GPU's GOP at a high BAR1 address). The GPU's GOP
     * is the one actually driving the physical monitor, so enumerate all handles
     * and pick the highest framebuffer base (the dGPU / BAR1). */
    if (!EFI_ERROR(uefi_call_wrapper(BS->LocateHandleBuffer, 5, ByProtocol, &gopg, NULL, &count,
                                     &handles)) &&
        handles)
    {
        for (UINTN i = 0; i < count; i++)
        {
            EFI_GRAPHICS_OUTPUT_PROTOCOL *g = 0;
            if (EFI_ERROR(
                    uefi_call_wrapper(BS->HandleProtocol, 3, handles[i], &gopg, (void **)&g)) ||
                !g || !g->Mode || !g->Mode->Info)
                continue;
            uint64_t base = g->Mode->FrameBufferBase;
            nv_printf(0, "[gfx] GOP handle %u: %ux%u fb=0x%lx\n", (unsigned)i,
                      g->Mode->Info->HorizontalResolution, g->Mode->Info->VerticalResolution, base);
            if (!best || base > best_base)
            {
                best = g;
                best_base = base;
            }
        }
    }
    if (!best)
        uefi_call_wrapper(BS->LocateProtocol, 3, &gopg, NULL, (void **)&best);
    gop = best;
    if (!gop || !gop->Mode || !gop->Mode->Info)
    {
        nv_printf(0, "[gfx] no GOP; graphics console disabled\n");
        return;
    }

    /* Switch to the highest-resolution mode = the monitor's native res. A
     * non-native mode gets scaled/offset by the display (uniform vertical shift),
     * so pick the largest pixel count and SetMode to it. */
    {
        UINT32 besti = gop->Mode->Mode;
        uint64_t bestpx = 0;
        for (UINT32 mnum = 0; mnum < gop->Mode->MaxMode; mnum++)
        {
            EFI_GRAPHICS_OUTPUT_MODE_INFORMATION *qi = 0;
            UINTN qsz = 0;
            if (EFI_ERROR(uefi_call_wrapper(gop->QueryMode, 4, gop, mnum, &qsz, &qi)) || !qi)
                continue;
            uint64_t px = (uint64_t)qi->HorizontalResolution * qi->VerticalResolution;
            if (qi->PixelFormat <= PixelBlueGreenRedReserved8BitPerColor && px > bestpx)
            {
                bestpx = px;
                besti = mnum;
            }
        }
        if (besti != gop->Mode->Mode)
        {
            nv_printf(0, "[gfx] switching GOP mode %u -> %u (native res)\n", gop->Mode->Mode,
                      besti);
            uefi_call_wrapper(gop->SetMode, 2, gop, besti);
        }
    }

    EFI_GRAPHICS_OUTPUT_MODE_INFORMATION *mi = gop->Mode->Info;
    G.w = mi->HorizontalResolution;
    G.h = mi->VerticalResolution;
    G.fb_pitch_px = mi->PixelsPerScanLine;
    G.gop_phys = gop->Mode->FrameBufferBase;
    G.gop_size = gop->Mode->FrameBufferSize;
    G.gop_w = G.w;
    G.gop_h = G.h;
    G.gop_depth = 32;
    G.gop_pitch_bytes = G.fb_pitch_px * 4;

    uint64_t bytes = (uint64_t)G.w * G.h * 4;
    if (EFI_ERROR(uefi_call_wrapper(BS->AllocatePool, 3, EfiLoaderData, bytes, (void **)&G.back)) ||
        !G.back)
    {
        nv_printf(0, "[gfx] back buffer alloc failed (%lu bytes)\n", bytes);
        return;
    }
    for (uint64_t i = 0; i < (uint64_t)G.w * G.h; i++)
        G.back[i] = BG;

    G.fb = (volatile uint32_t *)(UINTN)G.gop_phys; /* GOP FB is identity-mapped pre-GSP */

    /* Font scale: an 8x16 glyph is tiny on a high-res panel, so scale it up by an
     * integer factor. GFX_FONT_SCALE forces a value; 0 = auto, aiming for ~48 text
     * rows on screen (a DPI-style normalization: more vertical pixels -> larger
     * glyphs to keep a roughly constant physical text size). ~2x at 1440p. */
    {
        uint32_t s = GFX_FONT_SCALE;
        if (s == 0)
            s = (G.h + (GLYPH_H * 48) / 2) / (GLYPH_H * 48); /* round(h / (16*48)) */
        if (s < 1)
            s = 1;
        if (s > 6)
            s = 6;
        G.scale = s;
    }
    G.cols = G.w / (GLYPH_W * G.scale);
    G.rows = G.h / (GLYPH_H * G.scale);
    G.cx = G.cy = 0;
    G.dirty_y0 = 0;
    G.dirty_y1 = G.h;
    G.ok = 1;
    G.enabled = 1;
    nv_printf(0, "[gfx] GOP %ux%u pitch=%upx fb=0x%lx (%lu KiB) scale=%ux cols=%u rows=%u\n", G.w,
              G.h, G.fb_pitch_px, G.gop_phys, G.gop_size >> 10, G.scale, G.cols, G.rows);
    gpuos_gfx_flush();
}

int gpuos_gfx_available(void)
{
    return G.ok;
}

int gpuos_gfx_get_fb(uint64_t *phys, uint32_t *w, uint32_t *h, uint32_t *depth,
                     uint32_t *pitch_bytes, uint64_t *size)
{
    if (!G.ok)
        return 0;
    if (phys)
        *phys = G.gop_phys;
    if (w)
        *w = G.gop_w;
    if (h)
        *h = G.gop_h;
    if (depth)
        *depth = G.gop_depth;
    if (pitch_bytes)
        *pitch_bytes = G.gop_pitch_bytes;
    if (size)
        *size = G.gop_size;
    return 1;
}

/* FB (BAR1) aperture base/size, published by the driver once BARs are probed.
 * The console framebuffer's CPU address lives inside this window, so its VRAM
 * (FB-relative) offset is gop_phys - fb_bar1_base. */
static uint64_t g_fb_bar1_base, g_fb_bar1_size;
void gpuos_gpu_set_fb_bar1(unsigned long long base, unsigned long long size)
{
    g_fb_bar1_base = base;
    g_fb_bar1_size = size;
}

/* Resolve the scanout framebuffer's FB-relative VRAM offset (+ pitch/dims) so the
 * GL backend can map it into a GPU VA and present on the GPU. Returns 1 on
 * success, 0 if the FB isn't up or the console FB isn't inside the BAR1 window. */
int gpuos_gfx_scanout_offset(uint64_t *fb_offset, uint32_t *pitch_bytes, uint32_t *w, uint32_t *h)
{
    if (!G.ok || !g_fb_bar1_base || !G.gop_phys)
        return 0;
    if (G.gop_phys < g_fb_bar1_base || (G.gop_phys - g_fb_bar1_base) >= g_fb_bar1_size)
        return 0; /* console FB is not in the FB BAR (e.g. OVMF low-mem GOP) */
    if (fb_offset)
        *fb_offset = G.gop_phys - g_fb_bar1_base;
    if (pitch_bytes)
        *pitch_bytes = G.gop_pitch_bytes;
    if (w)
        *w = G.gop_w;
    if (h)
        *h = G.gop_h;
    return 1;
}

void gpuos_gfx_set_fb(volatile void *base, uint32_t w, uint32_t h, uint32_t pitch_px)
{
    if (!G.ok)
        return;
    G.fb = (volatile uint32_t *)base;
    G.fb_pitch_px = pitch_px;
    (void)w;
    (void)h; /* render dims stay; blit clips to the back buffer size */
    mark_dirty(0, G.h);
    gpuos_gfx_flush();
}

void gpuos_gfx_enable(int on)
{
    G.enabled = on;
}

static void draw_glyph(unsigned char c, uint32_t px, uint32_t py)
{
    const unsigned char *g = font8x16[c];
    uint32_t s = G.scale;
    for (uint32_t r = 0; r < GLYPH_H; r++)
    {
        unsigned char bits = g[r];
        for (uint32_t sy = 0; sy < s; sy++)
        {
            uint32_t *row = G.back + (uint64_t)(py + r * s + sy) * G.w + px;
            for (uint32_t b = 0; b < GLYPH_W; b++)
            {
                uint32_t col = (bits & (0x80 >> b)) ? FG : BG;
                for (uint32_t sx = 0; sx < s; sx++)
                    row[b * s + sx] = col;
            }
        }
    }
}

static void scroll_one_line(void)
{
    uint32_t line = GLYPH_H * G.scale;
    uint64_t rowpx = (uint64_t)G.w;
    /* shift up by one glyph row */
    uint64_t move = (uint64_t)(G.h - line) * rowpx;
    for (uint64_t i = 0; i < move; i++)
        G.back[i] = G.back[i + line * rowpx];
    /* clear last glyph row */
    for (uint64_t i = move; i < (uint64_t)G.h * rowpx; i++)
        G.back[i] = BG;
    mark_dirty(0, G.h);
}

void gpuos_gfx_putc(char ch)
{
    if (!G.ok)
        return;
    unsigned char c = (unsigned char)ch;
    if (c == '\r')
    {
        G.cx = 0;
        return;
    }
    if (c == '\b')
    {
        if (G.cx > 0)
        {
            G.cx--;
            uint32_t px = G.cx * GLYPH_W * G.scale, py = G.cy * GLYPH_H * G.scale;
            draw_glyph(' ', px, py);
            mark_dirty(py, py + GLYPH_H * G.scale);
        }
        return;
    }
    if (c == '\n')
    {
        G.cx = 0;
        G.cy++;
    }
    else if (c == '\t')
    {
        G.cx = (G.cx + 4) & ~3u;
    }
    else
    {
        if (G.cx >= G.cols)
        {
            G.cx = 0;
            G.cy++;
        }
        if (G.cy >= G.rows)
        {
            scroll_one_line();
            G.cy = G.rows - 1;
        }
        uint32_t px = G.cx * GLYPH_W * G.scale, py = G.cy * GLYPH_H * G.scale;
        draw_glyph(c, px, py);
        mark_dirty(py, py + GLYPH_H * G.scale);
        G.cx++;
        return;
    }
    if (G.cy >= G.rows)
    {
        scroll_one_line();
        G.cy = G.rows - 1;
    }
}

void gpuos_gfx_puts(const char *s)
{
    if (!G.ok || !s)
        return;
    for (; *s; s++)
        gpuos_gfx_putc(*s);
}

void gpuos_gfx_flush(void)
{
    if (!G.ok || !G.enabled || !G.fb)
        return;
    if (G.dirty_y1 <= G.dirty_y0)
        return;
    uint32_t y0 = G.dirty_y0, y1 = G.dirty_y1 > G.h ? G.h : G.dirty_y1;
    for (uint32_t y = y0; y < y1; y++)
    {
        int dy = (int)y + GFX_V_OFFSET; /* per-monitor vertical nudge */
        if (dy < 0 || (uint32_t)dy >= G.h)
            continue;
        volatile uint32_t *dst = G.fb + (uint64_t)dy * G.fb_pitch_px;
        uint32_t *src = G.back + (uint64_t)y * G.w;
        for (uint32_t x = 0; x < G.w; x++)
            dst[x] = src[x];
    }
    G.dirty_y0 = G.h;
    G.dirty_y1 = 0;
}
