/* GPUOS GL backend: a minimal fixed-function GL 1.1 implementation that renders
 * through the compute rasterizer (llm/kernels/raster.cu via nvcompute). Quake 2's
 * ref_gl drives it through the qgl* function pointers (bound by QGL_Init) and the
 * GLimp_* window interface. Host-first (render to a framebuffer we can read back);
 * links unchanged into GPUOS. */
#ifndef GLRAST_H
#define GLRAST_H

#include <stdint.h>

/* Provide the rasterizer cubin (raster.cu compiled) before glrast_gpu_init. */
void glrast_set_cubin(const uint8_t *cubin, unsigned long len);

/* Bring up / tear down the GPU + kernels. Returns 0 on success. */
int glrast_gpu_init(void);
void glrast_gpu_shutdown(void);

/* Current framebuffer (after GLimp_EndFrame resolves it): 0xAARRGGBB, top-down. */
const uint32_t *glrast_framebuffer(int *w, int *h);

/* Present hook: called by GLimp_EndFrame with the resolved framebuffer. The host
 * test sets this to dump a PPM; GPUOS sets it to blit to the console FB. */
typedef void (*glrast_present_fn)(const uint32_t *fb, int w, int h);
void glrast_set_present(glrast_present_fn fn);

/* Pin the render resolution (overrides gl_mode in GLimp_SetMode). GPUOS calls
 * this with the native console framebuffer size so Quake renders at native res.
 * 0,0 clears the override (back to the gl_mode table). */
void glrast_force_size(int w, int h);

/* Enable GPU-side present: the display scanout's stride (pixels) and total byte
 * size. glrast maps the console surface to a GPU VA and the per-frame present
 * becomes a GPU write straight to the scanout (no CPU framebuffer blit). Set
 * before the first EndFrame; if the mapping fails glrast uses the present hook. */
void glrast_set_scanout(int pitch_px, uint64_t size_bytes);

#endif
