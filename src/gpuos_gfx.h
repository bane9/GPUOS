/* GPUOS graphics console: software 8x16 text renderer into a RAM back buffer,
 * blitted to whatever framebuffer is currently active.
 *
 * Dual framebuffer: pre-GSP the target is the UEFI GOP framebuffer; once the RM
 * owns the GPU, the target is switched (gpuos_gfx_set_fb) to the console
 * framebuffer the RM preserves (see os_is_efi_enabled / nv_get_screen_info).
 */
#ifndef GPUOS_GFX_H
#define GPUOS_GFX_H
#include <stdint.h>

/* Locate the UEFI GOP, allocate the back buffer, set it as the blit target.
 * No-op (gpuos_gfx_available()==0) if no GOP is present. */
void gpuos_gfx_init(void);
int gpuos_gfx_available(void);

/* Text output into the back buffer (does not blit). */
void gpuos_gfx_putc(char c);
void gpuos_gfx_puts(const char *s);

/* Blit the dirty region of the back buffer to the active framebuffer. */
void gpuos_gfx_flush(void);

/* Report the active GOP framebuffer (pre-GSP), for feeding nv_get_screen_info.
 * Returns 1 if a framebuffer is known. depth = bits/pixel, pitch in bytes. */
int gpuos_gfx_get_fb(uint64_t *phys, uint32_t *w, uint32_t *h, uint32_t *depth,
                     uint32_t *pitch_bytes, uint64_t *size);

/* Switch the blit target (post-GSP: the RM-preserved console FB). `base` must be
 * a CPU-writable pointer to the framebuffer (already mapped). pitch_px in pixels. */
void gpuos_gfx_set_fb(volatile void *base, uint32_t w, uint32_t h, uint32_t pitch_px);

/* Gate blits (e.g. while the old FB mapping is invalid mid-GSP-transition). */
void gpuos_gfx_enable(int on);

#endif /* GPUOS_GFX_H */
