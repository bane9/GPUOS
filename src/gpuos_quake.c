/* GPUOS app launcher: Quake 2 (software renderer, ring 0, post-RM).
 *
 * quake2_main() is provided by quake2.o, the relocatable object built from
 * ../quake2generic (Makefile-uefi). It renders into the GPU console framebuffer
 * (gpuos_gfx) and takes keyboard/mouse from the GPUOS input HAL (gpuos_poll_*).
 *
 * This file is linked only in the Quake image (make APP=quake). When present it
 * defines gpuos_run_quake, which gpuos_device.c prefers over gpuos_run_llm via a
 * weak reference; in the default LLM image it is absent and the LLM runs.
 */
extern int quake2_main(int argc, char **argv);
extern void gpuos_console_puts(const char *s);
extern void gpuos_gfx_enable(int on);

int gpuos_run_quake(void)
{
    char *argv[] = {"quake2", 0};
    gpuos_console_puts("\n=== GPUOS: Quake 2 — software renderer on the GPU (ring 0) ===\n");
    /* Quake owns the framebuffer now. Disable the GPUOS text console so its
     * per-print full-screen blit doesn't erase Quake's rendered frame; console
     * output still goes to the serial log. gpuos_gfx_get_fb keeps working (it
     * depends on G.ok, not the enable flag), so SWimp_Init still finds the FB. */
    gpuos_gfx_enable(0);
    return quake2_main(1, argv);
}
