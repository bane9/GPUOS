/* GPUOS: support symbols for the driver layer.
 *
 * - gpuos_stub_trace: hook invoked by generated stubs when hit at runtime, so
 *   we can see which "not yet implemented" path the bring-up actually reaches.
 * - out_string: the RM core's low-level console output primitive.
 * - nvidia_caps_root: root of the device-caps tree (data symbol).
 *
 * The console sink is provided by GPUOS at integration time via the weak
 * gpuos_console_puts hook; until then these are safely inert.
 */

/* Weak so GPUOS can override with a real console writer; default: no-op. */
__attribute__((weak)) void gpuos_console_puts(const char *s)
{
    (void)s;
}

/* Serial-only sink (GPUOS overrides); default no-op. Stub traces go here so they
 * stay in the serial log but don't spam the VGA text console. */
__attribute__((weak)) void gpuos_serial_puts(const char *s)
{
    (void)s;
}

void gpuos_stub_trace(const char *name)
{
    gpuos_serial_puts("[gpuos][stub] ");
    gpuos_serial_puts(name);
    gpuos_serial_puts("\n");
}

void out_string(const char *str)
{
    gpuos_console_puts(str);
}

/* Root of the nv-cap filesystem-like tree; unused until caps are implemented. */
void *nvidia_caps_root = (void *)0;
