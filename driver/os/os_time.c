/* GPUOS: os_* time services, backed by the GPUOS host monotonic clock. */
#include "gpuos_host.h"
#include "os-interface.h"

/* Wall-clock since epoch — we only have a monotonic source for now, so report
 * seconds/usec derived from it. Good enough for the driver's relative timing. */
NV_STATUS os_get_current_time(NvU32 *seconds, NvU32 *useconds)
{
    NvU64 ns = gpuos_time_ns();
    if (seconds)
        *seconds = (NvU32)(ns / 1000000000ULL);
    if (useconds)
        *useconds = (NvU32)((ns / 1000ULL) % 1000000ULL);
    return NV_OK;
}

NV_STATUS os_get_system_time(NvU32 *seconds, NvU32 *useconds)
{
    return os_get_current_time(seconds, useconds);
}

NvU64 os_get_monotonic_time_ns(void)
{
    return gpuos_time_ns();
}

NvU64 os_get_monotonic_time_ns_hr(void)
{
    return gpuos_time_ns();
}

NvU64 os_get_monotonic_tick_resolution_ns(void)
{
    return 1; /* report nanosecond resolution */
}

/* The RM's busy-wait loops poll via os_delay[_us]; poll the GPU interrupt here
 * so it gets serviced in the waiting thread's context (cooperative, no MSI). */
extern void gpuos_poll_isr(void);

NV_STATUS os_delay(NvU32 milliseconds)
{
    gpuos_poll_isr();
    gpuos_stall_us((NvU64)milliseconds * 1000ULL);
    return NV_OK;
}

NV_STATUS os_delay_us(NvU32 microseconds)
{
    gpuos_poll_isr();
    gpuos_stall_us((NvU64)microseconds);
    return NV_OK;
}
