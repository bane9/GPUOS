/* GPUOS: os_* CPU / thread / debug services. Single-CPU, no preemption yet. */
#include "gpuos_host.h"
#include "os-interface.h"

NvU32 os_get_cpu_count(void)
{
    return 1;
}
NvU32 os_get_cpu_number(void)
{
    return 0;
}
NvBool os_is_isr(void)
{
    return gpuos_in_isr() ? NV_TRUE : NV_FALSE;
}

NV_STATUS os_get_current_thread(NvU64 *threadId)
{
    if (threadId)
    {
        /* Distinct id in ISR context so the RM's lock ownership checks don't
         * mistake the interrupt handler for the main thread (which would let it
         * reenter a lock the main thread holds). */
        *threadId = gpuos_in_isr() ? 0xFFFFFFFFULL : 1;
    }
    return NV_OK;
}

NvU32 os_get_current_process(void)
{
    return 0;
}

NV_STATUS os_schedule(void)
{
    return NV_OK;
} /* nothing else to run */

/* Cache maintenance. We are ring 0 under UEFI, so these privileged ops are
 * legal and give the RM the coherency guarantees it expects around DMA. */
NV_STATUS os_flush_cpu_cache_all(void)
{
    __asm__ __volatile__("wbinvd" ::: "memory");
    return NV_OK;
}

void os_flush_cpu_write_combine_buffer(void)
{
    __asm__ __volatile__("sfence" ::: "memory");
}

void os_dbg_init(void)
{
}
void os_dbg_set_level(NvU32 lvl)
{
    (void)lvl;
}
void os_dump_stack(void)
{
}

void os_bug_check(NvU32 code, const char *msg)
{
    gpuos_console_puts("[gpuos] os_bug_check: ");
    gpuos_console_puts(msg ? msg : "(no message)");
    gpuos_console_puts("\n");
    for (;;)
        __asm__ __volatile__("cli; hlt");
}

/* Weak PRNG seeded from the TSC — NOT cryptographic. Adequate for the RM's
 * non-security uses (handle salting, etc.) during bring-up. */
NV_STATUS os_get_random_bytes(NvU8 *bytes, NvU16 numBytes)
{
    static NvU64 state = 0;
    NvU16 i;
    if (state == 0)
        __asm__ __volatile__("rdtsc" : "=A"(state));
    for (i = 0; i < numBytes; i++)
    {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        bytes[i] = (NvU8)(state >> 33);
    }
    return NV_OK;
}
