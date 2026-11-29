/* GPUOS SMP: multicore via the UEFI MP Services Protocol.
 *
 * Under Boot Services the firmware has already started and parked the APs, and
 * EFI_MP_SERVICES_PROTOCOL lets us run code on them — no hand-rolled INIT/SIPI,
 * per-AP GDT/IDT/stacks, etc. We use it for CPU-side parallel compute (weight
 * dequant, memcpy, elementwise) while the NVIDIA RM stays BSP-only.
 *
 * The parallel-for pattern: dispatch a worker to all APs non-blocking, run the
 * same worker on the BSP, then wait for the APs. Work is claimed via a shared
 * atomic chunk counter, so BSP + APs self-balance with no per-CPU partitioning.
 *
 * APs must NOT call UEFI Boot Services (not MP-safe) or the NVIDIA RM; they do
 * pure computation over disjoint output ranges plus the shared atomic.
 */
#include "../driver/include/gpuos_smp.h"
#include <efi.h>
#include <efilib.h>

/* EFI_MP_SERVICES_PROTOCOL, EFI_AP_PROCEDURE and the GUID come from gnu-efi's
 * <efimp.h> (pulled in by <efi.h>). */

static EFI_MP_SERVICES_PROTOCOL *g_mp;
static UINTN g_ncpu = 1; /* total logical processors (BSP + APs) */
static UINTN g_nenabled = 1;

/* --- init ---------------------------------------------------------------- */
unsigned gpuos_smp_init(void)
{
    EFI_GUID guid = EFI_MP_SERVICES_PROTOCOL_GUID;
    EFI_STATUS s = uefi_call_wrapper(BS->LocateProtocol, 3, &guid, NULL, (void **)&g_mp);
    if (EFI_ERROR(s) || !g_mp)
    {
        g_mp = NULL;
        g_ncpu = g_nenabled = 1;
        return 1;
    }
    uefi_call_wrapper(g_mp->GetNumberOfProcessors, 3, g_mp, &g_ncpu, &g_nenabled);
    if (g_ncpu == 0)
        g_ncpu = 1;
    return (unsigned)g_ncpu;
}

unsigned gpuos_smp_count(void)
{
    return (unsigned)g_ncpu;
}

/* --- parallel-for -------------------------------------------------------- */
struct work
{
    gpuos_work_fn body;
    void *ctx;
    unsigned long count;
    unsigned long grain;
    volatile unsigned long next; /* shared atomic chunk cursor */
};

static void run_worker(struct work *w)
{
    for (;;)
    {
        unsigned long start = __atomic_fetch_add(&w->next, w->grain, __ATOMIC_SEQ_CST);
        unsigned long end;
        if (start >= w->count)
            break;
        end = start + w->grain;
        if (end > w->count)
            end = w->count;
        w->body(w->ctx, start, end);
    }
}

/* EFIAPI trampoline the firmware calls on each AP. */
static EFI_STATUS EFIAPI ap_entry(IN OUT VOID *buf)
{
    run_worker((struct work *)buf);
    return EFI_SUCCESS;
}

void gpuos_parallel_for(unsigned long count, gpuos_work_fn body, void *ctx)
{
    struct work w;
    EFI_EVENT evt = NULL;
    UINTN idx;

    if (count == 0)
        return;

    w.body = body;
    w.ctx = ctx;
    w.count = count;
    /* ~4 chunks per cpu for load balance, min 1. */
    w.grain = count / (g_ncpu * 4);
    if (w.grain == 0)
        w.grain = 1;
    w.next = 0;

    /* No APs (or no MP protocol): just run on the BSP. */
    if (!g_mp || g_ncpu <= 1)
    {
        run_worker(&w);
        return;
    }

    /* Dispatch to all APs non-blocking, then participate on the BSP. */
    if (EFI_ERROR(uefi_call_wrapper(BS->CreateEvent, 5, 0, TPL_NOTIFY, NULL, NULL, &evt)))
        evt = NULL;

    EFI_STATUS s =
        uefi_call_wrapper(g_mp->StartupAllAPs, 7, g_mp, ap_entry, FALSE /* all APs in parallel */,
                          evt, 0 /* no timeout */, &w, NULL);
    /* BSP does its share concurrently with the APs. */
    run_worker(&w);

    if (!EFI_ERROR(s) && evt)
        uefi_call_wrapper(BS->WaitForEvent, 3, 1, &evt, &idx);
    if (evt)
        uefi_call_wrapper(BS->CloseEvent, 1, evt);
}
