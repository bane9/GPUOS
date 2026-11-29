/* GPUOS: GPU interrupt wiring (MSI -> rm_isr).
 *
 * Enables MSI on the GPU (programs its PCI MSI capability to deliver to the
 * vector GPUOS gives us), and routes each delivery into the RM's ISR entry.
 * This is what the RM's interrupt sanity test (osVerifySystemEnvironment)
 * needs to pass, and the foundation for all async GPU work.
 */
#include "gpuos_host.h"
#include "nv.h"
#include "os/os.h"

extern NvBool rm_isr(nvidia_stack_t *, nv_state_t *, NvU32 *);
extern void rm_isr_bh_unlocked(nvidia_stack_t *, nv_state_t *);
extern int nv_printf(unsigned int level, const char *fmt, ...);

static nvidia_stack_t *g_isr_sp;
static nv_state_t *g_isr_nv;

/* raw COM2 marker (safe in interrupt context — no firmware calls) */
static inline void isr_mark(char c)
{
    unsigned char s;
    do
    {
        __asm__ __volatile__("inb %1,%0" : "=a"(s) : "Nd"((unsigned short)0x2FD));
    } while (!(s & 0x20));
    __asm__ __volatile__("outb %0,%1" ::"a"((unsigned char)c), "Nd"((unsigned short)0x2F8));
}

/* Top-half: called from the IDT dispatcher on every GPU MSI. */
static volatile unsigned long g_isr_count;
static void gpuos_gpu_isr(void *arg)
{
    NvU32 need_bh = 0;
    nv_state_t *nv = (nv_state_t *)arg;
    unsigned long n = ++g_isr_count;
    if (n <= 5)
        isr_mark('I');
    else if (n == 1000)
        isr_mark('S'); /* storm indicator */
    (void)rm_isr(g_isr_sp, nv, &need_bh);
    if (need_bh)
        rm_isr_bh_unlocked(g_isr_sp, nv);
}

/* Find a PCI capability by id in the capability list. Returns cfg offset or 0. */
static NvU8 pci_find_cap(void *h, NvU8 cap_id)
{
    NvU16 status = 0;
    NvU8 ptr = 0, id = 0;
    int guard = 48;

    os_pci_read_word(h, 0x06, &status); /* PCI status: bit4 = cap list */
    if (!(status & 0x10))
        return 0;
    os_pci_read_byte(h, 0x34, &ptr); /* cap pointer */
    while (ptr && guard--)
    {
        ptr &= ~0x3u;
        os_pci_read_byte(h, ptr, &id);
        if (id == cap_id)
            return ptr;
        os_pci_read_byte(h, ptr + 1, &ptr);
    }
    return 0;
}

/* Enable MSI on the GPU and hook it to rm_isr. Must run before rm_init_adapter
 * (which runs the interrupt sanity test). */
int gpuos_gpu_enable_msi(void *h, nvidia_stack_t *sp, nv_state_t *nv)
{
    NvU8 cap;
    NvU16 ctrl = 0;
    int vector;
    unsigned apic;
    NvU32 addr_lo;

    /* Dedicated stack for ISR context. */
    g_isr_sp = sp;
    g_isr_nv = nv;

    cap = pci_find_cap(h, 0x05 /* MSI */);
    if (!cap)
    {
        nv_printf(0, "[gpuos] MSI: no MSI capability found\n");
        return -1;
    }

    vector = gpuos_irq_register(gpuos_gpu_isr, nv);
    if (vector < 0)
    {
        nv_printf(0, "[gpuos] MSI: irq register failed\n");
        return -1;
    }
    apic = gpuos_apic_id();
    addr_lo = 0xFEE00000u | (apic << 12); /* physical dest, fixed delivery */

    os_pci_read_word(h, cap + 0x02, &ctrl); /* message control */
    /* Program address + data. 64-bit-capable (bit7) shifts the data field. */
    os_pci_write_dword(h, cap + 0x04, addr_lo);
    if (ctrl & 0x0080)
    {                                                    /* 64-bit address capable */
        os_pci_write_dword(h, cap + 0x08, 0);            /* addr hi */
        os_pci_write_word(h, cap + 0x0C, (NvU16)vector); /* data */
    }
    else
    {
        os_pci_write_word(h, cap + 0x08, (NvU16)vector); /* data */
    }
    /* MME = 0 (one vector), MSI Enable = 1. Clear MME field (bits 6:4). */
    ctrl = (NvU16)((ctrl & ~0x0070u) | 0x0001u);
    os_pci_write_word(h, cap + 0x02, ctrl);

    nv->flags |= NV_FLAG_USES_MSI;
    nv->interrupt_line = (NvU32)vector;

    nv_printf(0, "[gpuos] MSI enabled: cap@0x%x vector 0x%x apic %u addr 0x%x\n", cap, vector, apic,
              addr_lo);
    return 0;
}
