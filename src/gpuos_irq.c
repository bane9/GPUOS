/* GPUOS device interrupts (MSI): IDT vector + LAPIC EOI.
 *
 * We install one IDT gate for the GPU's MSI vector pointing at the asm stub
 * (gpuos_irq_asm.S), which calls gpuos_irq_dispatch() -> the registered device
 * handler, then EOIs the local APIC. xAPIC only (run QEMU -cpu host,-x2apic),
 * LAPIC MMIO at 0xFEE00000, identity-mapped under Boot Services.
 */
#include "../driver/include/gpuos_host.h"
#include <efi.h>
#include <efilib.h>

typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;

#define GPU_IRQ_VECTOR 0x60
#define LAPIC_BASE 0xFEE00000UL
#define LAPIC_EOI 0x0B0

extern void gpuos_gpu_isr_stub(void);

static void (*g_handler)(void *);
static void *g_handler_arg;
static volatile unsigned int g_in_isr;

unsigned int gpuos_in_isr(void)
{
    return g_in_isr;
}

/* raw COM2 for logging from here (avoid firmware reentrancy) */
#define COM2 0x2F8
static inline void o8(u16 p, u8 v)
{
    __asm__ __volatile__("outb %0,%1" ::"a"(v), "Nd"(p));
}
static inline u8 i8(u16 p)
{
    u8 v;
    __asm__ __volatile__("inb %1,%0" : "=a"(v) : "Nd"(p));
    return v;
}
static void sp2(const char *s)
{
    while (*s)
    {
        if (*s == '\n')
        {
            while ((i8(COM2 + 5) & 0x20) == 0)
            {
            }
            o8(COM2, '\r');
        }
        while ((i8(COM2 + 5) & 0x20) == 0)
        {
        }
        o8(COM2, (u8)*s++);
    }
}

/* Called from the asm stub on each interrupt. */
void gpuos_irq_dispatch(void)
{
    static unsigned long cnt;
    ++cnt;
    if (cnt <= 10)
        sp2("[gpuos] IRQ delivered\n");
    else if ((cnt % 50000) == 0)
        sp2("[gpuos] IRQ storm: 50k more\n");
    g_in_isr++;
    if (g_handler)
        g_handler(g_handler_arg);
    g_in_isr--;
    /* LAPIC EOI (xAPIC MMIO). */
    *(volatile u32 *)(LAPIC_BASE + LAPIC_EOI) = 0;
}

unsigned int gpuos_apic_id(void)
{
    u32 a, b, c, d;
    __asm__ __volatile__("cpuid" : "=a"(a), "=b"(b), "=c"(c), "=d"(d) : "a"(1), "c"(0));
    return (b >> 24) & 0xff;
}

/* --- IDT gate install (reuse UEFI's IDT, like gpuos_traps.c) -------------- */
struct idt_entry
{
    u16 off_low;
    u16 selector;
    u8 ist;
    u8 type_attr;
    u16 off_mid;
    u32 off_high;
    u32 zero;
} __attribute__((packed));

struct idt_ptr
{
    u16 limit;
    u64 base;
} __attribute__((packed));

int gpuos_irq_register(void (*handler)(void *), void *arg)
{
    struct idt_ptr idtr;
    struct idt_entry *idt;
    u64 a = (u64)(UINTN)gpuos_gpu_isr_stub;
    u16 cs;

    g_handler = handler;
    g_handler_arg = arg;

    __asm__ __volatile__("sidt %0" : "=m"(idtr));
    idt = (struct idt_entry *)(UINTN)idtr.base;
    __asm__ __volatile__("mov %%cs, %0" : "=r"(cs));

    idt[GPU_IRQ_VECTOR].off_low = (u16)(a & 0xFFFF);
    idt[GPU_IRQ_VECTOR].selector = cs;
    idt[GPU_IRQ_VECTOR].ist = 0;
    idt[GPU_IRQ_VECTOR].type_attr = 0x8E; /* present, DPL0, interrupt gate */
    idt[GPU_IRQ_VECTOR].off_mid = (u16)((a >> 16) & 0xFFFF);
    idt[GPU_IRQ_VECTOR].off_high = (u32)(a >> 32);
    idt[GPU_IRQ_VECTOR].zero = 0;

    sp2("[gpuos] GPU IRQ vector 0x60 installed\n");
    return GPU_IRQ_VECTOR;
}
