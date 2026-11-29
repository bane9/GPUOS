/* GPUOS CPU exception handling.
 *
 * Installs an IDT covering vectors 0..31 so a CPU fault (e.g. #GP/#PF while
 * bringing up the driver) prints its vector, error code, faulting RIP, CR2 and
 * register state over COM2 instead of silently hanging/resetting. Output is raw
 * port I/O only — no firmware calls — so it is safe from fault context.
 */
#include <efi.h>
#include <efilib.h>

typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;

/* Frame as laid out by gpuos_traps_asm.S (low -> high addresses). */
struct gpuos_trap_frame
{
    u64 r15, r14, r13, r12, r11, r10, r9, r8;
    u64 rbp, rdi, rsi, rdx, rcx, rbx, rax;
    u64 vec, errcode;
    u64 rip, cs, rflags, rsp, ss;
};

/* --- raw COM2 output (no firmware) --------------------------------------- */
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
static void sputc(char c)
{
    if (c == '\n')
        sputc('\r');
    while ((i8(COM2 + 5) & 0x20) == 0)
    {
    }
    o8(COM2, (u8)c);
}
static void sputs(const char *s)
{
    while (*s)
        sputc(*s++);
}
static void sputhex(u64 v)
{
    static const char d[] = "0123456789abcdef";
    int i;
    sputs("0x");
    for (i = 60; i >= 0; i -= 4)
        sputc(d[(v >> i) & 0xF]);
}

static const char *vec_name(u64 v)
{
    switch (v)
    {
    case 0:
        return "#DE divide-error";
    case 1:
        return "#DB debug";
    case 2:
        return "NMI";
    case 3:
        return "#BP breakpoint";
    case 4:
        return "#OF overflow";
    case 5:
        return "#BR bound-range";
    case 6:
        return "#UD invalid-opcode";
    case 7:
        return "#NM device-not-available";
    case 8:
        return "#DF DOUBLE FAULT";
    case 10:
        return "#TS invalid-TSS";
    case 11:
        return "#NP segment-not-present";
    case 12:
        return "#SS stack-fault";
    case 13:
        return "#GP general-protection";
    case 14:
        return "#PF page-fault";
    case 16:
        return "#MF x87-fp";
    case 17:
        return "#AC alignment-check";
    case 18:
        return "#MC machine-check";
    case 19:
        return "#XM simd-fp";
    default:
        return "(reserved)";
    }
}

void gpuos_trap_handler(struct gpuos_trap_frame *f)
{
    u64 cr2;
    __asm__ __volatile__("mov %%cr2, %0" : "=r"(cr2));

    sputs("\n\n*** GPUOS CPU EXCEPTION ***\n  vector  = ");
    sputhex(f->vec);
    sputc(' ');
    sputs(vec_name(f->vec));
    sputs("\n  errcode = ");
    sputhex(f->errcode);
    sputs("\n  rip     = ");
    sputhex(f->rip);
    sputs("\n  cs      = ");
    sputhex(f->cs);
    sputs("\n  rflags  = ");
    sputhex(f->rflags);
    sputs("\n  rsp     = ");
    sputhex(f->rsp);
    sputs("\n  cr2     = ");
    sputhex(cr2);
    sputs("\n  rax=");
    sputhex(f->rax);
    sputs(" rbx=");
    sputhex(f->rbx);
    sputs("\n  rcx=");
    sputhex(f->rcx);
    sputs(" rdx=");
    sputhex(f->rdx);
    sputs("\n  rsi=");
    sputhex(f->rsi);
    sputs(" rdi=");
    sputhex(f->rdi);
    sputs("\n  rbp=");
    sputhex(f->rbp);
    sputs(" r8 =");
    sputhex(f->r8);
    sputs("\n  r9 =");
    sputhex(f->r9);
    sputs(" r10=");
    sputhex(f->r10);
    sputs("\n  r11=");
    sputhex(f->r11);
    sputs(" r12=");
    sputhex(f->r12);
    sputs("\n*** halted ***\n");
    /* asm stub halts after we return. */
}

/* --- IDT setup ----------------------------------------------------------- */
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

/* Stubs from gpuos_traps_asm.S. Semicolons live at the call sites so each is a
 * complete statement (keeps clang-format stable). */
/* clang-format off */
#define S(n) extern void isr_##n(void)
S(0);  S(1);  S(2);  S(3);  S(4);  S(5);  S(6);  S(7);
S(8);  S(9);  S(10); S(11); S(12); S(13); S(14); S(15);
S(16); S(17); S(18); S(19); S(20); S(21); S(22); S(23);
S(24); S(25); S(26); S(27); S(28); S(29); S(30); S(31);
#undef S
/* clang-format on */

static void set_gate(struct idt_entry *idt, int v, void (*fn)(void), u16 sel)
{
    u64 a = (u64)(UINTN)fn;
    idt[v].off_low = (u16)(a & 0xFFFF);
    idt[v].selector = sel;
    idt[v].ist = 0;
    idt[v].type_attr = 0x8E; /* present, DPL0, 64-bit interrupt gate */
    idt[v].off_mid = (u16)((a >> 16) & 0xFFFF);
    idt[v].off_high = (u32)(a >> 32);
    idt[v].zero = 0;
}

/* Patch vectors 0..31 IN PLACE in UEFI's existing IDT, so the firmware's
 * timer/IRQ gates (vectors >= 32) keep working. */
void gpuos_install_traps(void)
{
    struct idt_ptr idtr;
    struct idt_entry *idt;
    u16 cs;
    void (*stubs[32])(void) = {isr_0,  isr_1,  isr_2,  isr_3,  isr_4,  isr_5,  isr_6,  isr_7,
                               isr_8,  isr_9,  isr_10, isr_11, isr_12, isr_13, isr_14, isr_15,
                               isr_16, isr_17, isr_18, isr_19, isr_20, isr_21, isr_22, isr_23,
                               isr_24, isr_25, isr_26, isr_27, isr_28, isr_29, isr_30, isr_31};
    int v;

    __asm__ __volatile__("sidt %0" : "=m"(idtr)); /* current UEFI IDT */
    idt = (struct idt_entry *)(UINTN)idtr.base;
    __asm__ __volatile__("mov %%cs, %0" : "=r"(cs)); /* reuse UEFI's flat CS */
    for (v = 0; v < 32; v++)
        set_gate(idt, v, stubs[v], cs);

    sputs("[gpuos] trap handlers installed into UEFI IDT @ ");
    sputhex(idtr.base);
    sputs(" (limit ");
    sputhex(idtr.limit);
    sputs(")\n");
}
