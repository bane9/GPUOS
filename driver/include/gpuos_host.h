/* GPUOS host-services interface.
 *
 * The NVIDIA driver layer (os_*) is compiled as pure SysV-ABI freestanding
 * code and must not touch UEFI directly (UEFI is MS-ABI). Instead it calls
 * these plain-C hooks, which GPUOS implements (src/gpuos_host.c) on top of
 * gnu-efi / UEFI Boot Services for now, and on top of our own paging/heap
 * after ExitBootServices later. Swapping the backend never touches the driver.
 *
 * All functions are ordinary SysV ABI. Resolved at the final EFI link.
 */
#ifndef GPUOS_HOST_H
#define GPUOS_HOST_H

typedef unsigned long gpuos_size_t;
typedef unsigned long long gpuos_u64;

/* --- console ------------------------------------------------------------- */
void gpuos_console_puts(const char *s); /* weak default: no-op */

/* --- memory -------------------------------------------------------------- */
/* General pool allocation (driver structs). Not necessarily page aligned. */
void *gpuos_alloc(gpuos_size_t size);
void gpuos_free(void *ptr);
/* Page-aligned, physically-contiguous pages (DMA-capable). Returns virtual
 * address (identity-mapped under Boot Services) or 0. */
void *gpuos_alloc_pages(gpuos_size_t npages);
void gpuos_free_pages(void *ptr, gpuos_size_t npages);
/* Virtual<->physical. Identity under Boot Services. */
gpuos_u64 gpuos_virt_to_phys(void *va);
void *gpuos_phys_to_virt(gpuos_u64 pa);

/* --- time ---------------------------------------------------------------- */
gpuos_u64 gpuos_time_ns(void); /* monotonic nanoseconds */
void gpuos_stall_us(gpuos_u64 us);

/* --- interrupts ---------------------------------------------------------- */
/* Install an IDT handler for a device interrupt; handler(arg) runs on each
 * delivery (LAPIC EOI sent automatically after). Returns the interrupt vector
 * to program into the device's MSI, or -1 on failure. */
int gpuos_irq_register(void (*handler)(void *), void *arg);
/* BSP local-APIC id, for the MSI message destination. */
unsigned int gpuos_apic_id(void);
/* Non-zero while executing inside the device interrupt handler. Lets os_is_isr
 * / os_get_current_thread report ISR context so the RM defers instead of
 * reentering locks held by the main thread. */
unsigned int gpuos_in_isr(void);

#endif /* GPUOS_HOST_H */
