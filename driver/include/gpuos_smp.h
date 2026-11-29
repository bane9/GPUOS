/* GPUOS SMP (multicore) interface — built on the UEFI MP Services Protocol.
 * See src/gpuos_smp.c. APs run pure compute only (no UEFI/RM calls). */
#ifndef GPUOS_SMP_H
#define GPUOS_SMP_H

/* Locate MP Services and count processors. Returns total logical CPUs
 * (1 if MP Services is unavailable). Call once from the BSP after InitializeLib. */
unsigned gpuos_smp_init(void);

/* Total logical processors (BSP + APs). */
unsigned gpuos_smp_count(void);

/* Worker invoked with a half-open sub-range [start,end) of [0,count). Called
 * concurrently across cores; must only touch its own range + atomics. */
typedef void (*gpuos_work_fn)(void *ctx, unsigned long start, unsigned long end);

/* Run `body` over [0,count) across all cores and wait for completion.
 * Work is self-balanced via an atomic chunk cursor. */
void gpuos_parallel_for(unsigned long count, gpuos_work_fn body, void *ctx);

#endif /* GPUOS_SMP_H */
