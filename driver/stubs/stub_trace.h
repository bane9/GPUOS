#ifndef GPUOS_STUB_TRACE_H
#define GPUOS_STUB_TRACE_H
/* Minimal trace hook for unimplemented stubs. Defined in stub_support.c.
 * Lets us see at runtime if a "never called" stub is actually hit during
 * bring-up, so we know exactly what to implement next. */
void gpuos_stub_trace(const char *name);
#define STUB_TRACE(n) gpuos_stub_trace(n)
#endif
