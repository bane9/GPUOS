#ifndef GPUOS_SHIM_STDIO_H
#define GPUOS_SHIM_STDIO_H
#include <stdarg.h>
#include <stddef.h>
int snprintf(char *buf, size_t n, const char *fmt, ...);
/* fprintf(stderr, ...) in the engine is only for error logs; route to console. */
typedef struct _gpuos_FILE gpuos_FILE;
extern gpuos_FILE *const gpuos_stderr;
#define stderr gpuos_stderr
int fprintf(gpuos_FILE *f, const char *fmt, ...);
#endif
