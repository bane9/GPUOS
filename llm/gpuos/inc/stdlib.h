#ifndef GPUOS_SHIM_STDLIB_H
#define GPUOS_SHIM_STDLIB_H
#include <stddef.h>
void *malloc(size_t n);
void *calloc(size_t nmemb, size_t sz);
void free(void *p);
char *getenv(const char *name);
#endif
