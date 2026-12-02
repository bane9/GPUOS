/* GPU 3D graphics via the Ada 3D class (ADA_A, 0xC997).
 *
 * Mirrors nvcompute.c but drives the fixed-function/3D engine instead of the
 * compute QMD path: it pushes 3D-class methods onto the same GPFIFO channel and
 * waits on a report semaphore. Developed host-first against /dev/nvidia* (via
 * nvhal_host) and linked unchanged into GPUOS (via nvhal_gpuos).
 *
 * Phase 0: allocate the 3D object, bind a color render target, and CLEAR it.
 * Later phases add shaders (vertex/fragment), textures, and the GL state map.
 */
#ifndef NVGFX_H
#define NVGFX_H

#include "nvchan.h"
#include "nvmem.h"
#include "nvrm.h"
#include <stdint.h>

/* Ada 3D class. Pass to nvchan_open_cls() so the channel allocates it as the
 * graphics object before scheduling (it can't be added afterward). */
#define NVGFX_3D_CLASS 0xC997 /* ADA_A */

typedef struct
{
    nvchan_t *ch;
    nvrm_t *rm;
    uint32_t obj; /* ADA_A 3D object handle */

    nvbuf_t pb;  /* method push buffer (CPU-mapped VRAM) */
    nvbuf_t sem; /* completion report semaphore (CPU-mapped) */
    uint32_t sem_val;

    nvbuf_t rt; /* color render target (block-linear A8R8G8B8, CPU-mapped) */
    uint32_t rt_w, rt_h;
    int obj_set; /* SET_OBJECT emitted once */
} nvgfx_t;

/* Allocate the 3D object on ch, plus a push buffer, semaphore, and a w*h
 * color render target. Returns 0 on success. */
int nvgfx_init(nvchan_t *ch, nvgfx_t *g, uint32_t w, uint32_t h);

/* Phase 0: clear the render target to (r,g,b,a) in [0,1]. Blocks until done. */
int nvgfx_clear(nvgfx_t *g, float r, float gg, float b, float a);

void nvgfx_free(nvgfx_t *g);

#endif
