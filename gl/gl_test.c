/* Standalone test of the GPUOS GL backend: drive it through qgl* (like ref_gl
 * does) to draw a textured perspective quad + a 2D overlay, then dump gl_out.ppm. */
#include "glrast.h"
#include <GL/gl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/* qgl pointers we call (declared by ref_gl/qgl.h; defined in glrast via the .inc). */
typedef int qboolean;
#include "/home/bane/Projects/quake2generic/ref_gl/qgl.h"

int QGL_Init(const char *);
int GLimp_SetMode(int *, int *, int, int);
void GLimp_EndFrame(void);

static uint8_t *readfile(const char *p, size_t *n)
{
    FILE *f = fopen(p, "rb");
    if (!f)
        return 0;
    fseek(f, 0, SEEK_END);
    long m = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *b = malloc(m);
    if (fread(b, 1, m, f) != (size_t)m)
    {
        free(b);
        fclose(f);
        return 0;
    }
    fclose(f);
    *n = m;
    return b;
}

static void present(const uint32_t *fb, int w, int h)
{
    FILE *f = fopen("gl_out.ppm", "wb");
    fprintf(f, "P6\n%d %d\n255\n", w, h);
    for (int i = 0; i < w * h; i++)
    {
        uint32_t c = fb[i];
        unsigned char rgb[3] = {(c >> 16) & 0xff, (c >> 8) & 0xff, c & 0xff};
        fwrite(rgb, 1, 3, f);
    }
    fclose(f);
    printf("wrote gl_out.ppm (%dx%d)\n", w, h);
}

int main(void)
{
    size_t clen;
    uint8_t *cubin = readfile("llm/kernels/raster.cubin", &clen);
    if (!cubin)
    {
        fprintf(stderr, "need llm/kernels/raster.cubin (run from GPUOS/)\n");
        return 1;
    }
    glrast_set_cubin(cubin, clen);
    if (glrast_gpu_init())
        return 1;
    QGL_Init(0);
    glrast_set_present(present);
    int w = 320, h = 240;
    GLimp_SetMode(&w, &h, 0, 0);

    /* checkerboard texture */
    GLuint tex;
    qglGenTextures(1, &tex);
    qglBindTexture(GL_TEXTURE_2D, tex);
    static unsigned char img[64 * 64 * 4];
    for (int y = 0; y < 64; y++)
        for (int x = 0; x < 64; x++)
        {
            int c = ((x ^ y) & 8) ? 1 : 0;
            unsigned char *p = &img[(y * 64 + x) * 4];
            p[0] = c ? 240 : 40;
            p[1] = c ? 200 : 60;
            p[2] = c ? 40 : 200;
            p[3] = 255;
        }
    qglTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 64, 64, 0, GL_RGBA, GL_UNSIGNED_BYTE, img);

    qglClearColor(0.07f, 0.07f, 0.1f, 1);
    qglClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    /* perspective textured quad, tilted */
    qglMatrixMode(GL_PROJECTION);
    qglLoadIdentity();
    qglFrustum(-1, 1, -0.75, 0.75, 1, 100);
    qglMatrixMode(GL_MODELVIEW);
    qglLoadIdentity();
    qglTranslatef(0, 0, -2.5f);
    qglRotatef(55, 1, 0, 0);

    qglEnable(GL_DEPTH_TEST);
    qglEnable(GL_TEXTURE_2D);
    qglColor4f(1, 1, 1, 1);
    qglBegin(GL_QUADS);
    qglTexCoord2f(0, 0);
    qglVertex3f(-1.5f, -1.5f, 0);
    qglTexCoord2f(3, 0);
    qglVertex3f(1.5f, -1.5f, 0);
    qglTexCoord2f(3, 3);
    qglVertex3f(1.5f, 1.5f, 0);
    qglTexCoord2f(0, 3);
    qglVertex3f(-1.5f, 1.5f, 0);
    qglEnd();

    /* 2D overlay: a translucent green bar (like HUD), ortho, blended */
    qglMatrixMode(GL_PROJECTION);
    qglLoadIdentity();
    qglOrtho(0, w, h, 0, -1, 1);
    qglMatrixMode(GL_MODELVIEW);
    qglLoadIdentity();
    qglDisable(GL_DEPTH_TEST);
    qglDisable(GL_TEXTURE_2D);
    qglEnable(GL_BLEND);
    qglBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    qglColor4f(0.2f, 1, 0.2f, 0.5f);
    qglBegin(GL_QUADS);
    qglVertex2f(20, 20);
    qglVertex2f(300, 20);
    qglVertex2f(300, 50);
    qglVertex2f(20, 50);
    qglEnd();
    qglDisable(GL_BLEND);

    GLimp_EndFrame();
    return 0;
}
