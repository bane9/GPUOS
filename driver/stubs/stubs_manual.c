/* GPUOS: hand-written stubs for symbols the generator can't parse
 * (varargs, globals, headerless decls). Same include env as stubs_nv.c. */
#include "nv.h"
#include "os/os.h"
#include "stub_trace.h"

/* Registry parameter table: an empty table (zeroed sentinel = end of list). */
nv_parm_t nv_parms[] = {{0}};

/* Console/printf plumbing — real routing comes with the console (see os_print.c).
 * Kept as no-ops so the link is clean and early bring-up doesn't fault. */
int nv_printf(NvU32 debuglevel, const char *printf_format, ...)
{
    (void)debuglevel;
    (void)printf_format;
    return 0;
}

int nv_dev_vprintf(struct nv_state_t *nv, NV_LOG_LEVEL level, const char *format, va_list ap)
{
    (void)nv;
    (void)level;
    (void)format;
    (void)ap;
    return 0;
}

NvU32 nv_get_dev_minor(nv_state_t *nv)
{
    (void)nv;
    STUB_TRACE("nv_get_dev_minor");
    return 0;
}

void *os_cgroup_for_pid(int pid, void *pidInfo, int impl)
{
    (void)pid;
    (void)pidInfo;
    (void)impl;
    return (void *)0;
}

/* UVM power-management hooks — success no-op until PM is implemented. */
NV_STATUS nv_uvm_suspend(void)
{
    STUB_TRACE("nv_uvm_suspend");
    return NV_OK;
}
NV_STATUS nv_uvm_resume(void)
{
    STUB_TRACE("nv_uvm_resume");
    return NV_OK;
}
