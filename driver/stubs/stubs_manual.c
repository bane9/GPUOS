/* GPUOS: hand-written stubs for symbols the generator can't parse
 * (varargs, globals, headerless decls). Same include env as stubs_nv.c. */
#include "nv.h"
#include "os/os.h"
#include "stub_trace.h"

/* Registry parameter table: an empty table (zeroed sentinel = end of list). */
nv_parm_t nv_parms[] = {{0}};

/* nv_printf / nv_dev_vprintf are implemented for real in os/os_print.c. */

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
