/* GPUOS: os_registry_init — seed the RM's in-core registry.
 *
 * The RM keeps a key/value registry (normally fed from Linux module params and
 * a parameter table). GPUOS has no module params yet, so the job reduces to
 * initializing cleanly and writing any entries present in nv_parms[] (currently
 * empty). Mirrors kernel-open/nvidia/os-registry.c minus the module-param
 * plumbing. Returning NV_OK lets RmInitRegistry succeed.
 */
#include "gpuos_host.h"
#include "nv.h"
#include "os/os.h"

extern NV_STATUS rm_write_registry_dword(nvidia_stack_t *, nv_state_t *, const char *, NvU32);
extern NvBool rm_is_altstack_in_use(void);
extern nv_parm_t nv_parms[]; /* defined in stubs/stubs_manual.c */

NV_STATUS os_registry_init(void)
{
    nv_parm_t *entry;
    unsigned int i;
    nvidia_stack_t *sp = NULL;

    /* Only the altstack build needs a real stack context; ours doesn't, but
     * allocate one if the core says so, matching the Linux glue. */
    if (rm_is_altstack_in_use())
    {
        sp = gpuos_alloc(sizeof(*sp));
        if (!sp)
            return NV_ERR_NO_MEMORY;
        for (i = 0; i < sizeof(*sp); i++)
            ((char *)sp)[i] = 0;
        sp->size = sizeof(sp->stack);
        sp->top = sp->stack + sp->size;
    }

    for (i = 0; (entry = &nv_parms[i])->name != NULL; i++)
        rm_write_registry_dword(sp, NULL, entry->name, *entry->data);

    if (sp)
        gpuos_free(sp);

    return NV_OK;
}
