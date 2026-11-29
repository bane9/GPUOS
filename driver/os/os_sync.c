/* GPUOS: os_* synchronization services.
 *
 * GPUOS is single-CPU and non-preemptive during RM calls for now, so locks are
 * minimal: spinlocks toggle interrupts (to be safe against a future ISR);
 * mutexes/semaphores are uncontended and succeed immediately. These gain real
 * teeth once GPUOS has SMP / preemption / interrupt handlers.
 */
#include "gpuos_host.h"
#include "os-interface.h"

static inline NvU64 irq_save_disable(void)
{
    NvU64 flags;
    __asm__ __volatile__("pushfq; pop %0; cli" : "=r"(flags)::"memory");
    return flags;
}
static inline void irq_restore(NvU64 flags)
{
    __asm__ __volatile__("push %0; popfq" ::"r"(flags) : "memory", "cc");
}

/* A lock handle just needs to be a unique non-NULL pointer. */
static void *alloc_handle(void)
{
    void *h = gpuos_alloc(sizeof(NvU64));
    return h;
}

/* --- spinlocks ----------------------------------------------------------- */
NV_STATUS os_alloc_spinlock(void **ppSpinlock)
{
    if (!ppSpinlock)
        return NV_ERR_INVALID_ARGUMENT;
    *ppSpinlock = alloc_handle();
    return *ppSpinlock ? NV_OK : NV_ERR_NO_MEMORY;
}
void os_free_spinlock(void *pSpinlock)
{
    gpuos_free(pSpinlock);
}
NvU64 os_acquire_spinlock(void *pSpinlock)
{
    (void)pSpinlock;
    return irq_save_disable();
}
void os_release_spinlock(void *pSpinlock, NvU64 f)
{
    (void)pSpinlock;
    irq_restore(f);
}

/* --- mutexes ------------------------------------------------------------- */
NV_STATUS os_alloc_mutex(void **ppMutex)
{
    if (!ppMutex)
        return NV_ERR_INVALID_ARGUMENT;
    *ppMutex = alloc_handle();
    return *ppMutex ? NV_OK : NV_ERR_NO_MEMORY;
}
void os_free_mutex(void *pMutex)
{
    gpuos_free(pMutex);
}
NV_STATUS os_acquire_mutex(void *pMutex)
{
    (void)pMutex;
    return NV_OK;
}
NV_STATUS os_cond_acquire_mutex(void *pMutex)
{
    (void)pMutex;
    return NV_OK;
}
void os_release_mutex(void *pMutex)
{
    (void)pMutex;
}

/* --- semaphores ---------------------------------------------------------- */
void *os_alloc_semaphore(NvU32 initialValue)
{
    void *h = alloc_handle();
    (void)initialValue;
    return h;
}
void os_free_semaphore(void *pSema)
{
    gpuos_free(pSema);
}
NV_STATUS os_acquire_semaphore(void *pSema)
{
    (void)pSema;
    return NV_OK;
}
NV_STATUS os_release_semaphore(void *pSema)
{
    (void)pSema;
    return NV_OK;
}
NvBool os_semaphore_may_sleep(void)
{
    return NV_TRUE;
}

/* --- read/write locks (uncontended no-ops for now) ----------------------- */
void *os_alloc_rwlock(void)
{
    return alloc_handle();
}
void os_free_rwlock(void *l)
{
    gpuos_free(l);
}
NV_STATUS os_acquire_rwlock_read(void *l)
{
    (void)l;
    return NV_OK;
}
NV_STATUS os_acquire_rwlock_write(void *l)
{
    (void)l;
    return NV_OK;
}
NV_STATUS os_cond_acquire_rwlock_read(void *l)
{
    (void)l;
    return NV_OK;
}
NV_STATUS os_cond_acquire_rwlock_write(void *l)
{
    (void)l;
    return NV_OK;
}
void os_release_rwlock_read(void *l)
{
    (void)l;
}
void os_release_rwlock_write(void *l)
{
    (void)l;
}
