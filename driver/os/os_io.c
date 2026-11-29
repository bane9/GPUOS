/* GPUOS: os_* I/O-port and PCI-config services (os-interface.h).
 *
 * I/O ports: direct x86 in/out instructions.
 * PCI config: legacy 0xCF8/0xCFC mechanism (domain 0). This is enough for
 * bring-up on QEMU and on bare metal for bus 0..255; ECAM/MMCONFIG can be
 * added later for extended config space (offset >= 256).
 */
#include "os-interface.h"

/* --- raw x86 port I/O ---------------------------------------------------- */
static inline NvU8 inb(NvU16 p)
{
    NvU8 v;
    __asm__ __volatile__("inb %1,%0" : "=a"(v) : "Nd"(p));
    return v;
}
static inline NvU16 inw(NvU16 p)
{
    NvU16 v;
    __asm__ __volatile__("inw %1,%0" : "=a"(v) : "Nd"(p));
    return v;
}
static inline NvU32 inl(NvU16 p)
{
    NvU32 v;
    __asm__ __volatile__("inl %1,%0" : "=a"(v) : "Nd"(p));
    return v;
}
static inline void outb(NvU16 p, NvU8 v)
{
    __asm__ __volatile__("outb %0,%1" ::"a"(v), "Nd"(p));
}
static inline void outw(NvU16 p, NvU16 v)
{
    __asm__ __volatile__("outw %0,%1" ::"a"(v), "Nd"(p));
}
static inline void outl(NvU16 p, NvU32 v)
{
    __asm__ __volatile__("outl %0,%1" ::"a"(v), "Nd"(p));
}

NvU8 os_io_read_byte(NvU32 port)
{
    return inb((NvU16)port);
}
NvU16 os_io_read_word(NvU32 port)
{
    return inw((NvU16)port);
}
NvU32 os_io_read_dword(NvU32 port)
{
    return inl((NvU16)port);
}
void os_io_write_byte(NvU32 port, NvU8 v)
{
    outb((NvU16)port, v);
}
void os_io_write_word(NvU32 port, NvU16 v)
{
    outw((NvU16)port, v);
}
void os_io_write_dword(NvU32 port, NvU32 v)
{
    outl((NvU16)port, v);
}

/* --- PCI config via 0xCF8/0xCFC ----------------------------------------- */
#define PCI_CONFIG_ADDRESS 0xCF8
#define PCI_CONFIG_DATA 0xCFC

/* We encode the (bus,device,function) triple into the opaque handle. */
#define PCI_HANDLE(bus, dev, fn)                                                                   \
    ((void *)(NvUPtr)(0x80000000u | ((NvU32)(bus) << 16) | ((NvU32)(dev) << 11) |                  \
                      ((NvU32)(fn) << 8)))
#define PCI_ADDR(handle, offset) (((NvU32)(NvUPtr)(handle) & ~0xFFu) | ((NvU32)(offset) & 0xFC))

static NvU32 pci_cfg_read32(void *handle, NvU32 offset)
{
    outl(PCI_CONFIG_ADDRESS, PCI_ADDR(handle, offset));
    return inl(PCI_CONFIG_DATA);
}

static void pci_cfg_write32(void *handle, NvU32 offset, NvU32 value)
{
    outl(PCI_CONFIG_ADDRESS, PCI_ADDR(handle, offset));
    outl(PCI_CONFIG_DATA, value);
}

void *os_pci_init_handle(NvU32 domain, NvU8 bus, NvU8 slot, NvU8 function, NvU16 *vendor,
                         NvU16 *device)
{
    void *handle;

    /* Legacy config mechanism only addresses domain 0. */
    if (domain != 0)
        return (void *)0;

    handle = PCI_HANDLE(bus, slot, function);
    NvU32 id = pci_cfg_read32(handle, 0x00);
    if ((id & 0xFFFF) == 0xFFFF) /* no device present */
        return (void *)0;

    if (vendor)
        *vendor = (NvU16)(id & 0xFFFF);
    if (device)
        *device = (NvU16)(id >> 16);
    return handle;
}

NV_STATUS os_pci_read_byte(void *handle, NvU32 offset, NvU8 *value)
{
    if (!value)
        return NV_ERR_INVALID_ARGUMENT;
    *value = (NvU8)(pci_cfg_read32(handle, offset) >> ((offset & 3) * 8));
    return NV_OK;
}

NV_STATUS os_pci_read_word(void *handle, NvU32 offset, NvU16 *value)
{
    if (!value)
        return NV_ERR_INVALID_ARGUMENT;
    *value = (NvU16)(pci_cfg_read32(handle, offset) >> ((offset & 2) * 8));
    return NV_OK;
}

NV_STATUS os_pci_read_dword(void *handle, NvU32 offset, NvU32 *value)
{
    if (!value)
        return NV_ERR_INVALID_ARGUMENT;
    *value = pci_cfg_read32(handle, offset);
    return NV_OK;
}

NV_STATUS os_pci_write_byte(void *handle, NvU32 offset, NvU8 value)
{
    NvU32 shift = (offset & 3) * 8;
    NvU32 v = pci_cfg_read32(handle, offset);
    v = (v & ~(0xFFu << shift)) | ((NvU32)value << shift);
    pci_cfg_write32(handle, offset, v);
    return NV_OK;
}

NV_STATUS os_pci_write_word(void *handle, NvU32 offset, NvU16 value)
{
    NvU32 shift = (offset & 2) * 8;
    NvU32 v = pci_cfg_read32(handle, offset);
    v = (v & ~(0xFFFFu << shift)) | ((NvU32)value << shift);
    pci_cfg_write32(handle, offset, v);
    return NV_OK;
}

NV_STATUS os_pci_write_dword(void *handle, NvU32 offset, NvU32 value)
{
    pci_cfg_write32(handle, offset, value);
    return NV_OK;
}
