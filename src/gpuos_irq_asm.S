/* GPUOS device-interrupt entry stub.
 *
 * The CPU enters here on the GPU's MSI vector. We save the SysV caller-saved
 * registers (the C dispatcher may clobber them), call the dispatcher, restore,
 * and iretq. The dispatcher invokes the device handler and sends the LAPIC EOI.
 */
    .text
    .global gpuos_gpu_isr_stub
    .type   gpuos_gpu_isr_stub, @function
gpuos_gpu_isr_stub:
    push %rax
    push %rcx
    push %rdx
    push %rsi
    push %rdi
    push %r8
    push %r9
    push %r10
    push %r11
    /* Stack is 16-byte aligned here: 9 pushes (odd) + return frame.
     * iretq frame pushed 5 words; 9 GPR pushes -> 14 words from a 16-aligned
     * entry means %rsp%16 == 8. Re-align before the call. */
    sub  $8, %rsp
    cld
    call gpuos_irq_dispatch
    add  $8, %rsp
    pop  %r11
    pop  %r10
    pop  %r9
    pop  %r8
    pop  %rdi
    pop  %rsi
    pop  %rdx
    pop  %rcx
    pop  %rax
    iretq
    .size gpuos_gpu_isr_stub, . - gpuos_gpu_isr_stub

    .section .note.GNU-stack,"",@progbits
