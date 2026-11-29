/* GPUOS CPU exception stubs.
 *
 * One stub per vector 0..31. Vectors that the CPU pushes an error code for jump
 * straight to the common path; the rest push a dummy 0 so the stack frame is
 * uniform. The common path saves all GPRs, passes a pointer to the frame, and
 * calls the C handler, which prints and halts.
 */
    .text

.macro ISR_NOERR vec
    .globl isr_\vec
isr_\vec:
    pushq $0
    pushq $\vec
    jmp   isr_common
.endm

.macro ISR_ERR vec
    .globl isr_\vec
isr_\vec:
    pushq $\vec
    jmp   isr_common
.endm

    ISR_NOERR 0    /* #DE */
    ISR_NOERR 1    /* #DB */
    ISR_NOERR 2    /* NMI */
    ISR_NOERR 3    /* #BP */
    ISR_NOERR 4    /* #OF */
    ISR_NOERR 5    /* #BR */
    ISR_NOERR 6    /* #UD */
    ISR_NOERR 7    /* #NM */
    ISR_ERR   8    /* #DF */
    ISR_NOERR 9
    ISR_ERR   10   /* #TS */
    ISR_ERR   11   /* #NP */
    ISR_ERR   12   /* #SS */
    ISR_ERR   13   /* #GP */
    ISR_ERR   14   /* #PF */
    ISR_NOERR 15
    ISR_NOERR 16   /* #MF */
    ISR_ERR   17   /* #AC */
    ISR_NOERR 18   /* #MC */
    ISR_NOERR 19   /* #XM */
    ISR_NOERR 20   /* #VE */
    ISR_ERR   21   /* #CP */
    ISR_NOERR 22
    ISR_NOERR 23
    ISR_NOERR 24
    ISR_NOERR 25
    ISR_NOERR 26
    ISR_NOERR 27
    ISR_NOERR 28
    ISR_NOERR 29
    ISR_ERR   30
    ISR_NOERR 31

isr_common:
    /* Save GPRs. Push order: rax first (highest addr) ... r15 last (lowest). */
    pushq %rax
    pushq %rbx
    pushq %rcx
    pushq %rdx
    pushq %rsi
    pushq %rdi
    pushq %rbp
    pushq %r8
    pushq %r9
    pushq %r10
    pushq %r11
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    cld
    movq  %rsp, %rdi          /* pointer to struct gpuos_trap_frame */
    call  gpuos_trap_handler
1:  cli
    hlt
    jmp   1b

    .section .note.GNU-stack,"",@progbits
