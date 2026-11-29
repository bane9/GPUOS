/* x86-64 indirect-branch thunks.
 *
 * The RM core is compiled with -mindirect-branch=thunk-extern, so every
 * indirect call `call *%reg` is emitted as `call __x86_indirect_thunk_reg`.
 * We provide those thunks. This is the plain (non-retpoline) form: a direct
 * indirect jump. It is functionally correct; it is NOT Spectre-v2 hardened.
 * Hardening can come later once GPUOS has a mitigation policy.
 */
    .text

.macro THUNK reg
    .globl  __x86_indirect_thunk_\reg
    .type   __x86_indirect_thunk_\reg, @function
__x86_indirect_thunk_\reg:
    jmp     *%\reg
    .size   __x86_indirect_thunk_\reg, . - __x86_indirect_thunk_\reg
.endm

    THUNK rax
    THUNK rbx
    THUNK rcx
    THUNK rdx
    THUNK rsi
    THUNK r8
    THUNK r9
    THUNK r10
    THUNK r11
    THUNK r12
    THUNK r13
    THUNK r14
    THUNK r15

    .section .note.GNU-stack,"",@progbits
