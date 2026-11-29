/* GPUOS: GSP-RM firmware, embedded into the image.
 *
 * Ada (AD10X) uses NVIDIA's ga10x GSP image. Extracted from
 * NVIDIA-Linux-x86_64-620.73.04.run (firmware/gsp_ga10x.bin). Kept out of git
 * (see .gitignore); re-stage with:
 *   sh NVIDIA-Linux-x86_64-620.73.04.run -x && cp .../firmware/gsp_ga10x.bin firmware/
 */
    .section .rodata
    .balign 4096
    .global gpuos_gsp_ga10x_start
gpuos_gsp_ga10x_start:
    .incbin "firmware/gsp_ga10x.bin"
    .global gpuos_gsp_ga10x_end
gpuos_gsp_ga10x_end:

    .balign 4096
    .global gpuos_ucodes_ga10x_start
gpuos_ucodes_ga10x_start:
    .incbin "firmware/ucodes_ga10x.bin"
    .global gpuos_ucodes_ga10x_end
gpuos_ucodes_ga10x_end:

    .section .note.GNU-stack,"",@progbits
