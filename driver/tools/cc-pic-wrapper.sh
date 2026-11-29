#!/usr/bin/env bash
# Compiler wrapper that rebuilds the NVIDIA core as position-independent code so
# it can be linked into the GPUOS UEFI image (a -shared / -fpic PE), without
# editing NVIDIA's pristine tree.
#
#   -mcmodel=kernel  -> -mcmodel=small   (no high-half address assumptions)
#   -fno-pic / -fpie -> -fPIC            (position independent)
#
# Usage: set CC="tools/cc-pic-wrapper.sh" (absolute path) when invoking the
# NVIDIA src/nvidia Makefile.
args=()
for a in "$@"; do
    case "$a" in
        -mcmodel=kernel) args+=("-mcmodel=small") ;;
        -fno-pic|-fno-PIC|-fpie|-fPIE|-fno-pie) ;;   # drop
        *) args+=("$a") ;;
    esac
done
exec gcc -fPIC "${args[@]}"
