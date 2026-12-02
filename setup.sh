#!/usr/bin/env bash
# GPUOS dependency bootstrap: fetch the pinned NVIDIA open-GPU kernel source, the
# Quake 2 port repo, and the GGUF model weights, and sanity-check the build tools.
# newlib is vendored in-repo (third_party/newlib), so it is not fetched here. Run:
#   make                        # EFI app only
#   make llm-img                # bootable LLM image (build/gpuos_llm.img)
#   make APP=quake-gl quake-gl-img  # bootable GL-Quake image (needs baseq2 paks)
set -euo pipefail

NV_VER=620.73.04                              # must match the RM version GPUOS ports
NV_DIR=../open-gpu-kernel-modules             # sibling of this repo (Makefile: NVSRC)
NV_URL=https://github.com/NVIDIA/open-gpu-kernel-modules

QUAKE_DIR=../quake2generic                     # sibling of this repo (Makefile: QUAKE_DIR)
QUAKE_URL=https://github.com/bane9/quake2generic-gpuos  # Quake 2 + the GPUOS GL port

GGUF_DST=models/Llama-3.2-1B-Instruct-F16.gguf  # name must match GGUF_NAME in gpuos_llm.c
# Ungated f16 GGUF (bartowski). If this 404s, grab the exact filename from the HF page:
#   https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF
GGUF_URL=https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-f16.gguf

cd "$(dirname "$0")"

echo "== build tools =="
missing=0
for t in gcc ld git nvcc mcopy mkfs.vfat dd; do
    if command -v "$t" >/dev/null 2>&1; then
        echo "  ok   $t"
    else
        echo "  MISS $t"
        missing=1
    fi
done
# gnu-efi headers (Debian/Ubuntu: apt install gnu-efi)
if [ -f /usr/include/efi/efi.h ]; then echo "  ok   gnu-efi headers"; else echo "  MISS gnu-efi headers (apt install gnu-efi)"; missing=1; fi
[ "$missing" = 1 ] && echo "  (install the MISS items above before building)"

echo
echo "== NVIDIA open-gpu-kernel-modules ($NV_VER) =="
if [ -d "$NV_DIR" ]; then
    echo "  present at $NV_DIR"
else
    echo "  cloning $NV_URL @ $NV_VER ..."
    git clone --depth 1 --branch "$NV_VER" "$NV_URL" "$NV_DIR"
fi

echo
echo "== Quake 2 (quake2generic-gpuos) =="
if [ -d "$QUAKE_DIR/.git" ]; then
    echo "  present at $QUAKE_DIR"
else
    echo "  cloning $QUAKE_URL ..."
    git clone --depth 1 "$QUAKE_URL" "$QUAKE_DIR"
fi
echo "  note: baseq2/*.pak (game data) must be placed in $QUAKE_DIR/build/baseq2/ for"
echo "        the Quake image targets (copyrighted; not fetched)."

echo
echo "== GGUF model weights =="
mkdir -p models
if [ -f "$GGUF_DST" ]; then
    echo "  present: $GGUF_DST ($(stat -c%s "$GGUF_DST") bytes)"
else
    echo "  downloading -> $GGUF_DST (~2.5 GB) ..."
    if command -v curl >/dev/null 2>&1; then
        curl -fL --retry 3 -o "$GGUF_DST.part" "$GGUF_URL"
    elif command -v wget >/dev/null 2>&1; then
        wget -O "$GGUF_DST.part" "$GGUF_URL"
    else
        echo "  need curl or wget to download the model" >&2; exit 1
    fi
    mv "$GGUF_DST.part" "$GGUF_DST"
    echo "  done: $(stat -c%s "$GGUF_DST") bytes"
fi

echo
echo "Setup complete. Next:"
echo "  make                            # build the EFI app"
echo "  make llm-img                    # build build/gpuos_llm.img (EFI + weights + cubin)"
echo "  make APP=quake-gl quake-gl-img  # build build/gpuos_quake_gl.img (needs baseq2 paks)"
