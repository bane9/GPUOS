#!/usr/bin/env bash
# Capture what the NVIDIA GL driver produces for quake2-gl.
# Run this in your graphical session (needs DISPLAY/Wayland). It renders Quake 2
# on the NVIDIA GPU via PRIME offload, with nvcap.so intercepting the driver's
# RM allocations + GPU buffer maps, then dumps the live buffers (where the
# generated shaders live) after a few seconds.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
GLBIN=/home/bane/Projects/quake2generic/build/quake2-gl
OUT=/tmp/nvcap
mkdir -p "$OUT"; rm -f "$OUT"/*.log "$OUT"/*.bin 2>/dev/null

gcc -shared -fPIC -O2 -o "$HERE/nvcap.so" "$HERE/nvcap.c" -ldl || exit 1

# Force rendering onto the NVIDIA GPU (GLX + EGL offload) and preload the tracer.
export __NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia
export __NV_PRIME_RENDER_OFFLOAD_PROVIDER=NVIDIA-G0 __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
export NVCAP_DIR="$OUT" LD_PRELOAD="$HERE/nvcap.so"

cd "$(dirname "$GLBIN")" || exit 1

# Sanity: what GL vendor/renderer does offload actually give us?
echo "=== GL renderer under NVIDIA offload (glxinfo/eglinfo if present) ==="
(glxinfo 2>/dev/null | grep -iE "OpenGL vendor|OpenGL renderer") || echo "  (no glxinfo)"

echo "launching quake2-gl (NVIDIA offload, nvcap); output -> $OUT/quake.out"
"$GLBIN" >"$OUT/quake.out" 2>&1 &
PID=$!
# let it create the GL context + render some frames (menu is enough; it uses the
# textured pipeline), then dump the live GPU buffers.
for i in $(seq 1 10); do
  kill -0 "$PID" 2>/dev/null || { echo "!! quake2-gl exited early after ~${i}s — see $OUT/quake.out"; break; }
  sleep 1
done
if kill -0 "$PID" 2>/dev/null; then
  echo "dumping live GPU buffers (SIGUSR1)…"
  kill -USR1 "$PID" 2>/dev/null
  sleep 2
  echo "stopping quake2-gl…"
  kill -TERM "$PID" 2>/dev/null; sleep 1; kill -9 "$PID" 2>/dev/null
fi
echo "=== quake2-gl output (last 25 lines) ==="; tail -25 "$OUT/quake.out" 2>/dev/null

echo "=== renderer check (should say NVIDIA) ==="
grep -i "open /dev/nvidia" "$OUT/nvcap.log" | head -2
echo "=== classes the driver allocated ==="
grep -oE "class=0x[0-9a-f]+" "$OUT/nvcap.log" | sort | uniq -c
echo "=== dumped buffers ==="
ls -la "$OUT"/*.bin 2>/dev/null | awk '{print $5, $9}'
echo "done. log: $OUT/nvcap.log"
