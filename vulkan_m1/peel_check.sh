#!/bin/sh
# Host check of the per-expert FP16 peel sidecar loader (peel_sidecar.zig) and Vulkan compute shaders
# (ts_peel_proj_a, moe_ptq_gate_up_m2_peel, moe_ptq_down_m2_peel).
# Needs glslc, Zig 0.17.0 (ZIG, default zig), a C compiler with _Float16 (CC, default cc),
# and Vulkan headers/libvulkan when running GPU parity (set SKIP_GPU=1 to skip live GPU run).
set -eu

HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
CC=${CC:-cc}
ZIG=${ZIG:-zig}
GLSLC=${GLSLC:-glslc}
INC=${VULKAN_INCLUDE:+-I$VULKAN_INCLUDE}
T=$(mktemp -d "${TMPDIR:-/tmp}/peel_check.XXXXXX")
trap 'rm -rf "$T"' EXIT

S="$HERE/shaders"
for name in ts_peel_proj_a moe_ptq_gate_up_m2_peel moe_ptq_down_m2_peel; do
  "$GLSLC" --target-env=vulkan1.1 -Werror -O "$S/$name.comp" -o "$T/$name.spv"
done

"$ZIG" test -lc "$HERE/peel_sidecar.zig" --cache-dir "$T/zig-cache" --global-cache-dir "$T/zig-global"

if [ "${SKIP_GPU:-0}" != "1" ]; then
  # shellcheck disable=SC2086
  "$CC" -std=gnu11 -O2 -ffp-contract=off -Wall -Wextra -Werror $INC "$HERE/peel_kernels_test.c" -o "$T/peel_kernels_test" -lvulkan -lm
  "$T/peel_kernels_test" "$T"
fi
echo "PEEL CHECK OK"
