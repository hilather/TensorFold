#!/bin/sh
# Host GPU check of the ternary expert kernels: compiles ts_rot / moe_ptq_* and runs ts_kernels_test on a desktop
# Vulkan GPU with 32-lane subgroups. Needs glslc, a C compiler, libvulkan and Vulkan headers (VULKAN_INCLUDE).
# TS_VK_DEVICE picks the device by name substring; the default is the first discrete GPU.
set -eu
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
CC=${CC:-cc}
GLSLC=${GLSLC:-glslc}
INC=${VULKAN_INCLUDE:+-I$VULKAN_INCLUDE}
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
S="$HERE/shaders"
for p in 1 2; do
  "$GLSLC" --target-env=vulkan1.2 -O -DPLANES=$p "$S/moe_ptq_gate_up.comp" -o "$T/moe_ptq_gate_up_p$p.spv"
  "$GLSLC" --target-env=vulkan1.2 -O -DPLANES=$p "$S/moe_ptq_down.comp" -o "$T/moe_ptq_down_p$p.spv"
done
"$GLSLC" --target-env=vulkan1.2 -O -DIN_BF16 "$S/ts_rot.comp" -o "$T/ts_rot_bf16.spv"
"$GLSLC" --target-env=vulkan1.2 -O "$S/ts_rot.comp" -o "$T/ts_rot_f32.spv"
"$GLSLC" --target-env=vulkan1.2 -O "$S/moe_ptq_gate_up_m2.comp" -o "$T/moe_ptq_gate_up_m2.spv"
"$GLSLC" --target-env=vulkan1.2 -O "$S/moe_ptq_down_m2.comp" -o "$T/moe_ptq_down_m2.spv"
# shellcheck disable=SC2086
"$CC" -std=gnu11 -O2 -ffp-contract=off -Wall -Wno-unused-function $INC "$HERE/ts_kernels_test.c" -o "$T/ts_kernels_test" -lvulkan -lm
"$T/ts_kernels_test" "$T"
