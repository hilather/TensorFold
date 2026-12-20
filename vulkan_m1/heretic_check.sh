#!/bin/sh
# Host check of the Heretic runtime edit loader (heretic_edit.zig) and Vulkan compute shaders
# (heretic_attn_proj, heretic_moe_combine, heretic_col_scale).
# Needs glslc, Zig 0.17.0 (ZIG, default zig), a C compiler with _Float16 (CC, default cc),
# and Vulkan headers/libvulkan when running GPU parity (set SKIP_GPU=1 to run Zig + SPIR-V compile only).
set -eu

HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
CC=${CC:-cc}
ZIG=${ZIG:-zig}
GLSLC=${GLSLC:-glslc}
INC=${VULKAN_INCLUDE:+-I$VULKAN_INCLUDE}
T=$(mktemp -d "${TMPDIR:-/tmp}/heretic_check.XXXXXX")
trap 'rm -rf "$T"' EXIT

S="$HERE/shaders"
for name in heretic_attn_proj heretic_moe_combine heretic_col_scale; do
  "$GLSLC" --target-env=vulkan1.2 -Werror -O "$S/$name.comp" -o "$T/$name.spv"
done

"$ZIG" test -lc "$HERE/heretic_edit.zig" --cache-dir "$T/zig-cache" --global-cache-dir "$T/zig-global"

if [ "${SKIP_GPU:-0}" != "1" ]; then
  # shellcheck disable=SC2086
  "$CC" -std=gnu11 -O2 -ffp-contract=off -Wall -Wextra -Werror $INC "$HERE/heretic_kernels_test.c" -o "$T/heretic_kernels_test" -lvulkan -lm
  "$T/heretic_kernels_test" "$T"
fi
echo "HERETIC CHECK OK"
