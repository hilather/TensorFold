#!/bin/sh
# Host check of route_topk.comp and route_topk_mb.comp (including TF_VK_TOPK / TRITSPEED_TOPK_NORM_K).
set -eu

HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
CC=${CC:-cc}
GLSLC=${GLSLC:-glslc}
INC=${VULKAN_INCLUDE:+-I$VULKAN_INCLUDE}
T=$(mktemp -d "${TMPDIR:-/tmp}/route_topk_check.XXXXXX")
trap 'rm -rf "$T"' EXIT

S="$HERE/shaders"
for name in route_topk route_topk_mb; do
  "$GLSLC" --target-env=vulkan1.2 -Werror -O "$S/$name.comp" -o "$T/$name.spv"
done

if [ "${SKIP_GPU:-0}" != "1" ]; then
  # shellcheck disable=SC2086
  "$CC" -std=gnu11 -O2 -ffp-contract=off -Wall -Wextra -Werror $INC "$HERE/route_topk_test.c" -o "$T/route_topk_test" -lvulkan -lm
  "$T/route_topk_test" "$T"
fi
