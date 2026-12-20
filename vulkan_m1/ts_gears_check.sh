#!/bin/sh
# Host check of the tritspeed expert gear decoders (ts_gears.zig) and the expert pack (ts_pack.zig, ts_pack.py):
#   1. compile the C references (ts_gears_ref.c) and write random test vectors;
#   2. run ts_gears.zig's tests against them (every float must match bit for bit);
#   3. build a small synthetic tritspeed GGUF, pack it with ts_pack.py, and run ts_pack.zig's tests on the pack.
# Needs a C compiler with _Float16 (CC, default cc), Zig 0.17.0 (ZIG, default zig) and Python 3 with NumPy (PY,
# default python3). Writes only into a fresh temporary directory, removed at the end unless KEEP=1.
set -eu

HERE=$(cd "$(dirname "$0")" && pwd)
CC="${CC:-cc}"
ZIG="${ZIG:-zig}"
PY="${PY:-python3}"
WORK=$(mktemp -d "${TMPDIR:-/tmp}/ts_gears_check.XXXXXX")
if [ "${KEEP:-0}" != "1" ]; then
  trap 'rm -rf "$WORK"' EXIT
else
  echo "keeping $WORK"
fi

"$CC" -std=c11 -O2 -ffp-contract=off -Wall -Wextra -Werror -o "$WORK/ts_gears_ref" "$HERE/ts_gears_ref.c"
"$WORK/ts_gears_ref" "$WORK/gears.bin" 404
TS_GEARS_REF="$WORK/gears.bin" "$ZIG" test -lc "$HERE/ts_gears.zig" --cache-dir "$WORK/zig-cache" \
  --global-cache-dir "$WORK/zig-global"

"$PY" -I -B "$HERE/ts_pack.py" --self-test "$WORK/synth"
TS_PACK_SYNTH="$WORK/synth" "$ZIG" test -lc "$HERE/ts_pack.zig" --cache-dir "$WORK/zig-cache" \
  --global-cache-dir "$WORK/zig-global"
echo "TS GEARS CHECK OK"
