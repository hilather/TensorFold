# Sourced by the build scripts: toolchain and output locations from the environment.
: "${ANDROID_NDK_HOME:?Set ANDROID_NDK_HOME to the Android NDK directory (27.2 is the tested one)}"
: "${ZIG:?Set ZIG to a Zig 0.17.0 executable}"
: "${VK_OUT_DIR:?Set VK_OUT_DIR to the directory that receives the built files}"
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
if [ -z "${NDK_HOST_TAG:-}" ]; then
  case "$(uname -s)" in
    Linux) HOST=linux-x86_64 ;;
    Darwin) HOST=darwin-x86_64 ;;
    *) HOST=linux-x86_64 ;;
  esac
else
  HOST=$NDK_HOST_TAG
fi
TOOL="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/$HOST"
SYSROOT="$TOOL/sysroot"
GLSLC="$ANDROID_NDK_HOME/shader-tools/$HOST/glslc"
if [ ! -x "$GLSLC" ]; then
  GLSLC=$(command -v glslc)
fi
mkdir -p "$VK_OUT_DIR"

# The Zig sources embed shaders/spv/*.spv, so the compiled shaders stay beside the sources (ignored by Git).
compile_shaders() {
  mkdir -p "$ROOT/vulkan_m1/shaders/spv"
  for f in "$ROOT/vulkan_m1/shaders"/*.comp; do
    base=$(basename "$f" .comp)
    "$GLSLC" --target-env=vulkan1.2 -O "$f" -o "$ROOT/vulkan_m1/shaders/spv/$base.spv"
  done
}

# write_libc <api level> <file>: the libc description Zig needs to link against the NDK's Bionic.
write_libc() {
  cat > "$2" <<LIBC
include_dir=$SYSROOT/usr/include
sys_include_dir=$SYSROOT/usr/include/aarch64-linux-android
crt_dir=$SYSROOT/usr/lib/aarch64-linux-android/$1
msvc_lib_dir=
kernel32_lib_dir=
gcc_dir=
darwin_sdk_dir=
cc_dir=$SYSROOT/usr/lib/aarch64-linux-android/$1
LIBC
}

# build_harness <root .zig> <binary name>: a command-line test binary for `adb shell` (API 35).
build_harness() {
  compile_shaders
  write_libc 35 "$VK_OUT_DIR/libc35.txt"
  "$TOOL/bin/aarch64-linux-android35-clang" -O3 -c "$ROOT/vulkan_m1/vk_layer0.c" -o "$VK_OUT_DIR/vk_layer0.o"
  "$ZIG" build-exe -O ReleaseFast \
    -target aarch64-linux-android \
    -mcpu baseline \
    --libc "$VK_OUT_DIR/libc35.txt" \
    -I "$ROOT/vulkan_m1" \
    -I "$SYSROOT/usr/include" \
    -L "$SYSROOT/usr/lib/aarch64-linux-android/35" \
    -lc -lvulkan \
    "$VK_OUT_DIR/vk_layer0.o" \
    --dep qwen4 --dep hybrid_ngram \
    -Mroot="$ROOT/vulkan_m1/$1" \
    --dep core --dep hybrid_ngram --dep sys \
    -Mqwen4="$ROOT/zig/qwen4_family.zig" \
    -Mhybrid_ngram="$ROOT/zig/src/families/flashnext/ngram_geometry.zig" \
    --dep bf16_round --dep sys --dep profile --dep save_guard --dep checkpoint_config \
    -Mcore="$ROOT/zig/src/core/root.zig" \
    -Mbf16_round="$ROOT/zig/src/core/bf16_round.zig" \
    -Msys="$ROOT/zig/src/platform/sys.zig" \
    -Mprofile="$ROOT/zig/src/core/profile.zig" \
    -Msave_guard="$ROOT/zig/src/core/save_guard.zig" \
    -Mcheckpoint_config="$ROOT/zig/src/core/checkpoint_config.zig" \
    -femit-bin="$VK_OUT_DIR/$2"
  ls -lh "$VK_OUT_DIR/$2"
}
