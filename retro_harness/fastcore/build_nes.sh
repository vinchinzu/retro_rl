#!/usr/bin/env bash
# Build fceumm_fast_libretro.so, the NES search core.
#
# Same fceumm source as the stable-retro wheel in the venv (pinned below) plus
# fceumm_fast.patch, compiled for this CPU. It loads through libretro_host.c
# like any libretro core. After a build, run
# `python -m retro_harness.fastcore.nes verify` before trusting it.
#
#   retro_harness/fastcore/build_nes.sh                       # -O3 -march=native, LTO
#   retro_harness/fastcore/build_nes.sh --pgo ROM[:STATE]...  # plus profile-guided, trained on these
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
REV=cd7f8af3861e346060f76e65d462c8f5ab2342eb # stable-retro v0.9.8, as shipped in the wheel
BUILD=$ROOT/build/fastnes
SRC=$BUILD/stable-retro
OUT=$HERE/fceumm_fast_libretro.so
CC=${CC:-gcc}
JOBS=${JOBS:-$(nproc 2>/dev/null || echo 8)}

TRAIN=()
if [ "${1:-}" = "--pgo" ]; then
  shift
  TRAIN=("$@")
  [ ${#TRAIN[@]} -gt 0 ] || { echo "--pgo needs ROM[:STATE] arguments to train on" >&2; exit 2; }
fi

if [ ! -d "$SRC/.git" ]; then
  mkdir -p "$BUILD"
  git clone --quiet --filter=blob:none --no-checkout https://github.com/Farama-Foundation/stable-retro.git "$SRC"
  git -C "$SRC" sparse-checkout set cores/nes
  git -C "$SRC" checkout --quiet "$REV"
fi
[ "$(git -C "$SRC" rev-parse HEAD)" = "$REV" ] || { echo "$SRC is not at $REV" >&2; exit 2; }

PATCH_HASH=$(sha256sum "$HERE/fceumm_fast.patch" | awk '{print $1}')
STAMP=$BUILD/.patch.sha256
if [ ! -f "$STAMP" ] || [ "$(cat "$STAMP")" != "$PATCH_HASH" ]; then
  git -C "$SRC" checkout --quiet -- cores/nes
  rm -f "$SRC/cores/nes/src/fastnes.h"
  git -C "$SRC" apply "$HERE/fceumm_fast.patch"
  printf '%s\n' "$PATCH_HASH" > "$STAMP"
fi

CORE=$SRC/cores/nes/src
LR=$CORE/drivers/libretro
# File list and defines from the core's Makefile.common / Makefile.libretro.
mapfile -t SOURCES < <(
  ls "$CORE"/boards/*.c "$CORE"/input/*.c
  for f in cart cheat crc32 fceu-endian fceu-memory misc fceu fds file filter general input md5 nsf \
    palette ppu sound state video vsuni ines unif x6502; do echo "$CORE/$f.c"; done
  echo "$LR/libretro.c"; echo "$LR/libretro-common/streams/memory_stream.c"
  echo "$LR/libretro-common/compat/compat_snprintf.c"
)
DEFS=(-D__LIBRETRO__ -DSOUND_QUALITY=0 -DPATH_MAX=1024 -DFCEU_VERSION_NUMERIC=9813 -DFRONTEND_SUPPORTS_RGB565
  -DINLINE=inline -DPSS_STYLE=1 -DNDEBUG -DWANT_GRIFFIN '-DGIT_VERSION=""')
INC=(-I"$LR" -I"$LR/libretro-common/include" -I"$CORE" -I"$CORE/input" -I"$CORE/boards")
# -fno-strict-aliasing: the PPU writes pixels and OAM through uint32 pointers.
OPT=(-O3 -march=native -fno-strict-aliasing -fno-plt -fno-semantic-interposition -fomit-frame-pointer
  -ffp-contract=off -fwrapv -std=gnu11 -fPIC -fvisibility=hidden -fcommon -w)
printf '{ global: retro_*; fn_set_capture; fn_set_idle_skip; fn_idle_cycles; fn_polls; fn_set_fceux; fn_peek; fn_fast_state_size; fn_save_fast; fn_restore_fast; local: *; };\n' > "$BUILD/link.T"

compile() { # $1 = object dir, $2 = target, rest = extra flags
  local obj=$1 target=$2
  shift 2
  rm -rf "$obj" && mkdir -p "$obj"
  printf '%s\0' "${SOURCES[@]}" | xargs -0 -P "$JOBS" -I{} bash -c '
    src=$1; obj=$2; shift 2
    name=${src#*/cores/nes/src/}
    exec "$@" -c "$src" -o "$obj/${name//\//_}.o"' _ {} "$obj" "$CC" "${DEFS[@]}" "${INC[@]}" "${OPT[@]}" "$@"
  "$CC" -shared "${OPT[@]}" "$@" -Wl,-Bsymbolic -Wl,--version-script="$BUILD/link.T" \
    -o "$target.tmp.$$" "$obj"/*.o -lm
  mv "$target.tmp.$$" "$target"
}

if [ ${#TRAIN[@]} -gt 0 ]; then
  PROF=$BUILD/pgo
  rm -rf "$PROF" && mkdir -p "$PROF"
  # One object dir for both passes: profile files are named after the objects.
  compile "$BUILD/obj" "$BUILD/fceumm_train.so" -fprofile-generate -fprofile-update=atomic -fprofile-dir="$PROF"
  PYTHONPATH="$ROOT" FASTCORE_NES_LIB="$BUILD/fceumm_train.so" \
    "${PYTHON:-$ROOT/.venv/bin/python}" -m retro_harness.fastcore.nes train "${TRAIN[@]}"
  compile "$BUILD/obj" "$OUT" -flto=auto -fprofile-use -fprofile-dir="$PROF" -fprofile-partial-training \
    -Wno-missing-profile
  rm -f "$BUILD/fceumm_train.so"
else
  compile "$BUILD/obj" "$OUT" -flto=auto
fi
echo "built $OUT"
