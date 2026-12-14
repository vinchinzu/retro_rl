#!/usr/bin/env bash
# Native Linux lsnes (bsnes v085 Compatibility core) oracle runner for ALttP LSMV.
# Launches headless under private Xvfb with turbo speed and sound off (zero Wine).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
ALTTP_ROOT="${REPO_ROOT}/snes/alttp"
ORACLE_DIR="${ALTTP_ROOT}/tas/oracle"

MOVIE="${MOVIE:-${ALTTP_ROOT}/tas/ref/cal_statue_100.lsmv}"
ROM="${ROM:-${REPO_ROOT}/roms/zelda3_jp.sfc}"
LUA="${LUA:-${ORACLE_DIR}/lsnes_dump_alttp.lua}"
OUT_DIR_RAW="${1:-${ALTTP_ROOT}/recordings/tas_oracle/cal_statue_100}"

EARLY_EXIT="${EARLY_EXIT:-0}"
MAX_FRAMES="${MAX_FRAMES:-270000}"
SERIES_STRIDE="${SERIES_STRIDE:-1}"
SERIES_START="${SERIES_START:-0}"
PLAYBACK_SPEED="${PLAYBACK_SPEED:-turbo}"

LSNES_BIN="${LSNES:-$(command -v lsnes || echo "${HOME}/.local/bin/lsnes")}"
XVFB_BIN="${XVFB:-$(command -v Xvfb || echo "${HOME}/.local/bin/Xvfb")}"

if [[ ! -x "${LSNES_BIN}" ]]; then
  echo "error: native lsnes not found at ${LSNES_BIN}" >&2
  exit 1
fi
if [[ ! -x "${XVFB_BIN}" ]]; then
  echo "error: Xvfb not found at ${XVFB_BIN}" >&2
  exit 1
fi
if [[ ! -f "${MOVIE}" ]]; then
  echo "error: movie missing: ${MOVIE}" >&2
  exit 1
fi
if [[ ! -f "${ROM}" ]]; then
  echo "error: ROM missing: ${ROM}" >&2
  exit 1
fi
if [[ ! -f "${LUA}" ]]; then
  echo "error: lua script missing: ${LUA}" >&2
  exit 1
fi

mkdir -p "${OUT_DIR_RAW}"
OUT_DIR="$(realpath "${OUT_DIR_RAW}")"
MOVIE="$(realpath "${MOVIE}")"
ROM="$(realpath "${ROM}")"
LUA="$(realpath "${LUA}")"
LSNES_BIN="$(realpath "${LSNES_BIN}")"

rom_sha1="$(sha1sum "${ROM}" | awk '{print toupper($1)}')"
rom_sha256="$(sha256sum "${ROM}" | awk '{print $1}')"

# Verify ROM SHA256 against the LSMV movie header when present.
movie_rom_sha256="$(python3 - "${MOVIE}" <<'PY'
import sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as zf:
    if "rom.sha256" in zf.namelist():
        print(zf.read("rom.sha256").decode().strip())
PY
)"
if [[ -n "${movie_rom_sha256}" && "${rom_sha256}" != "${movie_rom_sha256}" ]]; then
  echo "error: ROM SHA256 ${rom_sha256} != movie rom.sha256 ${movie_rom_sha256}" >&2
  exit 1
fi

FLAGS_FILE="${OUT_DIR}/oracle_flags.txt"
cat > "${FLAGS_FILE}" <<EOF
out_dir=${OUT_DIR}
early_exit=${EARLY_EXIT}
max_frames=${MAX_FRAMES}
series_stride=${SERIES_STRIDE}
series_start=${SERIES_START}
playback_speed=${PLAYBACK_SPEED}
EOF

python3 - "${OUT_DIR}" "${LSNES_BIN}" "${ROM}" "${rom_sha1}" "${rom_sha256}" "${MOVIE}" "${LUA}" \
  "${EARLY_EXIT}" "${MAX_FRAMES}" "${SERIES_STRIDE}" "${SERIES_START}" "${PLAYBACK_SPEED}" <<'PY'
import json, sys
from datetime import datetime, timezone
from pathlib import Path

(
    out_dir, lsnes_bin, rom, rom_sha1, rom_sha256, movie, lua,
    early_exit, max_frames, series_stride, series_start, playback_speed,
) = sys.argv[1:]

meta = {
    "launched_at": datetime.now(timezone.utc).isoformat(),
    "emulator": "lsnes rr2-beta25 (native Linux)",
    "core": "bsnes v085 (Compatibility core)",
    "lsnes_bin": lsnes_bin,
    "rom": rom,
    "rom_sha1": rom_sha1,
    "rom_sha256": rom_sha256,
    "movie": movie,
    "lua": lua,
    "out_dir": out_dir,
    "early_exit": early_exit,
    "max_frames": int(max_frames),
    "series_stride": int(series_stride),
    "series_start": int(series_start),
    "playback_speed": playback_speed,
}
Path(out_dir, "meta_launch.json").write_text(json.dumps(meta, indent=2) + "\n")
print(json.dumps(meta, indent=2))
PY

TMP_WORK="$(mktemp -d -t alttp-lsnes-oracle-XXXXXX)"
XVFB_PID=""
cleanup() {
  if [[ -n "${XVFB_PID}" ]]; then
    kill "${XVFB_PID}" 2>/dev/null || true
    wait "${XVFB_PID}" 2>/dev/null || true
  fi
  rm -rf "${TMP_WORK}"
}
trap cleanup EXIT

DISP_FILE="${TMP_WORK}/display.num"
exec 3>"${DISP_FILE}"
"${XVFB_BIN}" -displayfd 3 -screen 0 800x600x24 -nolisten tcp -ac >/dev/null 2>&1 &
XVFB_PID=$!
exec 3>&-

for _ in $(seq 1 50); do
  if [[ -s "${DISP_FILE}" ]]; then
    break
  fi
  sleep 0.1
done
if [[ ! -s "${DISP_FILE}" ]]; then
  echo "error: Xvfb failed to report display number" >&2
  exit 1
fi
DISP_NUM="$(tr -d '[:space:]' < "${DISP_FILE}")"

echo "Launching native lsnes oracle → ${OUT_DIR} (DISPLAY=:${DISP_NUM})"
echo "  movie=${MOVIE}"
echo "  rom=${ROM} (SHA256 ${rom_sha256})"
echo "  early_exit=${EARLY_EXIT} max_frames=${MAX_FRAMES} series_stride=${SERIES_STRIDE}"

env -u WAYLAND_DISPLAY -u WAYLAND_SOCKET \
  DISPLAY=":${DISP_NUM}" \
  GDK_BACKEND=x11 \
  SDL_AUDIODRIVER=dummy \
  XDG_CONFIG_HOME="${TMP_WORK}/config" \
  XDG_DATA_HOME="${TMP_WORK}/data" \
  XDG_CACHE_HOME="${TMP_WORK}/cache" \
  ALTTP_ORACLE_FLAGS="${FLAGS_FILE}" \
  "${LSNES_BIN}" \
    --rom-a="${ROM}" \
    --lua="${LUA}" \
    "${MOVIE}" >"${OUT_DIR}/stdout.log" 2>&1

echo "Done. Proof: ${OUT_DIR}/proof.json"
if [[ -f "${OUT_DIR}/proof.json" ]]; then
  cat "${OUT_DIR}/proof.json"
fi
