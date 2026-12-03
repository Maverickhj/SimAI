#!/usr/bin/env bash
# Isolated build of relocatable SimAI_simulator bundle ($ORIGIN/../lib RPATH) in local /tmp.
# Never writes build artifacts into the source checkout.
set -euo pipefail

SRC="${SRC:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
NS3_BUILD_PROFILE="${NS3_BUILD_PROFILE:-optimized}"
SIMAI_NCCL_VERSION="${SIMAI_NCCL_VERSION:-v2.30}"
JOBS="${BUILD_JOBS:-$(nproc)}"
OUT_PARENT="${OUT_PARENT:-/opt/simai-builds/simai}"

SIMAI_REV=$(git -C "$SRC" rev-parse HEAD)
SIMAI_SHORT=$(git -C "$SRC" rev-parse --short=7 HEAD)
SIMCCL_REV=$(git -C "$SRC/SimCCL" rev-parse HEAD)
NS3_REV=$(git -C "$SRC/ns-3-alibabacloud" rev-parse HEAD)

BUNDLE_NAME="${BUNDLE_NAME:-simai-ns3-${SIMAI_SHORT}-${SIMAI_NCCL_VERSION}-${NS3_BUILD_PROFILE}-mtp}"
OUT_DST="${OUT_DST:-${OUT_PARENT}/${BUNDLE_NAME}}"

BUILD_ROOT=$(mktemp -d "/tmp/simai-build-${NS3_BUILD_PROFILE}.XXXXXX")
cleanup() { rm -rf "$BUILD_ROOT"; }
trap cleanup EXIT

cp -a "$SRC/scripts" "$SRC/astra-sim-alibabacloud" "$SRC/ns-3-alibabacloud" "$SRC/SimCCL" "$BUILD_ROOT/"

SIMAI_DIR="$BUILD_ROOT/astra-sim-alibabacloud"
rm -rf "$SIMAI_DIR/extern/network_backend/ns3-interface"
mkdir -p "$SIMAI_DIR/extern/network_backend/ns3-interface"
cp -r "$BUILD_ROOT/ns-3-alibabacloud/"* "$SIMAI_DIR/extern/network_backend/ns3-interface/"

cd "$SIMAI_DIR/build/astra_ns3"
export SIMAI_NCCL_VERSION NS3_BUILD_PROFILE BUILD_JOBS="$JOBS"
./build.sh -c

NS3_OUT="$SIMAI_DIR/extern/network_backend/ns3-interface/simulation/build"
BIN_SRC="$NS3_OUT/scratch/ns3.36.1-AstraSimNetwork-${NS3_BUILD_PROFILE}"
test -x "$BIN_SRC"

STAGE="$BUILD_ROOT/bundle"
mkdir -p "$STAGE/bin" "$STAGE/lib"
cp -a "$BIN_SRC" "$STAGE/bin/SimAI_simulator"
patchelf --set-rpath '$ORIGIN/../lib' "$STAGE/bin/SimAI_simulator"

ldd "$BIN_SRC" | awk '/=> .*\/libns3/ {print $3}' | sort -u | while IFS= read -r lib; do
  base=$(basename "$lib")
  cp -a "$lib" "$STAGE/lib/$base"
  patchelf --set-rpath '$ORIGIN' "$STAGE/lib/$base"
done

ldd "$STAGE/bin/SimAI_simulator" > "$STAGE/SimAI_simulator.ldd.txt"
if grep -E "not found|$NS3_OUT" "$STAGE/SimAI_simulator.ldd.txt"; then
  echo "ERROR: Unresolved or build-tree-linked shared library detected!" >&2
  exit 1
fi

file "$STAGE/bin/SimAI_simulator" > "$STAGE/ELF.txt"
printf '%s\n' "$SIMAI_REV" > "$STAGE/SimAI.revision"
printf '%s\n' "$SIMCCL_REV" > "$STAGE/SimCCL.revision"
printf '%s\n' "$NS3_REV" > "$STAGE/ns-3-alibabacloud.revision"
(cd "$STAGE" && sha256sum bin/SimAI_simulator lib/*.so SimAI.revision SimCCL.revision ns-3-alibabacloud.revision > SHA256SUMS)

mkdir -p "$(dirname "$OUT_DST")"
rm -rf "${OUT_DST}.tmp"
cp -a "$STAGE" "${OUT_DST}.tmp"
rm -rf "$OUT_DST"
mv "${OUT_DST}.tmp" "$OUT_DST"
echo "Published relocatable bundle -> $OUT_DST"
