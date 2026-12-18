#!/usr/bin/env bash
# Builds the Ozaki emulated GEMM benchmark, with Ozaki I and Ozaki II in one binary.
#
# The program is built from translation units under several element gates:
#
#   Ozaki I    once per substrate: FP8 E4M3, FP16 and BF16 on RDNA4 (gfx12), FP16 and BF16
#              on RDNA3 (gfx11)
#                FP8, FP16   split_fp8_fp16.hip, kernel.hip
#                BF16        split_bf16.hip, kernel.hip, fused_bf16.hip
#              main.hip, under the generation's main Ozaki I substrate
#   Ozaki II   garner.hip, kernel.hip, INT8 residues, on both
#
# kernel.hip is compiled once under each gate. Units with different gates cannot share a
# compilation, because the inner kernel sizes its LDS tiles and 128-bit copies from the
# element width, and each unit has one element type. Every unit shares the generation gate,
# which selects the WMMA operand layout. BF16 at S = 3x3 is BF16x9, and fused_bf16.hip runs
# it as a single kernel.
#
# Usage:
#   bash build.sh                       # defaults to gfx1201 (RDNA4)
#   bash build.sh gfx1200               # RDNA4
#   bash build.sh gfx1100               # RDNA3
#   ROCM_PATH=/opt/rocm-7.0 bash build.sh
#   EXTRA_CXXFLAGS='-DOZAKI_FP16_TILE_LARGE=Config<128,96,64,2,2,true>' bash build.sh gfx1100
#                                       # extra compiler flags, here overriding a tile
#   EXTRA_CXXFLAGS=-DOZAKI_TRIANGULAR bash build.sh   # Ozaki I: only pairs with p + q <= S + 1
#
# Then:
#   ./gemm_ozaki
set -euo pipefail

ARCH="${1:-gfx1201}"
CXX="${CXX:-amdclang++}"
ROCM="${ROCM_PATH:-/opt/rocm}"

# MAIN is the substrate main.hip is built with. OZAKI_I lists every Ozaki I substrate, each
# built into its own objects.
case "${ARCH}" in
    # RDNA4 has FP8, FP16 and BF16 WMMA instructions.
    gfx120*) GENERATION="-DOZAKI_RDNA4"; MAIN="-DOZAKI_FP8"; OZAKI_I="fp8 fp16 bf16" ;;
    # RDNA3 has no FP8 WMMA, so its Ozaki I substrates are FP16 and BF16.
    gfx11*)  GENERATION="-DOZAKI_RDNA3"; MAIN="-DOZAKI_FP16"; OZAKI_I="fp16 bf16" ;;
    *) echo "error: this benchmark targets gfx11 (RDNA3) or gfx12 (RDNA4); got ${ARCH}" >&2
       exit 1 ;;
esac
# Both generations have the INT8 WMMA, so Ozaki II uses the same gate on each.
OZAKI_II="-DOZAKI_INT8"

CXXFLAGS="-O3 -std=c++17 --offload-arch=${ARCH} -mcumode ${GENERATION} -I${ROCM}/include ${EXTRA_CXXFLAGS:-}"
LDFLAGS="-L${ROCM}/lib -lhipblaslt -Wl,-rpath,${ROCM}/lib"

OBJECTS=()
compile() {
    local source="$1" object="$2" gate="$3" label="$4"
    echo "CXX  ${source} (${label})"
    ${CXX} ${CXXFLAGS} ${gate} -c "${source}" -o "${object}"
    OBJECTS+=("${object}")
}

for substrate in ${OZAKI_I}; do
    gate="-DOZAKI_$(echo "${substrate}" | tr '[:lower:]' '[:upper:]')"
    label="Ozaki I ${substrate}"
    if [[ "${substrate}" == bf16 ]]; then
        compile split_bf16.hip     split_bf16.o     "${gate}" "${label}"
        compile fused_bf16.hip     fused_bf16.o     "${gate}" "${label}"
    else
        compile split_fp8_fp16.hip "split_${substrate}.o" "${gate}" "${label}"
    fi
    compile kernel.hip "kernel_${substrate}.o" "${gate}" "${label}"
done
compile main.hip   main.o        "${MAIN}"     "driver"
compile garner.hip garner.o      "${OZAKI_II}" "Ozaki II"
compile kernel.hip kernel_int8.o "${OZAKI_II}" "Ozaki II"

# --hip-link pulls in the HIP runtime; a plain link over objects does not do this the way
# a single-step compile-and-link of a .hip file does.
echo "LINK gemm_ozaki"
${CXX} ${CXXFLAGS} --hip-link "${OBJECTS[@]}" -o gemm_ozaki ${LDFLAGS}

echo "Done. Run: ./gemm_ozaki"
