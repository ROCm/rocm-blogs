#!/usr/bin/env bash
# Detects the GPU architecture and ROCm location, then builds and runs the benchmark.
#
# Usage:
#   bash run.sh
#
# Override the detection if needed:
#   ROCM_PATH=/opt/rocm/core-10.2 ARCH=gfx1201 bash run.sh
set -euo pipefail

# ROCm location: honour an override, else the first /opt/rocm* that exists.
if [[ -z "${ROCM_PATH:-}" ]]; then
    for candidate in /opt/rocm /opt/rocm-*; do
        if [[ -d "${candidate}" ]]; then
            ROCM_PATH="${candidate}"
            break
        fi
    done
fi
: "${ROCM_PATH:?could not find ROCm under /opt; set ROCM_PATH explicitly}"
export ROCM_PATH
echo "ROCm:  ${ROCM_PATH}"

# Architecture: honour an override, else read the first gfx target from rocminfo.
if [[ -z "${ARCH:-}" ]]; then
    ARCH="$("${ROCM_PATH}/bin/rocminfo" 2>/dev/null | grep -om1 'gfx[0-9a-f]\+' || true)"
fi
: "${ARCH:?could not detect a gfx target from rocminfo; set ARCH explicitly}"
echo "Arch:  ${ARCH}"

case "${ARCH}" in
    gfx120*|gfx11*) ;;
    *) echo "error: this benchmark targets gfx11 (RDNA3) or gfx12 (RDNA4); got ${ARCH}" >&2
       exit 1 ;;
esac

bash build.sh "${ARCH}"
echo
./gemm_ozaki
