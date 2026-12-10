#!/usr/bin/env bash
# SH-CUDA-01 test router (docs/sh_cuda_01_contract.md, "Running the SH driver tests on the GPU").
#
# Use it as the DENISE executable of the test suite to run every invocation that the CUDA SH
# path supports on the GPU and everything else on the CPU, e.g.
#
#   ROUTE_CPU=$PWD/bin/denise ROUTE_CUDA=$PWD/bin/denise_cuda ROUTE_LOG=/tmp/route.log \
#     python3 -m pytest tests/test_sh_s2_data_operators.py --denise-bin tests/utilities/sh_cuda_route.sh
#
# Supported on CUDA (the preflight of src/SH/sh_backend.c): PHYSICS 5, MODE 0 or 1, L >= 1,
# FD_ORDER 4 or 8, one process (NPROCX = NPROCY = 1, MPI world size 1), BOUNDARY 0, SNAP 0,
# SEISMO 1, no DENISE_SH_EXACT_SEGMENTS_VERIFY.  Every decision is appended to ROUTE_LOG
# ("cuda ..." or "cpu ...").  The router only chooses the program; it never changes inputs.
set -u
par="${1:-}"
: "${ROUTE_CPU:?set ROUTE_CPU to the CPU denise}"
: "${ROUTE_CUDA:?set ROUTE_CUDA to denise_cuda}"
log="${ROUTE_LOG:-/dev/null}"
# both parameter styles: "text (KEY) = value" and " KEY =value"
get() { grep -m1 -E "(^|[ (])$1\)? *= *" "$par" 2>/dev/null | sed -E 's/.*= *//; s/[ ,].*//'; }
physics=$(get PHYSICS); mode=$(get MODE); l=$(get L); fd=$(get FD_ORDER)
px=$(get NPROCX); py=$(get NPROCY); bnd=$(get BOUNDARY); snap=$(get SNAP); seismo=$(get SEISMO)
world=${OMPI_COMM_WORLD_SIZE:-${PMI_SIZE:-1}}
target=cpu
if [ "$physics" = "5" ] && { [ "$mode" = "0" ] || [ "$mode" = "1" ]; } \
   && [ -n "$l" ] && [ "$l" -ge 1 ] 2>/dev/null \
   && { [ "$fd" = "4" ] || [ "$fd" = "8" ]; } && [ "$px" = "1" ] && [ "$py" = "1" ] \
   && [ "$world" = "1" ] && [ "$bnd" = "0" ] && [ "$snap" = "0" ] && [ "$seismo" = "1" ] \
   && [ -z "${DENISE_SH_EXACT_SEGMENTS_VERIFY:-}" ]; then
  target=cuda
fi
echo "$target physics=$physics mode=$mode L=$l fd=$fd np=${px}x${py} world=$world par=$par" >> "$log"
if [ "$target" = cuda ]; then
  DENISE_SH_BACKEND=cuda exec "$ROUTE_CUDA" "$@"
fi
unset DENISE_SH_BACKEND
exec "$ROUTE_CPU" "$@"
