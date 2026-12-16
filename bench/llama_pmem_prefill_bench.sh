#!/bin/sh
# Zero-GPU Optane PMem prefill/decode benchmark sweep for big GGUF models.
#
# Usage: llama_pmem_prefill_bench.sh MODEL OUTPUT_DIR [LLAMA_BENCH_BIN]
#   MODEL          path to the .gguf on the Optane fsdax mount
#   OUTPUT_DIR     where per-config .log files and check-tensors output land
#   LLAMA_BENCH_BIN  optional; defaults to llama-bench on PATH
#
# Each config runs llama-bench with -p 512 -n 128 -r 3 and is saved as <name>.log.
# The first step is an integrity pass: llama-cli --check-tensors (finds
# LLAMA_CLI_BIN or llama-cli on PATH). Config sweep:
#   baseline-dec9  the 2026-12-09 flags (-lm mmap --repack 0 -fa 1 -t 24)
#   t48 / t96      thread scaling
#   t96-fa0        flash attention off
#   t96-b1024/b2048  batch-size scaling for prefill
#
# Measured on a 2x Xeon Gold 5318Y with one 256 GB Optane PMem 200 DIMM
# (ext4 dax=always) in 2026-12-16:
#   405B IQ3_XS: best prefill t24+fa1 (pp512 3.47 t/s); more threads hurt
#   (t48 2.80, t96 2.58, numa0-t24 3.25); fa0 drops prefill to 1.67; batch
#   does not move it (bandwidth-bound). Decode is Optane-bound: tg8 ~0.04 t/s
#   because 156.5 GiB of weights > 128 GB DRAM, so every token re-reads the
#   DIMM. Use -n 8 (not -n 128) for models larger than DRAM or the decode leg
#   alone takes hours.
set -eu
MODEL=${1:?model path required}
OUT=${2:?output dir required}
BENCH=${3:-$(command -v llama-bench)}
CLI=${LLAMA_CLI_BIN:-$(command -v llama-cli || true)}
DECODE_N=${DECODE_N:-128}

mkdir -p "$OUT"

if [ -n "$CLI" ] && [ -x "$CLI" ]; then
  echo "== check-tensors $(date -u +%H:%M:%S)"
  "$CLI" -m "$MODEL" --check-tensors -n 0 2>&1 | tee "$OUT/check-tensors.log"
fi

run() {
  name=$1; shift
  echo "== $name $(date -u +%H:%M:%S): llama-bench $*"
  "$BENCH" -m "$MODEL" "$@" -p 512 -n "$DECODE_N" -r 3 2>&1 | tee "$OUT/$name.log"
}

run baseline-dec9 -lm mmap --repack 0 -fa 1 -t 24
run t48          -lm mmap --repack 0 -fa 1 -t 48
run t96          -lm mmap --repack 0 -fa 1 -t 96
run t96-fa0      -lm mmap --repack 0 -fa 0 -t 96
run t96-b1024    -lm mmap --repack 0 -fa 1 -t 96 -b 1024
run t96-b2048    -lm mmap --repack 0 -fa 1 -t 96 -b 2048
echo "== sweep complete $(date -u +%H:%M:%S)"
