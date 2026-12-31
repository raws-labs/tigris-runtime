#!/usr/bin/env bash
# Fuzz the plan loader and run what it accepts: scripts/fuzz.sh SECONDS
# Findings go to build-fuzz/artifacts/; `build-fuzz/fuzz-loader FILE` repeats one.
set -euo pipefail
cd "$(dirname "$0")/.."

FLAGS=(-std=c99 -O1 -Wall -Wextra -Wpedantic -Werror -ffp-contract=off
       -fsanitize=address,undefined -fno-omit-frame-pointer -Iinclude)
mkdir -p build-fuzz/artifacts
objects=()
for source in executor mem lz4 kernels kernels_s8; do
  clang "${FLAGS[@]}" -fsanitize=fuzzer-no-link \
        -fno-sanitize=signed-integer-overflow,float-cast-overflow \
        -c "src/tigris_$source.c" -o "build-fuzz/$source.o"
  objects+=("build-fuzz/$source.o")
done
clang "${FLAGS[@]}" -fsanitize=fuzzer test/fuzz_loader.c src/tigris_loader.c \
      src/tigris_band.c src/tigris_iface.c "${objects[@]}" -lm -o build-fuzz/fuzz-loader

python3 test/make_fuzz_corpus.py build-fuzz/corpus
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
  build-fuzz/fuzz-loader build-fuzz/corpus -max_total_time="$1" -timeout=10 \
  -artifact_prefix=build-fuzz/artifacts/
