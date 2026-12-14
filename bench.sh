#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
CORPUS="$ROOT/levenshtein-words.txt"
OUT="$ROOT/out"
RUN_MS="${1:-10000}"
WARMUP_MS="${2:-2000}"
CSHARPC="${CSHARPC:-csharpc}"
EXPECTED_SUM=554324

mkdir -p "$OUT"

verify_and_print() {
  local label="$1"
  shift
  local line
  line=$("$@")
  local sum
  sum="${line##*,}"
  if [ "$sum" != "$EXPECTED_SUM" ]; then
    echo "FAIL [$label]: expected checksum $EXPECTED_SUM, got $sum ($line)" >&2
    exit 1
  fi
  printf "%-36s | %s | PASS\n" "$label" "$line"
}

echo "Building Track A (strict O(min(m, n)) Wagner-Fischer) and Track B (pure C# Myers/Hyyro)..."
if command -v "$CSHARPC" >/dev/null 2>&1; then
  "$CSHARPC" "$ROOT/track-a/Program.cs" -O2 --cpu native -o "$OUT/track-a-csharpc"
  "$CSHARPC" "$ROOT/track-b/Program.cs" -O2 --cpu native -o "$OUT/track-b-csharpc"
  HAS_CSHARPC=1
else
  echo "Note: csharpc not found on PATH (set CSHARPC=/path/to/csharpc to benchmark csharpc)."
  HAS_CSHARPC=0
fi

if command -v dotnet >/dev/null 2>&1; then
  dotnet publish "$ROOT/track-a/TrackA.csproj" -c Release -o "$OUT/track-a-jit" >/dev/null
  dotnet publish "$ROOT/track-a/TrackA.csproj" -c Release -o "$OUT/track-a-aot" /p:PublishAot=true /p:OptimizationPreference=Speed /p:IlcInstructionSet=native >/dev/null
  dotnet publish "$ROOT/track-b/TrackB.csproj" -c Release -o "$OUT/track-b-jit" >/dev/null
  dotnet publish "$ROOT/track-b/TrackB.csproj" -c Release -o "$OUT/track-b-aot" /p:PublishAot=true /p:OptimizationPreference=Speed /p:IlcInstructionSet=native >/dev/null
  HAS_DOTNET=1
else
  HAS_DOTNET=0
fi

echo ""
echo "=== Benchmark Results (run=${RUN_MS}ms, warmup=${WARMUP_MS}ms, corpus=72 words / 2556 pairs, checksum=${EXPECTED_SUM}) ==="
echo "Format: mean_ms,std_dev_ms,min_ms,max_ms,runs,checksum"
echo ""

if [ "$HAS_CSHARPC" = "1" ]; then
  verify_and_print "Track A — C# (csharpc LLVM)"        "$OUT/track-a-csharpc" "$RUN_MS" "$WARMUP_MS" "$CORPUS"
fi
if [ "$HAS_DOTNET" = "1" ]; then
  verify_and_print "Track A — C# (.NET NativeAOT)"      "$OUT/track-a-aot/TrackA" "$RUN_MS" "$WARMUP_MS" "$CORPUS"
  verify_and_print "Track A — C# (.NET JIT)"            "$OUT/track-a-jit/TrackA" "$RUN_MS" "$WARMUP_MS" "$CORPUS"
fi

echo ""
if [ "$HAS_CSHARPC" = "1" ]; then
  verify_and_print "Track B — csharpc (1T OFF)"         "$OUT/track-b-csharpc" "$RUN_MS" "$WARMUP_MS" "$CORPUS"
  verify_and_print "Track B — csharpc (1T ON)"          "$OUT/track-b-csharpc" "$RUN_MS" "$WARMUP_MS" "$CORPUS" --shortcuts
  verify_and_print "Track B — csharpc (3T OFF)"         "$OUT/track-b-csharpc" "$RUN_MS" "$WARMUP_MS" "$CORPUS" --threads 3
  verify_and_print "Track B — csharpc (3T ON)"          "$OUT/track-b-csharpc" "$RUN_MS" "$WARMUP_MS" "$CORPUS" --threads 3 --shortcuts
  verify_and_print "Track B — csharpc (4T OFF)"         "$OUT/track-b-csharpc" "$RUN_MS" "$WARMUP_MS" "$CORPUS" --threads 4
  verify_and_print "Track B — csharpc (4T ON)"          "$OUT/track-b-csharpc" "$RUN_MS" "$WARMUP_MS" "$CORPUS" --threads 4 --shortcuts
fi
if [ "$HAS_DOTNET" = "1" ]; then
  verify_and_print "Track B — .NET NativeAOT (1T OFF)"  "$OUT/track-b-aot/TrackB" "$RUN_MS" "$WARMUP_MS" "$CORPUS"
  verify_and_print "Track B — .NET JIT (1T OFF)"        "$OUT/track-b-jit/TrackB" "$RUN_MS" "$WARMUP_MS" "$CORPUS"
fi
