#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
CORPUS="$ROOT/levenshtein-words.txt"
CORPUS_URL="https://raw.githubusercontent.com/bddicken/languages/48fce55eef1aab3d88cbc969ae0824d6fca31fcc/levenshtein/levenshtein-words.txt"
CORPUS_SHA256="d56994d755a1c7f7e89a6a35994c58b448ea664e822fb8c81b30d7a7a34967cb"
OUT="$ROOT/out"
RUN_MS="${1:-10000}"
WARMUP_MS="${2:-2000}"
CSHARPC="${CSHARPC:-csharpc}"
EXPECTED_SUM=554324

sha256_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    shasum -a 256 "$1" | awk '{print $1}'
  fi
}

ensure_corpus() {
  if [ ! -f "$CORPUS" ]; then
    echo "Downloading levenshtein-words.txt from bddicken/languages (pinned commit)..."
    if ! curl -fsSL "$CORPUS_URL" -o "$CORPUS.tmp"; then
      rm -f "$CORPUS.tmp"
      echo "ERROR: failed to download $CORPUS_URL (if offline, place the file at $CORPUS)." >&2
      exit 1
    fi
    mv "$CORPUS.tmp" "$CORPUS"
  fi
  local actual
  actual="$(sha256_file "$CORPUS")"
  if [ "$actual" != "$CORPUS_SHA256" ]; then
    echo "ERROR: SHA-256 mismatch for $CORPUS (expected $CORPUS_SHA256, got $actual)." >&2
    exit 1
  fi
}

mkdir -p "$OUT"
ensure_corpus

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
