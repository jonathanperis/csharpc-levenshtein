# X Thread Draft — C# (`csharpc` LLVM) Levenshtein Benchmark

## Post 1 (Hook + Track B & Track A headline numbers)

Jumping into the Levenshtein benchmark race with C# compiled through `csharpc` (my C# front-end for LLVM: Roslyn CFG → LLVM IR → native binary).

Same 72-word corpus (`levenshtein-words.txt`, 2,556 pairs, exact checksum `554324`, Zen 4, 10s timed / 2s warmup):

**Official `bddicken/languages` (strict `O(min(m, n))` Wagner–Fischer):**
- Official C (`gcc -O3`): `66.52 ms`
- Unmodified C# `code.cs`: `.NET 11 JIT` `128.23 ms` → `.NET 11 AOT` `124.17 ms` (`1.59 MB`) → **`csharpc` `93.80 ms` (`423 KB`)**
- Strict 1-row scalar WF in C#: **`csharpc` `36.11 ms`** (`29.34 ms` min, **1.84× faster than Official C**, `412 KB`)
- Strict anti-diagonal SIMD WF in C#: **`csharpc` `5.98 ms`** (`4.75 ms` min, **11.1× faster than Official C**, `428 KB`)

**All-Pairs Race (100% pure C#, ZERO SIMD intrinsics, ZERO C/C++ helpers):**
- `can1357` C++ (`clang++ -O3 -march=native`, 1T): `436.0 µs` (`349.1 µs` min)
- **`csharpc` pure C# Myers/Hyyrö (1T, shortcuts OFF): `302.4 µs`** (`256.9 µs` min — **1.44× faster than C++**, **17.4× faster than `.NET 11 NativeAOT` on the exact same source**, `600 KB`)
- **`csharpc` pure C# (1T, shortcuts ON): `267.2 µs`** (`226.7 µs` min)
- **`csharpc` pure C# (3T): `222.0 µs` OFF / `193.1 µs` ON** (`117.9 µs` min; 4T min `107.4 µs`)

## Post 2 (Why `csharpc` beats `.NET 11 NativeAOT` by 17.4× on the exact same C# source)

The wild part of the Track B entry: `track-b/Program.cs` has **zero** `System.Runtime.Intrinsics` or `Vector<T>` calls — just plain `for (int l = 0; l < 8; l++)` loops over fixed `stackalloc` lane arrays.

- On `.NET 11 NativeAOT`, RyuJIT keeps those loops scalar: `5,257.6 µs` (`1.70 MB`). Even a hand-written explicit `Vector512<ulong>` C# version on `.NET 11 AOT` hit `449.5 µs` (`1.62 MB`).
- On `csharpc -O2 --cpu native`, LLVM SROA-promotes the `stackalloc` arrays straight into `<8 x i64>` / `<16 x i32>` registers and auto-vectorizes the Myers recurrence into 512-bit AVX-512:
  - `PipeStack6_FirstPtr`: `562 zmm`, `113 vpternlogq`, `58 vpshldq`, `0 vpextrq`
  - `Flat32_K2_T4`: `920 zmm`, `264 vpternlogd`, `0 vpextrq`
- Result: **302.4 µs** (`1.49×` faster than `.NET 11 AOT`'s explicit `Vector512` ceiling) in a **600 KB** stripped binary.

## Post 3 (Links + Reproducibility)

Everything is reproducible on Linux x86-64 with `./bench.sh` (verifies exact checksum `554324` on every run):
- `csharpc` compiler: https://github.com/jonathanperis/csharpc
- Architecture & docs: https://jonathanperis.dev/csharpc/
- Standalone Levenshtein showcase (Track A + Track B): https://github.com/jonathanperis/csharpc-levenshtein
- Official `bddicken/languages` PRs: https://github.com/bddicken/languages/pull/438 (`C# (csharpc LLVM)` target) & https://github.com/bddicken/languages/pull/439 (strict scalar WF optimization)
