# C# (`csharpc` LLVM) — Levenshtein Benchmark

Pure C# entries compiled with **[`csharpc`](https://github.com/jonathanperis/csharpc)** ([overview & docs](https://jonathanperis.dev/csharpc/)) — a C# front-end for LLVM (`Roslyn CFG -> LLVM IR -> native executable`) — evaluated on the `bddicken/languages` 72-word Levenshtein corpus (`levenshtein-words.txt`, 2,556 unordered pairs, exact checksum **`554324`**).

This repository ships two clean, standalone C# implementations that compile identically under both `csharpc` and standard `.NET 11` (JIT and NativeAOT), with zero C/C++ helpers and zero inline assembly:

1. **`track-a/Program.cs` — Strict Single-Pair `O(min(m, n))` Wagner–Fischer**
   - Computes every pair independently inside `Distance(byte[] a, byte[] b)` with strictly `O(min(m, n))` stack memory and zero cross-call pre-allocation.
   - Evaluates Wagner–Fischer along anti-diagonals (`d = i + j`) using `Vector128<short>` + `Ssse3.AlignRight` (`vpalignr`), with 100% register-resident paths for `m <= 16`, `m <= 32`, and `m <= 64` that eliminate x86-64 store-to-load forwarding stalls.
2. **`track-b/Program.cs` — All-Pairs Bit-Parallel Myers / Hyyrö (Zero SIMD Intrinsics)**
   - **Zero** `System.Runtime.Intrinsics` or `Vector<T>` calls — 100% standard scalar/pointer C# loops.
   - Uses first-fit decreasing multi-block stack packing across 8 `ulong` lanes, 6-way ILP pipelined vertical carries (`PipeStack6_FirstPtr` / `PipeStack6_LastPtr`), a lane-preserving tall-word table cache, unpacked 32-bit `uint` kernels (`Flat32`) for `<= 32 B` patterns, and multi-text interleaving (`T=4` / `T=2`).
   - LLVM auto-vectorizes the pure C# loops directly into 512-bit AVX-512 (`zmm`, `vpternlogq`, `vpshldq`, zero `vpextrq`).
   - Supports CLI options `<run_ms> <warmup_ms> <input_file> [--threads N | --mt] [--shortcuts]`.

## Hardware & Toolchains

- **CPU:** AMD EPYC 9354P (Zen 4, 4 vCPUs, AVX2 + AVX-512F/BW/DQ/VL/VBMI/VBMI2/VPOPCNTDQ)
- **OS:** Linux x86-64 (Ubuntu 24.04)
- **Compilers:** `csharpc -O2 --cpu native` (LLVM 18.1.3), `.NET 11.0.100` (JIT & NativeAOT `/p:PublishAot=true /p:OptimizationPreference=Speed /p:IlcInstructionSet=native`), `gcc 13.3.0 -O3`, `clang++ 18.1.3 -O3 -march=native`
- **Protocol:** `10000` ms timed / `2000` ms warmup on `levenshtein-words.txt` (every entry verified against `bddicken/languages/levenshtein/check-output.sh`, exact sum `554324`).

## Results

### Track A — Official `bddicken/languages` Strict `O(min(m, n))` Wagner–Fischer (1T)

| Implementation | Compiler / Runtime | Mean (ms) | Min (ms) | Runs | vs Official C | Stripped Size |
|---|---|---:|---:|---:|---:|---:|
| Official C (`levenshtein.c`) | `gcc 13.3 -O3` | 66.52 | 63.21 | 151 | 1.00× | 18.1 KiB |
| Official unmodified C# (`code.cs`) | `.NET 11 JIT` | 128.23 | 108.41 | 78 | 0.52× | — |
| Official unmodified C# (`code.cs`) | `.NET 11 NativeAOT` | 124.17 | 109.45 | 81 | 0.54× | 1,590.9 KiB |
| Official unmodified C# (`code.cs`) | **`C# (csharpc LLVM)`** | **93.80** | **83.50** | **107** | 0.71× | **422.7 KiB** |
| Strict 1-row scalar WF (`S = i+j-D`, 4-row)* | `.NET 11 NativeAOT` | 92.86 | 77.10 | 108 | 0.72× | 1,562.2 KiB |
| Strict 1-row scalar WF (`S = i+j-D`, 4-row)* | `.NET 11 JIT` | 70.02 | 61.90 | 143 | 0.95× | — |
| Strict 1-row scalar WF (`S = i+j-D`, 4-row)* | **`C# (csharpc LLVM)`** | **36.11** | **29.34** | **277** | **1.84× faster** | **411.6 KiB** |
| **`track-a/Program.cs` (Anti-diag SIMD WF)** | `.NET 11 NativeAOT` | 6.55 | 4.84 | 1,527 | 10.15× faster | 1,566.2 KiB |
| **`track-a/Program.cs` (Anti-diag SIMD WF)** | `.NET 11 JIT` | 6.03 | 4.90 | 1,659 | 11.03× faster | — |
| **`track-a/Program.cs` (Anti-diag SIMD WF)** | **`C# (csharpc LLVM)`** | **5.98** | **4.75** | **1,673** | **11.13× faster** | **427.6 KiB** |

*\*Measured on the exact same strict 1-row scalar Wagner–Fischer source (UTF-8 bytes, `stackalloc`, 4-row register tiling); `track-a/Program.cs` ships the `5.98 ms` SIMD WF winner.*

### Track B — All-Pairs Levenshtein Race (72 words / 2,556 pairs, Checksum `554324`)

| Implementation | Mode | Compiler / Runtime | Mean (µs) | Min (µs) | Runs | vs `can1357` C++ | Stripped Size |
|---|---|---|---:|---:|---:|---:|---:|
| `can1357` C++ (`ext_vector_type`) | 1T OFF | `clang++ 18 -O3 -march=native` | 436.0 | 349.1 | 22,935 | 1.00× | 120.9 KiB |
| `track-b/Program.cs` (0 SIMD intrinsics) | 1T OFF | `.NET 11 NativeAOT` | 5,257.6 | 4,299.2 | 1,903 | 0.08× | 1,702.6 KiB |
| `track-b/Program.cs` (0 SIMD intrinsics) | 1T OFF | `.NET 11 JIT` | 4,414.1 | 3,463.3 | 2,266 | 0.10× | — |
| Explicit `Vector512` C# ceiling* | 1T OFF | `.NET 11 NativeAOT` | 449.5 | 395.0 | 22,248 | 0.97× | 1,622.6 KiB |
| Explicit `Vector512` C# ceiling* | 1T OFF | `.NET 11 JIT` | 565.3 | 489.1 | 17,689 | 0.77× | — |
| **`track-b/Program.cs` (0 SIMD intrinsics)** | **1T OFF** | **`C# (csharpc LLVM)`** | **302.4** | **256.9** | **33,073** | **1.44× faster** | **600.1 KiB** |
| **`track-b/Program.cs` (0 SIMD intrinsics)** | **1T ON** | **`C# (csharpc LLVM)`** | **267.2** | **226.7** | **37,429** | **1.63× faster** | **600.1 KiB** |
| **`track-b/Program.cs` (0 SIMD intrinsics)** | **3T OFF** | **`C# (csharpc LLVM)`** | **222.0** | **117.9** | **45,049** | **1.96× faster** | **600.1 KiB** |
| **`track-b/Program.cs` (0 SIMD intrinsics)** | **3T ON** | **`C# (csharpc LLVM)`** | **193.1** | **118.2** | **51,791** | **2.26× faster** | **600.1 KiB** |
| **`track-b/Program.cs` (0 SIMD intrinsics)** | **4T OFF** | **`C# (csharpc LLVM)`** | 289.4† | **115.1** | 34,551 | 1.51× faster | **600.1 KiB** |
| **`track-b/Program.cs` (0 SIMD intrinsics)** | **4T ON** | **`C# (csharpc LLVM)`** | 376.5† | **107.4** | 26,559 | 1.16× faster | **600.1 KiB** |

*\*Reference `.NET 11` implementation written with explicit `Vector512<ulong>` / `Vector512<uint>` intrinsics to measure RyuJIT's AVX-512 ceiling on this CPU.*
*†On a 4-vCPU KVM guest, running 3 threads (`--threads 3`) leaves 1 vCPU free for host/kernel timer interrupts (max latency `6.1 ms`, mean `222.0 µs` OFF / `193.1 µs` ON), whereas 4 busy threads on 4 vCPUs incur occasional 28–34 ms hypervisor preemption stalls despite lower minimums (`115.1 µs` / `107.4 µs`).*

## LLVM AVX-512 Auto-Vectorization Proof (`objdump -d`)

Even though `track-b/Program.cs` contains **zero** SIMD intrinsics, `csharpc -O2 --cpu native` promotes the fixed-width `stackalloc` lane arrays into SSA `<8 x i64>` / `<16 x i32>` vectors and emits full 512-bit AVX-512 (`zmm`, `vpternlogq`, `vpshldq`) with zero `vpextrq` scalarizations and near-zero stack spills:

| Kernel (`track-b/Program.cs`, `--no-strip`) | Total Lines | `zmm` Ops | `vpternlog` | `vpshldq` | `vpextrq` | `rsp` Refs |
|---|---:|---:|---:|---:|---:|---:|
| `PipeStack6_FirstPtr` | 807 | 562 | 113 | 58 | **0** | 7 |
| `PipeStack6_LastPtr` | 790 | 566 | 113 | 66 | **0** | 3 |
| `Flat32_K2_T4` | 1,216 | 920 | 264 | — | **0** | 6 |
| `PackedK4_T2` | 818 | 656 | 164 | — | **0** | 17 |

## Reproduce

```bash
# Default: 10000 ms run, 2000 ms warmup, verifies exact checksum 554324 on every binary
./bench.sh

# Quick run (2000 ms run, 500 ms warmup)
./bench.sh 2000 500

# Specify custom csharpc binary path
CSHARPC=/path/to/csharpc ./bench.sh
```

`bench.sh` automatically downloads `levenshtein-words.txt` from the pinned commit of `bddicken/languages` and verifies its SHA-256 if it is not present locally.

## License

Project benchmark code and scripts (`track-a/`, `track-b/`, `bench.sh`): MIT — see [LICENSE](LICENSE). The external `levenshtein-words.txt` corpus is fetched on demand from [`bddicken/languages`](https://github.com/bddicken/languages) and is not redistributed in this repository.
