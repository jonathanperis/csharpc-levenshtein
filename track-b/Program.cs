using System.Diagnostics;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;

[module: SkipLocalsInit]

var runMs = int.Parse(args[0]);
var warmupMs = int.Parse(args[1]);
var inputPath = args[2];
int threads = 1;
bool useShortcuts = false;
for (int a = 3; a < args.Length; a++)
{
    if (args[a] == "--mt") threads = Environment.ProcessorCount;
    else if (args[a] == "--threads" && a + 1 < args.Length) threads = Math.Max(1, int.Parse(args[++a]));
    else if (args[a] == "--shortcuts") useShortcuts = true;
}

var lines = File.ReadAllLines(inputPath);
var words = new byte[lines.Length][];
for (int i = 0; i < lines.Length; i++)
    words[i] = Encoding.UTF8.GetBytes(lines[i]);

using var pool = threads > 1 ? new SpinWorkerPool(threads) : null;

Bench.Run(() => MyersV5.ComputeAllPairs(words, useShortcuts, pool), warmupMs);
var result = Bench.Run(() => MyersV5.ComputeAllPairs(words, useShortcuts, pool), runMs);

long sum = 0;
var arr = result.Result;
for (int i = 0; i < arr.Length; i++)
    sum += arr[i];

Console.WriteLine($"{result.MeanMs:F6},{result.StdDevMs:F6},{result.MinMs:F6},{result.MaxMs:F6},{result.Runs},{sum}");

// Pure C# Track B v5 — Hybrid Zero-Waste Pipelined Myers/Hyyro Engine:
// 1. Multi-block words (>64B) use first-fit decreasing stack packing into W=8 lanes (100% lane utilization
//    on levenshtein-words.txt: 4x750B + 7 medium-long + 26 longest single-block words = 96/96 slots!),
//    executed with 6-way ILP pipelined Strip<6> (zero serial carry chain inside a tick, split ulong* carry
//    stores -> 2x vmovdqu64, vpternlogq $0xca, vpshldq $1, zero register spills!).
// 2. Remaining short words (<=64B) use best-fit multi-pattern lane packing (multiple patterns per 64-bit lane
//    with top-bit carry-blocking masks) + multi-text interleaving (T=4 or T=2 texts side-by-side in zmm regs!).
// 3. Single flat aligned arena allocation, branchless O(1) upper-triangle indexing, cache-line-padded 4T spin pool.
static unsafe class MyersV5
{
    const int W = 8; // 8 x ulong = 512 bits (AVX-512 zmm)
    const ulong TOP64 = 1UL << 63;

    struct WordMeta
    {
        public int OrigIdx;
        public int IdOffset;
        public int Len;
        public int Blocks;
        public int Rank;
        public int Group;
        public int PeqOffset; // offset in peq (ulongs) for >64B words, or flat index for <=64B
        public byte Uniform;
        public byte UniformId;
    }

    struct PackedPlace
    {
        public int SortedIdx;
        public int Lane;
        public ulong Live;
    }

    struct StackPlace
    {
        public int SortedIdx;
        public int Lane;
        public int H0;
    }

    struct SharedCtx
    {
        public int Count;
        public int ActiveCount;
        public int Alpha;
        public int Longest;
        public byte* Ids;
        public WordMeta* Active;   // length-sorted non-uniform, non-empty words
        public int* BaseOff;
        public int* OutPtr;
        public WordMeta* Uniforms;
        public int NUniforms;
        public int UseShortcuts;

        public int ShortEnd;       // Active[0..ShortEnd) are <=64B, Active[ShortEnd..ActiveCount) are >64B
        public int SinglePeqBase;  // first index stored in SinglePeq
        public int SinglePeqStride;// ShortEnd - SinglePeqBase
        public ulong* SinglePeq;   // [alpha][SinglePeqStride] unpacked masks for single-block words (for fast stack fill)
        public ulong* MultiPeq;    // per multi-block word: [alpha][blocks]

        // Packed short table for multi-text flat passes:
        // Two views:
        // - Full packed table for short texts (Active[0..ShortEnd))
        // - Prefix packed table for remaining short words not absorbed into tall stacks!
        // Even cleaner: pack Active[0..ShortEnd) into lanes; for each long text, if stack absorbs top `absorbed`
        // single-block words (Active[ShortEnd - absorbed .. ShortEnd)), the remaining Active[0 .. remCount)
        // are packed in `RemTable` (built ONCE for the exact `remCount` of the tall texts, or full `ShortTable`!).
        public ulong* FullShortTable;
        public ulong* FullShortTops;
        public int FullShortK;
        public int FullShortStride;
        public PackedPlace* FullShortPlaces;

        public int TallRemCount;     // remaining short words after tall stack absorption (e.g. 30 for OFF, 4 for ON)
        public int Short32End;       // Active[0..Short32End) are <= 32B (for unpacked 10-op Flat32!)
        public uint* Flat32Tbl;      // [alpha][Flat32Stride]
        public uint* Flat32Live;     // [Flat32Stride]
        public int Flat32K;
        public int Flat32Stride;
        public int RemUseFlat32;     // 1 if RemShort uses Flat32 (+ scalar tail for any 33..64B stragglers)
        public int RemFlat32Count;   // count of <=32B words in RemShort (<= TallRemCount)
        public ulong* RemShortTable;
        public ulong* RemShortTops;
        public int RemShortK;
        public int RemShortStride;
        public PackedPlace* RemShortPlaces;

        // Task arrays
        public int* LongTexts;     // texts with len > 64 (descending length order)
        public int NLongTexts;
        public int* RemTexts;      // long texts that need RemShortTable pass
        public int NRemTexts;
        public int NextTask;
        public int TotalTasks;
        // Task layout:
        // [0 .. NLongTexts) : stacked multi-block pass for LongTexts[i]
        // [NLongTexts .. NLongTexts + NRemGroups) : rem-short groups for long texts
        // [.. + NShort32Groups) : Flat32 groups for <=32B short texts
        // [.. + NShortGroups) : packed short multi-text groups for >32B short & extraFull texts
        public int NShort32Groups;
        public int Short32GroupSize;
        public int NShortGroups;
        public int NRemGroups;
        public int ShortGroupSize;
        public int RemGroupSize;
        public int* RemTextIndices; // Active indices of long texts needing rem short pass (sorted ascending length!)
        public int* RemTextNeed;
        public int* FullTextIndices;
        public int* FullTextNeed;
        public int NFullTexts;
        public byte* WorkerScratch;
        public nuint WorkerScratchStride;    // how many short words each RemText needs (<= TallRemCount)
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static nuint Align64(nuint n) => (n + 63) & ~(nuint)63;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void Put(int* outPtr, int* baseOff, int a, int b, int d)
    {
        int slot = a < b ? baseOff[a] + b : baseOff[b] + a;
        outPtr[slot] = d;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static bool TieText(WordMeta x, WordMeta y)
    {
        int d = y.Rank - x.Rank;
        return d > 0 ? 2 * d <= x.Group : -2 * d > x.Group;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static int[] ComputeAllPairs(byte[][] words, bool useShortcuts, SpinWorkerPool? pool)
    {
        int count = words.Length;
        int pairCount = (count * (count - 1)) / 2;
        var outArr = new int[pairCount];
        if (count <= 1) return outArr;

        int totalLen = 0, longest = 0;
        for (int w = 0; w < count; w++)
        {
            int l = words[w].Length;
            totalLen += l;
            if (l > longest) longest = l;
        }

        int* baseOff = stackalloc int[count];
        int running = 0;
        for (int i = 0; i < count; i++)
        {
            baseOff[i] = running - (i + 1);
            running += (count - 1 - i);
        }

        byte* gid = stackalloc byte[256];
        new Span<byte>(gid, 256).Fill(0xFF);

        byte* idsHeap = null;
        byte* ids;
        if (totalLen <= 32768) { byte* s = stackalloc byte[totalLen + 64]; ids = s; }
        else { idsHeap = (byte*)NativeMemory.Alloc((nuint)(totalLen + 64)); ids = idsHeap; }

        WordMeta* allMeta = stackalloc WordMeta[count];
        WordMeta* active = stackalloc WordMeta[count];
        WordMeta* uniforms = stackalloc WordMeta[count];
        int* empties = stackalloc int[count];
        int nEmpties = 0, nUniforms = 0, nActive = 0;
        int alpha = 0, pos = 0;

        byte* arenaBuf = null;
        try
        {
            if (!useShortcuts)
            {
                for (int w = 0; w < count; w++)
                {
                    var wb = words[w];
                    int len = wb.Length;
                    WordMeta wm = default;
                    wm.OrigIdx = w; wm.IdOffset = pos; wm.Len = len; wm.Blocks = (len + 63) >> 6;
                    if (len > 0)
                    {
                        fixed (byte* src = wb)
                        {
                            byte* dst = ids + pos;
                            for (int i = 0; i < len; i++)
                            {
                                byte ch = src[i];
                                byte g = gid[ch];
                                if (g == 0xFF) { g = (byte)alpha++; gid[ch] = g; }
                                dst[i] = g;
                            }
                        }
                        active[nActive++] = wm;
                    }
                    else empties[nEmpties++] = w;
                    allMeta[w] = wm;
                    pos += len;
                }
            }
            else
            {
                for (int w = 0; w < count; w++)
                {
                    var wb = words[w];
                    int len = wb.Length;
                    WordMeta wm = default;
                    wm.OrigIdx = w; wm.IdOffset = pos; wm.Len = len; wm.Blocks = (len + 63) >> 6;
                    if (len > 0)
                    {
                        fixed (byte* src = wb)
                        {
                            byte first = src[0];
                            byte allSame = 1;
                            byte* dst = ids + pos;
                            for (int i = 0; i < len; i++)
                            {
                                byte ch = src[i];
                                if (ch != first) allSame = 0;
                                byte g = gid[ch];
                                if (g == 0xFF) { g = (byte)alpha++; gid[ch] = g; }
                                dst[i] = g;
                            }
                            if (allSame != 0) { wm.Uniform = 1; wm.UniformId = gid[first]; }
                        }
                    }
                    allMeta[w] = wm;
                    pos += len;
                    if (wm.Uniform != 0) uniforms[nUniforms++] = wm;
                    else if (len == 0) empties[nEmpties++] = w;
                    else active[nActive++] = wm;
                }
            }

            // Insertion sort `active` stably by length
            for (int i = 1; i < nActive; i++)
            {
                WordMeta key = active[i];
                int j = i - 1;
                while (j >= 0 && active[j].Len > key.Len)
                {
                    active[j + 1] = active[j];
                    j--;
                }
                active[j + 1] = key;
            }

            // Equal-length rank and group
            for (int r = 0; r < nActive;)
            {
                int e = r;
                int rlen = active[r].Len;
                while (e < nActive && active[e].Len == rlen) e++;
                int grp = e - r;
                for (int q = r; q < e; q++) { active[q].Rank = q - r; active[q].Group = grp; }
                r = e;
            }

            fixed (int* outPtr = outArr)
            {
                for (int ei = 0; ei < nEmpties; ei++)
                {
                    int e = empties[ei];
                    for (int other = 0; other < count; other++)
                    {
                        if (other == e) continue;
                        if (allMeta[other].Len == 0 && other < e) continue;
                        if (allMeta[other].Uniform != 0) continue;
                        Put(outPtr, baseOff, e, other, allMeta[other].Len);
                    }
                }

                if (useShortcuts && nUniforms > 0)
                {
                    for (int a = 0; a < nUniforms; a++)
                    {
                        WordMeta ua = uniforms[a];
                        for (int b = a + 1; b < nUniforms; b++)
                        {
                            WordMeta ub = uniforms[b];
                            int maxLen = ua.Len > ub.Len ? ua.Len : ub.Len;
                            int d = ua.UniformId == ub.UniformId
                                ? maxLen - (ua.Len < ub.Len ? ua.Len : ub.Len)
                                : maxLen;
                            Put(outPtr, baseOff, ua.OrigIdx, ub.OrigIdx, d);
                        }
                        for (int ei = 0; ei < nEmpties; ei++)
                            Put(outPtr, baseOff, ua.OrigIdx, empties[ei], ua.Len);
                    }
                }

                if (nActive <= 1)
                {
                    if (nActive == 1 && useShortcuts && nUniforms > 0)
                        ComputeUniformForText(outPtr, baseOff, ids, alpha, active[0], uniforms, nUniforms);
                    return outArr;
                }

                int short32End = 0;
                while (short32End < nActive && active[short32End].Len <= 32) short32End++;
                int shortEnd = short32End;
                while (shortEnd < nActive && active[shortEnd].Len <= 64) shortEnd++;

                // Unpacked 32-bit Flat32 table for <= 32B words (16 lanes/zmm, 10 ops/step!)
                int flat32K = short32End > 0 ? (short32End + 15) / 16 : 0;
                int flat32Stride = flat32K * 16;

                // Determine how many short words will be left over for tall texts vs absorbed into stacks
                // For every long text t in [shortEnd..nActive), we know its exact multi-block stack free slots!
                // Compute max remaining short count among long texts so we can pack `RemShortTable` tightly!
                int nLong = nActive - shortEnd;
                int* longTexts = stackalloc int[nLong + 1];
                int* remTextIndices = stackalloc int[nLong + 1];
                int* remTextNeed = stackalloc int[nLong + 1];
                int nRemTexts = 0;
                int maxRemShort = 0;
                int* extraFullTexts = stackalloc int[nLong + 1];
                int* extraFullNeed = stackalloc int[nLong + 1];
                int nExtraFull = 0;

                int* freeByLong = stackalloc int[nLong + 1];
                int maxAbsorbed = 0;
                for (int i = 0; i < nLong; i++)
                {
                    int f = CountStackFreeSlots(active, shortEnd, nActive, shortEnd + i);
                    freeByLong[i] = f;
                    if (f > maxAbsorbed) maxAbsorbed = f;
                }
                int tallCutoff = maxAbsorbed >= 16 ? (maxAbsorbed - 4) : 0;

                for (int i = 0; i < nLong; i++)
                {
                    int t = shortEnd + i;
                    int rem = shortEnd - freeByLong[i];
                    if (rem <= 0) continue;
                    if (tallCutoff > 0 && freeByLong[i] >= tallCutoff)
                    {
                        remTextIndices[nRemTexts] = t;
                        remTextNeed[nRemTexts] = rem;
                        nRemTexts++;
                        if (rem > maxRemShort) maxRemShort = rem;
                    }
                    else
                    {
                        extraFullTexts[nExtraFull] = t;
                        extraFullNeed[nExtraFull] = rem;
                        nExtraFull++;
                    }
                }
                // Descending length order for long text stack tasks
                for (int i = 0; i < nLong; i++) longTexts[i] = nActive - 1 - i;

                // Pack short tables
                PackedPlace* fullPlaces = stackalloc PackedPlace[shortEnd + 1];
                int fullK = 0, fullStride = 0;
                if (shortEnd > 1)
                {
                    int fullLanes = PackShortPatterns(active, shortEnd, fullPlaces);
                    fullK = (fullLanes + W - 1) / W;
                    fullStride = fullK * W;
                }

                // Use Flat32 for RemShort whenever all or nearly all rem words are <= 32B (e.g. 29 <=32B + <=2 stragglers!)
                int remFlat32Count = Math.Min(maxRemShort, short32End);
                bool remUseFlat32 = maxRemShort > 0 && short32End > 0 && (maxRemShort - remFlat32Count) <= 2 && flat32K <= 2;

                // If maxRemShort < shortEnd and not using Flat32, build ultra-tight RemShortTable
                PackedPlace* remPlaces = stackalloc PackedPlace[maxRemShort + 1];
                int remK = 0, remStride = 0;
                bool reuseFullAsRem = !remUseFlat32 && (maxRemShort == shortEnd && fullStride > 0);
                if (maxRemShort > 0 && !remUseFlat32 && !reuseFullAsRem)
                {
                    int remLanes = PackShortPatterns(active, maxRemShort, remPlaces);
                    remK = (remLanes + W - 1) / W;
                    remStride = remK * W;
                }
                else if (reuseFullAsRem)
                {
                    remK = fullK;
                    remStride = fullStride;
                    for (int i = 0; i < maxRemShort; i++) remPlaces[i] = fullPlaces[i];
                }

                // Multi-block PEQ offsets
                int totalMultiMasks = 0;
                for (int i = shortEnd; i < nActive; i++)
                {
                    active[i].PeqOffset = totalMultiMasks;
                    totalMultiMasks += alpha * active[i].Blocks;
                }

                // ONE single aligned allocation for all shared read-only tables!
                int singlePeqBase = remUseFlat32 ? remFlat32Count : 0;
                int singlePeqStride = Math.Max(0, shortEnd - singlePeqBase);
                nuint bytesFlat32Tbl = flat32Stride > 0 ? Align64((nuint)(alpha * flat32Stride * sizeof(uint))) : 0;
                nuint bytesFlat32Live = flat32Stride > 0 ? Align64((nuint)(flat32Stride * sizeof(uint))) : 0;
                nuint bytesSinglePeq = (singlePeqStride > 0 && nLong > 0) ? Align64((nuint)(alpha * singlePeqStride * sizeof(ulong))) : 0;
                nuint bytesMultiPeq = totalMultiMasks > 0 ? Align64((nuint)(totalMultiMasks * sizeof(ulong))) : 0;
                nuint bytesFullTbl = fullStride > 0 ? Align64((nuint)(alpha * fullStride * sizeof(ulong))) : 0;
                nuint bytesFullTop = fullStride > 0 ? Align64((nuint)(fullStride * sizeof(ulong))) : 0;
                nuint bytesRemTbl = (!remUseFlat32 && !reuseFullAsRem && remStride > 0) ? Align64((nuint)(alpha * remStride * sizeof(ulong))) : 0;
                nuint bytesRemTop = (!remUseFlat32 && !reuseFullAsRem && remStride > 0) ? Align64((nuint)(remStride * sizeof(ulong))) : 0;
                int maxH = Math.Max(1, (longest + 63) >> 6);
                int maxStacks = nLong + 1;
                int maxPlaces = maxH * W + 8;
                nuint wStride = Align64((nuint)((longest + 16) * sizeof(int)))
                    + Align64((nuint)((longest + 16) * sizeof(nint)))
                    + Align64((nuint)((nLong + 2) * sizeof(int)))
                    + Align64((nuint)(maxStacks * W * sizeof(int)))
                    + Align64((nuint)(maxStacks * sizeof(int)))
                    + Align64((nuint)(maxStacks * maxPlaces * sizeof(StackPlace)))
                    + Align64((nuint)(alpha * maxH * W * sizeof(ulong)))
                    + Align64((nuint)(maxH * W * sizeof(ulong)))
                    + 2 * Align64((nuint)(maxH * W * sizeof(ulong)))
                    + 2 * Align64((nuint)((longest + 16) * W * sizeof(ulong))) + 64;
                int nWorkers = pool != null ? pool.TotalThreads : 1;
                nuint bytesTables = bytesFlat32Tbl + bytesFlat32Live + bytesSinglePeq + bytesMultiPeq + bytesFullTbl + bytesFullTop + bytesRemTbl + bytesRemTop;
                nuint totalArena = bytesTables + (nuint)nWorkers * wStride;

                uint* flat32Tbl = null, flat32Live = null;
                ulong* singlePeq = null, multiPeq = null, fullTbl = null, fullTop = null, remTbl = null, remTop = null;
                byte* workerScratch = null;
                if (totalArena > 0)
                {
                    arenaBuf = (byte*)NativeMemory.AlignedAlloc(totalArena, 64);
                    if (bytesTables > 0) NativeMemory.Clear(arenaBuf, bytesTables);
                    byte* cur = arenaBuf;
                    if (bytesFlat32Tbl > 0) { flat32Tbl = (uint*)cur; cur += bytesFlat32Tbl; }
                    if (bytesFlat32Live > 0) { flat32Live = (uint*)cur; cur += bytesFlat32Live; }
                    if (bytesSinglePeq > 0) { singlePeq = (ulong*)cur; cur += bytesSinglePeq; }
                    if (bytesMultiPeq > 0) { multiPeq = (ulong*)cur; cur += bytesMultiPeq; }
                    if (bytesFullTbl > 0) { fullTbl = (ulong*)cur; cur += bytesFullTbl; }
                    if (bytesFullTop > 0) { fullTop = (ulong*)cur; cur += bytesFullTop; }
                    if (bytesRemTbl > 0) { remTbl = (ulong*)cur; cur += bytesRemTbl; }
                    if (bytesRemTop > 0) { remTop = (ulong*)cur; cur += bytesRemTop; }
                    workerScratch = cur;
                }

                // Build Flat32, singlePeq & packed tables in ONE pass over short words!
                for (int k = 0; k < shortEnd; k++)
                {
                    WordMeta wm = active[k];
                    byte* wid = ids + wm.IdOffset;
                    int len = wm.Len;

                    if (k < short32End && flat32Tbl != null)
                    {
                        flat32Live[k] = len == 32 ? ~0u : (1u << len) - 1u;
                        uint* fcol = flat32Tbl + k;
                        for (int i = 0; i < len; i++) fcol[wid[i] * flat32Stride] |= 1u << i;
                    }
                    if (singlePeq != null && k >= singlePeqBase)
                    {
                        int sk = k - singlePeqBase;
                        ulong* scol = singlePeq + sk;
                        for (int i = 0; i < len; i++)
                            scol[wid[i] * singlePeqStride] |= 1UL << i;
                    }
                    if (fullTbl != null)
                    {
                        PackedPlace pl = fullPlaces[k];
                        int shift = BitOperations.TrailingZeroCount(pl.Live);
                        fullTop[pl.Lane] |= 1UL << (shift + len - 1);
                        ulong* col = fullTbl + pl.Lane;
                        for (int i = 0; i < len; i++)
                            col[wid[i] * fullStride] |= 1UL << (shift + i);
                    }
                    if (!remUseFlat32 && !reuseFullAsRem && remTbl != null && k < maxRemShort)
                    {
                        PackedPlace pl = remPlaces[k];
                        int shift = BitOperations.TrailingZeroCount(pl.Live);
                        remTop[pl.Lane] |= 1UL << (shift + len - 1);
                        ulong* col = remTbl + pl.Lane;
                        for (int i = 0; i < len; i++)
                            col[wid[i] * remStride] |= 1UL << (shift + i);
                    }
                }
                if (reuseFullAsRem) { remTbl = fullTbl; remTop = fullTop; }

                // Build multiPeq
                if (multiPeq != null)
                {
                    for (int m = shortEnd; m < nActive; m++)
                    {
                        WordMeta wm = active[m];
                        int len = wm.Len, blks = wm.Blocks, baseP = wm.PeqOffset;
                        byte* wid = ids + wm.IdOffset;
                        for (int i = 0; i < len; i++)
                            multiPeq[baseP + wid[i] * blks + (i >> 6)] |= 1UL << (i & 63);
                    }
                }

                // Short texts <= 32B (1..short32End-1) use ultra-fast 10-op Flat32!
                int nShort32Texts = short32End > 1 ? (short32End - 1) : 0;
                int short32GroupSize = (flat32K <= 2) ? 4 : 2;
                int nShort32Groups = nShort32Texts > 0 ? (nShort32Texts + short32GroupSize - 1) / short32GroupSize : 0;

                // Remaining short texts (short32End..shortEnd-1) + extraFullTexts use Packed FullShortTable
                int shortGroupSize = (fullK <= 2) ? 4 : 2;
                int firstPackedShort = Math.Max(1, short32End);
                int nShortPacked = shortEnd > firstPackedShort ? (shortEnd - firstPackedShort) : 0;
                int nFullTexts = nShortPacked + nExtraFull;
                int* fullTextIndices = stackalloc int[nFullTexts + 1];
                int* fullTextNeed = stackalloc int[nFullTexts + 1];
                for (int i = 0; i < nShortPacked; i++) { fullTextIndices[i] = firstPackedShort + i; fullTextNeed[i] = firstPackedShort + i; }
                for (int i = 0; i < nExtraFull; i++) { fullTextIndices[nShortPacked + i] = extraFullTexts[i]; fullTextNeed[nShortPacked + i] = extraFullNeed[i]; }
                int nShortGroups = nFullTexts > 0 ? (nFullTexts + shortGroupSize - 1) / shortGroupSize : 0;

                int remGroupSize = remUseFlat32 ? 4 : ((remK <= 2) ? 4 : 2);
                int nRemGroups = nRemTexts > 0 ? (nRemTexts + remGroupSize - 1) / remGroupSize : 0;

                int totalTasks = nLong + nRemGroups + nShort32Groups + nShortGroups;

                var ctx = new SharedCtx
                {
                    Count = count,
                    ActiveCount = nActive,
                    Alpha = alpha,
                    Longest = longest,
                    Ids = ids,
                    Active = active,
                    BaseOff = baseOff,
                    OutPtr = outPtr,
                    Uniforms = uniforms,
                    NUniforms = nUniforms,
                    UseShortcuts = useShortcuts ? 1 : 0,
                    ShortEnd = shortEnd,
                    SinglePeqBase = singlePeqBase,
                    SinglePeqStride = singlePeqStride,
                    SinglePeq = singlePeq,
                    MultiPeq = multiPeq,
                    FullShortTable = fullTbl,
                    FullShortTops = fullTop,
                    FullShortK = fullK,
                    FullShortStride = fullStride,
                    FullShortPlaces = fullPlaces,
                    TallRemCount = maxRemShort,
                    Short32End = short32End,
                    Flat32Tbl = flat32Tbl,
                    Flat32Live = flat32Live,
                    Flat32K = flat32K,
                    Flat32Stride = flat32Stride,
                    RemUseFlat32 = remUseFlat32 ? 1 : 0,
                    RemFlat32Count = remFlat32Count,
                    RemShortTable = remTbl,
                    RemShortTops = remTop,
                    RemShortK = remK,
                    RemShortStride = remStride,
                    RemShortPlaces = remPlaces,
                    LongTexts = longTexts,
                    NLongTexts = nLong,
                    RemTextIndices = remTextIndices,
                    RemTextNeed = remTextNeed,
                    FullTextIndices = fullTextIndices,
                    FullTextNeed = fullTextNeed,
                    NFullTexts = nFullTexts,
                    WorkerScratch = workerScratch,
                    WorkerScratchStride = wStride,
                    NRemTexts = nRemTexts,
                    NextTask = 0,
                    TotalTasks = totalTasks,
                    NShort32Groups = nShort32Groups,
                    Short32GroupSize = short32GroupSize,
                    NShortGroups = nShortGroups,
                    NRemGroups = nRemGroups,
                    ShortGroupSize = shortGroupSize,
                    RemGroupSize = remGroupSize,
                };

                if (pool == null || totalTasks <= 1)
                    WorkerEntry(&ctx, false, 0);
                else
                    pool.Run(&WorkerEntryMt, &ctx);

                // If shortcuts ON and there are short texts that didn't go through LongTexts, compute their uniform pairs
                // (Actually WorkerEntry handles uniforms per text right alongside each text group!)
                if (useShortcuts && nUniforms > 0 && shortEnd > 0)
                {
                    // Active[0] wasn't in texts [1..shortEnd), handle Active[0] vs uniforms
                    ComputeUniformForText(outPtr, baseOff, ids, alpha, active[0], uniforms, nUniforms);
                }
            }
        }
        finally
        {
            if (arenaBuf != null) NativeMemory.AlignedFree(arenaBuf);
            if (idsHeap != null) NativeMemory.Free(idsHeap);
        }

        return outArr;
    }

    static void WorkerEntryMt(void* arg, int wid) => WorkerEntry((SharedCtx*)arg, true, wid);

    static int CountStackFreeSlots(WordMeta* active, int shortEnd, int nActive, int t)
    {
        WordMeta x = active[t];
        int n = x.Len;
        int* multi = stackalloc int[nActive - shortEnd + 1];
        int nMulti = 0;
        for (int m = shortEnd; m < nActive; m++)
        {
            WordMeta y = active[m];
            if (y.Len > n) break;
            if (m != t && (y.Len < n || TieText(x, y)))
                multi[nMulti++] = m;
        }
        if (nMulti == 0) return 0;

        int H = active[multi[nMulti - 1]].Blocks;
        int* fill = stackalloc int[(nMulti + 1) * W];
        int nStacks = 0;
        for (int mi = nMulti - 1; mi >= 0; mi--)
        {
            int b = active[multi[mi]].Blocks;
            bool placed = false;
            for (int s = 0; s < nStacks && !placed; s++)
            {
                int* fl = fill + s * W;
                for (int l = 0; l < W; l++)
                {
                    if (fl[l] + b <= H) { fl[l] += b; placed = true; break; }
                }
            }
            if (!placed)
            {
                int s = nStacks++;
                int* fl = fill + s * W;
                for (int l = 0; l < W; l++) fl[l] = 0;
                fl[0] = b;
            }
        }
        int freeSlots = 0;
        for (int s = 0; s < nStacks; s++)
        {
            int* fl = fill + s * W;
            for (int l = 0; l < W; l++) freeSlots += H - fl[l];
        }
        return freeSlots;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static int PackShortPatterns(WordMeta* active, int count, PackedPlace* places)
    {
        int* open = stackalloc int[65];
        for (int i = 0; i <= 64; i++) open[i] = -1;
        int* next = stackalloc int[count];
        int numLanes = 0;

        for (int i = count - 1; i >= 0; i--)
        {
            int len = active[i].Len;
            int room = -1;
            for (int r = len; r < 64; r++)
                if (open[r] != -1) { room = r; break; }
            int lane;
            if (room >= 0) { lane = open[room]; open[room] = next[lane]; }
            else { lane = numLanes++; room = 64; }
            int rem = room - len;
            next[lane] = open[rem];
            open[rem] = lane;

            int shift = 64 - room;
            ulong mask = len == 64 ? ~0UL : ((1UL << len) - 1UL) << shift;
            places[i] = new PackedPlace { SortedIdx = i, Lane = lane, Live = mask };
        }
        return numLanes;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void ComputeUniformForText(int* outPtr, int* baseOff, byte* ids, int alpha, WordMeta text, WordMeta* uniforms, int nUniforms)
    {
        int* freq = stackalloc int[alpha];
        for (int a = 0; a < alpha; a++) freq[a] = 0;
        byte* tid = ids + text.IdOffset;
        int n = text.Len;
        for (int j = 0; j < n; j++) freq[tid[j]]++;
        for (int ui = 0; ui < nUniforms; ui++)
        {
            WordMeta u = uniforms[ui];
            int m = u.Len, k = freq[u.UniformId];
            Put(outPtr, baseOff, text.OrigIdx, u.OrigIdx, (m > n ? m : n) - (m < k ? m : k));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void WorkerEntry(SharedCtx* ctx, bool isMt, int wid)
    {
        int alpha = ctx->Alpha;
        int longest = ctx->Longest;
        int maxH = Math.Max(1, (longest + 63) >> 6);
        int nLong = ctx->NLongTexts;

        int* lid = stackalloc int[alpha];
        int* local = stackalloc int[alpha];
        for (int a = 0; a < alpha; a++) lid[a] = -1;
        int cachedLen = -1, cachedMinStatic = -1, cachedH = -1;
        int* cachedLaneWord = stackalloc int[W];
        for (int l = 0; l < W; l++) cachedLaneWord[l] = -1;

        int maxStacks = nLong + 1;
        int maxPlaces = maxH * W + 8;

        nuint szOff = Align64((nuint)((longest + 16) * sizeof(int)));
        nuint szRowPtr = Align64((nuint)((longest + 16) * sizeof(nint)));
        nuint szMulti = Align64((nuint)((nLong + 2) * sizeof(int)));
        nuint szFill = Align64((nuint)(maxStacks * W * sizeof(int)));
        nuint szPC = Align64((nuint)(maxStacks * sizeof(int)));
        nuint szPlaces = Align64((nuint)(maxStacks * maxPlaces * sizeof(StackPlace)));
        nuint szTable = Align64((nuint)(alpha * maxH * W * sizeof(ulong)));
        nuint szKeep = Align64((nuint)(maxH * W * sizeof(ulong)));
        nuint szPv = Align64((nuint)(maxH * W * sizeof(ulong)));
        nuint szCarry = Align64((nuint)((longest + 16) * W * sizeof(ulong)));

        byte* ptr = ctx->WorkerScratch + (nuint)wid * ctx->WorkerScratchStride;
        int* off = (int*)ptr; ptr += szOff;
        ulong** rowPtrs = (ulong**)ptr; ptr += szRowPtr;
        int* multiList = (int*)ptr; ptr += szMulti;
        int* stackFill = (int*)ptr; ptr += szFill;
        int* stackPC = (int*)ptr; ptr += szPC;
        StackPlace* stackPlaces = (StackPlace*)ptr; ptr += szPlaces;
        ulong* table = (ulong*)ptr; ptr += szTable;
        ulong* keep = (ulong*)ptr; ptr += szKeep;
        ulong* pv = (ulong*)ptr; ptr += szPv;
        ulong* mv = (ulong*)ptr; ptr += szPv;
        ulong* carryP = (ulong*)ptr; ptr += szCarry;
        ulong* carryM = (ulong*)ptr;

        try
        {
            int totalTasks = ctx->TotalTasks;
            int nRemGroups = ctx->NRemGroups;
            int nShort32Groups = ctx->NShort32Groups;
            int localIdx = 0;
            while (true)
            {
                int task = isMt ? (Interlocked.Increment(ref ctx->NextTask) - 1) : localIdx++;
                if (task >= totalTasks) break;

                if (task < nLong)
                {
                    int t = ctx->LongTexts[task];
                    ExecLongTextStack(ctx, t, lid, local, off, rowPtrs, multiList, stackFill, stackPC, stackPlaces, maxPlaces, table, keep, pv, mv, carryP, carryM, ref cachedLen, ref cachedMinStatic, ref cachedH, cachedLaneWord);
                    if (ctx->UseShortcuts != 0 && ctx->NUniforms > 0)
                        ComputeUniformForText(ctx->OutPtr, ctx->BaseOff, ctx->Ids, alpha, ctx->Active[t], ctx->Uniforms, ctx->NUniforms);
                }
                else if (task < nLong + nRemGroups)
                {
                    int gi = task - nLong;
                    int gs = ctx->RemGroupSize;
                    int start = gi * gs;
                    int cnt = Math.Min(gs, ctx->NRemTexts - start);
                    if (ctx->RemUseFlat32 != 0)
                        ExecFlat32RemGroup(ctx, ctx->RemTextIndices + start, ctx->RemTextNeed + start, cnt);
                    else
                        ExecPackedGroup(ctx, ctx->RemShortTable, ctx->RemShortTops, ctx->RemShortK, ctx->RemShortStride, ctx->RemShortPlaces, ctx->TallRemCount, ctx->RemTextIndices + start, ctx->RemTextNeed + start, cnt, false);
                }
                else if (task < nLong + nRemGroups + nShort32Groups)
                {
                    int gi = task - nLong - nRemGroups;
                    int gs = ctx->Short32GroupSize;
                    int tStart = 1 + gi * gs;
                    int cnt = Math.Min(gs, ctx->Short32End - tStart);
                    ExecFlat32ShortGroup(ctx, tStart, cnt);
                }
                else
                {
                    int gi = task - nLong - nRemGroups - nShort32Groups;
                    int gs = ctx->ShortGroupSize;
                    int start = gi * gs;
                    int cnt = Math.Min(gs, ctx->NFullTexts - start);
                    ExecPackedGroup(ctx, ctx->FullShortTable, ctx->FullShortTops, ctx->FullShortK, ctx->FullShortStride, ctx->FullShortPlaces, ctx->ShortEnd, ctx->FullTextIndices + start, ctx->FullTextNeed + start, cnt, true);
                }
            }
        }
        finally
        {
            // freed with arenaBuf
        }
    }

    // ==================== STACKED MULTI-BLOCK WITH PIPELINED STRIP<6> ====================
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void ExecLongTextStack(
        SharedCtx* ctx, int t, int* lid, int* local, int* off, ulong** rowPtrs, int* multiList,
        int* stackFill, int* stackPC, StackPlace* stackPlaces, int maxPlaces,
        ulong* table, ulong* keep, ulong* pv, ulong* mv, ulong* carryP, ulong* carryM,
        ref int cachedLen, ref int cachedMinStatic, ref int cachedH, int* cachedLaneWord)
    {
        WordMeta x = ctx->Active[t];
        int n = x.Len;
        byte* xids = ctx->Ids + x.IdOffset;
        int shortEnd = ctx->ShortEnd;
        int nActive = ctx->ActiveCount;

        int nMulti = 0;
        for (int m = shortEnd; m < nActive; m++)
        {
            WordMeta y = ctx->Active[m];
            if (y.Len > n) break;
            if (m != t && (y.Len < n || TieText(x, y)))
                multiList[nMulti++] = m;
        }
        if (nMulti == 0) return;

        int H = ctx->Active[multiList[nMulti - 1]].Blocks;
        int alpha = ctx->Alpha;
        int rowStride = H * W;
        bool directAlpha = (n >= 2 * alpha);
        int A;
        if (directAlpha)
        {
            A = alpha;
            for (int j = 0; j < n; j++) { int o = xids[j] * rowStride; off[j] = o; rowPtrs[j] = table + o; }
        }
        else
        {
            A = 0;
            for (int j = 0; j < n; j++)
            {
                int g = xids[j];
                int l = lid[g];
                if (l < 0) { l = A; lid[g] = A; local[A++] = g; }
                int o = l * rowStride;
                off[j] = o;
                rowPtrs[j] = table + o;
            }
        }

        int nStacks = 0;
        for (int mi = nMulti - 1; mi >= 0; mi--)
        {
            int p = multiList[mi];
            int b = ctx->Active[p].Blocks;
            bool placed = false;
            for (int s = 0; s < nStacks && !placed; s++)
            {
                int* fl = stackFill + s * W;
                for (int l = 0; l < W; l++)
                {
                    if (fl[l] + b <= H)
                    {
                        int pc = stackPC[s]++;
                        stackPlaces[s * maxPlaces + pc] = new StackPlace { SortedIdx = p, Lane = l, H0 = fl[l] };
                        fl[l] += b;
                        placed = true;
                        break;
                    }
                }
            }
            if (!placed)
            {
                int s = nStacks++;
                int* fl = stackFill + s * W;
                for (int l = 0; l < W; l++) fl[l] = 0;
                stackPC[s] = 1;
                stackPlaces[s * maxPlaces] = new StackPlace { SortedIdx = p, Lane = 0, H0 = 0 };
                fl[0] = b;
            }
        }

        // Absorb longest single-block words (Active[shortEnd-1] downwards!) into FREE stack slots!
        int remShort = shortEnd;
        ulong* singlePeq = ctx->SinglePeq;
        ulong* multiPeq = ctx->MultiPeq;

        for (int s = 0; s < nStacks; s++)
        {
            int* fl = stackFill + s * W;
            int pc = stackPC[s];
            StackPlace* places = stackPlaces + s * maxPlaces;

            for (int l = 0; l < W; l++)
            {
                while (fl[l] < H && remShort > 0)
                    places[pc++] = new StackPlace { SortedIdx = --remShort, Lane = l, H0 = fl[l]++ };
            }

            int firstStatic = 0;
            while (firstStatic < pc && ctx->Active[places[firstStatic].SortedIdx].Len == n) firstStatic++;
            bool reuseStatic = directAlpha && nStacks == 1 && cachedLen == n && cachedH == H && cachedMinStatic == firstStatic;
            if (!reuseStatic)
                for (int i = 0; i < H * W; i++) keep[i] = ~0UL;

            // Lane-preserving tall cache: match full-height dynamic tall words (0..firstStatic-1) to their
            // existing lanes in `table` so consecutive tall stacks share 3/4 tall words and copy ONLY 1 lane!
            bool* skipCopy = stackalloc bool[W];
            for (int l = 0; l < W; l++) skipCopy[l] = false;
            if (reuseStatic && firstStatic > 0 && firstStatic <= W)
            {
                bool allFullDyn = true;
                for (int pi = 0; pi < firstStatic; pi++)
                    if (places[pi].H0 != 0 || ctx->Active[places[pi].SortedIdx].Blocks != H || places[pi].Lane >= firstStatic)
                    { allFullDyn = false; break; }
                if (allFullDyn)
                {
                    bool* laneTaken = stackalloc bool[W];
                    for (int l = 0; l < W; l++) laneTaken[l] = false;
                    int* assignedLane = stackalloc int[W];
                    for (int pi = 0; pi < firstStatic; pi++) assignedLane[pi] = -1;

                    // First pass: keep any word already sitting in lane `l` (ZERO copy!)
                    for (int pi = 0; pi < firstStatic; pi++)
                    {
                        int wIdx = places[pi].SortedIdx;
                        for (int l = 0; l < firstStatic; l++)
                        {
                            if (!laneTaken[l] && cachedLaneWord[l] == wIdx)
                            {
                                assignedLane[pi] = l;
                                laneTaken[l] = true;
                                skipCopy[pi] = true;
                                break;
                            }
                        }
                    }
                    // Second pass: place only newly-arriving word(s) into vacated lane(s)
                    for (int pi = 0; pi < firstStatic; pi++)
                    {
                        if (assignedLane[pi] >= 0) continue;
                        for (int l = 0; l < firstStatic; l++)
                        {
                            if (!laneTaken[l]) { assignedLane[pi] = l; laneTaken[l] = true; break; }
                        }
                    }
                    for (int pi = 0; pi < firstStatic; pi++)
                    {
                        places[pi].Lane = assignedLane[pi];
                        cachedLaneWord[assignedLane[pi]] = places[pi].SortedIdx;
                    }
                }
            }

            int copyEnd = reuseStatic ? firstStatic : pc;
            if (directAlpha && nStacks == 1)
            {
                if (!reuseStatic)
                {
                    for (int l = 0; l < W; l++) cachedLaneWord[l] = -1;
                    for (int pi = 0; pi < firstStatic; pi++)
                        if (places[pi].H0 == 0 && ctx->Active[places[pi].SortedIdx].Blocks == H)
                            cachedLaneWord[places[pi].Lane] = places[pi].SortedIdx;
                }
                cachedLen = n; cachedMinStatic = firstStatic; cachedH = H;
            }
            else { cachedLen = -1; cachedH = -1; for (int l = 0; l < W; l++) cachedLaneWord[l] = -1; }

            if (directAlpha)
            {
                int startPi = 0;
                if (!reuseStatic && copyEnd >= 4 && places[0].H0 == 0 && places[1].H0 == 0 && places[2].H0 == 0 && places[3].H0 == 0
                    && places[0].Lane == 0 && places[1].Lane == 1 && places[2].Lane == 2 && places[3].Lane == 3
                    && ctx->Active[places[0].SortedIdx].Blocks == H && ctx->Active[places[1].SortedIdx].Blocks == H
                    && ctx->Active[places[2].SortedIdx].Blocks == H && ctx->Active[places[3].SortedIdx].Blocks == H)
                {
                    ulong* s0 = multiPeq + ctx->Active[places[0].SortedIdx].PeqOffset;
                    ulong* s1 = multiPeq + ctx->Active[places[1].SortedIdx].PeqOffset;
                    ulong* s2 = multiPeq + ctx->Active[places[2].SortedIdx].PeqOffset;
                    ulong* s3 = multiPeq + ctx->Active[places[3].SortedIdx].PeqOffset;
                    for (int a = 0; a < alpha; a++)
                    {
                        ulong* dst = table + a * rowStride;
                        int ab = a * H;
                        ulong* r0 = s0 + ab, r1 = s1 + ab, r2 = s2 + ab, r3 = s3 + ab;
                        for (int b = 0; b < H; b++)
                        {
                            ulong* d = dst + b * W;
                            d[0] = r0[b]; d[1] = r1[b]; d[2] = r2[b]; d[3] = r3[b];
                        }
                    }
                    startPi = 4;
                }
                for (int pi = startPi; pi < copyEnd; pi++)
                {
                    if (pi < W && skipCopy[pi]) continue;
                    StackPlace pl = places[pi];
                    WordMeta wm = ctx->Active[pl.SortedIdx];
                    int lane = pl.Lane, h0 = pl.H0;
                    if (wm.Blocks == 1)
                    {
                        int sk = pl.SortedIdx - ctx->SinglePeqBase;
                        int spStride = ctx->SinglePeqStride;
                        ulong* dst = table + h0 * W + lane;
                        ulong* src = singlePeq + sk;
                        for (int a = 0; a < alpha; a++) dst[a * rowStride] = src[a * spStride];
                    }
                    else
                    {
                        int blks = wm.Blocks, peqOff = wm.PeqOffset;
                        ulong* dstBase = table + h0 * W + lane;
                        ulong* srcBase = multiPeq + peqOff;
                        for (int a = 0; a < alpha; a++)
                        {
                            ulong* dst = dstBase + a * rowStride;
                            ulong* src = srcBase + a * blks;
                            for (int b = 0; b < blks; b++) dst[b * W] = src[b];
                        }
                    }
                }
                if (!reuseStatic)
                {
                    for (int pi = 0; pi < pc; pi++)
                    {
                        StackPlace pl = places[pi];
                        if (pl.H0 != 0) keep[pl.H0 * W + pl.Lane] = ~TOP64;
                    }
                }
            }
            else
            {
                for (int pi = 0; pi < pc; pi++)
                {
                    StackPlace pl = places[pi];
                    WordMeta wm = ctx->Active[pl.SortedIdx];
                    int lane = pl.Lane, h0 = pl.H0;
                    if (wm.Blocks == 1)
                    {
                        int sk = pl.SortedIdx - ctx->SinglePeqBase;
                        int spStride = ctx->SinglePeqStride;
                        for (int a = 0; a < A; a++)
                            table[(a * H + h0) * W + lane] = singlePeq[local[a] * spStride + sk];
                    }
                    else
                    {
                        int blks = wm.Blocks, peqOff = wm.PeqOffset;
                        for (int a = 0; a < A; a++)
                        {
                            ulong* dst = table + (a * H + h0) * W + lane;
                            ulong* src = multiPeq + peqOff + local[a] * blks;
                            for (int b = 0; b < blks; b++) dst[b * W] = src[b];
                        }
                    }
                    if (h0 != 0) keep[h0 * W + lane] = ~TOP64;
                }
            }

            // Execute pipelined Strip<6> using precomputed rowPtrs (zero movslq/lea per tick!)
            if (H == 12)
            {
                PipeStack6_FirstPtr(rowPtrs, keep, n, carryP, carryM, pv, mv);
                PipeStack6_LastPtr(rowPtrs, keep + 6 * W, n, carryP, carryM, pv + 6 * W, mv + 6 * W);
            }
            else if (H <= 6)
            {
                switch (H)
                {
                    case 2: PipeStackAlone2(table, keep, off, n, pv, mv); break;
                    case 3: PipeStackAlone3(table, keep, off, n, pv, mv); break;
                    case 4: PipeStackAlone4(table, keep, off, n, pv, mv); break;
                    case 5: PipeStackAlone5(table, keep, off, n, pv, mv); break;
                    case 6: PipeStackAlone6(table, keep, off, n, pv, mv); break;
                    default: PipeStackGeneric(table, keep, off, n, H, false, false, carryP, carryM, pv, mv); break;
                }
            }
            else
            {
                int row = 0;
                while (row < H)
                {
                    int h = Math.Min(6, H - row);
                    bool rd = row > 0;
                    bool wr = (row + h) < H;
                    ulong* st = table + row * W;
                    ulong* sk = keep + row * W;
                    ulong* sp = pv + row * W;
                    ulong* sm = mv + row * W;
                    if (h == 6 && !rd && wr) PipeStack6_First(st, sk, off, n, carryP, carryM, sp, sm);
                    else if (h == 6 && rd && !wr) PipeStack6_Last(st, sk, off, n, carryP, carryM, sp, sm);
                    else PipeStackGeneric(st, sk, off, n, h, rd, wr, carryP, carryM, sp, sm);
                    row += h;
                }
            }

            // Write distances
            int tOrig = x.OrigIdx;
            for (int pi = 0; pi < pc; pi++)
            {
                StackPlace pl = places[pi];
                WordMeta wm = ctx->Active[pl.SortedIdx];
                int d = n, lane = pl.Lane, h0 = pl.H0;
                for (int b = 0; b < wm.Blocks; b++)
                {
                    int live = wm.Len - (b << 6);
                    ulong mask = live >= 64 ? ~0UL : (1UL << live) - 1UL;
                    int idx = (h0 + b) * W + lane;
                    d += BitOperations.PopCount(pv[idx] & mask) - BitOperations.PopCount(mv[idx] & mask);
                }
                Put(ctx->OutPtr, ctx->BaseOff, wm.OrigIdx, tOrig, d);
            }
        }

        if (!directAlpha) for (int a = 0; a < A; a++) lid[local[a]] = -1;
    }

    // ==================== PIPELINED STACK STEP KERNELS (WITH KEEP MASKS) ====================
    // Uses (xv & ms) | (~xv & ps) -> single vpternlogq $0xca!
    // Uses TWO separate store loops for carryP and carryM -> 2x vmovdqu64 (ZERO vpextrq)!
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void PipeMaskedStep(ulong* eqRow, ulong* keepRow, ulong* pRow, ulong* mRow, ulong* inCp, ulong* inCm, ulong* outCp, ulong* outCm)
    {
        for (int l = 0; l < W; l++)
        {
            ulong k = keepRow[l];
            ulong bp = inCp[l] & k;
            ulong bm = inCm[l] & k;
            ulong eq = eqRow[l];
            ulong p = pRow[l];
            ulong m = mRow[l];
            ulong hm = bm >> 63;
            ulong e = eq | hm;
            ulong xv = eq | m;
            ulong xh = (((e & p) + p) ^ p) | e;
            ulong ph = (xh | p) & ~m;
            ulong mh = p & xh;
            ulong ps = (ph << 1) | (bp >> 63);
            ulong ms = (mh << 1) | hm;
            pRow[l] = (xv & ms) | (~xv & ps);
            mRow[l] = xv & ~ps;
            outCp[l] = ph;
            outCm[l] = mh;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void PipeRow0Zero(ulong* eqRow, ulong* pRow, ulong* mRow, ulong* outCp, ulong* outCm)
    {
        for (int l = 0; l < W; l++)
        {
            ulong eq = eqRow[l];
            ulong p = pRow[l];
            ulong m = mRow[l];
            ulong xv = eq | m;
            ulong xh = (((eq & p) + p) ^ p) | eq;
            ulong ph = (xh | p) & ~m;
            ulong mh = p & xh;
            ulong ps = ph << 1;
            ulong ms = mh << 1;
            pRow[l] = (xv & ms) | (~xv & ps);
            mRow[l] = xv & ~ps;
            outCp[l] = ph;
            outCm[l] = mh;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void StoreVec(ulong* dst, ulong* src)
    {
        for (int l = 0; l < W; l++) dst[l] = src[l];
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization | MethodImplOptions.NoInlining)]
    static void PipeStack6_FirstPtr(ulong** rows, ulong* keep, int n, ulong* carryP, ulong* carryM, ulong* pvOut, ulong* mvOut)
    {
        ulong* p0 = stackalloc ulong[8], m0 = stackalloc ulong[8], cp0 = stackalloc ulong[8], cm0 = stackalloc ulong[8];
        ulong* p1 = stackalloc ulong[8], m1 = stackalloc ulong[8], cp1 = stackalloc ulong[8], cm1 = stackalloc ulong[8];
        ulong* p2 = stackalloc ulong[8], m2 = stackalloc ulong[8], cp2 = stackalloc ulong[8], cm2 = stackalloc ulong[8];
        ulong* p3 = stackalloc ulong[8], m3 = stackalloc ulong[8], cp3 = stackalloc ulong[8], cm3 = stackalloc ulong[8];
        ulong* p4 = stackalloc ulong[8], m4 = stackalloc ulong[8], cp4 = stackalloc ulong[8], cm4 = stackalloc ulong[8];
        ulong* p5 = stackalloc ulong[8], m5 = stackalloc ulong[8], cp5 = stackalloc ulong[8], cm5 = stackalloc ulong[8];
        for (int l = 0; l < 8; l++) { p0[l] = ~0UL; m0[l] = 0; cp0[l] = 0; cm0[l] = 0; p1[l] = ~0UL; m1[l] = 0; cp1[l] = 0; cm1[l] = 0; p2[l] = ~0UL; m2[l] = 0; cp2[l] = 0; cm2[l] = 0; p3[l] = ~0UL; m3[l] = 0; cp3[l] = 0; cm3[l] = 0; p4[l] = ~0UL; m4[l] = 0; cp4[l] = 0; cm4[l] = 0; p5[l] = ~0UL; m5[l] = 0; cp5[l] = 0; cm5[l] = 0; }
        ulong* k1 = keep + 8, k2 = keep + 16, k3 = keep + 24, k4 = keep + 32, k5 = keep + 40;
        for (int t = 0; t < 5 && t < n; t++)
        {
            if (t >= 4) PipeMaskedStep(rows[t - 4] + 32, k4, p4, m4, cp3, cm3, cp4, cm4);
            if (t >= 3) PipeMaskedStep(rows[t - 3] + 24, k3, p3, m3, cp2, cm2, cp3, cm3);
            if (t >= 2) PipeMaskedStep(rows[t - 2] + 16, k2, p2, m2, cp1, cm1, cp2, cm2);
            if (t >= 1) PipeMaskedStep(rows[t - 1] + 8, k1, p1, m1, cp0, cm0, cp1, cm1);
            PipeRow0Zero(rows[t], p0, m0, cp0, cm0);
        }
        for (int t = 5; t < n; t++)
        {
            PipeMaskedStep(rows[t - 5] + 40, k5, p5, m5, cp4, cm4, cp5, cm5);
            StoreVec(carryP + (t - 5) * W, cp5); StoreVec(carryM + (t - 5) * W, cm5);
            PipeMaskedStep(rows[t - 4] + 32, k4, p4, m4, cp3, cm3, cp4, cm4);
            PipeMaskedStep(rows[t - 3] + 24, k3, p3, m3, cp2, cm2, cp3, cm3);
            PipeMaskedStep(rows[t - 2] + 16, k2, p2, m2, cp1, cm1, cp2, cm2);
            PipeMaskedStep(rows[t - 1] + 8, k1, p1, m1, cp0, cm0, cp1, cm1);
            PipeRow0Zero(rows[t], p0, m0, cp0, cm0);
        }
        for (int t = n; t < n + 5; t++)
        {
            if (t >= 5 && t - 5 < n) { PipeMaskedStep(rows[t - 5] + 40, k5, p5, m5, cp4, cm4, cp5, cm5); StoreVec(carryP + (t - 5) * W, cp5); StoreVec(carryM + (t - 5) * W, cm5); }
            if (t >= 4 && t - 4 < n) PipeMaskedStep(rows[t - 4] + 32, k4, p4, m4, cp3, cm3, cp4, cm4);
            if (t >= 3 && t - 3 < n) PipeMaskedStep(rows[t - 3] + 24, k3, p3, m3, cp2, cm2, cp3, cm3);
            if (t >= 2 && t - 2 < n) PipeMaskedStep(rows[t - 2] + 16, k2, p2, m2, cp1, cm1, cp2, cm2);
            if (t >= 1 && t - 1 < n) PipeMaskedStep(rows[t - 1] + 8, k1, p1, m1, cp0, cm0, cp1, cm1);
        }
        StoreVec(pvOut, p0); StoreVec(mvOut, m0); StoreVec(pvOut + 8, p1); StoreVec(mvOut + 8, m1); StoreVec(pvOut + 16, p2); StoreVec(mvOut + 16, m2);
        StoreVec(pvOut + 24, p3); StoreVec(mvOut + 24, m3); StoreVec(pvOut + 32, p4); StoreVec(mvOut + 32, m4); StoreVec(pvOut + 40, p5); StoreVec(mvOut + 40, m5);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization | MethodImplOptions.NoInlining)]
    static void PipeStack6_LastPtr(ulong** rows, ulong* keep, int n, ulong* carryP, ulong* carryM, ulong* pvOut, ulong* mvOut)
    {
        ulong* p0 = stackalloc ulong[8], m0 = stackalloc ulong[8], cp0 = stackalloc ulong[8], cm0 = stackalloc ulong[8];
        ulong* p1 = stackalloc ulong[8], m1 = stackalloc ulong[8], cp1 = stackalloc ulong[8], cm1 = stackalloc ulong[8];
        ulong* p2 = stackalloc ulong[8], m2 = stackalloc ulong[8], cp2 = stackalloc ulong[8], cm2 = stackalloc ulong[8];
        ulong* p3 = stackalloc ulong[8], m3 = stackalloc ulong[8], cp3 = stackalloc ulong[8], cm3 = stackalloc ulong[8];
        ulong* p4 = stackalloc ulong[8], m4 = stackalloc ulong[8], cp4 = stackalloc ulong[8], cm4 = stackalloc ulong[8];
        ulong* p5 = stackalloc ulong[8], m5 = stackalloc ulong[8], cp5 = stackalloc ulong[8], cm5 = stackalloc ulong[8];
        for (int l = 0; l < 8; l++) { p0[l] = ~0UL; m0[l] = 0; cp0[l] = 0; cm0[l] = 0; p1[l] = ~0UL; m1[l] = 0; cp1[l] = 0; cm1[l] = 0; p2[l] = ~0UL; m2[l] = 0; cp2[l] = 0; cm2[l] = 0; p3[l] = ~0UL; m3[l] = 0; cp3[l] = 0; cm3[l] = 0; p4[l] = ~0UL; m4[l] = 0; cp4[l] = 0; cm4[l] = 0; p5[l] = ~0UL; m5[l] = 0; cp5[l] = 0; cm5[l] = 0; }
        ulong* k0 = keep, k1 = keep + 8, k2 = keep + 16, k3 = keep + 24, k4 = keep + 32, k5 = keep + 40;
        for (int t = 0; t < 5 && t < n; t++)
        {
            if (t >= 4) PipeMaskedStep(rows[t - 4] + 80, k4, p4, m4, cp3, cm3, cp4, cm4);
            if (t >= 3) PipeMaskedStep(rows[t - 3] + 72, k3, p3, m3, cp2, cm2, cp3, cm3);
            if (t >= 2) PipeMaskedStep(rows[t - 2] + 64, k2, p2, m2, cp1, cm1, cp2, cm2);
            if (t >= 1) PipeMaskedStep(rows[t - 1] + 56, k1, p1, m1, cp0, cm0, cp1, cm1);
            PipeMaskedStep(rows[t] + 48, k0, p0, m0, carryP + t * W, carryM + t * W, cp0, cm0);
        }
        for (int t = 5; t < n; t++)
        {
            PipeMaskedStep(rows[t - 5] + 88, k5, p5, m5, cp4, cm4, cp5, cm5);
            PipeMaskedStep(rows[t - 4] + 80, k4, p4, m4, cp3, cm3, cp4, cm4);
            PipeMaskedStep(rows[t - 3] + 72, k3, p3, m3, cp2, cm2, cp3, cm3);
            PipeMaskedStep(rows[t - 2] + 64, k2, p2, m2, cp1, cm1, cp2, cm2);
            PipeMaskedStep(rows[t - 1] + 56, k1, p1, m1, cp0, cm0, cp1, cm1);
            PipeMaskedStep(rows[t] + 48, k0, p0, m0, carryP + t * W, carryM + t * W, cp0, cm0);
        }
        for (int t = n; t < n + 5; t++)
        {
            if (t >= 5 && t - 5 < n) PipeMaskedStep(rows[t - 5] + 88, k5, p5, m5, cp4, cm4, cp5, cm5);
            if (t >= 4 && t - 4 < n) PipeMaskedStep(rows[t - 4] + 80, k4, p4, m4, cp3, cm3, cp4, cm4);
            if (t >= 3 && t - 3 < n) PipeMaskedStep(rows[t - 3] + 72, k3, p3, m3, cp2, cm2, cp3, cm3);
            if (t >= 2 && t - 2 < n) PipeMaskedStep(rows[t - 2] + 64, k2, p2, m2, cp1, cm1, cp2, cm2);
            if (t >= 1 && t - 1 < n) PipeMaskedStep(rows[t - 1] + 56, k1, p1, m1, cp0, cm0, cp1, cm1);
        }
        StoreVec(pvOut, p0); StoreVec(mvOut, m0); StoreVec(pvOut + 8, p1); StoreVec(mvOut + 8, m1); StoreVec(pvOut + 16, p2); StoreVec(mvOut + 16, m2);
        StoreVec(pvOut + 24, p3); StoreVec(mvOut + 24, m3); StoreVec(pvOut + 32, p4); StoreVec(mvOut + 32, m4); StoreVec(pvOut + 40, p5); StoreVec(mvOut + 40, m5);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization | MethodImplOptions.NoInlining)]
    static void PipeStack6_First(ulong* tbl, ulong* keep, int* off, int n, ulong* carryP, ulong* carryM, ulong* pvOut, ulong* mvOut)
    {
        ulong* p0 = stackalloc ulong[8], m0 = stackalloc ulong[8], cp0 = stackalloc ulong[8], cm0 = stackalloc ulong[8];
        ulong* p1 = stackalloc ulong[8], m1 = stackalloc ulong[8], cp1 = stackalloc ulong[8], cm1 = stackalloc ulong[8];
        ulong* p2 = stackalloc ulong[8], m2 = stackalloc ulong[8], cp2 = stackalloc ulong[8], cm2 = stackalloc ulong[8];
        ulong* p3 = stackalloc ulong[8], m3 = stackalloc ulong[8], cp3 = stackalloc ulong[8], cm3 = stackalloc ulong[8];
        ulong* p4 = stackalloc ulong[8], m4 = stackalloc ulong[8], cp4 = stackalloc ulong[8], cm4 = stackalloc ulong[8];
        ulong* p5 = stackalloc ulong[8], m5 = stackalloc ulong[8], cp5 = stackalloc ulong[8], cm5 = stackalloc ulong[8];
        for (int l = 0; l < 8; l++)
        {
            p0[l] = ~0UL; m0[l] = 0; cp0[l] = 0; cm0[l] = 0;
            p1[l] = ~0UL; m1[l] = 0; cp1[l] = 0; cm1[l] = 0;
            p2[l] = ~0UL; m2[l] = 0; cp2[l] = 0; cm2[l] = 0;
            p3[l] = ~0UL; m3[l] = 0; cp3[l] = 0; cm3[l] = 0;
            p4[l] = ~0UL; m4[l] = 0; cp4[l] = 0; cm4[l] = 0;
            p5[l] = ~0UL; m5[l] = 0; cp5[l] = 0; cm5[l] = 0;
        }
        ulong* k1 = keep + 8, k2 = keep + 16, k3 = keep + 24, k4 = keep + 32, k5 = keep + 40;

        for (int t = 0; t < 5 && t < n; t++)
        {
            if (t >= 4) PipeMaskedStep(tbl + off[t - 4] + 32, k4, p4, m4, cp3, cm3, cp4, cm4);
            if (t >= 3) PipeMaskedStep(tbl + off[t - 3] + 24, k3, p3, m3, cp2, cm2, cp3, cm3);
            if (t >= 2) PipeMaskedStep(tbl + off[t - 2] + 16, k2, p2, m2, cp1, cm1, cp2, cm2);
            if (t >= 1) PipeMaskedStep(tbl + off[t - 1] + 8, k1, p1, m1, cp0, cm0, cp1, cm1);
            PipeRow0Zero(tbl + off[t], p0, m0, cp0, cm0);
        }
        for (int t = 5; t < n; t++)
        {
            PipeMaskedStep(tbl + off[t - 5] + 40, k5, p5, m5, cp4, cm4, cp5, cm5);
            StoreVec(carryP + (t - 5) * W, cp5);
            StoreVec(carryM + (t - 5) * W, cm5);
            PipeMaskedStep(tbl + off[t - 4] + 32, k4, p4, m4, cp3, cm3, cp4, cm4);
            PipeMaskedStep(tbl + off[t - 3] + 24, k3, p3, m3, cp2, cm2, cp3, cm3);
            PipeMaskedStep(tbl + off[t - 2] + 16, k2, p2, m2, cp1, cm1, cp2, cm2);
            PipeMaskedStep(tbl + off[t - 1] + 8, k1, p1, m1, cp0, cm0, cp1, cm1);
            PipeRow0Zero(tbl + off[t], p0, m0, cp0, cm0);
        }
        for (int t = n; t < n + 5; t++)
        {
            if (t >= 5 && t - 5 < n)
            {
                PipeMaskedStep(tbl + off[t - 5] + 40, k5, p5, m5, cp4, cm4, cp5, cm5);
                StoreVec(carryP + (t - 5) * W, cp5);
                StoreVec(carryM + (t - 5) * W, cm5);
            }
            if (t >= 4 && t - 4 < n) PipeMaskedStep(tbl + off[t - 4] + 32, k4, p4, m4, cp3, cm3, cp4, cm4);
            if (t >= 3 && t - 3 < n) PipeMaskedStep(tbl + off[t - 3] + 24, k3, p3, m3, cp2, cm2, cp3, cm3);
            if (t >= 2 && t - 2 < n) PipeMaskedStep(tbl + off[t - 2] + 16, k2, p2, m2, cp1, cm1, cp2, cm2);
            if (t >= 1 && t - 1 < n) PipeMaskedStep(tbl + off[t - 1] + 8, k1, p1, m1, cp0, cm0, cp1, cm1);
        }
        StoreVec(pvOut, p0); StoreVec(mvOut, m0);
        StoreVec(pvOut + 8, p1); StoreVec(mvOut + 8, m1);
        StoreVec(pvOut + 16, p2); StoreVec(mvOut + 16, m2);
        StoreVec(pvOut + 24, p3); StoreVec(mvOut + 24, m3);
        StoreVec(pvOut + 32, p4); StoreVec(mvOut + 32, m4);
        StoreVec(pvOut + 40, p5); StoreVec(mvOut + 40, m5);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization | MethodImplOptions.NoInlining)]
    static void PipeStack6_Last(ulong* tbl, ulong* keep, int* off, int n, ulong* carryP, ulong* carryM, ulong* pvOut, ulong* mvOut)
    {
        ulong* p0 = stackalloc ulong[8], m0 = stackalloc ulong[8], cp0 = stackalloc ulong[8], cm0 = stackalloc ulong[8];
        ulong* p1 = stackalloc ulong[8], m1 = stackalloc ulong[8], cp1 = stackalloc ulong[8], cm1 = stackalloc ulong[8];
        ulong* p2 = stackalloc ulong[8], m2 = stackalloc ulong[8], cp2 = stackalloc ulong[8], cm2 = stackalloc ulong[8];
        ulong* p3 = stackalloc ulong[8], m3 = stackalloc ulong[8], cp3 = stackalloc ulong[8], cm3 = stackalloc ulong[8];
        ulong* p4 = stackalloc ulong[8], m4 = stackalloc ulong[8], cp4 = stackalloc ulong[8], cm4 = stackalloc ulong[8];
        ulong* p5 = stackalloc ulong[8], m5 = stackalloc ulong[8], cp5 = stackalloc ulong[8], cm5 = stackalloc ulong[8];
        for (int l = 0; l < 8; l++)
        {
            p0[l] = ~0UL; m0[l] = 0; cp0[l] = 0; cm0[l] = 0;
            p1[l] = ~0UL; m1[l] = 0; cp1[l] = 0; cm1[l] = 0;
            p2[l] = ~0UL; m2[l] = 0; cp2[l] = 0; cm2[l] = 0;
            p3[l] = ~0UL; m3[l] = 0; cp3[l] = 0; cm3[l] = 0;
            p4[l] = ~0UL; m4[l] = 0; cp4[l] = 0; cm4[l] = 0;
            p5[l] = ~0UL; m5[l] = 0; cp5[l] = 0; cm5[l] = 0;
        }
        ulong* k0 = keep, k1 = keep + 8, k2 = keep + 16, k3 = keep + 24, k4 = keep + 32, k5 = keep + 40;

        for (int t = 0; t < 5 && t < n; t++)
        {
            if (t >= 4) PipeMaskedStep(tbl + off[t - 4] + 32, k4, p4, m4, cp3, cm3, cp4, cm4);
            if (t >= 3) PipeMaskedStep(tbl + off[t - 3] + 24, k3, p3, m3, cp2, cm2, cp3, cm3);
            if (t >= 2) PipeMaskedStep(tbl + off[t - 2] + 16, k2, p2, m2, cp1, cm1, cp2, cm2);
            if (t >= 1) PipeMaskedStep(tbl + off[t - 1] + 8, k1, p1, m1, cp0, cm0, cp1, cm1);
            PipeMaskedStep(tbl + off[t], k0, p0, m0, carryP + t * W, carryM + t * W, cp0, cm0);
        }
        for (int t = 5; t < n; t++)
        {
            PipeMaskedStep(tbl + off[t - 5] + 40, k5, p5, m5, cp4, cm4, cp5, cm5);
            PipeMaskedStep(tbl + off[t - 4] + 32, k4, p4, m4, cp3, cm3, cp4, cm4);
            PipeMaskedStep(tbl + off[t - 3] + 24, k3, p3, m3, cp2, cm2, cp3, cm3);
            PipeMaskedStep(tbl + off[t - 2] + 16, k2, p2, m2, cp1, cm1, cp2, cm2);
            PipeMaskedStep(tbl + off[t - 1] + 8, k1, p1, m1, cp0, cm0, cp1, cm1);
            PipeMaskedStep(tbl + off[t], k0, p0, m0, carryP + t * W, carryM + t * W, cp0, cm0);
        }
        for (int t = n; t < n + 5; t++)
        {
            if (t >= 5 && t - 5 < n) PipeMaskedStep(tbl + off[t - 5] + 40, k5, p5, m5, cp4, cm4, cp5, cm5);
            if (t >= 4 && t - 4 < n) PipeMaskedStep(tbl + off[t - 4] + 32, k4, p4, m4, cp3, cm3, cp4, cm4);
            if (t >= 3 && t - 3 < n) PipeMaskedStep(tbl + off[t - 3] + 24, k3, p3, m3, cp2, cm2, cp3, cm3);
            if (t >= 2 && t - 2 < n) PipeMaskedStep(tbl + off[t - 2] + 16, k2, p2, m2, cp1, cm1, cp2, cm2);
            if (t >= 1 && t - 1 < n) PipeMaskedStep(tbl + off[t - 1] + 8, k1, p1, m1, cp0, cm0, cp1, cm1);
        }
        StoreVec(pvOut, p0); StoreVec(mvOut, m0);
        StoreVec(pvOut + 8, p1); StoreVec(mvOut + 8, m1);
        StoreVec(pvOut + 16, p2); StoreVec(mvOut + 16, m2);
        StoreVec(pvOut + 24, p3); StoreVec(mvOut + 24, m3);
        StoreVec(pvOut + 32, p4); StoreVec(mvOut + 32, m4);
        StoreVec(pvOut + 40, p5); StoreVec(mvOut + 40, m5);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization | MethodImplOptions.NoInlining)]
    static void PipeStackAlone2(ulong* tbl, ulong* keep, int* off, int n, ulong* pvOut, ulong* mvOut)
    {
        ulong* p0 = stackalloc ulong[8], m0 = stackalloc ulong[8], cp0 = stackalloc ulong[8], cm0 = stackalloc ulong[8];
        ulong* p1 = stackalloc ulong[8], m1 = stackalloc ulong[8], cp1 = stackalloc ulong[8], cm1 = stackalloc ulong[8];
        for (int l = 0; l < 8; l++) { p0[l] = ~0UL; m0[l] = 0; cp0[l] = 0; cm0[l] = 0; p1[l] = ~0UL; m1[l] = 0; cp1[l] = 0; cm1[l] = 0; }
        ulong* k1 = keep + 8;
        if (n > 0) PipeRow0Zero(tbl + off[0], p0, m0, cp0, cm0);
        for (int t = 1; t < n; t++)
        {
            PipeMaskedStep(tbl + off[t - 1] + 8, k1, p1, m1, cp0, cm0, cp1, cm1);
            PipeRow0Zero(tbl + off[t], p0, m0, cp0, cm0);
        }
        if (n > 0) PipeMaskedStep(tbl + off[n - 1] + 8, k1, p1, m1, cp0, cm0, cp1, cm1);
        StoreVec(pvOut, p0); StoreVec(mvOut, m0); StoreVec(pvOut + 8, p1); StoreVec(mvOut + 8, m1);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization | MethodImplOptions.NoInlining)]
    static void PipeStackAlone3(ulong* tbl, ulong* keep, int* off, int n, ulong* pvOut, ulong* mvOut)
    {
        ulong* p0 = stackalloc ulong[8], m0 = stackalloc ulong[8], cp0 = stackalloc ulong[8], cm0 = stackalloc ulong[8];
        ulong* p1 = stackalloc ulong[8], m1 = stackalloc ulong[8], cp1 = stackalloc ulong[8], cm1 = stackalloc ulong[8];
        ulong* p2 = stackalloc ulong[8], m2 = stackalloc ulong[8], cp2 = stackalloc ulong[8], cm2 = stackalloc ulong[8];
        for (int l = 0; l < 8; l++) { p0[l] = ~0UL; m0[l] = 0; cp0[l] = 0; cm0[l] = 0; p1[l] = ~0UL; m1[l] = 0; cp1[l] = 0; cm1[l] = 0; p2[l] = ~0UL; m2[l] = 0; cp2[l] = 0; cm2[l] = 0; }
        ulong* k1 = keep + 8, k2 = keep + 16;
        for (int t = 0; t < 2 && t < n; t++)
        {
            if (t >= 1) PipeMaskedStep(tbl + off[t - 1] + 8, k1, p1, m1, cp0, cm0, cp1, cm1);
            PipeRow0Zero(tbl + off[t], p0, m0, cp0, cm0);
        }
        for (int t = 2; t < n; t++)
        {
            PipeMaskedStep(tbl + off[t - 2] + 16, k2, p2, m2, cp1, cm1, cp2, cm2);
            PipeMaskedStep(tbl + off[t - 1] + 8, k1, p1, m1, cp0, cm0, cp1, cm1);
            PipeRow0Zero(tbl + off[t], p0, m0, cp0, cm0);
        }
        for (int t = n; t < n + 2; t++)
        {
            if (t >= 2 && t - 2 < n) PipeMaskedStep(tbl + off[t - 2] + 16, k2, p2, m2, cp1, cm1, cp2, cm2);
            if (t >= 1 && t - 1 < n) PipeMaskedStep(tbl + off[t - 1] + 8, k1, p1, m1, cp0, cm0, cp1, cm1);
        }
        StoreVec(pvOut, p0); StoreVec(mvOut, m0); StoreVec(pvOut + 8, p1); StoreVec(mvOut + 8, m1); StoreVec(pvOut + 16, p2); StoreVec(mvOut + 16, m2);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization | MethodImplOptions.NoInlining)]
    static void PipeStackAlone4(ulong* tbl, ulong* keep, int* off, int n, ulong* pvOut, ulong* mvOut)
    {
        ulong* p0 = stackalloc ulong[8], m0 = stackalloc ulong[8], cp0 = stackalloc ulong[8], cm0 = stackalloc ulong[8];
        ulong* p1 = stackalloc ulong[8], m1 = stackalloc ulong[8], cp1 = stackalloc ulong[8], cm1 = stackalloc ulong[8];
        ulong* p2 = stackalloc ulong[8], m2 = stackalloc ulong[8], cp2 = stackalloc ulong[8], cm2 = stackalloc ulong[8];
        ulong* p3 = stackalloc ulong[8], m3 = stackalloc ulong[8], cp3 = stackalloc ulong[8], cm3 = stackalloc ulong[8];
        for (int l = 0; l < 8; l++) { p0[l] = ~0UL; m0[l] = 0; cp0[l] = 0; cm0[l] = 0; p1[l] = ~0UL; m1[l] = 0; cp1[l] = 0; cm1[l] = 0; p2[l] = ~0UL; m2[l] = 0; cp2[l] = 0; cm2[l] = 0; p3[l] = ~0UL; m3[l] = 0; cp3[l] = 0; cm3[l] = 0; }
        ulong* k1 = keep + 8, k2 = keep + 16, k3 = keep + 24;
        for (int t = 0; t < 3 && t < n; t++)
        {
            if (t >= 2) PipeMaskedStep(tbl + off[t - 2] + 16, k2, p2, m2, cp1, cm1, cp2, cm2);
            if (t >= 1) PipeMaskedStep(tbl + off[t - 1] + 8, k1, p1, m1, cp0, cm0, cp1, cm1);
            PipeRow0Zero(tbl + off[t], p0, m0, cp0, cm0);
        }
        for (int t = 3; t < n; t++)
        {
            PipeMaskedStep(tbl + off[t - 3] + 24, k3, p3, m3, cp2, cm2, cp3, cm3);
            PipeMaskedStep(tbl + off[t - 2] + 16, k2, p2, m2, cp1, cm1, cp2, cm2);
            PipeMaskedStep(tbl + off[t - 1] + 8, k1, p1, m1, cp0, cm0, cp1, cm1);
            PipeRow0Zero(tbl + off[t], p0, m0, cp0, cm0);
        }
        for (int t = n; t < n + 3; t++)
        {
            if (t >= 3 && t - 3 < n) PipeMaskedStep(tbl + off[t - 3] + 24, k3, p3, m3, cp2, cm2, cp3, cm3);
            if (t >= 2 && t - 2 < n) PipeMaskedStep(tbl + off[t - 2] + 16, k2, p2, m2, cp1, cm1, cp2, cm2);
            if (t >= 1 && t - 1 < n) PipeMaskedStep(tbl + off[t - 1] + 8, k1, p1, m1, cp0, cm0, cp1, cm1);
        }
        StoreVec(pvOut, p0); StoreVec(mvOut, m0); StoreVec(pvOut + 8, p1); StoreVec(mvOut + 8, m1); StoreVec(pvOut + 16, p2); StoreVec(mvOut + 16, m2); StoreVec(pvOut + 24, p3); StoreVec(mvOut + 24, m3);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization | MethodImplOptions.NoInlining)]
    static void PipeStackAlone5(ulong* tbl, ulong* keep, int* off, int n, ulong* pvOut, ulong* mvOut)
    {
        ulong* p0 = stackalloc ulong[8], m0 = stackalloc ulong[8], cp0 = stackalloc ulong[8], cm0 = stackalloc ulong[8];
        ulong* p1 = stackalloc ulong[8], m1 = stackalloc ulong[8], cp1 = stackalloc ulong[8], cm1 = stackalloc ulong[8];
        ulong* p2 = stackalloc ulong[8], m2 = stackalloc ulong[8], cp2 = stackalloc ulong[8], cm2 = stackalloc ulong[8];
        ulong* p3 = stackalloc ulong[8], m3 = stackalloc ulong[8], cp3 = stackalloc ulong[8], cm3 = stackalloc ulong[8];
        ulong* p4 = stackalloc ulong[8], m4 = stackalloc ulong[8], cp4 = stackalloc ulong[8], cm4 = stackalloc ulong[8];
        for (int l = 0; l < 8; l++) { p0[l] = ~0UL; m0[l] = 0; cp0[l] = 0; cm0[l] = 0; p1[l] = ~0UL; m1[l] = 0; cp1[l] = 0; cm1[l] = 0; p2[l] = ~0UL; m2[l] = 0; cp2[l] = 0; cm2[l] = 0; p3[l] = ~0UL; m3[l] = 0; cp3[l] = 0; cm3[l] = 0; p4[l] = ~0UL; m4[l] = 0; cp4[l] = 0; cm4[l] = 0; }
        ulong* k1 = keep + 8, k2 = keep + 16, k3 = keep + 24, k4 = keep + 32;
        for (int t = 0; t < 4 && t < n; t++)
        {
            if (t >= 3) PipeMaskedStep(tbl + off[t - 3] + 24, k3, p3, m3, cp2, cm2, cp3, cm3);
            if (t >= 2) PipeMaskedStep(tbl + off[t - 2] + 16, k2, p2, m2, cp1, cm1, cp2, cm2);
            if (t >= 1) PipeMaskedStep(tbl + off[t - 1] + 8, k1, p1, m1, cp0, cm0, cp1, cm1);
            PipeRow0Zero(tbl + off[t], p0, m0, cp0, cm0);
        }
        for (int t = 4; t < n; t++)
        {
            PipeMaskedStep(tbl + off[t - 4] + 32, k4, p4, m4, cp3, cm3, cp4, cm4);
            PipeMaskedStep(tbl + off[t - 3] + 24, k3, p3, m3, cp2, cm2, cp3, cm3);
            PipeMaskedStep(tbl + off[t - 2] + 16, k2, p2, m2, cp1, cm1, cp2, cm2);
            PipeMaskedStep(tbl + off[t - 1] + 8, k1, p1, m1, cp0, cm0, cp1, cm1);
            PipeRow0Zero(tbl + off[t], p0, m0, cp0, cm0);
        }
        for (int t = n; t < n + 4; t++)
        {
            if (t >= 4 && t - 4 < n) PipeMaskedStep(tbl + off[t - 4] + 32, k4, p4, m4, cp3, cm3, cp4, cm4);
            if (t >= 3 && t - 3 < n) PipeMaskedStep(tbl + off[t - 3] + 24, k3, p3, m3, cp2, cm2, cp3, cm3);
            if (t >= 2 && t - 2 < n) PipeMaskedStep(tbl + off[t - 2] + 16, k2, p2, m2, cp1, cm1, cp2, cm2);
            if (t >= 1 && t - 1 < n) PipeMaskedStep(tbl + off[t - 1] + 8, k1, p1, m1, cp0, cm0, cp1, cm1);
        }
        StoreVec(pvOut, p0); StoreVec(mvOut, m0); StoreVec(pvOut + 8, p1); StoreVec(mvOut + 8, m1); StoreVec(pvOut + 16, p2); StoreVec(mvOut + 16, m2); StoreVec(pvOut + 24, p3); StoreVec(mvOut + 24, m3); StoreVec(pvOut + 32, p4); StoreVec(mvOut + 32, m4);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization | MethodImplOptions.NoInlining)]
    static void PipeStackAlone6(ulong* tbl, ulong* keep, int* off, int n, ulong* pvOut, ulong* mvOut)
    {
        ulong* p0 = stackalloc ulong[8], m0 = stackalloc ulong[8], cp0 = stackalloc ulong[8], cm0 = stackalloc ulong[8];
        ulong* p1 = stackalloc ulong[8], m1 = stackalloc ulong[8], cp1 = stackalloc ulong[8], cm1 = stackalloc ulong[8];
        ulong* p2 = stackalloc ulong[8], m2 = stackalloc ulong[8], cp2 = stackalloc ulong[8], cm2 = stackalloc ulong[8];
        ulong* p3 = stackalloc ulong[8], m3 = stackalloc ulong[8], cp3 = stackalloc ulong[8], cm3 = stackalloc ulong[8];
        ulong* p4 = stackalloc ulong[8], m4 = stackalloc ulong[8], cp4 = stackalloc ulong[8], cm4 = stackalloc ulong[8];
        ulong* p5 = stackalloc ulong[8], m5 = stackalloc ulong[8], cp5 = stackalloc ulong[8], cm5 = stackalloc ulong[8];
        for (int l = 0; l < 8; l++) { p0[l] = ~0UL; m0[l] = 0; cp0[l] = 0; cm0[l] = 0; p1[l] = ~0UL; m1[l] = 0; cp1[l] = 0; cm1[l] = 0; p2[l] = ~0UL; m2[l] = 0; cp2[l] = 0; cm2[l] = 0; p3[l] = ~0UL; m3[l] = 0; cp3[l] = 0; cm3[l] = 0; p4[l] = ~0UL; m4[l] = 0; cp4[l] = 0; cm4[l] = 0; p5[l] = ~0UL; m5[l] = 0; cp5[l] = 0; cm5[l] = 0; }
        ulong* k1 = keep + 8, k2 = keep + 16, k3 = keep + 24, k4 = keep + 32, k5 = keep + 40;
        for (int t = 0; t < 5 && t < n; t++)
        {
            if (t >= 4) PipeMaskedStep(tbl + off[t - 4] + 32, k4, p4, m4, cp3, cm3, cp4, cm4);
            if (t >= 3) PipeMaskedStep(tbl + off[t - 3] + 24, k3, p3, m3, cp2, cm2, cp3, cm3);
            if (t >= 2) PipeMaskedStep(tbl + off[t - 2] + 16, k2, p2, m2, cp1, cm1, cp2, cm2);
            if (t >= 1) PipeMaskedStep(tbl + off[t - 1] + 8, k1, p1, m1, cp0, cm0, cp1, cm1);
            PipeRow0Zero(tbl + off[t], p0, m0, cp0, cm0);
        }
        for (int t = 5; t < n; t++)
        {
            PipeMaskedStep(tbl + off[t - 5] + 40, k5, p5, m5, cp4, cm4, cp5, cm5);
            PipeMaskedStep(tbl + off[t - 4] + 32, k4, p4, m4, cp3, cm3, cp4, cm4);
            PipeMaskedStep(tbl + off[t - 3] + 24, k3, p3, m3, cp2, cm2, cp3, cm3);
            PipeMaskedStep(tbl + off[t - 2] + 16, k2, p2, m2, cp1, cm1, cp2, cm2);
            PipeMaskedStep(tbl + off[t - 1] + 8, k1, p1, m1, cp0, cm0, cp1, cm1);
            PipeRow0Zero(tbl + off[t], p0, m0, cp0, cm0);
        }
        for (int t = n; t < n + 5; t++)
        {
            if (t >= 5 && t - 5 < n) PipeMaskedStep(tbl + off[t - 5] + 40, k5, p5, m5, cp4, cm4, cp5, cm5);
            if (t >= 4 && t - 4 < n) PipeMaskedStep(tbl + off[t - 4] + 32, k4, p4, m4, cp3, cm3, cp4, cm4);
            if (t >= 3 && t - 3 < n) PipeMaskedStep(tbl + off[t - 3] + 24, k3, p3, m3, cp2, cm2, cp3, cm3);
            if (t >= 2 && t - 2 < n) PipeMaskedStep(tbl + off[t - 2] + 16, k2, p2, m2, cp1, cm1, cp2, cm2);
            if (t >= 1 && t - 1 < n) PipeMaskedStep(tbl + off[t - 1] + 8, k1, p1, m1, cp0, cm0, cp1, cm1);
        }
        StoreVec(pvOut, p0); StoreVec(mvOut, m0); StoreVec(pvOut + 8, p1); StoreVec(mvOut + 8, m1); StoreVec(pvOut + 16, p2); StoreVec(mvOut + 16, m2);
        StoreVec(pvOut + 24, p3); StoreVec(mvOut + 24, m3); StoreVec(pvOut + 32, p4); StoreVec(mvOut + 32, m4); StoreVec(pvOut + 40, p5); StoreVec(mvOut + 40, m5);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization | MethodImplOptions.NoInlining)]
    static void PipeStackGeneric(ulong* tbl, ulong* keep, int* off, int n, int H, bool readCarry, bool writeCarry, ulong* carryP, ulong* carryM, ulong* pvOut, ulong* mvOut)
    {
        for (int i = 0; i < H * W; i++) { pvOut[i] = ~0UL; mvOut[i] = 0; }
        ulong* cp = stackalloc ulong[8], cm = stackalloc ulong[8];
        for (int t = 0; t < n; t++)
        {
            ulong* row = tbl + off[t];
            if (readCarry) PipeMaskedStep(row, keep, pvOut, mvOut, carryP + t * W, carryM + t * W, cp, cm);
            else PipeRow0Zero(row, pvOut, mvOut, cp, cm);
            for (int h = 1; h < H; h++)
                PipeMaskedStep(row + h * W, keep + h * W, pvOut + h * W, mvOut + h * W, cp, cm, cp, cm);
            if (writeCarry) { StoreVec(carryP + t * W, cp); StoreVec(carryM + t * W, cm); }
        }
    }

    // ==================== UNPACKED 32-BIT FLAT KERNELS (16 LANES/ZMM, 10 OPS/STEP, ZERO SPILLS!) ====================
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void ExecFlat32ShortGroup(SharedCtx* ctx, int tStart, int tCount)
    {
        int K = ctx->Flat32K, stride = ctx->Flat32Stride, n32 = ctx->Short32End;
        uint* tbl = ctx->Flat32Tbl, live = ctx->Flat32Live;
        uint* pAll = stackalloc uint[4 * 32]; uint* mAll = stackalloc uint[4 * 32];

        for (int vOff = 0; vOff < K; vOff += 2)
        {
            int chunkK = Math.Min(2, K - vOff);
            int laneBase = vOff * 16;
            int laneEnd = Math.Min(n32, laneBase + chunkK * 16);
            if (tStart + tCount - 1 <= laneBase) break;
            uint* subTbl = tbl + laneBase;

            if (tCount == 4)
            {
                WordMeta w0 = ctx->Active[tStart], w1 = ctx->Active[tStart + 1], w2 = ctx->Active[tStart + 2], w3 = ctx->Active[tStart + 3];
                byte* t0 = ctx->Ids + w0.IdOffset, t1 = ctx->Ids + w1.IdOffset, t2 = ctx->Ids + w2.IdOffset, t3 = ctx->Ids + w3.IdOffset;
                if (chunkK == 2) Flat32_K2_T4(subTbl, stride, t0, w0.Len, t1, w1.Len, t2, w2.Len, t3, w3.Len, pAll, mAll);
                else Flat32_K1_T4(subTbl, stride, t0, w0.Len, t1, w1.Len, t2, w2.Len, t3, w3.Len, pAll, mAll);
            }
            else if (tCount == 2)
            {
                WordMeta w0 = ctx->Active[tStart], w1 = ctx->Active[tStart + 1];
                byte* t0 = ctx->Ids + w0.IdOffset, t1 = ctx->Ids + w1.IdOffset;
                if (chunkK == 2) Flat32_K2_T2(subTbl, stride, t0, w0.Len, t1, w1.Len, pAll, mAll);
                else Flat32_K1_T2(subTbl, stride, t0, w0.Len, t1, w1.Len, pAll, mAll);
            }
            else
            {
                for (int ti = 0; ti < tCount; ti++)
                {
                    WordMeta wt = ctx->Active[tStart + ti]; byte* tt = ctx->Ids + wt.IdOffset;
                    uint* po = pAll + ti * 32, mo = mAll + ti * 32;
                    if (chunkK == 2) Flat32_K2_T1(subTbl, stride, tt, wt.Len, po, mo);
                    else Flat32_K1_T1(subTbl, stride, tt, wt.Len, po, mo);
                }
            }

            for (int ti = 0; ti < tCount; ti++)
            {
                int tIdx = tStart + ti; WordMeta wt = ctx->Active[tIdx];
                int tOrig = wt.OrigIdx, tLen = wt.Len, lim = Math.Min(laneEnd, tIdx);
                uint* po = pAll + ti * 32, mo = mAll + ti * 32;
                for (int k = laneBase; k < lim; k++)
                {
                    int l = k - laneBase; uint lv = live[k];
                    int d = tLen + BitOperations.PopCount(po[l] & lv) - BitOperations.PopCount(mo[l] & lv);
                    Put(ctx->OutPtr, ctx->BaseOff, ctx->Active[k].OrigIdx, tOrig, d);
                }
            }
        }

        if (ctx->UseShortcuts != 0 && ctx->NUniforms > 0)
        {
            for (int ti = 0; ti < tCount; ti++)
                ComputeUniformForText(ctx->OutPtr, ctx->BaseOff, ctx->Ids, ctx->Alpha, ctx->Active[tStart + ti], ctx->Uniforms, ctx->NUniforms);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void ExecFlat32RemGroup(SharedCtx* ctx, int* textIdxs, int* textNeeds, int textCount)
    {
        int nRem32 = ctx->RemFlat32Count;
        int chunkK = (nRem32 + 15) / 16;
        int stride = ctx->Flat32Stride;
        uint* tbl = ctx->Flat32Tbl, live = ctx->Flat32Live;
        uint* pAll = stackalloc uint[4 * 32]; uint* mAll = stackalloc uint[4 * 32];

        if (textCount == 4)
        {
            WordMeta w0 = ctx->Active[textIdxs[0]], w1 = ctx->Active[textIdxs[1]], w2 = ctx->Active[textIdxs[2]], w3 = ctx->Active[textIdxs[3]];
            byte* t0 = ctx->Ids + w0.IdOffset, t1 = ctx->Ids + w1.IdOffset, t2 = ctx->Ids + w2.IdOffset, t3 = ctx->Ids + w3.IdOffset;
            if (chunkK == 2) Flat32_K2_T4(tbl, stride, t0, w0.Len, t1, w1.Len, t2, w2.Len, t3, w3.Len, pAll, mAll);
            else Flat32_K1_T4(tbl, stride, t0, w0.Len, t1, w1.Len, t2, w2.Len, t3, w3.Len, pAll, mAll);
        }
        else if (textCount == 2)
        {
            WordMeta w0 = ctx->Active[textIdxs[0]], w1 = ctx->Active[textIdxs[1]];
            byte* t0 = ctx->Ids + w0.IdOffset, t1 = ctx->Ids + w1.IdOffset;
            if (chunkK == 2) Flat32_K2_T2(tbl, stride, t0, w0.Len, t1, w1.Len, pAll, mAll);
            else Flat32_K1_T2(tbl, stride, t0, w0.Len, t1, w1.Len, pAll, mAll);
        }
        else
        {
            for (int ti = 0; ti < textCount; ti++)
            {
                WordMeta wt = ctx->Active[textIdxs[ti]]; byte* tt = ctx->Ids + wt.IdOffset;
                uint* po = pAll + ti * 32, mo = mAll + ti * 32;
                if (chunkK == 2) Flat32_K2_T1(tbl, stride, tt, wt.Len, po, mo);
                else Flat32_K1_T1(tbl, stride, tt, wt.Len, po, mo);
            }
        }

        for (int ti = 0; ti < textCount; ti++)
        {
            WordMeta wt = ctx->Active[textIdxs[ti]];
            int tOrig = wt.OrigIdx, tLen = wt.Len;
            int need = textNeeds[ti];
            int lim32 = Math.Min(need, nRem32);
            uint* po = pAll + ti * 32, mo = mAll + ti * 32;
            for (int k = 0; k < lim32; k++)
            {
                uint lv = live[k];
                int d = tLen + BitOperations.PopCount(po[k] & lv) - BitOperations.PopCount(mo[k] & lv);
                Put(ctx->OutPtr, ctx->BaseOff, ctx->Active[k].OrigIdx, tOrig, d);
            }
            // Handle any 1..2 stragglers (33..64B) across ALL textCount texts IN PARALLEL (4-lane ymm, breaks 9-cycle scalar dependency chain!)
        }
        int maxNeed = 0;
        for (int ti = 0; ti < textCount; ti++) if (textNeeds[ti] > maxNeed) maxNeed = textNeeds[ti];
        if (maxNeed > nRem32)
        {
            ulong* singlePeq = ctx->SinglePeq;
            int spBase = ctx->SinglePeqBase, spStride = ctx->SinglePeqStride;
            for (int k = nRem32; k < maxNeed; k++)
            {
                WordMeta pat = ctx->Active[k];
                ulong* col = singlePeq + (k - spBase);
                ulong mask = pat.Len == 64 ? ~0UL : (1UL << pat.Len) - 1UL;
                if (textCount == 4)
                {
                    WordMeta w0 = ctx->Active[textIdxs[0]], w1 = ctx->Active[textIdxs[1]], w2 = ctx->Active[textIdxs[2]], w3 = ctx->Active[textIdxs[3]];
                    byte* t0 = ctx->Ids + w0.IdOffset, t1 = ctx->Ids + w1.IdOffset, t2 = ctx->Ids + w2.IdOffset, t3 = ctx->Ids + w3.IdOffset;
                    ulong* pv = stackalloc ulong[4]; ulong* mv = stackalloc ulong[4];
                    StragglerT4(col, spStride, t0, w0.Len, t1, w1.Len, t2, w2.Len, t3, w3.Len, pv, mv);
                    for (int ti = 0; ti < 4; ti++)
                    {
                        if (k >= textNeeds[ti]) continue;
                        WordMeta wt = ctx->Active[textIdxs[ti]];
                        int d = wt.Len + BitOperations.PopCount(pv[ti] & mask) - BitOperations.PopCount(mv[ti] & mask);
                        Put(ctx->OutPtr, ctx->BaseOff, pat.OrigIdx, wt.OrigIdx, d);
                    }
                }
                else
                {
                    for (int ti = 0; ti < textCount; ti++)
                    {
                        if (k >= textNeeds[ti]) continue;
                        WordMeta wt = ctx->Active[textIdxs[ti]];
                        byte* tt = ctx->Ids + wt.IdOffset;
                        int tLen = wt.Len;
                        ulong pv = ~0UL, mv = 0UL;
                        for (int j = 0; j < tLen; j++)
                        {
                            ulong eq = col[tt[j] * spStride], xv = eq | mv;
                            ulong xh = (((eq & pv) + pv) ^ pv) | eq, ph = (xh | pv) & ~mv, mh = pv & xh;
                            ulong ps = ph << 1, ms = mh << 1;
                            pv = (xv & ms) | (~xv & ps); mv = xv & ~ps;
                        }
                        int d = tLen + BitOperations.PopCount(pv & mask) - BitOperations.PopCount(mv & mask);
                        Put(ctx->OutPtr, ctx->BaseOff, pat.OrigIdx, wt.OrigIdx, d);
                    }
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization | MethodImplOptions.NoInlining)]
    static void StragglerT4(ulong* col, int spStride, byte* t0, int n0, byte* t1, int n1, byte* t2, int n2, byte* t3, int n3, ulong* pOut, ulong* mOut)
    {
        ulong* p = stackalloc ulong[4]; ulong* m = stackalloc ulong[4]; ulong* eqv = stackalloc ulong[4];
        for (int l = 0; l < 4; l++) { p[l] = ~0UL; m[l] = 0; }
        int j = 0;
        for (; j < n0; j++)
        {
            eqv[0] = col[t0[j] * spStride]; eqv[1] = col[t1[j] * spStride];
            eqv[2] = col[t2[j] * spStride]; eqv[3] = col[t3[j] * spStride];
            for (int l = 0; l < 4; l++)
            {
                ulong eq = eqv[l], pv = p[l], mv = m[l], xv = eq | mv;
                ulong xh = (((eq & pv) + pv) ^ pv) | eq, ph = (xh | pv) & ~mv, mh = pv & xh;
                ulong ps = ph << 1, ms = mh << 1;
                p[l] = (xv & ms) | (~xv & ps); m[l] = xv & ~ps;
            }
        }
        ulong p1 = p[1], m1 = m[1], p2 = p[2], m2 = m[2], p3 = p[3], m3 = m[3];
        for (int k = j; k < n1; k++) { ulong eq = col[t1[k] * spStride], xv = eq | m1, xh = (((eq & p1) + p1) ^ p1) | eq, ps = ((xh | p1) & ~m1) << 1, ms = (p1 & xh) << 1; p1 = (xv & ms) | (~xv & ps); m1 = xv & ~ps; }
        for (int k = j; k < n2; k++) { ulong eq = col[t2[k] * spStride], xv = eq | m2, xh = (((eq & p2) + p2) ^ p2) | eq, ps = ((xh | p2) & ~m2) << 1, ms = (p2 & xh) << 1; p2 = (xv & ms) | (~xv & ps); m2 = xv & ~ps; }
        for (int k = j; k < n3; k++) { ulong eq = col[t3[k] * spStride], xv = eq | m3, xh = (((eq & p3) + p3) ^ p3) | eq, ps = ((xh | p3) & ~m3) << 1, ms = (p3 & xh) << 1; p3 = (xv & ms) | (~xv & ps); m3 = xv & ~ps; }
        pOut[0] = p[0]; mOut[0] = m[0]; pOut[1] = p1; mOut[1] = m1; pOut[2] = p2; mOut[2] = m2; pOut[3] = p3; mOut[3] = m3;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void StoreVec32(uint* dst, uint* src, int count) { for (int l = 0; l < count; l++) dst[l] = src[l]; }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void FlatStep32_16(uint* row, uint* p, uint* m)
    {
        for (int l = 0; l < 16; l++)
        {
            uint eq = row[l], pv = p[l], mv = m[l], xv = eq | mv;
            uint xh = (((eq & pv) + pv) ^ pv) | eq, ph = (xh | pv) & ~mv, mh = pv & xh;
            uint ps = ph << 1, ms = mh << 1;
            p[l] = (xv & ms) | (~xv & ps); m[l] = xv & ~ps;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization | MethodImplOptions.NoInlining)]
    static void Flat32_K2_T4(uint* tbl, int stride, byte* t0, int n0, byte* t1, int n1, byte* t2, int n2, byte* t3, int n3, uint* pOut, uint* mOut)
    {
        uint* p0a = stackalloc uint[16], m0a = stackalloc uint[16], p0b = stackalloc uint[16], m0b = stackalloc uint[16];
        uint* p1a = stackalloc uint[16], m1a = stackalloc uint[16], p1b = stackalloc uint[16], m1b = stackalloc uint[16];
        uint* p2a = stackalloc uint[16], m2a = stackalloc uint[16], p2b = stackalloc uint[16], m2b = stackalloc uint[16];
        uint* p3a = stackalloc uint[16], m3a = stackalloc uint[16], p3b = stackalloc uint[16], m3b = stackalloc uint[16];
        for (int l = 0; l < 16; l++) { p0a[l] = ~0u; m0a[l] = 0; p0b[l] = ~0u; m0b[l] = 0; p1a[l] = ~0u; m1a[l] = 0; p1b[l] = ~0u; m1b[l] = 0; p2a[l] = ~0u; m2a[l] = 0; p2b[l] = ~0u; m2b[l] = 0; p3a[l] = ~0u; m3a[l] = 0; p3b[l] = ~0u; m3b[l] = 0; }
        int j = 0;
        for (; j < n0; j++)
        {
            uint* r0 = tbl + t0[j] * stride; uint* r1 = tbl + t1[j] * stride; uint* r2 = tbl + t2[j] * stride; uint* r3 = tbl + t3[j] * stride;
            FlatStep32_16(r0, p0a, m0a); FlatStep32_16(r0 + 16, p0b, m0b); FlatStep32_16(r1, p1a, m1a); FlatStep32_16(r1 + 16, p1b, m1b);
            FlatStep32_16(r2, p2a, m2a); FlatStep32_16(r2 + 16, p2b, m2b); FlatStep32_16(r3, p3a, m3a); FlatStep32_16(r3 + 16, p3b, m3b);
        }
        for (; j < n1; j++) { uint* r1 = tbl + t1[j] * stride; uint* r2 = tbl + t2[j] * stride; uint* r3 = tbl + t3[j] * stride; FlatStep32_16(r1, p1a, m1a); FlatStep32_16(r1 + 16, p1b, m1b); FlatStep32_16(r2, p2a, m2a); FlatStep32_16(r2 + 16, p2b, m2b); FlatStep32_16(r3, p3a, m3a); FlatStep32_16(r3 + 16, p3b, m3b); }
        for (; j < n2; j++) { uint* r2 = tbl + t2[j] * stride; uint* r3 = tbl + t3[j] * stride; FlatStep32_16(r2, p2a, m2a); FlatStep32_16(r2 + 16, p2b, m2b); FlatStep32_16(r3, p3a, m3a); FlatStep32_16(r3 + 16, p3b, m3b); }
        for (; j < n3; j++) { uint* r3 = tbl + t3[j] * stride; FlatStep32_16(r3, p3a, m3a); FlatStep32_16(r3 + 16, p3b, m3b); }
        StoreVec32(pOut, p0a, 16); StoreVec32(pOut + 16, p0b, 16); StoreVec32(mOut, m0a, 16); StoreVec32(mOut + 16, m0b, 16);
        StoreVec32(pOut + 32, p1a, 16); StoreVec32(pOut + 48, p1b, 16); StoreVec32(mOut + 32, m1a, 16); StoreVec32(mOut + 48, m1b, 16);
        StoreVec32(pOut + 64, p2a, 16); StoreVec32(pOut + 80, p2b, 16); StoreVec32(mOut + 64, m2a, 16); StoreVec32(mOut + 80, m2b, 16);
        StoreVec32(pOut + 96, p3a, 16); StoreVec32(pOut + 112, p3b, 16); StoreVec32(mOut + 96, m3a, 16); StoreVec32(mOut + 112, m3b, 16);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization | MethodImplOptions.NoInlining)]
    static void Flat32_K1_T4(uint* tbl, int stride, byte* t0, int n0, byte* t1, int n1, byte* t2, int n2, byte* t3, int n3, uint* pOut, uint* mOut)
    {
        uint* p0 = stackalloc uint[16], m0 = stackalloc uint[16], p1 = stackalloc uint[16], m1 = stackalloc uint[16];
        uint* p2 = stackalloc uint[16], m2 = stackalloc uint[16], p3 = stackalloc uint[16], m3 = stackalloc uint[16];
        for (int l = 0; l < 16; l++) { p0[l] = ~0u; m0[l] = 0; p1[l] = ~0u; m1[l] = 0; p2[l] = ~0u; m2[l] = 0; p3[l] = ~0u; m3[l] = 0; }
        int j = 0;
        for (; j < n0; j++) { FlatStep32_16(tbl + t0[j] * stride, p0, m0); FlatStep32_16(tbl + t1[j] * stride, p1, m1); FlatStep32_16(tbl + t2[j] * stride, p2, m2); FlatStep32_16(tbl + t3[j] * stride, p3, m3); }
        for (; j < n1; j++) { FlatStep32_16(tbl + t1[j] * stride, p1, m1); FlatStep32_16(tbl + t2[j] * stride, p2, m2); FlatStep32_16(tbl + t3[j] * stride, p3, m3); }
        for (; j < n2; j++) { FlatStep32_16(tbl + t2[j] * stride, p2, m2); FlatStep32_16(tbl + t3[j] * stride, p3, m3); }
        for (; j < n3; j++) FlatStep32_16(tbl + t3[j] * stride, p3, m3);
        StoreVec32(pOut, p0, 16); StoreVec32(mOut, m0, 16); StoreVec32(pOut + 32, p1, 16); StoreVec32(mOut + 32, m1, 16);
        StoreVec32(pOut + 64, p2, 16); StoreVec32(mOut + 64, m2, 16); StoreVec32(pOut + 96, p3, 16); StoreVec32(mOut + 96, m3, 16);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization | MethodImplOptions.NoInlining)]
    static void Flat32_K2_T2(uint* tbl, int stride, byte* t0, int n0, byte* t1, int n1, uint* pOut, uint* mOut)
    {
        uint* p0a = stackalloc uint[16], m0a = stackalloc uint[16], p0b = stackalloc uint[16], m0b = stackalloc uint[16];
        uint* p1a = stackalloc uint[16], m1a = stackalloc uint[16], p1b = stackalloc uint[16], m1b = stackalloc uint[16];
        for (int l = 0; l < 16; l++) { p0a[l] = ~0u; m0a[l] = 0; p0b[l] = ~0u; m0b[l] = 0; p1a[l] = ~0u; m1a[l] = 0; p1b[l] = ~0u; m1b[l] = 0; }
        int j = 0;
        for (; j < n0; j++) { uint* r0 = tbl + t0[j] * stride; uint* r1 = tbl + t1[j] * stride; FlatStep32_16(r0, p0a, m0a); FlatStep32_16(r0 + 16, p0b, m0b); FlatStep32_16(r1, p1a, m1a); FlatStep32_16(r1 + 16, p1b, m1b); }
        for (; j < n1; j++) { uint* r1 = tbl + t1[j] * stride; FlatStep32_16(r1, p1a, m1a); FlatStep32_16(r1 + 16, p1b, m1b); }
        StoreVec32(pOut, p0a, 16); StoreVec32(pOut + 16, p0b, 16); StoreVec32(mOut, m0a, 16); StoreVec32(mOut + 16, m0b, 16);
        StoreVec32(pOut + 32, p1a, 16); StoreVec32(pOut + 48, p1b, 16); StoreVec32(mOut + 32, m1a, 16); StoreVec32(mOut + 48, m1b, 16);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization | MethodImplOptions.NoInlining)]
    static void Flat32_K1_T2(uint* tbl, int stride, byte* t0, int n0, byte* t1, int n1, uint* pOut, uint* mOut)
    {
        uint* p0 = stackalloc uint[16], m0 = stackalloc uint[16], p1 = stackalloc uint[16], m1 = stackalloc uint[16];
        for (int l = 0; l < 16; l++) { p0[l] = ~0u; m0[l] = 0; p1[l] = ~0u; m1[l] = 0; }
        int j = 0;
        for (; j < n0; j++) { FlatStep32_16(tbl + t0[j] * stride, p0, m0); FlatStep32_16(tbl + t1[j] * stride, p1, m1); }
        for (; j < n1; j++) FlatStep32_16(tbl + t1[j] * stride, p1, m1);
        StoreVec32(pOut, p0, 16); StoreVec32(mOut, m0, 16); StoreVec32(pOut + 32, p1, 16); StoreVec32(mOut + 32, m1, 16);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization | MethodImplOptions.NoInlining)]
    static void Flat32_K2_T1(uint* tbl, int stride, byte* t0, int n0, uint* pOut, uint* mOut)
    {
        uint* p0a = stackalloc uint[16], m0a = stackalloc uint[16], p0b = stackalloc uint[16], m0b = stackalloc uint[16];
        for (int l = 0; l < 16; l++) { p0a[l] = ~0u; m0a[l] = 0; p0b[l] = ~0u; m0b[l] = 0; }
        for (int j = 0; j < n0; j++) { uint* r0 = tbl + t0[j] * stride; FlatStep32_16(r0, p0a, m0a); FlatStep32_16(r0 + 16, p0b, m0b); }
        StoreVec32(pOut, p0a, 16); StoreVec32(pOut + 16, p0b, 16); StoreVec32(mOut, m0a, 16); StoreVec32(mOut + 16, m0b, 16);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization | MethodImplOptions.NoInlining)]
    static void Flat32_K1_T1(uint* tbl, int stride, byte* t0, int n0, uint* pOut, uint* mOut)
    {
        uint* p0 = stackalloc uint[16], m0 = stackalloc uint[16];
        for (int l = 0; l < 16; l++) { p0[l] = ~0u; m0[l] = 0; }
        for (int j = 0; j < n0; j++) FlatStep32_16(tbl + t0[j] * stride, p0, m0);
        StoreVec32(pOut, p0, 16); StoreVec32(mOut, m0, 16);
    }

    // ==================== PACKED MULTI-TEXT SHORT KERNELS ====================
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void ExecPackedGroup(SharedCtx* ctx, ulong* tbl, ulong* tops, int K, int stride, PackedPlace* places, int nPlaces, int* textIdxs, int* textNeeds, int textCount, bool doUniforms)
    {
        ulong* pAll = stackalloc ulong[4 * 32];
        ulong* mAll = stackalloc ulong[4 * 32];

        for (int vOff = 0; vOff < K; vOff += 4)
        {
            int chunkK = Math.Min(4, K - vOff);
            int laneBase = vOff * W;
            int laneEnd = laneBase + chunkK * W;
            ulong* subTbl = tbl + laneBase;
            ulong* subTop = tops + laneBase;

            if (textCount == 4 && chunkK <= 2)
            {
                WordMeta w0 = ctx->Active[textIdxs[0]], w1 = ctx->Active[textIdxs[1]], w2 = ctx->Active[textIdxs[2]], w3 = ctx->Active[textIdxs[3]];
                byte* t0 = ctx->Ids + w0.IdOffset, t1 = ctx->Ids + w1.IdOffset, t2 = ctx->Ids + w2.IdOffset, t3 = ctx->Ids + w3.IdOffset;
                if (chunkK == 2) PackedK2_T4(subTbl, stride, subTop, t0, w0.Len, t1, w1.Len, t2, w2.Len, t3, w3.Len, pAll, mAll);
                else PackedK1_T4(subTbl, stride, subTop, t0, w0.Len, t1, w1.Len, t2, w2.Len, t3, w3.Len, pAll, mAll);
            }
            else if (textCount == 2)
            {
                WordMeta w0 = ctx->Active[textIdxs[0]], w1 = ctx->Active[textIdxs[1]];
                byte* t0 = ctx->Ids + w0.IdOffset, t1 = ctx->Ids + w1.IdOffset;
                if (chunkK == 4) PackedK4_T2(subTbl, stride, subTop, t0, w0.Len, t1, w1.Len, pAll, mAll);
                else if (chunkK == 3) PackedK3_T2(subTbl, stride, subTop, t0, w0.Len, t1, w1.Len, pAll, mAll);
                else if (chunkK == 2) PackedK2_T2(subTbl, stride, subTop, t0, w0.Len, t1, w1.Len, pAll, mAll);
                else PackedK1_T2(subTbl, stride, subTop, t0, w0.Len, t1, w1.Len, pAll, mAll);
            }
            else
            {
                for (int ti = 0; ti < textCount; ti++)
                {
                    WordMeta wt = ctx->Active[textIdxs[ti]];
                    byte* tt = ctx->Ids + wt.IdOffset;
                    ulong* po = pAll + ti * 32, mo = mAll + ti * 32;
                    if (chunkK == 4) PackedK4_T1(subTbl, stride, subTop, tt, wt.Len, po, mo);
                    else if (chunkK == 3) PackedK3_T1(subTbl, stride, subTop, tt, wt.Len, po, mo);
                    else if (chunkK == 2) PackedK2_T1(subTbl, stride, subTop, tt, wt.Len, po, mo);
                    else PackedK1_T1(subTbl, stride, subTop, tt, wt.Len, po, mo);
                }
            }

            for (int ti = 0; ti < textCount; ti++)
            {
                WordMeta wt = ctx->Active[textIdxs[ti]];
                int tOrig = wt.OrigIdx, tLen = wt.Len;
                int lim = textNeeds[ti] < nPlaces ? textNeeds[ti] : nPlaces;
                ulong* po = pAll + ti * 32, mo = mAll + ti * 32;
                for (int pi = 0; pi < lim; pi++)
                {
                    PackedPlace pl = places[pi];
                    if (pl.Lane < laneBase || pl.Lane >= laneEnd) continue;
                    int l = pl.Lane - laneBase;
                    int d = tLen + BitOperations.PopCount(po[l] & pl.Live) - BitOperations.PopCount(mo[l] & pl.Live);
                    Put(ctx->OutPtr, ctx->BaseOff, ctx->Active[pl.SortedIdx].OrigIdx, tOrig, d);
                }
            }
        }

        if (doUniforms && ctx->UseShortcuts != 0 && ctx->NUniforms > 0)
        {
            for (int ti = 0; ti < textCount; ti++)
                if (textIdxs[ti] < ctx->ShortEnd) ComputeUniformForText(ctx->OutPtr, ctx->BaseOff, ctx->Ids, ctx->Alpha, ctx->Active[textIdxs[ti]], ctx->Uniforms, ctx->NUniforms);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void PackedStep(ulong* row, ulong* top, ulong* p, ulong* m, int count)
    {
        for (int l = 0; l < count; l++)
        {
            ulong eq = row[l];
            ulong pv = p[l];
            ulong mv = m[l];
            ulong tp = top[l];
            ulong xv = eq | mv;
            ulong low = pv & ~tp;
            ulong stop = mv | tp;
            ulong xh = (((eq & low) + low) ^ low) | eq;
            ulong ph = (xh | pv) & ~stop;
            ulong mh = low & xh;
            ulong ps = ph << 1;
            ulong ms = mh << 1;
            p[l] = (xv & ms) | (~xv & ps);
            m[l] = xv & ~ps;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization | MethodImplOptions.NoInlining)]
    static void PackedK4_T2(ulong* tbl, int stride, ulong* topPtr, byte* t0, int n0, byte* t1, int n1, ulong* pOut, ulong* mOut)
    {
        ulong* top = stackalloc ulong[32]; ulong* p0 = stackalloc ulong[32], m0 = stackalloc ulong[32]; ulong* p1 = stackalloc ulong[32], m1 = stackalloc ulong[32];
        for (int l = 0; l < 32; l++) { top[l] = topPtr[l]; p0[l] = ~0UL; m0[l] = 0; p1[l] = ~0UL; m1[l] = 0; }
        int j = 0;
        for (; j < n0; j++) { PackedStep(tbl + t0[j] * stride, top, p0, m0, 32); PackedStep(tbl + t1[j] * stride, top, p1, m1, 32); }
        for (; j < n1; j++) PackedStep(tbl + t1[j] * stride, top, p1, m1, 32);
        for (int l = 0; l < 32; l++) pOut[l] = p0[l];
        for (int l = 0; l < 32; l++) mOut[l] = m0[l];
        for (int l = 0; l < 32; l++) pOut[32 + l] = p1[l];
        for (int l = 0; l < 32; l++) mOut[32 + l] = m1[l];
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization | MethodImplOptions.NoInlining)]
    static void PackedK3_T2(ulong* tbl, int stride, ulong* topPtr, byte* t0, int n0, byte* t1, int n1, ulong* pOut, ulong* mOut)
    {
        ulong* top = stackalloc ulong[24]; ulong* p0 = stackalloc ulong[24], m0 = stackalloc ulong[24]; ulong* p1 = stackalloc ulong[24], m1 = stackalloc ulong[24];
        for (int l = 0; l < 24; l++) { top[l] = topPtr[l]; p0[l] = ~0UL; m0[l] = 0; p1[l] = ~0UL; m1[l] = 0; }
        int j = 0;
        for (; j < n0; j++) { PackedStep(tbl + t0[j] * stride, top, p0, m0, 24); PackedStep(tbl + t1[j] * stride, top, p1, m1, 24); }
        for (; j < n1; j++) PackedStep(tbl + t1[j] * stride, top, p1, m1, 24);
        for (int l = 0; l < 24; l++) { pOut[l] = p0[l]; mOut[l] = m0[l]; pOut[32 + l] = p1[l]; mOut[32 + l] = m1[l]; }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization | MethodImplOptions.NoInlining)]
    static void PackedK2_T2(ulong* tbl, int stride, ulong* topPtr, byte* t0, int n0, byte* t1, int n1, ulong* pOut, ulong* mOut)
    {
        ulong* top = stackalloc ulong[16]; ulong* p0 = stackalloc ulong[16], m0 = stackalloc ulong[16]; ulong* p1 = stackalloc ulong[16], m1 = stackalloc ulong[16];
        for (int l = 0; l < 16; l++) { top[l] = topPtr[l]; p0[l] = ~0UL; m0[l] = 0; p1[l] = ~0UL; m1[l] = 0; }
        int j = 0;
        for (; j < n0; j++) { PackedStep(tbl + t0[j] * stride, top, p0, m0, 16); PackedStep(tbl + t1[j] * stride, top, p1, m1, 16); }
        for (; j < n1; j++) PackedStep(tbl + t1[j] * stride, top, p1, m1, 16);
        for (int l = 0; l < 16; l++) { pOut[l] = p0[l]; mOut[l] = m0[l]; pOut[32 + l] = p1[l]; mOut[32 + l] = m1[l]; }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization | MethodImplOptions.NoInlining)]
    static void PackedK1_T2(ulong* tbl, int stride, ulong* topPtr, byte* t0, int n0, byte* t1, int n1, ulong* pOut, ulong* mOut)
    {
        ulong* top = stackalloc ulong[8]; ulong* p0 = stackalloc ulong[8], m0 = stackalloc ulong[8]; ulong* p1 = stackalloc ulong[8], m1 = stackalloc ulong[8];
        for (int l = 0; l < 8; l++) { top[l] = topPtr[l]; p0[l] = ~0UL; m0[l] = 0; p1[l] = ~0UL; m1[l] = 0; }
        int j = 0;
        for (; j < n0; j++) { PackedStep(tbl + t0[j] * stride, top, p0, m0, 8); PackedStep(tbl + t1[j] * stride, top, p1, m1, 8); }
        for (; j < n1; j++) PackedStep(tbl + t1[j] * stride, top, p1, m1, 8);
        for (int l = 0; l < 8; l++) { pOut[l] = p0[l]; mOut[l] = m0[l]; pOut[32 + l] = p1[l]; mOut[32 + l] = m1[l]; }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization | MethodImplOptions.NoInlining)]
    static void PackedK2_T4(ulong* tbl, int stride, ulong* topPtr, byte* t0, int n0, byte* t1, int n1, byte* t2, int n2, byte* t3, int n3, ulong* pOut, ulong* mOut)
    {
        ulong* top = stackalloc ulong[16];
        ulong* p0 = stackalloc ulong[16], m0 = stackalloc ulong[16]; ulong* p1 = stackalloc ulong[16], m1 = stackalloc ulong[16];
        ulong* p2 = stackalloc ulong[16], m2 = stackalloc ulong[16]; ulong* p3 = stackalloc ulong[16], m3 = stackalloc ulong[16];
        for (int l = 0; l < 16; l++) { top[l] = topPtr[l]; p0[l] = ~0UL; m0[l] = 0; p1[l] = ~0UL; m1[l] = 0; p2[l] = ~0UL; m2[l] = 0; p3[l] = ~0UL; m3[l] = 0; }
        int j = 0;
        for (; j < n0; j++) { PackedStep(tbl + t0[j] * stride, top, p0, m0, 16); PackedStep(tbl + t1[j] * stride, top, p1, m1, 16); PackedStep(tbl + t2[j] * stride, top, p2, m2, 16); PackedStep(tbl + t3[j] * stride, top, p3, m3, 16); }
        for (; j < n1; j++) { PackedStep(tbl + t1[j] * stride, top, p1, m1, 16); PackedStep(tbl + t2[j] * stride, top, p2, m2, 16); PackedStep(tbl + t3[j] * stride, top, p3, m3, 16); }
        for (; j < n2; j++) { PackedStep(tbl + t2[j] * stride, top, p2, m2, 16); PackedStep(tbl + t3[j] * stride, top, p3, m3, 16); }
        for (; j < n3; j++) PackedStep(tbl + t3[j] * stride, top, p3, m3, 16);
        for (int l = 0; l < 16; l++) { pOut[l] = p0[l]; mOut[l] = m0[l]; pOut[32 + l] = p1[l]; mOut[32 + l] = m1[l]; pOut[64 + l] = p2[l]; mOut[64 + l] = m2[l]; pOut[96 + l] = p3[l]; mOut[96 + l] = m3[l]; }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization | MethodImplOptions.NoInlining)]
    static void PackedK1_T4(ulong* tbl, int stride, ulong* topPtr, byte* t0, int n0, byte* t1, int n1, byte* t2, int n2, byte* t3, int n3, ulong* pOut, ulong* mOut)
    {
        ulong* top = stackalloc ulong[8];
        ulong* p0 = stackalloc ulong[8], m0 = stackalloc ulong[8]; ulong* p1 = stackalloc ulong[8], m1 = stackalloc ulong[8];
        ulong* p2 = stackalloc ulong[8], m2 = stackalloc ulong[8]; ulong* p3 = stackalloc ulong[8], m3 = stackalloc ulong[8];
        for (int l = 0; l < 8; l++) { top[l] = topPtr[l]; p0[l] = ~0UL; m0[l] = 0; p1[l] = ~0UL; m1[l] = 0; p2[l] = ~0UL; m2[l] = 0; p3[l] = ~0UL; m3[l] = 0; }
        int j = 0;
        for (; j < n0; j++) { PackedStep(tbl + t0[j] * stride, top, p0, m0, 8); PackedStep(tbl + t1[j] * stride, top, p1, m1, 8); PackedStep(tbl + t2[j] * stride, top, p2, m2, 8); PackedStep(tbl + t3[j] * stride, top, p3, m3, 8); }
        for (; j < n1; j++) { PackedStep(tbl + t1[j] * stride, top, p1, m1, 8); PackedStep(tbl + t2[j] * stride, top, p2, m2, 8); PackedStep(tbl + t3[j] * stride, top, p3, m3, 8); }
        for (; j < n2; j++) { PackedStep(tbl + t2[j] * stride, top, p2, m2, 8); PackedStep(tbl + t3[j] * stride, top, p3, m3, 8); }
        for (; j < n3; j++) PackedStep(tbl + t3[j] * stride, top, p3, m3, 8);
        for (int l = 0; l < 8; l++) { pOut[l] = p0[l]; mOut[l] = m0[l]; pOut[32 + l] = p1[l]; mOut[32 + l] = m1[l]; pOut[64 + l] = p2[l]; mOut[64 + l] = m2[l]; pOut[96 + l] = p3[l]; mOut[96 + l] = m3[l]; }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization | MethodImplOptions.NoInlining)]
    static void PackedK4_T1(ulong* tbl, int stride, ulong* topPtr, byte* t0, int n0, ulong* pOut, ulong* mOut)
    {
        ulong* top = stackalloc ulong[32]; ulong* p0 = stackalloc ulong[32], m0 = stackalloc ulong[32];
        for (int l = 0; l < 32; l++) { top[l] = topPtr[l]; p0[l] = ~0UL; m0[l] = 0; }
        for (int j = 0; j < n0; j++) PackedStep(tbl + t0[j] * stride, top, p0, m0, 32);
        for (int l = 0; l < 32; l++) { pOut[l] = p0[l]; mOut[l] = m0[l]; }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization | MethodImplOptions.NoInlining)]
    static void PackedK3_T1(ulong* tbl, int stride, ulong* topPtr, byte* t0, int n0, ulong* pOut, ulong* mOut)
    {
        ulong* top = stackalloc ulong[24]; ulong* p0 = stackalloc ulong[24], m0 = stackalloc ulong[24];
        for (int l = 0; l < 24; l++) { top[l] = topPtr[l]; p0[l] = ~0UL; m0[l] = 0; }
        for (int j = 0; j < n0; j++) PackedStep(tbl + t0[j] * stride, top, p0, m0, 24);
        for (int l = 0; l < 24; l++) { pOut[l] = p0[l]; mOut[l] = m0[l]; }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization | MethodImplOptions.NoInlining)]
    static void PackedK2_T1(ulong* tbl, int stride, ulong* topPtr, byte* t0, int n0, ulong* pOut, ulong* mOut)
    {
        ulong* top = stackalloc ulong[16]; ulong* p0 = stackalloc ulong[16], m0 = stackalloc ulong[16];
        for (int l = 0; l < 16; l++) { top[l] = topPtr[l]; p0[l] = ~0UL; m0[l] = 0; }
        for (int j = 0; j < n0; j++) PackedStep(tbl + t0[j] * stride, top, p0, m0, 16);
        for (int l = 0; l < 16; l++) { pOut[l] = p0[l]; mOut[l] = m0[l]; }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization | MethodImplOptions.NoInlining)]
    static void PackedK1_T1(ulong* tbl, int stride, ulong* topPtr, byte* t0, int n0, ulong* pOut, ulong* mOut)
    {
        ulong* top = stackalloc ulong[8]; ulong* p0 = stackalloc ulong[8], m0 = stackalloc ulong[8];
        for (int l = 0; l < 8; l++) { top[l] = topPtr[l]; p0[l] = ~0UL; m0[l] = 0; }
        for (int j = 0; j < n0; j++) PackedStep(tbl + t0[j] * stride, top, p0, m0, 8);
        for (int l = 0; l < 8; l++) { pOut[l] = p0[l]; mOut[l] = m0[l]; }
    }
}

// Cache-line-padded zero-allocation spin-worker pool (eliminates false sharing!)
sealed unsafe class SpinWorkerPool : IDisposable
{
    readonly int _numWorkers;
    readonly Thread[] _threads;
    delegate*<void*, int, void> _fn;
    void* _arg;
    // Pad across cache lines to prevent false sharing between _generation and _remaining
    long _p0, _p1, _p2, _p3, _p4, _p5, _p6, _p7;
    volatile int _generation;
    volatile bool _stop;
    long _q0, _q1, _q2, _q3, _q4, _q5, _q6, _q7;
    int _remaining;

    public int TotalThreads => _numWorkers + 1;
    public SpinWorkerPool(int totalThreads)
    {
        _numWorkers = totalThreads - 1;
        _threads = new Thread[_numWorkers];
        for (int i = 0; i < _numWorkers; i++)
        {
            int wid = i + 1;
            _threads[i] = new Thread(() => WorkerLoop(wid)) { IsBackground = true };
            _threads[i].Start();
        }
    }

    void WorkerLoop(int id)
    {
        int seenGen = 0;
        while (true)
        {
            int spins = 0;
            while (_generation == seenGen)
            {
                if (_stop) return;
                if (++spins < 1024) Thread.SpinWait(4);
                else Thread.Yield();
            }
            seenGen = _generation;
            if (_stop) return;
            _fn(_arg, id);
            Interlocked.Decrement(ref _remaining);
        }
    }

    public void Run(delegate*<void*, int, void> fn, void* arg)
    {
        _fn = fn; _arg = arg;
        Volatile.Write(ref _remaining, _numWorkers);
        Interlocked.Increment(ref _generation);
        fn(arg, 0);
        int spins = 0;
        while (Volatile.Read(ref _remaining) > 0)
        {
            if (++spins < 1024) Thread.SpinWait(4);
            else Thread.Yield();
        }
    }

    public void Dispose()
    {
        _stop = true;
        Interlocked.Increment(ref _generation);
        foreach (var t in _threads) t.Join();
    }
}

static class Bench
{
    public readonly record struct Stats(double MeanMs, double StdDevMs, double MinMs, double MaxMs, int Runs, int[] Result);
    public static Stats Run(Func<int[]> func, int runMs)
    {
        if (runMs <= 0) return new Stats(0, 0, 0, 0, 0, Array.Empty<int>());
        double runTicks = runMs * (Stopwatch.Frequency / 1000.0);
        int runs = 0; double sum = 0, sumSq = 0; long min = long.MaxValue, max = 0; int[] last = Array.Empty<int>();
        while (sum < runTicks)
        {
            long t0 = Stopwatch.GetTimestamp(); last = func(); long elapsed = Stopwatch.GetTimestamp() - t0;
            runs++; sum += elapsed; sumSq += (double)elapsed * elapsed;
            if (elapsed < min) min = elapsed; if (elapsed > max) max = elapsed;
        }
        double mean = sum / runs, variance = Math.Max(0.0, sumSq / runs - mean * mean), ticksToMs = 1000.0 / Stopwatch.Frequency;
        return new Stats(mean * ticksToMs, Math.Sqrt(variance) * ticksToMs, min * ticksToMs, max * ticksToMs, runs, last);
    }
}
