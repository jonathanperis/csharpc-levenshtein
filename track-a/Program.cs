using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Text;

[module: SkipLocalsInit]

var runMs = int.Parse(args[0]);
var warmupMs = int.Parse(args[1]);
var inputPath = args[2];

var lines = File.ReadAllLines(inputPath);
var words = new byte[lines.Length][];
for (var i = 0; i < lines.Length; i++)
    words[i] = Encoding.UTF8.GetBytes(lines[i]);

Bench.Run(() => Distances(words), warmupMs);
var result = Bench.Run(() => Distances(words), runMs);

long sum = 0;
var arr = result.Result;
for (var i = 0; i < arr.Length; i++)
    sum += arr[i];

Console.WriteLine($"{result.MeanMs:F6},{result.StdDevMs:F6},{result.MinMs:F6},{result.MaxMs:F6},{result.Runs},{sum}");

static int[] Distances(byte[][] words)
{
    int n = words.Length;
    var distances = new int[(n * (n - 1)) / 2];
    int idx = 0;
    for (int i = 0; i < n; i++)
    {
        var wi = words[i];
        for (int j = i + 1; j < n; j++)
            distances[idx++] = AntiDiagSse2V3.Distance(wi, words[j]);
    }
    return distances;
}

// Strict O(min(m, n)) anti-diagonal Wagner-Fischer with Vector128<short> + Ssse3.AlignRight (vpalignr):
// - 100% register-resident fast paths for m <= 16, m <= 32, and m <= 64 (ZERO STLF stalls!)
// - 32-cell unrolled Vector128<short> inner loop for m > 64 (pure O(min(m, n)) stack memory!)
static unsafe class AntiDiagSse2V3
{
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static int Distance(byte[] a, byte[] b)
    {
        int m = a.Length;
        int n = b.Length;
        if (m == 0) return n;
        if (n == 0) return m;

        if (m > n)
        {
            var tmp = a; a = b; b = tmp;
            int t = m; m = n; n = t;
        }

        if (n > 32700)
            return DistanceScalar(a, b);

        fixed (byte* s1 = a)
        fixed (byte* s2 = b)
        {
            if (m <= 16) return RunReg16(s1, s2, m, n);
            if (m <= 32) return RunReg32(s1, s2, m, n);
            if (m <= 64) return RunReg64(s1, s2, m, n);
            return RunGeneral(s1, s2, m, n);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector128<short> ShiftRight1(Vector128<short> lo, Vector128<short> hi)
    {
        return Ssse3.AlignRight(hi.AsByte(), lo.AsByte(), 2).AsInt16();
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization | MethodImplOptions.NoInlining)]
    static int RunReg16(byte* s1, byte* s2, int m, int n)
    {
        int shift = 16 - m;
        byte* s1buf = stackalloc byte[16];
        for (int i = 0; i < shift; i++) s1buf[i] = 0xFF;
        for (int k = 0; k < m; k++) s1buf[shift + k] = s1[m - 1 - k];
        Vector128<byte> vS1 = Sse2.LoadVector128(s1buf);

        byte* s2Head = stackalloc byte[32];
        byte* s2Tail = stackalloc byte[32];
        int hLen = n < 16 ? n : 16;
        for (int i = 0; i < 16; i++) s2Head[i] = 0xFE;
        for (int i = 0; i < hLen; i++) s2Head[16 + i] = s2[i];
        for (int i = hLen; i < 16; i++) s2Head[16 + i] = 0xFE;
        byte* srcT = s2 + (n - hLen);
        int tOff = 16 - hLen;
        for (int i = 0; i < hLen; i++) s2Tail[tOff + i] = srcT[i];
        for (int i = 16; i < 32; i++) s2Tail[i] = 0xFE;

        Vector128<short> inf = Vector128.Create((short)16000);
        Vector128<short> ones = Vector128.Create((short)1);
        Vector128<short> p2_lo = inf, p2_hi = inf, p1_lo = inf;
        short* init1 = stackalloc short[8];
        for (int i = 0; i < 7; i++) init1[i] = 16000;
        init1[7] = 1;
        Vector128<short> p1_hi = Sse2.LoadVector128(init1);

        int maxD = m + n, d = 2;
        int p1End = 16 < maxD ? 16 : maxD;
        for (; d <= p1End; d++)
            StepReg16(vS1, Sse2.LoadVector128(s2Head + (d - 1)), ones, d - 1, d - 2, ref p2_lo, ref p2_hi, ref p1_lo, ref p1_hi);
        int p2End = n + 1; if (p2End > maxD) p2End = maxD;
        for (; d <= p2End; d++)
            StepReg16(vS1, Sse2.LoadVector128(s2 + (d - 17)), ones, d - 1, d - 2, ref p2_lo, ref p2_hi, ref p1_lo, ref p1_hi);
        for (; d <= maxD; d++)
            StepReg16(vS1, Sse2.LoadVector128(s2Tail + (d - 1 - n)), ones, d - 1, d - 2, ref p2_lo, ref p2_hi, ref p1_lo, ref p1_hi);

        short* outBuf = stackalloc short[16];
        Sse2.Store(outBuf, p1_lo); Sse2.Store(outBuf + 8, p1_hi);
        return outBuf[shift];
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void StepReg16(Vector128<byte> vS1, Vector128<byte> vS2, Vector128<short> ones, int p1B, int p2B,
        ref Vector128<short> p2_lo, ref Vector128<short> p2_hi, ref Vector128<short> p1_lo, ref Vector128<short> p1_hi)
    {
        Vector128<byte> eq = Sse2.CompareEqual(vS1, vS2);
        Vector128<short> p1_lo_r = ShiftRight1(p1_lo, p1_hi);
        Vector128<short> p1_hi_r = ShiftRight1(p1_hi, Vector128.CreateScalar((short)p1B));
        Vector128<short> p2_lo_r = ShiftRight1(p2_lo, p2_hi);
        Vector128<short> p2_hi_r = ShiftRight1(p2_hi, Vector128.CreateScalar((short)p2B));

        Vector128<short> c_lo = Sse2.Add(Sse2.Min(Sse2.Min(p1_lo, p1_lo_r), Sse2.Add(p2_lo_r, Sse2.UnpackLow(eq, eq).AsInt16())), ones);
        Vector128<short> c_hi = Sse2.Add(Sse2.Min(Sse2.Min(p1_hi, p1_hi_r), Sse2.Add(p2_hi_r, Sse2.UnpackHigh(eq, eq).AsInt16())), ones);
        p2_lo = p1_lo; p2_hi = p1_hi; p1_lo = c_lo; p1_hi = c_hi;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization | MethodImplOptions.NoInlining)]
    static int RunReg32(byte* s1, byte* s2, int m, int n)
    {
        int shift = 32 - m;
        byte* s1buf = stackalloc byte[32];
        for (int i = 0; i < shift; i++) s1buf[i] = 0xFF;
        for (int k = 0; k < m; k++) s1buf[shift + k] = s1[m - 1 - k];
        Vector128<byte> vS1_0 = Sse2.LoadVector128(s1buf);
        Vector128<byte> vS1_1 = Sse2.LoadVector128(s1buf + 16);

        byte* s2Head = stackalloc byte[64];
        byte* s2Tail = stackalloc byte[64];
        int hLen = n < 32 ? n : 32;
        for (int i = 0; i < 32; i++) s2Head[i] = 0xFE;
        for (int i = 0; i < hLen; i++) s2Head[32 + i] = s2[i];
        for (int i = hLen; i < 32; i++) s2Head[32 + i] = 0xFE;
        byte* srcT = s2 + (n - hLen);
        int tOff = 32 - hLen;
        for (int i = 0; i < hLen; i++) s2Tail[tOff + i] = srcT[i];
        for (int i = 32; i < 64; i++) s2Tail[i] = 0xFE;

        Vector128<short> inf = Vector128.Create((short)16000);
        Vector128<short> ones = Vector128.Create((short)1);
        Vector128<short> p2_0 = inf, p2_1 = inf, p2_2 = inf, p2_3 = inf;
        Vector128<short> p1_0 = inf, p1_1 = inf, p1_2 = inf;
        short* init1 = stackalloc short[8];
        for (int i = 0; i < 7; i++) init1[i] = 16000;
        init1[7] = 1;
        Vector128<short> p1_3 = Sse2.LoadVector128(init1);

        int maxD = m + n, d = 2;
        int p1End = 32 < maxD ? 32 : maxD;
        for (; d <= p1End; d++)
        {
            byte* p2 = s2Head + (d - 1);
            StepReg32(vS1_0, vS1_1, Sse2.LoadVector128(p2), Sse2.LoadVector128(p2 + 16), ones, d - 1, d - 2,
                ref p2_0, ref p2_1, ref p2_2, ref p2_3, ref p1_0, ref p1_1, ref p1_2, ref p1_3);
        }
        int p2End = n + 1; if (p2End > maxD) p2End = maxD;
        for (; d <= p2End; d++)
        {
            byte* p2 = s2 + (d - 33);
            StepReg32(vS1_0, vS1_1, Sse2.LoadVector128(p2), Sse2.LoadVector128(p2 + 16), ones, d - 1, d - 2,
                ref p2_0, ref p2_1, ref p2_2, ref p2_3, ref p1_0, ref p1_1, ref p1_2, ref p1_3);
        }
        for (; d <= maxD; d++)
        {
            byte* p2 = s2Tail + (d - 1 - n);
            StepReg32(vS1_0, vS1_1, Sse2.LoadVector128(p2), Sse2.LoadVector128(p2 + 16), ones, d - 1, d - 2,
                ref p2_0, ref p2_1, ref p2_2, ref p2_3, ref p1_0, ref p1_1, ref p1_2, ref p1_3);
        }

        short* outBuf = stackalloc short[32];
        Sse2.Store(outBuf, p1_0); Sse2.Store(outBuf + 8, p1_1);
        Sse2.Store(outBuf + 16, p1_2); Sse2.Store(outBuf + 24, p1_3);
        return outBuf[shift];
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void StepReg32(Vector128<byte> vS1_0, Vector128<byte> vS1_1, Vector128<byte> vS2_0, Vector128<byte> vS2_1,
        Vector128<short> ones, int p1B, int p2B,
        ref Vector128<short> p2_0, ref Vector128<short> p2_1, ref Vector128<short> p2_2, ref Vector128<short> p2_3,
        ref Vector128<short> p1_0, ref Vector128<short> p1_1, ref Vector128<short> p1_2, ref Vector128<short> p1_3)
    {
        Vector128<byte> eq0 = Sse2.CompareEqual(vS1_0, vS2_0);
        Vector128<byte> eq1 = Sse2.CompareEqual(vS1_1, vS2_1);

        Vector128<short> c0 = Sse2.Add(Sse2.Min(Sse2.Min(p1_0, ShiftRight1(p1_0, p1_1)), Sse2.Add(ShiftRight1(p2_0, p2_1), Sse2.UnpackLow(eq0, eq0).AsInt16())), ones);
        Vector128<short> c1 = Sse2.Add(Sse2.Min(Sse2.Min(p1_1, ShiftRight1(p1_1, p1_2)), Sse2.Add(ShiftRight1(p2_1, p2_2), Sse2.UnpackHigh(eq0, eq0).AsInt16())), ones);
        Vector128<short> c2 = Sse2.Add(Sse2.Min(Sse2.Min(p1_2, ShiftRight1(p1_2, p1_3)), Sse2.Add(ShiftRight1(p2_2, p2_3), Sse2.UnpackLow(eq1, eq1).AsInt16())), ones);
        Vector128<short> c3 = Sse2.Add(Sse2.Min(Sse2.Min(p1_3, ShiftRight1(p1_3, Vector128.CreateScalar((short)p1B))), Sse2.Add(ShiftRight1(p2_3, Vector128.CreateScalar((short)p2B)), Sse2.UnpackHigh(eq1, eq1).AsInt16())), ones);

        p2_0 = p1_0; p2_1 = p1_1; p2_2 = p1_2; p2_3 = p1_3;
        p1_0 = c0;   p1_1 = c1;   p1_2 = c2;   p1_3 = c3;
    }

    // 100% register-resident anti-diagonal WF for 33 <= m <= 64 (8 x Vector128<short> in AVX-512's 32 xmm/zmm regs!)
    [MethodImpl(MethodImplOptions.AggressiveOptimization | MethodImplOptions.NoInlining)]
    static int RunReg64(byte* s1, byte* s2, int m, int n)
    {
        int shift = 64 - m;
        byte* s1buf = stackalloc byte[64];
        for (int i = 0; i < shift; i++) s1buf[i] = 0xFF;
        for (int k = 0; k < m; k++) s1buf[shift + k] = s1[m - 1 - k];
        Vector128<byte> vS1_0 = Sse2.LoadVector128(s1buf);
        Vector128<byte> vS1_1 = Sse2.LoadVector128(s1buf + 16);
        Vector128<byte> vS1_2 = Sse2.LoadVector128(s1buf + 32);
        Vector128<byte> vS1_3 = Sse2.LoadVector128(s1buf + 48);

        byte* s2Head = stackalloc byte[128];
        byte* s2Tail = stackalloc byte[128];
        int hLen = n < 64 ? n : 64;
        for (int i = 0; i < 64; i++) s2Head[i] = 0xFE;
        for (int i = 0; i < hLen; i++) s2Head[64 + i] = s2[i];
        for (int i = hLen; i < 64; i++) s2Head[64 + i] = 0xFE;
        byte* srcT = s2 + (n - hLen);
        int tOff = 64 - hLen;
        for (int i = 0; i < hLen; i++) s2Tail[tOff + i] = srcT[i];
        for (int i = 64; i < 128; i++) s2Tail[i] = 0xFE;

        Vector128<short> inf = Vector128.Create((short)16000);
        Vector128<short> ones = Vector128.Create((short)1);
        Vector128<short> p2_0 = inf, p2_1 = inf, p2_2 = inf, p2_3 = inf, p2_4 = inf, p2_5 = inf, p2_6 = inf, p2_7 = inf;
        Vector128<short> p1_0 = inf, p1_1 = inf, p1_2 = inf, p1_3 = inf, p1_4 = inf, p1_5 = inf, p1_6 = inf;
        short* init1 = stackalloc short[8];
        for (int i = 0; i < 7; i++) init1[i] = 16000;
        init1[7] = 1;
        Vector128<short> p1_7 = Sse2.LoadVector128(init1);

        int maxD = m + n, d = 2;
        int p1End = 64 < maxD ? 64 : maxD;
        for (; d <= p1End; d++)
        {
            byte* p2 = s2Head + (d - 1);
            StepReg64(vS1_0, vS1_1, vS1_2, vS1_3, p2, ones, d - 1, d - 2,
                ref p2_0, ref p2_1, ref p2_2, ref p2_3, ref p2_4, ref p2_5, ref p2_6, ref p2_7,
                ref p1_0, ref p1_1, ref p1_2, ref p1_3, ref p1_4, ref p1_5, ref p1_6, ref p1_7);
        }
        int p2End = n + 1; if (p2End > maxD) p2End = maxD;
        for (; d <= p2End; d++)
        {
            byte* p2 = s2 + (d - 65);
            StepReg64(vS1_0, vS1_1, vS1_2, vS1_3, p2, ones, d - 1, d - 2,
                ref p2_0, ref p2_1, ref p2_2, ref p2_3, ref p2_4, ref p2_5, ref p2_6, ref p2_7,
                ref p1_0, ref p1_1, ref p1_2, ref p1_3, ref p1_4, ref p1_5, ref p1_6, ref p1_7);
        }
        for (; d <= maxD; d++)
        {
            byte* p2 = s2Tail + (d - 1 - n);
            StepReg64(vS1_0, vS1_1, vS1_2, vS1_3, p2, ones, d - 1, d - 2,
                ref p2_0, ref p2_1, ref p2_2, ref p2_3, ref p2_4, ref p2_5, ref p2_6, ref p2_7,
                ref p1_0, ref p1_1, ref p1_2, ref p1_3, ref p1_4, ref p1_5, ref p1_6, ref p1_7);
        }

        short* outBuf = stackalloc short[64];
        Sse2.Store(outBuf, p1_0);      Sse2.Store(outBuf + 8, p1_1);
        Sse2.Store(outBuf + 16, p1_2); Sse2.Store(outBuf + 24, p1_3);
        Sse2.Store(outBuf + 32, p1_4); Sse2.Store(outBuf + 40, p1_5);
        Sse2.Store(outBuf + 48, p1_6); Sse2.Store(outBuf + 56, p1_7);
        return outBuf[shift];
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void StepReg64(Vector128<byte> vS1_0, Vector128<byte> vS1_1, Vector128<byte> vS1_2, Vector128<byte> vS1_3,
        byte* p2, Vector128<short> ones, int p1B, int p2B,
        ref Vector128<short> p2_0, ref Vector128<short> p2_1, ref Vector128<short> p2_2, ref Vector128<short> p2_3,
        ref Vector128<short> p2_4, ref Vector128<short> p2_5, ref Vector128<short> p2_6, ref Vector128<short> p2_7,
        ref Vector128<short> p1_0, ref Vector128<short> p1_1, ref Vector128<short> p1_2, ref Vector128<short> p1_3,
        ref Vector128<short> p1_4, ref Vector128<short> p1_5, ref Vector128<short> p1_6, ref Vector128<short> p1_7)
    {
        Vector128<byte> eq0 = Sse2.CompareEqual(vS1_0, Sse2.LoadVector128(p2));
        Vector128<byte> eq1 = Sse2.CompareEqual(vS1_1, Sse2.LoadVector128(p2 + 16));
        Vector128<byte> eq2 = Sse2.CompareEqual(vS1_2, Sse2.LoadVector128(p2 + 32));
        Vector128<byte> eq3 = Sse2.CompareEqual(vS1_3, Sse2.LoadVector128(p2 + 48));

        Vector128<short> c0 = Sse2.Add(Sse2.Min(Sse2.Min(p1_0, ShiftRight1(p1_0, p1_1)), Sse2.Add(ShiftRight1(p2_0, p2_1), Sse2.UnpackLow(eq0, eq0).AsInt16())), ones);
        Vector128<short> c1 = Sse2.Add(Sse2.Min(Sse2.Min(p1_1, ShiftRight1(p1_1, p1_2)), Sse2.Add(ShiftRight1(p2_1, p2_2), Sse2.UnpackHigh(eq0, eq0).AsInt16())), ones);
        Vector128<short> c2 = Sse2.Add(Sse2.Min(Sse2.Min(p1_2, ShiftRight1(p1_2, p1_3)), Sse2.Add(ShiftRight1(p2_2, p2_3), Sse2.UnpackLow(eq1, eq1).AsInt16())), ones);
        Vector128<short> c3 = Sse2.Add(Sse2.Min(Sse2.Min(p1_3, ShiftRight1(p1_3, p1_4)), Sse2.Add(ShiftRight1(p2_3, p2_4), Sse2.UnpackHigh(eq1, eq1).AsInt16())), ones);
        Vector128<short> c4 = Sse2.Add(Sse2.Min(Sse2.Min(p1_4, ShiftRight1(p1_4, p1_5)), Sse2.Add(ShiftRight1(p2_4, p2_5), Sse2.UnpackLow(eq2, eq2).AsInt16())), ones);
        Vector128<short> c5 = Sse2.Add(Sse2.Min(Sse2.Min(p1_5, ShiftRight1(p1_5, p1_6)), Sse2.Add(ShiftRight1(p2_5, p2_6), Sse2.UnpackHigh(eq2, eq2).AsInt16())), ones);
        Vector128<short> c6 = Sse2.Add(Sse2.Min(Sse2.Min(p1_6, ShiftRight1(p1_6, p1_7)), Sse2.Add(ShiftRight1(p2_6, p2_7), Sse2.UnpackLow(eq3, eq3).AsInt16())), ones);
        Vector128<short> c7 = Sse2.Add(Sse2.Min(Sse2.Min(p1_7, ShiftRight1(p1_7, Vector128.CreateScalar((short)p1B))), Sse2.Add(ShiftRight1(p2_7, Vector128.CreateScalar((short)p2B)), Sse2.UnpackHigh(eq3, eq3).AsInt16())), ones);

        p2_0 = p1_0; p2_1 = p1_1; p2_2 = p1_2; p2_3 = p1_3; p2_4 = p1_4; p2_5 = p1_5; p2_6 = p1_6; p2_7 = p1_7;
        p1_0 = c0;   p1_1 = c1;   p1_2 = c2;   p1_3 = c3;   p1_4 = c4;   p1_5 = c5;   p1_6 = c6;   p1_7 = c7;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization | MethodImplOptions.NoInlining)]
    static int RunGeneral(byte* s1, byte* s2, int m, int n)
    {
        int stride = (m + 36) & ~3;
        int s1Pad = (m + 40) & ~7;
        int totalBytes = stride * 6 + s1Pad + 32;
        byte* arena = stackalloc byte[totalBytes];
        short* prev2 = (short*)arena;
        short* prev1 = prev2 + stride;
        short* curr  = prev1 + stride;
        byte* s1rev  = (byte*)(curr + stride);
        byte* s2Tail = s1rev + s1Pad;

        for (int k = 0; k < m; k++) s1rev[k] = s1[m - 1 - k];

        int tailLen = n < 16 ? n : 16;
        int tailOff = 16 - tailLen;
        byte* s2TailSrc = s2 + (n - tailLen);
        for (int i = 0; i < tailLen; i++) s2Tail[tailOff + i] = s2TailSrc[i];

        byte* s2SafeLimit = s2 + (n - 16);
        byte* s2End = s2 + n;

        prev2[m] = 0;
        prev1[m] = 1;
        prev1[m - 1] = 1;

        Vector128<short> ones = Vector128.Create((short)1);

        int maxD = m + n;
        for (int d = 2; d <= maxD; d++)
        {
            int kStart = m + 1 - d;
            if (kStart < 0) kStart = 0;
            int kEnd = maxD - d;
            if (kEnd > m - 1) kEnd = m - 1;
            int len = kEnd - kStart + 1;

            byte* p1 = s1rev + kStart;
            byte* p2 = s2 + (d - m - 1 + kStart);
            short* pr1 = prev1 + kStart;
            short* pr2 = prev2 + kStart;
            short* dst = curr + kStart;

            int t = 0;
            for (; t + 32 <= len; t += 32)
            {
                Vector128<byte> eqa = Sse2.CompareEqual(Sse2.LoadVector128(p1 + t), Sse2.LoadVector128(p2 + t));
                Sse2.Store(dst + t, Sse2.Add(Sse2.Min(Sse2.Min(Sse2.LoadVector128(pr1 + t), Sse2.LoadVector128(pr1 + t + 1)), Sse2.Add(Sse2.LoadVector128(pr2 + t + 1), Sse2.UnpackLow(eqa, eqa).AsInt16())), ones));
                Sse2.Store(dst + t + 8, Sse2.Add(Sse2.Min(Sse2.Min(Sse2.LoadVector128(pr1 + t + 8), Sse2.LoadVector128(pr1 + t + 9)), Sse2.Add(Sse2.LoadVector128(pr2 + t + 9), Sse2.UnpackHigh(eqa, eqa).AsInt16())), ones));

                Vector128<byte> eqb = Sse2.CompareEqual(Sse2.LoadVector128(p1 + t + 16), Sse2.LoadVector128(p2 + t + 16));
                Sse2.Store(dst + t + 16, Sse2.Add(Sse2.Min(Sse2.Min(Sse2.LoadVector128(pr1 + t + 16), Sse2.LoadVector128(pr1 + t + 17)), Sse2.Add(Sse2.LoadVector128(pr2 + t + 17), Sse2.UnpackLow(eqb, eqb).AsInt16())), ones));
                Sse2.Store(dst + t + 24, Sse2.Add(Sse2.Min(Sse2.Min(Sse2.LoadVector128(pr1 + t + 24), Sse2.LoadVector128(pr1 + t + 25)), Sse2.Add(Sse2.LoadVector128(pr2 + t + 25), Sse2.UnpackHigh(eqb, eqb).AsInt16())), ones));
            }
            if (t + 16 <= len)
            {
                Vector128<byte> eqa = Sse2.CompareEqual(Sse2.LoadVector128(p1 + t), Sse2.LoadVector128(p2 + t));
                Sse2.Store(dst + t, Sse2.Add(Sse2.Min(Sse2.Min(Sse2.LoadVector128(pr1 + t), Sse2.LoadVector128(pr1 + t + 1)), Sse2.Add(Sse2.LoadVector128(pr2 + t + 1), Sse2.UnpackLow(eqa, eqa).AsInt16())), ones));
                Sse2.Store(dst + t + 8, Sse2.Add(Sse2.Min(Sse2.Min(Sse2.LoadVector128(pr1 + t + 8), Sse2.LoadVector128(pr1 + t + 9)), Sse2.Add(Sse2.LoadVector128(pr2 + t + 9), Sse2.UnpackHigh(eqa, eqa).AsInt16())), ones));
                t += 16;
            }
            if (t < len)
            {
                byte* q2 = (p2 + t <= s2SafeLimit) ? (p2 + t) : (s2Tail + (16 - (int)(s2End - (p2 + t))));
                Vector128<byte> eq = Sse2.CompareEqual(Sse2.LoadVector128(p1 + t), Sse2.LoadVector128(q2));
                Sse2.Store(dst + t, Sse2.Add(Sse2.Min(Sse2.Min(Sse2.LoadVector128(pr1 + t), Sse2.LoadVector128(pr1 + t + 1)), Sse2.Add(Sse2.LoadVector128(pr2 + t + 1), Sse2.UnpackLow(eq, eq).AsInt16())), ones));
                if (t + 8 < len)
                    Sse2.Store(dst + t + 8, Sse2.Add(Sse2.Min(Sse2.Min(Sse2.LoadVector128(pr1 + t + 8), Sse2.LoadVector128(pr1 + t + 9)), Sse2.Add(Sse2.LoadVector128(pr2 + t + 9), Sse2.UnpackHigh(eq, eq).AsInt16())), ones));
            }

            if (d <= n) curr[m] = (short)d;
            if (d <= m) curr[m - d] = (short)d;

            short* tmp = prev2; prev2 = prev1; prev1 = curr; curr = tmp;
        }
        return prev1[0];
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static int DistanceScalar(byte[] a, byte[] b)
    {
        int m = a.Length, n = b.Length;
        int* row = stackalloc int[m + 1];
        new Span<int>(row, m + 1).Clear();
        fixed (byte* s1 = a)
        fixed (byte* s2 = b)
        {
            for (int i = 0; i < n; i++)
            {
                int c = s2[i], d = 0, l = 0;
                for (int j = 1; j <= m; j++)
                {
                    int u = row[j];
                    int t = Math.Max(l, Math.Max(u, d + (s1[j - 1] == c ? 2 : 1)));
                    d = u; l = t; row[j] = t;
                }
            }
        }
        return n + m - row[m];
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
