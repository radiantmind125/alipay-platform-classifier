#nullable enable

using System;
using System.Collections.Generic;
using OpenCvSharp;

namespace Ssp
{
    public enum AmountSizeVerdict
    {
        CannotDetermine = 0,   // 判不了, 走正常流程
        Ok = 1,
        Suspicious = 2,        // 金额字号比同尺寸真图小
    }

    public sealed class AmountSizeResult
    {
        public AmountSizeVerdict Verdict;
        public bool Found;               // 找到了 logo / 名字 / 金额 / 交易成功 / 第一行 这一摞
        public int NormalZero;           // 表里这个尺寸真图金额里 0 的高(像素); 0 表示不在表里
        public int NormalLogo;           // 表里标准 logo 大小
        public int NormalStack;          // 表里 名字底到交易成功底
        public int Logo;                 // 本页 logo 大小 = max(高, 宽)
        public int Stack;                // 本页 名字底到交易成功底
        public int ZeroCount;            // 金额里认出来的 0 的个数
        public int ZeroHeight;           // 金额里 0 的高(下中位数), 没有 0 时为 0
        public string Reason = "";
    }

    /// <summary>
    /// 白图(支付宝 账单详情)金额字号检查(2026-12-18, 经理 1221 / 1222: 假图的金额字小一些, 字号还会变)。
    ///
    /// 12-18 的 3 张假图(1272x2800, JPEG 质量 80, 转到银行卡): 名字、交易成功、下面每一行都是真图原样, 只有金额是用
    /// 支付宝自己的数字字体重打的, 字号小了, 每张还不一样(金额里 0 的高 72 / 74 / 69 像素, 同尺寸真图 78)。
    ///
    /// 为什么能判: 安卓上支付宝金额字号按 dp 定, 同一个分辨率、同一个显示大小, 金额里 0 的高是定值, 换系统字号(名字、
    /// 交易成功变大变小)金额不变; 改"显示大小"整页一起缩放, logo 也跟着缩放。苹果更大 / 更小字体时金额和名字一起变,
    /// logo 不变。所以只在 logo 是这个分辨率的标准大小时判, 再要求金额同时比
    ///   (1) 这个尺寸真图的 0 高 Z 矮 &gt;= 2 像素、并且 &gt;= 4%;
    ///   (2) 按本页 名字底到交易成功底 D 折算, 也比真图矮 &gt;= 4%(苹果改小字体时名字、交易成功也小, D 也小, 不判)。
    /// 只量金额里的 0: 0 上下都是圆的, 比 1 / 4 / 7 高 2 像素左右。
    ///
    /// 做法(和 training/amount_size_check.py 一步一步对应, 改一边要同步改另一边):
    ///  1. 整屏竖截图: W &gt;= 300, H &gt;= 1.6W。分辨率不在表里不判。
    ///  2. 行带(和 WhiteDotCheck 一样): 墨 = min(B,G,R) &lt; 200, 只看 0.04W~0.96W、上面 0.6H, 每行 &gt;= 2 个墨点算有字,
    ///     缝 &lt;= max(2, W/250) 的合并。
    ///  3. 找金额(和 WhiteDotCheck 第 3 步一样): logo / 名字 / 金额 / 交易成功 / 第一行。
    ///  4. 名字、交易成功 是 #333 深灰字(和 WhiteDotCheck 第 4 步一样)。
    ///  5. logo 大小 L = max(logo 行带高, 宽), 要在表里标准大小的 98%~102%, 不然不判。
    ///  6. 金额裁块(四周扩 max(3, 行高/4))转灰度; 底色 = 一圈边的下中位数, 墨 = 2% 分位, C = 底色 - 墨 &lt; 60 不判;
    ///     v = clamp(底色 - 灰度, 0, C); v * 2 &gt;= C 做 8 连通块(面积 &gt;= 2); 数字 = 高 * 4 &gt;= 3 * 最高块 且 宽 * 2 &lt; 3 * 高。
    ///  7. 0: 数字块外接框里, 不是这个块的像素做 4 连通块, 不碰框边的是洞; 正好一个洞, 洞高 * 2 &gt;= 块高,
    ///     |洞上沿 * 2 + 洞高 - 块高| * 100 &lt;= 16 * 块高, 块宽在块高的 50%~80%。h0 = 0 的高的下中位数; 没有 0 不判。
    ///  8. 可疑 = h0 + 2 &lt;= Z 且 h0 * 100 &lt;= 96 * Z 且 h0 * Dm * 100 &lt;= 96 * Z * D。
    ///
    /// ★ 传上传的原图(不要先缩小): 尺寸表按原图分辨率查, 缩过的图不在表里, 返回 0。
    /// 只读入参, 无静态可变状态, 可多线程调用。从文件读图请用 ImreadModes.Color。
    /// </summary>
    public static class AmountSizeCheck
    {
        /// <summary>0 比真图矮这么多像素以上才算小。</summary>
        public const int SmallPixels = 2;
        /// <summary>并且 h0 * 100 &lt;= 这个值 * Z。</summary>
        public const int SmallPercent = 96;
        /// <summary>按 名字底到交易成功底 折算也要矮: h0 * Dm * 100 &lt;= 这个值 * Z * D。</summary>
        public const int RelativePercent = 96;
        /// <summary>logo 要在标准大小的 (100 - 这个值)% ~ (100 + 这个值)%。</summary>
        public const int LogoTolerancePercent = 2;

        const int Ink = 200;
        const int Dark = 160;
        const int Neutral = 40;
        const int TextDark = 110;
        const int StatusInkMax = 80;
        const int MinContrast = 60;

        // (宽, 高) -> (真图金额里 0 的高, 标准 logo 大小, 名字底到交易成功底)。
        // 暂定(只为了把代码跑通), 服务器普查后整张表重算。
        static readonly Dictionary<(int W, int H), (int Z, int L, int D)> Table = new Dictionary<(int, int), (int, int, int)>
        {
            { (1272, 2800), (78, 136, 237) },
        };

        readonly struct Comp
        {
            public readonly int X, Y, W, H, Label;
            public Comp(int x, int y, int w, int h, int l) { X = x; Y = y; W = w; H = h; Label = l; }
        }

        /// <param name="image">8 位图, 1 / 3 / 4 通道(灰度 / BGR / BGRA)。别的位深 / 通道数返回 CannotDetermine。
        /// 传进来的 Mat 不会被修改, 也不会被释放。</param>
        public static AmountSizeResult Check(Mat image)
        {
            if (image == null) throw new ArgumentNullException(nameof(image));
            var res = new AmountSizeResult { Verdict = AmountSizeVerdict.CannotDetermine };
            if (image.Empty()) { res.Reason = "图为空"; return res; }
            if (image.Depth() != MatType.CV_8U) { res.Reason = "不是 8 位图, 不判"; return res; }
            int cn = image.Channels();
            if (cn == 3)
            {
                if (image.IsContinuous()) return Run(image, res);
                using var c = image.Clone();
                return Run(c, res);
            }
            if (cn != 1 && cn != 4) { res.Reason = $"不支持 {cn} 通道, 不判"; return res; }
            using var bgr = new Mat();
            Cv2.CvtColor(image, bgr, cn == 4 ? ColorConversionCodes.BGRA2BGR : ColorConversionCodes.GRAY2BGR);
            return Run(bgr, res);
        }

        static List<(int A, int B)> Runs(bool[] on)
        {
            var o = new List<(int, int)>();
            int x = 0, n = on.Length;
            while (x < n)
            {
                if (on[x])
                {
                    int x0 = x;
                    while (x < n && on[x]) x++;
                    o.Add((x0, x));
                }
                else x++;
            }
            return o;
        }

        /// <summary>直方图里第 k 小(k 从 0 起)的值</summary>
        static int Kth(long[] hist, long k)
        {
            long acc = 0;
            for (int v = 0; v < 256; v++) { acc += hist[v]; if (acc >= k + 1) return v; }
            return 255;
        }

        static int LowMedian(List<int> xs)
        {
            var s = new List<int>(xs);
            s.Sort();
            return s[(s.Count - 1) / 2];
        }

        /// <summary>块外接框里, 不是这个块的像素做 4 连通块, 不碰框边的是洞; 正好一个洞时给出 (洞上沿, 洞高)</summary>
        static bool OneHole(int[] lab, int stride, Comp c, out int holeTop, out int holeH)
        {
            holeTop = 0; holeH = 0;
            var bb = new byte[c.W * c.H];
            for (int y = 0; y < c.H; y++)
                for (int x = 0; x < c.W; x++)
                    bb[y * c.W + x] = (byte)(lab[(long)(c.Y + y) * stride + c.X + x] == c.Label ? 0 : 1);
            using var m = new Mat(c.H, c.W, MatType.CV_8UC1);
            System.Runtime.InteropServices.Marshal.Copy(bb, 0, m.Data, bb.Length);
            using var l2 = new Mat();
            using var s2 = new Mat();
            using var c2 = new Mat();
            int n = Cv2.ConnectedComponentsWithStats(m, l2, s2, c2, PixelConnectivity.Connectivity4, MatType.CV_32S);
            int cnt = 0;
            for (int i = 1; i < n; i++)
            {
                int x = s2.At<int>(i, (int)ConnectedComponentsTypes.Left), y = s2.At<int>(i, (int)ConnectedComponentsTypes.Top);
                int w = s2.At<int>(i, (int)ConnectedComponentsTypes.Width), h = s2.At<int>(i, (int)ConnectedComponentsTypes.Height);
                if (x == 0 || y == 0 || x + w == c.W || y + h == c.H) continue;
                cnt++;
                holeTop = y; holeH = h;
            }
            return cnt == 1;
        }

        static AmountSizeResult Run(Mat bgr, AmountSizeResult res)
        {
            int W = bgr.Width, H = bgr.Height;
            if (W < 300 || H * 10 < 16 * W) { res.Reason = "不是整屏竖截图"; return res; }
            if (!Table.TryGetValue((W, H), out var ent)) { res.Reason = $"{W}x{H} 不在真图尺寸表里, 不判"; return res; }
            int Z = ent.Z, Lm = ent.L, Dm = ent.D;
            res.NormalZero = Z; res.NormalLogo = Lm; res.NormalStack = Dm;
            int yz = H * 60 / 100;
            int xa = W * 4 / 100, xz = W * 96 / 100;
            var px = new byte[(long)W * yz * 3];
            System.Runtime.InteropServices.Marshal.Copy(bgr.Data, px, 0, px.Length);   // 连续的 BGR, 只要上面 0.6H
            var mn = new byte[(long)W * yz];
            var mx = new byte[(long)W * yz];
            for (long i = 0, o = 0; i < mn.Length; i++, o += 3)
            {
                byte b = px[o], g = px[o + 1], r = px[o + 2];
                mn[i] = Math.Min(b, Math.Min(g, r));
                mx[i] = Math.Max(b, Math.Max(g, r));
            }
            bool InkAt(int y, int x) => mn[(long)y * W + x] < Ink;

            // 2. 行带
            var rowOn = new bool[yz];
            for (int y = 0; y < yz; y++)
            {
                int cnt = 0;
                for (int x = xa; x < xz; x++) if (InkAt(y, x)) cnt++;
                rowOn[y] = cnt >= 2;
            }
            var raw = Runs(rowOn);
            int gapMax = Math.Max(2, W / 250);
            var bands = new List<(int A, int B)>();
            foreach (var (a, b) in raw)
            {
                if (bands.Count > 0 && a - bands[bands.Count - 1].B <= gapMax)
                    bands[bands.Count - 1] = (bands[bands.Count - 1].A, b);
                else bands.Add((a, b));
            }
            var B = new List<(int A, int B, int X0, int X1)>();
            foreach (var (a, b) in bands)
            {
                int c0 = -1, c1 = -1;
                for (int x = xa; x < xz; x++)
                {
                    bool any = false;
                    for (int y = a; y < b; y++) if (InkAt(y, x)) { any = true; break; }
                    if (any) { if (c0 < 0) c0 = x; c1 = x; }
                }
                B.Add((a, b, c0, c1 + 1));
            }

            bool Centered((int A, int B, int X0, int X1) t) =>
                t.X0 * 100 > 12 * W && Math.Abs(t.X0 + t.X1 - W) * 100 <= 6 * W;

            // 3. 找金额
            int amt = -1;
            for (int i = 0; i < B.Count; i++)
            {
                var t = B[i];
                int h = t.B - t.A;
                if (!Centered(t) || !(30 * W <= h * 1000 && h * 1000 <= 95 * W) || (t.X1 - t.X0) * 2 < 3 * h) continue;
                int dark = 0, neu = 0;
                for (int y = t.A; y < t.B; y++)
                    for (int x = t.X0; x < t.X1; x++)
                    {
                        long k = (long)y * W + x;
                        if (mn[k] < Dark)
                        {
                            dark++;
                            if (mx[k] - mn[k] < Neutral) neu++;
                        }
                    }
                if (dark == 0 || neu * 5 < dark * 4) continue;
                if (i < 2 || i + 2 >= B.Count) continue;
                var lg0 = B[i - 2]; var nm0 = B[i - 1]; var st0 = B[i + 1]; var row0 = B[i + 2];
                if (!(Centered(nm0) && Centered(st0)) || (st0.X1 - st0.X0) * 2 > W || row0.X0 * 100 > 12 * W) continue;
                if (Math.Abs(lg0.X0 + lg0.X1 - W) * 100 > 4 * W) continue;
                if (h < st0.B - st0.A) continue;
                amt = i;
                break;
            }
            if (amt < 0)
            {
                res.Reason = "没找到 logo / 名字 / 金额 / 交易成功 / 第一行 这样的一摞(不是账单详情这种页面)";
                return res;
            }
            var LG = B[amt - 2]; var N = B[amt - 1]; var A = B[amt]; var S = B[amt + 1];
            res.Found = true;

            // 4. 名字 / 交易成功 是 #333 深灰字
            int DarkText((int A, int B, int X0, int X1) t)
            {
                int c = 0;
                for (int y = t.A; y < t.B; y++)
                    for (int x = t.X0; x < t.X1; x++)
                    {
                        long k = (long)y * W + x;
                        if (mn[k] < TextDark && mx[k] - mn[k] < Neutral) c++;
                    }
                return c;
            }
            int statusInk;
            {
                var hist = new long[256];
                long n = 0;
                for (int y = S.A; y < S.B; y++)
                    for (int x = S.X0; x < S.X1; x++) { hist[mn[(long)y * W + x]]++; n++; }
                statusInk = Kth(hist, n * 2 / 100);
            }
            int nameH = N.B - N.A, statusH = S.B - S.A;
            if (DarkText(N) * 16 < nameH * nameH || DarkText(S) * 16 < statusH * statusH || statusInk > StatusInkMax)
            {
                res.Reason = "名字或交易成功不是 #333 深灰字(不像支付宝账单详情), 不判"; return res;
            }

            // 5. logo 大小
            int L = Math.Max(LG.B - LG.A, LG.X1 - LG.X0);
            int D = S.B - N.B;
            res.Logo = L; res.Stack = D;
            if (L * 100 < (100 - LogoTolerancePercent) * Lm || L * 100 > (100 + LogoTolerancePercent) * Lm)
            {
                res.Reason = $"logo {L} 像素不是这个尺寸的标准大小 {Lm}(改了显示大小, 或 logo 不是圆形银行 logo), 不判"; return res;
            }

            // 6. 金额裁块
            int pad = Math.Max(3, (A.B - A.A) / 4);
            int ya = Math.Max(0, A.A - pad), yb = Math.Min(H, A.B + pad);
            int cxa = Math.Max(0, A.X0 - pad), cxb = Math.Min(W, A.X1 + pad);
            int cw = cxb - cxa, ch = yb - ya;
            var g8 = new byte[(long)cw * ch];
            using (var roi = new Mat(bgr, new Rect(cxa, ya, cw, ch)))
            using (var gray = new Mat())
            {
                Cv2.CvtColor(roi, gray, ColorConversionCodes.BGR2GRAY);     // 新分配的 Mat, 连续
                System.Runtime.InteropServices.Marshal.Copy(gray.Data, g8, 0, g8.Length);
            }
            int bg, lowInk;
            {
                var hb = new long[256];
                long nb = 0;
                for (int x = 0; x < cw; x++) { hb[g8[x]]++; hb[g8[(long)(ch - 1) * cw + x]]++; nb += 2; }
                for (int y = 0; y < ch; y++) { hb[g8[(long)y * cw]]++; hb[g8[(long)y * cw + cw - 1]]++; nb += 2; }
                bg = Kth(hb, (nb - 1) / 2);
                var ha = new long[256];
                foreach (var v in g8) ha[v]++;
                lowInk = Kth(ha, (long)g8.Length * 2 / 100);
            }
            int C = bg - lowInk;
            if (C < MinContrast) { res.Reason = "金额和底色差太小, 不判"; return res; }

            var hbin = new byte[g8.Length];
            for (long i = 0; i < g8.Length; i++)
            {
                int d = bg - g8[i];
                int vv = d < 0 ? 0 : (d > C ? C : d);
                hbin[i] = (byte)(vv * 2 >= C ? 1 : 0);
            }
            var cs = new List<Comp>();
            int[] labA;
            using (var half = new Mat(ch, cw, MatType.CV_8UC1))
            using (var lab = new Mat())
            using (var stats = new Mat())
            using (var cent = new Mat())
            {
                System.Runtime.InteropServices.Marshal.Copy(hbin, 0, half.Data, hbin.Length);
                int n = Cv2.ConnectedComponentsWithStats(half, lab, stats, cent, PixelConnectivity.Connectivity8, MatType.CV_32S);
                for (int i = 1; i < n; i++)
                {
                    if (stats.At<int>(i, (int)ConnectedComponentsTypes.Area) < 2) continue;
                    cs.Add(new Comp(stats.At<int>(i, (int)ConnectedComponentsTypes.Left), stats.At<int>(i, (int)ConnectedComponentsTypes.Top),
                                    stats.At<int>(i, (int)ConnectedComponentsTypes.Width), stats.At<int>(i, (int)ConnectedComponentsTypes.Height), i));
                }
                labA = new int[(long)cw * ch];
                System.Runtime.InteropServices.Marshal.Copy(lab.Data, labA, 0, labA.Length);
            }
            if (cs.Count == 0) { res.Reason = "金额行里没有字块"; return res; }
            int hmax = 0;
            foreach (var c in cs) hmax = Math.Max(hmax, c.H);
            var digits = new List<Comp>();
            foreach (var c in cs) if (c.H * 4 >= 3 * hmax && c.W * 2 < 3 * c.H) digits.Add(c);
            if (digits.Count < 2) { res.Reason = "数字不够两个"; return res; }

            // 7. 0
            var zs = new List<int>();
            foreach (var c in digits)
            {
                if (!(50 * c.H <= c.W * 100 && c.W * 100 <= 80 * c.H)) continue;
                if (!OneHole(labA, cw, c, out int hy, out int hh)) continue;
                if (hh * 2 >= c.H && Math.Abs(2 * hy + hh - c.H) * 100 <= 16 * c.H) zs.Add(c.H);
            }
            res.ZeroCount = zs.Count;
            if (zs.Count == 0) { res.Reason = "金额里没有 0, 不判"; return res; }
            int h0 = LowMedian(zs);
            res.ZeroHeight = h0;

            // 8. 判
            bool small = h0 + SmallPixels <= Z && h0 * 100 <= SmallPercent * Z;
            bool rel = (long)h0 * Dm * 100 <= (long)RelativePercent * Z * D;
            if (small && rel)
            {
                res.Verdict = AmountSizeVerdict.Suspicious;
                res.Reason = $"可疑: 金额字号偏小, 金额里 0 高 {h0} 像素, 这个尺寸({W}x{H})的真图是 {Z} 像素" +
                             $"(logo {L} 是标准大小, 名字底到交易成功底 {D} 像素, 真图常见 {Dm})";
            }
            else
            {
                res.Verdict = AmountSizeVerdict.Ok;
                res.Reason = $"正常: 金额里 0 高 {h0} 像素, 这个尺寸({W}x{H})的真图是 {Z} 像素";
            }
            return res;
        }
    }
}
