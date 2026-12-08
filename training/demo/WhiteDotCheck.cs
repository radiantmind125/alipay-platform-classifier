#nullable enable

using System;
using System.Collections.Generic;
using OpenCvSharp;

namespace Ssp
{
    public enum WhiteDotVerdict
    {
        CannotDetermine = 0,   // 判不了(不是支付宝账单详情、数字太小、找不到小数点), 走正常流程
        Ok = 1,                // 小数点是方的(支付宝自己的金额字体)
        Suspicious = 2,        // 小数点是圆的(金额是别的字体打上去的)
    }

    public sealed class WhiteDotResult
    {
        public WhiteDotVerdict Verdict;
        public bool Found;               // 找到了 logo / 名字 / 金额 / 交易成功 / 第一行 这一摞
        public bool Measured;            // 量到了小数点, Roundness 才有意义
        public int AmountTop, AmountBottom, AmountLeft, AmountRight;   // 金额行(原图坐标, 下 / 右不含)
        public int StatusInk = -1;       // 交易成功 那一行 min(B,G,R) 的 2% 分位(#333 = 51)
        public int Background = -1;      // 金额裁块的底色(灰度)
        public int Ink = -1;             // 金额裁块的 2% 分位(灰度)
        public int DigitHeight;          // 数字高(像素)
        public int DigitCount;
        public int AmountInk = -1;       // 金额数字自己的墨(灰度 2% 分位): 支付宝 #333 = 51, 纯黑 = 0。只记录, 不参与判定
        public int DotCount;             // 小数点候选个数(必须正好 1)
        public int DotWidth, DotHeight;  // 小数点(半高)外接框
        public int LowPercent;           // 量小数点墨时用的阈值(占对比度的百分比)
        public long Mass, ColMax, RowMax;   // 小数点总墨 / 最大一列的墨 / 最大一行的墨(灰阶和)
        public int Contrast;             // 底色 - 墨
        public double Roundness;         // ColMax * RowMax / (Mass * Contrast): 方块 1.0, 圆点 1.273
        public string Reason = "";
    }

    /// <summary>
    /// 白图(支付宝 账单详情)金额小数点检查(2026-12-08, 经理: 白图的小数点检测要加一下)。
    ///
    /// 支付宝金额数字是它自己的粗体字(苹果安卓同一套), 小数点是**实心方块**。造假的把金额用别的字体重打, 小数点是**圆的**
    /// (2026-12-08 群里 CH2130234837305569280: 安卓 720x1600 JPEG, -200.00, 细字体、纯黑、圆点; 同一套字体 9 月就有)。
    /// AmountFontCheck 只管蓝底页, 这个类管白底 账单详情。
    ///
    /// 圆不圆用"墨量"量, 模糊、JPEG、缩放都不改变总墨量:
    ///     圆度 = 最大一列的墨 * 最大一行的墨 / 总墨
    ///     实心方块(边长 s): s * s / s^2 = 1.0;  圆点(直径 d): d * d / (pi/4 d^2) = 1.273
    ///     圆度 &gt;= 1.10 判可疑(整数比较: ColMax * RowMax * 100 &gt;= 110 * Mass * Contrast)。
    ///
    /// 实测(2026-12-08):
    ///     假图: 1211 那张 1.198, 同字体 9 月两张 1.157 / 1.232, 11 月服务器抽到一张纯黑几何体 1.233;
    ///       这几张做 JPEG 95~40、缩 0.6~1.5 倍、TG 1280 / 960 的变体, 数字高 &gt;= 24 像素时全部 &gt;= 1.129。
    ///     真图: 本机 8,751 张白底 账单详情(服务器 11 月抽的普通页 + 拼音 / 测试集), 圆度 p99.9 1.026, 除了上面那张纯黑页
    ///       和一张手写体主题的页面(金额细体 #333 圆点, 来历不明)外全部 &lt;= 1.07(TG 压过的 589x1280 小图 1.073);
    ///       100 张真图 x 33 种变体(JPEG 到 40、缩放再压)最大 1.091。
    ///     带 ¥ 的 支付成功 / 收入 页字体细一些, 小数点还是方的(1.000)。
    ///
    /// 做法(和 training/white_dot_check.py 一步一步对应, 改一边要同步改另一边):
    ///  1. 整屏竖截图才判: W &gt;= 300, H &gt;= 1.6W。
    ///  2. 行带(和 AmountYCheck 一样): 墨 = min(B,G,R) &lt; 200, 只看 0.04W~0.96W、上面 0.6H, 每行 &gt;= 2 个墨点算有字,
    ///     缝 &lt;= max(2, W/250) 的合并; 每条行带记左右墨的范围。
    ///  3. 从上往下找金额: 居中(左沿 &gt; 0.12W 且 |左 + 右 - W| &lt;= 0.06W)、高 0.030W~0.095W、宽 &gt;= 1.5 倍高、深色中性
    ///     (min &lt; 160 的像素里 max - min &lt; 40 的 &gt;= 80%); 上一条(名字)居中, 再上一条(logo)中心离页面中线 &lt;= 0.02W;
    ///     下一条(交易成功)居中、宽 &lt;= 0.5W; 再下一条从 0.12W 以内起(第一行); 金额行高 &gt;= 交易成功 行高。第一个全对上的就是。
    ///  4. 名字、交易成功 两行深灰中性像素(min &lt; 110 且 max - min &lt; 40)都要 &gt;= 行高平方 / 16, 交易成功 那一行
    ///     min(B,G,R) 的 2% 分位 &lt;= 80(#333 = 51; 银行 app 的 余额 是 #666 = 102), 不然不判。
    ///  5. 金额行四周各扩 max(3, 行高/4) 裁出来转灰度。底色 = 裁块一圈边的下中位数, 墨 = 裁块 2% 分位,
    ///     对比度 C = 底色 - 墨 &lt; 60 不判。每个像素的墨 v = clamp(底色 - 灰度, 0, C)。
    ///  6. v * 2 &gt;= C 做 8 连通块(面积 &gt;= 2)。数字 = 高 * 4 &gt;= 3 * 最高块 且 宽 * 2 &lt; 3 * 高, 要 &gt;= 2 个;
    ///     数字高 h = 下中位数, h &lt; 24 不判。基线 = 数字底的下中位数。
    ///  7. 小数点 = 不是数字的块里 高 * 100 &lt;= 35h、宽 * 10 &lt;= 6h、底边离基线 * 100 &lt;= max(150, 8h)、左右都有数字的,
    ///     必须正好一个(逗号往下伸, 不算)。
    ///  8. 依次用 v * 100 &gt;= 12C / 25C / 50C 做 8 连通块, 取小数点中心那个像素的块; 块高 * 100 &gt; 45h 或 块宽 * 10 &gt; 7h
    ///     (和数字连上了)换下一个。块里总墨 Mass、列墨最大 ColMax、行墨最大 RowMax, 算圆度。
    ///
    /// ★ 传上传的原图(不要先缩小): 数字不到 24 像素时小数点只有三四个像素, 量不准, 返回 0。
    /// 只读入参, 无静态可变状态, 可多线程调用。从文件读图请用 ImreadModes.Color。
    /// </summary>
    public static class WhiteDotCheck
    {
        /// <summary>圆度 * 100 &gt;= 这个值判可疑(方块 100, 圆点 127)。</summary>
        public const int RoundMinPercent = 110;

        /// <summary>数字高不到这个像素数不判。</summary>
        public const int MinDigitHeight = 24;

        const int Ink = 200;            // 行带: min(B,G,R) < 200 算墨
        const int Dark = 160;           // 金额要深色: min < 160
        const int Neutral = 40;         // 中性(灰黑): max - min < 40
        const int TextDark = 110;       // 名字 / 交易成功 的深灰字
        const int StatusInkMax = 80;    // 交易成功 2% 分位 <= 80(#333 = 51)
        const int MinContrast = 60;     // 金额墨和底色差不到 60 不判
        static readonly int[] LowPercents = { 12, 25, 50 };

        readonly struct Comp
        {
            public readonly int X, Y, W, H, Area, Label;
            public Comp(int x, int y, int w, int h, int a, int l) { X = x; Y = y; W = w; H = h; Area = a; Label = l; }
        }

        /// <param name="image">8 位图, 1 / 3 / 4 通道(灰度 / BGR / BGRA)。别的位深 / 通道数返回 CannotDetermine。
        /// 传进来的 Mat 不会被修改, 也不会被释放。</param>
        public static WhiteDotResult Check(Mat image)
        {
            if (image == null) throw new ArgumentNullException(nameof(image));
            var res = new WhiteDotResult { Verdict = WhiteDotVerdict.CannotDetermine };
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

        static List<Comp> Components(Mat bin, int minArea, out Mat labels)
        {
            labels = new Mat();
            using var stats = new Mat();
            using var cent = new Mat();
            int n = Cv2.ConnectedComponentsWithStats(bin, labels, stats, cent, PixelConnectivity.Connectivity8, MatType.CV_32S);
            var o = new List<Comp>();
            for (int i = 1; i < n; i++)
            {
                int a = stats.At<int>(i, (int)ConnectedComponentsTypes.Area);
                if (a < minArea) continue;
                o.Add(new Comp(stats.At<int>(i, (int)ConnectedComponentsTypes.Left), stats.At<int>(i, (int)ConnectedComponentsTypes.Top),
                               stats.At<int>(i, (int)ConnectedComponentsTypes.Width), stats.At<int>(i, (int)ConnectedComponentsTypes.Height), a, i));
            }
            return o;
        }

        static WhiteDotResult Run(Mat bgr, WhiteDotResult res)
        {
            int W = bgr.Width, H = bgr.Height;
            if (W < 300 || H * 10 < 16 * W) { res.Reason = "不是整屏竖截图"; return res; }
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
                var lg = B[i - 2]; var nm0 = B[i - 1]; var st0 = B[i + 1]; var row0 = B[i + 2];
                if (!(Centered(nm0) && Centered(st0)) || (st0.X1 - st0.X0) * 2 > W || row0.X0 * 100 > 12 * W) continue;
                if (Math.Abs(lg.X0 + lg.X1 - W) * 100 > 4 * W) continue;
                if (h < st0.B - st0.A) continue;
                amt = i;
                break;
            }
            if (amt < 0)
            {
                res.Reason = "没找到 logo / 名字 / 金额 / 交易成功 / 第一行 这样的一摞(不是账单详情这种页面)";
                return res;
            }
            var N = B[amt - 1]; var A = B[amt]; var S = B[amt + 1];
            res.Found = true;
            res.AmountTop = A.A; res.AmountBottom = A.B; res.AmountLeft = A.X0; res.AmountRight = A.X1;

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
            {
                var hist = new long[256];
                long n = 0;
                for (int y = S.A; y < S.B; y++)
                    for (int x = S.X0; x < S.X1; x++) { hist[mn[(long)y * W + x]]++; n++; }
                res.StatusInk = Kth(hist, n * 2 / 100);
            }
            int nameH = N.B - N.A, statusH = S.B - S.A;
            if (DarkText(N) * 16 < nameH * nameH || DarkText(S) * 16 < statusH * statusH || res.StatusInk > StatusInkMax)
            {
                res.Reason = "名字或交易成功不是 #333 深灰字(不像支付宝账单详情), 不判"; return res;
            }

            // 5. 金额裁块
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
            res.Background = bg; res.Ink = lowInk; res.Contrast = C;
            if (C < MinContrast) { res.Reason = "金额和底色差太小, 不判"; return res; }
            var vv = new int[g8.Length];
            for (long i = 0; i < g8.Length; i++)
            {
                int d = bg - g8[i];
                vv[i] = d < 0 ? 0 : (d > C ? C : d);
            }

            // 6. 半高块, 数字
            List<Comp> cs;
            Mat lab;
            using (var half = new Mat(ch, cw, MatType.CV_8UC1))
            {
                var hb = new byte[vv.Length];
                for (long i = 0; i < vv.Length; i++) hb[i] = (byte)(vv[i] * 2 >= C ? 1 : 0);
                System.Runtime.InteropServices.Marshal.Copy(hb, 0, half.Data, hb.Length);
                cs = Components(half, 2, out lab);
            }
            using (lab)
            {
                if (cs.Count == 0) { res.Reason = "金额行里没有字块"; return res; }
                int hmax = 0;
                foreach (var c in cs) hmax = Math.Max(hmax, c.H);
                var digits = new List<Comp>();
                foreach (var c in cs) if (c.H * 4 >= 3 * hmax && c.W * 2 < 3 * c.H) digits.Add(c);
                if (digits.Count < 2) { res.Reason = "数字不够两个"; return res; }
                var hs = new List<int>(); var bs = new List<int>();
                foreach (var c in digits) { hs.Add(c.H); bs.Add(c.Y + c.H); }
                int h = LowMedian(hs), bse = LowMedian(bs);
                res.DigitHeight = h; res.DigitCount = digits.Count;
                var labA = new int[(long)cw * ch];
                System.Runtime.InteropServices.Marshal.Copy(lab.Data, labA, 0, labA.Length);
                {
                    var hd = new long[256];
                    long nd = 0;
                    foreach (var c in digits)
                        for (int y = c.Y; y < c.Y + c.H; y++)
                            for (int x = c.X; x < c.X + c.W; x++)
                            {
                                long k = (long)y * cw + x;
                                if (labA[k] == c.Label) { hd[g8[k]]++; nd++; }
                            }
                    res.AmountInk = Kth(hd, nd * 2 / 100);
                }
                if (h < MinDigitHeight)
                {
                    res.Reason = $"数字高 {h} 像素 < {MinDigitHeight}, 小数点只有几个像素, 量不准, 不判"; return res;
                }

                // 7. 小数点
                var dlabels = new HashSet<int>();
                foreach (var c in digits) dlabels.Add(c.Label);
                int tol = Math.Max(150, 8 * h);
                var dots = new List<Comp>();
                foreach (var c in cs)
                {
                    if (dlabels.Contains(c.Label) || c.H * 100 > 35 * h || c.W * 10 > 6 * h) continue;
                    if (Math.Abs(c.Y + c.H - bse) * 100 > tol) continue;
                    bool left = false, right = false;
                    foreach (var dg in digits) { if (dg.X < c.X) left = true; if (dg.X > c.X) right = true; }
                    if (left && right) dots.Add(c);
                }
                res.DotCount = dots.Count;
                if (dots.Count != 1)
                {
                    res.Reason = dots.Count == 0 ? "找不到小数点, 不判" : $"小数点候选有 {dots.Count} 个, 不判"; return res;
                }
                var dt = dots[0];
                res.DotWidth = dt.W; res.DotHeight = dt.H;
                int cy = dt.Y + dt.H / 2, cx = dt.X + dt.W / 2;

                // 8. 小数点自己的墨
                bool got = false;
                foreach (int lp in LowPercents)
                {
                    using var lb = new Mat(ch, cw, MatType.CV_8UC1);
                    var bb = new byte[vv.Length];
                    for (long i = 0; i < vv.Length; i++) bb[i] = (byte)((long)vv[i] * 100 >= (long)lp * C ? 1 : 0);
                    System.Runtime.InteropServices.Marshal.Copy(bb, 0, lb.Data, bb.Length);
                    using var lab3 = new Mat();
                    using var st3 = new Mat();
                    using var ce3 = new Mat();
                    Cv2.ConnectedComponentsWithStats(lb, lab3, st3, ce3, PixelConnectivity.Connectivity8, MatType.CV_32S);
                    int k = lab3.At<int>(cy, cx);
                    if (k == 0) continue;
                    int kx = st3.At<int>(k, (int)ConnectedComponentsTypes.Left), ky = st3.At<int>(k, (int)ConnectedComponentsTypes.Top);
                    int kw = st3.At<int>(k, (int)ConnectedComponentsTypes.Width), kh = st3.At<int>(k, (int)ConnectedComponentsTypes.Height);
                    if (kh * 100 > 45 * h || kw * 10 > 7 * h) continue;
                    var l3 = new int[(long)cw * ch];
                    System.Runtime.InteropServices.Marshal.Copy(lab3.Data, l3, 0, l3.Length);
                    long mass = 0, colMax = 0, rowMax = 0;
                    var colSum = new long[kw];
                    for (int y = ky; y < ky + kh; y++)
                    {
                        long rs = 0;
                        for (int x = kx; x < kx + kw; x++)
                        {
                            long q = (long)y * cw + x;
                            if (l3[q] != k) continue;
                            rs += vv[q];
                            colSum[x - kx] += vv[q];
                        }
                        mass += rs;
                        if (rs > rowMax) rowMax = rs;
                    }
                    foreach (var s in colSum) if (s > colMax) colMax = s;
                    if (mass <= 0) continue;
                    res.LowPercent = lp; res.Mass = mass; res.ColMax = colMax; res.RowMax = rowMax;
                    got = true;
                    break;
                }
                if (!got) { res.Reason = "小数点和数字连在一起, 量不准, 不判"; return res; }

                long num = res.ColMax * res.RowMax, den = res.Mass * C;
                res.Measured = true;
                res.Roundness = (double)num / den;
                long qq = (num * 2000 + den) / (2 * den);     // 圆度的千分位, 四舍五入用整数算(Python 一样), 理由里两边逐字相同
                string txt = $"{qq / 1000}.{qq % 1000:000}";
                if (num * 100 >= (long)RoundMinPercent * den)
                {
                    res.Verdict = WhiteDotVerdict.Suspicious;
                    res.Reason = $"可疑: 小数点是圆的, 圆度 {txt} >= 1.{RoundMinPercent - 100:00}(支付宝金额的小数点是方块, 约 1.00; 圆点约 1.27), " +
                                 $"数字高 {h} 像素, 小数点 {dt.W}x{dt.H}";
                }
                else
                {
                    res.Verdict = WhiteDotVerdict.Ok;
                    res.Reason = $"正常: 小数点圆度 {txt}(方块约 1.00, 门槛 1.{RoundMinPercent - 100:00}), 数字高 {h} 像素";
                }
                return res;
            }
        }
    }
}
