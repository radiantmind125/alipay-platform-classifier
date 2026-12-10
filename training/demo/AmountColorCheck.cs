#nullable enable

using System;
using System.Collections.Generic;
using OpenCvSharp;

namespace Ssp
{
    public enum AmountColorVerdict
    {
        CannotDetermine = 0,   // 判不了(不是支付宝账单详情、数字太小、没有负号、颜色说不清), 走正常流程
        Ok = 1,                // 金额是支付宝的 #333
        Suspicious = 2,        // 金额是纯黑, 和同一页上的字对不上(金额被改过 / 造假工具做的页)
    }

    public sealed class AmountColorResult
    {
        public AmountColorVerdict Verdict;
        public bool Found;               // 找到了 logo / 名字 / 金额 / 交易成功 / 第一行 这一摞
        public bool Measured;            // 量到了金额数字的颜色, 下面几项才有意义
        public int AmountTop = -1, AmountBottom = -1, AmountLeft = -1, AmountRight = -1;   // 金额行(原图坐标, 下 / 右不含)
        public int StatusTop = -1, StatusBottom = -1;   // 交易成功 那一行
        public int StatusInk = -1;       // 交易成功 那一行 min(B,G,R) 的 2% 分位(#333 = 51, 纯黑 = 0)
        public int Background = -1;      // 金额裁块的底色(灰度)
        public int Ink = -1;             // 金额裁块的 2% 分位(灰度)
        public int Contrast = -1;        // 底色 - 墨
        public int DigitHeight = -1;     // 数字高(像素)
        public int DigitCount = -1;
        public int AmountInk = -1;       // 金额数字像素灰度的 2% 分位: 支付宝 #333 = 51, 纯黑 = 0
        public int AmountCore = -1;      // 金额数字笔画中间(墨 >= 3/4 对比度)出现最多的灰度: 支付宝 51, 纯黑 0
        public int HasMinus = -1;        // 金额前面有负号 1 / 没有 0
        public int Edge = -1;            // 卡片左边外面页面底色(灰度出现最多的值): 支付宝 245, 造假工具 244 / 246
        public int LabelCore = -1;       // 下面几行左边灰标签出现最多的灰度: 支付宝 153, 造假工具 150; 像素不够 -1
        public int LabelPixels = -1;     // 同样那几行、同样 x 里 标签灰(120~185 中性)像素个数
        public int LabelDark = -1;       // 同样那几行、同样 x 里 黑像素(灰度 < 100 中性)个数: 支付宝 / 造假 0~1, 高对比度文字 150 以上
        public string Reason = "";
    }

    /// <summary>
    /// 白图(支付宝 账单详情)金额颜色检查(2026-12-10, 经理: 金额字体 假图的颜色深一些)。
    ///
    /// 支付宝 账单详情 的金额和下面的 交易成功 是同一个颜色 #333(灰度 51)。
    /// 1215 的假图(1080x2400 转卡页)金额是纯黑 #000(0); 另一类假图只把金额改成纯黑, 别的字还是 #333。
    /// TextColorCheck 只看下面卡片的取值字, 金额本身不管, 这个类专门看金额。
    ///
    /// 判法(只看图, 不用 OCR):
    ///   A. 金额纯黑, 交易成功 还是深灰 #333 -> 可疑。整张调色改不出"一行黑一行灰"。
    ///   B. 金额和交易成功都纯黑, 但页面灰底(238~250)和标签灰(140~165)还是支付宝的颜色 -> 可疑
    ///      (造假工具的配色: 字 0 / 标签 150 / 底 244)。整张调过对比度的真图灰底、标签会跟着变, 不判。
    ///   两条都要金额前面有负号(支出): 带 ¥ 的消息卡片、支付成功页、+ 收入页本来就可能是黑字, 不判。
    ///   安卓"高对比度文字"打开的真图: 深色字变纯黑, 灰标签变白字黑描边(安卓 15 起是黑底框); 图再缩小一点描边糊成灰,
    ///   标签灰会量到 150 左右, B 会误判(模拟 50 张真图, 缩到 0.6 有 37 张)。标签那一列有黑描边 / 黑底 -> 不判
    ///   (造假图标签列黑像素 0~1 个, 高对比度模拟 150 个以上)。
    ///   金额核心色 38~64(#333) -> Ok; 其他 -> CannotDetermine。
    ///
    /// 实测(2026-12-10):
    ///   经理 1215 两张假图、1213 假图: B, 可疑(金额 0 / 交易成功 0 / 底 244 / 标签 150); 1211 假图: A, 可疑(金额 0, 交易成功 51);
    ///   经理发的真图(1213 / 1214 / 1215 true、1211 的 1.png 2.png): Ok, 金额 51。
    ///   服务器 11 月白图普查 287,687 张量到金额: 金额墨 &lt;= 12 的只有 220 张(这个类只可能在这些里判可疑), 逐张看过:
    ///     金额纯黑 + 交易成功 #333 的 79 张都是 P 图; 整摞纯黑、灰底是支付宝的, 是造假工具(244 / 246)或订单号就是支付时间的假图;
    ///     灰底变白的(251~255)可能是调过对比度, 不判; 带 ¥ 的消息卡片没负号, 不判。
    ///   本机真图 15,960 张: 判可疑 1 张, 是已知的假图(小数点圆的、-2000.0 一位小数); 以前的假图 / 服务器可疑页能判出来的都对得上。
    ///   84 张真图 x 17 种变体(JPEG 95~40、缩 0.5~1.5 倍、TG 1280 / 960、模糊、锐化): 0 张可疑。
    ///   锐化会把真图金额的 2% 分位压到 5, 所以还要笔画中间的核心色也 &lt;= 12 才算纯黑(真图锐化后核心色 &gt;= 24)。
    ///
    /// 做法(和 training/amount_color_check.py 一步一步对应, 改一边要同步改另一边):
    ///  1~6 和 WhiteDotCheck 一样: 整屏竖截图; 行带; 找 logo / 名字 / 金额 / 交易成功 / 第一行 这一摞;
    ///      名字、交易成功 是深色中性字且 交易成功 2% 分位 &lt;= 80; 金额裁块(底色、对比度 &gt;= 60); 半高块里找数字, 数字高 &lt; 20 不判。
    ///  7. 金额墨 = 数字块像素灰度的 2% 分位; 核心色 = 数字块里 墨 * 4 &gt;= 3 * 对比度 的像素灰度出现最多的值(并列取小的)。
    ///  8. 负号: 不是数字的块里, 宽 &gt;= 2 * 高、高 &lt;= 0.30h、宽 &gt;= 0.20h、在最左数字左边、中心离基线 0.2h~0.8h。
    ///  9. 页面灰底: x 在 [W*4/1000, max(+1, W*16/1000))、名字顶到交易成功底 这几行灰度出现最多的值。
    /// 10. 标签灰: 交易成功 下面最多 3 条从 0.12W 以内起的行带, x 在 [W*3/100, W*22/100) 里
    ///     灰度 120~185 且 max - min &lt; 30 的像素出现最多的灰度; 不到 20 个像素记 -1。
    ///     同样的行和 x 里数 标签灰像素个数 LabelPixels、灰度 &lt; 100 且 max - min &lt; 30 的黑像素个数 LabelDark。
    /// 11. 纯黑 = 金额墨 &lt;= 12 且 核心色 &lt;= 12。纯黑: 没负号 -&gt; 0;
    ///     LabelDark &gt;= 10 且 LabelDark * 20 &gt; LabelPixels -&gt; 0(高对比度文字); 交易成功 &gt;= 30 -&gt; 2(A);
    ///     交易成功 &lt;= 20 且 灰底 238~250 且 标签 140~165 -&gt; 2(B); 其他 -&gt; 0。
    ///     不纯黑: 核心色 38~64 -&gt; 1, 其他 -&gt; 0。
    ///
    /// ★ 传上传的原图(不要先缩小): 数字不到 20 像素返回 0。
    /// 只读入参, 无静态可变状态, 可多线程调用。从文件读图请用 ImreadModes.Color。
    /// </summary>
    public static class AmountColorCheck
    {
        /// <summary>金额墨 / 核心色 &lt;= 这个算纯黑(造假都是 0, 支付宝 #333 = 51)。</summary>
        public const int BlackMax = 12;
        /// <summary>A: 交易成功 2% 分位 &gt;= 这个算深灰 #333(真图 46~55, JPEG 压过的 35 起)。</summary>
        public const int StatusGreyMin = 30;
        /// <summary>B: 交易成功 2% 分位 &lt;= 这个算纯黑。</summary>
        public const int StatusBlackMax = 20;
        /// <summary>B: 页面灰底范围(支付宝 #F5F5F5 = 245, 造假工具 244 / 246; 整页白或调亮过的 &gt; 250 不判)。</summary>
        public const int EdgeLo = 238, EdgeHi = 250;
        /// <summary>B: 标签灰范围(支付宝 #999 = 153, 造假工具 150; 整张压暗过的会低于 140)。</summary>
        public const int LabelLo = 140, LabelHi = 165;
        /// <summary>高对比度文字: 标签列黑像素(灰度 &lt; LabelDarkGray)&gt;= HctMinDark 个 且 * HctRatio &gt; 标签灰像素 -&gt; 不判。</summary>
        public const int LabelDarkGray = 100, HctMinDark = 10, HctRatio = 20;
        /// <summary>金额核心色在这个范围算 #333(Ok)。</summary>
        public const int OkLo = 38, OkHi = 64;
        /// <summary>数字高不到这个像素数不判(笔画太细, 核心色量不准)。</summary>
        public const int MinDigitHeight = 20;

        const int Ink = 200;            // 行带: min(B,G,R) < 200 算墨
        const int Dark = 160;           // 金额要深色: min < 160
        const int Neutral = 40;         // 中性(灰黑): max - min < 40
        const int TextDark = 110;       // 名字 / 交易成功 的深色字
        const int StatusInkMax = 80;    // 交易成功 2% 分位 <= 80
        const int MinContrast = 60;     // 金额墨和底色差不到 60 不判
        const int LabelGrayLo = 120, LabelGrayHi = 185, LabelChroma = 30;

        readonly struct Comp
        {
            public readonly int X, Y, W, H, Area, Label;
            public Comp(int x, int y, int w, int h, int a, int l) { X = x; Y = y; W = w; H = h; Area = a; Label = l; }
        }

        /// <param name="image">8 位图, 1 / 3 / 4 通道(灰度 / BGR / BGRA)。别的位深 / 通道数返回 CannotDetermine。
        /// 传进来的 Mat 不会被修改, 也不会被释放。</param>
        public static AmountColorResult Check(Mat image)
        {
            if (image == null) throw new ArgumentNullException(nameof(image));
            var res = new AmountColorResult { Verdict = AmountColorVerdict.CannotDetermine };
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

        /// <summary>出现最多的值, 并列取小的(和 np.bincount(...).argmax() 一样)</summary>
        static int Mode(long[] hist)
        {
            int best = 0;
            for (int v = 1; v < 256; v++) if (hist[v] > hist[best]) best = v;
            return best;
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

        /// <summary>BGR 图里一块转灰度(OpenCV 的 BGR2GRAY, 和 Python cv2.cvtColor 一样), 连续拷出来</summary>
        static byte[] GrayOf(Mat bgr, Rect r)
        {
            var o = new byte[(long)r.Width * r.Height];
            using var roi = new Mat(bgr, r);
            using var gray = new Mat();
            Cv2.CvtColor(roi, gray, ColorConversionCodes.BGR2GRAY);     // 新分配的 Mat, 连续
            System.Runtime.InteropServices.Marshal.Copy(gray.Data, o, 0, o.Length);
            return o;
        }

        static AmountColorResult Run(Mat bgr, AmountColorResult res)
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
            res.StatusTop = S.A; res.StatusBottom = S.B;

            // 4. 名字 / 交易成功 是深色中性字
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
                res.Reason = "名字或交易成功不是深色字(不像支付宝账单详情), 不判"; return res;
            }

            // 5. 金额裁块
            int pad = Math.Max(3, (A.B - A.A) / 4);
            int ya = Math.Max(0, A.A - pad), yb = Math.Min(H, A.B + pad);
            int cxa = Math.Max(0, A.X0 - pad), cxb = Math.Min(W, A.X1 + pad);
            int cw = cxb - cxa, ch = yb - ya;
            var g8 = GrayOf(bgr, new Rect(cxa, ya, cw, ch));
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
            int digitH, bse, xleft;
            var dlabels = new HashSet<int>();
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
                digitH = LowMedian(hs); bse = LowMedian(bs);
                res.DigitHeight = digitH; res.DigitCount = digits.Count;
                var labA = new int[(long)cw * ch];
                System.Runtime.InteropServices.Marshal.Copy(lab.Data, labA, 0, labA.Length);

                // 7. 金额墨 / 核心色
                var hd = new long[256];
                var hc = new long[256];
                long nd = 0, nc = 0;
                xleft = int.MaxValue;
                foreach (var c in digits)
                {
                    dlabels.Add(c.Label);
                    if (c.X < xleft) xleft = c.X;
                    for (int y = c.Y; y < c.Y + c.H; y++)
                        for (int x = c.X; x < c.X + c.W; x++)
                        {
                            long k = (long)y * cw + x;
                            if (labA[k] != c.Label) continue;
                            hd[g8[k]]++; nd++;
                            if ((long)vv[k] * 4 >= 3L * C) { hc[g8[k]]++; nc++; }
                        }
                }
                res.AmountInk = Kth(hd, nd * 2 / 100);
                res.AmountCore = nc > 0 ? Mode(hc) : -1;
            }
            if (digitH < MinDigitHeight)
            {
                res.Reason = $"数字高 {digitH} 像素 < {MinDigitHeight}, 笔画太细, 颜色量不准, 不判"; return res;
            }
            res.Measured = true;

            // 8. 负号
            bool minus = false;
            foreach (var c in cs)
            {
                if (dlabels.Contains(c.Label)) continue;
                if (c.W < 2 * c.H || c.H * 100 > 30 * digitH || c.W * 100 < 20 * digitH || c.X + c.W > xleft) continue;
                int mid2 = 2 * c.Y + c.H;                  // 中心 * 2
                if (2 * bse - 2 * digitH * 80 / 100 <= mid2 && mid2 <= 2 * bse - 2 * digitH * 20 / 100) { minus = true; break; }
            }
            res.HasMinus = minus ? 1 : 0;

            // 9. 页面灰底(卡片左边外面)
            {
                int ex0 = W * 4 / 1000;
                int ex1 = Math.Max(ex0 + 1, W * 16 / 1000);
                var eg = GrayOf(bgr, new Rect(ex0, N.A, ex1 - ex0, S.B - N.A));
                var he = new long[256];
                foreach (var v in eg) he[v]++;
                res.Edge = Mode(he);
            }

            // 10. 标签灰
            {
                int lx0 = W * 3 / 100, lx1 = W * 22 / 100;
                var hl = new long[256];
                long nl = 0, nd = 0;
                for (int j = amt + 2; j < Math.Min(B.Count, amt + 5); j++)
                {
                    var t = B[j];
                    if (t.X0 * 100 > 12 * W) continue;
                    var gl = GrayOf(bgr, new Rect(lx0, t.A, lx1 - lx0, t.B - t.A));
                    int lw = lx1 - lx0;
                    for (int y = t.A; y < t.B; y++)
                        for (int x = lx0; x < lx1; x++)
                        {
                            long k = (long)y * W + x;
                            int gv = gl[(long)(y - t.A) * lw + (x - lx0)];
                            if (mx[k] - mn[k] >= LabelChroma) continue;
                            if (gv >= LabelGrayLo && gv <= LabelGrayHi) { hl[gv]++; nl++; }
                            else if (gv < LabelDarkGray) nd++;
                        }
                }
                res.LabelCore = nl >= 20 ? Mode(hl) : -1;
                res.LabelPixels = (int)nl;
                res.LabelDark = (int)nd;
            }

            // 11. 判
            int ai = res.AmountInk, ac = res.AmountCore, si = res.StatusInk, e = res.Edge, lb = res.LabelCore;
            bool black = ai <= BlackMax && ac >= 0 && ac <= BlackMax;
            if (black)
            {
                if (!minus)
                {
                    res.Reason = $"金额纯黑(墨 {ai}), 但前面没有负号(不是支出的账单详情), 不判"; return res;
                }
                if (res.LabelDark >= HctMinDark && (long)res.LabelDark * HctRatio > res.LabelPixels)
                {
                    res.Reason = $"金额纯黑(墨 {ai}), 但标签那一列有黑描边或黑底(黑 {res.LabelDark} 个, 标签灰 {res.LabelPixels} 个), 像手机开了高对比度文字, 不判";
                    return res;
                }
                if (si >= StatusGreyMin)
                {
                    res.Verdict = AmountColorVerdict.Suspicious;
                    res.Reason = $"可疑: 金额是纯黑(墨 {ai}, 核心 {ac}), 下面 交易成功 是深灰({si}); 支付宝金额和交易成功是同一个 #333(51)";
                    return res;
                }
                if (si <= StatusBlackMax && e >= EdgeLo && e <= EdgeHi && lb >= LabelLo && lb <= LabelHi)
                {
                    res.Verdict = AmountColorVerdict.Suspicious;
                    res.Reason = $"可疑: 金额和交易成功都是纯黑(墨 {ai} / {si}), 支付宝是 #333(51); 页面灰底 {e}、标签灰 {lb} 还是原样(不是整张调过对比度)";
                    return res;
                }
                res.Reason = $"金额纯黑(墨 {ai}), 但交易成功 {si} / 页面灰底 {e} / 标签灰 {lb} 对不上, 说不清, 不判";
                return res;
            }
            if (ac >= OkLo && ac <= OkHi)
            {
                res.Verdict = AmountColorVerdict.Ok;
                res.Reason = $"正常: 金额是 #333(核心 {ac}, 墨 {ai})";
                return res;
            }
            res.Reason = $"金额颜色说不清(核心 {ac}, 墨 {ai}), 不判";
            return res;
        }
    }
}
