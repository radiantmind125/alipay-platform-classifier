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
        Suspicious = 2,        // 金额字号比同尺寸真图小 / 大, 或负号比数字深
    }

    public sealed class AmountSizeResult
    {
        public AmountSizeVerdict Verdict;
        public bool Found;               // 找到了 logo / 名字 / 金额 / 交易成功 / 第一行 这一摞
        public int NormalZeroLow;        // 表里这个尺寸真图金额里 0 的高常见的最小值(像素); 0 表示不在表里
        public int NormalZeroHigh;       // 表里这个尺寸真图金额里 0 的高常见的最大值(大多数尺寸和最小值一样)
        public int NormalLogo;           // 表里标准 logo 大小
        public int NormalStack;          // 表里 名字底到交易成功底
        public int Logo;                 // 本页 logo 大小 = max(高, 宽)
        public int Stack;                // 本页 名字底到交易成功底
        public int ZeroCount;            // 金额里认出来的 0 的个数
        public int ZeroHeight;           // 金额里 0 的高(下中位数), 没有 0 时为 0
        public int DigitCore = -1;       // 数字笔画芯灰度(下中位数): 支付宝 #333 = 51; 没量到 -1
        public int MinusHeight = -1;     // 负号高(像素); 没有负号 -1
        public int MinusCore = -1;       // 负号笔画芯灰度; 没量(没有负号 / 负号太矮) -1
        public string Reason = "";
    }

    /// <summary>
    /// 白图(支付宝 账单详情)金额字号 / 负号颜色检查(2026-12-18, 经理 1221 / 1222 / 1223: 假图金额字体不对, 字号会变)。
    ///
    /// 12-18 的 3 张假图(1272x2800, JPEG 质量 80, 转到银行卡): 名字、交易成功、下面每一行都是真图原样, 只有金额是用
    /// 支付宝自己的数字字体重打的, 字号小了, 每张还不一样(金额里 0 的高 72 / 74 / 69 像素, 同尺寸真图 78)。
    /// 1223(1264x2780): 金额字号反而大了(0 高 82, 同尺寸真图 77, logo、名字底到交易成功底都是标准大小),
    /// 负号笔画灰度 27 比数字 51(#333)深。
    ///
    /// 为什么能判: 安卓上支付宝金额字号按 dp 定, 同一个分辨率、同一个显示大小, 金额里 0 的高是定值, 换系统字号(名字、
    /// 交易成功变大变小)金额不变; 改"显示大小"整页一起缩放, logo 也跟着缩放。苹果更大 / 更小字体时金额和名字一起变,
    /// logo 不变。所以只在 logo 是这个分辨率的标准大小时判:
    ///   偏小 = 金额同时比 (1) 这个尺寸真图常见的最小 0 高 Zlo 矮 &gt;= 3 像素、并且 &gt;= 4%;
    ///                     (2) 按本页 名字底到交易成功底 D 折算, 也比真图矮 &gt;= 4%(苹果改小字体时 D 也小, 不判)。
    ///   偏大 = 0 比真图常见的最大 0 高 Zhi 高 &gt;= 3 像素、并且 &gt;= 4%, 而且 D 在真图 Dm 的 98%~102%,
    ///          而且按 D 折算也大 &gt;= 4%(苹果更大字体时 D 也大, 不判; 整页一起放大一点的机型也不判)。
    /// 只量金额里的 0: 0 上下都是圆的, 比 1 / 4 / 7 高 2 像素左右。
    /// 负号颜色不用尺寸表: 支付宝负号和数字同一个颜色 #333。服务器 72.7 万张真图: 宽 &gt;= 1000 的负号最多比数字深 7,
    /// 宽 700~999 最多深 9, 宽 &lt; 700 的小图笔画细、最多深 11, 所以宽 &lt; 700 不看负号, 深 &gt;= 16 才判(1223 深 24)。
    /// 尺寸表: 12-19 服务器白图普查(89.6 万张, 73.6 万张量到 账单详情), 137 个尺寸, 占有 0 页的 99%;
    /// 同一分辨率有的机型金额小 1~3 像素(比如 1156x2510 有 68 和 70 两档), 所以存常见的最小 / 最大两个值。
    /// 定稿普查(整池 89.6 万张跑这套判法): 判 2 的 166 张原图逐张看过, 全是改过的图; 系统字号调大调小的几千张真图一张没判。
    /// 表里没有的尺寸(新手机)字号不判, 负号照样判。支付宝改版改了金额字号的话, 表要重新普查。
    ///
    /// 做法(和 training/amount_size_check.py 一步一步对应, 改一边要同步改另一边):
    ///  1. 整屏竖截图: W &gt;= 300, H &gt;= 1.6W。
    ///  2. 行带(和 WhiteDotCheck 一样): 墨 = min(B,G,R) &lt; 200, 只看 0.04W~0.96W、上面 0.6H, 每行 &gt;= 2 个墨点算有字,
    ///     缝 &lt;= max(2, W/250) 的合并。
    ///  3. 找金额(和 WhiteDotCheck 第 3 步一样): logo / 名字 / 金额 / 交易成功 / 第一行。
    ///  4. 名字、交易成功 是 #333 深灰字(和 WhiteDotCheck 第 4 步一样)。L = max(logo 行带高, 宽), D = 交易成功底 - 名字底。
    ///  5. 金额裁块(四周扩 max(3, 行高/4))转灰度; 底色 = 一圈边的下中位数, 墨 = 2% 分位, C = 底色 - 墨 &lt; 60 不判;
    ///     v = clamp(底色 - 灰度, 0, C); v * 2 &gt;= C 做 8 连通块(面积 &gt;= 2); 数字 = 高 * 4 &gt;= 3 * 最高块 且 宽 * 2 &lt; 3 * 高。
    ///  6. 负号颜色: 笔画芯 = 块掩码(外接框里)3x3 腐蚀 2 次后的像素(剩不到 4 个只腐蚀 1 次, 再不到 2 个用整块)。
    ///     数字芯 = 所有数字块芯像素灰度的下中位数。负号 = 最左边的块, 不是数字, 宽 &gt; 2 * 高, 高 * 10 &lt; 3 * 最高块;
    ///     高 &gt;= 4 才量, 负号芯 = 它芯像素的下中位数。图宽 &gt;= 700 且 数字芯在 38~64 且 负号芯 + 16 &lt;= 数字芯
    ///     -&gt; 可疑(不看尺寸表)。
    ///  7. 分辨率不在表里, 字号不判。logo 要在表里标准大小的 98%~102%, 不然不判。
    ///  8. 0: 数字块外接框里, 不是这个块的像素做 4 连通块, 不碰框边的是洞; 正好一个洞, 洞高 * 2 &gt;= 块高,
    ///     |洞上沿 * 2 + 洞高 - 块高| * 100 &lt;= 16 * 块高, 块宽在块高的 50%~80%。h0 = 0 的高的下中位数; 没有 0 不判。
    ///  9. 偏小 = h0 + 3 &lt;= Zlo 且 h0 * 100 &lt;= 96 * Zlo 且 h0 * Dm * 100 &lt;= 96 * Zlo * D;
    ///     偏大 = h0 &gt;= Zhi + 3 且 h0 * 100 &gt;= 104 * Zhi 且 |D - Dm| * 100 &lt;= 2 * Dm 且 h0 * Dm * 100 &gt;= 104 * Zhi * D。
    ///
    /// ★ 传上传的原图(不要先缩小): 尺寸表按原图分辨率查, 缩过的图不在表里, 返回 0。
    /// 只读入参, 无静态可变状态, 可多线程调用。从文件读图请用 ImreadModes.Color。
    /// </summary>
    public static class AmountSizeCheck
    {
        /// <summary>0 比真图常见最小值 Zlo 矮这么多像素以上才算小。</summary>
        public const int SmallPixels = 3;
        /// <summary>并且 h0 * 100 &lt;= 这个值 * Zlo。</summary>
        public const int SmallPercent = 96;
        /// <summary>按 名字底到交易成功底 折算也要矮: h0 * Dm * 100 &lt;= 这个值 * Zlo * D。</summary>
        public const int RelativePercent = 96;
        /// <summary>0 比真图常见最大值 Zhi 高这么多像素以上才算大。</summary>
        public const int BigPixels = 3;
        /// <summary>并且 h0 * 100 &gt;= 这个值 * Zhi。</summary>
        public const int BigPercent = 104;
        /// <summary>按 名字底到交易成功底 折算也要大: h0 * Dm * 100 &gt;= 这个值 * Zhi * D。</summary>
        public const int BigRelativePercent = 104;
        /// <summary>判偏大时 名字底到交易成功底 要在真图的 (100 - 这个值)% ~ (100 + 这个值)%。</summary>
        public const int StackTolerancePercent = 2;
        /// <summary>logo 要在标准大小的 (100 - 这个值)% ~ (100 + 这个值)%。</summary>
        public const int LogoTolerancePercent = 2;
        /// <summary>负号笔画芯 + 这个值 &lt;= 数字笔画芯 判可疑。</summary>
        public const int MinusDarker = 16;
        /// <summary>图宽这么多像素以上才看负号颜色(小图笔画细, 真图负号也会深到 11)。</summary>
        public const int MinusMinWidth = 700;
        /// <summary>负号高这么多像素以上才量颜色。</summary>
        public const int MinusMinHeight = 4;
        /// <summary>数字笔画芯在这个范围(#333 = 51)才看负号。</summary>
        public const int CoreLow = 38, CoreHigh = 64;

        const int Ink = 200;
        const int Dark = 160;
        const int Neutral = 40;
        const int TextDark = 110;
        const int StatusInkMax = 80;
        const int MinContrast = 60;

        // (宽, 高) -> (真图金额里 0 的高常见的最小 / 最大值, 标准 logo 大小, 名字底到交易成功底)。
        // 12-19 服务器白图普查(89.6 万张)算的, 137 个尺寸; 和 training/amount_size_check.py 的 TABLE 一样。
        static readonly Dictionary<(int W, int H), (int Zlo, int Zhi, int L, int D)> Table = new Dictionary<(int, int), (int, int, int, int)>
        {
            { (573, 1280), (35, 35, 63, 107) }, { (576, 1280), (34, 35, 62, 107) },
            { (589, 1280), (35, 36, 63, 108) }, { (590, 1280), (35, 36, 64, 109) },
            { (591, 1280), (35, 36, 63, 109) }, { (720, 1560), (43, 43, 77, 134) },
            { (720, 1570), (43, 43, 77, 133) }, { (720, 1600), (43, 43, 77, 134) },
            { (720, 1604), (43, 43, 77, 134) }, { (720, 1608), (41, 43, 77, 134) },
            { (720, 1610), (43, 43, 77, 135) }, { (720, 1612), (43, 43, 77, 134) },
            { (720, 1640), (43, 43, 77, 134) }, { (750, 1334), (46, 46, 80, 140) },
            { (750, 1624), (46, 46, 80, 140) }, { (828, 1792), (50, 51, 89, 154) },
            { (904, 2316), (51, 51, 90, 155) }, { (960, 2079), (59, 59, 102, 176) },
            { (968, 2376), (57, 57, 102, 178) }, { (1008, 2187), (61, 61, 109, 188) },
            { (1008, 2232), (56, 56, 98, 172) }, { (1020, 2250), (62, 63, 109, 190) },
            { (1060, 2376), (64, 64, 114, 198) }, { (1080, 2244), (66, 66, 116, 201) },
            { (1080, 2280), (66, 66, 116, 201) }, { (1080, 2310), (66, 66, 116, 201) },
            { (1080, 2316), (66, 66, 116, 201) }, { (1080, 2340), (66, 66, 116, 201) },
            { (1080, 2344), (66, 66, 116, 201) }, { (1080, 2352), (66, 66, 116, 201) },
            { (1080, 2354), (66, 66, 116, 201) }, { (1080, 2358), (66, 66, 116, 201) },
            { (1080, 2362), (66, 66, 116, 201) }, { (1080, 2372), (66, 66, 116, 201) },
            { (1080, 2373), (66, 66, 116, 201) }, { (1080, 2374), (66, 66, 116, 201) },
            { (1080, 2376), (66, 66, 116, 201) }, { (1080, 2378), (66, 66, 116, 201) },
            { (1080, 2388), (66, 66, 116, 201) }, { (1080, 2392), (66, 66, 116, 201) },
            { (1080, 2400), (66, 66, 116, 201) }, { (1080, 2404), (66, 66, 116, 201) },
            { (1080, 2406), (66, 66, 116, 201) }, { (1080, 2408), (66, 66, 116, 201) },
            { (1080, 2412), (66, 66, 116, 201) }, { (1080, 2414), (66, 66, 116, 201) },
            { (1080, 2420), (66, 66, 116, 202) }, { (1080, 2440), (62, 64, 107, 187) },
            { (1080, 2444), (62, 64, 107, 187) }, { (1080, 2460), (66, 66, 115, 201) },
            { (1080, 2504), (62, 64, 107, 187) }, { (1080, 2520), (66, 66, 116, 201) },
            { (1080, 2560), (66, 66, 116, 202) }, { (1080, 2640), (66, 66, 116, 201) },
            { (1084, 2412), (66, 66, 116, 201) }, { (1088, 2348), (66, 67, 117, 204) },
            { (1088, 2400), (66, 66, 116, 203) }, { (1100, 2380), (66, 66, 116, 203) },
            { (1116, 2480), (67, 67, 116, 203) }, { (1116, 2484), (63, 63, 111, 194) },
            { (1120, 2436), (67, 67, 116, 203) }, { (1120, 2528), (63, 63, 111, 195) },
            { (1122, 2442), (69, 69, 120, 209) }, { (1125, 2436), (69, 69, 120, 209) },
            { (1128, 2444), (67, 69, 120, 210) }, { (1133, 2453), (69, 69, 120, 208) },
            { (1136, 2690), (70, 70, 121, 212) }, { (1140, 2616), (63, 63, 111, 193) },
            { (1152, 2376), (70, 70, 123, 215) }, { (1152, 2520), (70, 70, 122, 214) },
            { (1156, 2510), (68, 70, 123, 215) }, { (1160, 2700), (70, 71, 123, 214) },
            { (1170, 2532), (71, 71, 125, 215) }, { (1172, 2748), (70, 71, 125, 218) },
            { (1176, 2400), (71, 72, 125, 219) }, { (1179, 2556), (72, 73, 125, 215) },
            { (1200, 2608), (72, 72, 128, 224) }, { (1200, 2640), (72, 74, 126, 221) },
            { (1200, 2652), (73, 73, 126, 221) }, { (1200, 2664), (73, 73, 126, 222) },
            { (1200, 2670), (72, 73, 128, 224) }, { (1206, 2622), (73, 73, 128, 221) },
            { (1208, 2624), (74, 74, 129, 226) }, { (1212, 2616), (73, 73, 128, 224) },
            { (1216, 2640), (69, 72, 120, 209) }, { (1216, 2688), (74, 74, 130, 227) },
            { (1220, 2656), (74, 74, 130, 227) }, { (1220, 2700), (74, 74, 130, 227) },
            { (1220, 2712), (74, 74, 129, 226) }, { (1224, 2688), (73, 73, 127, 224) },
            { (1224, 2700), (74, 76, 130, 227) }, { (1224, 2776), (73, 76, 131, 228) },
            { (1228, 2700), (76, 76, 131, 228) }, { (1236, 2676), (74, 76, 130, 227) },
            { (1236, 2750), (74, 76, 132, 232) }, { (1240, 2772), (76, 76, 133, 231) },
            { (1242, 2208), (75, 75, 133, 231) }, { (1242, 2688), (75, 76, 133, 231) },
            { (1256, 2760), (76, 77, 133, 231) }, { (1256, 2808), (76, 76, 133, 232) },
            { (1260, 2720), (77, 77, 133, 232) }, { (1260, 2736), (77, 77, 135, 232) },
            { (1260, 2750), (77, 77, 135, 235) }, { (1260, 2800), (77, 77, 135, 235) },
            { (1260, 2844), (76, 76, 131, 228) }, { (1264, 2728), (77, 77, 135, 235) },
            { (1264, 2736), (77, 77, 135, 235) }, { (1264, 2780), (76, 77, 135, 234) },
            { (1264, 2800), (77, 77, 135, 235) }, { (1268, 2756), (77, 77, 135, 237) },
            { (1272, 2772), (78, 78, 136, 237) }, { (1272, 2800), (78, 78, 136, 237) },
            { (1272, 2860), (78, 78, 136, 237) }, { (1276, 2848), (78, 78, 136, 237) },
            { (1280, 2772), (78, 78, 137, 239) }, { (1280, 2774), (77, 78, 137, 236) },
            { (1280, 2781), (76, 77, 134, 233) }, { (1280, 2788), (78, 78, 136, 237) },
            { (1280, 2800), (78, 78, 136, 237) }, { (1280, 2832), (78, 78, 136, 237) },
            { (1284, 2778), (78, 79, 137, 236) }, { (1290, 2796), (78, 79, 138, 239) },
            { (1308, 2880), (78, 78, 136, 237) }, { (1312, 2848), (79, 79, 140, 245) },
            { (1316, 2832), (78, 79, 140, 245) }, { (1320, 2120), (79, 79, 138, 240) },
            { (1320, 2232), (79, 79, 138, 240) }, { (1320, 2760), (78, 79, 139, 244) },
            { (1320, 2848), (81, 81, 141, 245) }, { (1320, 2856), (79, 79, 140, 245) },
            { (1320, 2868), (79, 79, 138, 241) }, { (1344, 2772), (82, 82, 144, 250) },
            { (1440, 3088), (88, 88, 154, 267) }, { (1440, 3120), (88, 88, 154, 267) },
            { (1440, 3136), (88, 88, 154, 268) }, { (1440, 3168), (88, 88, 154, 268) },
            { (1440, 3200), (88, 88, 154, 269) },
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

        /// <summary>块的笔画芯像素灰度加进直方图: 外接框里的块掩码 3x3 腐蚀 2 次, 剩不到 4 个只腐蚀 1 次, 再不到 2 个用整块</summary>
        static void AddCore(byte[] g8, int[] lab, int stride, Comp c, long[] hist, ref long n)
        {
            var bb = new byte[c.W * c.H];
            for (int y = 0; y < c.H; y++)
                for (int x = 0; x < c.W; x++)
                    bb[y * c.W + x] = (byte)(lab[(long)(c.Y + y) * stride + c.X + x] == c.Label ? 1 : 0);
            using var mk = new Mat(c.H, c.W, MatType.CV_8UC1);
            System.Runtime.InteropServices.Marshal.Copy(bb, 0, mk.Data, bb.Length);
            using var k3 = new Mat(3, 3, MatType.CV_8UC1, Scalar.All(1));
            using var e = new Mat();
            Cv2.Erode(mk, e, k3, null, 2);
            if (Cv2.CountNonZero(e) < 4) Cv2.Erode(mk, e, k3, null, 1);
            byte[] eb;
            if (Cv2.CountNonZero(e) < 2) eb = bb;
            else
            {
                eb = new byte[bb.Length];
                System.Runtime.InteropServices.Marshal.Copy(e.Data, eb, 0, eb.Length);     // 新分配的 Mat, 连续
            }
            for (int y = 0; y < c.H; y++)
                for (int x = 0; x < c.W; x++)
                    if (eb[y * c.W + x] != 0) { hist[g8[(long)(c.Y + y) * stride + c.X + x]]++; n++; }
        }

        static AmountSizeResult Run(Mat bgr, AmountSizeResult res)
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

            int L = Math.Max(LG.B - LG.A, LG.X1 - LG.X0);
            int D = S.B - N.B;
            res.Logo = L; res.Stack = D;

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

            // 6. 负号颜色(不看尺寸表)
            int digCore;
            {
                var hd = new long[256];
                long nd = 0;
                foreach (var c in digits) AddCore(g8, labA, cw, c, hd, ref nd);
                digCore = Kth(hd, (nd + 1) / 2 - 1);
            }
            res.DigitCore = digCore;
            var left = cs[0];
            foreach (var c in cs) if (c.X < left.X) left = c;
            bool leftIsDigit = false;
            foreach (var c in digits) if (c.Label == left.Label) { leftIsDigit = true; break; }
            if (!leftIsDigit && left.W > 2 * left.H && left.H * 10 < 3 * hmax)
            {
                res.MinusHeight = left.H;
                if (left.H >= MinusMinHeight)
                {
                    var hm = new long[256];
                    long nm = 0;
                    AddCore(g8, labA, cw, left, hm, ref nm);
                    res.MinusCore = Kth(hm, (nm + 1) / 2 - 1);
                }
            }
            if (res.MinusCore >= 0 && W >= MinusMinWidth && CoreLow <= digCore && digCore <= CoreHigh && res.MinusCore + MinusDarker <= digCore)
            {
                res.Verdict = AmountSizeVerdict.Suspicious;
                res.Reason = $"可疑: 负号比数字深, 负号笔画灰度 {res.MinusCore}, 数字 {digCore}" +
                             $"(支付宝负号和数字是同一个颜色 #333, 深 >= {MinusDarker} 判可疑)";
                return res;
            }

            // 7. 尺寸表 + logo
            if (!Table.TryGetValue((W, H), out var ent)) { res.Reason = $"{W}x{H} 不在真图尺寸表里, 字号不判"; return res; }
            int Zlo = ent.Zlo, Zhi = ent.Zhi, Lm = ent.L, Dm = ent.D;
            res.NormalZeroLow = Zlo; res.NormalZeroHigh = Zhi; res.NormalLogo = Lm; res.NormalStack = Dm;
            if (L * 100 < (100 - LogoTolerancePercent) * Lm || L * 100 > (100 + LogoTolerancePercent) * Lm)
            {
                res.Reason = $"logo {L} 像素不是这个尺寸的标准大小 {Lm}(改了显示大小, 或 logo 不是圆形银行 logo), 字号不判"; return res;
            }

            // 8. 0
            var zs = new List<int>();
            foreach (var c in digits)
            {
                if (!(50 * c.H <= c.W * 100 && c.W * 100 <= 80 * c.H)) continue;
                if (!OneHole(labA, cw, c, out int hy, out int hh)) continue;
                if (hh * 2 >= c.H && Math.Abs(2 * hy + hh - c.H) * 100 <= 16 * c.H) zs.Add(c.H);
            }
            res.ZeroCount = zs.Count;
            if (zs.Count == 0) { res.Reason = "金额里没有 0, 字号不判"; return res; }
            int h0 = LowMedian(zs);
            res.ZeroHeight = h0;

            // 9. 判
            bool small = h0 + SmallPixels <= Zlo && h0 * 100 <= SmallPercent * Zlo;
            bool rel = (long)h0 * Dm * 100 <= (long)RelativePercent * Zlo * D;
            bool big = h0 >= Zhi + BigPixels && h0 * 100 >= BigPercent * Zhi;
            bool stackOk = Math.Abs(D - Dm) * 100 <= StackTolerancePercent * Dm
                           && (long)h0 * Dm * 100 >= (long)BigRelativePercent * Zhi * D;
            string zt = Zlo == Zhi ? Zlo.ToString() : $"{Zlo}~{Zhi}";
            if (small && rel)
            {
                res.Verdict = AmountSizeVerdict.Suspicious;
                res.Reason = $"可疑: 金额字号偏小, 金额里 0 高 {h0} 像素, 这个尺寸({W}x{H})的真图是 {zt} 像素" +
                             $"(logo {L} 是标准大小, 名字底到交易成功底 {D} 像素, 真图常见 {Dm})";
            }
            else if (big && stackOk)
            {
                res.Verdict = AmountSizeVerdict.Suspicious;
                res.Reason = $"可疑: 金额字号偏大, 金额里 0 高 {h0} 像素, 这个尺寸({W}x{H})的真图是 {zt} 像素" +
                             $"(logo {L} 是标准大小, 名字底到交易成功底 {D} 像素, 真图常见 {Dm})";
            }
            else
            {
                res.Verdict = AmountSizeVerdict.Ok;
                res.Reason = $"正常: 金额里 0 高 {h0} 像素, 这个尺寸({W}x{H})的真图是 {zt} 像素";
            }
            return res;
        }
    }
}
