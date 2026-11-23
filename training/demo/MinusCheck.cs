#nullable enable

using System;
using System.Collections.Generic;
using System.Linq;
using OpenCvSharp;

namespace Ssp
{
    public enum MinusVerdict
    {
        CannotDetermine = 0,   // 判不了, 走正常流程
        Ok = 1,
        Suspicious = 2,        // 负号偏长
    }

    public sealed class MinusResult
    {
        public MinusVerdict Verdict;
        public double BarWidth;      // 负号宽 / 数字中位宽
        public double DigitHeight;   // 数字中位高
        public double DigitAspect;   // 数字中位宽 / 中位高
        public int DigitCount;
        public bool MerchantPage;    // 左上角是 X 关闭图标 = 商家账单页, 字体不一样, 不判
        /// <summary>
        /// 蓝底转账页那道闸是否跑过。入参是单通道(已转好的灰度图)时它需要颜色, 跑不了, 这里为 false。
        /// 喂灰度是合法用法(省一次整帧转换), 但要知道自己少了一道闸: 实测约 0.5% 的图判定会变。
        /// </summary>
        public bool BlueGateRan;
        public bool Measured;        // 为 false 时上面几项无意义
        public double AmountY = -1;  // 金额行中心 / 图高(-1 = 没找到金额行)
        public bool ByStack;         // 金额行位置在范围外, 是按 账单详情 那一摞(名字 / 金额 / 交易成功 / 第一行)判的
        public double NextGap = -1;  // 负号右边下一个字离负号多远 / 数字中位宽(-1 = 没量到)
        public string Reason = "";
    }

    /// <summary>
    /// 白底账单详情页的**负号**字形检查: 负号宽 / 数字中位宽, 同一张图内部的比值, 不查任何表。
    /// 小数点那条在 <see cref="DotCheck"/>, 这里不管。
    ///
    /// 参照物(负号)是**恒定形状**: 不管什么机型、什么金额、哪个用户它都是同一个字形。
    /// 这是这条判据不用查表、不挑机型、不随改版失效的原因。
    ///
    /// 入参只读, 内部全部用 ROI 视图, 不复制整图, 不碰 System.Drawing。
    /// 唯一的整帧分配是 BGR 转灰度; 单通道入参时连这次也没有。
    /// 无静态可变状态, 可多线程调用。
    ///
    /// ★ 和 <see cref="DotCheck"/> 同时调用会把定位金额行那套活做两遍(耗时约翻倍)。
    ///   调用方自己转一次灰度再喂两个类可以省掉一部分, 但那样蓝底页那道闸就跑不了,
    ///   见 <see cref="MinusResult.BlueGateRan"/>。
    ///
    /// v2(2026-11-23): 量法和门槛没动, 只改"金额在哪一行、这页判不判"。
    ///   11-23 的假图(1179x2556 转到银行卡, -800.00, 负号是长横, 宽比 1.000)旧版返回 0, 两个原因:
    ///   1. 红色银行图标比数字还高, 被当成金额行。现在一行里深色像素过半是彩色的(max - min >= 60)就跳过,
    ///      金额是灰黑色的。灰度图入参没有颜色, 跳不了。
    ///   2. 金额行位置范围 [0.235, 0.280] 是 9 月拿当时的图定的, 现在的 账单详情 版式金额常在范围外
    ///      (这张 0.285; 本机 11 月安卓真图 900 张有 208 张因为这个不判)。范围不放宽: 0.28~0.30 有微信账单、
    ///      QQ 红包、银行提醒这类别家页面, 系统字体的负号本来就长。改成范围外的页面要是 账单详情 那一摞
    ///      (名字 / 金额 / 交易成功 / 第一行, 和 AmountYCheck 找的同一摞)才判, 并且就量那一摞的金额那一行。
    ///   服务器 11 月白图 195,078 张第一轮: 按那一摞新抓 33 张, 13 张是改过金额的 账单详情, 20 张是别家页面
    ///   (银行 app 收支详情 18、网商银行 "- ¥ 99.99" 1、没卡片的 1)。所以按那一摞判的再加两条, 范围里的不变:
    ///     a. 金额行左边要是 灰底白卡片(页边中性浅灰 245, 卡片里面 255; 收支详情 整页白; 右边有滚动条不看);
    ///     b. 负号右边下一个字离负号 &lt;= 0.5 个数字宽(真图最多 0.36, "- ¥ 99.99" 0.65 以上)。
    ///   training/minus_check.py 是一样的 Python 版(服务器批量用), 两边逐张逐项一致。
    /// </summary>
    public static class MinusCheck
    {
        public const double Threshold = 0.78;

        /// <summary>
        /// 负号偏窄的下界。换字体重打时负号往往偏窄, 高侧只抓偏宽的, 低侧补上这一半。
        /// 真图负号宽比中位 0.70, 0.625 在 p1 以下。
        /// </summary>
        public const double ThresholdLow = 0.625;

        public const double MinDigitHeight = 60;   // 数字低于此高度不判定; 设为 0 可关闭
        /// <summary>
        /// 金额行竖直位置(中心 / 图高)的可判区间 —— 用来只保留**支付宝账单详情页**。
        /// 银行 App 和微信的转账页金额更靠上(它们上面没有头像), 换个 App 就是换套字体,
        /// 判据在那些页面上必然报, 但那不是伪造。经理 2026-09-09 明确"只管支付宝的"。
        /// </summary>
        public const double AmountYLow = 0.235, AmountYHigh = 0.280;

        const int GrayDark = 140;                  // 定位金额行时的深色阈值

        /// <summary>v2: max(B,G,R) - min(B,G,R) >= 60 算彩色。金额 #333 和它的抗锯齿边不到 20, 红 / 蓝 / 绿银行图标 150 以上。</summary>
        public const int ColorSpread = 60;

        // v2 账单详情 那一摞, 和 AmountYCheck 一样的数
        const int StInk = 200;        // min(B, G, R) < 200 算墨
        const int StDark = 160;       // 金额要深色: min < 160
        const int StNeutral = 40;     // 中性: max - min < 40
        const int StTextDark = 110;   // 名字 / 交易成功 的深灰字: min < 110 且中性

        // v2 按那一摞判的两条: 灰底白卡片、负号后面不隔太开
        const int CardBgLo = 236, CardBgHi = 250;   // 左页边 [0.4%W, 1.8%W) 的底色: 下中位 min >= 236、max <= 250(支付宝 245)
        const int CardBgNeutral = 6;                // 页边是中性灰: 两个下中位差 <= 6
        const int CardWhite = 251;                  // 卡片里面 [5%W, 10%W): 下中位 min >= 251(支付宝 255)
        const int CardStep = 4;                     // 卡片里面要比页边亮 >= 4
        const double NextGapMax = 0.5;              // 负号右边下一个字的空隙 <= 0.5 个数字宽

        public const int MaxComponents = 20_000;   // 上限保护, 见 AmountRows

        struct Comp
        {
            public int X, Y, W, H, Area;
        }

        /// <summary>
        /// 左上角的图标是不是近正方形。是的话按**商家账单页**处理(左上角 X 关闭图标),
        /// 不是账单详情页(左上角 &lt; 返回箭头, 高宽比约 1.7)。
        ///
        /// ★ 这两种页的金额字体不一样, 商家账单页的负号天生更宽, 不跳过就会大量误报。
        ///   跳过的代价是约 0.28% 的图不判。
        /// </summary>
        static bool IsMerchantPage(Mat gray)
        {
            int W = gray.Width, H = gray.Height;
            int cw = (int)(W * 0.13), ch = (int)(H * 0.12);
            if (cw < 16 || ch < 16) return false;
            using var corner = new Mat(gray, new Rect(0, 0, cw, ch));
            using var dark = new Mat();
            Cv2.Threshold(corner, dark, 169, 255, ThresholdTypes.BinaryInv);
            using var labels = new Mat();
            using var stats = new Mat();
            using var cent = new Mat();
            int n = Cv2.ConnectedComponentsWithStats(dark, labels, stats, cent,
                                                     PixelConnectivity.Connectivity8, MatType.CV_32S);
            int bestY = -1, bw = 0, bh = 0;
            for (int i = 1; i < n; i++)
            {
                int a = stats.At<int>(i, (int)ConnectedComponentsTypes.Area);
                int w = stats.At<int>(i, (int)ConnectedComponentsTypes.Width);
                int h = stats.At<int>(i, (int)ConnectedComponentsTypes.Height);
                if (a < 100 || h < 25 || h > 80 || w < 15 || w > 80) continue;
                int y = stats.At<int>(i, (int)ConnectedComponentsTypes.Top);
                if (y > bestY) { bestY = y; bw = w; bh = h; }   // 取最靠下的
            }
            if (bestY < 0 || bw == 0) return false;
            double ar = bh / (double)bw;
            // ★ 带宽实测定下来的。按图标长宽比分桶看 3,499 张被闸掉的图:
            //     0.85~0.97   501 张   负号报警  0.4%   bar 中位 0.7075  <- 详情页行为
            //     0.97~0.99   155 张             39.4%            0.7297
            //     0.99~1.01 1,604 张             87.6%            1.0238  <- 真正的叉号页
            //     1.01~1.03   239 张             38.9%            0.7209
            //     1.03~1.07   336 张             14.6%            0.7021
            //     1.07~1.15   663 张              2.0%            0.7111  <- 详情页行为
            //   对照详情页 697,528 张 报警 0.13% bar 中位 0.7045。
            //   两端那批已经调原图看过, 全是普通详情页(顶部有通知横幅或状态栏图标,
            //   角上那块被误认成关闭图标), 数值和真图无法区分。
            //   收窄到 0.97~1.03 后覆盖代价从 0.50% 降到 0.28%, 负号报出 13.29 -> 14.18/万。
            return ar >= 0.97 && ar <= 1.03;      // 近正方形 = X 关闭图标
        }

        /// <param name="image">
        /// 8 位或 16 位图, 1 / 3 / 4 通道均可; 16 位会先降成 8 位。
        /// 位深或通道数不支持时返回 CannotDetermine, **不抛异常**。
        /// ★ 多通道必须是 **BGR(A)** 序(Cv2.ImRead / ImDecode 就是)。Mat 不携带通道序信息,
        ///   喂 RGB 不报错也不抛异常, 只会让结果悄悄漂 —— 实测约 2% 的图判定不同。
        /// 传进来的 Mat 不会被修改, 也不会被释放。
        /// </param>
        public static MinusResult Check(Mat image)
        {
            if (image == null) throw new ArgumentNullException(nameof(image));

            var res = new MinusResult { Verdict = MinusVerdict.CannotDetermine };
            if (image.Empty()) { res.Reason = "图为空"; return res; }

            // 这两种是数据问题不是编程错误, 批量跑图时返回"不判"而不是中断流程
            int cn = image.Channels();
            if (cn != 1 && cn != 3 && cn != 4)
            { res.Reason = $"不支持 {cn} 通道, 不判"; return res; }
            bool is8 = image.Depth() == MatType.CV_8U;
            if (!is8 && image.Depth() != MatType.CV_16U)
            { res.Reason = "位深不是 8 位或 16 位, 不判"; return res; }
            if (image.Width < 16 || image.Height < 16) { res.Reason = "图太小"; return res; }

            // 单通道 8 位时直接用入参, 不复制也不释放; 其余情况才转换出自己的图
            Mat? owned8 = null;
            Mat? owned = null;
            try
            {
                // 16 位按 1/256 降到 8 位。真实图池里约 3% 是 16 位 PNG, 标定时读图也是降位读的,
                // 所以这里必须降位, 不能跳过更不能抛异常。与 OpenCV 自己的降位差最多 1 个灰阶。
                Mat src = image;
                if (!is8)
                {
                    owned8 = new Mat();
                    image.ConvertTo(owned8, MatType.CV_8U, 1.0 / 256.0);
                    src = owned8;
                }

                // 蓝底转账页金额不带符号, 不处理
                // ★ 必须排在降位之后: 这里用的是 8 位绝对阈值, 16 位上会失效
                res.BlueGateRan = cn >= 3;
                if (res.BlueGateRan && IsBluePage(src))
                { res.Reason = "蓝底转账页, 金额不带负号"; return res; }

                Mat gray;
                if (cn == 1) gray = src;
                else
                {
                    owned = new Mat();
                    Cv2.CvtColor(src, owned,
                        cn == 4 ? ColorConversionCodes.BGRA2GRAY : ColorConversionCodes.BGR2GRAY);
                    gray = owned;
                }
                    if (IsMerchantPage(gray))
                {
                    res.MerchantPage = true;
                    res.Reason = "商家账单页(左上角是关闭图标), 金额字体和详情页不一样, 不判";
                    return res;
                }
                return Check(gray, cn >= 3 ? src : null, src, res);
            }
            finally { owned?.Dispose(); owned8?.Dispose(); }
        }

        /// <param name="color">8 位 BGR(A), 用来跳过彩色行; 灰度入参时为 null(跳不了)</param>
        /// <param name="src">8 位 1 / 3 / 4 通道原图, 找 账单详情 那一摞用</param>
        static MinusResult Check(Mat gray, Mat? color, Mat src, MinusResult res)
        {
            int W = gray.Width, H = gray.Height;

            // ★ 页型闸: 只判**支付宝账单详情页**。
            //   经理 2026-09-09: "微信的不算" "银行APP的我们也先不管" "只管支付宝的"。
            //   支付宝在金额上方有个头像把金额往下顶, 银行 App 和微信没有, 金额更靠上,
            //   所以金额行的竖直位置就能分开。左上角图标分不开 —— 这几家都是 `<` 返回箭头。
            //   699,741 张实测各段报出率:
            //       <0.20  2.85%   0.20~0.22 2.36%   0.22~0.235 0.30%
            //       0.235~0.245 0.08%   0.245~0.28 0.06%   >0.28 9.64%
            //   别家页面的报出率是支付宝页的 14 倍。取 [0.235,0.280] 覆盖 93.7%。
            // ★ v2: 范围外(或者没找到)的, 页面要是 账单详情 那一摞才判, 只在那一摞金额那条行带里重找金额行。
            //   本机 11 月安卓真图 900 张, 旧版 208 张因为位置不判; 0.28~0.30 那几张别家页面(微信账单、QQ 红包、
            //   银行提醒, 负号宽比 0.85~1.09)对不上那一摞, 还是不判。
            //   那一摞还要左边是灰底白卡片(银行 app 的 收支详情 也是居中一摞, 但整页白)。
            var rows = AmountRows(gray);
            var box = rows == null ? null : PickRow(rows, gray, color, null);
            double amtY = box == null ? -1 : ((box.Value.Top + box.Value.Bottom) / 2.0) / H;
            bool inWindow = box != null && amtY >= AmountYLow && amtY <= AmountYHigh;
            (int A, int B)? stack = null;
            bool card = false;
            if (!inWindow)
            {
                stack = FindStack(src);
                card = stack != null && CardOk(src, stack.Value);
                var box2 = (rows != null && card) ? PickRow(rows, gray, color, stack) : null;
                if (box2 != null)
                {
                    box = box2;
                    amtY = ((box.Value.Top + box.Value.Bottom) / 2.0) / H;
                    inWindow = true;
                    res.ByStack = true;
                }
            }
            if (box != null) res.AmountY = amtY;
            if (!inWindow)
            {
                if (box == null && stack == null) res.Reason = "定位不到金额行";
                else if (stack == null)
                    res.Reason = $"金额行位置 {amtY:F3} 不在支付宝账单详情页的范围内, 也不是账单详情那种排版, 不判";
                else if (!card) res.Reason = "那一摞左边不是账单详情的灰底白卡片(像银行 app 的收支详情), 不判";
                else res.Reason = "账单详情那一摞的金额那一行里找不到金额";
                return res;
            }
            int bx0 = box!.Value.Left, by0 = box.Value.Top;
            int bx1 = box.Value.Right, by1 = box.Value.Bottom;


            // 行内重新取块, 不设高度下限: 定位阶段的高度过滤会把负号滤掉。
            // 左侧外扩较多, 因为定位框只覆盖数字, 负号落在框外。
            int pad = Math.Max(2, (int)((by1 - by0) * 0.15));
            int padx = Math.Max(pad, (int)((bx1 - bx0) * 0.30));
            int cx0 = Math.Max(0, bx0 - padx), cy0 = Math.Max(0, by0 - pad);
            int cx1 = Math.Min(W, bx1 + pad), cy1 = Math.Min(H, by1 + pad);
            int cw = cx1 - cx0, ch = cy1 - cy0;
            if (cw < 8 || ch < 8) { res.Reason = "金额行裁出来太小"; return res; }

            // ROI 是视图, 不复制
            using var sub = new Mat(gray, new Rect(cx0, cy0, cw, ch));
            using var fg = new Mat();
            // BinaryInv 得到 src <= otsu 的前景, 与手写版的判据一致
            Cv2.Threshold(sub, fg, 0, 255, ThresholdTypes.BinaryInv | ThresholdTypes.Otsu);

            // 前景过半说明极性相反, 取反; 阈值为 127/255
            long on = Cv2.CountNonZero(fg);
            if (255L * on > 127L * ch * cw) Cv2.BitwiseNot(fg, fg);

            var glyphs = Label(fg, minArea: 6);
            if (glyphs.Count < 4) { res.Reason = "块数不够"; return res; }

            var hs = glyphs.Select(g => g.H).OrderBy(v => v).ToList();
            double medH = hs[hs.Count / 2];
            if (medH < 20) { res.Reason = "字太小"; return res; }

            var digits = glyphs.Where(g => g.H > 0.75 * medH && g.W < 1.5 * g.H).ToList();
            var bars = glyphs.Where(g => g.W >= 1.5 * g.H && g.H <= 0.45 * medH).ToList();
            if (digits.Count < 4) { res.Reason = "数字不够 4 个"; return res; }
            if (bars.Count == 0) { res.Reason = "没有负号"; return res; }

            // ★ 贴着切块左右边缘的块是**被切断的**, 尺寸不可信, 先剔掉。
            //   实测三张 -499.99 的首块 X=0、高只有其余的 0.857, 会被下面的 ¥ 判据误伤;
            //   真正的 ¥ 和真图首字都离边缘很远。不剔掉还会让 n_digit 多算一位。
            digits = digits.Where(g => g.X > 0 && g.X + g.W < cw).ToList();
            if (digits.Count < 4) { res.Reason = "去掉贴边的块之后数字不够"; return res; }

            // ★ 把 ¥ 从数字里剔出去。留着它会把 mw 拉宽, 进而压低负号宽比 —— 造成漏判。
            //   ¥ 和数字**一样高**, 所以按高度判会失效; 而且它不止一种字形, 要三选一:
            //     又宽又稀(宽比 1.41~1.62) / 明显偏矮(0.901) / 后面留大空(1.021)
            //   对照真图首字: 宽比 0.55~1.00, 高比 0.98~1.00, 间隔 0.23~0.57, 三条都不沾。
            digits = digits.OrderBy(g => g.X).ToList();
            if (digits.Count >= 5)
            {
                var rest = digits.Skip(1).ToList();
                double restW = Median(rest.Select(g => (double)g.W));
                double restH = Median(rest.Select(g => (double)g.H));
                double restFill = Median(rest.Select(g => g.Area / (double)(g.W * g.H)));
                var d0 = digits[0];
                double f0 = d0.Area / (double)(d0.W * d0.H);
                if (restW > 0 && restH > 0 && restFill > 0)
                {
                    double gap0 = (rest[0].X - (d0.X + d0.W)) / restW;
                    bool wideSparse = d0.W > 1.25 * restW && f0 < 0.85 * restFill;
                    bool shortGlyph = d0.H < 0.95 * restH;
                    // 宽度条件防误伤: 金额如 -1.50 首字后面就是小数点, 间隔天生大,
                    // 但那种情况首字是窄的 "1"
                    bool wideGap = gap0 > 0.85 && d0.W > 0.95 * restW;
                    if (wideSparse || shortGlyph || wideGap) digits = rest;
                }
            }
            if (digits.Count < 4) { res.Reason = "去掉 ¥ 之后数字不够"; return res; }

            // 有效性检查: 金额行的数字高度基本一致, 二维码等区域不满足
            double dhMean = digits.Average(g => (double)g.H);
            double dhStd = Std(digits.Select(g => (double)g.H));
            if (dhStd / dhMean > 0.08) { res.Reason = "数字高度不齐, 不像一行数字"; return res; }
            double dwMean = digits.Average(g => (double)g.W);
            double dwStd = Std(digits.Select(g => (double)g.W));
            if (dwStd / dwMean > 0.30) { res.Reason = "数字宽度差太多"; return res; }

            double mw = Median(digits.Select(g => (double)g.W));
            double mh = Median(digits.Select(g => (double)g.H));
            double ar = mw / mh;
            if (ar < 0.45 || ar > 0.75) { res.Reason = "数字宽高比不对"; return res; }

            // 排序取全序: 连通域的返回顺序依实现而定(cv2 按 2x2 块光栅序), 并列时不能靠它决定
            var bar = bars.OrderBy(g => g.X).ThenBy(g => g.Y).ThenBy(g => g.W).First();
            res.Measured = true;
            res.BarWidth = bar.W / mw;
            res.DigitHeight = mh;
            res.DigitAspect = ar;
            res.DigitCount = digits.Count;

            // v2: 负号右边下一个字(高 >= 0.5 中位高, 不管是不是数字)离负号多远。
            //     不能用上面剔过 ¥ 的数字: -2,000.00 的 "2" 后面是逗号, 会被当成 ¥ 剔掉
            var nxt = glyphs.Where(g => g.X > bar.X && 2 * g.H >= medH)
                            .OrderBy(g => g.X).ThenBy(g => g.Y).ThenBy(g => g.W).Take(1).ToList();
            int gapPx = nxt.Count > 0 ? nxt[0].X - (bar.X + bar.W) : 0;
            if (nxt.Count > 0) res.NextGap = gapPx / mw;

            if (mh < MinDigitHeight)
            {
                res.Verdict = MinusVerdict.CannotDetermine;
                res.Reason = $"数字高 {mh:F0} < {MinDigitHeight}, 判不准所以不判";
                return res;
            }

            // v2: 按那一摞判的, 负号后面隔得太开(网商银行 "- ¥ 99.99" 一类)不判
            if (res.ByStack && !(nxt.Count > 0 && gapPx <= NextGapMax * mw))
            {
                res.Verdict = MinusVerdict.CannotDetermine;
                res.Reason = "负号和后面的字隔得太开(像 - ¥ 99.99 这种别家页面), 不判";
                return res;
            }

            // 保持已上线的高侧阈值 0.78 不动, 低侧 0.625 是纯增量, 不会丢掉现在能抓的。
            if (res.BarWidth >= Threshold || res.BarWidth < ThresholdLow)
            {
                res.Verdict = MinusVerdict.Suspicious;
                res.Reason = $"负号宽比 {res.BarWidth:F4} (正常 {ThresholdLow}~{Threshold})";
            }
            else
            {
                res.Verdict = MinusVerdict.Ok;
                res.Reason = $"负号宽比 {res.BarWidth:F4}";
            }
            return res;
        }

        // 上三分之一的通道均值判断蓝底; Mean 收 ROI 视图, 不复制
        static bool IsBluePage(Mat bgr)
        {
            int h3 = Math.Max(1, bgr.Height / 3);
            using var top = new Mat(bgr, new Rect(0, 0, bgr.Width, h3));
            var m = Cv2.Mean(top);            // BGR 顺序: Val0=B, Val1=G, Val2=R
            return m.Val0 > m.Val2 + 25 && m.Val0 > m.Val1 + 15;
        }

        // 在图像 8%~55% 高度范围内, 深色块按竖直重叠聚成行; 返回 null = 找不到 / 块太多
        static List<List<Comp>>? AmountRows(Mat gray)
        {
            int W = gray.Width, H = gray.Height;
            int y0b = (int)(H * 0.08), y1b = (int)(H * 0.55);
            int bh = y1b - y0b;
            if (bh < 8) return null;

            using var band = new Mat(gray, new Rect(0, y0b, W, bh));   // 视图
            using var dark = new Mat();
            // 手写版判据是 gray < 140, 即 <= 139; BinaryInv 的判据是 src <= thresh
            Cv2.Threshold(band, dark, GrayDark - 1, 255, ThresholdTypes.BinaryInv);

            var all = Label(dark, minArea: 20);
            var comps = new List<Comp>();
            foreach (var c in all)
            {
                // 此高度过滤会滤掉负号, 所以后面要在行内重取
                if (c.H < 0.02 * H || c.H > 0.22 * H || c.W > 0.5 * W) continue;
                comps.Add(new Comp { X = c.X, Y = c.Y + y0b, W = c.W, H = c.H, Area = c.Area });
            }
            if (comps.Count == 0) return null;

            // 上限保护: 下面的行聚类最坏为 O(N^2)
            if (comps.Count > MaxComponents) return null;

            // 按纵向重叠聚类成行; 每行上下界增量维护
            var rows = new List<List<Comp>>();
            var bounds = new List<(int Y0, int Y1)>();
            foreach (var c in comps.OrderBy(k => k.Y).ThenBy(k => k.X))
            {
                bool placed = false;
                for (int i = 0; i < rows.Count; i++)
                {
                    int ry0 = bounds[i].Y0, ry1 = bounds[i].Y1;
                    if (Math.Min(c.Y + c.H, ry1) - Math.Max(c.Y, ry0)
                        >= 0.5 * Math.Min(c.H, ry1 - ry0))
                    {
                        rows[i].Add(c);
                        bounds[i] = (Math.Min(ry0, c.Y), Math.Max(ry1, c.Y + c.H));
                        placed = true; break;
                    }
                }
                if (!placed)
                {
                    rows.Add(new List<Comp> { c });
                    bounds.Add((c.Y, c.Y + c.H));
                }
            }
            return rows;
        }

        /// <summary>
        /// 取中位高最高的一行当金额行。
        /// color 不为 null 时跳过彩色行(v2: 银行图标); band 不为 null 时只看上下中点落在 [band.A, band.B) 里的行
        /// (v2: 账单详情 那一摞的金额行带)。
        /// </summary>
        static Rect? PickRow(List<List<Comp>> rows, Mat gray, Mat? color, (int A, int B)? band)
        {
            int W = gray.Width;
            List<Comp>? best = null; double bestMed = -1;
            foreach (var r in rows)
            {
                if (r.Count < 2) continue;
                int x0 = r.Min(k => k.X), x1 = r.Max(k => k.X + k.W);
                if (x1 - x0 < 0.1 * W) continue;             // 太窄的一行不是金额
                int y0 = r.Min(k => k.Y), y1 = r.Max(k => k.Y + k.H);
                if (band != null && !(2 * band.Value.A <= y0 + y1 && y0 + y1 < 2 * band.Value.B)) continue;
                var hh = r.Select(k => k.H).OrderBy(v => v).ToList();
                double med = hh[r.Count / 2];
                if (med > bestMed)
                {
                    if (color != null && RowColored(color, gray, new Rect(x0, y0, x1 - x0, y1 - y0))) continue;
                    bestMed = med; best = r;
                }
            }
            if (best == null) return null;
            return Rect.FromLTRB(best.Min(k => k.X), best.Min(k => k.Y),
                                 best.Max(k => k.X + k.W), best.Max(k => k.Y + k.H));
        }

        /// <summary>v2: 这块里深色(灰度 &lt;= 139)像素中彩色(max - min &gt;= ColorSpread)的过半 -> true。只读 ROI 视图。</summary>
        static bool RowColored(Mat color, Mat gray, Rect rc)
        {
            using var g = new Mat(gray, rc);
            using var c = new Mat(color, rc);
            using var dark = new Mat();
            Cv2.Threshold(g, dark, GrayDark - 1, 255, ThresholdTypes.BinaryInv);
            int nDark = Cv2.CountNonZero(dark);
            var ch = Cv2.Split(c);
            try
            {
                using var mx = new Mat();
                using var mn = new Mat();
                Cv2.Max(ch[0], ch[1], mx); Cv2.Max(mx, ch[2], mx);
                Cv2.Min(ch[0], ch[1], mn); Cv2.Min(mn, ch[2], mn);
                using var sp = new Mat();
                Cv2.Subtract(mx, mn, sp);
                using var col = new Mat();
                Cv2.Threshold(sp, col, ColorSpread - 1, 255, ThresholdTypes.Binary);   // sp >= ColorSpread
                Cv2.BitwiseAnd(col, dark, col);
                long nCol = Cv2.CountNonZero(col);
                return nCol * 2 > nDark;
            }
            finally { foreach (var m in ch) m.Dispose(); }
        }

        /// <summary>一维 bool -> [起, 止) 连续为真的段</summary>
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

        /// <summary>
        /// v2: 账单详情 那一摞 名字 / 金额 / 交易成功 / 第一行, 返回金额那条行带 [A, B) 或 null。
        /// 和 AmountYCheck 第 1~3 步一样(整屏竖截图; 墨 = min(B,G,R) &lt; 200; 行带; 金额居中、高 0.040W~0.095W、
        /// 深色中性; 名字、交易成功居中, 交易成功宽 &lt;= 0.5W, 下一行从 0.12W 以内起; 金额高 >= 1.3 倍交易成功),
        /// 再加 名字、交易成功 要是深灰字(min &lt; 110 且中性的像素 >= 行高平方 / 16)。不看名字高矮。
        /// src: 8 位 1 / 3 / 4 通道; 灰度时 min = max = 灰度。
        /// </summary>
        static (int A, int B)? FindStack(Mat src)
        {
            int W = src.Width, H = src.Height;
            if (W < 300 || H * 10 < 16 * W) return null;
            int yz = H * 60 / 100;
            int xa = W * 4 / 100, xz = W * 96 / 100;
            int cn = src.Channels();
            var mn = new byte[(long)W * yz];
            var mx = new byte[(long)W * yz];
            var line = new byte[W * cn];
            for (int y = 0; y < yz; y++)
            {
                System.Runtime.InteropServices.Marshal.Copy(src.Ptr(y), line, 0, line.Length);
                long o = (long)y * W;
                for (int x = 0; x < W; x++)
                {
                    if (cn == 1) { mn[o + x] = line[x]; mx[o + x] = line[x]; continue; }
                    int p = x * cn;
                    byte b = line[p], g = line[p + 1], r = line[p + 2];
                    mn[o + x] = Math.Min(b, Math.Min(g, r));
                    mx[o + x] = Math.Max(b, Math.Max(g, r));
                }
            }
            bool InkAt(int y, int x) => mn[(long)y * W + x] < StInk;

            var rowOn = new bool[yz];
            for (int y = 0; y < yz; y++)
            {
                int cnt = 0;
                for (int x = xa; x < xz; x++) if (InkAt(y, x)) cnt++;
                rowOn[y] = cnt >= 2;
            }
            int gapMax = Math.Max(2, W / 250);
            var bands = new List<(int A, int B)>();
            foreach (var (a, b) in Runs(rowOn))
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
            int DarkText((int A, int B, int X0, int X1) t)
            {
                int c = 0;
                for (int y = t.A; y < t.B; y++)
                    for (int x = t.X0; x < t.X1; x++)
                    {
                        long k = (long)y * W + x;
                        if (mn[k] < StTextDark && mx[k] - mn[k] < StNeutral) c++;
                    }
                return c;
            }

            for (int i = 0; i < B.Count; i++)
            {
                var t = B[i];
                int h = t.B - t.A;
                if (!Centered(t) || !(40 * W <= h * 1000 && h * 1000 <= 95 * W) || (t.X1 - t.X0) * 2 < 3 * h) continue;
                int dark = 0, neu = 0;
                for (int y = t.A; y < t.B; y++)
                    for (int x = t.X0; x < t.X1; x++)
                    {
                        long k = (long)y * W + x;
                        if (mn[k] < StDark)
                        {
                            dark++;
                            if (mx[k] - mn[k] < StNeutral) neu++;
                        }
                    }
                if (dark == 0 || neu * 5 < dark * 4) continue;
                if (i < 1 || i + 2 >= B.Count) continue;
                var nm = B[i - 1]; var st = B[i + 1]; var row = B[i + 2];
                if (!(Centered(nm) && Centered(st)) || (st.X1 - st.X0) * 2 > W || row.X0 * 100 > 12 * W) continue;
                int sh = st.B - st.A, nh = nm.B - nm.A;
                if (h * 10 < 13 * sh) continue;
                if (DarkText(nm) * 16 < nh * nh || DarkText(st) * 16 < sh * sh) continue;
                return (t.A, t.B);
            }
            return null;
        }

        /// <summary>
        /// v2: 那一摞的金额行带 [A, B) 左边是不是 灰底白卡片: 左页边 [0.4%W, 1.8%W) 中性浅灰(支付宝 245),
        /// 卡片里面 [5%W, 10%W) 白(255)。都用 min(B,G,R) / max(B,G,R) 的下中位数。
        /// 只看左边: 安卓截图右边常有滚动条(本机 6 张右页边被滚动条盖住, 183~229)。
        /// 银行 app 的 收支详情 整页白, 没有卡片 -> false。src: 8 位 1 / 3 / 4 通道; 灰度时 min = max = 灰度。只读。
        /// </summary>
        static bool CardOk(Mat src, (int A, int B) band)
        {
            int W = src.Width, cn = src.Channels();
            int a = band.A, b = band.B;
            if (b <= a) return false;
            int m0 = W * 4 / 1000, m1 = W * 18 / 1000;
            int i0 = W * 5 / 100, i1 = W * 10 / 100;
            if (m1 <= m0 || i1 <= i0) return false;
            // 两条竖条: 左页边记 min 和 max 的直方图, 卡片里面记 min 的直方图
            var bgMin = new long[256];
            var bgMax = new long[256];
            var inMin = new long[256];
            var line = new byte[i1 * cn];          // 每行只读到 0.10W
            for (int y = a; y < b; y++)
            {
                System.Runtime.InteropServices.Marshal.Copy(src.Ptr(y), line, 0, line.Length);
                for (int x = m0; x < i1; x++)
                {
                    bool inBg = x < m1, inIn = x >= i0;
                    if (!inBg && !inIn) continue;
                    int lo, hi;
                    if (cn == 1) { lo = hi = line[x]; }
                    else
                    {
                        int p = x * cn;
                        byte bb = line[p], gg = line[p + 1], rr = line[p + 2];
                        lo = Math.Min(bb, Math.Min(gg, rr));
                        hi = Math.Max(bb, Math.Max(gg, rr));
                    }
                    if (inBg) { bgMin[lo]++; bgMax[hi]++; }
                    if (inIn) inMin[lo]++;
                }
            }
            int bgLo = LowMed(bgMin), bgHi = LowMed(bgMax), inner = LowMed(inMin);
            if (!(CardBgLo <= bgLo && bgHi <= CardBgHi && bgHi - bgLo <= CardBgNeutral)) return false;
            return inner >= CardWhite && inner - bgHi >= CardStep;
        }

        /// <summary>直方图的下中位数(第 (n+1)/2 小的值), 和 Python 的 _lowmed 一样</summary>
        static int LowMed(long[] h)
        {
            long n = 0;
            for (int v = 0; v < 256; v++) n += h[v];
            long need = (n + 1) / 2, c = 0;
            for (int v = 0; v < 256; v++) { c += h[v]; if (c >= need) return v; }
            return 255;
        }

        // 8 连通标记; 非零算前景, 与手写版的 fg 口径一致
        static List<Comp> Label(Mat bin, int minArea)
        {
            using var labels = new Mat();
            using var stats = new Mat();
            using var centroids = new Mat();
            int n = Cv2.ConnectedComponentsWithStats(bin, labels, stats, centroids,
                                                     PixelConnectivity.Connectivity8, MatType.CV_32S);
            var outp = new List<Comp>(Math.Max(0, n - 1));
            for (int i = 1; i < n; i++)      // 0 是背景
            {
                int area = stats.At<int>(i, (int)ConnectedComponentsTypes.Area);
                // 这句不能省: OpenCV 自己不做面积过滤。实测 600 个金额裁块里有 4 个(0.7%)
                // 会多出最多 53 个碎块, 它们会把 medH 带偏, 进而搞乱数字和横条的分类。
                if (area < minArea) continue;
                outp.Add(new Comp
                {
                    X = stats.At<int>(i, (int)ConnectedComponentsTypes.Left),
                    Y = stats.At<int>(i, (int)ConnectedComponentsTypes.Top),
                    W = stats.At<int>(i, (int)ConnectedComponentsTypes.Width),
                    H = stats.At<int>(i, (int)ConnectedComponentsTypes.Height),
                    Area = area,
                });
            }
            return outp;
        }

        // 偶数个时取中间两个的平均
        static double Median(IEnumerable<double> xs)
        {
            var v = xs.OrderBy(k => k).ToList();
            if (v.Count == 0) return 0;
            return v.Count % 2 == 1 ? v[v.Count / 2]
                                    : (v[v.Count / 2 - 1] + v[v.Count / 2]) / 2.0;
        }

        // 总体标准差
        static double Std(IEnumerable<double> xs)
        {
            var v = xs.ToList(); if (v.Count == 0) return 0;
            double m = v.Average();
            return Math.Sqrt(v.Sum(k => (k - m) * (k - m)) / v.Count);
        }
    }
}
