#nullable enable

using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using OpenCvSharp;

namespace Ssp
{
    public enum NotchGapVerdict
    {
        CannotDetermine = 0,   // 判不了(没有 为您推荐 气泡、图被缩小过、差在测量误差以内、拼音页), 走正常流程
        Ok = 1,                // 真图
        Suspicious = 2,        // 假图: 为您推荐 气泡的小尖角离 请选择 太远(气泡整个往下挪了)
    }

    public sealed class NotchGapResult
    {
        public NotchGapVerdict Verdict;
        public bool Measured;            // 量到了 标签 那一行下面的气泡和尖角, 下面几项才有意义
        public double Gap;               // 请选择 字底到尖角顶, 像素(亚像素)
        public double GapToWidth;        // Gap / 页面宽
        public double ArrowToApex;       // > 箭头中心到尖角顶, 像素
        public double ArrowToApexPerNotch;   // ArrowToApex / 尖角高
        public double ArrowToApexToWidth;    // ArrowToApex / 页面宽
        public double NotchHeight;       // 尖角高(尖角顶到气泡顶), 像素
        public double Apex;              // 尖角顶的 y(连续坐标: 第 y 行占 [y, y+1))
        public double BubbleTop;         // 气泡顶的 y
        public double ArrowCentre;       // > 箭头中心的 y
        public int TextBottom;           // 请选择 墨迹最后一行
        public double Slope;             // 尖角每行加宽多少像素(45 度 = 2)
        public double Residual;          // 直线拟合最大残差
        public double Background;        // 字下面的底色
        public double BubbleGray;        // 气泡的颜色
        public bool PitchMeasured;       // 量到了行距(上一行的 &gt; 箭头), 下面两项才有意义
        public double Pitch;             // 行距: 上一行(账单分类)&gt; 箭头中心到 标签 &gt; 箭头中心, 像素
        public double TopToPitch;        // (气泡顶 - 标签 &gt; 箭头中心) / 行距
        public double ArrowDirt;         // 标签 &gt; 箭头左右两条空白里比底色暗的像素占比(&gt; ArrowDirtMax 就不量, 见 ArrowDirtMax)
        public double PrevArrowDirt = -1;    // 上一行 &gt; 箭头的同一个占比(-1 = 没量上一行); &gt; ArrowDirtMax 就不用行距
        public int RowY, RowHeight, TextLeft, TextRight, ArrowRight;
        public int Candidates;           // 量到的行数(一般 1)
        public bool PinyinChecked;       // 跑过拼音检查(只在要判可疑时才跑)
        public bool Pinyin;
        public string Reason = "";
    }

    /// <summary>
    /// 账单详情页 账单管理 里 "标签  请选择 &gt;" 下面 "为您推荐" 浅灰气泡顶上朝上的小尖角, 离 请选择 多远
    /// (经理 2026-12-04: 进财那批新假图, "真图箭头是很靠近上面的字, 假图与上面的字有距离")。
    /// 这批假图 111(ArrowGapCheck, 请选择 和 &gt; 横着的间距)已经改对了, 只剩这里: 尖角一样大, 整个气泡往下挪了 6~7 像素(1200 宽)。
    ///
    /// 量两样, 单位都按页面宽和尖角高:
    ///   1. 字底到尖角顶: 请选择 墨迹最后一行的下边 到 尖角顶。
    ///   2. 箭头中心到尖角顶: 右边 &gt; 箭头(图标)按墨迹深浅加权的行中心 到 尖角顶。
    /// ★ 只量第 1 条会误判: 真图换了字体(毛笔字、手写体、粗体、小字号), 请选择 的墨迹底跟着变高,
    ///   服务器 12-04 普查里 111 正常、第 1 条又大的, 多数是这种真图(比如 1264x2800 有 10 张 15 像素)。
    ///   箭头是图标, 换字体不变, 所以加第 2 条: 换字体只动第 1 条; 字放大时第 1 条变小、第 2 条变大;
    ///   只有气泡整个往下挪(造假)两条一起变大。
    /// ★ 第 2 条按尖角高和按页面宽都要大: 有张真图字号调小, 尖角也跟着小了(箭头没变), 按尖角高算过线, 按页面宽算正常。
    ///
    /// 判可疑 = 三条同时过线(再量短一点也还过线):
    ///   (字底到尖角 - 1 像素) / 页面宽 &gt;= 0.0105
    ///   (箭头中心到尖角 - 0.5 像素) / 尖角高 &gt;= 0.74
    ///   (箭头中心到尖角 - 0.5 像素) / 页面宽 &gt;= 0.0235
    ///   2026-12-16 起: 尖角边很直(拟合残差 &lt;= CleanResidMax)时第一条放宽到 &gt;= GapWidthMinClean(0.009)。
    ///   (1080x2388 安卓假图 CH2132916850881904640 字底到尖角 0.0098 W 差一点没过 0.0105, 判了 0; 箭头那两条 0.79 / 0.025 远超真图。
    ///    两半普查真图多判 0 张、111 老假图 221 张变 500 多张; 本机真图压缩缩放 22 万种 0 张, 压坏的尖角残差都 &gt;= 0.83。)
    ///   2026-12-18 起: 放宽那段要尖角是支付宝原样画的: 残差 &lt;= CleanResidMax(0.3, 原来 0.6)并且 |每行加宽 - 2| &lt;= CleanSlopeTol(0.01)。
    ///   (服务器普查: 1408x3104 安卓真图 5 张字底到尖角 0.0090~0.0098 W, 箭头两条也差一点过线, 最近一张只差 0.1 像素;
    ///    它们残差 0.40~0.88、每行加宽 2.020 / 1.994 / 2.085 / 2.031 / 2.035。放宽那段的老假图 266 张残差 0~0.07、
    ///    每行加宽 1.997~2.002, 一张不少; 12-16 假图截图(缩放过)0.13 / 1.994。)
    ///
    /// 服务器 2026-12-04 普查(11-04~11-20 白图随机 425,984 张, 量到 122,756 张):
    ///   随机真图: 字底到尖角最大 0.0093 W; 箭头中心到尖角最大 0.724 个尖角高、0.0243 W。
    ///   判可疑 101 张: 99 张是 111 已经抓到的老造假工具图, 2 张 111 正常的(851x1848、864x2016, 只出现一次的怪尺寸, 缩放糊过)。
    ///   经理 12-03 的进财假图(1200x2608): 0.0124 W / 0.79 个尖角高 / 0.0252 W; 它的 JPEG 95~40、缩 0.75 / 0.6 / 0.5、
    ///   TG 转发的 6 张(589 宽)全部判可疑。苹果真图和它的压缩缩放变体全部正常。
    ///
    /// 判不了(CannotDetermine)的几种, 都是宁可不判也不误判:
    ///   不是手机竖屏图; 没有 标签 那一行的气泡(选过标签的页面没有气泡, 占大多数);
    ///   尖角高 &lt; MinNotchHeight(图被缩小过); 尖角高 / 页面宽不在 0.026~0.040(不像这个气泡);
    ///   三条都过线但差在测量误差以内; 拼音页(用 PinyinCheck 判, 只在要判可疑时才跑);
    ///   尖角形状变了(形状守卫, 见下)。
    ///
    /// 形状守卫(2026-12-05 复测后加的): 尖角和气泡只差 7~9 个灰度, 图被狠压缩再放大(缩小 0.4 + JPEG 50 + 放大 2.5 这种)
    ///   会把最淡的尖角顶吃掉, 量出来的尖角顶偏低, 两个参照一起假变大, 真图也可能三条全过线。这种图尖角形状都歪了
    ///   (每行加宽 &gt;= 2.046), 而假图是把气泡原样往下挪, 形状还是支付宝画的那个(2.00, 压缩缩放后 1.94~2.01)。
    ///   所以要判可疑时 每行加宽要在 SlopeLo~SlopeHi 且 残差 &lt;= ShapeResidMax, 不然判不了。
    ///   复测(另一半没看过的白图 469,949 张, 量到 135,727 张): 判可疑 122 张, 全是 111 已经抓到的老造假工具图。
    ///
    /// 第二种判法(2026-12-14, 经理 1218: 国王支付 苹果 1320 宽假图, "正常的没有这么大空间"), 两种判法有一种过线就判可疑:
    ///   这个造假工具把整个 账单管理 那块重画了: 行距变小(1320 宽真图 138~141 像素, 假图 126), 气泡没跟着往上收。
    ///   尖角离 请选择 只比同尺寸真图远 1 个像素左右(1320 宽真图本来就 10~12.5 像素), 第一种判法不够。
    ///   所以再量: 气泡顶到 标签 &gt; 箭头中心 / 行距(上一行 账单分类 的 &gt; 箭头中心到 标签 的 &gt; 箭头中心)。
    ///   行距和气泡都跟着字号、页面宽一起变, 比值换手机换字号都不变。
    ///   本机真图 2,762 张(苹果安卓各种尺寸、各种字号): 最大 0.521; 1218 假图 0.586, 老造假工具的苹果假图 0.58~0.61。
    ///   (气泡顶到箭头中心 - PitchFirm) / 行距 &gt;= PitchTopMin 判可疑; 行距 / 页面宽不在 PitchWidthLo~PitchWidthHi
    ///   (上一行不是紧挨着的)这条不用。形状守卫、拼音页照样管。
    ///   实验室复测: 本机真图 4,358 张 x 19 种压缩缩放、696 张 x 140 种狠处理, 第二种判法 0 张判可疑;
    ///   1218 假图 19 种里 18 种判可疑(JPEG 40 判不了)。
    ///
    /// 箭头旁边有东西盖着(2026-12-18 服务器普查加的): 1280x2772 安卓真图上有个浮窗 "Pay" 小球(半透明灰圆), 盖住了
    ///   账单分类 和 标签 两个 &gt; 箭头, 灰底比白底暗 13 也算进了箭头墨迹, 两个箭头中心都被拉偏, 行距 136 量成 127.5,
    ///   第二种判法误判了这个人的 4 张。所以先看箭头左右两条本该是白底的空白(字和 &gt; 之间、&gt; 右边半个行高),
    ///   比底色暗 ArrowInk 以上的像素占比 &gt; ArrowDirtMax: 标签 那个箭头就整行不量(判不了), 上一行那个就不用行距。
    ///   普查小图 5,758 张(真图 + 469 张老假图)最大 0.011, 本机整页 4,450 张最大 0.004, 那 4 张 0.70。
    ///
    /// 和 training/notch_scan.py 逐步对应, 改一边要同步改另一边。为了逐位一样, 灰度用 double, 3x3 模糊自己算,
    /// 直线拟合顺序求和, 去残差最大的 20% 用稳定排序。
    /// 只读入参, 无静态可变状态, 可多线程调用。从文件读图请用 ImreadModes.Color。
    /// </summary>
    public static class NotchGapCheck
    {
        /// <summary>(字底到尖角 - GapFirm) / 页面宽 &gt;= 它。</summary>
        public const double GapWidthMin = 0.0105;
        /// <summary>(箭头中心到尖角 - ArrowFirm) / 尖角高 &gt;= 它。</summary>
        public const double ArrowNotchMin = 0.74;
        /// <summary>(箭头中心到尖角 - ArrowFirm) / 页面宽 &gt;= 它。</summary>
        public const double ArrowWidthMin = 0.0235;
        /// <summary>再量短这么多像素也还过线才算。</summary>
        public const double GapFirm = 1.0, ArrowFirm = 0.5;
        /// <summary>尖角边很直(拟合残差 &lt;= CleanResidMax)时, (字底到尖角 - GapFirm) / 页面宽 放宽到 &gt;= 它(箭头那两条不变)。</summary>
        public const double GapWidthMinClean = 0.009;
        /// <summary>放宽字底那条时要求的最大拟合残差(尖角是原样画的, 图没被压坏)。</summary>
        public const double CleanResidMax = 0.3;
        /// <summary>放宽字底那条时还要 |每行加宽 - 2| &lt;= 它(支付宝原样画的 45 度尖角)。</summary>
        public const double CleanSlopeTol = 0.01;
        /// <summary>尖角高小于这个像素数不判: 图被缩小过。</summary>
        public const double MinNotchHeight = 14;
        /// <summary>尖角高 / 页面宽 要在这个范围, 不然不像 为您推荐 气泡。</summary>
        public const double NotchWidthLo = 0.026, NotchWidthHi = 0.040;
        /// <summary>形状守卫: 要判可疑时尖角每行加宽要在这个范围(支付宝画的是 2.000; 假图压缩缩放后 1.94~2.01)。</summary>
        public const double SlopeLo = 1.93, SlopeHi = 2.03;
        /// <summary>形状守卫: 要判可疑时尖角边直线拟合的最大残差不能超过它(假图压到 JPEG 40 也 &lt;= 1.2)。</summary>
        public const double ShapeResidMax = 1.5;
        /// <summary>第二种判法: (气泡顶 - 标签 &gt; 箭头中心 - PitchFirm) / 行距 &gt;= 它判可疑。</summary>
        public const double PitchTopMin = 0.55;
        /// <summary>第二种判法: 再量短这么多像素也还过线才算。</summary>
        public const double PitchFirm = 1.0;
        /// <summary>行距 / 页面宽 要在这个范围, 不然上一行不是紧挨着的 账单分类, 第二种判法不用。</summary>
        public const double PitchWidthLo = 0.075, PitchWidthHi = 0.13;
        /// <summary>&gt; 箭头左右两条空白里比底色暗 ArrowInk 以上的像素占比 &gt; 它, 就当有东西盖着, 箭头中心量不准。</summary>
        public const double ArrowDirtMax = 0.10;

        const int InkGray = 215, InkSat = 60;       // 字和箭头(含灰字): 灰度 &lt; 215 且饱和度 &lt; 60
        const int DarkGray = 110;                   // 左边黑字标签: 灰度 &lt; 110 且饱和度 &lt; 60
        const double ArrowInk = 12;                 // 算箭头中心时, 比底色暗这么多以上的才算墨迹

        /// <param name="image">8 位彩色图, 3 / 4 通道(BGR / BGRA)。传进来的 Mat 不会被修改, 也不会被释放。</param>
        public static NotchGapResult Check(Mat image)
        {
            if (image == null) throw new ArgumentNullException(nameof(image));
            var res = new NotchGapResult { Verdict = NotchGapVerdict.CannotDetermine };
            if (image.Empty()) { res.Reason = "图为空"; return res; }
            if (image.Depth() != MatType.CV_8U) throw new ArgumentException("只支持 8 位图");
            int cn = image.Channels();
            if (cn == 1) { res.Reason = "单通道图, 要靠颜色分灰字, 不判"; return res; }
            if (cn != 3 && cn != 4) throw new ArgumentException($"不支持 {cn} 通道");
            if (image.Width < 500 || image.Height < 1.5 * image.Width) { res.Reason = "不是手机竖屏图"; return res; }

            if (cn == 3) return Run(image, res);
            using var bgr = new Mat();
            Cv2.CvtColor(image, bgr, ColorConversionCodes.BGRA2BGR);
            return Run(bgr, res);
        }

        struct Row
        {
            public int Y, H, TextLeft, TextRight, ArrowLeft, ArrowW, ArrowH, Gap, TextGray;
        }

        sealed class Meas
        {
            public int Y, H, TextLeft, TextRight, ArrowRight, Tb, RowIndex;
            public double Apex, Body, Gap, NotchH, Slope, Resid, Bg, Bl, Ac, DAc, ArDirt;
            public double? Pitch, ArpDirt;
        }

        static string F(double v, string fmt) => v.ToString(fmt, CultureInfo.InvariantCulture);

        static NotchGapResult Run(Mat bgr, NotchGapResult res)
        {
            int W = bgr.Width, H = bgr.Height;
            using var grayM = new Mat();
            using var hsv = new Mat();
            Cv2.CvtColor(bgr, grayM, ColorConversionCodes.BGR2GRAY);
            Cv2.CvtColor(bgr, hsv, ColorConversionCodes.BGR2HSV);
            using var satM = new Mat();
            Cv2.ExtractChannel(hsv, satM, 1);
            var g = new byte[W * H];
            var s = new byte[W * H];
            System.Runtime.InteropServices.Marshal.Copy(grayM.Data, g, 0, g.Length);   // CvtColor 的输出是连续的
            System.Runtime.InteropServices.Marshal.Copy(satM.Data, s, 0, s.Length);

            var rows = FindRows(g, s, W, H);
            if (rows.Count == 0) { res.Reason = "没有 灰字 + > 的行"; return res; }

            var got = new List<Meas>();
            var whys = new List<string>();
            for (int ri = 0; ri < rows.Count; ri++)
            {
                var m = BubbleBelow(g, rows[ri], W, H, out string why);
                if (m != null) { m.RowIndex = ri; got.Add(m); } else whys.Add(why);
            }
            if (got.Count == 0)
            {
                // 有气泡但没量成的原因优先报(比 "下面没有气泡" 有用)
                var pri = whys.Where(w => w != "下面没有气泡" && w != "字下面不是白底" && w != "下面没有地方").ToList();
                res.Reason = pri.Count > 0 ? pri[^1] : (whys.Count > 0 ? whys[^1] : "?");
                return res;
            }
            // 好几行都量到了(很少): 拟合残差最小的那行; 一样的取先找到的
            var best = got[0];
            foreach (var x in got.Skip(1)) if (x.Resid < best.Resid) best = x;
            // 行距: 上一行(FindRows 从上往下排, 就是 rows[i - 1], 一般是 账单分类)的 &gt; 箭头中心到这一行的 &gt; 箭头中心。
            // 底色用这一行量到的(都在同一张白卡片上)。量不到就只用第一种判法; 上一行箭头旁边有东西盖着(12-18)也不用
            if (best.RowIndex > 0)
            {
                double? acp = ArrowCentre(g, rows[best.RowIndex - 1], best.Bg, W, H);
                if (acp != null)
                {
                    best.ArpDirt = ArrowDirt(g, rows[best.RowIndex - 1], best.Bg, W, H);
                    if (best.ArpDirt.Value <= ArrowDirtMax) best.Pitch = best.Ac - acp.Value;
                }
            }

            res.Measured = true;
            res.Candidates = got.Count;
            res.RowY = best.Y; res.RowHeight = best.H; res.TextLeft = best.TextLeft; res.TextRight = best.TextRight;
            res.ArrowRight = best.ArrowRight; res.TextBottom = best.Tb;
            res.Apex = best.Apex; res.BubbleTop = best.Body; res.Gap = best.Gap; res.NotchHeight = best.NotchH;
            res.Slope = best.Slope; res.Residual = best.Resid; res.Background = best.Bg; res.BubbleGray = best.Bl;
            res.ArrowCentre = best.Ac; res.ArrowToApex = best.DAc;
            res.ArrowDirt = best.ArDirt;
            if (best.ArpDirt.HasValue) res.PrevArrowDirt = best.ArpDirt.Value;
            res.GapToWidth = best.Gap / W;
            res.ArrowToApexPerNotch = best.NotchH > 0 ? best.DAc / best.NotchH : 0;
            res.ArrowToApexToWidth = best.DAc / W;
            if (best.Pitch.HasValue)
            {
                res.PitchMeasured = true;
                res.Pitch = best.Pitch.Value;
                res.TopToPitch = (best.Body - best.Ac) / best.Pitch.Value;
            }

            int v = Decide(best, W, out string reason);
            if (v == 2)
            {
                // 拼音模式整个版面大一号, 没量过几张, 不判(和 111 一样只在要判可疑时才查)
                res.PinyinChecked = true;
                res.Pinyin = PinyinCheck.Check(bgr).Verdict == PinyinVerdict.HasPinyin;
                if (res.Pinyin)
                {
                    int k = reason.IndexOf(": ", StringComparison.Ordinal);
                    reason = (k >= 0 ? reason.Substring(k + 2) : reason) + ", 但是拼音页, 不判";
                    v = 0;
                }
            }
            res.Verdict = (NotchGapVerdict)v;
            res.Reason = reason;
            return res;
        }

        static int Decide(Meas m, int W, out string reason)
        {
            double gap = m.Gap, dac = m.DAc, nh = m.NotchH;
            if (nh < MinNotchHeight) { reason = $"尖角只有 {F(nh, "0.0")} 像素高, 图被缩小过, 不判"; return 0; }
            if (!(NotchWidthLo <= nh / W && nh / W <= NotchWidthHi))
            {
                reason = $"尖角高是页面宽的 {F(nh / W, "0.0000")}, 不像 为您推荐 气泡, 不判";
                return 0;
            }
            string txt = $"字底到尖角 {F(gap, "0.0")} 像素 = 页面宽的 {F(gap / W, "0.0000")}, 箭头中心到尖角 {F(dac, "0.0")} 像素 = 尖角高的 "
                         + $"{F(dac / nh, "0.00")} 倍 = 页面宽的 {F(dac / W, "0.0000")}";
            double g1 = (gap - GapFirm) / W;
            // 放宽那段(12-16 / 12-18): 尖角是支付宝原样画的(边很直、每行加宽 2)才放宽
            bool clean = g1 >= GapWidthMinClean && m.Resid <= CleanResidMax && Math.Abs(m.Slope - 2.0) <= CleanSlopeTol;
            bool firm = (g1 >= GapWidthMin || clean)
                        && (dac - ArrowFirm) / nh >= ArrowNotchMin && (dac - ArrowFirm) / W >= ArrowWidthMin;
            // 过线但不算数(差在测量误差以内, 或者在放宽的那段但尖角不是原样的) -> 判不了
            bool near = gap / W >= GapWidthMinClean && dac / nh >= ArrowNotchMin && dac / W >= ArrowWidthMin;
            // 第二种(12-14): 气泡顶到 标签 箭头中心 / 行距。上一行量不到、或者不是紧挨着的(行距不在范围里)就只用第一种
            bool pfirm = false, pnear = false;
            if (m.Pitch.HasValue && PitchWidthLo <= m.Pitch.Value / W && m.Pitch.Value / W <= PitchWidthHi)
            {
                double pitch = m.Pitch.Value;
                double top = m.Body - m.Ac;
                txt += $", 气泡顶到箭头中心 {F(top, "0.0")} 像素 = 行距 {F(pitch, "0.0")} 像素的 {F(top / pitch, "0.000")} 倍";
                pfirm = (top - PitchFirm) / pitch >= PitchTopMin;
                pnear = top / pitch >= PitchTopMin;
            }
            else txt += ", 行距量不到";
            if (firm || pfirm)
            {
                // 形状守卫: 尖角形状不是支付宝画的那个(每行加宽 2.00、边直), 说明图被狠压缩再放大过,
                // 尖角最淡的顶被吃掉, 量出来的尖角顶偏低, 三条会一起假变大 -> 不判
                if (!(SlopeLo <= m.Slope && m.Slope <= SlopeHi) || m.Resid > ShapeResidMax)
                {
                    reason = txt + $", 但是尖角形状变了(每行加宽 {F(m.Slope, "0.00")}, 残差 {F(m.Resid, "0.0")}), 图被压缩放大过, 量不准, 不判";
                    return 0;
                }
                reason = (firm ? "尖角离 请选择 太远(气泡整个往下挪了): " : "气泡离 标签 那一行太远(按行距算, 气泡整个往下挪了): ") + txt;
                return 2;
            }
            if (near || pnear)
            {
                reason = txt + ", 过线但差在测量误差以内, 不判";
                return 0;
            }
            reason = "正常: " + txt;
            return 1;
        }

        /// <summary>r 这一行下面有 为您推荐 气泡和尖角就返回量到的数, 没有返回 null(why = 原因)。和 notch_scan._bubble_below 一样。</summary>
        static Meas? BubbleBelow(byte[] g, Row r, int W, int H, out string why)
        {
            why = "";
            int h = r.H, y0 = r.Y;
            int tbRun = y0 + h - 1;                       // 这一行墨迹(字和箭头)的最后一行
            int xl = r.TextLeft, xr = r.TextRight;
            int xa = r.ArrowLeft + r.ArrowW - 1;
            int yEnd = Math.Min(H, tbRun + 1 + 3 * h);
            if (yEnd - tbRun < h) { why = "下面没有地方"; return null; }
            // 底色: 字下面紧挨着的两行
            int c0 = Math.Max(0, xl - h), c1 = Math.Min(W, xa + 3);
            var bgv = new List<double>();
            for (int y = tbRun + 1; y < Math.Min(H, tbRun + 3); y++)
                for (int x = c0; x < c1; x++) bgv.Add(g[y * W + x]);
            double bg = Median(bgv);
            if (bg < 235) { why = "字下面不是白底"; return null; }
            // 气泡顶: 字左边 3h ~ 0.5h 那段列(尖角碰不到)
            int bx0 = Math.Max(0, xl - 3 * h), bx1 = Math.Max(1, xl - h / 2);
            if (bx1 - bx0 < h) { why = "字左边太窄"; return null; }
            int nm = yEnd - (tbRun + 1);
            var m = new double[nm];
            for (int i = 0; i < nm; i++)
            {
                double sum = 0;
                int y = tbRun + 1 + i;
                for (int x = bx0; x < bx1; x++) sum += g[y * W + x];
                m[i] = sum / (bx1 - bx0);
            }
            int k = -1;
            for (int i = 0; i < nm - 3 && k < 0; i++)
                if (m[i] < bg - 2.5 && m[i + 1] < bg - 2.5 && m[i + 2] < bg - 2.5 && m[i + 3] < bg - 2.5) k = i;
            if (k < 0) { why = "下面没有气泡"; return null; }
            var blv = new List<double>();
            for (int i = k + 2; i < Math.Min(nm, k + 2 + Math.Max(3, h / 3)); i++) blv.Add(m[i]);
            double bl = Median(blv);
            double c = bg - bl;
            if (!(3 <= c && c <= 25)) { why = $"气泡颜色不对(差 {F(c, "0.0")})"; return null; }
            double mid = bg - c / 2;
            // 亚像素气泡顶: 平均灰度穿过 mid 的位置(两行中心之间插值)
            double cross;
            if (k > 0 && m[k - 1] > mid && mid >= m[k])
                cross = (k - 1) + (m[k - 1] - mid) / (m[k - 1] - m[k]);
            else
            {
                int j = k;
                while (j < nm - 1 && m[j] > mid) j++;
                cross = j - 0.5;
            }
            double body = tbRun + 1 + cross + 0.5;
            int last = tbRun + 1 + (int)Math.Floor(cross - 0.5);
            int tx0 = Math.Max(0, xl - h), tx1 = Math.Min(W, xa + 3);
            if (last - tbRun < 6) { why = "字和气泡之间太窄"; return null; }
            int ya = Math.Max(0, tbRun - 1), yb = Math.Min(H, last + 2);      // 多拿上下各一行给模糊用
            var blur = Blur3(g, W, ya, yb, tx0, tx1);
            int off = tbRun + 1 - ya, n = last + 1 - (tbRun + 1), cw = tx1 - tx0;
            var sm = new double[n][];
            var dark = new bool[n][];
            for (int i = 0; i < n; i++)
            {
                sm[i] = blur[off + i];
                dark[i] = new bool[cw];
                for (int x = 0; x < cw; x++) dark[i][x] = sm[i][x] < mid;
            }
            // 尖角中心: 最下面 4 行里最宽的那一段的中点(和 Python 的 max(元组) 一样: 宽, 再起点, 再终点)
            int bw = -1, bs = -1, be = -1;
            for (int i = n - 1; i > Math.Max(-1, n - 5); i--)
                foreach (var (s0, e) in Runs(dark[i]))
                {
                    int ww = e - s0 + 1;
                    if (ww > bw || (ww == bw && (s0 > bs || (s0 == bs && e > be)))) { bw = ww; bs = s0; be = e; }
                }
            if (bw < 0) { why = "气泡上面没有尖角"; return null; }
            if (bw < 0.8 * h) { why = "气泡上面没有尖角"; return null; }
            double cxi = (bs + be) / 2.0;

            double Width(int i)
            {
                var row = sm[i];
                foreach (var (s0, e) in Runs(dark[i]))
                {
                    if (s0 - 1 <= cxi && cxi <= e + 1)
                    {
                        double lft = s0 == 0 ? s0 : (s0 - 0.5) + (row[s0 - 1] - mid) / Math.Max(row[s0 - 1] - row[s0], 1e-6);
                        double rgt = e == row.Length - 1 ? e + 1 : (e + 0.5) + (mid - row[e]) / Math.Max(row[e + 1] - row[e], 1e-6);
                        return Math.Max(0.0, rgt - lft);
                    }
                }
                return 0.0;
            }

            var wid = new double[n];
            for (int i = 0; i < n; i++) wid[i] = Width(i);
            double wmax = double.NegativeInfinity;
            for (int i = Math.Max(0, n - 6); i < n; i++) wmax = Math.Max(wmax, wid[i]);
            // 从底往上: 先跳过气泡边上最多 3 行窄的(尖角和气泡之间那一行白), 再跳过 > 90% 底宽的, 收 20%~90% 的连续行
            int ii = n - 1, skip = 0;
            while (ii >= 0 && wid[ii] < 0.2 * wmax && skip < 3) { ii--; skip++; }
            while (ii >= 0 && wid[ii] > 0.9 * wmax) ii--;
            var ys = new List<double>();
            var ws = new List<double>();
            while (ii >= 0 && wid[ii] >= 0.2 * wmax)
            {
                ys.Add(tbRun + 1 + ii + 0.5);              // 行中心
                ws.Add(wid[ii]);
                ii--;
            }
            if (ys.Count < 4) { why = "尖角太矮, 量不了"; return null; }
            var (sl, a) = Fit(ys, ws);
            // 去掉残差最大的 20% 再拟合一次; 残差一样的按先后(OrderBy 是稳定排序), 留下的按原来顺序求和
            var res0 = new double[ys.Count];
            for (int i = 0; i < ys.Count; i++) res0[i] = Math.Abs(ws[i] - (sl * ys[i] + a));
            int nKeep = Math.Max(4, (4 * ys.Count + 4) / 5);
            var keep = Enumerable.Range(0, ys.Count).OrderBy(t => res0[t]).Take(nKeep).OrderBy(t => t).ToList();
            (sl, a) = Fit(keep.Select(t => ys[t]).ToList(), keep.Select(t => ws[t]).ToList());
            if (!(1.4 <= sl && sl <= 2.8)) { why = $"不像 45 度尖角(每行加宽 {F(sl, "0.00")})"; return null; }
            double resid = 0;
            bool firstR = true;
            foreach (var t in keep)
            {
                double d = Math.Abs(ws[t] - (sl * ys[t] + a));
                if (firstR || d > resid) { resid = d; firstR = false; }
            }
            if (resid > Math.Max(2.0, 0.08 * wmax)) { why = $"尖角边不直(残差 {F(resid, "0.0")})"; return null; }
            double apex = -a / sl;                          // 宽 = 0 的地方 = 尖角顶
            double cx = tx0 + cxi + 0.5;
            if (!(xl <= cx && cx <= xr)) { why = "尖角不在字下面"; return null; }
            // 字底: 请选择 那几列里 比 (字灰 + bg)/2 还深的像素 >= 2 个的最后一行, 它的下边 = 字底
            double tmid = (r.TextGray + bg) / 2;
            int tb = -1;
            for (int y = y0; y < Math.Min(H, tbRun + 4); y++)
            {
                int cnt = 0;
                for (int x = xl; x <= xr; x++) if (g[y * W + x] < tmid) cnt++;
                if (cnt >= 2) tb = y;
            }
            if (tb < 0) { why = "字底量不到"; return null; }
            double gap = apex - (tb + 1);
            double notchH = body - apex;
            if (gap < -1) { why = "尖角顶在字底上面"; return null; }
            // 第二个参照: > 箭头的中心(图标, 换字体不变)
            double? ac = ArrowCentre(g, r, bg, W, H);
            if (ac == null) { why = "箭头量不到"; return null; }
            // 12-18: 箭头旁边有东西盖着(浮窗之类), 箭头中心量不准 -> 这一行不量
            double dirt = ArrowDirt(g, r, bg, W, H);
            if (dirt > ArrowDirtMax) { why = "箭头旁边有东西盖着(浮窗之类), 箭头量不准"; return null; }
            return new Meas
            {
                Y = y0, H = h, TextLeft = xl, TextRight = xr, ArrowRight = xa, Tb = tb, Apex = apex, Body = body, Gap = gap,
                NotchH = notchH, Slope = sl, Resid = resid, Bg = bg, Bl = bl, Ac = ac.Value, DAc = apex - ac.Value, ArDirt = dirt,
            };
        }

        /// <summary>
        /// &gt; 箭头左右两条本该是白底的空白(行带上下各多 3 行; 字和 &gt; 之间、&gt; 右边半个行高), 离字和箭头各留 H / 8(至少 2)像素,
        /// 比 bg 暗 ArrowInk 以上的像素占比, 两条取大的。条窄于 3 像素不算。浮窗之类盖在箭头上时这里也是灰的。
        /// 和 notch_scan._arrow_dirt 一样。
        /// </summary>
        static double ArrowDirt(byte[] g, Row r, double bg, int W, int H)
        {
            int h = r.H, m = Math.Max(2, h / 8);
            int ya = Math.Max(0, r.Y - 3), yb = Math.Min(H, r.Y + h + 3);
            int xr = r.ArrowLeft + r.ArrowW - 1;
            int rx0 = xr + 1 + m;
            var strips = new[] { (r.TextRight + 1 + m, r.ArrowLeft - m), (rx0, Math.Min(W, rx0 + Math.Max(4, h / 2))) };
            double worst = 0;
            foreach (var (x0, x1) in strips)
            {
                if (x1 - x0 < 3 || yb <= ya) continue;
                int n = 0, cnt = 0;
                for (int y = ya; y < yb; y++)
                    for (int x = x0; x < x1; x++)
                    {
                        n++;
                        if (bg - g[y * W + x] >= ArrowInk) cnt++;
                    }
                worst = Math.Max(worst, (double)cnt / n);
            }
            return worst;
        }

        /// <summary>
        /// &gt; 箭头的中心(竖直方向, 连续坐标): 箭头框(行带上下各多 3 行)里, 比 bg 暗 ArrowInk 以上的像素按暗多少加权,
        /// 行中心 y + 0.5 的平均。量不到返回 null。值都是 0.5 的倍数, 怎么加都没有舍入。
        /// </summary>
        static double? ArrowCentre(byte[] g, Row r, double bg, int W, int H)
        {
            int ya = Math.Max(0, r.Y - 3), yb = Math.Min(H, r.Y + r.H + 3);
            double tot = 0, mom = 0;
            for (int y = ya; y < yb; y++)
            {
                double srow = 0;
                for (int x = r.ArrowLeft; x < Math.Min(W, r.ArrowLeft + r.ArrowW); x++)
                {
                    double w = bg - g[y * W + x];
                    if (w >= ArrowInk) srow += w;
                }
                tot += srow;
                mom += srow * (y - ya + 0.5);
            }
            if (tot <= 0) return null;
            return ya + mom / tot;
        }

        /// <summary>3x3 高斯模糊([1 2 1] / 4 两个方向), 边上镜像不重复边上那个像素(= OpenCV 默认 BORDER_REFLECT_101)。
        /// 区域是 [ya, yb) x [x0, x1), 只用区域里的像素。值都是整数 / 16, 没有舍入。</summary>
        static double[][] Blur3(byte[] g, int W, int ya, int yb, int x0, int x1)
        {
            int rh = yb - ya, rw = x1 - x0;
            int Rf(int i, int n) => n == 1 ? 0 : (i < 0 ? -i : (i >= n ? 2 * n - 2 - i : i));
            var v = new double[rh][];
            for (int i = 0; i < rh; i++)
            {
                v[i] = new double[rw];
                int up = ya + Rf(i - 1, rh), dn = ya + Rf(i + 1, rh), me = ya + i;
                for (int x = 0; x < rw; x++)
                    v[i][x] = (g[up * W + x0 + x] + 2.0 * g[me * W + x0 + x]) + g[dn * W + x0 + x];
            }
            var o = new double[rh][];
            for (int i = 0; i < rh; i++)
            {
                o[i] = new double[rw];
                for (int x = 0; x < rw; x++)
                    o[i][x] = ((v[i][Rf(x - 1, rw)] + 2.0 * v[i][x]) + v[i][Rf(x + 1, rw)]) / 16.0;
            }
            return o;
        }

        /// <summary>最小二乘直线 y = s * x + a, 顺序求和(和 Python 的 _fit 逐位一样)。</summary>
        static (double s, double a) Fit(IList<double> xs, IList<double> ys)
        {
            int n = xs.Count;
            double sx = 0, sy = 0, sxx = 0, sxy = 0;
            for (int i = 0; i < n; i++)
            {
                double x = xs[i], y = ys[i];
                sx += x; sy += y; sxx += x * x; sxy += x * y;
            }
            double den = n * sxx - sx * sx;
            double s = (n * sxy - sx * sy) / den;
            return (s, (sy - s * sx) / n);
        }

        /// <summary>所有"右对齐灰字 + 灰色 &gt; 箭头 + 左边有黑字标签"的行(和 ArrowGapCheck / arrow_scan.find_rows 一样, 多记几个位置)。</summary>
        static List<Row> FindRows(byte[] g, byte[] s, int W, int H)
        {
            int x0 = (int)(0.45 * W);
            int x1 = W - (int)(0.03 * W);
            int rw = x1 - x0;
            bool Ink(int y, int x) => g[y * W + x] < InkGray && s[y * W + x] < InkSat;
            bool Dark(int y, int x) => g[y * W + x] < DarkGray && s[y * W + x] < InkSat;

            var on = new bool[H];
            for (int y = 0; y < H; y++)
            {
                int n = 0;
                for (int x = x0; x < x1 && n < 2; x++) if (Ink(y, x)) n++;
                on[y] = n >= 2;
            }
            var outRows = new List<Row>();
            int lx0 = (int)(0.03 * W), lx1 = (int)(0.25 * W);
            foreach (var (a, b) in Runs(on))
            {
                int h = b - a + 1;
                if (h < 0.015 * W || h > 0.05 * W) continue;
                var colAny = new bool[rw];
                for (int x = 0; x < rw; x++)
                    for (int y = a; y <= b; y++)
                        if (Ink(y, x0 + x)) { colAny[x] = true; break; }
                var cr = Runs(colAny);
                if (cr.Count < 2) continue;
                var (ca, cb) = cr[^1];
                int cw = cb - ca + 1;
                int top = -1, bot = -1;
                for (int y = a; y <= b; y++)
                    for (int x = ca; x <= cb; x++)
                        if (Ink(y, x0 + x)) { if (top < 0) top = y; bot = y; break; }
                int ch = bot - top + 1;
                int margin = W - (x0 + cb) - 1;
                if (!(2 <= cw && cw <= 0.75 * ch && ch >= 0.4 * h && 0.03 * W <= margin && margin <= 0.14 * W)) continue;
                if (!IsChevron(Ink, a, b, x0 + ca, x0 + cb)) continue;

                var rowMins = new List<double>();
                for (int y = a; y <= b; y++)
                {
                    int m = 256;
                    for (int x = ca; x <= cb; x++)
                        if (Ink(y, x0 + x) && g[y * W + x0 + x] < m) m = g[y * W + x0 + x];
                    if (m < 256) rowMins.Add(m);
                }
                int arrowGray = (int)Median(rowMins);
                if (arrowGray < 100) continue;                 // 黑箭头: 蓝底胶囊里的那种, 不是账单管理的行

                var (ta, tb) = cr[^2];
                var hist = new int[256];
                int cnt = 0;
                for (int y = a; y <= b; y++)
                    for (int x = 0; x <= tb; x++)
                        if (Ink(y, x0 + x)) { hist[g[y * W + x0 + x]]++; cnt++; }
                int textGray = MedianFloor(hist, cnt);
                if (textGray < 115 || textGray > 205) continue;  // 取值是灰字

                bool label = false;
                for (int y = a; y <= b && !label; y++)
                    for (int x = lx0; x < lx1; x++)
                        if (Dark(y, x)) { label = true; break; }
                if (!label) continue;                            // 左边要有黑字标签

                int j = cr.Count - 2;
                while (j > 0 && cr[j].a - cr[j - 1].b - 1 < h) j--;
                int tl = x0 + cr[j].a;
                bool inkLeft = false;
                for (int y = a; y <= b && !inkLeft; y++)
                    for (int x = Math.Max(0, tl - (int)(1.5 * h)); x < tl; x++)
                        if (Ink(y, x)) { inkLeft = true; break; }
                if (inkLeft) continue;

                outRows.Add(new Row
                {
                    Y = a, H = h, TextLeft = tl, TextRight = x0 + tb, ArrowLeft = x0 + ca, ArrowW = cw, ArrowH = ch,
                    Gap = ca - tb - 1, TextGray = textGray,
                });
            }
            return outRows;
        }

        static bool IsChevron(Func<int, int, bool> ink, int a, int b, int xa, int xb)
        {
            int w = xb - xa + 1;
            int top = -1, bot = -1;
            for (int y = a; y <= b; y++)
                for (int x = xa; x <= xb; x++)
                    if (ink(y, x)) { if (top < 0) top = y; bot = y; break; }
            if (top < 0) return false;
            int h = bot - top + 1;
            int rowsWithInk = 0;
            for (int y = top; y <= bot; y++)
                for (int x = xa; x <= xb; x++)
                    if (ink(y, x)) { rowsWithInk++; break; }
            if (rowsWithInk < 6) return false;

            var cx = new double?[h];
            var line = new bool[w];
            for (int y = top; y <= bot; y++)
            {
                for (int x = 0; x < w; x++) line[x] = ink(y, xa + x);
                var segs = Runs(line);
                if (segs.Count != 1)
                {
                    if (segs.Count > 1) return false;
                    cx[y - top] = null;
                    continue;
                }
                var (sa, sb) = segs[0];
                if (sb - sa + 1 > 0.7 * w && !(h * 0.35 <= y - top && y - top <= h * 0.65)) return false;
                cx[y - top] = (sa + sb) / 2.0;
            }
            int q = Math.Max(1, h / 5);
            double? Mean(int lo, int hi)
            {
                lo = Math.Max(0, lo); hi = Math.Min(h, hi);
                double sum = 0; int n = 0;
                for (int i = lo; i < hi; i++) if (cx[i].HasValue) { sum += cx[i]!.Value; n++; }
                return n > 0 ? sum / n : null;
            }
            var t = Mean(0, q);
            var m = Mean(h / 2 - q / 2, h / 2 + q / 2 + 1);
            var btm = Mean(h - q, h);
            return t.HasValue && m.HasValue && btm.HasValue && m.Value - t.Value >= 0.25 * w && m.Value - btm.Value >= 0.25 * w;
        }

        static List<(int a, int b)> Runs(bool[] on)
        {
            var segs = new List<(int, int)>();
            int i = 0, n = on.Length;
            while (i < n)
            {
                if (on[i])
                {
                    int a = i;
                    while (i < n && on[i]) i++;
                    segs.Add((a, i - 1));
                }
                i++;
            }
            return segs;
        }

        /// <summary>和 numpy 的 median 一样: 偶数个取中间两个的平均。</summary>
        static double Median(IEnumerable<double> values)
        {
            var v = values.OrderBy(t => t).ToArray();
            int n = v.Length;
            if (n == 0) return double.NaN;
            return n % 2 == 1 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2.0;
        }

        /// <summary>和 int(np.median(x)) 一样: 偶数个取中间两个的平均再往下取整。</summary>
        static int MedianFloor(int[] hist, int count)
        {
            if (count == 0) return 0;
            int k1 = (count - 1) / 2, k2 = count / 2;
            int a = -1, b = -1, cum = 0;
            for (int v = 0; v < 256; v++)
            {
                cum += hist[v];
                if (a < 0 && cum > k1) a = v;
                if (b < 0 && cum > k2) { b = v; break; }
            }
            return (int)((a + b) / 2.0);
        }
    }
}
