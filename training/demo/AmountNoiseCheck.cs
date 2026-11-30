#nullable enable

using System;
using System.Collections.Generic;
using OpenCvSharp;

namespace Ssp
{
    public enum AmountNoiseVerdict
    {
        CannotDetermine = 0,   // 判不了(不是账单详情这种页面、不是苹果原图尺寸、上传的不是 PNG、JPEG 压过的), 走正常流程
        Ok = 1,                // 金额周围没有噪点
        Suspicious = 2,        // 金额周围有噪点(P 过的图), 转人工
    }

    public sealed class AmountNoiseResult
    {
        public AmountNoiseVerdict Verdict;
        public bool Found;               // 找到了 账单详情 那一摞(和金额上下位置检查第 1~5 步一样), 下面的位置才有意义
        public bool Measured;            // 量了噪点, 下面的 N / NoiseCount / Permille 才有意义
        public int NameTop, NameBottom;          // 名字那一行(原图 y, 下沿不含)
        public int AmountTop, AmountBottom;      // 金额那一行
        public int AmountLeft, AmountRight;      // 金额左右(原图 x, 右沿不含)
        public int StatusTop, StatusBottom;      // 交易成功 那一行
        public int RowTop, RowBottom;            // 下面第一行(创建时间 / 服务费 ...)
        public int X0, Y0, X1, Y1;               // 量噪点的区域(原图坐标, 右 / 下不含)
        public int BgB, BgG, BgR;                // 区域底色(每个通道的下中位数)
        public int N;                    // 区域里算的点(离字 > 2 像素)
        public int NoiseCount;           // 噪点个数
        public int Permille;             // 噪点千分比(四舍五入)
        public int J00, JMin, JMed;      // 8x8 方块: 原点对齐的平块里偏 >= 1 的点 / 挪开 63 种的最小 / 中位
        public int K00, KMin, KMed;      // 同上, 数的是噪点
        public bool JpegLike;            // 按 8x8 方块(JPEG 压过的): J00 * 4 <= JMed 或 K00 * 4 <= KMed
        public bool IsIPhoneSize;        // 图的尺寸正好是 iPhone 原生截图尺寸
        public bool FileIsPng;           // 上传的原图文件是 PNG
        public string Reason = "";
    }

    /// <summary>
    /// 金额附近噪点检查(2026-11-30, 经理: 这个P图有噪点帮忙处理下 / 发现金额附近有噪点的转人工)。
    ///
    /// 经理的图(1290x2796 PNG 账单详情 -100.00)用 Level Sweep(亮度 251~259 拉满)看, 金额周围一圈淡淡的噪点:
    /// 字旁边、0 的圈里有 1~4 个亮度级的灰点。苹果手机原图截图(PNG)字是系统画的, 字边抗锯齿只有 1~2 像素,
    /// 再往外白底就是纯 255, 一个点都没有。只看图, 不用 OCR。
    ///
    /// 只判 苹果原图尺寸 + 上传的文件是 PNG:
    ///   JPEG 文件字边本来就有压缩噪点(真假分不出); 别的尺寸(安卓)页面顶上有带抖动的渐变, 缩放过的图满屏都有, 都判不了(0)。
    /// 平滑的阴影不算: 页面装饰的大圆弧、通知横幅的阴影、弹窗压暗, 和底色差几级, 但旁边 9x9 里最亮的点和它差不过 1;
    ///   字边那圈噪点旁边就是纯白, 算。
    ///
    /// 实测(2026-11-30):
    ///     经理 11 月 6 张 账单详情 假图(PNG)千分比: 11-30 17.4、11-16 38.5、11-20 三张 32.4、11-23 89.0, 全判可疑。
    ///     服务器 11-11~11-20 白图随机 301,056 张, 苹果尺寸 PNG 量到 119,822 张: 0 的 119,709 张, 千分之 1 以下 70 张,
    ///       1~3 三张(最高 2.1), 3~10 没有, 10 以上 36 张判可疑, 另 4 张按 8x8 方块的判不了。
    ///       36 张一张张看过都是改过的 账单详情(里面 2 张就是经理 11-20 发的假图;
    ///       1179x2556 -800.00 金额那块贴了底色 254 的一批; 1290x2796 / 1206x2622 满屏字边噪点一批, 和 11-30 这张一样;
    ///       -1000.00 没有逗号; 擦掉的旧数字留下的淡笔画; 贴上去的浅色方块)。
    ///     第一版(只和底色比)判了 939 张, 316 张苹果 PNG 是平滑的阴影、381 张苹果尺寸 JPEG 是压缩噪点、206 张安卓渐变, 都改掉了。
    ///     门槛 8 不是 5: 真图上叠一层人造渐变, 页面装饰大圆弧的边会变成 2 级的台阶, 到千分之 5.4; 8 离真图最高 2.1、
    ///       改过的最低 10.2 都有余量。
    ///     造的变体: 假图存 JPEG 的判不了(文件不是 PNG), 存 JPEG 再转 PNG / 叠渐变 / 加抖动还是可疑, 缩小判不了;
    ///       真图存 JPEG 再转 PNG(带阴影的也是)判不了, 叠渐变正常; 加 +-1 的随机抖动、缩小压 JPEG 再放大回原尺寸会判可疑
    ///       (苹果截图不会这样, 服务器上没有)。C# 和 Python 1,767 张(真图 + 变体, 彩色 / 灰度 / BGRA 入口)逐项一样, 含理由文字。
    ///
    /// 做法(和 training/noise_check.py 一步一步对应, 改一边要同步改另一边):
    ///  1~5. 找 账单详情 那一摞(名字 / 金额 / 交易成功 / 第一行), 和 AmountYCheck 第 1~5 步一模一样, 没过的不判。
    ///  6. 区域: 名字底 +2 到 交易成功顶 -2, 金额左右各扩半个金额高(限 0.12W~0.88W); 高或宽不到 16 不判。
    ///  7. 墨 = min(B, G, R) &lt; 200; 离墨 &lt;= 2 像素(5x5 方块里有墨)的不算, 剩下的点数 = N。
    ///  8. 底色 = 区域每个通道的下中位数; d = 三个通道和底色差的绝对值的最大值。
    ///     噪点 = 算的点里 d &gt;= 2, 并且某个通道上 "9x9 方块里(截在区域内)算的点的最大值 - 自己" &gt;= 2。
    ///  9. JPEG 方块: 按整张图原点对齐的 8x8 方块, 没有一个点 d &gt;= 10 的叫平块; 数 d &gt;= 1 的算的点落在平块里的个数 J00,
    ///     方块挪 63 种位置各数一次取中位数 JMed; 第 8 步的噪点也这样数一次 K00 / KMed(带平滑阴影的页面 d &gt;= 1 的点到处都是,
    ///     只有这个准: 真图带阴影的存 JPEG 75 再转 PNG, K00 0~18 / KMed 294~430)。
    ///     J00 * 4 &lt;= JMed 或 K00 * 4 &lt;= KMed 算 JPEG 那种(PNG 文件也可能是 JPEG 转的)。
    /// 10. 噪点 * 1000 &gt;= NoisePermille * N: JPEG 那种 / 不是苹果原图尺寸 / 文件不是 PNG -&gt; 判不了; 否则可疑。没到 -&gt; 正常。
    ///
    /// ★ 传上传的原图文件(不要先缩放、不要先转 JPEG): 用 Check(byte[] 文件字节) 最省事;
    ///   已经解码好的用 Check(Mat, 文件是不是 PNG), 是不是 PNG 可以用 IsPngFile(文件字节) 看文件头。
    /// 只读入参, 无静态可变状态, 可多线程调用。从文件读图请用 ImreadModes.Color。
    /// </summary>
    public static class AmountNoiseCheck
    {
        /// <summary>噪点 >= 千分之几判可疑(服务器苹果 PNG 真图最高 2.1, 改过的 10.2 以上; 经理的假图 17~89)。</summary>
        public const int NoisePermille = 8;

        const int Ink = 200;       // min(B, G, R) < 200 算墨
        const int Near = 2;        // 离墨 <= 2 像素(切比雪夫)的不算
        const int NoiseDev = 2;    // 和底色差 >= 2, 并且比旁边最亮的暗 >= 2
        const int LocalR = 4;      // 旁边 = 9x9 方块
        const int JpegEdge = 10;   // 8x8 方块里有点和底色差 >= 10 算有字边

        // 下面几个和 AmountYCheck 一样(第 1~5 步)
        const int Dark = 160;
        const int Neutral = 40;
        const int MinD = 60;
        const int TextDark = 110;
        const int GapDist = 40;
        const int GapMaxPermille = 5;

        /// <summary>iPhone 原生截图尺寸(竖屏), 和 AmountYCheck / YenCheck 的表一样。</summary>
        static readonly HashSet<(int W, int H)> IPhoneSizes = new()
        {
            (640, 1136), (750, 1334), (1242, 2208), (828, 1792), (1125, 2436), (1242, 2688), (1170, 2532),
            (1284, 2778), (1179, 2556), (1290, 2796), (1206, 2622), (1320, 2868), (1260, 2736),
        };

        /// <summary>文件头是不是 PNG(89 50 4E 47 0D 0A 1A 0A)。</summary>
        public static bool IsPngFile(byte[] file)
        {
            if (file == null) throw new ArgumentNullException(nameof(file));
            return file.Length >= 8 && file[0] == 0x89 && file[1] == 0x50 && file[2] == 0x4E && file[3] == 0x47
                   && file[4] == 0x0D && file[5] == 0x0A && file[6] == 0x1A && file[7] == 0x0A;
        }

        /// <param name="file">上传的原图文件的全部字节(PNG / JPEG ...)。</param>
        public static AmountNoiseResult Check(byte[] file)
        {
            if (file == null) throw new ArgumentNullException(nameof(file));
            using var img = Cv2.ImDecode(file, ImreadModes.Color);
            if (img.Empty())
                return new AmountNoiseResult { Verdict = AmountNoiseVerdict.CannotDetermine, Reason = "读不了", FileIsPng = IsPngFile(file) };
            return Check(img, IsPngFile(file));
        }

        /// <param name="image">8 位图, 1 / 3 / 4 通道(灰度 / BGR / BGRA)。传进来的 Mat 不会被修改, 也不会被释放。</param>
        /// <param name="fileIsPng">上传的原图文件是不是 PNG(看文件头, 可以用 IsPngFile)。</param>
        public static AmountNoiseResult Check(Mat image, bool fileIsPng)
        {
            if (image == null) throw new ArgumentNullException(nameof(image));
            var res = new AmountNoiseResult { Verdict = AmountNoiseVerdict.CannotDetermine, FileIsPng = fileIsPng };
            if (image.Empty()) { res.Reason = "图为空"; return res; }
            if (image.Depth() != MatType.CV_8U) throw new ArgumentException("只支持 8 位图");
            int cn = image.Channels();
            if (cn == 3)
            {
                if (image.IsContinuous()) return Run(image, res);
                using var c = image.Clone();
                return Run(c, res);
            }
            if (cn != 1 && cn != 4) throw new ArgumentException($"不支持 {cn} 通道");
            using var bgr = new Mat();
            Cv2.CvtColor(image, bgr, cn == 4 ? ColorConversionCodes.BGRA2BGR : ColorConversionCodes.GRAY2BGR);
            return Run(bgr, res);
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

        static string NotStack(string why) => "不是 账单详情 那一摞, 不判(" + why + ")";

        static AmountNoiseResult Run(Mat bgr, AmountNoiseResult res)
        {
            int W = bgr.Width, H = bgr.Height;
            res.IsIPhoneSize = IPhoneSizes.Contains((W, H));
            if (W < 300 || H * 10 < 16 * W) { res.Reason = NotStack("不是整屏竖截图"); return res; }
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

            // 2. 行带(和 AmountYCheck 一样)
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

            // 3. 找金额(和 AmountYCheck 一样)
            int amt = -1;
            bool nameBad = false;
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
                        if (mn[k] < Dark)
                        {
                            dark++;
                            if (mx[k] - mn[k] < Neutral) neu++;
                        }
                    }
                if (dark == 0 || neu * 5 < dark * 4) continue;
                if (i < 1 || i + 2 >= B.Count) continue;
                var nm = B[i - 1]; var st = B[i + 1]; var row = B[i + 2];
                if (!(Centered(nm) && Centered(st)) || (st.X1 - st.X0) * 2 > W || row.X0 * 100 > 12 * W) continue;
                int sh = st.B - st.A, nh = nm.B - nm.A;
                if (h * 10 < 13 * sh) continue;
                if (!(9 * sh <= nh * 10 && nh * 10 <= 13 * sh)) { nameBad = true; continue; }
                amt = i;
                break;
            }
            if (amt < 0)
            {
                res.Reason = NotStack(nameBad ? "名字太矮或太高(标点、字母、符号一类), 量不准"
                                              : "没找到 名字 / 金额 / 交易成功 / 第一行 这样的一摞(不是账单详情这种页面)");
                return res;
            }
            var N = B[amt - 1]; var A = B[amt]; var S = B[amt + 1]; var R = B[amt + 2];
            res.NameTop = N.A; res.NameBottom = N.B;
            res.AmountTop = A.A; res.AmountBottom = A.B; res.AmountLeft = A.X0; res.AmountRight = A.X1;
            res.StatusTop = S.A; res.StatusBottom = S.B;
            res.RowTop = R.A; res.RowBottom = R.B;

            // 4. 间距(和 AmountYCheck 一样)
            int d = S.B - N.B;
            int up = A.A - N.B;
            if (d < MinD) { res.Reason = NotStack("字太小"); return res; }

            // 5. 是不是 账单详情 那一摞(和 AmountYCheck 一样)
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
            int nameH = N.B - N.A, statusH = S.B - S.A;
            if (DarkText(N) * 16 < nameH * nameH || DarkText(S) * 16 < statusH * statusH)
            {
                res.Reason = NotStack("名字或交易成功不是深灰色的字(不像账单详情, 比如银行页面的余额、支付成功页), 不判"); return res;
            }
            int mg = Math.Max(2, up / 8);
            int ga = N.B + mg, gb = A.A - mg;
            int gx0 = W * 12 / 100, gx1 = W * 88 / 100;
            if (gb > ga)
            {
                var bg = new int[3];
                long area = (long)(gb - ga) * (gx1 - gx0);
                for (int ch = 0; ch < 3; ch++)
                {
                    var hist = new long[256];
                    for (int y = ga; y < gb; y++)
                        for (int x = gx0; x < gx1; x++) hist[px[((long)y * W + x) * 3 + ch]]++;
                    long need = (area + 1) / 2, acc = 0;
                    int v = 0;
                    for (; v < 256; v++) { acc += hist[v]; if (acc >= need) break; }
                    bg[ch] = v;
                }
                int odd = 0;
                for (int y = ga; y < gb; y++)
                    for (int x = gx0; x < gx1; x++)
                    {
                        long o = ((long)y * W + x) * 3;
                        int dd = Math.Abs(px[o] - bg[0]) + Math.Abs(px[o + 1] - bg[1]) + Math.Abs(px[o + 2] - bg[2]);
                        if (dd > GapDist) odd++;
                    }
                if ((long)odd * 1000 >= GapMaxPermille * area)
                {
                    res.Reason = NotStack("名字和金额之间有别的东西(弹窗、水印、阴影一类), 量不准"); return res;
                }
            }
            res.Found = true;

            // 6. 区域
            int ah = A.B - A.A;
            int y0 = N.B + 2, y1 = S.A - 2;
            int x0 = Math.Max(W * 12 / 100, A.X0 - ah / 2);
            int x1 = Math.Min(W * 88 / 100, A.X1 + ah / 2);
            if (y1 - y0 < 16 || x1 - x0 < 16) { res.Reason = "金额周围区域太小"; return res; }
            res.X0 = x0; res.Y0 = y0; res.X1 = x1; res.Y1 = y1;
            Measure(px, W, x0, y0, x1, y1, res);
            res.Measured = true;

            // 10. 判
            int n = res.N, cnN = res.NoiseCount;
            if (n <= 0) { res.Measured = false; res.Reason = "金额周围没有空白可量"; return res; }
            int pm = (int)(((long)cnN * 1000 + n / 2) / n);      // 千分比, 四舍五入用整数算(Python 一样)
            res.Permille = pm;
            bool noisy = (long)cnN * 1000 >= (long)NoisePermille * n;
            res.JpegLike = (res.JMed > 0 && (long)res.J00 * 4 <= res.JMed) || (res.KMed > 0 && (long)res.K00 * 4 <= res.KMed);
            if (!noisy)
            {
                res.Verdict = AmountNoiseVerdict.Ok;
                res.Reason = $"正常: 金额周围噪点 {cnN} 个 = 千分之 {pm}(门槛 {NoisePermille})";
            }
            else if (res.JpegLike)
                res.Reason = $"金额周围有噪点 千分之 {pm}, 但是按 8x8 方块的(JPEG 压过的图本来就有), 判不了";
            else if (!res.IsIPhoneSize)
                res.Reason = $"金额周围有噪点 千分之 {pm}, 不是苹果原图尺寸(安卓页面有渐变, 缩放过的图满屏都有), 判不了";
            else if (!res.FileIsPng)
                res.Reason = $"金额周围有噪点 千分之 {pm}, 上传的文件不是 PNG(JPEG 字边本来就有压缩噪点), 判不了";
            else
            {
                res.Verdict = AmountNoiseVerdict.Suspicious;
                res.Reason = $"可疑: 金额周围有噪点 {cnN} 个 = 千分之 {pm} >= {NoisePermille}"
                             + $"(苹果原图尺寸的 PNG 截图应该是 0; 不按 8x8 方块: 平块里 {res.K00} / 挪开 {res.KMed})";
            }
            return res;
        }

        /// <summary>7~9 步: 区域 [y0, y1) x [x0, x1) 的噪点(px = 整行连续的 BGR, 宽 W)</summary>
        static void Measure(byte[] px, int W, int x0, int y0, int x1, int y1, AmountNoiseResult res)
        {
            int h = y1 - y0, w = x1 - x0, sz = h * w;
            var p = new byte[sz * 3];
            for (int y = 0; y < h; y++)
                Buffer.BlockCopy(px, (int)(((long)(y0 + y) * W + x0) * 3), p, y * w * 3, w * 3);

            // 7. 墨, 离墨 <= 2 的不算(先按行再按列)
            var ink = new bool[sz];
            for (int i = 0; i < sz; i++)
                ink[i] = Math.Min(p[i * 3], Math.Min(p[i * 3 + 1], p[i * 3 + 2])) < Ink;
            var tmp = new bool[sz];
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                {
                    bool any = false;
                    for (int k = Math.Max(0, x - Near); k <= Math.Min(w - 1, x + Near) && !any; k++) any = ink[y * w + k];
                    tmp[y * w + x] = any;
                }
            var elig = new bool[sz];
            int n = 0;
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                {
                    bool any = false;
                    for (int k = Math.Max(0, y - Near); k <= Math.Min(h - 1, y + Near) && !any; k++) any = tmp[k * w + x];
                    elig[y * w + x] = !any;
                    if (!any) n++;
                }
            res.N = n;

            // 8. 底色(每个通道的下中位数, 整个区域), 偏差
            var bg = new int[3];
            for (int ch = 0; ch < 3; ch++)
            {
                var hist = new long[256];
                for (int i = 0; i < sz; i++) hist[p[i * 3 + ch]]++;
                long need = ((long)sz + 1) / 2, acc = 0;
                int v = 0;
                for (; v < 256; v++) { acc += hist[v]; if (acc >= need) break; }
                bg[ch] = v;
            }
            res.BgB = bg[0]; res.BgG = bg[1]; res.BgR = bg[2];
            var dv = new int[sz];
            for (int i = 0; i < sz; i++)
                dv[i] = Math.Max(Math.Abs(p[i * 3] - bg[0]), Math.Max(Math.Abs(p[i * 3 + 1] - bg[1]), Math.Abs(p[i * 3 + 2] - bg[2])));

            // 旁边最亮: 不算的点当 0, (2 * LocalR + 1)^2 方块(截在区域内)的最大值, 先按行再按列
            var loc = new bool[sz];
            var a = new byte[sz];
            var m1 = new byte[sz];
            for (int ch = 0; ch < 3; ch++)
            {
                for (int i = 0; i < sz; i++) a[i] = elig[i] ? p[i * 3 + ch] : (byte)0;
                for (int y = 0; y < h; y++)
                    for (int x = 0; x < w; x++)
                    {
                        byte best = 0;
                        int k1 = Math.Min(w - 1, x + LocalR);
                        for (int k = Math.Max(0, x - LocalR); k <= k1; k++) if (a[y * w + k] > best) best = a[y * w + k];
                        m1[y * w + x] = best;
                    }
                for (int y = 0; y < h; y++)
                    for (int x = 0; x < w; x++)
                    {
                        byte best = 0;
                        int k1 = Math.Min(h - 1, y + LocalR);
                        for (int k = Math.Max(0, y - LocalR); k <= k1; k++) if (m1[k * w + x] > best) best = m1[k * w + x];
                        int i = y * w + x;
                        if (best - p[i * 3 + ch] >= NoiseDev) loc[i] = true;
                    }
            }
            int cnt = 0;
            var noise1 = new bool[sz];     // 偏 >= 1 的算的点
            var noiseN = new bool[sz];     // 噪点(上面数的)
            for (int i = 0; i < sz; i++)
            {
                noise1[i] = elig[i] && dv[i] >= 1;
                noiseN[i] = elig[i] && dv[i] >= NoiseDev && loc[i];
                if (noiseN[i]) cnt++;
            }
            res.NoiseCount = cnt;

            // 9. JPEG 方块(两种点各数一次)
            (res.J00, res.JMin, res.JMed) = Grid(noise1, dv, w, h, x0, y0);
            (res.K00, res.KMin, res.KMed) = Grid(noiseN, dv, w, h, x0, y0);
        }

        /// <summary>8x8 方块: 原点对齐时平块(没有 d >= JpegEdge 的点)里 noise 的个数, 和挪开 63 种位置的最小 / 中位数</summary>
        static (int V00, int Min, int Med) Grid(bool[] noise, int[] dv, int w, int h, int x0, int y0)
        {
            var vals = new List<int>(63);
            int v00 = 0;
            for (int oy = 0; oy < 8; oy++)
                for (int ox = 0; ox < 8; ox++)
                {
                    int ay = ((oy - y0) % 8 + 8) % 8, ax = ((ox - x0) % 8 + 8) % 8;
                    int ny = (h - ay) / 8, nx = (w - ax) / 8;
                    int v = 0;
                    for (int by = 0; by < ny; by++)
                        for (int bx = 0; bx < nx; bx++)
                        {
                            bool edge = false;
                            int nz = 0;
                            for (int yy = 0; yy < 8 && !edge; yy++)
                            {
                                int row = (ay + by * 8 + yy) * w + ax + bx * 8;
                                for (int xx = 0; xx < 8; xx++)
                                {
                                    int i = row + xx;
                                    if (dv[i] >= JpegEdge) { edge = true; break; }
                                    if (noise[i]) nz++;
                                }
                            }
                            if (!edge) v += nz;
                        }
                    if (oy == 0 && ox == 0) v00 = v; else vals.Add(v);
                }
            vals.Sort();
            return (v00, vals[0], vals[vals.Count / 2]);
        }
    }
}
