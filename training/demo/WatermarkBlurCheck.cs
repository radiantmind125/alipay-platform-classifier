#nullable enable

using System;
using System.Collections.Generic;
using System.Globalization;
using System.Runtime.InteropServices;
using OpenCvSharp;

namespace Ssp
{
    public enum WatermarkBlurVerdict
    {
        CannotDetermine = 0,   // 判不了(不是转账凭证这种带水印的白卡片 / 量不准), 走正常流程
        Ok = 1,                // 水印清楚
        Suspicious = 2,        // 水印比字糊很多
    }

    public sealed class WatermarkBlurResult
    {
        public WatermarkBlurVerdict Verdict;
        public bool Found;               // 找到了支付宝水印格子(平均格子像支付宝水印)
        public int Background = -1;      // 卡片底色(240~255), 没量到 -1
        public double Card;              // 白卡片占整图
        public double Light;             // 卡片上浅灰(水印)占比 %
        public double AcX, AcY;          // 缩小图上横 / 竖周期的自相关峰
        public double PeriodX, PeriodY;  // 原图上水印格子的周期(像素)
        public double TilesPerCell;      // 平均格子每格叠了几次
        public double Amplitude;         // 平均格子水印深浅
        public double Corr;              // 平均格子和支付宝水印参考格子的相关
        public double WatermarkEdge;     // 水印边宽(像素)
        public double TextEdge;          // 字边宽(像素)
        public double Ratio;             // 水印边宽 / 字边宽
        public string Reason = "";
    }

    /// <summary>
    /// 转账凭证 白卡片上的 支付宝 水印模糊检查(2026-12-18, 经理 1220: 假图的水印很模糊)。
    ///
    /// 真图: 白卡片(255)上铺满 支付宝 ALIPAY 水印格子(只比底色暗 5 左右), 正方形格子, 水印的边和字一样硬。
    /// 假图: 格子还在, 样子也对, 但水印糊成一团(ALIPAY 看不清), 字却是清楚的 —— 水印层是另外贴上去的低清图。
    /// 真图不管怎么转发、缩放、压缩, 水印和字是同一张图, 一起变糊, 两个边宽的比值变化不大; 只有水印单独糊才会比值很大。
    ///
    /// 做法(和 training/wm_blur_scan.py 的 measure_img 一步一步对应, 改一边要同步改另一边):
    ///  1. 灰度; 灰度 &gt;= 240 的占比 &lt; 15% 不判。底色 bgw = 240~255 里最多的灰度。
    ///  2. 白卡片: 离深色字(&lt; bgw - 40, 7x7 膨胀)远、灰度 &gt;= bgw - 8 的像素, 周围 k x k(k = max(15, W/36 取奇数))里
    ///     占 &gt;= 60% 的才算; 占整图 &lt; 15% 不判。卡片上 bgw - 8 ~ bgw - 2 的浅灰占比 &lt; 2% 不判(没水印)。
    ///  3. 找格子: 浅灰层 clip(bgw - 灰度, 0, 8) 缩到 200 宽, 自相关(DFT)找横竖周期, 峰 &gt;= 0.35, 横竖差 &lt;= 3%(正方)。
    ///  4. 原图细化周期(P 附近、k*P 附近找相关峰), 周期 &lt; 40 像素不判; 卡片上每个像素按周期折回一个格子求平均 -&gt; 平均格子,
    ///     每格平均叠 &gt;= 6 次、空格 &lt;= 1%。
    ///  5. 平均格子缩到 96x96 跟内嵌的支付宝水印参考格子(清楚 / 高斯 1 / 2 / 3 四个)环形相关, 最大值 &gt;= 0.85、
    ///     深浅(99.5% 分位 - 5% 分位) &gt;= 3, 才算找到支付宝水印。
    ///  6. 水印边宽 ew = 深浅 / 平均格子梯度 99.5% 分位; 字边宽 tw = (底色 - 字芯 2% 分位) / 字边上梯度 99.5% 分位。
    ///     比值 = ew / tw: &gt;= 2.7 且 ew &gt;= 4.5 可疑; &lt;= 1.8 正常; 中间不判。
    ///
    /// 服务器 11 月白图普查(随机 14 万张, 转账凭证 1 万多张): 判可疑 21 张, 全部是水印糊、字清楚的图(其中 4 单是同一张图,
    /// 1 张字体不对); 判正常的最大比值 1.75(压缩到质量 60 的真图)。真图缩小一半再压到质量 50 也只到 2.3。
    ///
    /// ★ 传上传的原图。只读入参, 无静态可变状态, 可多线程调用。从文件读图请用 ImreadModes.Color。
    /// </summary>
    public static class WatermarkBlurCheck
    {
        /// <summary>水印边宽 / 字边宽 &gt;= 这个值(且水印边宽 &gt;= EdgeSuspicious)判可疑。</summary>
        public const double RatioSuspicious = 2.7;
        /// <summary>判可疑时水印边宽至少这么多像素。</summary>
        public const double EdgeSuspicious = 4.5;
        /// <summary>水印边宽 / 字边宽 &lt;= 这个值判正常。</summary>
        public const double RatioOk = 1.8;

        const double BrightMin = 0.15;
        const double CardMin = 0.15;
        const double LightMin = 0.02;
        const int DsW = 200;
        const double AcMin = 0.35;
        const double PerLo = 0.10, PerHi = 0.45;
        const double SquareTol = 0.03;
        const double MinTiles = 6.0;
        const double MinPeriod = 40.0;
        const int NRef = 96;
        const double CorrMin = 0.85;
        const double AmpMin = 3.0;
        static readonly double[] RefSigmas = { 0.0, 1.0, 2.0, 3.0 };

        // 参考格子: 23 张清楚的真图的平均格子, 96x96 灰度 PNG(255 = 水印最深), 和 wm_blur_scan.py 里的 REF_PNG_B64 一样
        const string RefPngB64 =
            "iVBORw0KGgoAAAANSUhEUgAAAGAAAABgCAAAAADH8yjkAAAMr0lEQVRo3q1aCXhU1RW+5703L5N9RyGBkIQtGAMUZDOlqRIiAiIo"
            + "KkEraLXaCigqCKGClqqAoEYR26+AUmxEUZQIZYuCIIQlECAJJGEJkISQfWbIJLO907fMm3lvtkxC7zdf3nbvufds/zn33BCNl8Y6"
            + "mvAU+EiJod1obG5taWlqadXpdHr9V6EUIzT2wbp1MRqNcKudeflJRhMSyt/SQmMYjYZmKc8NKLA3/iHuT6/3pQkQKwDhWigNfwtx"
            + "liJgaIoatKrj3WuaECvfDWuGph9LeqGtRiZC0/yP70yQOBoIf9B+lRqd9crsCEIszTQCMezYPihC6MDEH60H/mZIxtLj+Jv5UGUj"
            + "aD7++6z+1/aaiGIwhd4asV/jZi0bxiAxb17SksaVbqvPTqQEDkhk6tFG5LBx32kbF7QkA2tbOc7Q1HPzdqOSCrCK2VBmAsHBjSb+"
            + "b5mM8FA5szz4OXLliXuCLyZreMkRwI9Xmzi+FxKIyq+I1L95zYYUxanFQVPEc7OLiH3ijXRGnDvkTIn5ZK/597T8uLxfIogdUirL"
            + "+Q8CQWtfTe5T92EpxyGqyTDEjQNQvsrMiaZAfKl95Gur9VrM91uKTMXjxGEQ9nzJJWmg+cqD7Oe2QJ4ZVA7nH3glq3SsWj6B0KWp"
            + "QIljsCWv1WJqrD4eX2FumcECIP+jqs/IQ6Zt23Sq2OxGABgP9BVrCLhLEDbfgztwIC7/nU0265rIK0c7+BGIxpuHtp0B++CKy6ct"
            + "iO6SRsZVJqo5YICWtwNejfrC/OcGtPVOmPFkL1v6cdstYuSqv93XbOSVKlFtf+eGNAhc6IBGqQJwnSHxm77CQ1suMyml/O2wCVkM"
            + "4QqepiZqLhqNtbwFkaCQVqs0AF1J2CdggKikpO7AvP4K74lovZyABbsjXwqlLbd+3XRIFBqhg0NG02kjP9uBKiNxkQfQxGdL3JYo"
            + "DSlYsfh+Slf1w+FKHUc0mvgB0GuyNoWhYc8zZu/DBQ4QHNaJ7gtgFryqEc207kaa7kDe1eu26Niz5KmsuCRCsYJ6yI3sEiUHrgww"
            + "KItHfZGbJS/oJdGS7+hxfuNX0X1eCIlpm60ZM17oyIndGQ26+5KDPjLo8hHsDiI7ytUNmYNE3TUtOvPk5H6hgIe52LE2mRCN+0vR"
            + "l4xVSCEgjALnpNmqvzDw86Bpzdk/Lh4WTqHtEBetRbvNEK61yIcKeDqUy7P7k+2LXBs/dene514OESCoo5BMCwFZ1K2r830yAJS0"
            + "cHCXn0Nb7Vsr+PhTGT83lBY6FpbFD6Pt8QTq39/S5JM+4eOWBGZujYAc1Go3VPK3wSHiY8dmy8sjQAx4lOnAs1tMnsYqGqNet8Jm"
            + "nRzZNrMr2J7BVor/aPr3sdQsSgRprmHtvhoknTQalPJAz6jHVQ+I73XM2hvbr+blDnqzn2AKxLT3rd26TumDoARwLB69oCp155fD"
            + "Ln9gHnLqcsOY7FGC3ri6dbtqOyUvIAUQQE8opHqBbZgRm8IVXXp41qxE4C3Ykr/mBx3xowHQ0gRiTBEdyuOyIGzhsywx6KIks27+"
            + "eUU9IejnBE60RR/9IjePpLBdACywVK0+ovOoNA9m6gz6nfTtsKYHgY1PWEC/fXlRO/GPAd6KiBj+EH3ETWn+6poMxsyH90vLt9Zw"
            + "Hgb4NFOlf3nRODFdC4imLe1bVx4z+knbLlw5WQSvbiD7IDv4DmI9qesKeQGMQDKcrg0jfmoOCCMlgZIddWMScJnNTbSMI3Z2awbs"
            + "5IXIgWMdoM4uuik09XiKAsW0StNDAnD79EWs85jauUa37qmGvzDg0A3KiCFL5/ZkJOem6JA+yvmfnbvbo2+nBAwotAl2PVPoRWy+"
            + "rdRDcgtCPJDQqJOxXhcKCK65gipFFTz5NtTpB1wDwa6suMvWRKls6v+6egdUQOekPVgU+unrtCIAQOfGgl00XpA2IOisIHijj55n"
            + "9UvJ4L49RndTRQ9i88f8GPAGagid6dgvaSngGj3iYfctVPI3RgGnogZBzQJ23wPElVOMuFB08owqe0LoJqzKvkUxDvpursbzxomV"
            + "HQTvGsHOQJCRqkMgWYXCHsFOWdAR11XwBnXQB1naoPwmSwok+HZITA5JgJ6M25VRjkJ3RlEOmNIIUGAJOhME7AyRJPXRFMgzg0Kl"
            + "Ug4J9phNqXwaiItOwHsQEQtSDtko4qUjk1Sxjb5NHjztYRhZFuIe3HP04zfTvpMyVEITqA2OAWc2oXJhpzeglPZ1BijOKpryI8hZ"
            + "Bfg0ba/rR/dbVNgAjw0MhehYNygcARWZga/9FbqAt0vNgKaGi+pE5Dhhma4bF8ma3N+7syDveeQNk7SmoFn01yW1XjaWdquQqo7Y"
            + "RTcWighIpSx7luk16ZRVYaaSU4OyZqREK/+TAeq3U/YnPDwggrZWjChDpxU7S5NAVG+6GouHfjx+fN/vvk9gkrK/V2hZ8gAXWOpO"
            + "lgqBEaaaNw9RV5kBS04Hmc1IFBs12fWw+zNQUfdZNmyoIr9bAP1upD/69c8i4HBu5TZnEQa5rsSDgGE5ge8f1Uc/MGcPUz/j1XPl"
            + "gMQBwMRjjiH6gl+c8CODX5sct3wvfc+s6cc3Mavuyt1rGH7O5PREiRQojROc8N0ZA5rU602hmYnWsB4Zr/XWjJpPP//uj7Z5S03n"
            + "rJ6WAoro5mflYOqHsQfbrqbt/Gbh+B0t/dlh9KR/Wp5YFD2yrcSmrteBM9L4CPxuCBicOzBeH1NY1JEduHh368MsTa/nTrWkx5n1"
            + "B00ALosH2Z+hC6l30oioca0F9VPOfdA8JIelg6mQ+WMZuPJ6jg58bTLBT4QgbKEBQqODOtbmaefmlk/bgKBnTugb1l60hRutnOeq"
            + "MFJiiRd9gymEER1CVE5m8ZBk06INqF2X/N5RXe/3Sbnxwqo4hkndNoQVjwsVjWUDxKPGAOEiHR66NceZX9r29Vo2/dPCxZGP6TqK"
            + "R9Pap1IYimYGkvO7HgoMCA0aVDxGOrUUzh8Z+3GmdKCpYQP4B9r3BKE/tP8cknkyb1QQE7Onw7gxgtZQ/OewR+k+S8/Zeq7uV3//"
            + "/hplVqlULTgisgM8UHmeJ5r/9OTAI0PKVk94qPFa4+jwfq0nOH5c+J9n04VCeS9g0tQ+hsOcWmOOOCrsQ9HlqNNV91b2Qe3l737K"
            + "WnlvRuXBqxOD4opuEBi+JHklLTiuqXR/a0r4ThO6p8fEXk4CZUBX1N/sRW6aDJ7CjI7fAwF3x46JKohN6TH0Jx01y7L8Aj0hqJEf"
            + "31ZS8njwr+jix+gMCuCpBC5Uy4Q6pHbGpFJzZri2T8WhQ9q06DTDJ0n9Y41FlnO/6MPob8aVtlj5kFwXYzqiSowcBxVEOKBEVeB1"
            + "9om497ot+S8zK441TI2jAkeVlZ5sjsz/V43+gcD++26YLGQQPeeu0ZGVHbzCTp20qFlXlCA9rV1odPq8ee3JC8I/+5azDE46ExcV"
            + "dqC5aP9PTcQ8kz2wxcIPbCcLd884s3sUy8jH5F1pTMR/DG211zfGxaxaFzVsyvDTnGkZK36Z/cuiZMGEaZZOHFUdQhIOWrtVTLAE"
            + "j2e0zTnh8+b031528Wbx2DsSyy4LRta067+Ge5MaLXyf/sV5SbHJmu5xEPXXpjajPrdY194wmBeb5jUT7ogRnY/u8/yxovXhNENb"
            + "p1/5zqjzkns7leGJO2rE2+n7uDuphC+r7rZ+3sD3uTahR3xYYQf/LfCDsSsuvHj2IlDmtXs516RVPjhy7qHBNdnjW8i4d3u+kbPT"
            + "euTlNQVmqS5Ut6BSk50qfLfV3llTV1XLZ9fWXYo9YaeVHcX2BpJzTuTScyd+lFdOwmib+Mn2y0cv7rgu0LHkZbwRsv6s/cxdeYKj"
            + "2CSpCiByYhscTtDaJIB3QI9b4x4Pyt95A+G9+UeyG4gmmmsICm+0TK0r5F102qd/33gLCKPCF49phRIrqNgXJhFofesIR9BcHTGp"
            + "ZvvE9QXNNZFY9UAoxE5vWHTCAPTk5BkNBPd9+dj+80Q4sHYJuajOIBXbAyABw5cO0fKyLn+10Ca86NGx4A/R2KEPiG4KoNpvHTu4"
            + "6yb/duTKw6sMCAPnbS6UTsTB+wEXEOVWLWzh5D4SupZMr5eU1isrMyKqf4Dx0s2yXYYyKShS4zau+gcvJFoQpPLIXbWZcG44UVID"
            + "QOrTM4V/bODxDa2frL5lFxoblvDhoNytDQYzrxYJkIOXps8/jZKd07RbBgWupXLpEp354X3iYa24NR/aXmjHP6vx7mfOL7zabkPS"
            + "c/mlZtHBLzxy67idFOMxjss5i3NaeuBLU0OJRcBXMSlmZx44ZV9P6BzY3CCugs0yLzULQ+vmVstD/wdDyXadBynrVQAAAABJRU5E"
            + "rkJggg==";

        static readonly Lazy<double[][]> Refs = new Lazy<double[][]>(BuildRefs, true);

        /// <param name="image">8 位图, 1 / 3 / 4 通道(灰度 / BGR / BGRA)。别的位深 / 通道数返回 CannotDetermine。
        /// 传进来的 Mat 不会被修改, 也不会被释放。</param>
        public static WatermarkBlurResult Check(Mat image)
        {
            if (image == null) throw new ArgumentNullException(nameof(image));
            var res = new WatermarkBlurResult { Verdict = WatermarkBlurVerdict.CannotDetermine };
            if (image.Empty()) { res.Reason = "图为空"; return res; }
            if (image.Depth() != MatType.CV_8U) { res.Reason = "不是 8 位图, 不判"; return res; }
            int cn = image.Channels();
            if (cn != 1 && cn != 3 && cn != 4) { res.Reason = $"不支持 {cn} 通道, 不判"; return res; }
            int W = image.Width, H = image.Height;
            var g = new byte[(long)W * H];
            using (var gray = new Mat())
            {
                if (cn == 1) image.CopyTo(gray);
                else Cv2.CvtColor(image, gray, cn == 4 ? ColorConversionCodes.BGRA2GRAY : ColorConversionCodes.BGR2GRAY);
                Marshal.Copy(gray.Data, g, 0, g.Length);    // 新分配(或 CopyTo 出来)的 Mat, 连续
            }
            return Run(g, W, H, res);
        }

        // ------------------------------------------------------------------ 小工具

        /// <summary>和 numpy 版 _pct 一样: 排序后线性插值的分位数</summary>
        static double Pct(double[] a, double q)
        {
            int n = a.Length;
            if (n == 0) return 0.0;
            var s = (double[])a.Clone();
            Array.Sort(s);
            double pos = (n - 1) * q / 100.0;
            int i = (int)Math.Floor(pos);
            int j = Math.Min(i + 1, n - 1);
            return s[i] + (s[j] - s[i]) * (pos - i);
        }

        /// <summary>同上, 值是 0~255 的整数时用直方图(结果和排序一样)</summary>
        static double PctHist(long[] hist, long n, double q)
        {
            if (n == 0) return 0.0;
            double pos = (n - 1) * q / 100.0;
            long i = (long)Math.Floor(pos);
            long j = Math.Min(i + 1, n - 1);
            int vi = KthHist(hist, i), vj = KthHist(hist, j);
            return vi + (vj - vi) * (pos - i);
        }

        static int KthHist(long[] hist, long k)
        {
            long acc = 0;
            for (int v = 0; v < hist.Length; v++) { acc += hist[v]; if (acc >= k + 1) return v; }
            return hist.Length - 1;
        }

        static double[] Unit(double[] t)
        {
            double mean = 0;
            foreach (var v in t) mean += v;
            mean /= t.Length;
            var o = new double[t.Length];
            double ss = 0;
            for (int i = 0; i < t.Length; i++) { o[i] = t[i] - mean; ss += o[i] * o[i]; }
            double d = Math.Max(Math.Sqrt(ss), 1e-12);
            for (int i = 0; i < o.Length; i++) o[i] /= d;
            return o;
        }

        static Mat MatF64(double[] a, int rows, int cols)
        {
            var m = new Mat(rows, cols, MatType.CV_64FC1);
            Marshal.Copy(a, 0, m.Data, a.Length);
            return m;
        }

        static Mat MatF32(float[] a, int rows, int cols)
        {
            var m = new Mat(rows, cols, MatType.CV_32FC1);
            Marshal.Copy(a, 0, m.Data, a.Length);
            return m;
        }

        static double[] ToF64(Mat m)
        {
            var a = new double[(long)m.Rows * m.Cols];
            if (m.Type() == MatType.CV_64FC1) { Marshal.Copy(m.Data, a, 0, a.Length); return a; }
            var f = new float[a.Length];
            Marshal.Copy(m.Data, f, 0, f.Length);
            for (int i = 0; i < f.Length; i++) a[i] = f[i];
            return a;
        }

        static double[][] BuildRefs()
        {
            var png = Convert.FromBase64String(RefPngB64);
            using var u8 = Cv2.ImDecode(png, ImreadModes.Grayscale);
            int n = u8.Rows;
            var u = new byte[n * n];
            Marshal.Copy(u8.Data, u, 0, u.Length);
            var outs = new double[RefSigmas.Length][];
            for (int r = 0; r < RefSigmas.Length; r++)
            {
                double s = RefSigmas[r];
                var t = new double[n * n];
                if (s > 0)
                {
                    // 3x3 平铺后高斯, 取中间一块 = 环形高斯
                    int k = (int)(2 * Math.Ceiling(3 * s) + 1);
                    var big = new float[9 * n * n];
                    for (int y = 0; y < 3 * n; y++)
                        for (int x = 0; x < 3 * n; x++)
                            big[y * 3 * n + x] = u[(y % n) * n + (x % n)];
                    using var bm = MatF32(big, 3 * n, 3 * n);
                    using var bb = new Mat();
                    Cv2.GaussianBlur(bm, bb, new Size(k, k), s, s, BorderTypes.Reflect101);
                    var b = new float[9 * n * n];
                    Marshal.Copy(bb.Data, b, 0, b.Length);
                    for (int y = 0; y < n; y++)
                        for (int x = 0; x < n; x++)
                            t[y * n + x] = b[(y + n) * 3 * n + x + n];
                }
                else
                {
                    for (int i = 0; i < t.Length; i++) t[i] = u[i];
                }
                outs[r] = Unit(t);
            }
            return outs;
        }

        /// <summary>环形互相关的最大值(两个都已经去均值、归一)</summary>
        static double XcorrMax(double[] a, double[] b, int n)
        {
            using var ma = MatF64(a, n, n);
            using var mb = MatF64(b, n, n);
            using var fa = new Mat();
            using var fb = new Mat();
            using var p = new Mat();
            using var c = new Mat();
            Cv2.Dft(ma, fa, DftFlags.ComplexOutput);
            Cv2.Dft(mb, fb, DftFlags.ComplexOutput);
            Cv2.MulSpectrums(fa, fb, p, DftFlags.None, true);
            Cv2.Idft(p, c, DftFlags.RealOutput | DftFlags.Scale);
            Cv2.MinMaxLoc(c, out double _, out double mx);
            return mx;
        }

        /// <summary>带掩码的归一化自相关(DFT), 返回 ph x pw 的数组(按行)</summary>
        static double[] AutoCorr(double[] z, double[] m, int H, int W, out int ph, out int pw)
        {
            ph = Cv2.GetOptimalDFTSize(2 * H);
            pw = Cv2.GetOptimalDFTSize(2 * W);
            var zp = new double[(long)ph * pw];
            var mp = new double[(long)ph * pw];
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++) { zp[(long)y * pw + x] = z[(long)y * W + x]; mp[(long)y * pw + x] = m[(long)y * W + x]; }
            double[] ac, cnt;
            using (var mz = MatF64(zp, ph, pw))
            using (var mm = MatF64(mp, ph, pw))
            using (var F = new Mat())
            using (var M = new Mat())
            using (var P1 = new Mat())
            using (var P2 = new Mat())
            using (var A1 = new Mat())
            using (var A2 = new Mat())
            {
                Cv2.Dft(mz, F, DftFlags.ComplexOutput);
                Cv2.Dft(mm, M, DftFlags.ComplexOutput);
                Cv2.MulSpectrums(F, F, P1, DftFlags.None, true);
                Cv2.MulSpectrums(M, M, P2, DftFlags.None, true);
                Cv2.Idft(P1, A1, DftFlags.RealOutput | DftFlags.Scale);
                Cv2.Idft(P2, A2, DftFlags.RealOutput | DftFlags.Scale);
                ac = ToF64(A1);
                cnt = ToF64(A2);
            }
            double c0 = cnt[0];
            for (long i = 0; i < ac.Length; i++)
                ac[i] = cnt[i] > 0.25 * c0 ? ac[i] / Math.Max(cnt[i], 1e-9) : 0.0;
            double a0 = Math.Max(ac[0], 1e-12);
            for (long i = 0; i < ac.Length; i++) ac[i] /= a0;
            return ac;
        }

        /// <summary>自相关一条线上找周期: lo 以后最高的局部峰, 再看一半位置有没有够高的峰(防止找成 2 倍周期)</summary>
        static bool AxisPeriod(double[] line, int lo, int hi, out double period, out double peak)
        {
            period = 0; peak = 0;
            int n = line.Length;
            hi = Math.Min(hi, n - 2);
            var lm = new List<(int I, double V)>();
            double best = -9.0;
            int bi = -1;
            for (int i = Math.Max(2, lo / 2 - 2); i < hi; i++)
            {
                double a = line[i - 1], b = line[i], c = line[i + 1];
                if (b >= a && b >= c)
                {
                    lm.Add((i, b));
                    if (i >= lo && b > best) { best = b; bi = i; }
                }
            }
            if (bi < 0) return false;
            for (int rep = 0; rep < 2; rep++)
            {
                int ci = -1;
                double cv = 0;
                foreach (var (i, v) in lm)
                {
                    if (Math.Abs(i - bi / 2.0) <= Math.Max(2.0, 0.04 * bi) && v >= 0.5 * best && v >= 0.15)
                        if (ci < 0 || v > cv || (v == cv && i < ci)) { ci = i; cv = v; }
                }
                if (ci < 0) break;
                bi = ci; best = cv;
            }
            {
                double a = line[bi - 1], b = line[bi], c = line[bi + 1];
                double d = a - 2 * b + c;
                double off = d >= 0 ? 0.0 : 0.5 * (a - c) / d;
                period = bi + off;
                peak = best;
            }
            return true;
        }

        /// <summary>原图上错开 s 像素(axis 1 = 横, 0 = 竖)的相关, 两边都在卡片上的像素平均; 重叠 &lt; 1000 个返回 null</summary>
        static double? CorrShift(double[] z, bool[] m, int H, int W, int s, int axis)
        {
            double sum = 0;
            long n = 0;
            if (axis == 1)
            {
                if (s >= W) return null;
                for (int y = 0; y < H; y++)
                {
                    long r = (long)y * W;
                    for (int x = 0; x + s < W; x++)
                        if (m[r + x] && m[r + x + s]) { sum += z[r + x] * z[r + x + s]; n++; }
                }
            }
            else
            {
                if (s >= H) return null;
                for (int y = 0; y + s < H; y++)
                {
                    long r = (long)y * W, r2 = (long)(y + s) * W;
                    for (int x = 0; x < W; x++)
                        if (m[r + x] && m[r2 + x]) { sum += z[r + x] * z[r2 + x]; n++; }
                }
            }
            if (n < 1000) return null;
            return sum / n;
        }

        static double? PeakNear(double[] z, bool[] m, int H, int W, double center, int axis)
        {
            int c0 = (int)Math.Floor(center + 0.5);
            if (c0 - 3 < 1) return null;
            var vals = new double[7];
            for (int k = 0; k < 7; k++)
            {
                var v = CorrShift(z, m, H, W, c0 - 3 + k, axis);
                if (v == null) return null;
                vals[k] = v.Value;
            }
            int i = 0;
            for (int k = 1; k < 7; k++) if (vals[k] > vals[i]) i = k;
            if (!(0 < i && i < 6)) return null;
            double a = vals[i - 1], b = vals[i], c = vals[i + 1];
            double d = a - 2 * b + c;
            double off = d >= 0 ? 0.0 : 0.5 * (a - c) / d;
            return c0 - 3 + i + off;
        }

        /// <summary>和 Python 的 a // b(浮点)一样</summary>
        static double PyFloorDiv(double a, double b)
        {
            double mod = a % b;                       // 和 C 的 fmod 一样
            double div = (a - mod) / b;
            if (mod != 0 && ((b < 0) != (mod < 0))) div -= 1.0;
            if (div != 0)
            {
                double fd = Math.Floor(div);
                if (div - fd > 0.5) fd += 1.0;
                return fd;
            }
            return 0.0;
        }

        static double Refine(double[] z, bool[] m, int H, int W, double P, int axis, int extent)
        {
            int kmax = Math.Max(1, (int)PyFloorDiv(0.6 * extent, P));
            var ks = kmax > 1 ? new[] { 1, kmax } : new[] { 1 };
            foreach (int kk in ks)
            {
                var r = PeakNear(z, m, H, W, kk * P, axis);
                if (r == null) break;
                P = r.Value / kk;
            }
            return P;
        }

        static string F2(double v) => v.ToString("F2", CultureInfo.InvariantCulture);

        // ------------------------------------------------------------------ 主流程

        static WatermarkBlurResult Run(byte[] g, int W, int H, WatermarkBlurResult res)
        {
            long N = (long)W * H;
            // 1. 底色
            long nb = 0;
            var hb = new long[256];
            foreach (var v in g) if (v >= 240) { nb++; hb[v]++; }
            if ((double)nb / N < BrightMin) { res.Reason = "白的太少"; return res; }
            int bgw = 240;
            for (int v = 241; v < 256; v++) if (hb[v] > hb[bgw]) bgw = v;
            res.Background = bgw;

            // 2. 白卡片
            bool[] near;
            using (var dk = new Mat(H, W, MatType.CV_8UC1))
            using (var nr = new Mat())
            using (var ker = Mat.Ones(7, 7, MatType.CV_8UC1))
            {
                var d8 = new byte[N];
                for (long i = 0; i < N; i++) d8[i] = (byte)(g[i] < bgw - 40 ? 1 : 0);
                Marshal.Copy(d8, 0, dk.Data, d8.Length);
                Cv2.Dilate(dk, nr, ker);
                Marshal.Copy(nr.Data, d8, 0, d8.Length);
                near = new bool[N];
                for (long i = 0; i < N; i++) near[i] = d8[i] > 0;
            }
            var Mk = new float[N];
            for (long i = 0; i < N; i++) Mk[i] = !near[i] && g[i] >= bgw - 8 ? 1f : 0f;
            int k = Math.Max(15, (W / 36) | 1);
            var C = new bool[N];
            long nC = 0;
            using (var mm = MatF32(Mk, H, W))
            using (var dn = new Mat())
            {
                Cv2.BoxFilter(mm, dn, MatType.CV_32F, new Size(k, k), null, true, BorderTypes.Reflect101);
                var dens = new float[N];
                Marshal.Copy(dn.Data, dens, 0, dens.Length);
                for (long i = 0; i < N; i++) if (dens[i] >= 0.6f && Mk[i] > 0) { C[i] = true; nC++; }
            }
            res.Card = (double)nC / N;
            if (res.Card < CardMin) { res.Reason = "白卡片太小"; return res; }
            var hh = new long[256];
            for (long i = 0; i < N; i++) if (C[i]) hh[g[i]]++;
            double light = 0;
            for (int v = bgw - 8; v < bgw - 1; v++) light += (double)hh[v] / nC;
            res.Light = light * 100;
            if (light < LightMin) { res.Reason = "卡片上没有浅灰(没水印)"; return res; }
            var layer = new float[N];
            for (long i = 0; i < N; i++) layer[i] = Math.Min(Math.Max(bgw - g[i], 0), 8);

            // 3. 缩小找格子
            int Ws = Math.Min(DsW, W);
            int Hs = (int)(H * (double)Ws / W + 0.5);
            // 缩小后不到 500 个像素(极扁的图, 比如 1000x2), 卡片肯定不到 500, 结果和下面一样; 先返回, 免得缩成 0 高报错
            if ((long)Ws * Hs < 500) { res.Reason = "卡片太小"; return res; }
            double[] zs, ms;
            {
                var zl = new float[N];
                var cf = new float[N];
                for (long i = 0; i < N; i++) if (C[i]) { zl[i] = layer[i]; cf[i] = 1f; }
                if (Ws < W)
                {
                    using var a1 = MatF32(zl, H, W);
                    using var a2 = MatF32(cf, H, W);
                    using var b1 = new Mat();
                    using var b2 = new Mat();
                    Cv2.Resize(a1, b1, new Size(Ws, Hs), 0, 0, InterpolationFlags.Area);
                    Cv2.Resize(a2, b2, new Size(Ws, Hs), 0, 0, InterpolationFlags.Area);
                    zs = ToF64(b1);
                    ms = ToF64(b2);
                }
                else
                {
                    zs = new double[N]; ms = new double[N];
                    for (long i = 0; i < N; i++) { zs[i] = zl[i]; ms[i] = cf[i]; }
                    Hs = H;
                }
            }
            int ns = Ws * Hs;
            var mv = new double[ns];
            long nmv = 0;
            double sumz = 0;
            for (int i = 0; i < ns; i++)
            {
                if (ms[i] > 0.5) { mv[i] = 1.0; nmv++; zs[i] = zs[i] / Math.Max(ms[i], 1e-6); sumz += zs[i]; }
                else zs[i] = 0.0;
            }
            if (nmv < 500) { res.Reason = "卡片太小"; return res; }
            double mu = sumz / nmv;
            for (int i = 0; i < ns; i++) zs[i] = mv[i] > 0 ? zs[i] - mu : 0.0;
            var ac = AutoCorr(zs, mv, Hs, Ws, out int ph, out int pw);
            int lo = Math.Max(3, (int)(PerLo * Ws)), hi = (int)(PerHi * Ws);
            var rowL = new double[pw / 2];
            for (int x = 0; x < rowL.Length; x++) rowL[x] = ac[x];
            var colL = new double[ph / 2];
            for (int y = 0; y < colL.Length; y++) colL[y] = ac[(long)y * pw];
            if (!AxisPeriod(rowL, lo, hi, out double rxp, out double rxv) || !AxisPeriod(colL, lo, hi, out double ryp, out double ryv))
            {
                res.Reason = "找不到水印格子"; return res;
            }
            double px = rxp * W / Ws, py = ryp * H / Hs;
            res.AcX = rxv; res.AcY = ryv;
            if (Math.Min(rxv, ryv) < AcMin) { res.Reason = "格子太弱"; return res; }
            if (Math.Abs(py / px - 1) > SquareTol) { res.Reason = "格子不是正方的"; return res; }

            // 4. 原图细化周期, 叠格子
            int xmin = W, xmax = -1, ymin = H, ymax = -1;
            double sl = 0;
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                {
                    long i = (long)y * W + x;
                    if (!C[i]) continue;
                    if (x < xmin) xmin = x;
                    if (x > xmax) xmax = x;
                    if (y < ymin) ymin = y;
                    if (y > ymax) ymax = y;
                    sl += layer[i];
                }
            double muf = sl / nC;
            var zf = new double[N];
            for (long i = 0; i < N; i++) zf[i] = C[i] ? layer[i] - muf : 0.0;
            double Px = Refine(zf, C, H, W, px, 1, xmax - xmin + 1);
            double Py = Refine(zf, C, H, W, py, 0, ymax - ymin + 1);
            res.PeriodX = Px; res.PeriodY = Py;
            if (Math.Min(Px, Py) < MinPeriod) { res.Reason = "图太小(格子 < 40 像素)"; return res; }
            int tx = (int)Math.Floor(Px + 0.5), ty = (int)Math.Floor(Py + 0.5);
            var sAcc = new double[(long)tx * ty];
            var nAcc = new long[(long)tx * ty];
            for (int y = 0; y < H; y++)
            {
                long by = Math.Min((long)((y % Py) / Py * ty), ty - 1);
                for (int x = 0; x < W; x++)
                {
                    long i = (long)y * W + x;
                    if (!C[i]) continue;
                    long bx = Math.Min((long)((x % Px) / Px * tx), tx - 1);
                    long idx = by * tx + bx;
                    sAcc[idx] += layer[i];
                    nAcc[idx]++;
                }
            }
            double ntile = (double)nC / ((long)tx * ty);
            res.TilesPerCell = ntile;
            long nEmpty = 0;
            foreach (var c in nAcc) if (c == 0) nEmpty++;
            if (ntile < MinTiles || nEmpty * 100 > (long)tx * ty) { res.Reason = "格子叠得太少"; return res; }
            var A = new double[(long)tx * ty];
            for (long i = 0; i < A.Length; i++) A[i] = nAcc[i] == 0 ? 0.0 : sAcc[i] / Math.Max(nAcc[i], 1);
            if (nEmpty > 0)
            {
                var ne = new double[A.Length - nEmpty];
                long j = 0;
                for (long i = 0; i < A.Length; i++) if (nAcc[i] != 0) ne[j++] = A[i];
                double med = Pct(ne, 50);
                for (long i = 0; i < A.Length; i++) if (nAcc[i] == 0) A[i] = med;
            }
            double amp = Pct(A, 99.5) - Pct(A, 5);
            res.Amplitude = amp;

            // 5. 像不像支付宝水印
            double[] t96;
            {
                var af = new float[A.Length];
                for (long i = 0; i < A.Length; i++) af[i] = (float)A[i];
                using var am = MatF32(af, ty, tx);
                using var r96 = new Mat();
                Cv2.Resize(am, r96, new Size(NRef, NRef), 0, 0, InterpolationFlags.Area);
                t96 = Unit(ToF64(r96));
            }
            double corr = double.MinValue;
            foreach (var r in Refs.Value) corr = Math.Max(corr, XcorrMax(r, t96, NRef));
            res.Corr = corr;

            // 6. 水印边宽 / 字边宽
            var gm = new double[A.Length];
            for (int y = 0; y < ty; y++)
                for (int x = 0; x < tx; x++)
                {
                    double gx = (A[(long)y * tx + (x + 1) % tx] - A[(long)y * tx + (x - 1 + tx) % tx]) / 2;
                    double gy = (A[(long)((y + 1) % ty) * tx + x] - A[(long)((y - 1 + ty) % ty) * tx + x]) / 2;
                    gm[(long)y * tx + x] = Math.Sqrt(gx * gx + gy * gy);
                }
            double ew = amp / Math.Max(Pct(gm, 99.5), 1e-9);
            res.WatermarkEdge = ew;
            int y0 = ymin, y1 = ymax + 1, x0 = xmin, x1 = xmax + 1;
            var hd = new long[256];
            long nd = 0;
            for (int y = y0; y < y1; y++)
                for (int x = x0; x < x1; x++)
                {
                    byte v = g[(long)y * W + x];
                    if (v < bgw - 40) { hd[v]++; nd++; }
                }
            if (nd < 200) { res.Reason = "卡片上字太少"; return res; }
            double core = PctHist(hd, nd, 2);
            var tg = new List<double>();
            for (int y = y0 + 1; y < y1 - 1; y++)
                for (int x = x0 + 1; x < x1 - 1; x++)
                {
                    long i = (long)y * W + x;
                    if (!near[i]) continue;
                    double gx = ((double)g[i + 1] - g[i - 1]) / 2;
                    double gy = ((double)g[i + W] - g[i - W]) / 2;
                    tg.Add(Math.Sqrt(gx * gx + gy * gy));
                }
            double tw = (bgw - core) / Math.Max(Pct(tg.ToArray(), 99.5), 1e-9);
            res.TextEdge = tw;
            double ratio = ew / Math.Max(tw, 1e-9);
            res.Ratio = ratio;
            if (corr < CorrMin || amp < AmpMin) { res.Reason = "平均格子不像支付宝水印"; return res; }
            res.Found = true;
            if (ratio >= RatioSuspicious && ew >= EdgeSuspicious)
            {
                res.Verdict = WatermarkBlurVerdict.Suspicious;
                res.Reason = $"可疑: 水印模糊, 水印边宽 {F2(ew)} 像素, 字边宽 {F2(tw)} 像素, 比值 {F2(ratio)}" +
                             $"(真图一般 1 左右, >= {RatioSuspicious.ToString(CultureInfo.InvariantCulture)} 判可疑)";
            }
            else if (ratio <= RatioOk)
            {
                res.Verdict = WatermarkBlurVerdict.Ok;
                res.Reason = $"正常: 水印清楚, 水印边宽 / 字边宽 = {F2(ratio)}";
            }
            else
            {
                res.Reason = $"水印边宽 / 字边宽 = {F2(ratio)}, 在 {RatioOk.ToString(CultureInfo.InvariantCulture)} 和 " +
                             $"{RatioSuspicious.ToString(CultureInfo.InvariantCulture)} 之间, 不判";
            }
            return res;
        }
    }
}
