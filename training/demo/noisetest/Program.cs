using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using OpenCvSharp;
using Ssp;

namespace Ssp.NoiseTest
{
    /// <summary>
    /// 对一批图跑 <see cref="AmountNoiseCheck.Check(byte[])"/>(读文件字节, 文件头看是不是 PNG)。
    ///
    /// 用法:
    ///   cd training/demo/noisetest
    ///   dotnet run -c Release -- 图或目录或@清单 [...] [--out 结果.csv] [--gray] [--bgra]
    ///
    ///   给的是文件就逐张打印; 给的是目录(递归)或 @清单(一行一个路径)就只打印可疑的和汇总。
    ///   --gray / --bgra: 先解码再转成灰度 / BGRA 的 Mat 传 Check(Mat, 是不是 PNG)(测别的通道数的入口)。
    ///   csv 的列和 training/noise_check.py 的 W / H / png / v / x0 / y0 / x1 / y1 / bg / n / cn / permille / j00 / jmin / jmed /
    ///   k00 / kmin / kmed / jpeg_like / reason 一一对应, 可以逐张比。
    ///   退出码: 0 = 跑完; 2 = 参数不对。
    /// </summary>
    static class Program
    {
        static readonly string[] Exts = { ".jpg", ".jpeg", ".png", ".bmp", ".webp" };

        static int Main(string[] args)
        {
            Console.OutputEncoding = Encoding.UTF8;
            string? outCsv = null;
            bool gray = false, bgra = false;
            var inputs = new List<string>();
            for (int i = 0; i < args.Length; i++)
            {
                if (args[i] == "--out" && i + 1 < args.Length) outCsv = args[++i];
                else if (args[i] == "--gray") gray = true;
                else if (args[i] == "--bgra") bgra = true;
                else inputs.Add(args[i]);
            }
            if (inputs.Count == 0)
            {
                Console.Error.WriteLine("用法: NoiseTest 图或目录或@清单 [...] [--out 结果.csv] [--gray] [--bgra]");
                return 2;
            }

            var files = new List<string>();
            bool many = false;
            foreach (var p in inputs)
            {
                if (p.StartsWith("@"))
                {
                    many = true;
                    files.AddRange(File.ReadAllLines(p.Substring(1)).Select(l => l.Trim()).Where(l => l.Length > 0));
                }
                else if (Directory.Exists(p))
                {
                    many = true;
                    files.AddRange(Directory.EnumerateFiles(p, "*", SearchOption.AllDirectories)
                        .Where(f => Exts.Contains(Path.GetExtension(f).ToLowerInvariant())));
                }
                else if (File.Exists(p)) files.Add(p);
                else { Console.Error.WriteLine($"不存在: {p}"); return 2; }
            }
            files.Sort(StringComparer.Ordinal);

            var sw = System.Diagnostics.Stopwatch.StartNew();
            var results = new ConcurrentBag<(string path, int w, int h, AmountNoiseResult r)>();
            Parallel.ForEach(files, new ParallelOptions { MaxDegreeOfParallelism = Environment.ProcessorCount }, f =>
            {
                AmountNoiseResult r;
                int w = 0, h = 0;
                try
                {
                    // Cv2.ImRead 在 Windows 上读不了中文路径, 先读字节再解码; 和 noise_check.py 一样解码成彩色
                    var bytes = File.ReadAllBytes(f);
                    using var img = Cv2.ImDecode(bytes, ImreadModes.Color);
                    if (img.Empty()) { results.Add((f, 0, 0, AmountNoiseCheck.Check(bytes))); return; }
                    w = img.Width; h = img.Height;
                    if (gray || bgra)
                    {
                        using var m = new Mat();
                        Cv2.CvtColor(img, m, gray ? ColorConversionCodes.BGR2GRAY : ColorConversionCodes.BGR2BGRA);
                        r = AmountNoiseCheck.Check(m, AmountNoiseCheck.IsPngFile(bytes));
                    }
                    else r = AmountNoiseCheck.Check(bytes);
                }
                catch (Exception e)
                {
                    r = new AmountNoiseResult { Reason = "出错: " + e.Message };
                }
                results.Add((f, w, h, r));
            });

            var all = results.OrderBy(t => t.path, StringComparer.Ordinal).ToList();
            var ci = CultureInfo.InvariantCulture;
            foreach (var (path, w, h, r) in all)
                if (!many || r.Verdict == AmountNoiseVerdict.Suspicious)
                    Console.WriteLine($"{r.Verdict,-15} {(r.Measured ? r.Permille.ToString(ci) : "")}  {w}x{h}  png={(r.FileIsPng ? 1 : 0)}  {path}\n                {r.Reason}");

            Console.WriteLine();
            Console.WriteLine($"图 {all.Count:N0} 张, 用时 {sw.Elapsed.TotalSeconds:F1} 秒");
            Console.WriteLine($"  Suspicious       {all.Count(t => t.r.Verdict == AmountNoiseVerdict.Suspicious):N0}");
            Console.WriteLine($"  Ok               {all.Count(t => t.r.Verdict == AmountNoiseVerdict.Ok):N0}");
            Console.WriteLine($"  CannotDetermine  {all.Count(t => t.r.Verdict == AmountNoiseVerdict.CannotDetermine):N0}");

            if (outCsv != null)
            {
                using var o = new StreamWriter(outCsv, false, new UTF8Encoding(true));
                o.WriteLine("path,W,H,png,v,x0,y0,x1,y1,bg,n,cn,permille,j00,jmin,jmed,k00,kmin,kmed,jpeg_like,reason");
                foreach (var (path, w, h, r) in all)
                {
                    string F(int v) => r.Measured ? v.ToString(ci) : "";
                    o.WriteLine(string.Join(",", Csv(path), w, h, r.FileIsPng ? 1 : 0, (int)r.Verdict,
                        F(r.X0), F(r.Y0), F(r.X1), F(r.Y1), r.Measured ? $"{r.BgB} {r.BgG} {r.BgR}" : "",
                        F(r.N), F(r.NoiseCount), F(r.Permille), F(r.J00), F(r.JMin), F(r.JMed), F(r.K00), F(r.KMin), F(r.KMed),
                        r.Measured ? (r.JpegLike ? "1" : "0") : "", Csv(r.Reason)));
                }
                Console.WriteLine($"csv -> {outCsv}");
            }
            return 0;
        }

        static string Csv(string s) => s.Contains(',') || s.Contains('"') ? "\"" + s.Replace("\"", "\"\"") + "\"" : s;
    }
}
