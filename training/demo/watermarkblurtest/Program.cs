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

namespace Ssp.WatermarkBlurTest
{
    /// <summary>
    /// 对一批图跑 <see cref="WatermarkBlurCheck.Check"/>。
    ///
    /// 用法:
    ///   cd training/demo/watermarkblurtest
    ///   dotnet run -c Release -- 图或目录或@清单 [...] [--out 结果.csv] [--threads N]
    ///
    ///   给的是文件就逐张打印; 给的是目录(递归)或 @清单(一行一个路径)就只打印可疑的和汇总。
    ///   csv 里的量和 training/wm_blur_scan.py 的 measure_img 一一对应(没四舍五入), 可以逐列比(浮点数会差在最后几位)。
    ///   退出码: 0 = 跑完; 2 = 参数不对。
    /// </summary>
    static class Program
    {
        static readonly string[] Exts = { ".jpg", ".jpeg", ".png", ".bmp", ".webp" };

        static int Main(string[] args)
        {
            Console.OutputEncoding = Encoding.UTF8;
            string? outCsv = null;
            int threads = Environment.ProcessorCount;
            var inputs = new List<string>();
            for (int i = 0; i < args.Length; i++)
            {
                if (args[i] == "--out" && i + 1 < args.Length) outCsv = args[++i];
                else if (args[i] == "--threads" && i + 1 < args.Length) threads = int.Parse(args[++i]);
                else inputs.Add(args[i]);
            }
            if (inputs.Count == 0)
            {
                Console.Error.WriteLine("用法: WatermarkBlurTest 图或目录或@清单 [...] [--out 结果.csv] [--threads N]");
                return 2;
            }

            var files = new List<string>();
            bool many = false;
            foreach (var p in inputs)
            {
                if (p.StartsWith("@"))
                {
                    many = true;
                    files.AddRange(File.ReadAllLines(p.Substring(1)).Select(l => l.Trim().TrimStart('﻿')).Where(l => l.Length > 0));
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
            var results = new ConcurrentBag<(string path, string err, int w, int h, double ms, WatermarkBlurResult r)>();
            Parallel.ForEach(files, new ParallelOptions { MaxDegreeOfParallelism = threads }, f =>
            {
                try
                {
                    // Cv2.ImRead 在 Windows 上读不了中文路径, 先读字节再解码; 和 Python 一样解码成彩色
                    using var img = Cv2.ImDecode(File.ReadAllBytes(f), ImreadModes.Color);
                    if (img.Empty()) { results.Add((f, "unreadable", 0, 0, 0, new WatermarkBlurResult())); return; }
                    var t0 = System.Diagnostics.Stopwatch.StartNew();
                    var r = WatermarkBlurCheck.Check(img);
                    results.Add((f, "", img.Width, img.Height, t0.Elapsed.TotalMilliseconds, r));
                }
                catch (Exception e)
                {
                    results.Add((f, "出错: " + e.Message, 0, 0, 0, new WatermarkBlurResult()));
                }
            });

            var all = results.OrderBy(t => t.path, StringComparer.Ordinal).ToList();
            var ci = CultureInfo.InvariantCulture;
            foreach (var (path, err, w, h, ms, r) in all)
                if (!many || r.Verdict == WatermarkBlurVerdict.Suspicious)
                    Console.WriteLine($"{(err != "" ? err : r.Verdict.ToString()),-15} 比值 {r.Ratio.ToString("0.000", ci)}  水印 {r.WatermarkEdge.ToString("0.00", ci)}  " +
                                      $"字 {r.TextEdge.ToString("0.00", ci)}  {w}x{h}  {ms:F0} ms  {path}\n                {r.Reason}");

            Console.WriteLine();
            Console.WriteLine($"图 {all.Count:N0} 张, 用时 {sw.Elapsed.TotalSeconds:F1} 秒, 检查平均 {(all.Count > 0 ? all.Average(t => t.ms) : 0):F1} ms / 张");
            Console.WriteLine($"  Suspicious       {all.Count(t => t.err == "" && t.r.Verdict == WatermarkBlurVerdict.Suspicious):N0}");
            Console.WriteLine($"  Ok               {all.Count(t => t.err == "" && t.r.Verdict == WatermarkBlurVerdict.Ok):N0}");
            Console.WriteLine($"  CannotDetermine  {all.Count(t => t.err == "" && t.r.Verdict == WatermarkBlurVerdict.CannotDetermine):N0}");
            Console.WriteLine($"  读不了 / 出错     {all.Count(t => t.err != ""):N0}");

            if (outCsv != null)
            {
                using var o = new StreamWriter(outCsv, false, new UTF8Encoding(true));
                o.WriteLine("path,err,W,H,found,v,reason,bgw,card,light,acx,acy,Px,Py,ntile,amp,corr,ew,tw,ratio,ms");
                foreach (var (path, err, w, h, ms, r) in all)
                    o.WriteLine(string.Join(",", Csv(path), Csv(err), w, h, r.Found ? 1 : 0, (int)r.Verdict, Csv(r.Reason), r.Background,
                        D(r.Card), D(r.Light), D(r.AcX), D(r.AcY), D(r.PeriodX), D(r.PeriodY), D(r.TilesPerCell), D(r.Amplitude),
                        D(r.Corr), D(r.WatermarkEdge), D(r.TextEdge), D(r.Ratio), ms.ToString("F1", ci)));
                Console.WriteLine($"csv -> {outCsv}");
            }
            return 0;
        }

        static string D(double v) => v.ToString("R", CultureInfo.InvariantCulture);

        static string Csv(string s) => s.Contains(',') || s.Contains('"') ? "\"" + s.Replace("\"", "\"\"") + "\"" : s;
    }
}
