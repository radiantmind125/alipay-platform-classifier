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

namespace Ssp.WhiteDotTest
{
    /// <summary>
    /// 对一批图跑 <see cref="WhiteDotCheck.Check"/>。
    ///
    /// 用法:
    ///   cd training/demo/whitedottest
    ///   dotnet run -c Release -- 图或目录或@清单 [...] [--out 结果.csv]
    ///
    ///   给的是文件就逐张打印; 给的是目录(递归)或 @清单(一行一个路径)就只打印可疑的和汇总。
    ///   csv 的列名和 training/white_dot_check.py 的批量输出一样, 可以逐列比。
    ///   退出码: 0 = 跑完; 2 = 参数不对。
    /// </summary>
    static class Program
    {
        static readonly string[] Exts = { ".jpg", ".jpeg", ".png", ".bmp", ".webp" };

        static int Main(string[] args)
        {
            Console.OutputEncoding = Encoding.UTF8;
            string? outCsv = null;
            var inputs = new List<string>();
            for (int i = 0; i < args.Length; i++)
            {
                if (args[i] == "--out" && i + 1 < args.Length) outCsv = args[++i];
                else inputs.Add(args[i]);
            }
            if (inputs.Count == 0)
            {
                Console.Error.WriteLine("用法: WhiteDotTest 图或目录或@清单 [...] [--out 结果.csv]");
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
            var results = new ConcurrentBag<(string path, string err, int w, int h, WhiteDotResult r)>();
            Parallel.ForEach(files, new ParallelOptions { MaxDegreeOfParallelism = Environment.ProcessorCount }, f =>
            {
                try
                {
                    // Cv2.ImRead 在 Windows 上读不了中文路径, 先读字节再解码; 和 white_dot_check.py 一样解码成彩色
                    using var img = Cv2.ImDecode(File.ReadAllBytes(f), ImreadModes.Color);
                    if (img.Empty()) { results.Add((f, "unreadable", 0, 0, new WhiteDotResult())); return; }
                    results.Add((f, "", img.Width, img.Height, WhiteDotCheck.Check(img)));
                }
                catch (Exception e)
                {
                    results.Add((f, "出错: " + e.Message, 0, 0, new WhiteDotResult()));
                }
            });

            var all = results.OrderBy(t => t.path, StringComparer.Ordinal).ToList();
            var ci = CultureInfo.InvariantCulture;
            foreach (var (path, err, w, h, r) in all)
                if (!many || r.Verdict == WhiteDotVerdict.Suspicious)
                    Console.WriteLine($"{(err != "" ? err : r.Verdict.ToString()),-15} {(r.Measured ? r.Roundness.ToString("0.000", ci) : "     ")}  " +
                                      $"ink {r.AmountInk,3}  {w}x{h}  {path}\n                {r.Reason}");

            Console.WriteLine();
            Console.WriteLine($"图 {all.Count:N0} 张, 用时 {sw.Elapsed.TotalSeconds:F1} 秒");
            Console.WriteLine($"  Suspicious       {all.Count(t => t.err == "" && t.r.Verdict == WhiteDotVerdict.Suspicious):N0}");
            Console.WriteLine($"  Ok               {all.Count(t => t.err == "" && t.r.Verdict == WhiteDotVerdict.Ok):N0}");
            Console.WriteLine($"  CannotDetermine  {all.Count(t => t.err == "" && t.r.Verdict == WhiteDotVerdict.CannotDetermine):N0}");
            Console.WriteLine($"  读不了 / 出错     {all.Count(t => t.err != ""):N0}");

            if (outCsv != null)
            {
                using var o = new StreamWriter(outCsv, false, new UTF8Encoding(true));
                o.WriteLine("path,err,W,H,v,reason,am_a,am_b,am_x0,am_x1,st_ink,bg,ink,digit_h,n_dig,amt_ink,n_dot,dot_w,dot_h,low,mass,colmax,rowmax,C,R");
                foreach (var (path, err, w, h, r) in all)
                    o.WriteLine(string.Join(",", Csv(path), Csv(err), w, h, (int)r.Verdict, Csv(r.Reason),
                        r.AmountTop, r.AmountBottom, r.AmountLeft, r.AmountRight, r.StatusInk, r.Background, r.Ink,
                        r.DigitHeight, r.DigitCount, r.AmountInk, r.DotCount, r.DotWidth, r.DotHeight, r.LowPercent,
                        r.Mass, r.ColMax, r.RowMax, r.Contrast, r.Measured ? r.Roundness.ToString("R", ci) : ""));
                Console.WriteLine($"csv -> {outCsv}");
            }
            return 0;
        }

        static string Csv(string s) => s.Contains(',') || s.Contains('"') ? "\"" + s.Replace("\"", "\"\"") + "\"" : s;
    }
}
