using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using OpenCvSharp;
using Ssp;

namespace Ssp.AmountColorTest
{
    /// <summary>
    /// 对一批图跑 <see cref="AmountColorCheck.Check"/>。
    ///
    /// 用法:
    ///   cd training/demo/amountcolortest
    ///   dotnet run -c Release -- 图或目录或@清单 [...] [--out 结果.csv]
    ///
    ///   给的是文件就逐张打印; 给的是目录(递归)或 @清单(一行一个路径)就只打印可疑的和汇总。
    ///   csv 的列名和 training/amount_color_check.py 的批量输出一样, 可以逐列比(没量到的格子留空)。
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
                Console.Error.WriteLine("用法: AmountColorTest 图或目录或@清单 [...] [--out 结果.csv]");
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
            var results = new ConcurrentBag<(string path, string err, int w, int h, AmountColorResult r)>();
            Parallel.ForEach(files, new ParallelOptions { MaxDegreeOfParallelism = Environment.ProcessorCount }, f =>
            {
                try
                {
                    // Cv2.ImRead 在 Windows 上读不了中文路径, 先读字节再解码; 和 amount_color_check.py 一样解码成彩色
                    using var img = Cv2.ImDecode(File.ReadAllBytes(f), ImreadModes.Color);
                    if (img.Empty()) { results.Add((f, "unreadable", 0, 0, new AmountColorResult())); return; }
                    results.Add((f, "", img.Width, img.Height, AmountColorCheck.Check(img)));
                }
                catch (Exception e)
                {
                    results.Add((f, "出错: " + e.Message, 0, 0, new AmountColorResult()));
                }
            });

            var all = results.OrderBy(t => t.path, StringComparer.Ordinal).ToList();
            foreach (var (path, err, w, h, r) in all)
                if (!many || r.Verdict == AmountColorVerdict.Suspicious)
                    Console.WriteLine($"{(err != "" ? err : r.Verdict.ToString()),-15} 金额墨 {r.AmountInk,3} 核心 {r.AmountCore,3} 交易成功 {r.StatusInk,3}  " +
                                      $"{w}x{h}  {path}\n                {r.Reason}");

            Console.WriteLine();
            Console.WriteLine($"图 {all.Count:N0} 张, 用时 {sw.Elapsed.TotalSeconds:F1} 秒");
            Console.WriteLine($"  Suspicious       {all.Count(t => t.err == "" && t.r.Verdict == AmountColorVerdict.Suspicious):N0}");
            Console.WriteLine($"  Ok               {all.Count(t => t.err == "" && t.r.Verdict == AmountColorVerdict.Ok):N0}");
            Console.WriteLine($"  CannotDetermine  {all.Count(t => t.err == "" && t.r.Verdict == AmountColorVerdict.CannotDetermine):N0}");
            Console.WriteLine($"  读不了 / 出错     {all.Count(t => t.err != ""):N0}");

            if (outCsv != null)
            {
                using var o = new StreamWriter(outCsv, false, new UTF8Encoding(true));
                o.WriteLine("path,err,W,H,v,reason,am_a,am_b,am_x0,am_x1,st_a,st_b,st_ink,bg,ink,C,digit_h,n_dig,amt_ink,amt_core,minus,edge,label,label_n,label_dark");
                foreach (var (path, err, w, h, r) in all)
                    o.WriteLine(string.Join(",", Csv(path), Csv(err), w, h, (int)r.Verdict, Csv(r.Reason),
                        N(r.AmountTop), N(r.AmountBottom), N(r.AmountLeft), N(r.AmountRight), N(r.StatusTop), N(r.StatusBottom),
                        N(r.StatusInk), N(r.Background), N(r.Ink), N(r.Contrast), N(r.DigitHeight), N(r.DigitCount),
                        N(r.AmountInk), N(r.AmountCore), N(r.HasMinus), N(r.Edge), N(r.LabelCore), N(r.LabelPixels), N(r.LabelDark)));
                Console.WriteLine($"csv -> {outCsv}");
            }
            return 0;
        }

        /// <summary>没量到(-1)的格子留空, 和 Python 一样</summary>
        static string N(int v) => v < 0 ? "" : v.ToString();

        static string Csv(string s) => s.Contains(',') || s.Contains('"') ? "\"" + s.Replace("\"", "\"\"") + "\"" : s;
    }
}
