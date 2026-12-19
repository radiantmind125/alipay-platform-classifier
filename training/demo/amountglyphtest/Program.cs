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

namespace Ssp.AmountGlyphTest
{
    /// <summary>
    /// 对一批图跑 <see cref="AmountGlyphCheck.Check"/>。
    ///
    /// 用法:
    ///   cd training/demo/amountglyphtest
    ///   dotnet run -c Release -- 图或目录或@清单 [...] [--out 结果.csv]
    ///
    ///   给的是文件就逐张打印; 给的是目录(递归)或 @清单(一行一个路径)就只打印可疑的和汇总。
    ///   csv 的列名和 training/amount_glyph_check.py --out 的输出一样, 可以逐列比(没量到的格子留空)。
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
                Console.Error.WriteLine("用法: AmountGlyphTest 图或目录或@清单 [...] [--out 结果.csv]");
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
            var results = new ConcurrentBag<(string path, string err, int w, int h, AmountGlyphResult r)>();
            Parallel.ForEach(files, new ParallelOptions { MaxDegreeOfParallelism = Environment.ProcessorCount }, f =>
            {
                try
                {
                    // Cv2.ImRead 在 Windows 上读不了中文路径, 先读字节再解码; 和 amount_glyph_check.py 一样解码成彩色
                    using var img = Cv2.ImDecode(File.ReadAllBytes(f), ImreadModes.Color);
                    if (img.Empty()) { results.Add((f, "unreadable", 0, 0, new AmountGlyphResult())); return; }
                    results.Add((f, "", img.Width, img.Height, AmountGlyphCheck.Check(img)));
                }
                catch (Exception e)
                {
                    results.Add((f, "出错: " + e.Message, 0, 0, new AmountGlyphResult()));
                }
            });

            var ci = CultureInfo.InvariantCulture;
            var all = results.OrderBy(t => t.path, StringComparer.Ordinal).ToList();
            foreach (var (path, err, w, h, r) in all)
                if (!many || r.Verdict == AmountGlyphVerdict.Suspicious)
                    Console.WriteLine($"{(err != "" ? err : r.Verdict.ToString()),-15} 最差 {(r.WorstScore < 0 ? "  -  " : r.WorstScore.ToString("F3", ci))}  " +
                                      $"{w}x{h}  {path}\n                {r.Reason}");

            Console.WriteLine();
            Console.WriteLine($"图 {all.Count:N0} 张, 用时 {sw.Elapsed.TotalSeconds:F1} 秒");
            Console.WriteLine($"  Suspicious       {all.Count(t => t.err == "" && t.r.Verdict == AmountGlyphVerdict.Suspicious):N0}");
            Console.WriteLine($"  Ok               {all.Count(t => t.err == "" && t.r.Verdict == AmountGlyphVerdict.Ok):N0}");
            Console.WriteLine($"  CannotDetermine  {all.Count(t => t.err == "" && t.r.Verdict == AmountGlyphVerdict.CannotDetermine):N0}");
            Console.WriteLine($"  读不了 / 出错     {all.Count(t => t.err != ""):N0}");

            if (outCsv != null)
            {
                using var o = new StreamWriter(outCsv, false, new UTF8Encoding(true));
                o.WriteLine("path,err,W,H,v,reason,found,L,D,hmax,nd,smin,s2,wl,wk,scores");
                foreach (var (path, err, w, h, r) in all)
                {
                    // 走到第 8 步(和模板比过)才有 nd / scores, 和 Python 一样
                    bool cmp = r.Reason.StartsWith("可疑: 金额数字字形") || r.Reason.StartsWith("正常: 金额") || r.Reason.StartsWith("金额里第 ");
                    bool st = r.Logo > 0;
                    o.WriteLine(string.Join(",", Csv(path), Csv(err), w, h, (int)r.Verdict, Csv(r.Reason), r.Found ? "1" : "",
                        st ? r.Logo.ToString() : "", st ? r.Stack.ToString() : "", r.DigitHeight > 0 ? r.DigitHeight.ToString() : "",
                        cmp ? r.DigitCount.ToString() : "",
                        r.WorstScore >= 0 ? r.WorstScore.ToString("F4", ci) : "", r.SecondScore >= 0 ? r.SecondScore.ToString("F4", ci) : "",
                        r.WorstIndex >= 0 ? r.WorstLike.ToString() : "", r.WorstIndex >= 0 ? r.WorstIndex.ToString() : "",
                        cmp ? string.Join("/", r.Scores.Select(s => s.ToString("F3", ci))) : ""));
                }
                Console.WriteLine($"csv -> {outCsv}");
            }
            return 0;
        }

        static string Csv(string s) => s.Contains(',') || s.Contains('"') ? "\"" + s.Replace("\"", "\"\"") + "\"" : s;
    }
}
