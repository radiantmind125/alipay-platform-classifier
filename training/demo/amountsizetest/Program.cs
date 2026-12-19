using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text;
using System.Threading.Tasks;
using OpenCvSharp;
using Ssp;

namespace Ssp.AmountSizeTest
{
    /// <summary>
    /// 对一批图跑 <see cref="AmountSizeCheck.Check"/>。
    ///
    /// 用法:
    ///   cd training/demo/amountsizetest
    ///   dotnet run -c Release -- 图或目录或@清单 [...] [--out 结果.csv] [--table 尺寸表.csv]
    ///
    ///   给的是文件就逐张打印; 给的是目录(递归)或 @清单(一行一个路径)就只打印可疑的和汇总。
    ///   --table: 只为了和 Python 逐张比, 用 W,H,Zlo,Zhi,L,D 一行一个尺寸(有表头)换掉检查里的尺寸表。
    ///   csv 的列名和 training/amount_size_check.py --csv 的输出一样, 可以逐列比(没量到的格子留空)。
    ///   退出码: 0 = 跑完; 2 = 参数不对。
    /// </summary>
    static class Program
    {
        static readonly string[] Exts = { ".jpg", ".jpeg", ".png", ".bmp", ".webp" };

        static int Main(string[] args)
        {
            Console.OutputEncoding = Encoding.UTF8;
            string? outCsv = null, tableCsv = null;
            var inputs = new List<string>();
            for (int i = 0; i < args.Length; i++)
            {
                if (args[i] == "--out" && i + 1 < args.Length) outCsv = args[++i];
                else if (args[i] == "--table" && i + 1 < args.Length) tableCsv = args[++i];
                else inputs.Add(args[i]);
            }
            if (inputs.Count == 0)
            {
                Console.Error.WriteLine("用法: AmountSizeTest 图或目录或@清单 [...] [--out 结果.csv] [--table 尺寸表.csv]");
                return 2;
            }
            if (tableCsv != null)
            {
                var f = typeof(AmountSizeCheck).GetField("Table", BindingFlags.NonPublic | BindingFlags.Static);
                var t = (Dictionary<(int W, int H), (int Zlo, int Zhi, int L, int D)>)f!.GetValue(null)!;
                t.Clear();
                foreach (var line in File.ReadAllLines(tableCsv).Skip(1))
                {
                    var p = line.Trim().Split(',');
                    if (p.Length < 6) continue;
                    t[(int.Parse(p[0]), int.Parse(p[1]))] = (int.Parse(p[2]), int.Parse(p[3]), int.Parse(p[4]), int.Parse(p[5]));
                }
                Console.WriteLine($"尺寸表换成 {tableCsv}: {t.Count} 个尺寸");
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
            var results = new ConcurrentBag<(string path, string err, int w, int h, AmountSizeResult r)>();
            Parallel.ForEach(files, new ParallelOptions { MaxDegreeOfParallelism = Environment.ProcessorCount }, f =>
            {
                try
                {
                    // Cv2.ImRead 在 Windows 上读不了中文路径, 先读字节再解码; 和 amount_size_check.py 一样解码成彩色
                    using var img = Cv2.ImDecode(File.ReadAllBytes(f), ImreadModes.Color);
                    if (img.Empty()) { results.Add((f, "unreadable", 0, 0, new AmountSizeResult())); return; }
                    results.Add((f, "", img.Width, img.Height, AmountSizeCheck.Check(img)));
                }
                catch (Exception e)
                {
                    results.Add((f, "出错: " + e.Message, 0, 0, new AmountSizeResult()));
                }
            });

            var all = results.OrderBy(t => t.path, StringComparer.Ordinal).ToList();
            foreach (var (path, err, w, h, r) in all)
                if (!many || r.Verdict == AmountSizeVerdict.Suspicious)
                    Console.WriteLine($"{(err != "" ? err : r.Verdict.ToString()),-15} 0高 {r.ZeroHeight,3} 真图 {r.NormalZeroLow,3}~{r.NormalZeroHigh,-3}  logo {r.Logo,3}  D {r.Stack,3}  " +
                                      $"{w}x{h}  {path}\n                {r.Reason}");

            Console.WriteLine();
            Console.WriteLine($"图 {all.Count:N0} 张, 用时 {sw.Elapsed.TotalSeconds:F1} 秒");
            Console.WriteLine($"  Suspicious       {all.Count(t => t.err == "" && t.r.Verdict == AmountSizeVerdict.Suspicious):N0}");
            Console.WriteLine($"  Ok               {all.Count(t => t.err == "" && t.r.Verdict == AmountSizeVerdict.Ok):N0}");
            Console.WriteLine($"  CannotDetermine  {all.Count(t => t.err == "" && t.r.Verdict == AmountSizeVerdict.CannotDetermine):N0}");
            Console.WriteLine($"  读不了 / 出错     {all.Count(t => t.err != ""):N0}");

            if (outCsv != null)
            {
                using var o = new StreamWriter(outCsv, false, new UTF8Encoding(true));
                o.WriteLine("path,err,W,H,v,reason,found,Zlo,Zhi,Lm,Dm,L,D,n0,h0,dig_core,mi_h,mi_core");
                foreach (var (path, err, w, h, r) in all)
                    o.WriteLine(string.Join(",", Csv(path), Csv(err), w, h, (int)r.Verdict, Csv(r.Reason), r.Found ? "1" : "",
                        N(r.NormalZeroLow), N(r.NormalZeroHigh), N(r.NormalLogo), N(r.NormalStack), N(r.Logo), N(r.Stack),
                        r.ZeroHeight > 0 || r.ZeroCount > 0 ? r.ZeroCount.ToString() : (r.Reason.Contains("没有 0") ? "0" : ""),
                        N(r.ZeroHeight), M(r.DigitCore), M(r.MinusHeight), M(r.MinusCore)));
                Console.WriteLine($"csv -> {outCsv}");
            }
            return 0;
        }

        /// <summary>没量到(0)的格子留空, 和 Python 一样</summary>
        static string N(int v) => v <= 0 ? "" : v.ToString();

        /// <summary>-1 = 没量到, 留空(0 是量到的值)</summary>
        static string M(int v) => v < 0 ? "" : v.ToString();

        static string Csv(string s) => s.Contains(',') || s.Contains('"') ? "\"" + s.Replace("\"", "\"\"") + "\"" : s;
    }
}
