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

namespace Ssp.NotchTest
{
    /// <summary>
    /// 对一批图跑 <see cref="NotchGapCheck.Check"/>, 逐张打印结论, 全部写进 csv(数字不取整, 和 Python 逐位对比用)。
    ///
    /// 用法:
    ///   cd training/demo/notchtest
    ///   dotnet run -c Release -- 图或目录 [图或目录 ...] [--out 结果.csv]
    ///
    ///   给的是文件就逐张打印; 给的是目录就递归扫, 只打印可疑的和汇总。
    ///   退出码: 0 = 跑完; 2 = 参数不对。
    /// </summary>
    static class Program
    {
        static readonly string[] Exts = { ".jpg", ".jpeg", ".png", ".bmp", ".webp" };

        static string R(double v) => v.ToString("R", CultureInfo.InvariantCulture);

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
                Console.Error.WriteLine("用法: NotchTest 图或目录 [图或目录 ...] [--out 结果.csv]");
                return 2;
            }

            var files = new List<string>();
            bool anyDir = false;
            foreach (var p in inputs)
            {
                if (Directory.Exists(p))
                {
                    anyDir = true;
                    files.AddRange(Directory.EnumerateFiles(p, "*", SearchOption.AllDirectories)
                        .Where(f => Exts.Contains(Path.GetExtension(f).ToLowerInvariant())));
                }
                else if (File.Exists(p)) files.Add(p);
                else { Console.Error.WriteLine($"不存在: {p}"); return 2; }
            }
            files.Sort(StringComparer.Ordinal);

            var sw = System.Diagnostics.Stopwatch.StartNew();
            var results = new ConcurrentBag<(string path, int w, int h, NotchGapResult r)>();
            Parallel.ForEach(files, new ParallelOptions { MaxDegreeOfParallelism = Environment.ProcessorCount }, f =>
            {
                NotchGapResult r;
                int w = 0, h = 0;
                try
                {
                    // Cv2.ImRead 在 Windows 上读不了中文路径, 先读字节再解码
                    using var img = Cv2.ImDecode(File.ReadAllBytes(f), ImreadModes.Color);
                    if (img.Empty()) return;
                    w = img.Width; h = img.Height;
                    r = NotchGapCheck.Check(img);
                }
                catch (Exception e)
                {
                    r = new NotchGapResult { Reason = "出错: " + e.Message };
                }
                results.Add((f, w, h, r));
            });
            var list = results.OrderBy(t => t.path, StringComparer.Ordinal).ToList();

            foreach (var (path, w, h, r) in list)
            {
                if (anyDir && r.Verdict != NotchGapVerdict.Suspicious) continue;
                Console.WriteLine($"{Path.GetFileName(path)}  {w}x{h}  v={(int)r.Verdict} {r.Verdict}  | {r.Reason}");
            }
            int n2 = list.Count(t => t.r.Verdict == NotchGapVerdict.Suspicious);
            int n1 = list.Count(t => t.r.Verdict == NotchGapVerdict.Ok);
            int n0 = list.Count - n2 - n1;
            Console.WriteLine($"图 {list.Count}  可疑(2) {n2}  正常(1) {n1}  判不了(0) {n0}  量到 {list.Count(t => t.r.Measured)}  用时 {sw.Elapsed.TotalSeconds:0.0} 秒");

            if (outCsv != null)
            {
                var sb = new StringBuilder();
                sb.AppendLine("name,path,W,H,v,measured,gap,gap_w,d_ac,dac_nh,dac_w,notch_h,apex,body,ac,tb,slope,resid,bg,bubble,n_cand,pitch,top_p,ar_dirt,arp_dirt,pinyin_checked,reason");
                foreach (var (path, w, h, r) in list)
                {
                    sb.Append(Path.GetFileName(path)).Append(",\"").Append(path.Replace("\"", "\"\"")).Append("\",").Append(w).Append(',').Append(h).Append(',').Append((int)r.Verdict).Append(',')
                      .Append(r.Measured ? 1 : 0).Append(',');
                    if (r.Measured)
                        sb.Append(string.Join(",", new[] { R(r.Gap), R(r.GapToWidth), R(r.ArrowToApex), R(r.ArrowToApexPerNotch), R(r.ArrowToApexToWidth),
                            R(r.NotchHeight), R(r.Apex), R(r.BubbleTop), R(r.ArrowCentre), r.TextBottom.ToString(CultureInfo.InvariantCulture),
                            R(r.Slope), R(r.Residual), R(r.Background), R(r.BubbleGray), r.Candidates.ToString(CultureInfo.InvariantCulture) }));
                    else
                        sb.Append(",,,,,,,,,,,,,,");
                    sb.Append(',').Append(r.PitchMeasured ? R(r.Pitch) : "").Append(',').Append(r.PitchMeasured ? R(r.TopToPitch) : "");
                    sb.Append(',').Append(r.Measured ? R(r.ArrowDirt) : "").Append(',').Append(r.Measured && r.PrevArrowDirt >= 0 ? R(r.PrevArrowDirt) : "");
                    sb.Append(',').Append(r.PinyinChecked ? 1 : 0).Append(',').Append('"').Append(r.Reason.Replace("\"", "\"\"")).Append('"').AppendLine();
                }
                File.WriteAllText(outCsv, sb.ToString(), new UTF8Encoding(true));
                Console.WriteLine($"csv -> {outCsv}");
            }
            return 0;
        }
    }
}
