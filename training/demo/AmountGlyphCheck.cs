#nullable enable

using System;
using System.Collections.Generic;
using System.Globalization;
using System.Threading;
using OpenCvSharp;

namespace Ssp
{
    public enum AmountGlyphVerdict
    {
        CannotDetermine = 0,   // 判不了, 走正常流程
        Ok = 1,
        Suspicious = 2,        // 金额数字字形和支付宝金额字体对不上(换了字体)
    }

    public sealed class AmountGlyphResult
    {
        public AmountGlyphVerdict Verdict;
        public bool Found;               // 找到了 logo / 名字 / 金额 / 交易成功 / 第一行 这一摞
        public int Logo;                 // 本页 logo 大小 = max(高, 宽)
        public int Stack;                // 本页 名字底到交易成功底
        public int DigitHeight;          // 金额里最高的字块高(像素)
        public int DigitCount;           // 和模板比过的数字个数
        public double WorstScore = -1;   // 最差的数字和支付宝金额字体的相似度(0~1); 没比 -1
        public double SecondScore = -1;  // 第二差的数字的相似度; 没比 -1
        public char WorstLike = ' ';     // 最差的数字最像哪个数字
        public int WorstIndex = -1;      // 最差的数字是比过的第几个(从 0 起, 从左往右)
        public double[] Scores = Array.Empty<double>();   // 每个比过的数字的相似度, 从左往右
        public string Reason = "";
    }

    /// <summary>
    /// 白图(支付宝 账单详情)金额字形检查 = 字体对比(2026-12-19, 经理 字体对比)。
    ///
    /// AmountSizeCheck 只量字号(金额里 0 的高)。有一批假图字号对、颜色深一点、边发糊, 但金额数字是另一套字体
    /// (粗、窄、黑, 9 的尾巴是弯的, 4 是封口的): 1080x2400 PNG 的 -499.90 / -299.90 / -599.99 / -999.96 ...
    /// 和 拼音页 T0001 的 -499.90 / -9999.99, 已有的检查一张都判不出来。
    ///
    /// 为什么能判: 支付宝 账单详情 的大金额是支付宝自己的数字字体, 每个数字按自己的高缩到 48 像素以后形状是固定的。
    /// 本机 2.3 万张真图的 11.4 万个数字聚成 16 个模板(0 有 4 档粗细, 1 有 2 档, 9 有 3 档), 真图每个数字和最像的模板
    /// 相关系数几乎都 &gt;= 0.95; 换了字体就对不上(上面那批假图 0.80 ~ 0.86)。
    /// 真图有一种变体: 大字版式(logo 宽约 14% 屏宽)的金额是加粗的 -&gt; 每个模板再加 2 个加粗版, 大字版式真图回到 0.98。
    /// 本机测试: 633 张真图做 JPEG 质量 90 / 75 / 60 / 40、缩到 0.75 / 0.5、放大 1.25, 最低 0.931; 换字体的假图最高 0.861。
    /// 门槛(服务器白图整池 89.6 万张普查后定的): 原门槛 0.90 判 2 的 278 张逐张看过都是假图, 但 0.90 ~ 0.93 里有真图、余量不够
    /// (安卓有一种真的 5 只有 0.91 ~ 0.95; 一张像真图的 -300.00 的 3 是 0.910, 再存一次 JPEG 质量 70 掉到 0.888)
    /// -&gt; 最像 5 的数字 &lt; 0.85 判可疑, 别的数字 &lt; 0.88 判可疑。整池判 2 = 257 张, 都是看过的假图。
    /// 字号不对但字体对的假图(1221 / 1223)这里是 1, 那是 AmountSizeCheck 的事。
    ///
    /// 做法(和 training/amount_glyph_check.py 一步一步对应, 改一边要同步改另一边):
    ///  1 ~ 5 和 AmountSizeCheck 一样: 整屏竖截图(W &gt;= 300, H &gt;= 1.6W); 行带; logo / 名字 / 金额 / 交易成功 / 第一行;
    ///     名字、交易成功 是 #333; 金额裁块(四周扩 max(3, 行高/4))转灰度, 底色 = 一圈边的下中位数, 墨 = 2% 分位,
    ///     C = 底色 - 墨 &lt; 60 不判; v = clamp(底色 - 灰度, 0, C); v * 2 &gt;= C 做 8 连通块(面积 &gt;= 2);
    ///     数字 = 高 * 4 &gt;= 3 * 最高块 且 宽 * 2 &lt; 3 * 高, 按 (左, 上, 宽, 高, 标号) 排序。
    ///  6. logo L * 100 &gt; 16 * W 不判(不是标准账单详情: 有的页 logo 那一行是整行宽, 金额里还带 ¥); 最高的块 &lt; 20 像素不判。
    ///  7. 金额要像一串数字, 不像就不判(防止那一摞找错行, 把名字里的汉字当成数字): 每个数字块 宽 * 10 &lt;= 9 * 高
    ///     (真图最宽的 4 是 0.69), 高 * 100 &gt;= 85 * 最高块(真图最矮的 1 是 94%); 有小数点: 不是数字的小块(宽、高都
    ///     &lt;= 最高块 / 3), 底边和数字底边(下中位数)差 &lt;= 最高块 / 6, 右边正好 2 个数字、左边至少 1 个数字。
    ///  8. 每个数字块: 外接框四周扩 1 像素(不出裁块), 块掩码 3x3 膨胀 1 次, 软墨 = v / C * 掩码(float);
    ///     按 48 / 块高 缩放(INTER_AREA): 新高 = 48 + round(扩出的行数 * 48 / 块高), 新宽 = round(框宽 * 48 / 块高),
    ///     去掉上面 round(上扩 * 48 / 块高) 行, 取 48 行(不够补 0); 放进 48 x 64 画布水平居中(太宽从两边各裁一半)。
    ///     round = 四舍五入, 全用整数算。
    ///  9. 模板: 16 个 48 x 64(下面 TemplatesPngB64, 灰度 PNG 横排, 值 / 255), 标签 0000112345678999;
    ///     每个再做 加粗 1 / 加粗 2: 四周补 4 像素 0, 3x3 椭圆膨胀 1 / 2 次, &gt; 0.15 的外接框裁出来, 按高缩到 48
    ///     (宽 round(框宽 * 48 / 框高), 最多 64, INTER_AREA), 放进 48 x 64 水平居中。一共 48 个。
    /// 10. 每个数字: 画布四周补 3 像素 0, 和 48 个模板 TM_CCOEFF_NORMED 取最大值 = 这个数字的分。
    ///     有一个块 &lt; 0.60(和哪个数字都不像, 不是一串数字)-&gt; 不判。
    /// 11. 有数字的分 &lt; 门槛 -&gt; 可疑; 否则正常。门槛: 最像 5 的 0.85, 别的 0.88;
    ///     理由里报不过门槛的数字里分最低的那个(同分按 最像的数字、位置 排)。
    ///
    /// 和分辨率无关(不用尺寸表), 缩过的图也能判。只读入参, 模板只在第一次调用时建一次(之后只读), 可多线程调用。
    /// 从文件读图请用 ImreadModes.Color。
    /// </summary>
    public static class AmountGlyphCheck
    {
        /// <summary>数字和支付宝金额字体的相似度 &lt; 这个值判可疑(最像 5 的数字用 FlagScore5)。</summary>
        public const double FlagScore = 0.88;
        /// <summary>最像 5 的数字相似度 &lt; 这个值判可疑(安卓有一种真的 5 只有 0.91 ~ 0.95)。</summary>
        public const double FlagScore5 = 0.85;
        /// <summary>有块的相似度 &lt; 这个值(和哪个数字都不像, 比如 ¥ / 汉字)不判。</summary>
        public const double NotDigitScore = 0.60;
        /// <summary>每个数字块高 * 100 &gt;= 这个值 * 最高块, 不然不判(高低不齐, 不像一串数字)。</summary>
        public const int MinHeightPercent = 85;
        /// <summary>金额里最高的字块 &lt; 这么多像素不判。</summary>
        public const int MinDigitHeight = 20;
        /// <summary>logo * 100 &gt; 这个值 * 屏宽 不判。</summary>
        public const int LogoMaxPercent = 16;

        const int GH = 48, GW = 64, Pad = 3;
        const int Ink = 200;
        const int Dark = 160;
        const int Neutral = 40;
        const int TextDark = 110;
        const int StatusInkMax = 80;
        const int MinContrast = 60;
        const string Labels = "0000112345678999";

        // 16 个模板(48 x 64 灰度, 横排成 48 x 1024 的 PNG), 本机 2.3 万张真图 账单详情 金额数字聚类的平均形状;
        // 和 training/amount_glyph_check.py 的 TEMPLATES_PNG_B64 一样。
        const string TemplatesPngB64 =
            "iVBORw0KGgoAAAANSUhEUgAABAAAAAAwCAAAAACqQ1fhAAAgAElEQVR42uVdd2AVVdZ/M/NKXknvhIReYiABISB1adLLUhR1rYiNteGq+O2iKxYsuNhBRRGQ"
            + "BUVBBCkB6RB6SwgEElJIIeW1JK+/mblf5t55yXvJw7l3sqvyffMHSYY5t5x7zu+ec+6591KK4A8VOXXyrdF6mlIA4DDn7txYwymIHnX6xIHtovRqt8NYmb39"
            + "kkdB+FAdR4/pEm8IodyO6pIDuy4BQnp1z9Gjk6K0GuCyW4p2HCxlFXIe9dAFtyobf4IvXpJFz6QvGK0Tfml4dAtZxe1GDO8Rq9cwrMduvHz4lwrC9lPajCn9"
            + "2oeFKDmP01Rw6JdrHnntv+/tSN/vZ/9yFYdEu+gxVfD/KZ56lbR+zbMLDMJPfvOzVZgk01cYbvh/tU9txuWfPnXcsKRwvcrrrL9+bEdOA0/If0OPCSOjQkM1"
            + "LluD+VDWxXpSem2XKSNTwrUahcfVUHVkc66NUAGU3YcM6NwuUq+wW6tKTx+54CGj19x91Av8Hi53noFIfoetNzcX4DV9PVBF1v9OLxW7+KYCPNeXpNFE3U99"
            + "96qD42EJPM/W5b7QniYXfyp2YRkHG8B/IEd9qIQFV1nUi7rpJIR0h7+damCbus/achekUCQFqIZ8Y/Q08Y9zXHylKy2nBym/cE2tONUFi0T7vhsEffjCrsT1"
            + "97+AOlE6Brv5s+rBDZ/qGbjyO3BthYsTGch7jT+N0BLxXz3p++qm8eO9NVtm6Yj6rRr5nZHzY51t7x1EBdCdXz1l9DYqgPBwrPn8v3oTKWDsR6246FjfEZ8F"
            + "4S9WcAHUXOlToSTtH37EG1g9lzeDoAf6ey/6wQfk4OHb1aTSFzJqv8tHLwcA1MM31/vYQAQA6kE/2looj33rbQQaHDqvmGsxfHtGqsh7wDzhJwe/AwAYlqGy"
            + "HG/iTz//CQCIeOqShw+U37/H4os/lfhuLR/Yd9PHHQgQJGp+YYvx42uXtsOnD3/ovJP3awHPe648Q9CB6DVskPHb1RGXPvITeyvyhiVh+AycVtC6/qp5Smy5"
            + "ebqca0nuzZtJhgBU0j+uNZXCf0g+/Se9do1tGgQSAFCNzG7Nf+/xIdgDaFhoaUXPnhunJO5D8lH+9wQAekIZsuGyU6nfEgAiFte0kp+Gj7AViOq1pTUL3Lv6"
            + "YyN48kpH67Z7fumNjT8La6D1wvse4VfLu51wO6B5zxuMe9y3EXj02jecQcjtCzW4HRhcEKz+mjswOah6qIJvTe7NG0diBauG77U3l0JuAWim7PajJwEApu+B"
            + "IPgLPFndcQ2IpyxB6Nnj/SnCPqiebQC/JwAkbEKCaHqQwHppOwBonqvlmqbOJlrby7g2bMc9wcaPO9Adk/9Rn7uC8m8Xpg0Q+WoV0nm/p/Ev87/iMTsw2dRc"
            + "qcvRDAa2Jxks/Z1kDMr9qrG4BtD2ZrZzfrzM6YaHH2n5Pnqe9XiaZmHvgUR8MYr3ef8yASDujUrWH4UIACDmc5HlvMdmNta7fcXY38dzA6nbSnw6bzeW1zb4"
            + "BtCzKoKwE6nHONkAwHs9LR53PiEAMHPNqBtrowmoZlrYIA8BANCTC9DnfH3Ojg07c3xuXNVMPBPKsNLjE157bWWtg2vifzie5/mCz37mbJWFBeVNbqTnEywj"
            + "WjUf2i+NWs+6LFVVZqdXNALML4cEiZYFGcEnxMAvX7dtXwWX2HdWO6T4+nkbanAc8GejRHrTiQt1Ebf0j0XksU8dq8fiwPgRIlR6zh8q5RMyh+jQ37c8+DJO"
            + "LFXzsGjr8A0F5yrplD6dDPBvZZ/ZH+MuZVBT/kenaMuTOieBkkfJDJyKBoUt/ensdWd01/HDtGhcJm04iqWBjyej7tds3Ftu06UMmtERmj6qcbdlEYWCVbN6"
            + "CYS8JVJGANG59myLykB9LVkRHR9AAl/6hZmAKu91TRCj/E4ogwBHfsLuS4Yfe08uP2V0q6MyHx+gFsYy7sHDNRj8Y+6ZjewVrmzr8Uqnrv2QSQmwPNXMo19i"
            + "yB81Yh4SPVC9dfflej6s+5gZcVCWVH858Y10A6iMeVE0/Mx2NqfACGK79enTqECAoiIePnwAhwH9fHbfL5lIhlM+EAGUvwdnBEaLBqhzTYaapmh1+udigXUj"
            + "8IznXWL9+feEMxRFa4fsEusvTMKh73GJF+OGs2NUjFKd8EABesEejsN24J8OtGOJLYBRtT4UJ7UAIlag3tpXp6ka+U/REU9cE93Id3GiGFT/66ji7CEQSChl"
            + "v83ICGC/DCHqQ9pZyLei9+plWACW2Qzd8iF0ol5FnrD9ZbJmN4oM1eLRLoPDwF/oh0F+O3IgXcs7KaH80+0+RM6ceTKOBZycg6TNvqJLo/grKCYkfQMy6fmT"
            + "yTjz5zpRWrOGhMD6Kc3ALFEBDmGYAKGfuKDJzxU/113XyAlan/o/5azgA/Der6Jw+LdAtDnPNsUtDavEBvwbw41Xvo0+ZleKURMq+kPEAG4xlivXQ/QgKsf7"
            + "JKbrQdQk10yMWZWagywoPuc2NICUavgVRG8cRwoA3iuVMgEAdYIv2sSSAQCVfgKxb0dTzEbzFNIEDgvAmPnIAi0Z7qOnbjmOYmnn2xMp4GswlON9b7ZFBgCY"
            + "75RpATU9mciT4/d1VbT16XEFIehXGAqkXAq7zf3c0Sd+VMIGiKDcRxhWIXU/CoC53470MYBOWoEQ2H43Bk8yatBgH+zZ9DHVZR8SYMdoDAMiH67+cXm3h4gF"
            + "ULqpV1gIClfHtwLh1qis6YvoGt4v9dkbtuWV6JfOkRgzWDoq88LbtYgemD7IE40TrDBKf/SVZ/kvPnvl6nvIBlT3x/DClJlownAsOcnCBgBv9jKUBqO7lVAo"
            + "zavuygNtEDzb+js3EiZQ0Z1S4E/rhyW+mt0bDgP0X50wCtD1g0zi1mX76MGVZQ0oOkykSrfcARlZ8EOD4vd4Qh/qAkfL+EVxW4tixiOe1m/D6IohHU5TxuVl"
            + "PvED1R9fF3hJZxik5Uc7A06S4OBSi4//fOVbZ+DvIdO00n7XVDRLV/7zcpPkgaKXrqHwwCxJY0g7LEmwOxSmN/a6xAKAI+ttKxSAuOFaaQAI74x+5uxsfpeb"
            + "jX5GY8QRo5Igl7itRU2vKnbzCElxoiB0KtLy8p+akt/AsUKEIB0wLBBdN1g/n7OrSfW4rArIC1V3IgDg8599obANcsdfeeGpM6QZiFQixD9Q4OdCm7a4kXXY"
            + "FaP9+nbwI+fe5prZgxVIOJII+q/5C4QbdkuuPAgEbVNaatSfEZBt2sG1FQAipkLfCVw+itGo8HjIpMvnmt1lkHce/pGAMYF1z4DkDZ/6BTzAtS+cULT7dJBu"
            + "62AUrdh5zK+t4MwW+BfVJ0ZyCaBfo45QCv7ATj+2ebYcZYUR0faNkA4Chou9LDH6RXQui8qFwYEIhGDs8WYB9J7jINCE40QxlWLOXmVJ8zvLlYEIgDQ26RhO"
            + "FIV4ZmnmX1URzGKi49QufLFp2Lr4MhsqX+zsm5Ze9JKrAXMd5h6f9JusuKsOiPzKGAojCHTRK9Cb8/3emcqhPclEUvjt6TcFak3Rtw6ZGtw2pY2fg/ydgq/q"
            + "2qr/dH9k+bmzcGLYYaHCx+Bqgx+r7Fd5QS3DDJL8o5KQilUc8v+S3VfTEepG/CVJBU5AGrfL6f/Wu+URKAExMeUS9DFCyidQ1G/xZxuw/DQkonFEqOS4CmkA"
            + "EJOuyvwChqBMBACMKTwCaTlb5kdezkKzyoCjTiFioKLK7sfAUtEs1JmkERy1ny/3+g0g8kYogw4bAPiLS3+ob8MsxuV+/INVBj33723Ie/ATAFBrh0yhw2jp"
            + "KG718xBAebffO0810gQtfjv098EQkGf9FaD4HR5m2p/gTGj/MrfN9eumIZGsxLIl1ChQVe9vurF1sBFKjCBsHOQxuBgIW5XFkJvaWEn6aNRW65XA11drUtDs"
            + "JgVA8dEUoChQmR8gKXyuKUJ4HxEnbQGEilJi9H9ZCyCGqjE0OBxxibX4vbN6YaEanITOEL04a/kDkBHVr8OIB4eJiyj+7edMSIpCsDXAsfGTU2wbZjL7dysu"
            + "e+WILrBaW79kxabQGI3hg2AchcaEr8NvUeZYSJP/k1Om2rVNb7vOgYrA7//e3WYw6TQSQiJ7Ih9r5NxQ1iL8I/4qNK07MYyhWIgfoDIQa9hKWKhGOqEhAomv"
            + "wxL42mmFABAimcoRroEyYgqUImCsa1T/RvrQljZMawDQiaH6AAgTF/AZDAUMRRY8688sBxJgBkf/NGIdFv+Wio3RYECwDsUJeP/pG4iSr8ZNRlRs32QVAQjI"
            + "QoDzeQ5e8Z96qDDEON4us8wQlALlrcHWSsN9yUK/XRsu/y4GgPaeXpDtNV9Utrl+5RgUO23YYsf5vM4KHfXOoX4+mKELFGozxpY8FCYHLVxVHsEoI72MEILU"
            + "z9vCWOHRyDOSAqxTorhfC9x02xsRmVIoMYKAIUyQLjiRBtMYACBm7bj995+6UHNoHP1TiR8FBGxFzqsx1hE16BtgD0Kvwt0OACrNfJt8WZftP6f/CipFdGvM"
            + "MrWhPVrRdZZhUwyaANl4cbNTdqPb0uHMO6Gkct/uZ9vMvYhpKC5/6SgW9+pKhJGjeqY3qwaVDjOiQCHGIgKaqqgWMzWNfGde2oSwIb3R61tINQIWrySGAVHS"
            + "W6QsMI3D2Tj5A04aADTiq4C2ehAhjaOAaORd/grAoV7ROLmUSrGOAEtW/IPBKECN2g/86YETxQAYRnEzPpohCLhd1+ShimYGXL0B+SW4FOEPQG/V/V2h/AlY"
            + "yMChGYYW0nIIScMe6gwjcRe+bvsSJDUgA4nwnko86N4Nl88iH2ve/BM/F64MOHc7pLlhgqEnqmugpKrRbm6PdCpsHVLx8BY5Q3HI+fdI8sMJ176psEBvmxLD"
            + "b16XdAxAJQJAgA0hWiQUjgKKFkAQAKBwEoGUTGsFVojHGeAosNh+ENB+N8BHoD/e0x4FxEC1vEVJZswcaPl4NlkxKeiRI+BSxMVNbfDAqbCu3ZKjtXZTeV6p"
            + "DZAACTVyHGyw7auy5Jgw1mppaIM9pZuKZt+aHXhnovBZj/VuFGFmwotLqtG0kTh/gjCrgUv7MEqodUF7o1u7Uv+3Ke0RAEivaFgQRoQO3c8FoBhyHmySBVhc"
            + "MPzSLuVCAMc7RAnZwMBplQYAJRUEADh8AFAGqKzIVJEcZwKmxY8CmC1G9HGySZUiALBB6Bn6ZtR/zWyUg8efqpGjh1Ezn4P+PMjbhruiHnk/NBkc31yTr/4J"
            + "c2f20jciNuDYhoJdm0pYfAiIfxRFy2s6ru4ZrlQ4TZcP7iuS64t0HoPyQo7lYRKUfb0orJFE83inT3MaWJWh78NjhL8V9SsrpGEIVNQJeEPF37nUj9nK6Wj9"
            + "3iLNT1PlrVDSZ6z3XweIvxtpRVW1FH11baO1QoHYUfv8TXj1iCjBKQN1RiAJAL5IMxskBqHAUUBEHzDevC+KTQAAAfWLpeEUwKD6gVcm/R/uoTIeRKELy1ZC"
            + "JQhpxxgSU8cNgPKrqH0X1wOgxgyFcnF2m1f+xDs/PIxGgQAQntBvxpp12IuizMRMJJYpTyFhSuo19vLWdcWyvBHlWJT/bNtmw6Twrk19QJjxtVMGXyyoN3Tt"
            + "GQO9WteqTTjsL8yHaBvy6B6/TK5UNIKgVBoA6vZMgAqQ+uyCZnNf+WAmEupcqWVwYL6SygBAKSdv9At5UD0nqYVwNigzSlsAogIpAmYLnkABg5ADfPxQUMHq"
            + "F//AqV8EsMCNX2xg2TfVE/ssimLzpw8RqkDvtRFKlUaJel23ZCuuARD3F+hxOtZdkx8BUKU0MZtSKMP6dkp9Czegn3SPmHHe5DHSYf26ZLx/Ug4cxU1Euld4"
            + "ENuLML+pvlPXOI0q42KHo1iGMP+vf9+IU0L9llGCTlEd33mm6RzLlNdRVjM4LQ1C3I7n4ZY31QOmD3wxX+2sZ1D0nT8i6ZJZzowV2EZ1ml/RPHrRT3ahhPU/"
            + "94UG6SCgb9z4YBqMoUD0jcmx9C94/fgj7utRYCLEzQsAhsenoi7VrDCSKmF0bKRBBRERVL68Atd+YMYNFVAcnNjpkt9sCp4nKzyQ78qo+9/FTESmp/Zr5SpS"
            + "TOTExWNkRHCoQSg1l92NvwICyhf8sww2m2YaH4F/oODlRRVY+MnvLkAz65/W3Z8iqCIdO3UdmtQV9t0YEFIi4rTu+dUT4xoHj9H3e/sDlB6ouH5EUhGce69y"
            + "gruvnPrRMD1iuKrXO/eoG/WfAuZjDmkLgAqmc0CBDQBUMJUF2ORNSgpkKrCPXG77/2CPeto8tCLk/nEPaSTML/xe+rftblwUjb8Phs1s68vb1PKmvUgKuKtZ"
            + "P7nsDSwrPHFmsHQzWpv5ZM0ZYoskZAqyJozbCdYTgfXYuKQAEAKFp8wcVuWgdOVrcM1G1fv9vPziOm37W/pEiXHtU2cxinCvGISWLUIm/qn4crUnsku3ON+k"
            + "uq1Uuv6LO7vrhdleNSElK/tqHWdIzpyYKWwMpBT8lRxOGgB+ddLFV6AABQQEABAUQcQCCAAgKIDdfPrPDF+Isjf5kx9Y21BOzP2mbEwLmpnaFwrcqZ3etum/"
            + "rfRSjTu8W2qk4FVSlP7+0xsxIIwekeEz4jxWk5MxhIdDV4DSDnqgjDgK2gEdJ8wfu0RAFHbHvNRA05gek/zJd3j893zVdzZUeDpy8ECWp5RKn9R6v8M62OT8"
            + "a5+hGChl6N07IA+t9lsMI8S+enyaWkBdZXqPu8wuoA6PC4X2vwJ491Yo8AHgj6gsRGtJiv8DD53xDtrBCApeJV4D9OeAfmLP99fg+QAd74ZZLA2rKts0VO6j"
            + "K4+avQpG1/3+P8Ot8XTMnH0YTkzojFAxjHxuw5FKJx3abeS0ToJGUWETT6wn3BmonIL2r9q2Wwicrqcfj1O2EB/VLYu7LcbSX1D3RtwoBB90YN7M1a1YJhy3"
            + "7e2FkcEGEew9g1N/4Stv9VAJIT8qJCVFLAPAf4qD5FUrJX3pG0+rv6qkgZM1Ra7ldDC/QPEb1P8Heqgeb/VBfKh+6xDxUjhwXIrQ6XU6oQRK1fUVxSqcVX3l"
            + "1HQYATi4X+Y2XMBxjROOc+2HxazQZJvpUt5LsdCPzxz8s3Qn0gYgg9n9/XsFHh4oqouP7n9uuPCOSRyXRXiqWDw6xAcUH8T3AEIenRcL1cJbdrHCrm+flgRd"
            + "+chHPW9jHWnHX3nh71OCpMx6VmPaL+5l1Qu7Bwl3m1ZgpUXx+5Y831NFAUD5ecNCHMO5rQRgAIDPXGekPXucWNyNA3sSvgPVNgAKCmAA3Fz6n7xYnEus722Q"
            + "cbVP/l1MSGTHoRPhXmgm/sXy7Rj97zQLbsOxrq+Sxyx2Q47Q5rojNWi0Oc74dfTTBjiFj9sjmcrKDEXbufktr5TCAgBv3mV/K1MoMyQ9Yw9Ro+jb0tDhFAdK"
            + "8Jk+4Qmo/6B89ZZyG0fr2v/5ISF8SRkeLVyDBSNczl9Pze3SSoPPrMMFIdf6vBcmhDH+MRSBI5uz8Trv3Gh6tZeaFsJ+ggcBxEL4wo1BfLrWAMAFUyDf2hpG"
            + "C/hfwQ+S4AETBE6w6g+2YknL8CF+/yf+lQlofBwrVsjJg3GWN0LvqZ/XPgHvpWFSnjwhPYEqZ0KbAxzcK+8yMQV7+iwchuZEEL5uzYhBggox6dGSABDWFyU9"
            + "FH1a2jRdeI6v7Crso6MT+2UTnU6gm4Zy8q0/4oczYh9LgRZQ3sv7bULcz27MP/ruLbSQUTVvD966KG/8dN+IaV30IUrAOoq96GhN1+f4LhV/7pH0P49JCtPQ"
            + "nLv87EC0DFz2KWZaJnBkXZgzpZsOev48cNMaiAX1G3IADgCICqQIcF8oGnsKFwc+wIkSM/iwDmX15RwpgwEAjw0AQQGEv6kAIOy5u9DGKM+GpfUyyxAuRTpR"
            + "YpsraBUzYIR0FK472oZj/aZGbo2tdY0v2TIQevHtkyUzYeK6woHjdp/2a6pz78nx0DvvEUYEAN2HIQ/gdA72wNO394OiW7FoF9pAAoBjF7VcyO6h0sZ+jTeJ"
            + "A/vp3LWpyfExrPFa0Tvo3aHtJC6V49iJ95JjY8OsNcWZ45EQrLqITc2VvblhVP8uyVFqe+XlokmpcBDOBt3Y1RoAWJHxAV6MmEMLMPogskjtDwBiCjEOuS9t"
            + "WKEJ0kwcAPDlDKmC0d9MAKB7/FGUAM7tWlTdloKA+bNBfQWWGMZnSQFJyEx4Fik4nM39B7vCnbRDvyI0QfJInRi068V1OGAzV+1hmATAxIRWEVTL3I5CgO6d"
            + "+KcKRYyFq+f8xsPNxznwhzY8I4iTetyPuKkYvLvWwjAM4LgnkQFgfd9CxjPeiOpKfhrtZchZSWCSAW9+0bbEWIPKaam+LRJ6Ee4fSwAWAPj6HQgAwfL7gj/i"
            + "BBASYAEosckVnJg2HFC/CCc8BgB4xaQjTTB67ubRf+19L4h7SA+/WNom4AKe/M1waU11S4wUAKRNh5pq26lp3o4WjZinSWqUQLtVzrYctswSBsdU+kSpKJS9"
            + "YiwMmGsbrtgEY14ZSXRFbex0KESgfBv+uCf0grJi3mRsbgCwrb1LCAPQqUkm3JEA4iEuPeaik002HpC3qKp8ZABkiGNpGRl+uIqLBUIq/fF4wQX3/rw+qPHU"
            + "GgDEnb9UwNkFGgQAPEYnxHyTEH8TnBFPpMExoETGKQLrp8SAkjS9hw8CICH49H+QRzV1ITo+Bpx/qc2HcnDHnUI2ERUdVSTxZefO0NZTP3qHnyuCWNnlXzYF"
            + "OPCxWU4DHAh4lNL6G4osN5ulhRHTEAGFkuS6FnowOlWE202wpykhBjKgqNhfVEDx1URBniPiSTuufwbdqVvyiczNTJmPQBXlt+4gFwKBIuyhVAouAX4V3AJp"
            + "DQAusecBRxpoxVM2MKwQ5DkFHt6j1t7IPQwyg4uhjoDJQjyPmcVAEI94dom/rFFiUiTH3iz6rxz9ZpKYALDgZJvPFgHVDphOqJc8UUqFBELTu3UERXurcLqk"
            + "VlYDeA4ltEgHg9VMgBT4OiCeL6MmyQbWiadwW7YTGM/RCGKq7AH65kL7GHQkp6rC/o6dBTWHXXZRHohHvogw5/qH8tLAmGHThSxghWPrcR4TAGyikgRcARAj"
            + "KhBGcngDL4K9n7sUqsEmV7jFjwJ4LZ6G7MEYSYd49kDACcTIigWs9ybRf2bAG+K9IBWv7m+72QKcqOMabAuaDv4O0PIyKjQIwTlpX9zOtp4/hL/FI1FIdiek"
            + "oatR+PMnCZRPj6Y6d+BUwaOjQFR6wu4n/hWGNMDJ7+RJHn3nOLSV4euTsuip9n+Fp8HxOWvrcAe6QXQV4vz7Kt5LymJkIlhQV5X+ABKFuMrihHCdYsJ4jB82"
            + "UeJFe06MhRAbqoSO9ms/E4v66XHdHPpPpS1G6bjA/MZmQtFRquETuAyrFxHY/Tt1KAZJg1s6EGZFTQwPPACfioPQBex2AkaMT0SncOwg2UTl5CFRaCD/aLSj"
            + "miXkH/3wIFiO7b3r8gyArs8i4Dv3lTzbVTt7KCPkAtSvvnSDBrS2AMQjSRTJymbJU/VA2uTAsEOsDXCsmKSzzcPXCQGAE2cxyyVueY7TN1emEa+0acAYf6tN"
            + "xAy/9hvixfbbbw7977x4CEKs+g/XEPqO9N2zYRT7hzV+I04lIsPWXvdfbzujEU8lDzjQphfa32OrldQDYz2cbCLTj/t/qkmDHeDMBMuhsZPRRuDKLBITyooO"
            + "BU4JD8CqcHSjh5PQDu89Fx0Svu0XeVac7hl0Jbz9A3kns1C974V847O33gi6ggCAKCTtE5rDjtEZ4uyKwQCLCRodyl7bm5wOzQBUjRWHf94yHopQfFLz1+1u"
            + "QT/NGNpgrYMjSHXTNUt7grgfu85xUwBA0j/Ena/uVZ+Sxo4ow5+E2Z63rPdzl+g+SBfqLG1um5QG934CKrBtif/Ot4hJ6KzaaunlTFMVnGzU43/wjza2G4FO"
            + "9q7EBwB6GJq1+ANFJP2rrYNOd3JGwPmLfZJh/dZqook87Gl0S1PlpzZ5+jvmbmQH7vxJXhgo8okeaC/48hsyvjUA1OcPgj9TR61uejfpVvSzqkK6UlNlLzgT"
            + "jFnZlErS/XY0AV83YTSaz2OhtCaOueTrNT0Z5UKBQgx1cBQNgczL6Hm8qZOTxevK8m+KIGD0S00JQG8Rx9xBpUewwMCAFL/NQx2mI0GqkByAit2to3yJ8Exc"
            + "heW8WwFypRwSJq0/vFAkP695zmHGDkO6eEJ6Fb/6xBCYej908vrmqnR3oDN6LSfwDwk1TEUBj7qfiTC0uhxmIunvz/bLmoy8NwIqUjFRejQ1ZQaK4H91Qp7+"
            + "Js5HQdvrH8gDENXkCSoKUMCz6SCJBfIIuomUv+C7SY9Ovyzedb0cIwirehfdiG17ySdKcWvQDbk81vXWii7VqLIrg331Dy8ULxyfhhGDYZ6Bt+Py7s98azb0"
            + "4FzUgAbyG2tDd8u7Hbjpme0mvB5cEb4IXccN2J86k4fcqPQ8dJPysuZLZELfdaIbr1+UPJVVm9yh1TMHXe9+dmjj74lSJXT4AbKfPTeqSVaovsfFK5KnSJ/o"
            + "RI1Ct5uzp0c3ueGq6QXoeu9DPfAZ0b8MjdyhBDKlQXci8/X/aD6YW/9CFeyA5zk9SVEpR5EmnO8oT3SUL6NLhb2LNLLoqc4HhWvBAZfXj+govI5Vorqfuguq"
            + "sP6uM+KF4d4xOPSj69DXta+lCPUyvb9G93UD22is+tU/os/583eFMhTFGGbnivVfSsTp9q0liNz8eW8og/pJR8Xbzc92VvzxAUD7ZC3qLne0t5wjDMM+Q7dq"
            + "Wz/q7Lue/RWxxNK+srowgeR6cO1CE6zedXgSCplTISP2e1CTsnGW0aM2ocZ6T8xC+4Kp8IfykCY1vB5CoD2IxvV3FZnWDChDjTUt8l1vH/dKqRe+u5JBsgqp"
            + "eh3d6m6bK+8wemoAEmRwppM80dO+4YCXgtue+xUACdKj8o2PoRbfurLoTIYWIWEAAAXwSURBVCnbMSNVTMMBR7DWIo4fQxZ/9Av3HLvUEJE+IEFMIjh6Gqvd"
            + "nq9Hh6K5bFXhiVK+/cAe4rCz3+JkxIKirLlwA2z47P5ncmqY9gMyUsQ1gG3X//j2PzPieXH9wnkwLbUla85KHwljXz9dOEKECnt41PeHqh2qmPS7b0WqyP58"
            + "+b/fflfWtAhh54w6c0V21lUrq+80ZnwsOmey7jOccHzdykx4jKey7ycHsi7XM5Fp4weHIw/m3Pf4qziJ6CA1ULaLcBUlZ+vD0FCNeH7Uv08aPeqYAXf2Docd"
            + "cH1TTGJJ95+L5HbvRnkRwMjn0W5++9ISWfT04Aeh4nNHviVcvOglWtwCDgqP7w/jTKwZiZpkFAk41uP2sD568zRMgzZ0He9ff1NjMCdwZnCZaEK76muvV5ls"
            + "HrGICzJm1N/cAlA+UO/ru9Pe8rl2Bwb7w5aLHpfXab56Pr/K4RV9unN95B2KTGQBKAwvouHnWael4sqlEotLlADPl1FYAmB4ze4bP3Pxhbyyejeay/lr96rx"
            + "pf9e1GhudThhb6n0k8jf4Ly20pMHTxZbnYiB3M9dSYyJqO/QMFwfK4/r1EPI8+I3RsiTvLjvvYLy8FWzSS0Q+j4rCPJ43sE0wLRvuoKQu5dgp3GmnQ9Wf/V0"
            + "PE5SYc/72t84iCzn+736ERlZbL89ADzYAG741M7GAcAuuzhf91mW5XwIWjFDpfgNAIDusNLeVL3X21Q/t7873vjRyatdTcPnbR5A80ICTYhcJ4Z9ZhGHUZQT"
            + "r/K+6j3uxhkM9YA/MVBLUBY1BwE5v1Qvj+tdLojDNkRe7pX6UbMQAACu1VHEtKr59UEU+DPsgqI/c7Ym/zIWn3nDcvlWBVQ9guuAMUlv1rVuf82LcfT/CwBQ"
            + "qPoe4lrTlj+mo34LAFAoU1fbWg+fZ08m7vgpu6+yBxm/1+IJxm/wNTRuZ2LIp96Qu69yrSxQ9sRIA8lM2u0cIizoKo/ruvdRBJB9Sx5s033OcULbubyBMhqg"
            + "uq+4hQjxtYvw8ZeKfrWmBbnx9VgS+MzY5Q4sgMudgs8IdfLfq1uIIFfydKKce8FuRgCg1OnftNQgz/HJOrm3ohACAKXqtqS8JQLUfdFdhS0AquR/Xms5fhfm"
            + "RhHon+pNxHbPIhkBOEo76peWM1jdmr4GEvnRLkFWjOM5efpLTRT96HPJ8ugNH7gFA4C3/VPe7o3eywKMAPfG20k4SeknbbM3Qwjn2DaZLIuaSvhrsatZBjw1"
            + "b/UkEV91/NQfGprr51nz17dHyxqJ0N3I/vvwJgKARhWMnXPSj328p2RxD7XsW5EIAUBBKaOmbzF7/bTXduC+GCWBACjDJ35n9CvAU7Z8gJ6k/SknxHWPIbK0"
            + "R9XhxUt+/OPs2Q+20zIkM9hocSltd4I8nseiiQfYH5Y3bMzYSmi9sEd6/Hqzb4RqufM/nzQ5LkarUrAuk/HAT+cbSFIggH3n4YGT+yZE6tQeh7n6zM8n68lS"
            + "IUDVsh/GTOqUGK6jnA1VZXt2FhHRe4z7L/8wekB0WAij8Lrqq7P35VY527Sn7qY6Sgh4TeuzMif0jQnVabyOBmth1v7rzt/uNCTAWnccTZvYJzFKr6Fd9jrT"
            + "ma05Ji8J+9mGvWe73j40PsKgVThs1mv79hU1sCSXw4zsiTK/Dl2U14HyT76/bXxaVJhe5XbUmU5vz7G4OJIOxM9HDq/po1pZLFQ9Mgy1ZPsGWWJLdfhbPDwI"
            + "1PSpxP3OvwIPVHj7lDA9bbeVl9eSCw9Fq2MTY/Rqt9143eiRJX3a+PhQLeWy1VTbAHn1+oh2yXGhOmCvryqrrJer/roFMAsa/PyVTG3oig6m9+wpxpTdbgNv"
            + "aKoAV3YJtg6oNPHxEaFat81qrrR726L+qU/AnZXlywjOCadV6oh2sQYdba+3GKtcLDH7KZU2Ni4qXM/b6szXzS6OqP3KyWLq8I69MrdSUrRS2y42MjTEVW+p"
            + "rnV5ObLrjTvehdIQS76Xt4tXMw5tvwPyEEyhffwfcCmd2/y0xNLr/wLimDonVxZI7AAAAABJRU5ErkJggg==";

        static readonly Lazy<Mat[]> Bank = new Lazy<Mat[]>(BuildBank, LazyThreadSafetyMode.ExecutionAndPublication);

        readonly struct Comp
        {
            public readonly int X, Y, W, H, Label;
            public Comp(int x, int y, int w, int h, int l) { X = x; Y = y; W = w; H = h; Label = l; }
        }

        /// <param name="image">8 位图, 1 / 3 / 4 通道(灰度 / BGR / BGRA)。别的位深 / 通道数返回 CannotDetermine。
        /// 传进来的 Mat 不会被修改, 也不会被释放。</param>
        public static AmountGlyphResult Check(Mat image)
        {
            if (image == null) throw new ArgumentNullException(nameof(image));
            var res = new AmountGlyphResult { Verdict = AmountGlyphVerdict.CannotDetermine };
            if (image.Empty()) { res.Reason = "图为空"; return res; }
            if (image.Depth() != MatType.CV_8U) { res.Reason = "不是 8 位图, 不判"; return res; }
            int cn = image.Channels();
            if (cn == 3)
            {
                if (image.IsContinuous()) return Run(image, res);
                using var c = image.Clone();
                return Run(c, res);
            }
            if (cn != 1 && cn != 4) { res.Reason = $"不支持 {cn} 通道, 不判"; return res; }
            using var bgr = new Mat();
            Cv2.CvtColor(image, bgr, cn == 4 ? ColorConversionCodes.BGRA2BGR : ColorConversionCodes.GRAY2BGR);
            return Run(bgr, res);
        }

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

        /// <summary>直方图里第 k 小(k 从 0 起)的值</summary>
        static int Kth(long[] hist, long k)
        {
            long acc = 0;
            for (int v = 0; v < 256; v++) { acc += hist[v]; if (acc >= k + 1) return v; }
            return 255;
        }

        /// <summary>非负整数 a / b 四舍五入</summary>
        static int RDiv(int a, int b) => (2 * a + b) / (2 * b);

        static Mat MatOf(float[] f, int rows, int cols)
        {
            var m = new Mat(rows, cols, MatType.CV_32FC1);
            System.Runtime.InteropServices.Marshal.Copy(f, 0, m.Data, f.Length);
            return m;
        }

        static float[] FloatsOf(Mat m)
        {
            // 只用于新分配的 Mat(连续)
            var f = new float[m.Rows * m.Cols];
            System.Runtime.InteropServices.Marshal.Copy(m.Data, f, 0, f.Length);
            return f;
        }

        /// <summary>GH 高、nw 宽的 float 块放进 GH x GW 画布水平居中(太宽从两边各裁一半)</summary>
        static float[] Center(float[] q, int nw)
        {
            int cut = 0, useW = nw;
            if (nw > GW) { cut = (nw - GW) / 2; useW = GW; }
            int ox = (GW - useW) / 2;
            var o = new float[GH * GW];
            for (int y = 0; y < GH; y++)
                for (int x = 0; x < useW; x++)
                    o[y * GW + ox + x] = q[y * nw + cut + x];
            return o;
        }

        static Mat Bolder(float[] t, int iterations)
        {
            using var m = MatOf(t, GH, GW);
            using var big = new Mat();
            Cv2.CopyMakeBorder(m, big, 4, 4, 4, 4, BorderTypes.Constant, Scalar.All(0));
            using var k = Cv2.GetStructuringElement(MorphShapes.Ellipse, new Size(3, 3));
            using var d = new Mat();
            Cv2.Dilate(big, d, k, null, iterations);
            var df = FloatsOf(d);
            int R = d.Rows, Cc = d.Cols, y0 = R, y1 = -1, x0 = Cc, x1 = -1;
            for (int y = 0; y < R; y++)
                for (int x = 0; x < Cc; x++)
                    if (df[y * Cc + x] > 0.15f)
                    {
                        if (y < y0) y0 = y;
                        if (y > y1) y1 = y;
                        if (x < x0) x0 = x;
                        if (x > x1) x1 = x;
                    }
            int ch = y1 - y0 + 1, cw = x1 - x0 + 1;
            using var crop = new Mat(d, new Rect(x0, y0, cw, ch));
            using var cc = crop.Clone();
            int nw = Math.Min(GW, Math.Max(1, RDiv(cw * GH, ch)));
            using var q = new Mat();
            Cv2.Resize(cc, q, new Size(nw, GH), 0, 0, InterpolationFlags.Area);
            return MatOf(Center(FloatsOf(q), nw), GH, GW);
        }

        /// <summary>48 个模板: 每个原模板 + 加粗 1 + 加粗 2(顺序: 模板 0 的三个, 模板 1 的三个 ...)</summary>
        static Mat[] BuildBank()
        {
            byte[] png = Convert.FromBase64String(TemplatesPngB64);
            using var tile = Cv2.ImDecode(png, ImreadModes.Grayscale);
            if (tile.Empty() || tile.Rows != GH || tile.Cols != GW * Labels.Length)
                throw new InvalidOperationException("AmountGlyphCheck 模板解码失败");
            var tb = new byte[GH * GW * Labels.Length];
            System.Runtime.InteropServices.Marshal.Copy(tile.Data, tb, 0, tb.Length);
            var bank = new Mat[Labels.Length * 3];
            for (int j = 0; j < Labels.Length; j++)
            {
                var t = new float[GH * GW];
                for (int y = 0; y < GH; y++)
                    for (int x = 0; x < GW; x++)
                        t[y * GW + x] = tb[y * GW * Labels.Length + j * GW + x] / 255f;
                bank[3 * j] = MatOf(t, GH, GW);
                bank[3 * j + 1] = Bolder(t, 1);
                bank[3 * j + 2] = Bolder(t, 2);
            }
            return bank;
        }

        /// <summary>第 7 步: 数字块 -&gt; 48 x 64 软墨画布</summary>
        static float[] NormGlyph(int[] vInt, int[] labA, int cw, int chh, Comp c, int C)
        {
            int y0 = Math.Max(0, c.Y - 1), y1 = Math.Min(chh, c.Y + c.H + 1);
            int x0 = Math.Max(0, c.X - 1), x1 = Math.Min(cw, c.X + c.W + 1);
            int ww = x1 - x0, hh = y1 - y0;
            var mb = new byte[ww * hh];
            for (int y = 0; y < hh; y++)
                for (int x = 0; x < ww; x++)
                    mb[y * ww + x] = (byte)(labA[(long)(y0 + y) * cw + x0 + x] == c.Label ? 1 : 0);
            var pf = new float[ww * hh];
            using (var m = new Mat(hh, ww, MatType.CV_8UC1))
            using (var md = new Mat())
            using (var k3 = new Mat(3, 3, MatType.CV_8UC1, Scalar.All(1)))
            {
                System.Runtime.InteropServices.Marshal.Copy(mb, 0, m.Data, mb.Length);
                Cv2.Dilate(m, md, k3);
                var mdb = new byte[ww * hh];
                System.Runtime.InteropServices.Marshal.Copy(md.Data, mdb, 0, mdb.Length);
                float fc = C;
                for (int y = 0; y < hh; y++)
                    for (int x = 0; x < ww; x++)
                        if (mdb[y * ww + x] != 0) pf[y * ww + x] = vInt[(long)(y0 + y) * cw + x0 + x] / fc;
            }
            int nh = GH + RDiv((hh - c.H) * GH, c.H);
            int nw = Math.Max(1, RDiv(ww * GH, c.H));
            float[] qf;
            using (var p = MatOf(pf, hh, ww))
            using (var q = new Mat())
            {
                Cv2.Resize(p, q, new Size(nw, nh), 0, 0, InterpolationFlags.Area);
                qf = FloatsOf(q);
            }
            int top = RDiv((c.Y - y0) * GH, c.H);
            var rows = new float[GH * nw];
            for (int y = 0; y < GH; y++)
            {
                int sy = top + y;
                if (sy >= nh) break;
                Array.Copy(qf, sy * nw, rows, y * nw, nw);
            }
            return Center(rows, nw);
        }

        /// <summary>第 9 步: 画布补 3 像素, 和 48 个模板 TM_CCOEFF_NORMED 的最大值, 和最像的模板序号</summary>
        static (double Score, int Index) GlyphScore(float[] g)
        {
            var bank = Bank.Value;
            double best = 0;
            int bj = -1;
            using var gm = MatOf(g, GH, GW);
            using var gp = new Mat();
            Cv2.CopyMakeBorder(gm, gp, Pad, Pad, Pad, Pad, BorderTypes.Constant, Scalar.All(0));
            using var r = new Mat();
            for (int j = 0; j < bank.Length; j++)
            {
                Cv2.MatchTemplate(gp, bank[j], r, TemplateMatchModes.CCoeffNormed);
                Cv2.MinMaxLoc(r, out double _, out double s);
                if (double.IsNaN(s)) s = 0;
                if (s > best) { best = s; bj = j; }
            }
            return (best, bj);
        }

        static AmountGlyphResult Run(Mat bgr, AmountGlyphResult res)
        {
            int W = bgr.Width, H = bgr.Height;
            if (W < 300 || H * 10 < 16 * W) { res.Reason = "不是整屏竖截图"; return res; }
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

            // 2. 行带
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

            // 3. 找金额
            int amt = -1;
            for (int i = 0; i < B.Count; i++)
            {
                var t = B[i];
                int h = t.B - t.A;
                if (!Centered(t) || !(30 * W <= h * 1000 && h * 1000 <= 95 * W) || (t.X1 - t.X0) * 2 < 3 * h) continue;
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
                if (i < 2 || i + 2 >= B.Count) continue;
                var lg0 = B[i - 2]; var nm0 = B[i - 1]; var st0 = B[i + 1]; var row0 = B[i + 2];
                if (!(Centered(nm0) && Centered(st0)) || (st0.X1 - st0.X0) * 2 > W || row0.X0 * 100 > 12 * W) continue;
                if (Math.Abs(lg0.X0 + lg0.X1 - W) * 100 > 4 * W) continue;
                if (h < st0.B - st0.A) continue;
                amt = i;
                break;
            }
            if (amt < 0)
            {
                res.Reason = "没找到 logo / 名字 / 金额 / 交易成功 / 第一行 这样的一摞(不是账单详情这种页面)";
                return res;
            }
            var LG = B[amt - 2]; var N = B[amt - 1]; var A = B[amt]; var S = B[amt + 1];
            res.Found = true;

            // 4. 名字 / 交易成功 是 #333 深灰字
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
            int statusInk;
            {
                var hist = new long[256];
                long n = 0;
                for (int y = S.A; y < S.B; y++)
                    for (int x = S.X0; x < S.X1; x++) { hist[mn[(long)y * W + x]]++; n++; }
                statusInk = Kth(hist, n * 2 / 100);
            }
            int nameH = N.B - N.A, statusH = S.B - S.A;
            if (DarkText(N) * 16 < nameH * nameH || DarkText(S) * 16 < statusH * statusH || statusInk > StatusInkMax)
            {
                res.Reason = "名字或交易成功不是 #333 深灰字(不像支付宝账单详情), 不判"; return res;
            }

            int L = Math.Max(LG.B - LG.A, LG.X1 - LG.X0);
            int D = S.B - N.B;
            res.Logo = L; res.Stack = D;

            // 5. 金额裁块
            int pad = Math.Max(3, (A.B - A.A) / 4);
            int ya = Math.Max(0, A.A - pad), yb = Math.Min(H, A.B + pad);
            int cxa = Math.Max(0, A.X0 - pad), cxb = Math.Min(W, A.X1 + pad);
            int cw = cxb - cxa, ch = yb - ya;
            var g8 = new byte[(long)cw * ch];
            using (var roi = new Mat(bgr, new Rect(cxa, ya, cw, ch)))
            using (var gray = new Mat())
            {
                Cv2.CvtColor(roi, gray, ColorConversionCodes.BGR2GRAY);     // 新分配的 Mat, 连续
                System.Runtime.InteropServices.Marshal.Copy(gray.Data, g8, 0, g8.Length);
            }
            int bg, lowInk;
            {
                var hb = new long[256];
                long nb = 0;
                for (int x = 0; x < cw; x++) { hb[g8[x]]++; hb[g8[(long)(ch - 1) * cw + x]]++; nb += 2; }
                for (int y = 0; y < ch; y++) { hb[g8[(long)y * cw]]++; hb[g8[(long)y * cw + cw - 1]]++; nb += 2; }
                bg = Kth(hb, (nb - 1) / 2);
                var ha = new long[256];
                foreach (var v in g8) ha[v]++;
                lowInk = Kth(ha, (long)g8.Length * 2 / 100);
            }
            int C = bg - lowInk;
            if (C < MinContrast) { res.Reason = "金额和底色差太小, 不判"; return res; }

            var vInt = new int[g8.Length];
            var hbin = new byte[g8.Length];
            for (long i = 0; i < g8.Length; i++)
            {
                int d = bg - g8[i];
                int vv = d < 0 ? 0 : (d > C ? C : d);
                vInt[i] = vv;
                hbin[i] = (byte)(vv * 2 >= C ? 1 : 0);
            }
            var cs = new List<Comp>();
            int[] labA;
            using (var half = new Mat(ch, cw, MatType.CV_8UC1))
            using (var lab = new Mat())
            using (var stats = new Mat())
            using (var cent = new Mat())
            {
                System.Runtime.InteropServices.Marshal.Copy(hbin, 0, half.Data, hbin.Length);
                int n = Cv2.ConnectedComponentsWithStats(half, lab, stats, cent, PixelConnectivity.Connectivity8, MatType.CV_32S);
                for (int i = 1; i < n; i++)
                {
                    if (stats.At<int>(i, (int)ConnectedComponentsTypes.Area) < 2) continue;
                    cs.Add(new Comp(stats.At<int>(i, (int)ConnectedComponentsTypes.Left), stats.At<int>(i, (int)ConnectedComponentsTypes.Top),
                                    stats.At<int>(i, (int)ConnectedComponentsTypes.Width), stats.At<int>(i, (int)ConnectedComponentsTypes.Height), i));
                }
                labA = new int[(long)cw * ch];
                System.Runtime.InteropServices.Marshal.Copy(lab.Data, labA, 0, labA.Length);
            }
            if (cs.Count == 0) { res.Reason = "金额行里没有字块"; return res; }
            int hmax = 0;
            foreach (var c in cs) hmax = Math.Max(hmax, c.H);
            var digits = new List<Comp>();
            foreach (var c in cs) if (c.H * 4 >= 3 * hmax && c.W * 2 < 3 * c.H) digits.Add(c);
            if (digits.Count < 2) { res.Reason = "数字不够两个"; return res; }
            digits.Sort((p, q) =>
            {
                int k = p.X.CompareTo(q.X);
                if (k == 0) k = p.Y.CompareTo(q.Y);
                if (k == 0) k = p.W.CompareTo(q.W);
                if (k == 0) k = p.H.CompareTo(q.H);
                if (k == 0) k = p.Label.CompareTo(q.Label);
                return k;
            });
            res.DigitHeight = hmax;

            // 6. logo / 数字大小
            if (L * 100 > LogoMaxPercent * W)
            {
                res.Reason = $"logo {L} 像素超过屏宽 {LogoMaxPercent}%(不是标准账单详情), 不判"; return res;
            }
            if (hmax < MinDigitHeight) { res.Reason = $"金额数字只有 {hmax} 像素高, 太小不判"; return res; }

            // 7. 金额像一串数字: 每块是单个数字、高低齐; 有小数点, 小数点后正好两个数字
            foreach (var c in digits)
            {
                if (c.W * 10 > 9 * c.H) { res.Reason = "金额里有块太宽(不像单个数字, 比如字粘在一起), 不判"; return res; }
                if (c.H * 100 < MinHeightPercent * hmax) { res.Reason = "金额里的字高低不齐(不像一串数字), 不判"; return res; }
            }
            var bots = new List<int>();
            foreach (var c in digits) bots.Add(c.Y + c.H);
            bots.Sort();
            int mb = bots[(bots.Count - 1) / 2];
            var dset = new HashSet<int>();
            foreach (var c in digits) dset.Add(c.Label);
            bool point = false;
            foreach (var c in cs)
            {
                if (dset.Contains(c.Label) || c.W * 3 > hmax || c.H * 3 > hmax || Math.Abs(c.Y + c.H - mb) * 6 > hmax) continue;
                int right = 0, left = 0;
                foreach (var d in digits) { if (d.X > c.X) right++; if (d.X < c.X) left++; }
                if (right == 2 && left >= 1) { point = true; break; }
            }
            if (!point) { res.Reason = "金额不是 小数点后两位 的样子(没找到小数点), 不判"; return res; }

            // 8 ~ 10. 每个数字和模板比
            var sc = new List<(double S, char Like, int Idx)>();
            for (int k = 0; k < digits.Count; k++)
            {
                var (s, j) = GlyphScore(NormGlyph(vInt, labA, cw, ch, digits[k], C));
                sc.Add((s, j >= 0 ? Labels[j / 3] : '?', k));
            }
            res.DigitCount = sc.Count;
            var all = new double[sc.Count];
            for (int i = 0; i < sc.Count; i++) all[i] = sc[i].S;
            res.Scores = all;
            var worst = sc[0];
            foreach (var t in sc)
                if (t.S < worst.S || (t.S == worst.S && (t.Like < worst.Like || (t.Like == worst.Like && t.Idx < worst.Idx)))) worst = t;
            var srt = (double[])all.Clone();
            Array.Sort(srt);
            res.WorstScore = worst.S; res.SecondScore = srt[1]; res.WorstLike = worst.Like; res.WorstIndex = worst.Idx;
            var ci = CultureInfo.InvariantCulture;
            if (worst.S < NotDigitScore)
            {
                res.Reason = $"金额里第 {worst.Idx + 1} 个块和哪个数字都不像(相似度 {worst.S.ToString("F3", ci)}), 不判"; return res;
            }

            // 11. 判: 有数字的分 < 门槛(最像 5 的 FlagScore5, 别的 FlagScore)-> 可疑, 报不过门槛的里分最低的那个
            bool hasBad = false;
            var bad = sc[0];
            foreach (var t in sc)
            {
                if (t.S >= (t.Like == '5' ? FlagScore5 : FlagScore)) continue;
                if (!hasBad || t.S < bad.S || (t.S == bad.S && (t.Like < bad.Like || (t.Like == bad.Like && t.Idx < bad.Idx))))
                {
                    bad = t;
                    hasBad = true;
                }
            }
            if (hasBad)
            {
                res.Verdict = AmountGlyphVerdict.Suspicious;
                res.Reason = $"可疑: 金额数字字形和支付宝金额字体对不上, 第 {bad.Idx + 1} 个数字(最像 {bad.Like})相似度 " +
                             $"{bad.S.ToString("F3", ci)}(真图一般 >= 0.93; < {FlagScore.ToString("F2", ci)} 判可疑, 5 是 < {FlagScore5.ToString("F2", ci)})";
            }
            else
            {
                res.Verdict = AmountGlyphVerdict.Ok;
                res.Reason = $"正常: 金额 {sc.Count} 个数字都是支付宝金额字体, 最低相似度 {worst.S.ToString("F3", ci)}";
            }
            return res;
        }
    }
}
