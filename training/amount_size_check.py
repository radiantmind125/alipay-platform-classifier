r"""白图 账单详情 金额字号 / 负号颜色检查 —— AmountSizeCheck.cs 的 Python 参考实现(2026-12-18, 经理 1221 / 1222 / 1223)。

起因
----
12-18 Mika 给的 3 张假图(1272x2800, JPEG 质量 80, 账单详情 转到银行卡): 名字、交易成功、下面每一行都是真图原样,
只有金额是用支付宝自己的数字字体重打的, 字号小了, 每张还不一样(金额里 0 的高 72 / 74 / 69 像素, 同尺寸真图 78)。
12-18 晚 1223(玄武 群里: 金额字体不对, 系统给成功了): 1264x2780 OPPO 一类, 金额字号反而大了(0 高 82, 同尺寸真图 77,
logo、名字底到交易成功底都是标准大小), 负号笔画灰度 27 比数字 51(#333)深。已有的检查都判不出来。

为什么能判
----------
安卓上支付宝金额的字号按 dp 定: 同一个分辨率、同一个显示大小, 金额里 0 的高是定值, 换系统字号(名字、交易成功变大变小)
金额不变。改"显示大小"的手机整页一起缩放, logo 也跟着缩放。苹果更大 / 更小字体时金额和名字一起变, logo 不变。
所以只在 logo 是这个分辨率的标准大小时判(显示大小没改):
  偏小 = 金额同时比 (1) 这个分辨率真图常见的最小 0 高 Zlo 矮 >= 3 像素、并且 >= 4%;
                    (2) 按本页 名字底到交易成功底 D 折算, 也比真图矮 >= 4%(苹果改小字体时 D 也小, 不判)。
  偏大 = 0 比真图常见的最大 0 高 Zhi 高 >= 3 像素、并且 >= 4%, 而且 D 在真图 Dm 的 98%~102%,
         而且按 D 折算也大 >= 4%(苹果更大字体时名字、交易成功也大, D 也大, 不判; 整页一起放大一点的机型也不判)。
只量金额里的 0: 0 上下都是圆的, 比 1 / 4 / 7 高 2 像素左右(1272x2800: 0 是 78, 没有 0 的金额量出来 76)。
负号颜色不用尺寸表: 支付宝负号和数字同一个颜色 #333。服务器 72.7 万张真图: 宽 >= 1000 的负号最多比数字深 7,
宽 700~999 最多深 9, 宽 < 700 的小图笔画细、最多深 11 -> 宽 < 700 不看负号, 深 >= 16 才判。
1223 负号比数字深 24(JPEG 质量 40、缩到 0.75 也还深 23~26)。

尺寸表(12-19 服务器白图普查 amts_1221: 89.6 万张, 73.6 万张量到 账单详情, 64.2 万张金额里有 0)
--------------------------------------------------------------------------------------------
每个分辨率: Lm = 0 页里 logo 大小的众数; 只看 logo 在 Lm 98%~102% 的页(>= 100 张才进表, 137 个尺寸, 占有 0 页的 99%);
Zlo / Zhi = 这些页里 0 高出现 >= 10 张且 >= 1% 的最小 / 最大值(同一分辨率有的机型金额小 1~3 像素, 比如 1156x2510 有 68 和 70
两档, 都算真图); Dm = 0 高等于众数那些页的 D 的下中位数。
按这张表在 42.5 万张能判的页上模拟: 偏小 143 张、偏大 23 张; 偏小里本机有原图的 90 多张逐张看过, 都是改过的金额
(字体不对、补丁底色、没有小数 / 千分位逗号、整块缩小后边发糊), 没有一张真图。

定稿普查(12-19 amts_1219, 整池 89.6 万张跑这套判法, 判 2 的原图全部拷回来逐张看)
--------------------------------------------------------------------------------
判 2 一共 168 张(偏小 143、偏大 23、负号 2), 全是改过的图: 除了字号, 每张至少还有一处和同尺寸真图不一样
(0 的宽高比 / 金额边发糊 / 数字颜色不是 #333 / 金额不在正中 / 补丁 / 没有小数或逗号 / 同一模板连发)。
真图里系统字号调大调小的几千张(交易成功 宽 3%~8%): 金额都是标准大小, 一张没判。
看完以后收紧两处(只为留余量, 这 168 张里只少判 2 张偏大): 负号只看宽 >= 700 的图、深 >= 16 才判;
偏大加"按 D 折算也大 >= 4%"(1200x2608 有一档机型金额大 2 像素、D 也大 1%, 防它再大一点被误判)。

做法(和 AmountSizeCheck.cs 一步一步对应, 改一边要同步改另一边)
------------------------------------------------------------
1. 整屏竖截图: W >= 300, H >= 1.6W。
2. 行带(和 WhiteDotCheck 一样): 墨 = min(B,G,R) < 200, 只看 0.04W~0.96W、上面 0.6H, 每行 >= 2 个墨点算有字,
   缝 <= max(2, W/250) 的合并。
3. 找金额(和 WhiteDotCheck 第 3 步一样): logo / 名字 / 金额 / 交易成功 / 第一行。
4. 名字、交易成功 是 #333 深灰字(和 WhiteDotCheck 第 4 步一样)。L = max(logo 行带高, 宽), D = 交易成功底 - 名字底。
5. 金额裁块(四周扩 max(3, 行高/4))转灰度; 底色 = 一圈边的下中位数, 墨 = 2% 分位, C = 底色 - 墨 < 60 不判;
   v = clamp(底色 - 灰度, 0, C); v * 2 >= C 做 8 连通块(面积 >= 2); 数字 = 高 * 4 >= 3 * 最高块 且 宽 * 2 < 3 * 高。
6. 负号颜色: 笔画芯 = 块掩码(外接框里)3x3 腐蚀 2 次后的像素(剩不到 4 个只腐蚀 1 次, 再不到 2 个用整块)。
   数字芯 = 所有数字块芯像素灰度的下中位数。负号 = 最左边的块, 不是数字, 宽 > 2 * 高, 高 * 10 < 3 * 最高块; 高 >= 4 才量,
   负号芯 = 它芯像素的下中位数。图宽 >= 700 且 数字芯在 38~64(#333) 且 负号芯 + 16 <= 数字芯 -> 可疑(不看尺寸表)。
7. 分辨率不在表里, 字号不判。logo 要在表里标准大小 Lm 的 98%~102%(圆形银行 logo 正好填满框), 不然不判。
8. 0: 数字块外接框里, 不是这个块的像素做 4 连通块, 不碰框边的是洞; 正好一个洞, 洞高 * 2 >= 块高,
   |洞上沿 * 2 + 洞高 - 块高| * 100 <= 16 * 块高(洞在正中), 块宽在块高的 50%~80%。h0 = 0 的高的下中位数; 没有 0 不判。
9. 偏小 = h0 + 3 <= Zlo 且 h0 * 100 <= 96 * Zlo 且 h0 * Dm * 100 <= 96 * Zlo * D;
   偏大 = h0 >= Zhi + 3 且 h0 * 100 >= 104 * Zhi 且 |D - Dm| * 100 <= 2 * Dm 且 h0 * Dm * 100 >= 104 * Zhi * D。

返回: v 0 判不了 / 1 正常 / 2 可疑(和别的检查一样 Ok=1 Suspicious=2 CannotDetermine=0)。

用法
----
    python -I training/amount_size_check.py 图 [图 ...]
    python -I training/amount_size_check.py 目录或@清单 --workers 8 --out 结果.csv [--table 尺寸表.csv]
"""
from __future__ import annotations

import os
import sys

import numpy as np

SMALL_PX = 3        # 0 比真图常见最小值 Zlo 矮 >= 3 像素
SMALL_PCT = 96      # 并且 h0 * 100 <= 96 * Zlo
REL_PCT = 96        # 按 D 折算也矮 >= 4%: h0 * Dm * 100 <= 96 * Zlo * D
BIG_PX = 3          # 0 比真图常见最大值 Zhi 高 >= 3 像素
BIG_PCT = 104       # 并且 h0 * 100 >= 104 * Zhi
BIG_REL_PCT = 104   # 按 D 折算也大 >= 4%: h0 * Dm * 100 >= 104 * Zhi * D
STACK_TOL_PCT = 2   # 判偏大时 D 要在 Dm 的 98%~102%
LOGO_TOL_PCT = 2    # logo 要在标准大小的 98%~102%
MINUS_DARKER = 16   # 负号芯 + 16 <= 数字芯 判可疑
MINUS_MIN_W = 700   # 图宽 >= 700 才看负号颜色(小图笔画细, 真图负号也会深到 11)
MINUS_MIN_H = 4     # 负号高 >= 4 像素才量颜色
CORE_LO = 38        # 数字芯在 38~64(#333 = 51)才看负号
CORE_HI = 64
INK = 200
DARK = 160
NEUTRAL = 40
TEXT_DARK = 110
STATUS_INK_MAX = 80
MIN_CONTRAST = 60

# (W, H) -> (Zlo, Zhi 真图金额里 0 的高常见的最小 / 最大值, Lm 标准 logo 大小, Dm 名字底到交易成功底)。
# 12-19 服务器白图普查 amts_1221(89.6 万张)算的, 137 个尺寸; 做法见文件头。
TABLE = {
    (573, 1280): (35, 35, 63, 107), (576, 1280): (34, 35, 62, 107), (589, 1280): (35, 36, 63, 108),
    (590, 1280): (35, 36, 64, 109), (591, 1280): (35, 36, 63, 109), (720, 1560): (43, 43, 77, 134),
    (720, 1570): (43, 43, 77, 133), (720, 1600): (43, 43, 77, 134), (720, 1604): (43, 43, 77, 134),
    (720, 1608): (41, 43, 77, 134), (720, 1610): (43, 43, 77, 135), (720, 1612): (43, 43, 77, 134),
    (720, 1640): (43, 43, 77, 134), (750, 1334): (46, 46, 80, 140), (750, 1624): (46, 46, 80, 140),
    (828, 1792): (50, 51, 89, 154), (904, 2316): (51, 51, 90, 155), (960, 2079): (59, 59, 102, 176),
    (968, 2376): (57, 57, 102, 178), (1008, 2187): (61, 61, 109, 188), (1008, 2232): (56, 56, 98, 172),
    (1020, 2250): (62, 63, 109, 190), (1060, 2376): (64, 64, 114, 198), (1080, 2244): (66, 66, 116, 201),
    (1080, 2280): (66, 66, 116, 201), (1080, 2310): (66, 66, 116, 201), (1080, 2316): (66, 66, 116, 201),
    (1080, 2340): (66, 66, 116, 201), (1080, 2344): (66, 66, 116, 201), (1080, 2352): (66, 66, 116, 201),
    (1080, 2354): (66, 66, 116, 201), (1080, 2358): (66, 66, 116, 201), (1080, 2362): (66, 66, 116, 201),
    (1080, 2372): (66, 66, 116, 201), (1080, 2373): (66, 66, 116, 201), (1080, 2374): (66, 66, 116, 201),
    (1080, 2376): (66, 66, 116, 201), (1080, 2378): (66, 66, 116, 201), (1080, 2388): (66, 66, 116, 201),
    (1080, 2392): (66, 66, 116, 201), (1080, 2400): (66, 66, 116, 201), (1080, 2404): (66, 66, 116, 201),
    (1080, 2406): (66, 66, 116, 201), (1080, 2408): (66, 66, 116, 201), (1080, 2412): (66, 66, 116, 201),
    (1080, 2414): (66, 66, 116, 201), (1080, 2420): (66, 66, 116, 202), (1080, 2440): (62, 64, 107, 187),
    (1080, 2444): (62, 64, 107, 187), (1080, 2460): (66, 66, 115, 201), (1080, 2504): (62, 64, 107, 187),
    (1080, 2520): (66, 66, 116, 201), (1080, 2560): (66, 66, 116, 202), (1080, 2640): (66, 66, 116, 201),
    (1084, 2412): (66, 66, 116, 201), (1088, 2348): (66, 67, 117, 204), (1088, 2400): (66, 66, 116, 203),
    (1100, 2380): (66, 66, 116, 203), (1116, 2480): (67, 67, 116, 203), (1116, 2484): (63, 63, 111, 194),
    (1120, 2436): (67, 67, 116, 203), (1120, 2528): (63, 63, 111, 195), (1122, 2442): (69, 69, 120, 209),
    (1125, 2436): (69, 69, 120, 209), (1128, 2444): (67, 69, 120, 210), (1133, 2453): (69, 69, 120, 208),
    (1136, 2690): (70, 70, 121, 212), (1140, 2616): (63, 63, 111, 193), (1152, 2376): (70, 70, 123, 215),
    (1152, 2520): (70, 70, 122, 214), (1156, 2510): (68, 70, 123, 215), (1160, 2700): (70, 71, 123, 214),
    (1170, 2532): (71, 71, 125, 215), (1172, 2748): (70, 71, 125, 218), (1176, 2400): (71, 72, 125, 219),
    (1179, 2556): (72, 73, 125, 215), (1200, 2608): (72, 72, 128, 224), (1200, 2640): (72, 74, 126, 221),
    (1200, 2652): (73, 73, 126, 221), (1200, 2664): (73, 73, 126, 222), (1200, 2670): (72, 73, 128, 224),
    (1206, 2622): (73, 73, 128, 221), (1208, 2624): (74, 74, 129, 226), (1212, 2616): (73, 73, 128, 224),
    (1216, 2640): (69, 72, 120, 209), (1216, 2688): (74, 74, 130, 227), (1220, 2656): (74, 74, 130, 227),
    (1220, 2700): (74, 74, 130, 227), (1220, 2712): (74, 74, 129, 226), (1224, 2688): (73, 73, 127, 224),
    (1224, 2700): (74, 76, 130, 227), (1224, 2776): (73, 76, 131, 228), (1228, 2700): (76, 76, 131, 228),
    (1236, 2676): (74, 76, 130, 227), (1236, 2750): (74, 76, 132, 232), (1240, 2772): (76, 76, 133, 231),
    (1242, 2208): (75, 75, 133, 231), (1242, 2688): (75, 76, 133, 231), (1256, 2760): (76, 77, 133, 231),
    (1256, 2808): (76, 76, 133, 232), (1260, 2720): (77, 77, 133, 232), (1260, 2736): (77, 77, 135, 232),
    (1260, 2750): (77, 77, 135, 235), (1260, 2800): (77, 77, 135, 235), (1260, 2844): (76, 76, 131, 228),
    (1264, 2728): (77, 77, 135, 235), (1264, 2736): (77, 77, 135, 235), (1264, 2780): (76, 77, 135, 234),
    (1264, 2800): (77, 77, 135, 235), (1268, 2756): (77, 77, 135, 237), (1272, 2772): (78, 78, 136, 237),
    (1272, 2800): (78, 78, 136, 237), (1272, 2860): (78, 78, 136, 237), (1276, 2848): (78, 78, 136, 237),
    (1280, 2772): (78, 78, 137, 239), (1280, 2774): (77, 78, 137, 236), (1280, 2781): (76, 77, 134, 233),
    (1280, 2788): (78, 78, 136, 237), (1280, 2800): (78, 78, 136, 237), (1280, 2832): (78, 78, 136, 237),
    (1284, 2778): (78, 79, 137, 236), (1290, 2796): (78, 79, 138, 239), (1308, 2880): (78, 78, 136, 237),
    (1312, 2848): (79, 79, 140, 245), (1316, 2832): (78, 79, 140, 245), (1320, 2120): (79, 79, 138, 240),
    (1320, 2232): (79, 79, 138, 240), (1320, 2760): (78, 79, 139, 244), (1320, 2848): (81, 81, 141, 245),
    (1320, 2856): (79, 79, 140, 245), (1320, 2868): (79, 79, 138, 241), (1344, 2772): (82, 82, 144, 250),
    (1440, 3088): (88, 88, 154, 267), (1440, 3120): (88, 88, 154, 267), (1440, 3136): (88, 88, 154, 268),
    (1440, 3168): (88, 88, 154, 268), (1440, 3200): (88, 88, 154, 269),
}


def _runs(on):
    out = []
    x, n = 0, len(on)
    while x < n:
        if on[x]:
            x0 = x
            while x < n and on[x]:
                x += 1
            out.append((x0, x))
        else:
            x += 1
    return out


def _kth(values, k):
    c = np.cumsum(np.bincount(values.ravel(), minlength=256))
    return int(np.searchsorted(c, k + 1))


def _pct(values, p):
    return _kth(values, values.size * p // 100)


def _lowmed_int(xs):
    s = sorted(xs)
    return s[(len(s) - 1) // 2]


def _one_hole(m):
    """m: bool 块掩码(外接框大小)。正好一个洞时返回 (洞上沿, 洞高), 不然 None"""
    import cv2
    H, W = m.shape
    n, lab, st, _ = cv2.connectedComponentsWithStats((~m).astype(np.uint8), connectivity=4)
    holes = []
    for i in range(1, n):
        x, y, w, h = (int(t) for t in st[i][:4])
        if x == 0 or y == 0 or x + w == W or y + h == H:
            continue
        holes.append((y, h))
    return holes[0] if len(holes) == 1 else None


def _lowmed_u8(v):
    """uint8 数组的下中位数"""
    return _kth(v, (v.size + 1) // 2 - 1)


def _core(g, lab, c, k3):
    """块 c = (x, y, w, h, 标号) 的笔画芯像素: 外接框里的块掩码 3x3 腐蚀 2 次, 剩不到 4 个只腐蚀 1 次, 再不到 2 个用整块"""
    import cv2
    x, y, w, h, k = c
    mk = (lab[y:y + h, x:x + w] == k).astype(np.uint8)
    e = cv2.erode(mk, k3, iterations=2)
    if int(e.sum()) < 4:
        e = cv2.erode(mk, k3)
    if int(e.sum()) < 2:
        e = mk
    return g[y:y + h, x:x + w][e > 0]


def check_bgr(img, table=None):
    """img: 原图解码成的 BGR(uint8)。返回 dict, v / reason 一定有"""
    import cv2
    table = TABLE if table is None else table
    H, W = img.shape[:2]
    r = {"v": 0, "W": W, "H": H}
    if W < 300 or H * 10 < 16 * W:
        r["reason"] = "不是整屏竖截图"
        return r
    yz = H * 60 // 100
    xa, xz = W * 4 // 100, W * 96 // 100
    sub = img[:yz]
    mn = sub.min(axis=2)
    mx = sub.max(axis=2)
    ink = mn[:, xa:xz] < INK
    # 2. 行带
    raw = _runs(ink.sum(axis=1) >= 2)
    gapmax = max(2, W // 250)
    bands = []
    for a, b in raw:
        if bands and a - bands[-1][1] <= gapmax:
            bands[-1] = (bands[-1][0], b)
        else:
            bands.append((a, b))
    B = []
    for a, b in bands:
        cols = np.nonzero(ink[a:b].any(axis=0))[0]
        B.append((a, b, int(cols[0]) + xa, int(cols[-1]) + xa + 1))

    def centered(t):
        return t[2] * 100 > 12 * W and abs(t[2] + t[3] - W) * 100 <= 6 * W

    # 3. 找金额
    amt = -1
    for i, t in enumerate(B):
        a, b, x0, x1 = t
        h = b - a
        if not centered(t) or not (30 * W <= h * 1000 <= 95 * W) or (x1 - x0) * 2 < 3 * h:
            continue
        m = mn[a:b, x0:x1] < DARK
        dark = int(m.sum())
        neu = int((m & ((mx[a:b, x0:x1].astype(np.int16) - mn[a:b, x0:x1]) < NEUTRAL)).sum())
        if dark == 0 or neu * 5 < dark * 4:
            continue
        if i < 2 or i + 2 >= len(B):
            continue
        lg, nm, st, row = B[i - 2], B[i - 1], B[i + 1], B[i + 2]
        if not (centered(nm) and centered(st)) or (st[3] - st[2]) * 2 > W or row[2] * 100 > 12 * W:
            continue
        if abs(lg[2] + lg[3] - W) * 100 > 4 * W:
            continue
        if h < st[1] - st[0]:
            continue
        amt = i
        break
    if amt < 0:
        r["reason"] = "没找到 logo / 名字 / 金额 / 交易成功 / 第一行 这样的一摞(不是账单详情这种页面)"
        return r
    lg, nm, am, st = B[amt - 2], B[amt - 1], B[amt], B[amt + 1]
    r["found"] = 1

    # 4. 名字 / 交易成功 是 #333 深灰字
    def dark_text(t):
        a, b, x0, x1 = t
        s_mn = mn[a:b, x0:x1]
        return int(((s_mn < TEXT_DARK) & ((mx[a:b, x0:x1].astype(np.int16) - s_mn) < NEUTRAL)).sum())

    nh, sh = nm[1] - nm[0], st[1] - st[0]
    st_ink = _pct(np.ascontiguousarray(mn[st[0]:st[1], st[2]:st[3]]), 2)
    if dark_text(nm) * 16 < nh * nh or dark_text(st) * 16 < sh * sh or st_ink > STATUS_INK_MAX:
        r["reason"] = "名字或交易成功不是 #333 深灰字(不像支付宝账单详情), 不判"
        return r
    L = max(lg[1] - lg[0], lg[3] - lg[2])
    D = st[1] - nm[1]
    r["L"], r["D"] = L, D

    # 5. 金额裁块
    a, b, x0, x1 = am
    pad = max(3, (b - a) // 4)
    ya, yb = max(0, a - pad), min(H, b + pad)
    xa2, xb2 = max(0, x0 - pad), min(W, x1 + pad)
    g = cv2.cvtColor(np.ascontiguousarray(img[ya:yb, xa2:xb2]), cv2.COLOR_BGR2GRAY)
    border = np.concatenate([g[0], g[-1], g[:, 0], g[:, -1]])
    bg = _kth(border, (border.size - 1) // 2)
    C = bg - _pct(g, 2)
    if C < MIN_CONTRAST:
        r["reason"] = "金额和底色差太小, 不判"
        return r
    v = np.clip(bg - g.astype(np.int32), 0, C)
    n, lab, stt, _ = cv2.connectedComponentsWithStats((v * 2 >= C).astype(np.uint8), connectivity=8)
    cs = []
    for i in range(1, n):
        x, y, w, h, ar = (int(t) for t in stt[i])
        if ar >= 2:
            cs.append((x, y, w, h, i))
    if not cs:
        r["reason"] = "金额行里没有字块"
        return r
    hmax = max(c[3] for c in cs)
    digits = [c for c in cs if c[3] * 4 >= 3 * hmax and c[2] * 2 < 3 * c[3]]
    if len(digits) < 2:
        r["reason"] = "数字不够两个"
        return r

    # 6. 负号颜色(不看尺寸表)
    k3 = np.ones((3, 3), np.uint8)
    dig_core = _lowmed_u8(np.concatenate([_core(g, lab, c, k3) for c in digits]))
    r["dig_core"] = dig_core
    dset = {c[4] for c in digits}
    left = min(cs, key=lambda c: c[0])
    if left[4] not in dset and left[2] > 2 * left[3] and left[3] * 10 < 3 * hmax:
        r["mi_h"] = left[3]
        if left[3] >= MINUS_MIN_H:
            r["mi_core"] = _lowmed_u8(_core(g, lab, left, k3))
    if "mi_core" in r and W >= MINUS_MIN_W and CORE_LO <= dig_core <= CORE_HI and r["mi_core"] + MINUS_DARKER <= dig_core:
        r["v"] = 2
        r["reason"] = (f"可疑: 负号比数字深, 负号笔画灰度 {r['mi_core']}, 数字 {dig_core}"
                       f"(支付宝负号和数字是同一个颜色 #333, 深 >= {MINUS_DARKER} 判可疑)")
        return r

    # 7. 尺寸表 + logo
    ent = table.get((W, H))
    if ent is None:
        r["reason"] = f"{W}x{H} 不在真图尺寸表里, 字号不判"
        return r
    Zlo, Zhi, Lm, Dm = ent
    r["Zlo"], r["Zhi"], r["Lm"], r["Dm"] = Zlo, Zhi, Lm, Dm
    if L * 100 < (100 - LOGO_TOL_PCT) * Lm or L * 100 > (100 + LOGO_TOL_PCT) * Lm:
        r["reason"] = f"logo {L} 像素不是这个尺寸的标准大小 {Lm}(改了显示大小, 或 logo 不是圆形银行 logo), 字号不判"
        return r

    # 8. 0
    zs = []
    for x, y, w, h, k in digits:
        if not (50 * h <= w * 100 <= 80 * h):
            continue
        hole = _one_hole(lab[y:y + h, x:x + w] == k)
        if hole is None:
            continue
        hy, hh = hole
        if hh * 2 >= h and abs(2 * hy + hh - h) * 100 <= 16 * h:
            zs.append(h)
    r["n0"] = len(zs)
    if not zs:
        r["reason"] = "金额里没有 0, 字号不判"
        return r
    h0 = _lowmed_int(zs)
    r["h0"] = h0

    # 9. 判
    small = h0 + SMALL_PX <= Zlo and h0 * 100 <= SMALL_PCT * Zlo
    rel = h0 * Dm * 100 <= REL_PCT * Zlo * D
    big = h0 >= Zhi + BIG_PX and h0 * 100 >= BIG_PCT * Zhi
    stack_ok = abs(D - Dm) * 100 <= STACK_TOL_PCT * Dm and h0 * Dm * 100 >= BIG_REL_PCT * Zhi * D
    zt = str(Zlo) if Zlo == Zhi else f"{Zlo}~{Zhi}"
    if small and rel:
        r["v"] = 2
        r["reason"] = (f"可疑: 金额字号偏小, 金额里 0 高 {h0} 像素, 这个尺寸({W}x{H})的真图是 {zt} 像素"
                       f"(logo {L} 是标准大小, 名字底到交易成功底 {D} 像素, 真图常见 {Dm})")
    elif big and stack_ok:
        r["v"] = 2
        r["reason"] = (f"可疑: 金额字号偏大, 金额里 0 高 {h0} 像素, 这个尺寸({W}x{H})的真图是 {zt} 像素"
                       f"(logo {L} 是标准大小, 名字底到交易成功底 {D} 像素, 真图常见 {Dm})")
    else:
        r["v"] = 1
        r["reason"] = f"正常: 金额里 0 高 {h0} 像素, 这个尺寸({W}x{H})的真图是 {zt} 像素"
    return r


def read_bgr(path):
    import cv2
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


_TABLE = None


def _init(table):
    global _TABLE
    _TABLE = table


def _one(p):
    try:
        img = read_bgr(p)
    except Exception as e:  # noqa: BLE001
        return p, "出错: " + str(e), None
    if img is None:
        return p, "unreadable", None
    return p, "", check_bgr(img, _TABLE)


def _csv(s):
    s = str(s)
    return '"' + s.replace('"', '""') + '"' if ("," in s or '"' in s) else s


def main():
    import argparse
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", help="图 / 目录(递归) / @清单")
    ap.add_argument("--out", help="批量结果 csv(列和 demo/amountsizetest 的 --out 一样)")
    ap.add_argument("--table", help="只为了和 C# 逐张比: W,H,Zlo,Zhi,L,D 一行一个尺寸(有表头), 代替 TABLE")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    table = None
    if a.table:
        table = {}
        with open(a.table, encoding="utf-8-sig") as f:
            for line in f.read().splitlines()[1:]:
                p = line.strip().split(",")
                if len(p) >= 6:
                    table[(int(p[0]), int(p[1]))] = (int(p[2]), int(p[3]), int(p[4]), int(p[5]))
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    files, many = [], False
    for p in a.inputs:
        if p.startswith("@"):
            many = True
            with open(p[1:], encoding="utf-8-sig") as f:
                files += [t.strip() for t in f if t.strip()]
        elif os.path.isdir(p):
            many = True
            for root, _, names in os.walk(p):
                files += [os.path.join(root, n) for n in names if n.lower().endswith(exts)]
        else:
            files.append(p)
    files.sort()
    if a.workers > 1:
        from multiprocessing import Pool
        with Pool(a.workers, initializer=_init, initargs=(table,)) as pool:
            res = pool.map(_one, files, chunksize=16)
    else:
        _init(table)
        res = [_one(p) for p in files]
    for p, err, r in res:
        if not many or (r is not None and r["v"] == 2):
            print(err or (r["W"], r["H"], r["v"], r["reason"]), os.path.basename(p))
    ok = [r for _, err, r in res if not err]
    print(f"图 {len(res)} 张: 可疑 {sum(r['v'] == 2 for r in ok)}, 正常 {sum(r['v'] == 1 for r in ok)}, "
          f"判不了 {sum(r['v'] == 0 for r in ok)}, 读不了 / 出错 {len(res) - len(ok)}")
    if a.out:
        with open(a.out, "w", encoding="utf-8-sig", newline="") as f:
            f.write("path,err,W,H,v,reason,found,Zlo,Zhi,Lm,Dm,L,D,n0,h0,dig_core,mi_h,mi_core\n")
            for p, err, r in res:
                r = r or {}
                f.write(",".join([_csv(p), _csv(err), str(r.get("W", 0)), str(r.get("H", 0)), str(r.get("v", 0)),
                                  _csv(r.get("reason", ""))] +
                                 [str(r.get(k, "")) for k in ("found", "Zlo", "Zhi", "Lm", "Dm", "L", "D", "n0", "h0",
                                                              "dig_core", "mi_h", "mi_core")]) + "\n")
        print("csv ->", a.out)


if __name__ == "__main__":
    main()
