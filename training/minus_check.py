r"""负号宽度检查 —— MinusCheck.cs 的 Python 参考实现 + 服务器批量量(2026-11-23, 经理: 这个负号的问题 我记得之前处理过)。

判据(9 月定的, 没变)
--------------------
白底 账单详情 页的金额 -800.00: 负号宽 / 数字中位宽。支付宝金额数字是它自己的字体, 苹果安卓一样,
负号是恒定字形, 真图 0.65~0.74(中位 0.7045)。>= 0.78 或 < 0.625 判可疑。数字高 < 60 像素不判(太小量不准)。

v2 改了什么(只改"金额在哪一行、这页判不判", 量法和门槛没动)
------------------------------------------------------------
11-23 经理发的假图(1179x2556, 转到银行卡, 云南省农村信用社的红色图标): 负号是长横, 宽比 1.000, 但旧版返回 0:
  1. 旧版把"中位高最高的一行深色块"当金额行。红色银行图标比数字还高, 被当成了金额行 -> 位置 0.189 不在范围 -> 不判。
     v2: 那一行的深色像素里过半是彩色的(max - min >= 60), 就不是金额(金额是 #333 灰黑), 跳过看下一行。
     灰度图入参没有颜色, 这一步跳不了, 和旧版一样。
  2. 金额行竖直位置(中心 / 图高)的范围是 9 月拿当时的图定的 [0.235, 0.280](挡掉银行 app、微信页面)。
     这张假图金额在 0.285, 现在的 账单详情 版式(白卡片)金额常在范围外, 本机 11 月安卓真图 900 张就有 208 张因为这个不判。
     但不能直接放宽: 0.28~0.30 有微信账单、QQ 红包、银行提醒这类别家页面, 系统字体的负号本来就长(本机 4 张, 宽比 0.85~1.09)。
     v2: 范围不变; 范围外的, 页面要是 账单详情 那一摞才判 ——
       名字(居中) / 金额(居中) / 交易成功(居中, 深灰字, 宽 <= 0.5W) / 下面第一行(左对齐),
       和 AmountYCheck 找的是同一摞(第 1~3 步一样; 名字、交易成功要是深灰字也一样; 不看名字高矮和间距)。
       别家页面金额下面直接是 当前状态 / 交易卡号 一类左对齐的行, 或者上面不是居中的名字, 对不上。
       对上了就在那一摞的金额那一行里找金额(同样跳过彩色行), 然后照常量负号。

做法(和 C# 一步一步对应, 改一边要同步改另一边)
----------------------------------------------
1. 蓝底页(上 1/3 的 B > R + 25 且 B > G + 15)不判; 左上角近正方形图标(商家账单页)不判。
2. 找金额行: 0.08H~0.55H 里 灰度 <= 139 的 8 连通块(面积 >= 20, 高 0.02H~0.22H, 宽 <= 0.5W), 按竖直重叠聚成行,
   取 块数 >= 2、横跨 >= 0.1W 的行里 中位高(排序后第 n/2 个)最高的一行; v2 跳过彩色行。
3. 位置闸: 金额行中心 / 图高 在 [0.235, 0.280] 里 -> 判。
   v2: 不在(或者第 2 步没找到)-> 找 账单详情 那一摞, 找到了就只在那一摞金额那条行带里(行的上下中点落在里面)重找第 2 步,
   找到就判; 都不行 -> 不判。
4. 金额行外扩后 Otsu 二值化, 取块; 数字(高 > 0.75 中位高、宽 < 1.5 高)、负号(宽 >= 1.5 高、高 <= 0.45 中位高);
   去掉贴边的块、去掉 ¥; 数字高度齐、宽度差不多、宽高比 0.45~0.75; 负号宽比 = 最左那个横条宽 / 数字中位宽。

返回 v: 0 判不了 / 1 正常 / 2 可疑(和别的检查一样)。

用法
----
    python -I training/minus_check.py 图 [图 ...]
    python -u training/minus_check.py D:/download2/OtherImages --scan --since 20261101 --workers 16 --max-minutes 50 ^
        --out E:/_move_logs/minus_1123/white.csv --crops E:/_move_logs/minus_1123/crops_white
批量时每张图旧版(v1, 9 月交付的 0496105)和新版(v2)都跑, 并且不管位置闸都把负号宽比量出来(raw), 用来定范围。
"""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")      # 必须在 import numpy 之前

import argparse  # noqa: E402
import csv  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from decimal import Decimal, ROUND_HALF_UP  # noqa: E402

import numpy as np  # noqa: E402

THRESHOLD = 0.78            # 负号宽比 >= 0.78 可疑
THRESHOLD_LOW = 0.625       # 负号宽比 < 0.625 可疑
MIN_DIGIT_HEIGHT = 60       # 数字中位高 < 60 不判
GRAY_DARK = 140             # 找金额行: 灰度 < 140
MAX_COMPONENTS = 20000
AMOUNT_Y_LOW, AMOUNT_Y_HIGH = 0.235, 0.280   # 9 月定的金额行位置范围(v1 v2 一样)
COLOR_SPREAD = 60           # v2: max(B,G,R) - min(B,G,R) >= 60 算彩色
                            #   (金额 #333 和它的抗锯齿边 < 20; 红 / 蓝 / 绿银行图标 150 以上)
# v2 账单详情 那一摞, 和 AmountYCheck 一样的数
ST_INK = 200                # min(B, G, R) < 200 算墨
ST_DARK = 160               # 金额要深色: min < 160
ST_NEUTRAL = 40             # 中性: max - min < 40
ST_TEXT_DARK = 110          # 名字 / 交易成功 的深灰字: min < 110 且中性

IPHONE_SIZES = {
    (640, 1136), (750, 1334), (1242, 2208), (828, 1792), (1125, 2436), (1242, 2688), (1170, 2532),
    (1284, 2778), (1179, 2556), (1290, 2796), (1206, 2622), (1320, 2868), (1260, 2736),
}
UPLOAD_DAY = re.compile(r"_([0-9]{8})[0-9]{6}\.")


def fmt(x, nd):
    """C# 的 ToString("F<nd>"): 按二进制精确值四舍五入, 一半时远离 0(Python 的 format 是一半时取偶)"""
    q = Decimal(1).scaleb(-nd)
    return str(Decimal(float(x)).quantize(q, rounding=ROUND_HALF_UP))


def _median(xs):
    v = sorted(xs)
    n = len(v)
    if n == 0:
        return 0.0
    return float(v[n // 2]) if n % 2 == 1 else (v[n // 2 - 1] + v[n // 2]) / 2.0


def _std(xs):
    v = [float(x) for x in xs]
    if not v:
        return 0.0
    m = sum(v) / len(v)
    s = 0.0
    for k in v:
        s += (k - m) * (k - m)
    return math.sqrt(s / len(v))


def _label(bw, min_area):
    import cv2
    n, _, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8, ltype=cv2.CV_32S)
    return [(int(st[i, 0]), int(st[i, 1]), int(st[i, 2]), int(st[i, 3]), int(st[i, 4]))
            for i in range(1, n) if st[i, 4] >= min_area]


def is_blue_page(bgr):
    h3 = max(1, bgr.shape[0] // 3)
    top = bgr[:h3]
    b, g, r = (float(top[:, :, i].mean()) for i in range(3))
    return b > r + 25 and b > g + 15


def is_merchant_page(gray):
    import cv2
    H, W = gray.shape[:2]
    cw, ch = int(W * 0.13), int(H * 0.12)
    if cw < 16 or ch < 16:
        return False
    _, dark = cv2.threshold(gray[0:ch, 0:cw], 169, 255, cv2.THRESH_BINARY_INV)
    n, _, st, _ = cv2.connectedComponentsWithStats(dark, connectivity=8, ltype=cv2.CV_32S)
    best_y, bw, bh = -1, 0, 0
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        if a < 100 or h < 25 or h > 80 or w < 15 or w > 80:
            continue
        if y > best_y:
            best_y, bw, bh = y, w, h
    if best_y < 0 or bw == 0:
        return False
    ar = bh / float(bw)
    return 0.97 <= ar <= 1.03


def _row_colored(bgr, gray, x0, y0, x1, y1):
    """v2: 这一行外接框里 深色(灰度 <= 139)像素中彩色(max - min >= COLOR_SPREAD)的过半 -> True"""
    g = gray[y0:y1, x0:x1]
    c = bgr[y0:y1, x0:x1, :3]
    dark = g <= GRAY_DARK - 1
    n_dark = int(dark.sum())
    spread = c.max(axis=2).astype(np.int16) - c.min(axis=2)
    n_col = int((dark & (spread >= COLOR_SPREAD)).sum())
    return n_col * 2 > n_dark, n_dark, n_col


def amount_rows(gray):
    """第 2 步的前半: 深色块聚成行。返回行的列表(每行是块的列表)或 None(找不到 / 块太多)"""
    import cv2
    H, W = gray.shape[:2]
    y0b, y1b = int(H * 0.08), int(H * 0.55)
    if y1b - y0b < 8:
        return None
    _, dark = cv2.threshold(gray[y0b:y1b], GRAY_DARK - 1, 255, cv2.THRESH_BINARY_INV)
    comps = [(x, y + y0b, w, h, a) for (x, y, w, h, a) in _label(dark, 20)
             if not (h < 0.02 * H or h > 0.22 * H or w > 0.5 * W)]
    if not comps or len(comps) > MAX_COMPONENTS:
        return None
    rows, bounds = [], []
    for c in sorted(comps, key=lambda k: (k[1], k[0])):
        x, y, w, h, _a = c
        for i in range(len(rows)):
            ry0, ry1 = bounds[i]
            if min(y + h, ry1) - max(y, ry0) >= 0.5 * min(h, ry1 - ry0):
                rows[i].append(c)
                bounds[i] = (min(ry0, y), max(ry1, y + h))
                break
        else:
            rows.append([c])
            bounds.append((y, y + h))
    return rows


def pick_row(rows, gray, bgr=None, band=None):
    """第 2 步的后半: 中位高最高的一行。bgr 不为 None 时跳过彩色行(v2); band = (上, 下) 时只看
    上下中点落在 [上, 下) 里的行(v2 账单详情 那一摞)。返回 (x0, y0, x1, y1, 跳过的彩色行数) 或 None"""
    W = gray.shape[1]
    best, best_med, skipped = None, -1.0, 0
    for r in rows:
        if len(r) < 2:
            continue
        rx0, rx1 = min(k[0] for k in r), max(k[0] + k[2] for k in r)
        if rx1 - rx0 < 0.1 * W:
            continue
        ry0, ry1 = min(k[1] for k in r), max(k[1] + k[3] for k in r)
        if band is not None and not (2 * band[0] <= ry0 + ry1 < 2 * band[1]):
            continue
        med = sorted(k[3] for k in r)[len(r) // 2]
        if med > best_med:
            if bgr is not None and _row_colored(bgr, gray, rx0, ry0, rx1, ry1)[0]:
                skipped += 1
                continue
            best_med, best = med, r
    if best is None:
        return None
    return (min(k[0] for k in best), min(k[1] for k in best),
            max(k[0] + k[2] for k in best), max(k[1] + k[3] for k in best), skipped)


def _runs(on):
    """一维 bool -> [(起, 止)), 连续为真的段"""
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


def find_stack(img):
    """v2: 账单详情 那一摞 名字 / 金额 / 交易成功 / 第一行(AmountYCheck 的第 1~3 步 + 名字、交易成功是深灰字)。
    返回金额那条行带 (上, 下) 或 None。灰度图入参时 min = max = 灰度。"""
    H, W = img.shape[:2]
    if W < 300 or H * 10 < 16 * W:
        return None
    yz = H * 60 // 100
    xa, xz = W * 4 // 100, W * 96 // 100
    if img.ndim == 2:
        mn = mx = img[:yz]
    else:
        sub = img[:yz, :, :3]
        mn, mx = sub.min(axis=2), sub.max(axis=2)
    ink = mn[:, xa:xz] < ST_INK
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

    def dark_text(t):
        a, b, x0, x1 = t
        s_mn = mn[a:b, x0:x1]
        return int(((s_mn < ST_TEXT_DARK) & ((mx[a:b, x0:x1].astype(np.int16) - s_mn) < ST_NEUTRAL)).sum())

    for i, t in enumerate(B):
        a, b, x0, x1 = t
        h = b - a
        if not centered(t) or not (40 * W <= h * 1000 <= 95 * W) or (x1 - x0) * 2 < 3 * h:
            continue
        m = mn[a:b, x0:x1] < ST_DARK
        dark = int(m.sum())
        neu = int((m & ((mx[a:b, x0:x1].astype(np.int16) - mn[a:b, x0:x1]) < ST_NEUTRAL)).sum())
        if dark == 0 or neu * 5 < dark * 4:
            continue
        if i < 1 or i + 2 >= len(B):
            continue
        nm, st, row = B[i - 1], B[i + 1], B[i + 2]
        if not (centered(nm) and centered(st)) or (st[3] - st[2]) * 2 > W or row[2] * 100 > 12 * W:
            continue
        sh, nh = st[1] - st[0], nm[1] - nm[0]
        if h * 10 < 13 * sh:
            continue
        if dark_text(nm) * 16 < nh * nh or dark_text(st) * 16 < sh * sh:
            continue
        return (a, b)
    return None


def measure_row(gray, box):
    """金额行里量负号。返回 dict: 量到了有 bar / mh / ...; 没量到有 fail(和 C# 的理由一样)"""
    import cv2
    H, W = gray.shape[:2]
    bx0, by0, bx1, by1 = box[:4]
    pad = max(2, int((by1 - by0) * 0.15))
    padx = max(pad, int((bx1 - bx0) * 0.30))
    cx0, cy0 = max(0, bx0 - padx), max(0, by0 - pad)
    cx1, cy1 = min(W, bx1 + pad), min(H, by1 + pad)
    cw, ch = cx1 - cx0, cy1 - cy0
    out = {"crop": (cx0, cy0, cx1, cy1)}
    if cw < 8 or ch < 8:
        out["fail"] = "金额行裁出来太小"
        return out
    sub = gray[cy0:cy1, cx0:cx1]
    _, fg = cv2.threshold(sub, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    on = int(cv2.countNonZero(fg))
    if 255 * on > 127 * ch * cw:
        fg = cv2.bitwise_not(fg)
    glyphs = _label(fg, 6)
    if len(glyphs) < 4:
        out["fail"] = "块数不够"
        return out
    hs = sorted(k[3] for k in glyphs)
    med_h = float(hs[len(hs) // 2])
    if med_h < 20:
        out["fail"] = "字太小"
        return out
    digits = [k for k in glyphs if k[3] > 0.75 * med_h and k[2] < 1.5 * k[3]]
    bars = [k for k in glyphs if k[2] >= 1.5 * k[3] and k[3] <= 0.45 * med_h]
    if len(digits) < 4:
        out["fail"] = "数字不够 4 个"
        return out
    if not bars:
        out["fail"] = "没有负号"
        return out
    digits = [k for k in digits if k[0] > 0 and k[0] + k[2] < cw]
    if len(digits) < 4:
        out["fail"] = "去掉贴边的块之后数字不够"
        return out
    digits = sorted(digits, key=lambda k: k[0])
    if len(digits) >= 5:
        rest = digits[1:]
        rest_w = _median([float(k[2]) for k in rest])
        rest_h = _median([float(k[3]) for k in rest])
        rest_fill = _median([k[4] / float(k[2] * k[3]) for k in rest])
        d0 = digits[0]
        f0 = d0[4] / float(d0[2] * d0[3])
        if rest_w > 0 and rest_h > 0 and rest_fill > 0:
            gap0 = (rest[0][0] - (d0[0] + d0[2])) / rest_w
            wide_sparse = d0[2] > 1.25 * rest_w and f0 < 0.85 * rest_fill
            short = d0[3] < 0.95 * rest_h
            wide_gap = gap0 > 0.85 and d0[2] > 0.95 * rest_w
            if wide_sparse or short or wide_gap:
                digits = rest
    if len(digits) < 4:
        out["fail"] = "去掉 ¥ 之后数字不够"
        return out
    dh = [float(k[3]) for k in digits]
    dw = [float(k[2]) for k in digits]
    if _std(dh) / (sum(dh) / len(dh)) > 0.08:
        out["fail"] = "数字高度不齐, 不像一行数字"
        return out
    if _std(dw) / (sum(dw) / len(dw)) > 0.30:
        out["fail"] = "数字宽度差太多"
        return out
    mw, mh = _median(dw), _median(dh)
    ar = mw / mh
    if ar < 0.45 or ar > 0.75:
        out["fail"] = "数字宽高比不对"
        return out
    bar = sorted(bars, key=lambda k: (k[0], k[1], k[2]))[0]
    out.update(bar=bar[2] / mw, mh=mh, mw=mw, ar=ar, ndig=len(digits),
               bar_box=(cx0 + bar[0], cy0 + bar[1], bar[2], bar[3]))
    return out


def check(img, ver=2):
    """img: cv2 解码的 BGR(A) uint8 或灰度。返回 dict: v / reason 一定有; raw_* = 不管位置闸量到的"""
    import cv2
    r = {"v": 0, "reason": ""}
    if img is None or img.size == 0:
        r["reason"] = "图为空"
        return r
    H, W = img.shape[:2]
    r["W"], r["H"] = W, H
    if W < 16 or H < 16:
        r["reason"] = "图太小"
        return r
    cn = 1 if img.ndim == 2 else img.shape[2]
    if cn >= 3 and is_blue_page(img):
        r["reason"] = "蓝底转账页, 金额不带负号"
        r["blue"] = 1
        return r
    gray = img if cn == 1 else cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY if cn == 4 else cv2.COLOR_BGR2GRAY)
    if is_merchant_page(gray):
        r["merchant"] = 1
        r["reason"] = "商家账单页(左上角是关闭图标), 金额字体和详情页不一样, 不判"
        return r
    col = img if (ver >= 2 and cn >= 3) else None
    rows = amount_rows(gray)
    box = pick_row(rows, gray, col) if rows else None
    amt_y = ((box[1] + box[3]) / 2.0) / H if box else -1.0
    in_window = box is not None and AMOUNT_Y_LOW <= amt_y <= AMOUNT_Y_HIGH
    if box is not None:
        r.update(box=box[:4], skipped=box[4], amt_y=amt_y)
    if not in_window and ver >= 2:
        # v2: 范围外 / 没找到, 看是不是 账单详情 那一摞
        stack = find_stack(img)
        r["stack"] = stack
        box2 = pick_row(rows, gray, col, stack) if (rows and stack) else None
        if box2 is not None:
            box = box2
            amt_y = ((box[1] + box[3]) / 2.0) / H
            r.update(box=box[:4], skipped=box[4], amt_y=amt_y, by_stack=1)
            in_window = True
    if box is not None:
        m = measure_row(gray, box)
        r["crop"] = m["crop"]
        if "bar" in m:
            r.update(raw_bar=m["bar"], raw_mh=m["mh"])
        else:
            r["raw_fail"] = m["fail"]
    if not in_window:
        r["gated"] = 1
        if box is None and r.get("stack") is None:
            r["reason"] = "定位不到金额行"
        elif ver < 2:
            r["reason"] = f"金额行位置 {fmt(amt_y, 3)} 不在支付宝账单详情页的范围内, 不判"
        elif r.get("stack") is None:
            r["reason"] = f"金额行位置 {fmt(amt_y, 3)} 不在支付宝账单详情页的范围内, 也不是账单详情那种排版, 不判"
        else:
            r["reason"] = "账单详情那一摞的金额那一行里找不到金额"
        return r
    if "bar" not in m:
        r["reason"] = m["fail"]
        return r
    r.update(bar=m["bar"], mh=m["mh"], mw=m["mw"], ar=m["ar"], ndig=m["ndig"], bar_box=m["bar_box"], measured=1)
    if m["mh"] < MIN_DIGIT_HEIGHT:
        r["reason"] = f"数字高 {fmt(m['mh'], 0)} < {MIN_DIGIT_HEIGHT}, 判不准所以不判"
        return r
    if m["bar"] >= THRESHOLD or m["bar"] < THRESHOLD_LOW:
        r["v"] = 2
        r["reason"] = f"负号宽比 {fmt(m['bar'], 4)} (正常 {THRESHOLD_LOW}~{THRESHOLD})"
    else:
        r["v"] = 1
        r["reason"] = f"负号宽比 {fmt(m['bar'], 4)}"
    return r


def read_bgr(path):
    import cv2
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


# ---------------------------------------------------------------- 批量

COLS = ["path", "err", "W", "H", "iphone", "blue", "merchant",
        "v1", "r1", "box1", "amty1", "raw_bar1", "raw_mh1", "raw_fail1",
        "v2", "r2", "box2", "amty2", "raw_bar2", "raw_mh2", "raw_fail2", "skip2", "stack2", "by_stack2", "bar_box2", "sec"]


def _init_worker():
    import cv2
    cv2.setNumThreads(1)


_CROPS = ""


def _init_crops(crops):
    global _CROPS
    _init_worker()
    _CROPS = crops


def _raw_flag(r):
    b = r.get("raw_bar")
    return b is not None and r.get("raw_mh", 0) >= MIN_DIGIT_HEIGHT and (b >= THRESHOLD or b < THRESHOLD_LOW)


def _bin(r1, r2, hsh):
    """小图放哪一档:
    SUSP2 新版可疑(全留) / SUSP1 旧版可疑新版不可疑(全留) / NEAR 新版正常但宽比贴边 >= 0.75 或 < 0.65(全留) /
    STK 按那一摞判的正常页(1/100) / CHG 别的新旧判定不同(1/20) / RAWOUT 不判但宽比出界(1/4) / OKS 正常抽样(1/500)"""
    if r2["v"] == 2:
        return "SUSP2"
    if r1["v"] == 2:
        return "SUSP1"
    if r2["v"] == 1 and (r2["bar"] >= 0.75 or r2["bar"] < 0.65):
        return "NEAR"
    if r2.get("by_stack") and r2["v"] == 1:
        return "STK" if hsh % 100 == 0 else None
    if r1["v"] != r2["v"]:
        return "CHG" if hsh % 20 == 0 else None
    if _raw_flag(r2) or _raw_flag(r1):
        return "RAWOUT" if hsh % 4 == 0 else None
    if r2["v"] == 1 and hsh % 500 == 0:
        return "OKS"
    return None


def _save_crops(img, path, r1, r2, b):
    import cv2
    H, W = img.shape[:2]
    base = os.path.splitext(os.path.basename(path))[0]
    rr = r2 if "box" in r2 else r1
    tag = f"{rr.get('amt_y', 0):.3f}_{rr.get('raw_bar', 0):.3f}_"
    d = os.path.join(_CROPS, b)
    os.makedirs(d, exist_ok=True)
    # 页面上半截缩到 300 宽, 金额框画红框; 再加金额那一块原尺寸
    top = img[:H // 2].copy()
    for rx, col in ((r1, (255, 0, 0)), (r2, (0, 0, 255))):
        if "box" in rx:
            x0, y0, x1, y1 = rx["box"]
            cv2.rectangle(top, (x0, y0), (x1, y1), col, max(2, W // 300))
    t = cv2.resize(top, (300, max(1, top.shape[0] * 300 // W)), interpolation=cv2.INTER_AREA)
    cv2.imencode(".jpg", t, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tofile(os.path.join(d, tag + base + "_p.jpg"))
    if "crop" in rr:
        x0, y0, x1, y1 = rr["crop"]
        cv2.imencode(".png", img[y0:y1, x0:x1])[1].tofile(os.path.join(d, tag + base + "_a.png"))


def score_one(path):
    t0 = time.time()
    try:
        img = read_bgr(path)
        if img is None:
            return {"path": path, "err": "unreadable"}
        r1 = check(img, 1)
        r2 = check(img, 2)
        H, W = img.shape[:2]
        out = {"path": path, "err": "", "W": W, "H": H, "iphone": int((W, H) in IPHONE_SIZES),
               "blue": r2.get("blue", 0), "merchant": r2.get("merchant", 0)}
        for k, r in (("1", r1), ("2", r2)):
            out["v" + k] = r["v"]
            out["r" + k] = r["reason"]
            out["box" + k] = " ".join(str(x) for x in r["box"]) if "box" in r else ""
            out["amty" + k] = round(r["amt_y"], 5) if "amt_y" in r else ""
            out["raw_bar" + k] = round(r["raw_bar"], 5) if "raw_bar" in r else ""
            out["raw_mh" + k] = r.get("raw_mh", "")
            out["raw_fail" + k] = r.get("raw_fail", "")
        out["skip2"] = r2.get("skipped", "")
        out["stack2"] = " ".join(str(x) for x in r2["stack"]) if r2.get("stack") else ""
        out["by_stack2"] = r2.get("by_stack", 0)
        out["bar_box2"] = " ".join(str(x) for x in r2["bar_box"]) if "bar_box" in r2 else ""
        out["sec"] = round(time.time() - t0, 3)
        if _CROPS:
            import zlib
            b = _bin(r1, r2, zlib.crc32(os.path.basename(path).encode("utf-8")))
            if b:
                _save_crops(img, path, r1, r2, b)
        return out
    except Exception as e:  # noqa: BLE001
        return {"path": path, "err": repr(e)[:200], "sec": round(time.time() - t0, 3)}


def _inputs(args):
    paths = []
    for a in args:
        if a.startswith("@"):
            with open(a[1:], encoding="utf-8") as f:
                paths += [x.strip() for x in f if x.strip()]
        elif os.path.isdir(a):
            for root, _dirs, files in os.walk(a):
                paths += [os.path.join(root, x) for x in files if x.lower().endswith((".jpg", ".jpeg", ".png"))]
        else:
            paths.append(a)
    return paths


def _ybin(y):
    if y == "":
        return "none"
    for t in (0.15, 0.20, 0.235, 0.25, 0.265, 0.28, 0.29, 0.30, 0.32):
        if y < t:
            return f"<{t}"
    return ">=0.32"


def scan(a):
    paths = _inputs(a.inputs)
    n_all = len(paths)
    if a.since:
        paths = [p for p in paths if (UPLOAD_DAY.search(os.path.basename(p)) or [None, ""])[1] >= a.since]
    rng = random.Random(a.seed)
    rng.shuffle(paths)
    if a.sample:
        paths = paths[:a.sample]
    print(f"images found {n_all}, since {a.since or '-'}: {len(paths)} to check", flush=True)
    from multiprocessing import Pool
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    if a.crops:
        os.makedirs(a.crops, exist_ok=True)
    t0 = time.time()
    n = err = 0
    trans = {}
    reasons2 = {}
    by_bin = {}          # (v2 位置档, iphone) -> [量到, 宽比出界]
    judged = {}          # (按位置 / 按那一摞, iphone) -> 新版判了的负号宽比
    stopped = False
    block = max(256, a.workers * 64)
    with Pool(a.workers, initializer=_init_crops, initargs=(a.crops,)) as pool, \
            open(a.out, "w", encoding="utf-8-sig", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        for i in range(0, len(paths), block):
            if a.max_minutes and (time.time() - t0) / 60 >= a.max_minutes:
                stopped = True
                break
            for r in pool.imap_unordered(score_one, paths[i:i + block], chunksize=8):
                w.writerow(r)
                n += 1
                if r.get("err"):
                    err += 1
                    continue
                trans[(r["v1"], r["v2"])] = trans.get((r["v1"], r["v2"]), 0) + 1
                k2 = r["r2"].split(" ")[0] if r["v2"] else re.sub(r"[0-9.]+", "#", r["r2"])
                reasons2[k2] = reasons2.get(k2, 0) + 1
                if r["raw_bar2"] != "" and r["raw_mh2"] != "" and float(r["raw_mh2"]) >= MIN_DIGIT_HEIGHT:
                    kb = (_ybin(r["amty2"]), r["iphone"])
                    s = by_bin.setdefault(kb, [0, 0])
                    s[0] += 1
                    b = float(r["raw_bar2"])
                    s[1] += int(b >= THRESHOLD or b < THRESHOLD_LOW)
                if r["v2"] in (1, 2):
                    judged.setdefault(("stack " if r["by_stack2"] else "window", r["iphone"]), []).append(
                        float(r["raw_bar2"]))
            fo.flush()
            el = time.time() - t0
            v2s = sum(c for (x, y), c in trans.items() if y == 2)
            print(f"{n} / {len(paths)}  {n / max(el, 1e-9):.2f} pages/s  v2 suspicious {v2s}  err {err}", flush=True)
    print()
    print(f"pages {n}  errors {err}" + ("  STOPPED BY --max-minutes" if stopped else ""))
    print("old -> new verdict (0 cannot / 1 ok / 2 suspicious):")
    for (x, y), c in sorted(trans.items()):
        print(f"  {x} -> {y}: {c}")
    print("new reasons:")
    for k, c in sorted(reasons2.items(), key=lambda t: -t[1])[:14]:
        print(f"  {c:7d}  {k}")
    print("raw minus ratio by amount position (digits >= 60 px, position window ignored): measured / out of range")
    for kb in sorted(by_bin):
        s = by_bin[kb]
        print(f"  {kb[0]:>7s} {'iphone' if kb[1] else 'other ':6s}  {s[0]:7d} / {s[1]:5d}")
    print("new version judged: gate, kind, pages, suspicious, minus ratio min / p0.1 / p1 / p50 / p99 / p99.9 / max")
    for kj in sorted(judged):
        v = np.array(judged[kj])
        q = np.percentile(v, [0.1, 1, 50, 99, 99.9])
        sus = int(((v >= THRESHOLD) | (v < THRESHOLD_LOW)).sum())
        print(f"  {kj[0]} {'iphone' if kj[1] else 'other '}  {len(v):7d}  {sus:5d}   {v.min():.4f} / "
              + " / ".join(f"{x:.4f}" for x in q) + f" / {v.max():.4f}")
    print(f"MINUS_SCAN_DONE pages={n} minutes={(time.time() - t0) / 60:.1f}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--since", default="")
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1123)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-minutes", type=float, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--crops", default="")
    a = ap.parse_args()
    if a.scan:
        if not a.out:
            ap.error("--scan 要 --out")
        scan(a)
        return
    for p in a.inputs:
        img = read_bgr(p)
        if img is None:
            print("UNREADABLE", p)
            continue
        r1, r2 = check(img, 1), check(img, 2)
        print(f"{r2.get('W')}x{r2.get('H')}  旧版 v{r1['v']} {r1['reason']}  |  新版 v{r2['v']} {r2['reason']}"
              f"  (位置 {fmt(r2['amt_y'], 4) if 'amt_y' in r2 else '-'}, 不管位置的宽比 "
              f"{fmt(r2['raw_bar'], 4) if 'raw_bar' in r2 else '-'})  {p}")


if __name__ == "__main__":
    main()
