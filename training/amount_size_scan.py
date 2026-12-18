r"""白图 账单详情 金额字号普查(2026-12-18, 经理 1221 / 1222: 假图的金额字小一些、字号会变; 玄武: 金额模糊)。

起因
----
12-18 群里 Mika 给的 3 张假图(1272x2800 OPPO 一类, JPEG 质量 80, 都是 账单详情 转到银行卡):
CH2133792887769579520 / CH2133799028343881728 / CH2133776818946355200(= 1221 fake.jpg)。
名字、交易成功、下面每一行都是真图原样, 只有金额是重打的: 字体就是支付宝自己的数字字体, 但字号小了, 每张还不一样:
金额里 0 的高 72 / 74 / 69 像素, 同尺寸真图 78(服务器 11 月 1272x2800 账单详情 800 多张)。已有的 22 个检查都判不出来。

为什么能按分辨率比
------------------
安卓上支付宝金额的字号是按 dp 定的: 同一个分辨率、同一个显示大小, 金额高是定值, 换系统字号(名字、交易成功变大变小)金额不变
(服务器 1080x2400: 名字高 29~45 像素, 金额都是 66)。改了"显示大小"的手机整页一起缩放, 名字底到交易成功底的距离 D 也跟着变。
苹果没有显示大小一说, 但"更大字体"会让金额和名字一起变大(1284x2778 金额 92~94, 平常 78), 名字也比平常高。
不同数字高度不一样: 0 上下都是圆的, 比 1 / 4 / 7 高 2 像素左右(1272x2800: 0 是 78, 没有 0 的金额量出来 76),
所以只量金额里的 0(几乎每个金额都有 .00)。

本文件只是普查工具(量数, 不判): 在服务器整个白图池上量每张 账单详情 的 0 高、D、名字高、交易成功高宽、logo、小数点、负号、
边宽(糊不糊)、JPEG 质量, 最后按分辨率汇总, 把"0 比同分辨率常见值矮 2 像素以上"的页面原图拷出来给人看, 再定判法。

做法(定位和 WhiteDotCheck 一样)
------------------------------
1. 整屏竖截图: W >= 300, H >= 1.6W。
2. 行带: 墨 = min(B, G, R) < 200, 只看 0.04W~0.96W、上面 0.6H, 每行 >= 2 个墨点算有字, 缝 <= max(2, W/250) 的合并。
3. 找金额(同 WhiteDotCheck 第 3 步): logo / 名字 / 金额 / 交易成功 / 第一行。
4. 名字、交易成功 是 #333 深灰字(同 WhiteDotCheck 第 4 步)。
5. 金额裁块 g, 底色 bg, 墨 2% 分位, 对比 C = bg - ink(< 60 不量)。v = clamp(bg - g, 0, C)。
6. v * 2 >= C 的 8 连通块; 数字 = 高 * 4 >= 3 * 最高块 且 宽 * 2 < 3 * 高。digit_h = 数字块高的下中位数(同 WhiteDotCheck)。
7. 0: 数字块里正好一个洞(块外接框里不和框边连通的背景, 4 连通), 洞高 >= 块高一半, 洞中心离块中心 <= 块高 8%,
   块宽在块高的 0.5~0.8 倍(8 两个洞, 6 / 9 洞偏上偏下, 4 洞小)。h0 = 0 的高的下中位数。
8. 边宽: (底色 - 2% 最暗) / 字边附近梯度的 99.5% 分位; 金额、交易成功、名字各量一个, 比值 ewr = 金额 / 交易成功。
9. (12-18 1223 加) 笔画芯灰度: 数字块 / 负号块腐蚀 2 次后的下中位数 dig_core / mi_core
   (1223 假图 1264x2780: 数字 0 高 82(真图 77), 负号芯 27 比数字 51 深; 本机 2.3 万张 #333 金额真图负号最多深 7)。
10. 文件字节: 尾巴里有 "hasContentEdit":true(一加 / OPPO / realme 相册编辑后存的图, 1223 假图就有) -> edit = 1;
    EXIF UserComment 里的 Oplus_xxx -> ucomm。
汇总多三档: 0 比 Z 高 2 像素以上(HIGHD / HIGH)、负号比数字深 8 以上(MINUS)、有相册编辑记录(EDIT), 原图拷出来看。
--skip-csv 上一次普查的 csv: 跳过看过的文件名, 第二次普查只看新的图。

用法(服务器)
------------
    python -u training/amount_size_scan.py F:\download2\OtherImages --scan --seed 1221 --workers 16 --max-minutes 170 ^
        --out E:\_move_logs\amts_1221\amts.csv --crops E:\_move_logs\amts_1221\crops --originals E:\_move_logs\amts_1221\orig
    python -I training/amount_size_scan.py 图 [图 ...]        (本机看几张)
"""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")      # 必须在 import numpy 之前

import argparse  # noqa: E402
import csv  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402

import numpy as np  # noqa: E402

INK = 200
DARK = 160
NEUTRAL = 40
TEXT_DARK = 110
STATUS_INK_MAX = 80
MIN_CONTRAST = 60
GAP_DIST = 40

UPLOAD_DAY = re.compile(r"_([0-9]{8})[0-9]{6}\.")
IPHONE_SIZES = {
    (640, 1136), (750, 1334), (1242, 2208), (828, 1792), (1125, 2436), (1242, 2688), (1170, 2532),
    (1284, 2778), (1179, 2556), (1290, 2796), (1206, 2622), (1320, 2868), (1260, 2736),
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


def _lowmed_u8(v):
    c = np.cumsum(np.bincount(v.ravel(), minlength=256))
    return int(np.searchsorted(c, (v.size + 1) // 2))


def jpeg_quality(path):
    """从文件头的亮度量化表估 JPEG 质量(IJG 标度); 不是 JPEG 或读不到返回空"""
    try:
        with open(path, "rb") as f:
            b = f.read(262144)
    except OSError:
        return ""
    if b[:2] != b"\xff\xd8":
        return ""
    std = [16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29,
           51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92, 49, 64, 78, 87, 103, 121, 120,
           101, 72, 92, 95, 98, 112, 100, 103, 99]
    zz = [0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21,
          28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54,
          47, 55, 62, 63]
    i = 2
    while i + 4 <= len(b):
        if b[i] != 0xFF:
            return ""
        mk = b[i + 1]
        if mk in (0xD8, 0x01) or 0xD0 <= mk <= 0xD7:
            i += 2
            continue
        ln = b[i + 2] * 256 + b[i + 3]
        if mk == 0xDB:
            p, end = i + 4, i + 2 + ln
            while p < end:
                pq, tid = b[p] >> 4, b[p] & 15
                n = 128 if pq else 64
                if tid == 0:
                    if pq:
                        q = [b[p + 1 + 2 * k] * 256 + b[p + 2 + 2 * k] for k in range(64)]
                    else:
                        q = list(b[p + 1:p + 65])
                    nat = [0] * 64
                    for k in range(64):
                        nat[zz[k]] = q[k]
                    s = sum(nat[k] * 100.0 / std[k] for k in range(64)) / 64.0
                    return round(100 - s / 2 if s <= 100 else 5000 / s, 1)
                p += 1 + n
        if mk == 0xDA:
            return ""
        i += 2 + ln
    return ""


def _edge_width(g, mask, bg):
    """(底色 - 2% 最暗) / 字边附近梯度幅值的 99.5% 分位: 一条边从底色走到字芯要几像素(越大越糊)"""
    import cv2
    if int(mask.sum()) < 30:
        return None
    f = g.astype(np.float32)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    mag = cv2.magnitude(gx, gy)
    near = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    p2 = float(np.percentile(f[mask], 2))
    gm = float(np.percentile(mag[near], 99.5))
    if gm <= 0:
        return None
    return (bg - p2) / gm


def _holes(m):
    """m: bool 块掩码(外接框大小)。返回洞的 [(y, x, h, w)]: 背景 4 连通块里不碰框边的"""
    import cv2
    bgm = (~m).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(bgm, connectivity=4)
    H, W = m.shape
    out = []
    for i in range(1, n):
        x, y, w, h, a = (int(t) for t in st[i])
        if x == 0 or y == 0 or x + w == W or y + h == H:
            continue
        out.append((y, x, h, w, a))
    return out


def measure(img):
    """img: BGR uint8。返回 dict: v = 1 量到 / 0 量不到, why 说原因; 量到的话一堆数"""
    import cv2
    H, W = img.shape[:2]
    r = {"v": 0, "W": W, "H": H}
    if W < 300 or H * 10 < 16 * W:
        r["why"] = "不是整屏竖截图"
        return r
    yz = H * 60 // 100
    xa, xz = W * 4 // 100, W * 96 // 100
    sub = img[:yz]
    mn = sub.min(axis=2)
    mx = sub.max(axis=2)
    ink = mn[:, xa:xz] < INK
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
        r["why"] = "没找到 logo / 名字 / 金额 / 交易成功 / 第一行 这样的一摞"
        return r
    lg, nm, am, st, row = B[amt - 2], B[amt - 1], B[amt], B[amt + 1], B[amt + 2]
    r.update(lg_a=lg[0], lg_b=lg[1], lg_x0=lg[2], lg_x1=lg[3], nm_a=nm[0], nm_b=nm[1], nm_x0=nm[2], nm_x1=nm[3],
             am_a=am[0], am_b=am[1], am_x0=am[2], am_x1=am[3], st_a=st[0], st_b=st[1], st_x0=st[2], st_x1=st[3],
             row_a=row[0], row_b=row[1], row_x0=row[2])
    r["D"] = st[1] - nm[1]
    r["up"] = am[0] - nm[1]
    r["nh"], r["sh"], r["sw"] = nm[1] - nm[0], st[1] - st[0], st[3] - st[2]

    def dark_text(t):
        a, b, x0, x1 = t
        s_mn = mn[a:b, x0:x1]
        return int(((s_mn < TEXT_DARK) & ((mx[a:b, x0:x1].astype(np.int16) - s_mn) < NEUTRAL)).sum())

    nh, sh = r["nh"], r["sh"]
    r["st_ink"] = _pct(np.ascontiguousarray(mn[st[0]:st[1], st[2]:st[3]]), 2)
    if dark_text(nm) * 16 < nh * nh or dark_text(st) * 16 < sh * sh or r["st_ink"] > STATUS_INK_MAX:
        r["why"] = "名字或交易成功不是 #333 深灰字"
        return r
    # 名字和金额之间干不干净(AmountYCheck 第 5 步, 只记数)
    up = r["up"]
    mg = max(2, up // 8)
    ga, gb = nm[1] + mg, am[0] - mg
    if gb > ga:
        reg = sub[ga:gb, W * 12 // 100:W * 88 // 100]
        bgc = [_lowmed_u8(np.ascontiguousarray(reg[..., c])) for c in range(3)]
        reg = reg.astype(np.int32)
        dist = np.abs(reg[..., 0] - bgc[0]) + np.abs(reg[..., 1] - bgc[1]) + np.abs(reg[..., 2] - bgc[2])
        r["gap_pm"] = int((dist > GAP_DIST).sum()) * 1000 // max(1, dist.size)

    # 5. 金额裁块
    a, b, x0, x1 = am
    pad = max(3, (b - a) // 4)
    ya, yb = max(0, a - pad), min(H, b + pad)
    xa2, xb2 = max(0, x0 - pad), min(W, x1 + pad)
    g = cv2.cvtColor(np.ascontiguousarray(img[ya:yb, xa2:xb2]), cv2.COLOR_BGR2GRAY)
    border = np.concatenate([g[0], g[-1], g[:, 0], g[:, -1]])
    bg = _kth(border, (border.size - 1) // 2)
    lo_ink = _pct(g, 2)
    C = bg - lo_ink
    r["bg"], r["ink"] = bg, lo_ink
    if C < MIN_CONTRAST:
        r["why"] = "金额和底色差太小"
        return r
    v = np.clip(bg - g.astype(np.int32), 0, C)
    half = v * 2 >= C
    n, lab, stt, _ = cv2.connectedComponentsWithStats(half.astype(np.uint8), connectivity=8)
    cs = []
    for i in range(1, n):
        x, y, w, h, ar = (int(t) for t in stt[i])
        if ar >= 2:
            cs.append((x, y, w, h, ar, i))
    if not cs:
        r["why"] = "金额行里没有字块"
        return r
    hmax = max(c[3] for c in cs)
    digits = sorted([c for c in cs if c[3] * 4 >= 3 * hmax and c[2] * 2 < 3 * c[3]])
    if len(digits) < 2:
        r["why"] = "数字不够两个"
        return r
    r["digit_h"], r["n_dig"], r["hmax"] = _lowmed_int([c[3] for c in digits]), len(digits), hmax
    dig_px = np.concatenate([g[c[1]:c[1] + c[3], c[0]:c[0] + c[2]][lab[c[1]:c[1] + c[3], c[0]:c[0] + c[2]] == c[5]]
                             for c in digits])
    r["amt_ink"] = _pct(dig_px, 2)
    # 7. 0
    zs, zw, hs, ws, kinds = [], [], [], [], []
    for c in digits:
        x, y, w, h, ar, k = c
        m = lab[y:y + h, x:x + w] == k
        hl = _holes(m)
        hs.append(h)
        ws.append(w)
        isz = False
        if len(hl) == 1 and 50 * h <= w * 100 <= 80 * h:
            hy, hx, hh, hw, ha = hl[0]
            if hh * 2 >= h and abs((2 * hy + hh) - h) * 100 <= 16 * h:
                isz = True
        kinds.append("0" if isz else ("8" if len(hl) == 2 else ("o" if hl else "-")))
        if isz:
            zs.append(h)
            zw.append(w)
    r["n0"] = len(zs)
    if zs:
        r["h0"], r["w0"] = _lowmed_int(zs), _lowmed_int(zw)
    r["hs"] = " ".join(str(t) for t in hs)
    r["ws"] = " ".join(str(t) for t in ws)
    r["kinds"] = "".join(kinds)
    # 小数点 / 负号(只记数)
    base = _lowmed_int([c[1] + c[3] for c in digits])
    dh = r["digit_h"]
    dset = {c[5] for c in digits}
    xs = [c[0] for c in digits]
    dots = [c for c in cs if c[5] not in dset and c[3] * 100 <= 35 * dh and c[2] * 10 <= 6 * dh
            and abs(c[1] + c[3] - base) * 100 <= max(150, 8 * dh) and any(t < c[0] for t in xs) and any(t > c[0] for t in xs)]
    r["n_dot"] = len(dots)
    if len(dots) == 1:
        r["dot_w"], r["dot_h"] = dots[0][2], dots[0][3]
    # 笔画芯灰度(12-18 1223: 假图负号 #1B 比数字 #333 深; 真图负号和数字一个颜色): 块掩码腐蚀 2 次(3x3)后的像素,
    # 剩不到 4 个就只腐蚀 1 次, 再不够用整块; 取下中位数
    k3 = np.ones((3, 3), np.uint8)

    def core_px(c):
        x, y, w, h, ar, k = c
        mk = (lab[y:y + h, x:x + w] == k).astype(np.uint8)
        e = cv2.erode(mk, k3, iterations=2)
        if int(e.sum()) < 4:
            e = cv2.erode(mk, k3)
        if int(e.sum()) < 2:
            e = mk
        return g[y:y + h, x:x + w][e > 0]

    r["dig_core"] = _lowmed_u8(np.concatenate([core_px(c) for c in digits]))
    left = min(cs, key=lambda c: c[0])
    if left[5] not in dset and left[2] > 2 * left[3] and left[3] * 10 < 3 * hmax:
        r["mi_w"], r["mi_h"] = left[2], left[3]
        r["mi_core"] = _lowmed_u8(core_px(left))
    # 8. 边宽
    ew = _edge_width(g, half, bg)
    r["ew_am"] = round(ew, 4) if ew is not None else ""

    def text_ew(t, xs0, xs1):
        a2, b2 = max(0, t[0] - 3), min(H, t[1] + 3)
        tg = cv2.cvtColor(np.ascontiguousarray(img[a2:b2, max(0, xs0 - 3):min(W, xs1 + 3)]), cv2.COLOR_BGR2GRAY)
        bd = np.concatenate([tg[0], tg[-1], tg[:, 0], tg[:, -1]])
        bgt = _kth(bd, (bd.size - 1) // 2)
        lo = _pct(tg, 2)
        if bgt - lo < MIN_CONTRAST:
            return None
        return _edge_width(tg, (np.clip(bgt - tg.astype(np.int32), 0, None) * 2) >= (bgt - lo), bgt)

    es = text_ew(st, st[2], st[3])
    en = text_ew(nm, nm[2], nm[3])
    r["ew_st"] = round(es, 4) if es is not None else ""
    r["ew_nm"] = round(en, 4) if en is not None else ""
    if ew is not None and es:
        r["ewr"] = round(ew / es, 4)
    r["iphone"] = int((W, H) in IPHONE_SIZES)
    r["v"] = 1
    r["why"] = "量到"
    return r


def read_bgr(path):
    import cv2
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


# ---------------------------------------------------------------- 批量

COLS = ["path", "err", "W", "H", "v", "why", "ext", "fsize", "jq", "iphone",
        "lg_a", "lg_b", "lg_x0", "lg_x1", "nm_a", "nm_b", "nm_x0", "nm_x1", "am_a", "am_b", "am_x0", "am_x1",
        "st_a", "st_b", "st_x0", "st_x1", "row_a", "row_b", "row_x0", "D", "up", "nh", "sh", "sw", "st_ink", "gap_pm",
        "bg", "ink", "digit_h", "n_dig", "hmax", "amt_ink", "n0", "h0", "w0", "hs", "ws", "kinds",
        "n_dot", "dot_w", "dot_h", "mi_w", "mi_h", "ew_am", "ew_st", "ew_nm", "ewr",
        "dig_core", "mi_core", "edit", "ucomm", "sec"]

EDIT_MARK = b'"hasContentEdit":true'      # 一加 / OPPO / realme 相册编辑后存图, 文件尾巴(JPEG FFD9 / PNG IEND 后面)里的记录
UCOMM = re.compile(rb"[Oo]plus_[0-9]+")   # 同一类手机 EXIF UserComment


def file_marks(buf):
    """buf: 整个文件的字节(np.uint8)。返回 (edit 0/1, UserComment 里的 Oplus_xxx 或 "")"""
    tail = buf[-16384:].tobytes()
    head = buf[:65536].tobytes()
    m = UCOMM.search(head)
    return int(EDIT_MARK in tail), (m.group(0).decode("ascii") if m else "")


def _init_worker():
    import cv2
    cv2.setNumThreads(1)


def score_one(path):
    t0 = time.time()
    try:
        import cv2
        buf = np.fromfile(path, np.uint8)
        edit, ucomm = file_marks(buf)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            return {"path": path, "err": "unreadable", "edit": edit, "ucomm": ucomm}
        r = measure(img)
        out = {"path": path, "err": ""}
        out.update({k: r.get(k, "") for k in COLS if k not in ("path", "err", "sec")})
        out["edit"], out["ucomm"] = edit, ucomm
        ext = os.path.splitext(path)[1].lower()
        out["ext"] = ext
        out["fsize"] = os.path.getsize(path)
        if r["v"] == 1 and ext in (".jpg", ".jpeg"):
            out["jq"] = jpeg_quality(path)
        out["sec"] = round(time.time() - t0, 3)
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


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _crop(path, row, out_png):
    """名字上面一点 到 交易成功 下面一点 的小图(原尺寸)"""
    import cv2
    img = read_bgr(path)
    if img is None:
        return
    W = img.shape[1]
    a = max(0, int(row["nm_a"]) - W // 40)
    b = min(img.shape[0], int(row["st_b"]) + W // 40)
    c = img[a:b, W // 8:W - W // 8]
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    cv2.imencode(".png", c)[1].tofile(out_png)


def report(rows, a, edits=()):
    """按分辨率汇总 0 高; 把比同分辨率常见值矮 / 高 2 像素以上、负号比数字深、文件里有相册编辑记录的页面(以及别的几档)拷出来"""
    from collections import Counter, defaultdict
    ok = [r for r in rows if not r.get("err") and r.get("v") == 1]
    print()
    print(f"measured (stack found) {len(ok)}")
    by = defaultdict(list)
    for r in ok:
        by[(int(r["W"]), int(r["H"]))].append(r)
    zero = [r for r in ok if r.get("h0") not in ("", None)]
    print(f"with a zero glyph {len(zero)}")
    # 每个分辨率: 0 高的众数 Z, 名字底到交易成功底 D 的中位数
    table = {}
    for k, lst in by.items():
        hz = [int(r["h0"]) for r in lst if r.get("h0") not in ("", None)]
        if len(hz) < 30:
            continue
        cnt = Counter(hz)
        Z = cnt.most_common(1)[0][0]
        dz = sorted(int(r["D"]) for r in lst if r.get("h0") not in ("", None) and int(r["h0"]) == Z)
        table[k] = (Z, dz[len(dz) // 2], len(hz), cnt)
    print(f"resolutions with >= 30 zero pages: {len(table)}")
    print("res          n0    Z    Dmed   share of (h0 - Z): -5- -4 -3 -2 -1 0 +1 +2+")
    for k in sorted(table, key=lambda t: -table[t][2])[:60]:
        Z, Dm, nz, cnt = table[k]
        tot = sum(cnt.values())

        def sh(lo, hi):
            return sum(c for h, c in cnt.items() if lo <= h - Z <= hi)

        cols = [sh(-99, -5), sh(-4, -4), sh(-3, -3), sh(-2, -2), sh(-1, -1), sh(0, 0), sh(1, 1), sh(2, 99)]
        print(f"{k[0]}x{k[1]:<6d} {tot:6d}  {Z:3d}  {Dm:5d}   " + " ".join(f"{c:5d}" for c in cols))
    # 候选: 0 比 Z 矮 >= 2
    low, lowr = [], []
    for r in zero:
        k = (int(r["W"]), int(r["H"]))
        if k not in table:
            continue
        Z, Dm, _, _ = table[k]
        h0 = int(r["h0"])
        if h0 <= Z - 2:
            rel_d = int(r["D"]) / Dm
            low.append((h0 - Z, rel_d, r))
            if abs(rel_d - 1) <= 0.02:
                lowr.append(r)
    print(f"zero >= 2 px below Z: {len(low)}   of them with D within 2% of the resolution's median D: {len(lowr)}")
    hist = Counter(min(-2, max(-8, t[0])) for t in low)
    print("  by depth:", " ".join(f"{d}:{hist.get(d, 0)}" for d in range(-8, -1)))
    # 0 比 Z 高 >= 2(12-18 1223: 假图 1264x2780 0 高 82, 同尺寸真图 77)
    high, highr = [], []
    for r in zero:
        k = (int(r["W"]), int(r["H"]))
        if k not in table:
            continue
        Z, Dm, _, _ = table[k]
        h0 = int(r["h0"])
        if h0 >= Z + 2:
            rel_d = int(r["D"]) / Dm
            high.append((h0 - Z, rel_d, r))
            if abs(rel_d - 1) <= 0.02:
                highr.append(r)
    print(f"zero >= 2 px above Z: {len(high)}   of them with D within 2% of the resolution's median D: {len(highr)}")
    hist = Counter(min(8, t[0]) for t in high)
    print("  by height:", " ".join(f"+{d}:{hist.get(d, 0)}" for d in range(2, 9)))
    # 负号芯 - 数字芯(#333 金额): 真图 0 左右, 1223 假图 -24
    mm = [(int(r["mi_core"]) - int(r["dig_core"]), r) for r in ok
          if _num(r.get("mi_core")) is not None and _num(r.get("dig_core")) is not None and 38 <= int(r["dig_core"]) <= 64]
    hm = Counter(max(-30, min(30, d)) for d, _ in mm)
    print(f"minus core - digit core on #333 amounts ({len(mm)} pages):", " ".join(f"{d}:{c}" for d, c in sorted(hm.items())))
    mdark = sorted([t for t in mm if t[0] <= -8], key=lambda t: t[0])
    print(f"  minus darker than digits by >= 8: {len(mdark)}   by >= 12: {sum(1 for t in mdark if t[0] <= -12)}")
    # 相册编辑记录
    edits = list(edits)
    print(f"gallery edit record (hasContentEdit) in file: {len(edits)}   of them 账单详情 measured: "
          f"{sum(1 for r in edits if str(r.get('v')) == '1')}")
    # 糊: ewr
    ev = sorted(_num(r.get("ewr")) for r in ok if _num(r.get("ewr")) is not None)
    if ev:
        q = np.percentile(np.array(ev), [50, 90, 99, 99.9, 99.99])
        print("ewr (amount edge / status edge) p50/90/99/99.9/99.99:", " ".join(f"{x:.3f}" for x in q))
        for t in (1.02, 1.03, 1.04, 1.06):
            print(f"  ewr >= {t}: {sum(x >= t for x in ev)}")
    jqs = [_num(r.get("jq")) for r in ok if _num(r.get("jq")) is not None]
    if jqs:
        print("jpeg quality of measured jpg pages: <=80", sum(x <= 80 for x in jqs), " 80-90", sum(80 < x <= 90 for x in jqs),
              " 90-95", sum(90 < x <= 95 for x in jqs), " >95", sum(x > 95 for x in jqs))
    # 拷原图 + 小图
    if a.originals:
        # 每档有上限(总数再受 --max-originals 管): 正常排版下矮 2 像素以上的最要紧
        lowr_ids = {id(r) for r in lowr}
        srt = sorted(low, key=lambda t: t[0])
        lowd = [("LOWD", r) for d, rel, r in srt if id(r) in lowr_ids]
        lowo = [("LOW", r) for d, rel, r in srt if id(r) not in lowr_ids]
        hi = sorted([r for r in ok if _num(r.get("ewr")) is not None and _num(r.get("ewr")) >= 1.03],
                    key=lambda r: -_num(r["ewr"]))
        samp = [r for r in zero if zlib.crc32(os.path.basename(r["path"]).encode("utf-8")) % 400 == 0]
        highr_ids = {id(r) for r in highr}
        hsrt = sorted(high, key=lambda t: -t[0])
        highs = [("HIGHD", r) for d, rel, r in hsrt if id(r) in highr_ids] + \
            [("HIGH", r) for d, rel, r in hsrt if id(r) not in highr_ids]
        cap = a.max_originals
        picks = lowd[:cap * 3 // 10] + lowo[:cap // 10] + highs[:cap * 2 // 10] + \
            [("MINUS", r) for d, r in mdark[:cap // 10]] + [("EDIT", r) for r in edits[:cap // 10]] + \
            [("BLUR", r) for r in hi[:cap // 10]] + [("SAMPLE", r) for r in samp[:cap // 10]]
        n_cp = 0
        seen = set()
        for tag, r in picks:
            if n_cp >= a.max_originals:
                break
            if r["path"] in seen:
                continue
            seen.add(r["path"])
            k = (int(_num(r.get("W")) or 0), int(_num(r.get("H")) or 0))
            Z = table.get(k, (0,))[0]
            name = os.path.basename(r["path"])
            pre = f"{tag}_{r.get('W', '')}x{r.get('H', '')}_h{r.get('h0', '')}_Z{Z}_D{r.get('D', '')}_"
            try:
                d = os.path.join(a.originals, tag)
                os.makedirs(d, exist_ok=True)
                shutil.copy2(r["path"], os.path.join(d, pre + name))
                if a.crops and _num(r.get("nm_a")) is not None and _num(r.get("st_b")) is not None:
                    _crop(r["path"], r, os.path.join(a.crops, tag, pre + os.path.splitext(name)[0] + ".png"))
                n_cp += 1
            except OSError as e:
                print("copy failed", name, e)
        print(f"originals copied {n_cp}")


def scan(a):
    paths = _inputs(a.inputs)
    n_all = len(paths)
    if a.since:
        paths = [p for p in paths if (UPLOAD_DAY.search(os.path.basename(p)) or [None, ""])[1] >= a.since]
    rng = random.Random(a.seed)
    rng.shuffle(paths)
    if a.sample:
        paths = paths[:a.sample]
    if a.skip_csv:
        done = set()
        for f in a.skip_csv:
            with open(f, encoding="utf-8-sig", newline="") as fi:
                for row in csv.DictReader(fi):
                    done.add(os.path.basename(row["path"]).lower())
        before = len(paths)
        paths = [p for p in paths if os.path.basename(p).lower() not in done]
        print(f"skip {before - len(paths)} already scanned in {', '.join(a.skip_csv)}", flush=True)
    print(f"images found {n_all}, since {a.since or '-'}: {len(paths)} to check", flush=True)
    from multiprocessing import Pool
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    t0 = time.time()
    n = err = meas = 0
    rows = []
    edits = []
    stopped = False
    block = max(256, a.workers * 64)
    with Pool(a.workers, initializer=_init_worker) as pool, open(a.out, "w", encoding="utf-8-sig", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        for i in range(0, len(paths), block):
            if a.max_minutes and (time.time() - t0) / 60 >= a.max_minutes:
                stopped = True
                break
            for r in pool.imap_unordered(score_one, paths[i:i + block], chunksize=8):
                w.writerow(r)
                n += 1
                if r.get("edit") == 1:
                    edits.append({k: r.get(k, "") for k in ("path", "W", "H", "v", "D", "nm_a", "st_b", "h0", "ucomm")})
                if r.get("err"):
                    err += 1
                    continue
                if r.get("v") == 1:
                    meas += 1
                    rows.append({k: r.get(k, "") for k in ("path", "W", "H", "v", "D", "nh", "sh", "sw", "nm_a", "st_b",
                                                           "h0", "digit_h", "ewr", "jq", "dig_core", "mi_core")})
            fo.flush()
            el = time.time() - t0
            print(f"{n} / {len(paths)}  {n / max(el, 1e-9):.2f} pages/s  measured {meas}  err {err}", flush=True)
    print()
    print(f"pages {n}  errors {err}  measured {meas}" + ("  STOPPED BY --max-minutes" if stopped else ""))
    report(rows, a, edits)
    print(f"AMTS_SCAN_DONE pages={n} minutes={(time.time() - t0) / 60:.1f}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--since", default="")
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1221)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-minutes", type=float, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--crops", default="")
    ap.add_argument("--originals", default="")
    ap.add_argument("--max-originals", type=int, default=700)
    ap.add_argument("--skip-csv", action="append", default=[],
                    help="以前普查的 csv(path 列): 这些文件名跳过, 只看没看过的图")
    a = ap.parse_args()
    if a.scan:
        if not a.out:
            ap.error("--scan 要 --out")
        scan(a)
        return
    for p in _inputs(a.inputs):
        img = read_bgr(p)
        if img is None:
            print("UNREADABLE", p)
            continue
        r = measure(img)
        edit, ucomm = file_marks(np.fromfile(p, np.uint8))
        print(r["W"], r["H"], r["v"], "h0", r.get("h0", ""), "n0", r.get("n0", ""), "digit", r.get("digit_h", ""),
              "D", r.get("D", ""), "nh", r.get("nh", ""), "sh", r.get("sh", ""), "ewr", r.get("ewr", ""),
              "kinds", r.get("kinds", ""), "dig_core", r.get("dig_core", ""), "mi_core", r.get("mi_core", ""),
              "edit", edit, ucomm, r["why"], os.path.basename(p))


if __name__ == "__main__":
    main()
