r"""白图 账单详情 金额字形检查(字体对比)—— AmountGlyphCheck.cs 的 Python 参考实现(2026-12-19, 经理 字体对比)。

起因
----
AmountSizeCheck 只量字号(金额里 0 的高)。12-19 本机 4.25 万张图里, 有一批假图字号对、颜色深一点、边发糊,
但金额数字是另一套字体(粗、窄、黑, 9 的尾巴是弯的, 4 是封口的): 1080x2400 PNG 的 -499.90 / -299.90 / -599.99 /
-999.96 ... 和 拼音页 T0001 的 -499.90 / -9999.99(11-17 ~ 11-20), 已有的检查一张都判不出来。

为什么能判
----------
支付宝 账单详情 的大金额是支付宝自己的数字字体(DIN 一类), 每个数字按自己的高缩到 48 像素以后, 形状是固定的:
本机 2.3 万张真图的 11.4 万个数字聚成 16 个模板(0 有 4 档粗细, 1 有 2 档, 9 有 3 档), 每个数字和最像的模板
相关系数(TM_CCOEFF_NORMED)几乎都在 0.95 以上。字体换了, 形状就对不上(上面那批假图 0.80 ~ 0.86)。
真图有一种变体: 大字版式(logo 宽约 14% 屏宽)的金额是加粗的, 对原模板只有 0.90 左右 ->
模板库里每个模板再加 2 个加粗版(3x3 椭圆膨胀 1 次 / 2 次, 再按高重新缩到 48), 大字版式的真图回到 0.98。
本机测试: 633 张真图(含 0.95 ~ 0.97 的全部)做 JPEG 质量 90 / 75 / 60 / 40、缩到 0.75 / 0.5、放大 1.25,
最低 0.931; 16 张换字体的假图最高 0.861。

门槛(12-19 服务器整池普查 agc_1219 之后定的)
---------------------------------------------
白图整池 89.6 万张, 判得了的 73.3 万张。原门槛 0.90 判 2 的 278 张逐张看过, 都是假图(210 张别的检查也判 2;
另 68 张字形明显不同: 4 窄、横笔低; 3 平顶(支付宝的 3 是圆顶); 9 尾巴是弯钩(支付宝的 9 是直的斜笔)...)。
但 0.90 ~ 0.93 里有真图, 余量不够:
- 安卓有一种真的 5(竖笔斜一点), 对模板只有 0.91 ~ 0.95; 普查里最差是 5 的假图都 < 0.85, 0.85 ~ 0.90 一张没有;
- 一张像真图的 -300.00(992x2144, 3 是 0.910)再存一次 JPEG 质量 70 就掉到 0.888; 真图只横向缩 7% 能掉 0.03。
-> 5 < 0.85 判可疑, 别的数字 < 0.88 判可疑(只会把 2 变 1, 不会多判)。整池判 2 从 278 变 257(都是看过的假图),
   少的 21 张里 16 张别的检查也判 2。

做法(和 AmountGlyphCheck.cs 一步一步对应, 改一边要同步改另一边)
-----------------------------------------------------------
1 ~ 5 和 AmountSizeCheck 一样: 整屏竖截图; 行带; logo / 名字 / 金额 / 交易成功 / 第一行; 名字、交易成功 是 #333;
   金额裁块转灰度, 底色 / 对比 C, v = clamp(底色 - 灰度, 0, C), v * 2 >= C 做 8 连通块, 数字 = 高 * 4 >= 3 * 最高块 且 宽 * 2 < 3 * 高。
6. logo L(行带高和宽取大)* 100 > 16 * W 不判(不是标准账单详情: 有的页 logo 那一行是整行宽, 金额里还带 ¥);
   最高的数字块 < 20 像素不判。
7. 金额要像一串数字, 不像就不判(防止 logo / 名字 / 金额 那一摞找错行, 把名字里的汉字当成数字):
   每个数字块 宽 * 10 <= 9 * 高(单个数字; 真图最宽的 4 是 0.69), 高 * 100 >= 85 * 最高块(真图最矮的 1 是 94%);
   有小数点: 不是数字的小块(宽、高都 <= 最高块 / 3), 底边和数字底边(下中位数)差 <= 最高块 / 6,
   它右边正好 2 个数字、左边至少 1 个数字(支付宝金额都是 小数点后两位)。
8. 每个数字块: 外接框四周扩 1 像素(不出裁块), 块掩码 3x3 膨胀 1 次, 软墨 = v / C * 掩码(float);
   按 s = 48 / 块高 缩放(INTER_AREA): 新高 = 48 + round(上下扩出的行 * s), 新宽 = round(框宽 * s), 去掉上面扩出的
   round(上扩 * s) 行, 取 48 行(不够补 0); 放进 48 x 64 画布水平居中(太宽从两边各裁一半)。round = 四舍五入(整数算)。
9. 模板: 16 个 48 x 64(下面 TEMPLATES_PNG_B64, 灰度 PNG 横排, 值 / 255), 标签 0000112345678999;
   每个模板再做 加粗 1 / 加粗 2: 四周补 4 像素 0, 3x3 椭圆膨胀 1 / 2 次, > 0.15 的外接框裁出来,
   按高缩到 48(宽 round(框宽 * 48 / 框高), 最多 64, INTER_AREA), 放进 48 x 64 水平居中。一共 48 个。
10. 每个数字: 画布四周补 3 像素 0, 和 48 个模板做 TM_CCOEFF_NORMED, 取最大值 = 这个数字的分(NaN 当 0)。
   有一个块 < 0.60(和哪个数字都不像, 不是一串数字)-> 不判。
11. 有数字的分 < 门槛 -> 2 可疑(金额数字字形和支付宝金额字体对不上); 否则 1 正常。
    门槛: 最像 5 的数字 0.85, 别的 0.88。理由里报不过门槛的数字里分最低的那个(同分按 最像的数字、位置 排)。

返回: v 0 判不了 / 1 正常 / 2 可疑(和别的检查一样 Ok=1 Suspicious=2 CannotDetermine=0)。

用法
----
    python -I training/amount_glyph_check.py 图 [图 ...]
    python -I training/amount_glyph_check.py 目录或@清单 --workers 8 --out 结果.csv
"""
from __future__ import annotations

import base64
import os
import sys

import numpy as np

FLAG_SCORE = 0.88        # 数字分 < 0.88 判可疑(最像 5 的用 FLAG_SCORE_5)
FLAG_SCORE_5 = 0.85      # 最像 5 的数字分 < 0.85 判可疑(安卓有一种真的 5 只有 0.91 ~ 0.95)
NOT_DIGIT_SCORE = 0.60   # 有块的分 < 0.60(和哪个数字都不像)不判
MIN_DIGIT_H = 20         # 最高的数字块 < 20 像素不判
MIN_H_PCT = 85           # 每个数字块高 * 100 >= 85 * 最高块, 不然不判(高低不齐)
LOGO_MAX_PCT = 16        # logo * 100 > 16 * 屏宽 不判
GH, GW, PAD = 48, 64, 3
INK = 200
DARK = 160
NEUTRAL = 40
TEXT_DARK = 110
STATUS_INK_MAX = 80
MIN_CONTRAST = 60
LABELS = "0000112345678999"

# 16 个模板(48 x 64 灰度, 横排成 48 x 1024 的 PNG), 本机 2.3 万张真图 账单详情 金额数字 k-means 聚类的平均形状
TEMPLATES_PNG_B64 = (
    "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"
)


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


def _rdiv(a, b):
    """非负整数 a / b 四舍五入"""
    return (2 * a + b) // (2 * b)


def _center(q):
    """q: GH 高的 float32 块 -> GH x GW 画布水平居中(太宽从两边各裁一半)"""
    nw = q.shape[1]
    if nw > GW:
        cut = (nw - GW) // 2
        q = q[:, cut:cut + GW]
        nw = GW
    out = np.zeros((GH, GW), np.float32)
    ox = (GW - nw) // 2
    out[:, ox:ox + nw] = q
    return out


def _bolder(t, it):
    import cv2
    big = cv2.copyMakeBorder(t, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=0)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    d = cv2.dilate(big, k, iterations=it)
    ys, xs = np.nonzero(d > 0.15)
    c = np.ascontiguousarray(d[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
    ch, cw = c.shape
    nw = min(GW, max(1, _rdiv(cw * GH, ch)))
    return _center(cv2.resize(c, (nw, GH), interpolation=cv2.INTER_AREA))


_BANK = None


def bank():
    """48 个模板: 每个原模板 + 加粗 1 + 加粗 2(顺序: 模板 0 的三个, 模板 1 的三个 ...)"""
    global _BANK
    if _BANK is None:
        import cv2
        png = np.frombuffer(base64.b64decode("".join(TEMPLATES_PNG_B64)), np.uint8)
        tile = cv2.imdecode(png, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        out = []
        for j in range(len(LABELS)):
            t = np.ascontiguousarray(tile[:, j * GW:(j + 1) * GW])
            out += [t, _bolder(t, 1), _bolder(t, 2)]
        _BANK = out
    return _BANK


def norm_glyph(v, lab, c, C):
    """第 7 步: 数字块 c = (x, y, w, h, 标号) -> 48 x 64 float32 软墨画布"""
    import cv2
    x, y, w, h, k = c
    Hc, Wc = v.shape
    y0, y1, x0, x1 = max(0, y - 1), min(Hc, y + h + 1), max(0, x - 1), min(Wc, x + w + 1)
    m = (lab[y0:y1, x0:x1] == k).astype(np.uint8)
    m = cv2.dilate(m, np.ones((3, 3), np.uint8))
    p = (v[y0:y1, x0:x1].astype(np.float32) / np.float32(C)) * m.astype(np.float32)
    nh = GH + _rdiv((y1 - y0 - h) * GH, h)
    nw = max(1, _rdiv((x1 - x0) * GH, h))
    q = cv2.resize(np.ascontiguousarray(p), (nw, nh), interpolation=cv2.INTER_AREA)
    top = _rdiv((y - y0) * GH, h)
    q = q[top:top + GH]
    if q.shape[0] < GH:
        q = np.vstack([q, np.zeros((GH - q.shape[0], q.shape[1]), np.float32)])
    return _center(q)


def glyph_score(g):
    """第 9 步: 画布补 3 像素, 和 48 个模板 TM_CCOEFF_NORMED 的最大值, 和最像的模板序号"""
    import cv2
    gp = cv2.copyMakeBorder(g, PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT, value=0)
    best, bj = 0.0, -1
    for j, t in enumerate(bank()):
        s = float(cv2.matchTemplate(gp, t, cv2.TM_CCOEFF_NORMED).max())
        if s != s:
            s = 0.0
        if s > best:
            best, bj = s, j
    return best, bj


def check_bgr(img):
    """img: 原图解码成的 BGR(uint8)。返回 dict, v / reason 一定有"""
    import cv2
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
    digits = sorted(c for c in cs if c[3] * 4 >= 3 * hmax and c[2] * 2 < 3 * c[3])
    if len(digits) < 2:
        r["reason"] = "数字不够两个"
        return r
    r["hmax"] = hmax

    # 6. logo / 数字大小
    if L * 100 > LOGO_MAX_PCT * W:
        r["reason"] = f"logo {L} 像素超过屏宽 {LOGO_MAX_PCT}%(不是标准账单详情), 不判"
        return r
    if hmax < MIN_DIGIT_H:
        r["reason"] = f"金额数字只有 {hmax} 像素高, 太小不判"
        return r

    # 7. 金额像一串数字: 每块是单个数字、高低齐; 有小数点, 小数点后正好两个数字
    for c in digits:
        if c[2] * 10 > 9 * c[3]:
            r["reason"] = "金额里有块太宽(不像单个数字, 比如字粘在一起), 不判"
            return r
        if c[3] * 100 < MIN_H_PCT * hmax:
            r["reason"] = "金额里的字高低不齐(不像一串数字), 不判"
            return r
    bots = sorted(c[1] + c[3] for c in digits)
    mb = bots[(len(bots) - 1) // 2]
    dset = {c[4] for c in digits}
    point = False
    for c in cs:
        if c[4] in dset or c[2] * 3 > hmax or c[3] * 3 > hmax or abs(c[1] + c[3] - mb) * 6 > hmax:
            continue
        right = sum(1 for d in digits if d[0] > c[0])
        left = sum(1 for d in digits if d[0] < c[0])
        if right == 2 and left >= 1:
            point = True
            break
    if not point:
        r["reason"] = "金额不是 小数点后两位 的样子(没找到小数点), 不判"
        return r

    # 8 ~ 10. 每个数字和模板比
    vf = v.astype(np.float32)
    sc = []
    for k, c in enumerate(digits):
        s, j = glyph_score(norm_glyph(vf, lab, c, C))
        sc.append((s, LABELS[j // 3] if j >= 0 else "?", k))
    r["nd"] = len(sc)
    r["scores"] = "/".join(f"{s:.3f}" for s, _, _ in sc)
    worst = min(sc)
    srt = sorted(s for s, _, _ in sc)
    r["smin"], r["s2"], r["wl"], r["wk"] = worst[0], srt[1], worst[1], worst[2]
    if worst[0] < NOT_DIGIT_SCORE:
        r["reason"] = f"金额里第 {worst[2] + 1} 个块和哪个数字都不像(相似度 {worst[0]:.3f}), 不判"
        return r

    # 11. 判: 有数字的分 < 门槛(最像 5 的 0.85, 别的 0.88)-> 可疑, 报不过门槛的里分最低的那个
    bad = [t for t in sc if t[0] < (FLAG_SCORE_5 if t[1] == "5" else FLAG_SCORE)]
    if bad:
        b = min(bad)
        r["v"] = 2
        r["reason"] = (f"可疑: 金额数字字形和支付宝金额字体对不上, 第 {b[2] + 1} 个数字(最像 {b[1]})相似度 "
                       f"{b[0]:.3f}(真图一般 >= 0.93; < {FLAG_SCORE:.2f} 判可疑, 5 是 < {FLAG_SCORE_5:.2f})")
    else:
        r["v"] = 1
        r["reason"] = f"正常: 金额 {len(sc)} 个数字都是支付宝金额字体, 最低相似度 {worst[0]:.3f}"
    return r


def read_bgr(path):
    import cv2
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def _one(p):
    try:
        img = read_bgr(p)
    except Exception as e:  # noqa: BLE001
        return p, "出错: " + str(e), None
    if img is None:
        return p, "unreadable", None
    return p, "", check_bgr(img)


def _csv(s):
    s = str(s)
    return '"' + s.replace('"', '""') + '"' if ("," in s or '"' in s) else s


COLS = ("found", "L", "D", "hmax", "nd", "smin", "s2", "wl", "wk", "scores")


def main():
    import argparse
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", help="图 / 目录(递归) / @清单")
    ap.add_argument("--out", help="批量结果 csv(列和 demo/amountglyphtest 的 --out 一样)")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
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
        with Pool(a.workers) as pool:
            res = pool.map(_one, files, chunksize=16)
    else:
        res = [_one(p) for p in files]
    for p, err, r in res:
        if not many or (r is not None and r["v"] == 2):
            print(err or (r["W"], r["H"], r["v"], r["reason"]), os.path.basename(p))
    ok = [r for _, err, r in res if not err]
    print(f"图 {len(res)} 张: 可疑 {sum(r['v'] == 2 for r in ok)}, 正常 {sum(r['v'] == 1 for r in ok)}, "
          f"判不了 {sum(r['v'] == 0 for r in ok)}, 读不了 / 出错 {len(res) - len(ok)}")
    if a.out:
        with open(a.out, "w", encoding="utf-8-sig", newline="") as f:
            f.write("path,err,W,H,v,reason," + ",".join(COLS) + "\n")
            for p, err, r in res:
                r = r or {}
                vals = [r.get(k, "") for k in COLS]
                vals = [f"{x:.4f}" if isinstance(x, float) else str(x) for x in vals]
                f.write(",".join([_csv(p), _csv(err), str(r.get("W", 0)), str(r.get("H", 0)), str(r.get("v", 0)),
                                  _csv(r.get("reason", ""))] + vals) + "\n")
        print("csv ->", a.out)


if __name__ == "__main__":
    main()
