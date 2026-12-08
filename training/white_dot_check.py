r"""白图金额小数点检查 —— WhiteDotCheck.cs 的 Python 参考实现 + 服务器批量量(2026-12-08, 经理: 白图的小数点检测要加一下)。

起因
----
2026-12-08 群里 CH2130234837305569280(urgent\1208\1211.zip 的 fake.jpg, 安卓 720x1600 JPEG 账单详情 -200.00)过了:
金额是另一套细字体打上去的, 小数点是**圆的**, 墨是纯黑。支付宝自己的金额字体(苹果安卓同一套)是粗体, 小数点是**实心方块**。
之前的检查都没管到: AmountFontCheck 只管蓝底页; DotCheck(9 月)只判 PNG、数字高 >= 60, 而且这张数字只有 29 像素,
定位器(字高 >= 0.02 图高)找不到金额行; AmountYCheck / AmountNoiseCheck 要金额高 >= 1.3 倍 交易成功, 这张只有 1.21 倍。
同一套字体的假图 9 月就有(860x1920 ...2099403525615431680、1080x2400 ...2098821942047059968)。

量什么(只看图, 不用 OCR)
------------------------
小数点圆不圆, 用"墨量"量, 模糊、JPEG、缩放都不改变总墨量:
    R = 最大一列的墨 * 最大一行的墨 / 总墨
  实心方块(边长 s): 每列墨 s, 每行墨 s, 总墨 s^2 -> R = 1.0
  圆点(直径 d):     中间一列 d, 中间一行 d, 总墨 pi/4 d^2 -> R = 4/pi = 1.273
  R * 100 >= 110 判可疑(整数比较)。

实测(2026-12-08)
    1211 假图 1.198; 同字体 9 月假图 1.157 / 1.232; s138 抽到的 11-09 页(纯黑几何体) 1.233。
    假图变体(JPEG 95~40、缩 0.6~1.5 倍、TG 1280 / 960): 数字高 >= 24 时全部 >= 1.129; 再小(数字 < 24 像素, 点 3 像素)量不准 -> 不判。
    本机真图(服务器 11 月抽的 s126 / s136 / s138 普通页 + 拼音 / gold 测试集) 8,956 张: R 最大 1.037(数字高 30~40),
      数字高 >= 60 的 p99.9 1.010。真图 100 张 x 33 种变体(JPEG 到 40、缩放再压): 最大 1.091。
    支付成功 / 收入页(带 ¥ 的 -¥99.97 / +¥100.00)字体细一些, 但小数点还是方的(R 1.000), 不用另挡。

做法(和 WhiteDotCheck.cs 一步一步对应, 改一边要同步改另一边)
------------------------------------------------------------
1. 整屏竖截图才判: W >= 300, H >= 1.6W。
2. 行带(和 AmountYCheck 一样): 墨 = min(B, G, R) < 200, 只看 0.04W~0.96W、上面 0.6H, 每行 >= 2 个墨点算有字,
   缝 <= max(2, W/250) 的合并; 每条行带记左右墨的范围。
3. 从上往下找金额: 居中(左沿 > 0.12W 且 |左 + 右 - W| <= 0.06W)、高 0.030W~0.095W、宽 >= 1.5 倍高、深色中性
   (min < 160 的像素里 max - min < 40 的 >= 80%); 上面一条(名字)居中, 再上面一条(logo)中心离页面中线 <= 0.02W;
   下一条(交易成功)居中、宽 <= 0.5W; 再下一条从 0.12W 以内起(第一行); 金额行高 >= 交易成功 行高。第一个全对上的就是。
4. 是不是支付宝 账单详情 那一摞(宁可不判): 名字、交易成功 两行里深灰中性像素(min < 110 且 max - min < 40)都要 >= 行高平方 / 16,
   而且 交易成功 那一行 min(B,G,R) 的 2% 分位 <= 80(#333 = 51; 银行 app 的 余额 是 #666 = 102)。
5. 金额行四周各扩 max(3, 行高/4) 裁出来转灰度 g。底色 bg = 裁块四条边一圈像素的下中位数, 墨 ink = 裁块的 2% 分位,
   C = bg - ink < 60 不判。每个像素的墨 v = clamp(bg - g, 0, C)。
6. v * 2 >= C 的像素做 8 连通块(面积 >= 2)。最高块高 hmax; 数字 = 高 * 4 >= 3 * hmax 且 宽 * 2 < 3 * 高 的块, 要 >= 2 个;
   数字高 h = 数字块高的下中位数, h < 24 不判(小数点只有三四个像素)。基线 = 数字块底的下中位数。
7. 小数点: 不是数字的块里, 高 * 100 <= 35h、宽 * 10 <= 6h、底边离基线 * 100 <= max(150, 8h)、左边有数字、右边也有数字。
   必须正好一个(逗号往下伸, 不算)。
8. 小数点自己的墨: 依次用 v * 100 >= 12C / 25C / 50C 做 8 连通块, 取小数点中心那个像素所在的块; 块高 * 100 > 45h 或
   块宽 * 10 > 7h(和数字连上了)就换下一个阈值。块里: 总墨 M = sum(v), 列墨最大 Cx, 行墨最大 Ry(都是整数)。
   R = Cx * Ry / (M * C); Cx * Ry * 100 >= 110 * M * C 判可疑。

返回: v 0 判不了 / 1 正常 / 2 可疑(和别的检查一样 Ok=1 Suspicious=2 CannotDetermine=0)。

另外记两个数(不参与判定, 服务器普查用): 金额数字墨的 2% 分位 amt_ink(支付宝 #333 = 51, 这批假图纯黑 0)、交易成功 的 st_ink。

用法
----
    python -I training/white_dot_check.py 图 [图 ...]
    python -u training/white_dot_check.py --scan D:/download2/OtherImages --since 20261101 --workers 16 --max-minutes 45 ^
        --out E:/_move_logs/wdot_1208/white.csv --crops E:/_move_logs/wdot_1208/crops_white
"""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")      # 必须在 import numpy 之前

import argparse  # noqa: E402
import csv  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

ROUND_MIN_PCT = 110      # R * 100 >= 110 判可疑(方点 1.0, 圆点 1.273)
MIN_DIGIT_H = 24         # 数字高不到 24 像素不判
INK = 200                # 行带: min(B, G, R) < 200 算墨
DARK = 160               # 金额要深色: min < 160
NEUTRAL = 40             # 中性(灰黑): max - min < 40
TEXT_DARK = 110          # 名字 / 交易成功 的深灰字: min < 110 且中性
STATUS_INK_MAX = 80      # 交易成功 那一行 min 的 2% 分位 <= 80(#333 = 51)
MIN_CONTRAST = 60        # 金额墨和底色差不到 60 不判
LOW_PCTS = (12, 25, 50)  # 小数点自己的墨: 依次试的低阈值(占 C 的百分比)

UPLOAD_DAY = re.compile(r"_([0-9]{8})[0-9]{6}\.")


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


def _kth(values, k):
    """uint8 数组里第 k 小(k 从 0 起)的值, 用直方图算, C# 一样"""
    c = np.cumsum(np.bincount(values.ravel(), minlength=256))
    return int(np.searchsorted(c, k + 1))


def _pct(values, p):
    """p% 分位: 第 n*p/100 小(从 0 起)的值"""
    return _kth(values, values.size * p // 100)


def _lowmed_int(xs):
    s = sorted(xs)
    return s[(len(s) - 1) // 2]


def _comps(binimg, min_area):
    import cv2
    n, lab, st, _ = cv2.connectedComponentsWithStats(binimg.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = (int(t) for t in st[i])
        if a < min_area:
            continue
        out.append((x, y, w, h, a, i))
    return out, lab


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
    nm, am, st = B[amt - 1], B[amt], B[amt + 1]
    r.update(am_a=am[0], am_b=am[1], am_x0=am[2], am_x1=am[3], st_a=st[0], st_b=st[1])

    # 4. 名字 / 交易成功 是 #333 深灰字
    def dark_text(t):
        a, b, x0, x1 = t
        s_mn = mn[a:b, x0:x1]
        return int(((s_mn < TEXT_DARK) & ((mx[a:b, x0:x1].astype(np.int16) - s_mn) < NEUTRAL)).sum())

    nh, sh = nm[1] - nm[0], st[1] - st[0]
    r["st_ink"] = _pct(np.ascontiguousarray(mn[st[0]:st[1], st[2]:st[3]]), 2)
    if dark_text(nm) * 16 < nh * nh or dark_text(st) * 16 < sh * sh or r["st_ink"] > STATUS_INK_MAX:
        r["reason"] = "名字或交易成功不是 #333 深灰字(不像支付宝账单详情), 不判"
        return r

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
        r["reason"] = "金额和底色差太小, 不判"
        return r
    v = np.clip(bg - g.astype(np.int32), 0, C)

    # 6. 半高块, 数字
    cs, lab = _comps(v * 2 >= C, 2)
    if not cs:
        r["reason"] = "金额行里没有字块"
        return r
    hmax = max(c[3] for c in cs)
    digits = [c for c in cs if c[3] * 4 >= 3 * hmax and c[2] * 2 < 3 * c[3]]
    if len(digits) < 2:
        r["reason"] = "数字不够两个"
        return r
    h = _lowmed_int([c[3] for c in digits])
    base = _lowmed_int([c[1] + c[3] for c in digits])
    r["digit_h"], r["n_dig"] = h, len(digits)
    dig_px = np.concatenate([g[c[1]:c[1] + c[3], c[0]:c[0] + c[2]][lab[c[1]:c[1] + c[3], c[0]:c[0] + c[2]] == c[5]]
                             for c in digits])
    r["amt_ink"] = _pct(dig_px, 2)
    if h < MIN_DIGIT_H:
        r["reason"] = f"数字高 {h} 像素 < {MIN_DIGIT_H}, 小数点只有几个像素, 量不准, 不判"
        return r

    # 7. 小数点
    dset = {c[5] for c in digits}
    xs = [c[0] for c in digits]
    tol = max(150, 8 * h)
    dots = [c for c in cs if c[5] not in dset and c[3] * 100 <= 35 * h and c[2] * 10 <= 6 * h
            and abs(c[1] + c[3] - base) * 100 <= tol and any(x < c[0] for x in xs) and any(x > c[0] for x in xs)]
    r["n_dot"] = len(dots)
    if len(dots) != 1:
        r["reason"] = "找不到小数点, 不判" if not dots else f"小数点候选有 {len(dots)} 个, 不判"
        return r
    dx, dy, dw, dh, da, _ = dots[0]
    r["dot_w"], r["dot_h"] = dw, dh
    cy, cx = dy + dh // 2, dx + dw // 2

    # 8. 小数点自己的墨
    got = None
    for lp in LOW_PCTS:
        n3, lab3, st3, _ = cv2.connectedComponentsWithStats((v * 100 >= lp * C).astype(np.uint8), connectivity=8)
        k = int(lab3[cy, cx])
        if k == 0:
            continue
        kx, ky, kw, kh = (int(t) for t in st3[k][:4])
        if kh * 100 > 45 * h or kw * 10 > 7 * h:
            continue
        sel = np.where(lab3[ky:ky + kh, kx:kx + kw] == k, v[ky:ky + kh, kx:kx + kw], 0).astype(np.int64)
        M = int(sel.sum())
        if M <= 0:
            continue
        got = (lp, M, int(sel.sum(axis=0).max()), int(sel.sum(axis=1).max()))
        break
    if got is None:
        r["reason"] = "小数点和数字连在一起, 量不准, 不判"
        return r
    lp, M, cxm, rym = got
    r.update(low=lp, mass=M, colmax=cxm, rowmax=rym, C=C)
    num, den = cxm * rym, M * C
    r["R"] = round(num / den, 4)
    q = (num * 2000 + den) // (2 * den)            # R 的千分位, 四舍五入用整数算(C# 一样), 理由里两边逐字相同
    txt = f"{q // 1000}.{q % 1000:03d}"
    if num * 100 >= ROUND_MIN_PCT * den:
        r["v"] = 2
        r["reason"] = (f"可疑: 小数点是圆的, 圆度 {txt} >= 1.{ROUND_MIN_PCT - 100:02d}"
                       f"(支付宝金额的小数点是方块, 约 1.00; 圆点约 1.27), 数字高 {h} 像素, 小数点 {dw}x{dh}")
    else:
        r["v"] = 1
        r["reason"] = f"正常: 小数点圆度 {txt}(方块约 1.00, 门槛 1.{ROUND_MIN_PCT - 100:02d}), 数字高 {h} 像素"
    return r


def read_bgr(path):
    import cv2
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


# ---------------------------------------------------------------- 批量

COLS = ["path", "err", "W", "H", "v", "reason", "am_a", "am_b", "am_x0", "am_x1", "st_a", "st_b", "st_ink", "bg", "ink",
        "digit_h", "n_dig", "amt_ink", "n_dot", "dot_w", "dot_h", "low", "mass", "colmax", "rowmax", "C", "R", "sec"]


def _init_worker():
    import cv2
    cv2.setNumThreads(1)


_CROPS = ""


def _init_crops(crops):
    global _CROPS
    _init_worker()
    _CROPS = crops


def _bin(r):
    """小图放哪一档: SUSP 可疑 / R105 1.05~1.10 / BLACK 金额纯黑(amt_ink <= 15)但判正常 / OK 抽样"""
    if r["v"] == 2:
        return "SUSP"
    if r["v"] == 1:
        if r["R"] >= 1.05:
            return "R105"
        if r.get("amt_ink", 99) <= 15:
            return "BLACK"
        return "OK"
    return None


def score_one(path):
    t0 = time.time()
    try:
        img = read_bgr(path)
        if img is None:
            return {"path": path, "err": "unreadable"}
        r = check_bgr(img)
        out = {"path": path, "err": ""}
        out.update({k: r.get(k, "") for k in COLS if k not in ("path", "err", "sec")})
        out["sec"] = round(time.time() - t0, 3)
        if _CROPS:
            b = _bin(r)
            import zlib
            if b == "OK" and zlib.crc32(os.path.basename(path).encode("utf-8")) % 500:
                b = None
            if b:
                import cv2
                W, H = r["W"], r["H"]
                hh = r["am_b"] - r["am_a"]
                # 金额行放大(给人看小数点) + 上半页缩到 540 宽(看是什么页)
                c = img[max(0, r["am_a"] - hh // 2):min(H, r["am_b"] + hh // 2),
                        max(0, r["am_x0"] - hh):min(W, r["am_x1"] + hh)]
                f = max(1, min(4, 1000 // max(1, c.shape[1])))
                c = cv2.resize(c, None, fx=f, fy=f, interpolation=cv2.INTER_NEAREST)
                top = img[:H * 55 // 100]
                top = cv2.resize(top, (540, max(1, top.shape[0] * 540 // W)), interpolation=cv2.INTER_AREA)
                cw = max(c.shape[1], top.shape[1])
                canvas = np.full((c.shape[0] + top.shape[0] + 8, cw, 3), 128, np.uint8)
                canvas[:c.shape[0], :c.shape[1]] = c
                canvas[c.shape[0] + 8:, :top.shape[1]] = top
                d = os.path.join(_CROPS, b)
                os.makedirs(d, exist_ok=True)
                cv2.imencode(".png", canvas)[1].tofile(os.path.join(
                    d, f"{r.get('R', 0):.3f}_ink{r.get('amt_ink', '')}_" + os.path.splitext(os.path.basename(path))[0] + ".png"))
        return out
    except Exception as e:  # noqa: BLE001
        return {"path": path, "err": repr(e)[:200], "sec": round(time.time() - t0, 3)}


def _inputs(args):
    paths = []
    for a in args:
        if a.startswith("@"):
            with open(a[1:], encoding="utf-8-sig") as f:
                paths += [x.strip() for x in f if x.strip()]
        elif os.path.isdir(a):
            for root, _dirs, files in os.walk(a):
                paths += [os.path.join(root, x) for x in files if x.lower().endswith((".jpg", ".jpeg", ".png"))]
        else:
            paths.append(a)
    return paths


def scan(a):
    paths = _inputs(a.inputs)
    n_all = len(paths)
    if a.since:
        paths = [p for p in paths if (UPLOAD_DAY.search(os.path.basename(p)) or [None, ""])[1] >= a.since]
    if a.until:
        paths = [p for p in paths if (UPLOAD_DAY.search(os.path.basename(p)) or [None, "99999999"])[1] <= a.until]
    rng = random.Random(a.seed)
    rng.shuffle(paths)
    if a.sample:
        paths = paths[:a.sample]
    print(f"images found {n_all}, in date range: {len(paths)} to check", flush=True)
    from multiprocessing import Pool
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    if a.crops:
        os.makedirs(a.crops, exist_ok=True)
    t0 = time.time()
    n = err = 0
    vs = {0: 0, 1: 0, 2: 0}
    reasons = {}
    Rs = []
    inks = []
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
                vs[r["v"]] += 1
                key = r["reason"].split(":")[0] if r["v"] else re.sub(r"[0-9]+", "N", r["reason"])
                reasons[key] = reasons.get(key, 0) + 1
                if r["R"] != "":
                    Rs.append(float(r["R"]))
                if r["amt_ink"] != "" and r["v"]:
                    inks.append(int(r["amt_ink"]))
            fo.flush()
            el = time.time() - t0
            print(f"{n} / {len(paths)}  {n / max(el, 1e-9):.2f} pages/s  measured {vs[1] + vs[2]}  suspicious {vs[2]}  err {err}",
                  flush=True)
    print()
    print(f"pages {n}  errors {err}  ok {vs[1]}  suspicious {vs[2]}  cannot {vs[0]}"
          + ("  STOPPED BY --max-minutes" if stopped else ""))
    for k, c in sorted(reasons.items(), key=lambda t: -t[1]):
        print(f"  {c:7d}  {k}")
    if Rs:
        q = np.percentile(np.array(Rs), [0.1, 1, 50, 99, 99.9, 99.99])
        print("R percentiles 0.1/1/50/99/99.9/99.99:", " ".join(f"{x:.4f}" for x in q))
        for t in (1.04, 1.05, 1.06, 1.08, 1.10, 1.15, 1.20):
            k = sum(x >= t for x in Rs)
            print(f"  R >= {t:.2f}: {k}")
    if inks:
        ia = np.array(inks)
        print("amt_ink (measured pages) <= 5 / 15 / 25 / 35:", int((ia <= 5).sum()), int((ia <= 15).sum()),
              int((ia <= 25).sum()), int((ia <= 35).sum()), " of", len(ia))
    print(f"KEY WDOT pages={n} measured={vs[1] + vs[2]} suspicious={vs[2]} errors={err}")
    print(f"WDOT_SCAN_DONE pages={n} minutes={(time.time() - t0) / 60:.1f}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--since", default="")
    ap.add_argument("--until", default="")
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1208)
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
        r = check_bgr(img)
        print(r["W"], r["H"], r["v"], r.get("R", ""), r.get("amt_ink", ""), r["reason"], p)


if __name__ == "__main__":
    main()
