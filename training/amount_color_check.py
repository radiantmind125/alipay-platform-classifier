r"""白图金额颜色检查 —— AmountColorCheck.cs 的 Python 参考实现 + 批量量(2026-12-10, 经理: 金额字体 假图的颜色深一些 / 这个字体颜色检测的做好了记得发群里)。

起因
----
2026-12-09 经理 1215.zip: 两张假图(1080x2400, 转卡 账单详情)金额是纯黑 #000(墨 0), 支付宝真图金额是 #333(51)。
TextColorCheck 只看下面卡片里 左标签右取值 的取值字, 金额本身没人管:
  - 整页都是纯黑的造假工具(1213 / 1215 这种), TextColorCheck 能判;
  - 只把金额改成纯黑、其他字还是 #333 的(K 类), 以前没有检查能按颜色判。
服务器 11 月白图普查(wdot_1208, 287,687 张量到金额): 金额墨 46~55 的 283,185 张; 墨 <= 12 的 220 张:
  K(金额纯黑, 交易成功 #333) 79 张, 逐张看过都是 P 图(61 张小数点是圆的, 其余格式 / 日期 / 重复图);
  整摞纯黑(金额和交易成功都黑) 141 张: 页面灰底是支付宝的(238~250)约 90 张, 是造假工具(244 / 246)或订单号就是支付时间的假图;
  灰底变白(251~255)约 45 张, 也像假图, 但整张调过对比度的真图也会这样 -> 不判。

量什么(只看图, 不用 OCR)
------------------------
金额数字自己的颜色, 和同一页上本来应该同色的字比:
  A. 金额纯黑(墨 <= 12), 交易成功 那一行还是 #333(2% 分位 >= 30) -> 可疑。整张调色改不出"一行黑一行灰"。
  B. 金额和交易成功都纯黑, 但页面灰底(238~250)和标签灰(140~165)还是支付宝的颜色 -> 可疑(造假工具的配色:
     字 0 / 标签 150 / 底 244)。整张调过对比度的真图灰底、标签也会跟着变, 不判。
  两条都要金额前面有负号(支出的账单详情): 带 ¥ 的消息卡片、支付成功页、+ 收入页本来就可能是黑字, 不判。
  安卓"高对比度文字"打开的真图: 深色字变纯黑, 灰标签变白字黑描边(安卓 15 起是黑底框); 图再缩小一点, 描边糊成灰,
  标签灰会量到 150 左右, B 会把真图判 2(模拟 50 张真图, 缩到 0.6 有 37 张)。标签那一列有黑描边 / 黑底 -> 不判
  (造假图标签列黑像素 0~1 个, 高对比度模拟 150 个以上)。
  金额是 #333(核心色 38~64) -> 正常; 其他 -> 判不了。

做法(和 AmountColorCheck.cs 一步一步对应, 改一边要同步改另一边)
------------------------------------------------------------
1~6 和 WhiteDotCheck 一样(找 logo / 名字 / 金额 / 交易成功 / 第一行 这一摞、名字和交易成功是深灰字、金额裁块、半高块、数字):
1. 整屏竖截图才判: W >= 300, H >= 1.6W。
2. 行带: 墨 = min(B, G, R) < 200, 只看 0.04W~0.96W、上面 0.6H, 每行 >= 2 个墨点算有字, 缝 <= max(2, W/250) 的合并。
3. 从上往下找金额: 居中、高 0.030W~0.095W、宽 >= 1.5 倍高、深色中性; 上一条(名字)居中, 再上一条(logo)中心离中线 <= 0.02W;
   下一条(交易成功)居中、宽 <= 0.5W; 再下一条从 0.12W 以内起(第一行); 金额行高 >= 交易成功 行高。
4. 名字、交易成功 两行深灰中性像素都要 >= 行高平方 / 16, 交易成功 min(B,G,R) 的 2% 分位 StatusInk <= 80。
5. 金额行四周各扩 max(3, 行高/4) 裁出来转灰度; 底色 = 一圈边的下中位数, 墨 = 2% 分位, C = 底色 - 墨 < 60 不判。
6. v = clamp(底色 - 灰度, 0, C); v * 2 >= C 做 8 连通块(面积 >= 2); 数字 = 高 * 4 >= 3 * 最高块 且 宽 * 2 < 3 * 高, 要 >= 2 个;
   数字高 h = 下中位数, h < 20 不判; 基线 = 数字底的下中位数。
新的:
7. 金额墨 AmountInk = 数字块像素灰度的 2% 分位; 金额核心色 AmountCore = 数字块里 v * 4 >= 3C 的像素灰度出现最多的值
   (并列取小的; 笔画中间那种, 不受抗锯齿 / JPEG 边缘影响)。
8. 负号: 不是数字的块里, 宽 >= 2 * 高、高 * 100 <= 30h、宽 * 100 >= 20h、右边 <= 最左数字的左边、
   中心离基线 (h * 20 / 100 ~ h * 80 / 100) 以内。有就是支出金额。
9. 页面灰底 Edge: 卡片左边外面 x 在 [W*4/1000, max(那个+1, W*16/1000)) 、名字顶到交易成功底 这几行的灰度出现最多的值。
10. 标签灰 LabelCore: 交易成功 下面最多 3 条从 0.12W 以内起的行带, x 在 [W*3/100, W*22/100) 里
    灰度 120~185 且 max - min < 30 的像素, 出现最多的灰度; 不到 20 个像素记 -1。
    同样的行和 x 里: LabelPixels = 这些标签灰像素个数, LabelDark = 灰度 < 100 且 max - min < 30 的像素个数。
11. 判:
    黑 = AmountInk <= 12 且 AmountCore <= 12。
    黑 且 没负号 -> 0;
    黑 且 LabelDark >= 10 且 LabelDark * 20 > LabelPixels -> 0(高对比度文字);
    黑 且 StatusInk >= 30 -> 2(A);
    黑 且 StatusInk <= 20 且 Edge 238~250 且 LabelCore 140~165 -> 2(B);
    黑 的其他 -> 0;
    不黑 且 AmountCore 38~64 -> 1; 其他 -> 0。

返回: v 0 判不了 / 1 正常 / 2 可疑(和别的检查一样 Ok=1 Suspicious=2 CannotDetermine=0)。

用法
----
    python -I training/amount_color_check.py 图 [图 ...]
    python -u training/amount_color_check.py --scan 目录或@列表 --workers 8 --out x.csv
"""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")      # 必须在 import numpy 之前

import argparse  # noqa: E402
import csv  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

BLACK_MAX = 12           # 金额墨 / 核心色 <= 12 算纯黑(造假都是 0; 真图 #333 = 51)
STATUS_GREY_MIN = 30     # A: 交易成功 2% 分位 >= 30 算 #333(真图 46~55, JPEG 压过 35 起)
STATUS_BLACK_MAX = 20    # B: 交易成功 2% 分位 <= 20 算纯黑
EDGE_LO, EDGE_HI = 238, 250      # 支付宝页面灰底 #F5F5F5 = 245, 造假工具 244 / 246; 整页白 / 调亮过的 > 250
LABEL_LO, LABEL_HI = 140, 165    # 支付宝标签 #999 = 153, 造假工具 150
LABEL_DARK_GREY = 100    # 标签列里灰度 < 100 的中性像素算黑(高对比度文字的黑描边 / 黑底)
HCT_MIN_DARK = 10        # 标签列黑像素 >= 10 个 且 超过标签灰像素的 1/20 -> 高对比度文字, 不判
HCT_RATIO = 20
OK_LO, OK_HI = 38, 64            # 金额核心色在这里算 #333
MIN_DIGIT_H = 20         # 数字高不到 20 像素不判(笔画太细, 核心色量不准)
INK = 200
DARK = 160
NEUTRAL = 40
TEXT_DARK = 110
STATUS_INK_MAX = 80
MIN_CONTRAST = 60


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


def _mode(values):
    """出现最多的值, 并列取小的(np.bincount(...).argmax())"""
    return int(np.bincount(values.ravel(), minlength=256).argmax())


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
        r["reason"] = "没找到 logo / 名字 / 金额 / 交易成功 / 第一行 这样的一摞(不是账单详情这种页面)"
        return r
    nm, am, st = B[amt - 1], B[amt], B[amt + 1]
    r.update(am_a=am[0], am_b=am[1], am_x0=am[2], am_x1=am[3], st_a=st[0], st_b=st[1])

    def dark_text(t):
        a, b, x0, x1 = t
        s_mn = mn[a:b, x0:x1]
        return int(((s_mn < TEXT_DARK) & ((mx[a:b, x0:x1].astype(np.int16) - s_mn) < NEUTRAL)).sum())

    nh, sh = nm[1] - nm[0], st[1] - st[0]
    r["st_ink"] = _pct(np.ascontiguousarray(mn[st[0]:st[1], st[2]:st[3]]), 2)
    if dark_text(nm) * 16 < nh * nh or dark_text(st) * 16 < sh * sh or r["st_ink"] > STATUS_INK_MAX:
        r["reason"] = "名字或交易成功不是深色字(不像支付宝账单详情), 不判"
        return r

    a, b, x0, x1 = am
    pad = max(3, (b - a) // 4)
    ya, yb = max(0, a - pad), min(H, b + pad)
    xa2, xb2 = max(0, x0 - pad), min(W, x1 + pad)
    g = cv2.cvtColor(np.ascontiguousarray(img[ya:yb, xa2:xb2]), cv2.COLOR_BGR2GRAY)
    border = np.concatenate([g[0], g[-1], g[:, 0], g[:, -1]])
    bg = _kth(border, (border.size - 1) // 2)
    lo_ink = _pct(g, 2)
    C = bg - lo_ink
    r["bg"], r["ink"], r["C"] = bg, lo_ink, C
    if C < MIN_CONTRAST:
        r["reason"] = "金额和底色差太小, 不判"
        return r
    v = np.clip(bg - g.astype(np.int32), 0, C)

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
    sel = np.zeros(g.shape, bool)
    for c in digits:
        sel[c[1]:c[1] + c[3], c[0]:c[0] + c[2]] |= lab[c[1]:c[1] + c[3], c[0]:c[0] + c[2]] == c[5]
    dig_px = g[sel]
    r["amt_ink"] = _pct(dig_px, 2)
    inner = g[sel & (v * 4 >= 3 * C)]
    r["amt_core"] = _mode(inner) if inner.size else -1
    if h < MIN_DIGIT_H:
        r["reason"] = f"数字高 {h} 像素 < {MIN_DIGIT_H}, 笔画太细, 颜色量不准, 不判"
        return r

    # 8. 负号
    dset = {c[5] for c in digits}
    xleft = min(c[0] for c in digits)
    minus = False
    for c in cs:
        if c[5] in dset:
            continue
        cx, cy, cw, ch = c[0], c[1], c[2], c[3]
        if cw < 2 * ch or ch * 100 > 30 * h or cw * 100 < 20 * h or cx + cw > xleft:
            continue
        mid2 = 2 * cy + ch                     # 中心 * 2
        if 2 * base - 2 * h * 80 // 100 <= mid2 <= 2 * base - 2 * h * 20 // 100:
            minus = True
            break
    r["minus"] = int(minus)

    # 9. 页面灰底(卡片左边外面)
    ex0 = W * 4 // 1000
    ex1 = max(ex0 + 1, W * 16 // 1000)
    eg = cv2.cvtColor(np.ascontiguousarray(img[nm[0]:st[1], ex0:ex1]), cv2.COLOR_BGR2GRAY)
    r["edge"] = _mode(eg)

    # 10. 标签灰
    lx0, lx1 = W * 3 // 100, W * 22 // 100
    picked = []
    ldark = 0
    for t in B[amt + 2:amt + 5]:
        if t[2] * 100 > 12 * W:
            continue
        blk = np.ascontiguousarray(img[t[0]:t[1], lx0:lx1])
        gg = cv2.cvtColor(blk, cv2.COLOR_BGR2GRAY)
        ch_ = blk.max(axis=2).astype(np.int16) - blk.min(axis=2)
        picked.append(gg[(gg >= 120) & (gg <= 185) & (ch_ < 30)])
        ldark += int(((gg < LABEL_DARK_GREY) & (ch_ < 30)).sum())
    lp = np.concatenate(picked) if picked else np.zeros(0, np.uint8)
    r["label"] = _mode(lp) if lp.size >= 20 else -1
    r["label_n"] = int(lp.size)
    r["label_dark"] = ldark

    ai, ac, si, e, lb = r["amt_ink"], r["amt_core"], r["st_ink"], r["edge"], r["label"]
    black = ai <= BLACK_MAX and 0 <= ac <= BLACK_MAX
    if black:
        if not minus:
            r["reason"] = f"金额纯黑(墨 {ai}), 但前面没有负号(不是支出的账单详情), 不判"
            return r
        if ldark >= HCT_MIN_DARK and ldark * HCT_RATIO > lp.size:
            r["reason"] = (f"金额纯黑(墨 {ai}), 但标签那一列有黑描边或黑底(黑 {ldark} 个, 标签灰 {lp.size} 个), "
                           f"像手机开了高对比度文字, 不判")
            return r
        if si >= STATUS_GREY_MIN:
            r["v"] = 2
            r["reason"] = (f"可疑: 金额是纯黑(墨 {ai}, 核心 {ac}), 下面 交易成功 是深灰({si}); "
                           f"支付宝金额和交易成功是同一个 #333(51)")
            return r
        if si <= STATUS_BLACK_MAX and EDGE_LO <= e <= EDGE_HI and LABEL_LO <= lb <= LABEL_HI:
            r["v"] = 2
            r["reason"] = (f"可疑: 金额和交易成功都是纯黑(墨 {ai} / {si}), 支付宝是 #333(51); "
                           f"页面灰底 {e}、标签灰 {lb} 还是原样(不是整张调过对比度)")
            return r
        r["reason"] = f"金额纯黑(墨 {ai}), 但交易成功 {si} / 页面灰底 {e} / 标签灰 {lb} 对不上, 说不清, 不判"
        return r
    if OK_LO <= ac <= OK_HI:
        r["v"] = 1
        r["reason"] = f"正常: 金额是 #333(核心 {ac}, 墨 {ai})"
        return r
    r["reason"] = f"金额颜色说不清(核心 {ac}, 墨 {ai}), 不判"
    return r


def read_bgr(path):
    import cv2
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


COLS = ["path", "err", "W", "H", "v", "reason", "am_a", "am_b", "am_x0", "am_x1", "st_a", "st_b", "st_ink", "bg", "ink", "C",
        "digit_h", "n_dig", "amt_ink", "amt_core", "minus", "edge", "label", "label_n", "label_dark", "sec"]


def _init_worker():
    import cv2
    cv2.setNumThreads(1)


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
    print(f"images {len(paths)}", flush=True)
    from multiprocessing import Pool
    vs = {0: 0, 1: 0, 2: 0}
    n = err = 0
    t0 = time.time()
    with Pool(a.workers, initializer=_init_worker) as pool, open(a.out, "w", encoding="utf-8-sig", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        for r in pool.imap_unordered(score_one, paths, chunksize=8):
            w.writerow(r)
            n += 1
            if r.get("err"):
                err += 1
                continue
            vs[r["v"]] += 1
    print(f"pages {n} errors {err} ok {vs[1]} suspicious {vs[2]} cannot {vs[0]} minutes {(time.time() - t0) / 60:.1f}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.scan:
        scan(a)
        return
    for p in a.inputs:
        img = read_bgr(p)
        if img is None:
            print("UNREADABLE", p)
            continue
        r = check_bgr(img)
        print(r["W"], r["H"], r["v"], r.get("amt_ink", ""), r.get("amt_core", ""), r.get("st_ink", ""), r.get("minus", ""),
              r.get("edge", ""), r.get("label", ""), r["reason"], p)


if __name__ == "__main__":
    main()
