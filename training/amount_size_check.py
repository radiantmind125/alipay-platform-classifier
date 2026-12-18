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
  偏小 = 金额同时比 (1) 这个分辨率真图的 0 高 Z 矮 >= 2 像素、并且 >= 4%;
                    (2) 按本页 名字底到交易成功底 D 折算, 也比真图矮 >= 4%(苹果改小字体时 D 也小, 不判)。
  偏大 = 0 比 Z 高 >= 3 像素、并且 >= 4%, 而且 D 在真图 Dm 的 98%~102%(苹果更大字体时名字、交易成功也大, D 也大, 不判)。
只量金额里的 0: 0 上下都是圆的, 比 1 / 4 / 7 高 2 像素左右(1272x2800: 0 是 78, 没有 0 的金额量出来 76)。
负号颜色不用尺寸表: 支付宝负号和数字同一个颜色 #333(本机 2.3 万张真图负号最多比数字深 7, JPEG 质量 40、缩到一半也一样),
1223 负号比数字深 24。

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
   负号芯 = 它芯像素的下中位数。数字芯在 38~64(#333) 且 负号芯 + 12 <= 数字芯 -> 可疑(不看尺寸表)。
7. 分辨率不在表里, 字号不判。logo 要在表里标准大小 Lm 的 98%~102%(圆形银行 logo 正好填满框), 不然不判。
8. 0: 数字块外接框里, 不是这个块的像素做 4 连通块, 不碰框边的是洞; 正好一个洞, 洞高 * 2 >= 块高,
   |洞上沿 * 2 + 洞高 - 块高| * 100 <= 16 * 块高(洞在正中), 块宽在块高的 50%~80%。h0 = 0 的高的下中位数; 没有 0 不判。
9. 偏小 = h0 + 2 <= Z 且 h0 * 100 <= 96 * Z 且 h0 * Dm * 100 <= 96 * Z * D;
   偏大 = h0 >= Z + 3 且 h0 * 100 >= 104 * Z 且 |D - Dm| * 100 <= 2 * Dm。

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

SMALL_PX = 2        # 0 比真图矮 >= 2 像素
SMALL_PCT = 96      # 并且 h0 * 100 <= 96 * Z
REL_PCT = 96        # 按 D 折算也矮 >= 4%: h0 * Dm * 100 <= 96 * Z * D
BIG_PX = 3          # 0 比真图高 >= 3 像素
BIG_PCT = 104       # 并且 h0 * 100 >= 104 * Z
STACK_TOL_PCT = 2   # 判偏大时 D 要在 Dm 的 98%~102%
LOGO_TOL_PCT = 2    # logo 要在标准大小的 98%~102%
MINUS_DARKER = 12   # 负号芯 + 12 <= 数字芯 判可疑
MINUS_MIN_H = 4     # 负号高 >= 4 像素才量颜色
CORE_LO = 38        # 数字芯在 38~64(#333 = 51)才看负号
CORE_HI = 64
INK = 200
DARK = 160
NEUTRAL = 40
TEXT_DARK = 110
STATUS_INK_MAX = 80
MIN_CONTRAST = 60

# (W, H) -> (Z 真图金额里 0 的高, Lm 标准 logo 大小, Dm 名字底到交易成功底)。
# 暂定: 本机 11 月页面量的(只为了把代码跑通), 服务器普查后整张表重算再定。
TABLE = {
    (1272, 2800): (78, 136, 237),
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
    if "mi_core" in r and CORE_LO <= dig_core <= CORE_HI and r["mi_core"] + MINUS_DARKER <= dig_core:
        r["v"] = 2
        r["reason"] = (f"可疑: 负号比数字深, 负号笔画灰度 {r['mi_core']}, 数字 {dig_core}"
                       f"(支付宝负号和数字是同一个颜色 #333, 深 >= {MINUS_DARKER} 判可疑)")
        return r

    # 7. 尺寸表 + logo
    ent = table.get((W, H))
    if ent is None:
        r["reason"] = f"{W}x{H} 不在真图尺寸表里, 字号不判"
        return r
    Z, Lm, Dm = ent
    r["Z"], r["Lm"], r["Dm"] = Z, Lm, Dm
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
    small = h0 + SMALL_PX <= Z and h0 * 100 <= SMALL_PCT * Z
    rel = h0 * Dm * 100 <= REL_PCT * Z * D
    big = h0 >= Z + BIG_PX and h0 * 100 >= BIG_PCT * Z
    stack_ok = abs(D - Dm) * 100 <= STACK_TOL_PCT * Dm
    if small and rel:
        r["v"] = 2
        r["reason"] = (f"可疑: 金额字号偏小, 金额里 0 高 {h0} 像素, 这个尺寸({W}x{H})的真图是 {Z} 像素"
                       f"(logo {L} 是标准大小, 名字底到交易成功底 {D} 像素, 真图常见 {Dm})")
    elif big and stack_ok:
        r["v"] = 2
        r["reason"] = (f"可疑: 金额字号偏大, 金额里 0 高 {h0} 像素, 这个尺寸({W}x{H})的真图是 {Z} 像素"
                       f"(logo {L} 是标准大小, 名字底到交易成功底 {D} 像素, 真图常见 {Dm})")
    else:
        r["v"] = 1
        r["reason"] = f"正常: 金额里 0 高 {h0} 像素, 这个尺寸({W}x{H})的真图是 {Z} 像素"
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
    ap.add_argument("--table", help="只为了和 C# 逐张比: W,H,Z,L,D 一行一个尺寸(有表头), 代替 TABLE")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    table = None
    if a.table:
        table = {}
        with open(a.table, encoding="utf-8-sig") as f:
            for line in f.read().splitlines()[1:]:
                p = line.strip().split(",")
                if len(p) >= 5:
                    table[(int(p[0]), int(p[1]))] = (int(p[2]), int(p[3]), int(p[4]))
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
            f.write("path,err,W,H,v,reason,found,Z,Lm,Dm,L,D,n0,h0,dig_core,mi_h,mi_core\n")
            for p, err, r in res:
                r = r or {}
                f.write(",".join([_csv(p), _csv(err), str(r.get("W", 0)), str(r.get("H", 0)), str(r.get("v", 0)),
                                  _csv(r.get("reason", ""))] +
                                 [str(r.get(k, "")) for k in ("found", "Z", "Lm", "Dm", "L", "D", "n0", "h0", "dig_core", "mi_h", "mi_core")]) + "\n")
        print("csv ->", a.out)


if __name__ == "__main__":
    main()
