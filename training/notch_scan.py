r"""账单详情页 "标签  请选择 >" 下面 "为您推荐" 气泡的小尖角, 离上面 请选择 多远 —— Python 量法 + 服务器普查。

经理 2026-12-04: 国王支付(玄武)发现进财那批新假图(安卓 账单详情 转账页): "你看下面的箭头, 真图箭头是很靠近上面的字,
假图与上面的字有距离", 经理转过来 "按照他划线的位置检测下"。
"下面的箭头" 就是 账单管理 里 "标签  请选择 >" 下面那个浅灰气泡(为您推荐  转账红包 +)顶上朝上的小三角,
不是 111(ArrowGapCheck)量的 请选择 和 > 之间横着的间距。

经理发的原图(1200x2608, 凯(*凯) -300.00, 2026-12-03 17:21):
    请选择 字底 -> 尖角顶  15 像素 (0.0125 个页面宽)
    同样宽的真图(1200x2664 / 1200x2640 / 1206x2622)  8 / 9 / 8 像素
    尖角一样大(37 像素高, 每行宽 2 像素, 45 度), 整个气泡往下挪了 6~7 像素。
本机 11 月真图 230 张(有气泡的): 苹果 最大 0.0083 个页面宽, 安卓 最大 0.0097。
10-14 那张假图(f2.png, 苹果 1179 宽)也是 0.0119, 说明造假工具 10 月就这样。
★ 不是假图特征的(看过): 尖角和气泡之间一行白(真图 231 张里 94 张也有)、JPEG 里的 DRI 段(真图也有)、EXIF 软件名(真假一样)。

量法
----
1. 用 arrow_scan.find_rows 找 "灰字 + 灰色 > 箭头" 的行(账单管理那几行), 每行往下看 3 个行高以内有没有气泡。
2. 底色 bg: 字下面紧挨着两行的中位数(白卡片 255 左右)。
3. 气泡顶: 字左边(不会碰到尖角的地方)一段列的平均灰度, 往下第一次比 bg 暗 2.5 以上并连着 3 行 -> 气泡;
   气泡颜色 bl = 往下几行的中位数, 对比 c = bg - bl 要在 3~25 之间(真图 bg 255, 气泡 247~248, c 7~8)。
4. 尖角: 字底到气泡顶之间(压着气泡边的那一行不要), 先 3x3 模糊, 每行找包住尖角中心、比 (bg + 气泡色)/2 暗的那一段,
   左右两个边各自在两个像素之间插值, 宽 = 右边 - 左边(亚像素)。
   尖角是 45 度三角形, 宽度每行加 2 像素: 从底往上跳过最多 3 行窄的(尖角和气泡之间那一行白), 取宽度在
   底宽 20%~90% 的那一段, 直线拟合 宽 = s * (y - 顶)(去掉残差最大的 20% 再拟合一次),
   往上推到宽 = 0 的地方就是尖角顶(亚像素, 不受最尖那几行太淡、量不到的影响)。
   要求: 斜率 s 在 1.4~2.8(每行加的宽), 拟合残差小, 尖角在字的下面(中心在 请选择 范围里)。
5. 字底: 请选择 那几列里, 比 (字灰 + bg) / 2 还深的像素 >= 2 个的最后一行; 间距 gap = 尖角顶 - (字底 + 1)。
6. 记 gap / 页面宽(支付宝这块按页面宽等比例画, 同 111 第二条)、gap / 尖角高、gap / 行高, 还有气泡顶离字底多远。

   ★ 尖角的宽不能按面积(sum((bg - 灰度) / c))算: 气泡和白底只差 7 个灰度, JPEG 8x8 块整体偏 1 个灰度,
     170 列加起来就差 24 像素。改成 3x3 模糊后每行找包住尖角中心的那段, 左右边各自插值(亚像素)。

本机实测(2026-12-04, 这个量法)
--------------------------------
    11 月真图(本机随机 800 张白图里 有气泡的 229 张)   苹果 112 张 0.0034~0.0087, 安卓 117 张 0.0047~0.0097(720 宽 7 像素)
    经理发的假图 1200x2608                           0.0124;  JPEG 95~40、缩 0.75 / 0.6 / 0.5(再 JPEG 75)  0.0119~0.0133
    TG 里那 6 张假图(589 宽, 压过)                   0.0123~0.0135
    10-14 假图 f2.png                                0.0119;  变体 0.0111~0.0128
    1014 true.png(苹果真图)                         0.0043;  变体 0.0036~0.0051
    新假图上 111(请选择 和 > 横着的间距)是正常的(gap/W 0.0283), 造假工具把那条改好了, 只剩尖角这里不对。
  本机分得开, 但只差 1~2 个像素(0.0097 对 0.0111), 门槛要等服务器全部白图的真图分布定。

这个文件现在只做 量 + 普查, 不判。

用法
----
    单张:   python training/notch_scan.py 图1 图2 ...
    普查:   python -u training/notch_scan.py --scan F:/download2/OtherImages --seed 1204 --workers 16 --max-minutes 90 ^
                --out E:/_move_logs/notch_1204/notch.csv --crops E:/_move_logs/notch_1204/crops --originals E:/_move_logs/notch_1204/orig
"""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")      # 必须在 import numpy 之前

import argparse  # noqa: E402
import collections  # noqa: E402
import csv  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arrow_scan import IOS_RES, find_rows, read_image  # noqa: E402

cv2.setNumThreads(1)
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
UPLOAD_DAY = re.compile(r"_(20\d{6})\d{6}\.")

# 普查报表里数一数各条线以上有多少页(还没定门槛)
GAP_W_LINES = (0.0090, 0.0095, 0.0100, 0.0105, 0.0110, 0.0115, 0.0120)
CROP_GAP_W = 0.0095         # gap / 页面宽 >= 这个的全部存小图(真图本机最大 0.0097, 假图 0.0119~0.0125)
ORIG_GAP_W = 0.0105         # >= 这个的存整页原图(最多 --max-originals 张, 大的优先)


def _bubble_below(g, r, W, H):
    """r = find_rows 的一行。下面有 为您推荐 气泡和尖角就返回量到的数, 没有返回 (None, 原因)。"""
    h = r["h"]
    y0 = r["y"]
    tb_run = y0 + h - 1                              # 这一行墨迹(字和箭头)的最后一行
    xl, xr = r["text_left"], r["text_right"]
    xa = r["arrow_left"] + r["arrow_w"] - 1
    y_end = min(H, tb_run + 1 + int(3 * h))
    if y_end - tb_run < h:
        return None, "下面没有地方"
    # 底色: 字下面紧挨着的两行
    cols = slice(max(0, xl - h), min(W, xa + 3))
    bg = float(np.median(g[tb_run + 1:tb_run + 3, cols]))
    if bg < 235:
        return None, "字下面不是白底"
    # 气泡顶: 字左边 3h ~ 0.5h 那段列(尖角碰不到)
    bx0, bx1 = max(0, xl - 3 * h), max(1, xl - h // 2)
    if bx1 - bx0 < h:
        return None, "字左边太窄"
    m = g[tb_run + 1:y_end, bx0:bx1].mean(axis=1)
    k = next((i for i in range(len(m) - 3) if all(m[i + d] < bg - 2.5 for d in range(4))), None)
    if k is None:
        return None, "下面没有气泡"
    bl = float(np.median(m[k + 2:k + 2 + max(3, h // 3)]))
    c = bg - bl
    if not (3 <= c <= 25):
        return None, f"气泡颜色不对(差 {c:.1f})"
    mid = bg - c / 2
    # 坐标: 第 y 行占 [y, y+1), 行中心 y + 0.5。下面 body / apex / 字底 都用这个连续坐标。
    # 亚像素气泡顶: 平均灰度穿过 mid 的位置(两行中心之间插值)
    if k > 0 and m[k - 1] > mid >= m[k]:
        cross = (k - 1) + (m[k - 1] - mid) / (m[k - 1] - m[k])
    else:
        j = k
        while j < len(m) - 1 and m[j] > mid:
            j += 1
        cross = j - 0.5
    body = tb_run + 1 + cross + 0.5
    # 尖角: 字的那一段列。只用整行都在气泡顶上面的行(压着气泡边的那行不要)。
    # ★ 不能按面积(sum((bg - 灰度) / c))算宽: 气泡和白底只差 7 个灰度, JPEG 一个 8x8 块整体偏 1 个灰度,
    #   170 列加起来宽就差 24 像素(压成 q40 / q60 以后拟合全乱)。改成: 先 3x3 模糊去噪, 每行找包住尖角中心、
    #   比 (bg + 气泡色)/2 暗的那一段, 左右两个边各自在两个像素之间插值(亚像素), 宽 = 右边 - 左边。
    last = tb_run + 1 + int(np.floor(cross - 0.5))
    tx0, tx1 = max(0, xl - h), min(W, xa + 3)
    if last - tb_run < 6:
        return None, "字和气泡之间太窄"
    y_a, y_b = max(0, tb_run - 1), min(H, last + 2)          # 多拿上下各一行给模糊用
    sm = cv2.GaussianBlur(g[y_a:y_b, tx0:tx1], (3, 3), 0)[tb_run + 1 - y_a:last + 1 - y_a]
    dark = sm < mid
    # 尖角中心: 最下面 4 行里最宽的那一段的中点
    def runs_of(row):
        idx = np.flatnonzero(np.diff(np.concatenate(([0], row.view(np.int8), [0]))))
        return list(zip(idx[::2], idx[1::2] - 1))
    base = []
    for i in range(len(dark) - 1, max(-1, len(dark) - 5), -1):
        base += [(e - s0 + 1, s0, e) for s0, e in runs_of(dark[i])]
    if not base:
        return None, "气泡上面没有尖角"
    bw, bs, be = max(base)
    if bw < 0.8 * h:
        return None, "气泡上面没有尖角"
    cxi = (bs + be) / 2

    def width(i):
        """第 i 行: 包住 cxi 的那段暗的, 亚像素宽; 没有返回 0。
        像素 x 的中心在 x + 0.5; 左边 = 第 s0-1 和 s0 个像素中心之间穿过 mid 的位置, 右边同理。"""
        row = sm[i]
        for s0, e in runs_of(dark[i]):
            if s0 - 1 <= cxi <= e + 1:
                lft = float(s0) if s0 == 0 else (s0 - 0.5) + (row[s0 - 1] - mid) / max(row[s0 - 1] - row[s0], 1e-6)
                rgt = float(e + 1) if e == len(row) - 1 else (e + 0.5) + (mid - row[e]) / max(row[e + 1] - row[e], 1e-6)
                return max(0.0, rgt - lft)
        return 0.0

    wid = np.array([width(i) for i in range(len(dark))])
    wmax = float(wid[-6:].max())
    # 从底往上: 先跳过气泡边上最多 3 行窄的(尖角和气泡之间那一行白), 再跳过 > 90% 底宽的, 收 20%~90% 的连续行
    i = len(wid) - 1
    skip = 0
    while i >= 0 and wid[i] < 0.2 * wmax and skip < 3:
        i -= 1
        skip += 1
    while i >= 0 and wid[i] > 0.9 * wmax:
        i -= 1
    ys, ws = [], []
    while i >= 0 and wid[i] >= 0.2 * wmax:
        ys.append(tb_run + 1 + i)
        ws.append(float(wid[i]))
        i -= 1
    if len(ys) < 4:
        return None, "尖角太矮, 量不了"
    ys = np.array(ys, float) + 0.5                     # 行中心
    ws = np.array(ws, float)
    s, a = np.polyfit(ys, ws, 1)
    # 去掉残差最大的 20% 再拟合一次(个别行被噪点多算一两个像素)
    keep = np.argsort(np.abs(ws - (s * ys + a)))[:max(4, int(np.ceil(0.8 * len(ys))))]
    s, a = np.polyfit(ys[keep], ws[keep], 1)
    if not (1.4 <= s <= 2.8):
        return None, f"不像 45 度尖角(每行加宽 {s:.2f})"
    resid = float(np.abs(ws[keep] - (s * ys[keep] + a)).max())
    if resid > max(2.0, 0.08 * wmax):
        return None, f"尖角边不直(残差 {resid:.1f})"
    apex = -a / s                                    # 宽 = 0 的地方 = 尖角顶
    cx = tx0 + cxi + 0.5
    if not (xl <= cx <= xr):
        return None, "尖角不在字下面"
    # 字底: 请选择 那几列里 比 (字灰 + bg)/2 还深的像素 >= 2 个的最后一行, 它的下边 = 字底
    tmid = (r["text_gray"] + bg) / 2
    ink = (g[y0:min(H, tb_run + 4), xl:xr + 1] < tmid).sum(axis=1)
    rows_ink = np.flatnonzero(ink >= 2)
    if not len(rows_ink):
        return None, "字底量不到"
    tb = y0 + int(rows_ink[-1])
    gap = apex - (tb + 1)
    notch_h = body - apex
    if gap < -1:
        return None, "尖角顶在字底上面"
    return {"y": y0, "h": h, "text_left": xl, "text_right": xr, "arrow_right": xa, "tb": tb, "apex": round(apex, 2),
            "body": round(body, 2), "gap": round(gap, 2), "notch_h": round(notch_h, 2), "slope": round(s, 3),
            "resid": round(resid, 2), "bg": round(bg, 1), "bubble": round(bl, 1), "cx_rel": round((cx - xl) / max(1, xr - xl), 3),
            "ar_gap": r["gap"], "ar_h": r["arrow_h"]}, ""


def measure_img(bgr, path=""):
    """返回一行结果: found 1 = 量到了; 0 = 没量(why 写原因)。"""
    H, W = bgr.shape[:2]
    out = {"path": path, "W": W, "H": H, "ios": int((W, H) in IOS_RES), "found": 0, "why": ""}
    if W < 500 or H < 1.5 * W:
        out["why"] = "不是手机竖屏图"
        return out
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    rows = find_rows(bgr)
    if not rows:
        out["why"] = "没有 灰字 + > 的行"
        return out
    got, whys = [], []
    for r in rows:
        res, why = _bubble_below(g, r, W, H)
        if res:
            got.append(res)
        else:
            whys.append(why)
    if not got:
        # 有气泡但没量成的原因优先报(比 "下面没有气泡" 有用)
        pri = [w for w in whys if w not in ("下面没有气泡", "字下面不是白底", "下面没有地方")]
        out["why"] = (pri or whys or ["?"])[-1]
        return out
    res = got[-1] if len(got) == 1 else min(got, key=lambda x: x["resid"])
    out.update(res)
    out["n_cand"] = len(got)
    out["found"] = 1
    out["gap_w"] = round(res["gap"] / W, 5)
    out["gap_nh"] = round(res["gap"] / res["notch_h"], 4) if res["notch_h"] > 0 else ""
    out["gap_h"] = round(res["gap"] / res["h"], 4)
    out["body_w"] = round((res["body"] - (res["tb"] + 1)) / W, 5)
    out["nh_w"] = round(res["notch_h"] / W, 5)
    out["ar_gw"] = round(res["ar_gap"] / W, 5)
    out["ar_r"] = round(res["ar_gap"] / res["ar_h"], 4) if res["ar_h"] else ""
    return out


COLS = ["path", "W", "H", "ios", "found", "why", "gap_w", "gap", "gap_nh", "gap_h", "body_w", "nh_w", "notch_h", "slope", "resid",
        "bg", "bubble", "cx_rel", "tb", "apex", "body", "y", "h", "text_left", "text_right", "arrow_right", "ar_gap", "ar_h", "ar_gw",
        "ar_r", "n_cand"]

_CROPS = ""
_ORIG = ""


def _init(crops, orig):
    global _CROPS, _ORIG
    _CROPS, _ORIG = crops, orig
    cv2.setNumThreads(1)


def _crop(bgr, r):
    h = int(r["h"])
    W, H = bgr.shape[1], bgr.shape[0]
    x0 = max(0, int(r["text_left"]) - 3 * h)
    x1 = min(W, int(r["arrow_right"]) + h)
    y0 = max(0, int(r["y"]) - h // 2)
    y1 = min(H, int(float(r["body"])) + h)
    c = bgr[y0:y1, x0:x1].copy()
    # 左边画两道: 红 = 字底, 绿 = 尖角顶
    for yy, col in ((int(r["tb"]) + 1, (0, 0, 255)), (int(round(float(r["apex"]))), (0, 170, 0))):
        if 0 <= yy - y0 < c.shape[0]:
            c[yy - y0, :max(4, h // 3)] = col
    return c


def score_one(p):
    try:
        bgr = read_image(p)
        if bgr is None:
            return {"path": p, "found": 0, "why": "读不了"}
        r = measure_img(bgr, p)
    except Exception as e:  # noqa: BLE001
        return {"path": p, "found": 0, "why": "出错 " + repr(e)[:150]}
    if r["found"] and _CROPS:
        hsh = sum(map(ord, os.path.basename(p)))
        tag = ""
        if r["gap_w"] >= CROP_GAP_W:
            tag = "HI"
        elif hsh % 400 == 0:
            tag = "SAMPLE"
        if tag:
            d = os.path.join(_CROPS, tag)
            os.makedirs(d, exist_ok=True)
            name = f"{r['gap_w']:.4f}_{r['W']}x{r['H']}_{os.path.splitext(os.path.basename(p))[0]}.png"
            cv2.imencode(".png", _crop(bgr, r))[1].tofile(os.path.join(d, name))
    return r


def _inputs(items):
    paths = []
    for a in items:
        if os.path.isdir(a):
            for dp, _d, fs in os.walk(a):
                paths += [os.path.join(dp, f) for f in fs if os.path.splitext(f)[1].lower() in EXTS]
        else:
            paths.append(a)
    paths.sort()
    return paths


def _pct(v, ps):
    return " ".join(f"{x:.4f}" for x in np.percentile(np.array(v), ps))


def report(rows, a, n_pages, whys):
    ok = [r for r in rows if r.get("found") == 1]
    print(f"\npages {n_pages:,}   measured (标签 row + bubble + notch) {len(ok):,}")
    # 气泡颜色不对(差 xx) 这种按前缀合起来数
    merged = collections.Counter()
    for k, v in whys.items():
        merged[k.split("(")[0]] += v
    for k, v in merged.most_common(20):
        print(f"  not measured  {v:8,}  {k}")
    if not ok:
        return
    # 和 111(请选择 和 > 横着的间距)对一下: 111 第二条 gap/W < 0.0175 是老造假工具
    print("\n  cross with 111 (> arrow gap / W < 0.0175 = old fake tool):  notch gap_w band -> pages, of which 111 < 0.0175")
    for lo, hi in ((0, 0.0090), (0.0090, 0.0100), (0.0100, 0.0110), (0.0110, 0.0120), (0.0120, 1)):
        sel = [r for r in ok if lo <= float(r["gap_w"]) < hi]
        k = sum(1 for r in sel if r.get("ar_gw") not in ("", None) and float(r["ar_gw"]) < 0.0175)
        print(f"    {lo:.4f}-{hi:.4f}  {len(sel):8,}  {k:6,}")
    for kind, sel in (("iphone", lambda r: r["ios"] == 1), ("other", lambda r: r["ios"] != 1)):
        rs = [r for r in ok if sel(r)]
        if not rs:
            continue
        print(f"\n  {kind}: {len(rs):,}")
        for k in ("gap_w", "gap_nh", "gap_h", "body_w", "nh_w", "slope"):
            v = [float(r[k]) for r in rs if r.get(k) not in ("", None)]
            print(f"    {k:7s} min/p1/p5/p50/p95/p99/p99.9/max  " + _pct(v, [0, 1, 5, 50, 95, 99, 99.9, 100]))
        v = np.array([float(r["gap_w"]) for r in rs])
        print("    gap_w >= " + "  ".join(f"{t:.4f}: {int((v >= t).sum())}" for t in GAP_W_LINES))
    v = np.array([float(r["gap_w"]) for r in ok])
    print("\n  gap_w histogram (step 0.0005):")
    for b in np.arange(0.0, 0.0300, 0.0005):
        n = int(((v >= b) & (v < b + 0.0005)).sum())
        if n:
            print(f"    {b:.4f}-{b + 0.0005:.4f}  {n:8,}")
    print(f"    >= 0.0300  {int((v >= 0.03).sum()):8,}")
    by = collections.defaultdict(list)
    for r in ok:
        by[f"{r['W']}x{r['H']}"].append(float(r["gap_w"]))
    print("\n  by resolution (pages, gap_w p50 / p99 / max, >= 0.0100, >= 0.0110):")
    for k, vv in sorted(by.items(), key=lambda kv: -len(kv[1]))[:30]:
        x = np.array(vv)
        print(f"    {k:<12}{len(x):>7,}   {np.median(x):.4f} / {np.percentile(x, 99):.4f} / {x.max():.4f}   "
              f"{int((x >= 0.01).sum()):>4} {int((x >= 0.011).sum()):>4}")
    days = collections.defaultdict(list)
    for r in ok:
        m = UPLOAD_DAY.search(os.path.basename(r["path"]))
        days[m.group(1) if m else "?"].append(float(r["gap_w"]))
    print("\n  by upload day (pages, >= 0.0100, >= 0.0110):")
    for d in sorted(days):
        x = np.array(days[d])
        print(f"    {d}  {len(x):>7,}  {int((x >= 0.01).sum()):>5}  {int((x >= 0.011).sum()):>5}")
    top = sorted(ok, key=lambda r: -float(r["gap_w"]))
    print("\n  top 80 by gap_w (gap_w, gap px, gap/notch, notch_h px, body_w, 111 gap/W, 111 R, size, file):")
    for r in top[:80]:
        print(f"    {float(r['gap_w']):.4f}  {float(r['gap']):6.2f}  {r['gap_nh']}  {float(r['notch_h']):5.1f}  {r['body_w']}  "
              f"{r['ar_gw']}  {r['ar_r']}  {r['W']}x{r['H']}  {os.path.basename(r['path'])}")
    if a.originals:
        os.makedirs(a.originals, exist_ok=True)
        n = 0
        for i, r in enumerate([r for r in top if float(r["gap_w"]) >= ORIG_GAP_W][:a.max_originals], 1):
            try:
                shutil.copy2(r["path"], os.path.join(a.originals, f"{i:03d}_{float(r['gap_w']):.4f}_" + os.path.basename(r["path"])))
                n += 1
            except OSError:
                pass
        print(f"\n  originals copied {n} (gap_w >= {ORIG_GAP_W}, largest first, at most {a.max_originals}) -> {a.originals}")


def scan(a):
    paths = _inputs(a.inputs)
    n_all = len(paths)
    if a.since:
        paths = [p for p in paths if (UPLOAD_DAY.search(os.path.basename(p)) or [None, ""])[1] >= a.since]
    rng = random.Random(a.seed)
    rng.shuffle(paths)
    if a.sample:
        paths = paths[:a.sample]
    print(f"images found {n_all:,}, since {a.since or '-'}: {len(paths):,} to check (random order, seed {a.seed})", flush=True)
    from multiprocessing import Pool
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    if a.crops:
        os.makedirs(a.crops, exist_ok=True)
    t0 = time.time()
    rows = []
    whys = collections.Counter()
    n = hi = 0
    stopped = False
    block = max(256, a.workers * 64)
    with Pool(a.workers, initializer=_init, initargs=(a.crops, "")) as pool, \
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
                if r.get("found") == 1:
                    # 内存里只留量到的页(服务器 90 万张, 全留太占内存)
                    rows.append({k: r.get(k) for k in ("path", "W", "H", "ios", "found", "gap_w", "gap", "gap_nh", "gap_h",
                                                       "body_w", "nh_w", "notch_h", "slope", "ar_gw", "ar_r")})
                    hi += r["gap_w"] >= 0.011
                else:
                    whys[r.get("why") or "?"] += 1
            fo.flush()
            el = time.time() - t0
            print(f"{n:,} / {len(paths):,}  {n / max(el, 1e-9):.1f} pages/s  measured {len(rows):,}  gap_w>=0.011 {hi:,}", flush=True)
    print(f"\npages {n:,}" + ("  STOPPED BY --max-minutes" if stopped else ""))
    report(rows, a, n, whys)
    print(f"NOTCH_SCAN_DONE pages={n} minutes={(time.time() - t0) / 60:.1f}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="标签 请选择 下面 为您推荐 气泡尖角 离字多远")
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--since", default="")
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1204)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-minutes", type=float, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--crops", default="")
    ap.add_argument("--originals", default="")
    ap.add_argument("--max-originals", type=int, default=150)
    a = ap.parse_args()
    if a.scan:
        if not a.out:
            ap.error("--scan 要 --out")
        scan(a)
        return
    for p in a.inputs:
        bgr = read_image(p)
        if bgr is None:
            print("UNREADABLE", p)
            continue
        r = measure_img(bgr, p)
        if r["found"]:
            print(f"{os.path.basename(p)}  {r['W']}x{r['H']}  gap {r['gap']:.2f} px  gap/W {r['gap_w']:.4f}  gap/尖角高 {r['gap_nh']}  "
                  f"尖角高 {r['notch_h']:.1f}  斜率 {r['slope']}  气泡顶/W {r['body_w']}  111 gap/W {r['ar_gw']}")
        else:
            print(f"{os.path.basename(p)}  {r['W']}x{r['H']}  没量: {r['why']}")


if __name__ == "__main__":
    main()
