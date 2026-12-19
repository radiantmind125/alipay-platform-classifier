r"""转账凭证 白卡片上的 支付宝 水印, 比字糊太多 —— Python 量法 + 服务器普查。

经理 2026-12-18(1220): 国王支付 WG 早上发的假图 CH2133593744417665024(转账凭证 卡片图 630x978, 500.00 李怀林 / 马万银),
"假图的水印很模糊", "你用我上次发你的工具 能轻易看出来"; 真图(1080x2400 华为原图)水印清楚。

真图: 白卡片(255)上铺满 支付宝 ALIPAY 水印格子(250, 只比底色暗 5), 正方形格子, 边是硬的。
假图: 格子还在, 样子也对, 但水印糊成一团(ALIPAY 看不清), 字却是清楚的。

难点: 水印只差 5 个灰度, 真图被转发压缩(JPEG)以后水印也会变脏, 直接看直方图(平台)不行 ——
真图缩小 + 压缩以后平台一样没了。所以这样量:
  1. 找格子: 卡片上把浅灰层(底色 - 灰度, 0~8)缩到 400 宽, 自相关找横竖两个周期(要正方), 再回原图细化周期。
  2. 叠格子: 卡片上每个像素按周期折回一个格子里取平均 -> 平均格子。压缩噪声、块效应被几十个格子平均掉了,
     剩下的就是水印本来的样子(真图转发压缩过也还看得出 支付宝 ALIPAY; 假图本来就是糊的, 平均了也糊)。
  3. 平均格子要像支付宝水印: 跟内嵌的参考格子(23 张清楚的真图叠出来, 96x96)环形对齐相关 >= CORR_MIN。
  4. 水印边宽 = 平均格子的(高分位 - 低分位) / 梯度高分位, 像素。
     字边宽   = 卡片上深色字的(底色 - 字芯) / 字边上梯度高分位, 像素。
     两个比: 真图不管怎么转发缩放压缩, 水印和字一起变糊, 比值变化不大; 假图水印比字糊得多。

单张:   python training/wm_blur_scan.py 图1 图2 ...
普查:   python -u training/wm_blur_scan.py F:/download2/OtherImages --scan --seed 1220 --workers 16 --max-minutes 150 ^
            --out E:/_move_logs/wm_1220/wm.csv --tiles E:/_move_logs/wm_1220/tiles --originals E:/_move_logs/wm_1220/orig
"""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")      # 必须在 import numpy 之前

import argparse  # noqa: E402
import base64  # noqa: E402
import collections  # noqa: E402
import csv  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arrow_scan import read_image  # noqa: E402

cv2.setNumThreads(1)
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
UPLOAD_DAY = re.compile(r"_(20\d{6})\d{6}\.")
VERDICT = {0: "CannotDetermine", 1: "Ok", 2: "Suspicious"}

# ---- 找卡片 / 格子
BRIGHT_MIN = 0.15        # 灰度 >= 240 的占比
CARD_MIN = 0.15          # 白卡片(底色附近、离字远)占整图
LIGHT_MIN = 0.02         # 卡片上 底色-8 ~ 底色-2 的浅灰占比(水印)
DS_W = 200               # 找格子时缩到这个宽
AC_MIN = 0.35            # 横竖两个周期的自相关峰都要 >= 它
PER_LO, PER_HI = 0.10, 0.45   # 周期 / 缩小后的宽
SQUARE_TOL = 0.03        # |竖周期 / 横周期 - 1|
MIN_TILES = 6.0          # 平均格子每格平均叠了几次
MIN_PERIOD = 40.0        # 周期(像素)小于它: 图太小, 不判
# ---- 平均格子
NREF = 96
REF_SIGMAS = (0.0, 1.0, 2.0, 3.0)
CORR_MIN = 0.85          # 平均格子和参考格子的相关(像不像支付宝水印)
AMP_MIN = 3.0            # 平均格子 水印深浅(高分位 - 低分位)
# ---- 判法(暂定, 普查后定)
RATIO_SUSP = 2.7         # 水印边宽 / 字边宽 >= 它判可疑
EW_SUSP = 4.5            # 而且 水印边宽(像素) >= 它
RATIO_OK = 1.8           # 比值 <= 它判真

# 参考格子: 23 张清楚的真图(导出图 360 格 + 原尺寸截图)的平均格子, 环形对齐后平均, 缩到 96x96, 0~255(255 = 水印最深), PNG
REF_PNG_B64 = (
    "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"
    "j2e0zTnh8+b031528Wbx2DsSyy4LRta067+Ge5MaLXyf/sV5SbHJmu5xEPXXpjajPrdY194wmBeb5jUT7ogRnY/u8/yxovXhNENb"
    "p1/5zqjzkns7leGJO2rE2+n7uDuphC+r7rZ+3sD3uTahR3xYYQf/LfCDsSsuvHj2IlDmtXs516RVPjhy7qHBNdnjW8i4d3u+kbPT"
    "euTlNQVmqS5Ut6BSk50qfLfV3llTV1XLZ9fWXYo9YaeVHcX2BpJzTuTScyd+lFdOwmib+Mn2y0cv7rgu0LHkZbwRsv6s/cxdeYKj"
    "2CSpCiByYhscTtDaJIB3QI9b4x4Pyt95A+G9+UeyG4gmmmsICm+0TK0r5F102qd/33gLCKPCF49phRIrqNgXJhFofesIR9BcHTGp"
    "ZvvE9QXNNZFY9UAoxE5vWHTCAPTk5BkNBPd9+dj+80Q4sHYJuajOIBXbAyABw5cO0fKyLn+10Ca86NGx4A/R2KEPiG4KoNpvHTu4"
    "6yb/duTKw6sMCAPnbS6UTsTB+wEXEOVWLWzh5D4SupZMr5eU1isrMyKqf4Dx0s2yXYYyKShS4zau+gcvJFoQpPLIXbWZcG44UVID"
    "QOrTM4V/bODxDa2frL5lFxoblvDhoNytDQYzrxYJkIOXps8/jZKd07RbBgWupXLpEp354X3iYa24NR/aXmjHP6vx7mfOL7zabkPS"
    "c/mlZtHBLzxy67idFOMxjss5i3NaeuBLU0OJRcBXMSlmZx44ZV9P6BzY3CCugs0yLzULQ+vmVstD/wdDyXadBynrVQAAAABJRU5E"
    "rkJggg=="
)


def _ref_tiles():
    u = cv2.imdecode(np.frombuffer(base64.b64decode(REF_PNG_B64), np.uint8), cv2.IMREAD_GRAYSCALE).astype(np.float64)
    out = []
    for s in REF_SIGMAS:
        r = _blur_wrap(u, s) if s > 0 else u
        out.append(_unit(r))
    return out


def _blur_wrap(t, s):
    """格子是循环的: 拼 3x3 再高斯模糊, 取中间。"""
    n = t.shape[0]
    k = int(2 * math.ceil(3 * s) + 1)
    big = np.tile(t.astype(np.float32), (3, 3))
    b = cv2.GaussianBlur(big, (k, k), s, sigmaY=s, borderType=cv2.BORDER_REFLECT_101)
    return b[n:2 * n, n:2 * n].astype(np.float64)


def _unit(t):
    t = t - t.mean()
    return t / max(math.sqrt(float((t * t).sum())), 1e-12)


def _pct(a, q):
    """线性插值分位数(= numpy 默认), C# 照抄。a 一维。"""
    s = np.sort(np.asarray(a, np.float64).ravel())
    n = len(s)
    if n == 0:
        return 0.0
    pos = (n - 1) * q / 100.0
    i = int(math.floor(pos))
    j = min(i + 1, n - 1)
    return float(s[i] + (s[j] - s[i]) * (pos - i))


def _xcorr_max(a, b):
    """环形互相关最大值(a, b 同尺寸, 已经去均值单位化)。"""
    A = cv2.dft(a.astype(np.float64), flags=cv2.DFT_COMPLEX_OUTPUT)
    B = cv2.dft(b.astype(np.float64), flags=cv2.DFT_COMPLEX_OUTPUT)
    c = cv2.idft(cv2.mulSpectrums(A, B, 0, conjB=True), flags=cv2.DFT_REAL_OUTPUT | cv2.DFT_SCALE)
    return float(c.max())


def _ac(z, m):
    """归一化自相关: z 去均值层(无效处 0), m 有效(0/1)。返回 ac[dy, dx](不移中心, 负位移在末尾)。"""
    H, W = z.shape
    ph, pw = cv2.getOptimalDFTSize(2 * H), cv2.getOptimalDFTSize(2 * W)
    zp = np.zeros((ph, pw), np.float64)
    zp[:H, :W] = z
    mp = np.zeros((ph, pw), np.float64)
    mp[:H, :W] = m
    F = cv2.dft(zp, flags=cv2.DFT_COMPLEX_OUTPUT)
    M = cv2.dft(mp, flags=cv2.DFT_COMPLEX_OUTPUT)
    ac = cv2.idft(cv2.mulSpectrums(F, F, 0, conjB=True), flags=cv2.DFT_REAL_OUTPUT | cv2.DFT_SCALE)
    cnt = cv2.idft(cv2.mulSpectrums(M, M, 0, conjB=True), flags=cv2.DFT_REAL_OUTPUT | cv2.DFT_SCALE)
    c0 = cnt[0, 0]
    ac = np.where(cnt > 0.25 * c0, ac / np.maximum(cnt, 1e-9), 0.0)
    return ac / max(ac[0, 0], 1e-12)


def _axis_period(line, lo, hi):
    """line[s] = 位移 s 的自相关。在 [lo, hi) 找最强局部峰; 半周期也有够强的峰就取一半(跳了一格)。返回 (亚像素周期, 峰值) 或 None。"""
    n = len(line)
    hi = min(hi, n - 2)
    lm = []
    best, bi = -9.0, -1
    for i in range(max(2, lo // 2 - 2), hi):
        a, b, c = line[i - 1], line[i], line[i + 1]
        if b >= a and b >= c:
            lm.append((i, b))
            if i >= lo and b > best:
                best, bi = b, i
    if bi < 0:
        return None
    for _ in range(2):
        cand = [(i, v) for i, v in lm if abs(i - bi / 2.0) <= max(2.0, 0.04 * bi) and v >= 0.5 * best and v >= 0.15]
        if not cand:
            break
        bi, best = max(cand, key=lambda t: (t[1], -t[0]))
    a, b, c = line[bi - 1], line[bi], line[bi + 1]
    d = a - 2 * b + c
    off = 0.0 if d >= 0 else 0.5 * (a - c) / d
    return bi + off, float(best)


def _corr_shift(z, m, s, axis):
    if axis == 1:
        a, b, w = z[:, :-s], z[:, s:], m[:, :-s] & m[:, s:]
    else:
        a, b, w = z[:-s, :], z[s:, :], m[:-s, :] & m[s:, :]
    n = int(w.sum())
    if n < 1000:
        return None
    return float((a * b)[w].sum()) / n


def _peak_near(z, m, center, axis):
    """center 附近 +-3 像素(整数位移)找相关峰, 抛物线亚像素。峰在边上 / 算不了 返回 None。"""
    c0 = int(math.floor(center + 0.5))
    if c0 - 3 < 1:
        return None
    vals = [_corr_shift(z, m, s, axis) for s in range(c0 - 3, c0 + 4)]
    if any(v is None for v in vals):
        return None
    i = int(np.argmax(vals))
    if not 0 < i < 6:
        return None
    a, b, c = vals[i - 1], vals[i], vals[i + 1]
    d = a - 2 * b + c
    off = 0.0 if d >= 0 else 0.5 * (a - c) / d
    return c0 - 3 + i + off


def _refine(z, m, P, axis, extent):
    """原图上细化周期: 先在 P 附近找相关峰, 再在 k*P 附近找(k = 放得下的最大整数, 重叠 >= 40%), / k。"""
    kmax = max(1, int((0.6 * extent) // P))
    for kk in ((1, kmax) if kmax > 1 else (1,)):
        r = _peak_near(z, m, kk * P, axis)
        if r is None:
            break
        P = r / kk
    return P


def measure_img(bgr, path=""):
    out = {"path": path, "W": int(bgr.shape[1]), "H": int(bgr.shape[0]), "found": 0, "v": 0, "why": ""}
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    H, W = g.shape
    bright = g >= 240
    if bright.mean() < BRIGHT_MIN:
        out["why"] = "白的太少"
        return out
    hb = np.bincount(g[bright].ravel(), minlength=256)
    bgw = int(np.argmax(hb[240:256])) + 240
    out["bgw"] = bgw
    near = cv2.dilate((g < bgw - 40).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    M = (~near) & (g >= bgw - 8)
    k = max(15, (W // 36) | 1)
    dens = cv2.boxFilter(M.astype(np.float32), -1, (k, k))
    C = (dens >= np.float32(0.6)) & M
    card = float(C.mean())
    out["card"] = round(card, 4)
    if card < CARD_MIN:
        out["why"] = "白卡片太小"
        return out
    v = g[C]
    hh = np.bincount(v, minlength=256).astype(np.float64) / len(v)
    light = float(hh[bgw - 8:bgw - 1].sum())
    out["light"] = round(light * 100, 3)
    L = int(np.argmax(hh[bgw - 8:bgw - 2])) + bgw - 8
    out["pk"] = round(float(hh[L] / max(hh[L + 2], 1e-9)), 3)
    if light < LIGHT_MIN:
        out["why"] = "卡片上没有浅灰(没水印)"
        return out
    layer = np.clip(np.float32(bgw) - g.astype(np.float32), 0, 8)
    # ---- 1. 缩小找格子
    Ws = min(DS_W, W)
    Hs = int(H * Ws / W + 0.5)
    if Ws * Hs < 500:
        # 缩小后不到 500 个像素(极扁的图, 比如 1000x2), 卡片肯定不到 500, 结果和下面一样; 先返回, 免得缩成 0 高报错
        out["why"] = "卡片太小"
        return out
    zl = np.where(C, layer, np.float32(0))
    if Ws < W:
        zs = cv2.resize(zl, (Ws, Hs), interpolation=cv2.INTER_AREA).astype(np.float64)
        ms = cv2.resize(C.astype(np.float32), (Ws, Hs), interpolation=cv2.INTER_AREA).astype(np.float64)
    else:
        zs, ms = zl.astype(np.float64), C.astype(np.float64)
    mv = ms > 0.5
    if mv.sum() < 500:
        out["why"] = "卡片太小"
        return out
    zs = np.where(mv, zs / np.maximum(ms, 1e-6), 0.0)
    mu = float(zs[mv].mean())
    z = np.where(mv, zs - mu, 0.0)
    ac = _ac(z, mv.astype(np.float64))
    lo, hi = max(3, int(PER_LO * Ws)), int(PER_HI * Ws)
    rx = _axis_period(ac[0, :ac.shape[1] // 2], lo, hi)
    ry = _axis_period(ac[:ac.shape[0] // 2, 0], lo, hi)
    if rx is None or ry is None:
        out["why"] = "找不到水印格子"
        return out
    px, py = rx[0] * W / Ws, ry[0] * H / Hs
    out["acx"], out["acy"] = round(rx[1], 3), round(ry[1], 3)
    if min(rx[1], ry[1]) < AC_MIN:
        out["why"] = "格子太弱"
        return out
    out["px0"], out["py0"] = round(px, 2), round(py, 2)
    if abs(py / px - 1) > SQUARE_TOL:
        out["why"] = "格子不是正方的"
        return out
    # ---- 2. 原图细化周期, 叠格子
    ys, xs = np.nonzero(C)
    muf = float(layer[C].astype(np.float64).mean())
    zf = np.where(C, layer.astype(np.float64) - muf, 0.0)
    Px = _refine(zf, C, px, 1, int(xs.max() - xs.min() + 1))
    Py = _refine(zf, C, py, 0, int(ys.max() - ys.min() + 1))
    out["Px"], out["Py"] = round(Px, 3), round(Py, 3)
    if min(Px, Py) < MIN_PERIOD:
        out["why"] = "图太小(格子 < 40 像素)"
        return out
    tx, ty = int(math.floor(Px + 0.5)), int(math.floor(Py + 0.5))
    bx = np.minimum((np.mod(xs.astype(np.float64), Px) / Px * tx).astype(np.int64), tx - 1)
    by = np.minimum((np.mod(ys.astype(np.float64), Py) / Py * ty).astype(np.int64), ty - 1)
    idx = by * tx + bx
    vals = layer[ys, xs].astype(np.float64)
    s = np.bincount(idx, vals, tx * ty)
    n = np.bincount(idx, None, tx * ty)
    ntile = float(len(vals)) / (tx * ty)
    out["ntile"] = round(ntile, 2)
    empty = n == 0
    out["empty"] = round(float(empty.mean()), 4)
    # 门槛用没四舍五入的值(和 C# 一样)
    if ntile < MIN_TILES or int(empty.sum()) * 100 > tx * ty:
        out["why"] = "格子叠得太少"
        return out
    A = np.where(empty, 0.0, s / np.maximum(n, 1))
    if empty.any():
        A[empty] = _pct(A[~empty], 50)
    A = A.reshape(ty, tx)
    lo5, hi995 = _pct(A, 5), _pct(A, 99.5)
    amp = hi995 - lo5
    out["amp"] = round(amp, 3)
    # ---- 3. 像不像支付宝水印
    t96 = _unit(cv2.resize(A.astype(np.float32), (NREF, NREF), interpolation=cv2.INTER_AREA).astype(np.float64))
    cs = [_xcorr_max(r, t96) for r in _REFS]
    corr = max(cs)
    out["corr"] = round(corr, 4)
    out["corr0"] = round(cs[0], 4)
    # ---- 4. 水印边宽 / 字边宽
    gx = (np.roll(A, -1, 1) - np.roll(A, 1, 1)) / 2
    gy = (np.roll(A, -1, 0) - np.roll(A, 1, 0)) / 2
    gm = np.sqrt(gx * gx + gy * gy)
    ew = amp / max(_pct(gm, 99.5), 1e-9)
    out["ew"] = round(ew, 3)
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    gb = g[y0:y1, x0:x1].astype(np.float64)
    dark = gb < bgw - 40
    if int(dark.sum()) < 200:
        out["why"] = "卡片上字太少"
        return out
    core = _pct(gb[dark], 2)
    tgx = (gb[1:-1, 2:] - gb[1:-1, :-2]) / 2
    tgy = (gb[2:, 1:-1] - gb[:-2, 1:-1]) / 2
    tg = np.sqrt(tgx * tgx + tgy * tgy)[near[y0 + 1:y1 - 1, x0 + 1:x1 - 1]]
    tw = (bgw - core) / max(_pct(tg, 99.5), 1e-9)
    out["tcore"], out["tw"] = round(core, 1), round(tw, 3)
    ratio = ew / max(tw, 1e-9)
    out["ratio"] = round(ratio, 3)
    # 卡片宽(有水印的那些行里 C 占一半以上的列)
    R = (C & (g <= bgw - 2)).sum(axis=1) >= max(3, 0.01 * W)
    if R.sum() >= 20:
        cc = np.flatnonzero(C[R].mean(axis=0) >= 0.5)
        if len(cc):
            out["cw"] = int(cc[-1] - cc[0] + 1)
            out["per_cw"] = round(Px / out["cw"], 4)
            out["edge"] = int(cc[0] <= 2) + int(cc[-1] >= W - 3)
    out["_A"] = A
    if corr < CORR_MIN or amp < AMP_MIN:
        out["why"] = "平均格子不像支付宝水印"
        return out
    out["found"] = 1
    if ratio >= RATIO_SUSP and ew >= EW_SUSP:
        out["v"] = 2
        out["reason"] = (f"可疑: 水印模糊, 水印边宽 {ew:.2f} 像素, 字边宽 {tw:.2f} 像素, 比值 {ratio:.2f}"
                         f"(真图一般 1 左右, >= {RATIO_SUSP} 判可疑)")
    elif ratio <= RATIO_OK:
        out["v"] = 1
        out["reason"] = f"正常: 水印清楚, 水印边宽 / 字边宽 = {ratio:.2f}"
    else:
        out["reason"] = f"水印边宽 / 字边宽 = {ratio:.2f}, 在 {RATIO_OK} 和 {RATIO_SUSP} 之间, 不判"
    return out


_REFS = None


def _init_refs():
    global _REFS
    if _REFS is None:
        _REFS = _ref_tiles()


COLS = ["path", "W", "H", "found", "v", "why", "bgw", "card", "light", "pk", "acx", "acy", "px0", "py0", "Px", "Py", "ntile", "empty",
        "amp", "corr", "corr0", "ew", "tcore", "tw", "ratio", "cw", "per_cw", "edge", "ext", "fsize", "jq", "reason"]


def jpeg_quality(p):
    """(只普查用) JPEG 文件头里亮度量化表 -> 大概的质量(IJG 标准表反推), 不是 JPEG 返回 ''。"""
    try:
        with open(p, "rb") as f:
            b = f.read(65536)
    except OSError:
        return ""
    if b[:2] != b"\xff\xd8":
        return ""
    i = b.find(b"\xff\xdb")
    if i < 0 or i + 5 + 64 > len(b):
        return ""
    pq = b[i + 4] >> 4
    if pq != 0:
        return ""
    q = list(b[i + 5:i + 5 + 64])
    std = [16, 11, 12, 14, 12, 10, 16, 14, 13, 14, 18, 17, 16, 19, 24, 40, 26, 24, 22, 22, 24, 49, 35, 37, 29, 40, 58, 51, 61, 60,
           57, 51, 56, 55, 64, 72, 92, 78, 64, 68, 87, 69, 55, 56, 80, 109, 81, 87, 95, 98, 103, 104, 103, 62, 77, 113, 121, 112, 100,
           120, 92, 101, 103, 99]
    # 文件里是 zigzag 顺序, 标准表也按 zigzag 排(上面就是 zigzag)
    sc = sum(q) / sum(std) * 100
    qual = (200 - sc) / 2 if sc <= 100 else 5000 / sc
    return round(max(1.0, min(100.0, qual)), 1)


_TILES = ""


def _init(tiles):
    global _TILES
    _TILES = tiles
    cv2.setNumThreads(1)
    _init_refs()


def score_one(p):
    try:
        bgr = read_image(p)
        if bgr is None:
            return {"path": p, "found": 0, "v": 0, "why": "读不了"}
        r = measure_img(bgr, p)
    except Exception as e:  # noqa: BLE001
        return {"path": p, "found": 0, "v": 0, "why": "出错 " + repr(e)[:150]}
    A = r.pop("_A", None)
    if r.get("Px"):
        r["ext"] = os.path.splitext(p)[1].lower()
        try:
            r["fsize"] = os.path.getsize(p)
        except OSError:
            r["fsize"] = ""
        r["jq"] = jpeg_quality(p)
    if A is not None and _TILES and (r["found"] != 1 or r.get("ratio", 0) >= 1.6 or r["v"] == 2
                                     or sum(map(ord, os.path.basename(p))) % 200 == 0):
        tag = "SUSP" if r["v"] == 2 else ("OTHER" if r["found"] != 1 else ("HI" if r.get("ratio", 0) >= 1.6 else "SAMPLE"))
        d = os.path.join(_TILES, tag)
        os.makedirs(d, exist_ok=True)
        vis = np.clip(255 - A / max(float(A.max()), 1e-6) * 255, 0, 255).astype(np.uint8)
        name = f"{r.get('ratio', 0):.3f}_{r['W']}x{r['H']}_{os.path.splitext(os.path.basename(p))[0]}.png"
        cv2.imencode(".png", vis)[1].tofile(os.path.join(d, name))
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


def _p(v, ps):
    return " ".join(f"{x:.3f}" for x in np.percentile(np.array(v, np.float64), ps)) if len(v) else "-"


def report(rows, a, n_pages, whys):
    print(f"\nwhy not measured (top): " + "; ".join(f"{k} {v:,}" for k, v in whys.most_common(12)))
    f = [r for r in rows if r["found"] == 1]
    print(f"lattice measured (Px set) {len(rows):,}, found (looks like Alipay watermark) {len(f):,} of {n_pages:,} pages")
    if not f:
        return
    ps = (0, 1, 5, 25, 50, 75, 95, 99, 99.9, 100)
    print("percentiles " + " ".join(str(x) for x in ps))
    for k in ("ratio", "ew", "tw", "corr", "amp", "Px", "per_cw", "ntile", "acx", "acy"):
        vals = [float(r[k]) for r in f if r.get(k) not in (None, "")]
        print(f"  {k:7s} {_p(vals, ps)}")
    for t in (1.8, 2.0, 2.2, 2.4, 2.6, 2.7, 2.8, 3.0, 3.2):
        print(f"  ratio >= {t:.1f}: {sum(1 for r in f if r['ratio'] >= t):,}   and ew >= {EW_SUSP}: "
              f"{sum(1 for r in f if r['ratio'] >= t and r['ew'] >= EW_SUSP):,}")
    vc = collections.Counter(r["v"] for r in f)
    print(f"verdicts among found: v=2 {vc[2]:,}  v=1 {vc[1]:,}  v=0 {vc[0]:,}")
    top = sorted(f, key=lambda r: -r["ratio"])[:60]
    print("top ratio pages:")
    for r in top:
        print(f"  v={r['v']} ratio {r['ratio']:.3f} ew {r['ew']:.2f} tw {r['tw']:.2f} corr {r['corr']:.3f} amp {r['amp']:.2f} "
              f"P {r['Px']:.1f} per_cw {r.get('per_cw', '')} {r['W']}x{r['H']} jq {r.get('jq', '')}  {os.path.basename(r['path'])}")
    if a.originals:
        os.makedirs(a.originals, exist_ok=True)
        pick = [r for r in sorted(f, key=lambda r: -r["ratio"]) if r["v"] == 2 or r["ratio"] >= a.orig_ratio][:a.max_originals]
        rest = [r for r in f if r not in pick and r.get("per_cw") not in (None, "") and float(r["per_cw"]) < 0.24]
        rng = random.Random(7)
        rng.shuffle(rest)
        pick += rest[:max(0, a.max_originals // 4)]
        samp = [r for r in f if sum(map(ord, os.path.basename(r["path"]))) % 300 == 0][:100]
        nc = 0
        for i, r in enumerate(pick + [s for s in samp if s not in pick]):
            tag = "SUSP" if r["v"] == 2 else ("HI" if r["ratio"] >= a.orig_ratio else ("GEO" if r in rest else "SAMPLE"))
            try:
                shutil.copy2(r["path"], os.path.join(a.originals, f"{tag}_{i:04d}_{r['ratio']:.3f}_" + os.path.basename(r["path"])))
                nc += 1
            except OSError:
                pass
        print(f"originals copied {nc} -> {a.originals}")


def scan(a):
    paths = _inputs(a.inputs)
    n_all = len(paths)
    if a.since:
        paths = [p for p in paths if (UPLOAD_DAY.search(os.path.basename(p)) or [None, ""])[1] >= a.since]
    for sc in a.skip_csv:
        # 上一轮普查已经跑过的图(按文件名)不再跑
        with open(sc, encoding="utf-8-sig", newline="") as f:
            done = {os.path.basename(r["path"]).lower() for r in csv.DictReader(f)}
        before = len(paths)
        paths = [p for p in paths if os.path.basename(p).lower() not in done]
        print(f"skip {before - len(paths):,} already scanned in {sc} ({len(done):,} rows)", flush=True)
    rng = random.Random(a.seed)
    rng.shuffle(paths)
    if a.sample:
        paths = paths[:a.sample]
    print(f"images found {n_all:,}, since {a.since or '-'}: {len(paths):,} to check (random order, seed {a.seed})", flush=True)
    from multiprocessing import Pool
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    if a.tiles:
        os.makedirs(a.tiles, exist_ok=True)
    t0 = time.time()
    rows = []
    whys = collections.Counter()
    n = n2 = nf = 0
    stopped = False
    block = max(256, a.workers * 64)
    with Pool(a.workers, initializer=_init, initargs=(a.tiles,)) as pool, \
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
                if r.get("Px"):
                    rows.append({k: r.get(k) for k in COLS})
                    nf += r["found"] == 1
                    n2 += r["v"] == 2
                if r.get("found") != 1:
                    whys[r.get("why") or "?"] += 1
            fo.flush()
            el = time.time() - t0
            print(f"{n:,} / {len(paths):,}  {n / max(el, 1e-9):.1f} pages/s  lattice {len(rows):,}  found {nf:,}  v=2 {n2:,}", flush=True)
    print(f"\npages {n:,}" + ("  STOPPED BY --max-minutes" if stopped else ""))
    report(rows, a, n, whys)
    print(f"WM_SCAN_DONE pages={n} minutes={(time.time() - t0) / 60:.1f}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="转账凭证 支付宝 水印比字糊")
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--since", default="")
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1220)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-minutes", type=float, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--tiles", default="")
    ap.add_argument("--originals", default="")
    ap.add_argument("--max-originals", type=int, default=600)
    ap.add_argument("--orig-ratio", type=float, default=1.9)
    ap.add_argument("--skip-csv", action="append", default=[], help="上一轮普查的 csv, 里面的图不再跑(可给多次)")
    a = ap.parse_args()
    _init_refs()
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
        r.pop("_A", None)
        keys = ("W", "H", "found", "v", "Px", "Py", "ntile", "amp", "corr", "ew", "tw", "ratio", "per_cw", "why", "reason")
        print(os.path.basename(p)[-40:], " ".join(f"{k}={r.get(k)}" for k in keys if r.get(k) not in (None, "")))


if __name__ == "__main__":
    main()
