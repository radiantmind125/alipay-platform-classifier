r"""金额附近噪点检查 —— 第一版(服务器批量量 + 参考实现)(2026-11-30, 经理: 这个P图有噪点帮忙处理下 / 发现金额附近有噪点的转人工)。

经理的图(urgent\1130, 1290x2796 PNG 账单详情 -100.00): 用经理的 Level Sweep(亮度 251~259 拉满)看, 金额周围一圈淡淡的噪点:
字旁边、0 的圈里有 1~4 个亮度级的灰点(254 / 253 ...)。
苹果手机原图截图(PNG)字是系统画的, 字边抗锯齿只有 1~2 像素, 再往外白底就是纯 255, 一个点都没有:
    本机 34 张服务器原图(9 月, 各种苹果尺寸 + 2 张安卓 PNG)金额周围: 离字 3 像素以外偏白 >= 2 的点 0 个(只有一张有 8 个偏 1 的)
    经理的假图: 1,202 个(偏 >= 1 的 4,321 个)
JPEG 图(安卓截图大多是 JPEG)字旁边本来就有压缩噪点, 但 JPEG 是按 8x8 方块压的, 噪点只在有字边的方块里;
假图的噪点不管方块, 平的方块里也有。所以 JPEG 那种(按 8x8 对齐的)噪点不判, 别的噪点判。

做法(只看图, 不用 OCR)
--------------------
1. 找 账单详情 那一摞(名字 / 金额 / 交易成功 / 第一行), 和金额上下位置检查(amount_y_check.py / AmountYCheck.cs)第 1~5 步一样,
   第 5 步没过的(不像 账单详情)不判。
2. 区域: 名字底 +2 到 交易成功顶 -2, 金额左右各扩半个金额高(限 0.12W~0.88W)。
3. 墨 = min(B, G, R) < 200; 离墨 <= 2 像素(5x5 方块里有墨)的不算(字边抗锯齿)。
4. 底色 = 区域每个通道的下中位数; 偏差 = 三个通道和底色差的最大值。
   噪点 = 偏差 >= 2 的点(c2); 比例 = c2 / 区域里算的点数(n)。
5. JPEG 方块: 按整张图原点对齐的 8x8 方块, 方块里没有一个点偏差 >= 10 的叫平块; 数偏差 >= 1 的噪点落在平块里的个数 j00,
   再把方块挪 63 种位置各数一次, 取中位数 jmed。JPEG 图 j00 接近 0(本机真图存 JPEG 98~60: j00 0~53, jmed 315~751),
   假图 j00 和 jmed 差不多(2,025 / 2,056)。j00 * 4 <= jmed 算 JPEG 那种。
6. 第一行(创建时间 那一行, 上下各扩半行, 0.04W~0.96W)周围同样量一遍(rc2 / rn): 噪点是只在金额附近, 还是满屏都有。
7. 判(第一版, 门槛等服务器结果定): 比例 >= NOISE_PERMILLE 千分之几 且 不是 JPEG 那种:
     苹果原图尺寸 -> 可疑(原生截图一个噪点都没有; 经理今天这张满屏都有, 第一行周围也有 千分之 17);
     别的尺寸 -> 第一行周围干净(< REF_CLEAN_PERMILLE)才可疑, 不干净的判不了(缩放 / 压过几次的安卓图满屏都有)。
   有噪点但是 JPEG 那种 -> 判不了; 别的 -> 正常。
本机: 经理 11 月发的 5 张假图全判可疑 —— 11-20 金额位置 3 张(1179x2556) 千分之 32~33、11-23 负号 1 张 千分之 89
(这 4 张第一行周围都是 0, 只有金额附近有)、11-30 这张 千分之 18。

返回: v 0 判不了 / 1 正常 / 2 可疑(和别的检查一样 Ok=1 Suspicious=2 CannotDetermine=0)。

用法
----
    python -I training/noise_check.py 图 [图 ...]
    python -u training/noise_check.py --scan F:/download2/OtherImages --since 20261111 --workers 16 --max-minutes 60 ^
        --out E:/_move_logs/noise_1130/white.csv --crops E:/_move_logs/noise_1130/crops
"""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")      # 必须在 import numpy 之前

import argparse  # noqa: E402
import csv  # noqa: E402
import random  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import amount_y_check as AY  # noqa: E402

INK = 200               # min(B, G, R) < 200 算墨
NEAR = 2                # 离墨 <= 2 像素(切比雪夫)的不算
NOISE_DEV = 2           # 和底色差 >= 2 算噪点
JPEG_EDGE = 10          # 8x8 方块里有点和底色差 >= 10 算有字边
NOISE_PERMILLE = 3      # 第一版: 噪点 >= 千分之 3 判可疑(假图 18, 本机真图 0); 等服务器结果定
REF_CLEAN_PERMILLE = 1  # 第一行周围噪点 < 千分之 1 算干净(噪点只在金额附近)
BIG_DEV = 24            # 只记录: 偏差 > 24 的(不是淡噪点, 是别的东西)单独数


def _near_ink(ink, r):
    """ink: bool 二维; 返回 5x5(r=2)方块里有墨的位置(切比雪夫距离 <= r), 先按行再按列取或"""
    h, w = ink.shape
    a = np.zeros_like(ink)
    p = np.pad(ink, ((0, 0), (r, r)))
    for k in range(2 * r + 1):
        a |= p[:, k:k + w]
    b = np.zeros_like(ink)
    p = np.pad(a, ((r, r), (0, 0)))
    for k in range(2 * r + 1):
        b |= p[k:k + h, :]
    return b


def _measure(img, y0, y1, x0, x1):
    """区域 [y0, y1) x [x0, x1) 的噪点; 返回 dict(n, c1, c2, c3, cs, cb, bg, j00, jmin, jmed)"""
    reg = img[y0:y1, x0:x1]
    ink = reg.min(axis=2) < INK
    near = _near_ink(ink, NEAR)
    bg = [AY._lowmed(reg[..., c]) for c in range(3)]
    d = np.abs(reg.astype(np.int16) - np.array(bg, np.int16)).max(axis=2)
    elig = ~near
    n = int(elig.sum())
    o = {"n": n, "bg": "%d %d %d" % tuple(bg)}
    o["c1"] = int(((d >= 1) & elig).sum())
    o["c2"] = int(((d >= NOISE_DEV) & elig).sum())
    o["c3"] = int(((d >= 3) & elig).sum())
    o["cs"] = int(((d >= NOISE_DEV) & (d <= BIG_DEV) & elig).sum())
    o["cb"] = int(((d > BIG_DEV) & elig).sum())
    noise = (d >= 1) & elig
    edge = d >= JPEG_EDGE
    vals = []
    j00 = 0
    for oy in range(8):
        for ox in range(8):
            ay, ax = (oy - y0) % 8, (ox - x0) % 8
            ny, nx = (noise.shape[0] - ay) // 8, (noise.shape[1] - ax) // 8
            if ny <= 0 or nx <= 0:
                v = 0
            else:
                nz = noise[ay:ay + ny * 8, ax:ax + nx * 8].reshape(ny, 8, nx, 8).sum(axis=(1, 3))
                ed = edge[ay:ay + ny * 8, ax:ax + nx * 8].reshape(ny, 8, nx, 8).any(axis=(1, 3))
                v = int(nz[~ed].sum())
            if oy == 0 and ox == 0:
                j00 = v
            else:
                vals.append(v)
    vals.sort()
    o["j00"], o["jmin"], o["jmed"] = j00, vals[0], vals[len(vals) // 2]
    return o


def check_bgr(img):
    """img: 原图解码成的 BGR(uint8)。返回 dict, v / reason 一定有"""
    H, W = img.shape[:2]
    r = {"v": 0, "W": W, "H": H, "iphone": int((W, H) in AY.IPHONE_SIZES)}
    ay = AY.check_bgr(img)
    r["ay_v"] = ay["v"]
    if ay["v"] == 0:
        r["reason"] = "不是 账单详情 那一摞, 不判(" + ay.get("reason", "") + ")"
        return r
    for k in ("nm_a", "nm_b", "am_a", "am_b", "am_x0", "am_x1", "st_a", "st_b", "row_a", "row_b"):
        r[k] = ay[k]
    h = ay["am_b"] - ay["am_a"]
    y0, y1 = ay["nm_b"] + 2, ay["st_a"] - 2
    x0 = max(W * 12 // 100, ay["am_x0"] - h // 2)
    x1 = min(W * 88 // 100, ay["am_x1"] + h // 2)
    if y1 - y0 < 16 or x1 - x0 < 16:
        r["reason"] = "金额周围区域太小"
        return r
    r.update(x0=x0, y0=y0, x1=x1, y1=y1)
    m = _measure(img, y0, y1, x0, x1)
    r.update(m)
    # 第一行(创建时间 那一行)周围, 只记录
    rh = ay["row_b"] - ay["row_a"]
    ry0, ry1 = max(0, ay["row_a"] - rh // 2), min(H, ay["row_b"] + rh // 2)
    rm = _measure(img, ry0, ry1, W * 4 // 100, W * 96 // 100)
    r["rn"], r["rc2"], r["rj00"], r["rjmed"] = rm["n"], rm["c2"], rm["j00"], rm["jmed"]
    n, c2 = m["n"], m["c2"]
    if n <= 0:
        r["reason"] = "金额周围没有空白可量"
        return r
    pm = (c2 * 1000 + n // 2) // n           # 千分比, 四舍五入用整数算
    r["permille"] = pm
    noisy = c2 * 1000 >= NOISE_PERMILLE * n
    jpeg_like = m["jmed"] > 0 and m["j00"] * 4 <= m["jmed"]
    ref_clean = rm["n"] > 0 and rm["c2"] * 1000 < REF_CLEAN_PERMILLE * rm["n"]
    r["jpeg_like"], r["ref_clean"] = int(jpeg_like), int(ref_clean)
    # 第一版(等服务器结果定): 苹果原图尺寸 -> 金额附近有不按 8x8 的噪点就可疑(原生截图一个噪点都没有);
    # 别的尺寸(安卓 JPEG、缩放过的图满屏都可能有噪点) -> 还要第一行周围干净, 噪点只在金额附近才可疑
    if noisy and not jpeg_like and (r["iphone"] or ref_clean):
        r["v"] = 2
        r["reason"] = (f"可疑: 金额周围有噪点 {c2} 个 = 千分之 {pm} >= {NOISE_PERMILLE}"
                       f"(真图 0; 噪点不按 8x8 方块, 不是 JPEG 压的: 平块里 {m['j00']} / 挪开 {m['jmed']}; "
                       + ("苹果原图尺寸" if r["iphone"] else "第一行周围干净, 只有金额附近有") + ")")
    elif noisy and not jpeg_like:
        r["v"] = 0
        r["reason"] = f"金额周围有噪点 千分之 {pm}, 第一行周围也有(缩放 / 压过的图满屏都有), 判不了"
    elif noisy:
        r["v"] = 0
        r["reason"] = f"金额周围有噪点 千分之 {pm}, 但是按 8x8 方块的(JPEG 压过的图本来就有), 判不了"
    else:
        r["v"] = 1
        r["reason"] = f"正常: 金额周围噪点 {c2} 个 = 千分之 {pm}(门槛 {NOISE_PERMILLE})"
    return r


def read_bgr(path):
    return AY.read_bgr(path)


# ---------------------------------------------------------------- 批量

COLS = ["path", "err", "ext", "W", "H", "iphone", "ay_v", "v", "reason", "nm_a", "nm_b", "am_a", "am_b", "am_x0", "am_x1",
        "st_a", "st_b", "row_a", "row_b", "x0", "y0", "x1", "y1", "bg", "n", "c1", "c2", "c3", "cs", "cb", "permille",
        "j00", "jmin", "jmed", "jpeg_like", "rn", "rc2", "rj00", "rjmed", "ref_clean", "sec"]

_CROPS = ""
_ORIG = ""
# 小图分档: SI 苹果尺寸可疑 / SAL 别的尺寸可疑(只金额附近有) / SAG 别的尺寸满屏噪点 / JPEGN 按 8x8 的噪点 / LOW 有一点噪点没到门槛 / CLEAN 干净
CAP = {"SI": 800, "SAL": 400, "SAG": 200, "JPEGN": 150, "LOW": 300, "CLEAN": 100}
ORIG_CAP = 200


def _init(crops, orig):
    global _CROPS, _ORIG
    import cv2
    cv2.setNumThreads(1)
    _CROPS, _ORIG = crops, orig


def _bin(r, hsh):
    if "permille" not in r:
        return None
    if r.get("v") == 2:
        return "SI" if r["iphone"] else "SAL"
    noisy = r["c2"] * 1000 >= NOISE_PERMILLE * r["n"]
    if noisy and r.get("jpeg_like") == 0:
        return "SAG" if hsh % 10 == 0 else None
    if noisy:
        return "JPEGN" if hsh % 300 == 0 else None
    if r["c2"] > 0:
        return "LOW" if (r["iphone"] or hsh % 20 == 0) else None
    return "CLEAN" if hsh % 3000 == 0 else None


def score_one(path):
    t0 = time.time()
    try:
        img = read_bgr(path)
        if img is None:
            return {"path": path, "err": "unreadable", "ext": os.path.splitext(path)[1].lower()}
        r = check_bgr(img)
        out = {"path": path, "err": "", "ext": os.path.splitext(path)[1].lower()}
        out.update({k: r.get(k, "") for k in COLS if k not in ("path", "err", "ext", "sec")})
        out["sec"] = round(time.time() - t0, 3)
        if _CROPS and "permille" in r:
            hsh = zlib.crc32(os.path.basename(path).encode("utf-8"))
            b = _bin(r, hsh)
            if b:
                d = os.path.join(_CROPS, b)
                os.makedirs(d, exist_ok=True)
                if len(os.listdir(d)) >= CAP[b]:      # 每档最多留这么多(几个进程同时写, 可能多几张)
                    b = None
            if b:
                import cv2
                W = r["W"]
                h = r["am_b"] - r["am_a"]
                cy0 = max(0, r["nm_a"] - h) // 8 * 8          # 8 的倍数: 小图里 8x8 方块和原图对齐
                cy1 = min(img.shape[0], r["row_b"] + h // 2)
                c = img[cy0:cy1]
                stem = os.path.splitext(os.path.basename(path))[0]
                tag = f"{r['permille']:04d}_{'I' if r['iphone'] else 'A'}{out['ext'][1:]}_y{cy0}_"
                cv2.imencode(".png", c)[1].tofile(os.path.join(d, tag + stem + ".png"))
                if b in ("SI", "SAL") and _ORIG:
                    try:
                        os.makedirs(_ORIG, exist_ok=True)
                        if len(os.listdir(_ORIG)) < ORIG_CAP:
                            shutil.copy2(path, os.path.join(_ORIG, tag + os.path.basename(path)))
                    except OSError:
                        pass
        return out
    except Exception as e:  # noqa: BLE001
        return {"path": path, "err": repr(e)[:200], "ext": os.path.splitext(path)[1].lower(),
                "sec": round(time.time() - t0, 3)}


def scan(a):
    paths = AY._inputs(a.inputs)
    n_all = len(paths)
    if a.since:
        paths = [p for p in paths if (AY.UPLOAD_DAY.search(os.path.basename(p)) or [None, ""])[1] >= a.since]
    rng = random.Random(a.seed)
    rng.shuffle(paths)
    if a.sample:
        paths = paths[:a.sample]
    print(f"images found {n_all}, since {a.since or '-'}: {len(paths)} to check", flush=True)
    days = {}
    for p in paths:
        m = AY.UPLOAD_DAY.search(os.path.basename(p))
        dd = m.group(1) if m else "nodate"
        days[dd] = days.get(dd, 0) + 1
    print("upload days in this run: " + "  ".join(f"{k} {v}" for k, v in sorted(days.items())), flush=True)
    from multiprocessing import Pool
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    t0 = time.time()
    n = err = 0
    vs = {0: 0, 1: 0, 2: 0}
    kinds = {}
    susp = []
    stopped = False
    block = max(256, a.workers * 64)
    with Pool(a.workers, initializer=_init, initargs=(a.crops, a.originals)) as pool, \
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
                if r.get("permille", "") != "":
                    k = ("iphone" if r["iphone"] == 1 else "other") + r["ext"]
                    s = kinds.setdefault(k, {"measured": 0, "c2>0": 0, "noisy": 0, "jpeg_like_noisy": 0, "local": 0,
                                             "susp": 0, "pm": []})
                    s["measured"] += 1
                    s["c2>0"] += int(r["c2"] > 0)
                    noisy = r["c2"] * 1000 >= NOISE_PERMILLE * r["n"]
                    s["noisy"] += int(noisy)
                    s["jpeg_like_noisy"] += int(noisy and r["jpeg_like"] == 1)
                    s["local"] += int(noisy and r["jpeg_like"] == 0 and r["ref_clean"] == 1)
                    s["susp"] += int(r["v"] == 2)
                    s["pm"].append(r["c2"] / r["n"] * 1000)
                    if r["v"] == 2:
                        susp.append((r["permille"], r["rc2"] * 1000.0 / max(1, r["rn"]), k, r["path"]))
            fo.flush()
            el = time.time() - t0
            print(f"{n} / {len(paths)}  {n / max(el, 1e-9):.2f} pages/s  ok {vs[1]}  suspicious {vs[2]}  cannot {vs[0]}  err {err}",
                  flush=True)
    print()
    print(f"pages {n}  errors {err}  ok {vs[1]}  suspicious {vs[2]}  cannot {vs[0]}"
          + ("  STOPPED BY --max-minutes" if stopped else ""))
    for k in sorted(kinds):
        s = kinds[k]
        q = np.percentile(np.array(s["pm"]), [50, 90, 99, 99.9, 100])
        print(f"  {k:14s} measured {s['measured']:7d}  c2>0 {s['c2>0']:7d}  noisy {s['noisy']:7d}  "
              f"jpeg_like {s['jpeg_like_noisy']:7d}  local {s['local']:6d}  suspicious {s['susp']:6d}  "
              f"permille p50/90/99/99.9/max " + " ".join(f"{x:.2f}" for x in q))
    susp.sort(reverse=True)
    print(f"suspicious list (permille, first-row permille, kind, file), top {min(80, len(susp))} of {len(susp)}:")
    for pm, rp, k, p in susp[:80]:
        print(f"  {pm:4d}  {rp:6.2f}  {k:12s}  {os.path.basename(p)}")
    print(f"NOISE_SCAN_DONE pages={n} minutes={(time.time() - t0) / 60:.1f}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--since", default="")
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1130)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-minutes", type=float, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--crops", default="")
    ap.add_argument("--originals", default="")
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
        print(r["W"], r["H"], r["v"], r.get("permille", ""), r.get("c2", ""), r.get("j00", ""), r.get("jmed", ""),
              r["reason"], p)


if __name__ == "__main__":
    main()
