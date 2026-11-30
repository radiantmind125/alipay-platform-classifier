r"""金额附近噪点检查 —— 第二版(2026-11-30, 经理: 这个P图有噪点帮忙处理下 / 发现金额附近有噪点的转人工)。

经理的图(urgent\1130, 1290x2796 PNG 账单详情 -100.00): 用经理的 Level Sweep(亮度 251~259 拉满)看, 金额周围一圈淡淡的噪点:
字旁边、0 的圈里有 1~4 个亮度级的灰点(254 / 253 ...)。
苹果手机原图截图(PNG)字是系统画的, 字边抗锯齿只有 1~2 像素, 再往外白底就是纯 255, 一个点都没有。

第一版(和底色比, 偏 >= 2 就算)服务器 11-11~11-20 白图 30 万张判了 939 张可疑, 一张张看:
  苹果尺寸 PNG 352 张里 316 张是大片平滑的灰影(页面装饰的大圆弧、通知横幅的阴影、弹窗压暗), 不是噪点;
  苹果尺寸 JPEG 381 张是普通 JPEG 压缩噪点(字边一圈, 第一行一样多), 真假分不出;
  别的尺寸 206 张是安卓页面顶上 灰 -> 白 的渐变(带抖动的细点)和水印。
第二版只数 "和旁边比也偏" 的点: 平滑的阴影旁边 9x9 里最亮的点和它差不过 1, 不算; 字边一圈的噪点旁边就是纯白, 算。
只判 苹果原图尺寸 + 上传的文件是 PNG: 原生截图一个噪点都没有; JPEG 文件字边本来就有压缩噪点, 别的尺寸有渐变, 都判不了。

做法(只看图, 不用 OCR; 和 AmountNoiseCheck.cs 一步一步对应, 改一边要同步改另一边)
--------------------
1. 找 账单详情 那一摞(名字 / 金额 / 交易成功 / 第一行), 和金额上下位置检查(amount_y_check.py / AmountYCheck.cs)第 1~5 步一样,
   第 5 步没过的(不像 账单详情)不判。
2. 区域: 名字底 +2 到 交易成功顶 -2, 金额左右各扩半个金额高(限 0.12W~0.88W)。
3. 墨 = min(B, G, R) < 200; 离墨 <= 2 像素(5x5 方块里有墨)的不算(字边抗锯齿)。剩下的点数 = n。
4. 底色 = 区域每个通道的下中位数; 偏差 d = 三个通道和底色差的绝对值的最大值。
5. 噪点 = 算的点里 d >= 2, 并且 某个通道上 "9x9 方块里(截在区域内)算的点的最大值 - 自己" >= 2(旁边有比它亮 2 级的白底)。
   个数 = cn; 千分比 = cn / n。
6. JPEG 方块(PNG 文件也可能是 JPEG 转的): 按整张图原点对齐的 8x8 方块, 方块里没有一个点 d >= 10 的叫平块;
   数 d >= 1 的算的点落在平块里的个数 j00, 再把方块挪 63 种位置各数一次, 取中位数 jmed;
   第 5 步的噪点也这样数一次 k00 / kmed(有平滑阴影的页面 d >= 1 的点到处都是, 只有这个准:
   真图带阴影的存 JPEG 75 再转 PNG, k00 0~18 / kmed 294~430)。
   j00 * 4 <= jmed 或 k00 * 4 <= kmed 算 JPEG 那种。
7. 判: 噪点 cn * 1000 >= 8 * n:
     JPEG 那种 / 不是苹果原图尺寸 / 上传的文件不是 PNG -> 判不了(0);
     否则 -> 可疑(2)。
   没到 -> 正常(1)。

实测(第二版):
  经理 11 月 6 张 账单详情 假图千分比: 11-30 17.4、11-16 38.5、11-20 三张 32.4、11-23 89.0(全判可疑);
  服务器 11-11~11-20 白图随机 301,056 张, 苹果尺寸 PNG 量到 119,822 张: 0 的 119,709 张, 千分之 1 以下 70 张,
    1~3 三张(最高 2.1), 3~10 没有, 10 以上 36 张(判可疑), 另 4 张按 8x8 方块的判不了;
    36 张一张张看过都是改过的 账单详情: 里面 2 张就是经理 11-20 发的假图;
    1179x2556 -800.00 一批(金额那块贴了 254 的底); 1290x2796 / 1206x2622 满屏字边噪点一批(和 11-30 这张一样);
    -1000.00 没有逗号(真图是 -1,000.00); 擦掉的旧数字留下的淡笔画; 贴上去的浅色方块。
  第二版的噪点个数 <= 第一版(多了一个条件), JPEG 方块多一种数法(两种任一种对齐就算), 所以第二版判的一定在第一版的可疑里,
    服务器小图全有(第一版有一点偏的苹果 PNG 全存了小图), 上面的数是全的。
  门槛 8 不是 5: 真图上叠一层人造渐变, 页面装饰大圆弧的边会变成 2 级的台阶, 到千分之 5.4; 8 离真图最高 2.1、假图最低 10.2 都有余量。
  造的变体: 假图存 JPEG 的 -> 判不了(文件不是 PNG); 存 JPEG 再转 PNG、叠渐变、加抖动 -> 还是可疑; 缩小 -> 判不了;
    真图存 JPEG 再转 PNG(带阴影的也是)-> 判不了; 叠渐变 -> 正常; 加 +-1 的随机抖动、缩小压 JPEG 再放大回原尺寸 -> 可疑
    (苹果截图不会这样, 服务器上没有)。

返回: v 0 判不了 / 1 正常 / 2 可疑(和别的检查一样 Ok=1 Suspicious=2 CannotDetermine=0)。

用法
----
    python -I training/noise_check.py 图 [图 ...]
    python -u training/noise_check.py F:/download2/OtherImages --scan --since 20261111 --workers 16 --max-minutes 60 ^
        --out E:/_move_logs/noise/white.csv --crops E:/_move_logs/noise/crops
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
NOISE_DEV = 2           # 和底色差 >= 2, 并且比旁边最亮的暗 >= 2, 算噪点
LOCAL_R = 4             # 旁边 = 9x9 方块
JPEG_EDGE = 10          # 8x8 方块里有点和底色差 >= 10 算有字边
NOISE_PERMILLE = 8      # 噪点 >= 千分之 8 判可疑(服务器苹果 PNG 真图最高 2.1, 3~10 之间没有, 改过的 10.2 以上; 经理的假图 17~89)
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _near_ink(ink, r):
    """ink: bool 二维; 返回 (2r+1)^2 方块里有墨的位置(切比雪夫距离 <= r), 先按行再按列取或"""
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


def _max_filter(a, r):
    """a: uint8 二维(不算的点已经是 0); 每点 (2r+1)^2 方块里的最大值, 方块截在区域内(补 0 不影响最大值), 先按行再按列"""
    h, w = a.shape
    p = np.pad(a, ((0, 0), (r, r)))
    m = p[:, 0:w].copy()
    for k in range(1, 2 * r + 1):
        np.maximum(m, p[:, k:k + w], out=m)
    p = np.pad(m, ((r, r), (0, 0)))
    o = p[0:h, :].copy()
    for k in range(1, 2 * r + 1):
        np.maximum(o, p[k:k + h, :], out=o)
    return o


def _measure(img, y0, y1, x0, x1):
    """区域 [y0, y1) x [x0, x1) 的噪点; 返回 dict(n, cn, c2, bg, j00, jmin, jmed)"""
    reg = img[y0:y1, x0:x1]
    ink = reg.min(axis=2) < INK
    elig = ~_near_ink(ink, NEAR)
    bg = [AY._lowmed(reg[..., c]) for c in range(3)]
    r16 = reg.astype(np.int16)
    d = np.abs(r16 - np.array(bg, np.int16)).max(axis=2)
    loc = np.zeros(elig.shape, bool)
    for c in range(3):
        mx = _max_filter(np.where(elig, reg[..., c], 0).astype(np.uint8), LOCAL_R)
        loc |= (mx.astype(np.int16) - r16[..., c]) >= NOISE_DEV
    g2 = elig & (d >= NOISE_DEV)
    noise_n = g2 & loc
    o = {"n": int(elig.sum()), "bg": "%d %d %d" % tuple(bg), "c2": int(g2.sum()), "cn": int(noise_n.sum())}
    edge = d >= JPEG_EDGE
    o["j00"], o["jmin"], o["jmed"] = _grid(elig & (d >= 1), edge, y0, x0)
    o["k00"], o["kmin"], o["kmed"] = _grid(noise_n, edge, y0, x0)
    return o


def _grid(noise, edge, y0, x0):
    """8x8 方块: 原点对齐时平块(没有 edge 点)里 noise 的个数, 和挪开 63 种位置的最小 / 中位数"""
    vals = []
    v00 = 0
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
                v00 = v
            else:
                vals.append(v)
    vals.sort()
    return v00, vals[0], vals[len(vals) // 2]


def check_bgr(img, file_is_png):
    """img: 原图解码成的 BGR(uint8); file_is_png: 上传的原图文件是不是 PNG(文件头 89 50 4E 47)。
    返回 dict, v / reason 一定有"""
    H, W = img.shape[:2]
    r = {"v": 0, "W": W, "H": H, "iphone": int((W, H) in AY.IPHONE_SIZES), "png": int(bool(file_is_png))}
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
    n, cn = m["n"], m["cn"]
    if n <= 0:
        r["reason"] = "金额周围没有空白可量"
        return r
    pm = (cn * 1000 + n // 2) // n           # 千分比, 四舍五入用整数算
    r["permille"] = pm
    noisy = cn * 1000 >= NOISE_PERMILLE * n
    jpeg_like = (m["jmed"] > 0 and m["j00"] * 4 <= m["jmed"]) or (m["kmed"] > 0 and m["k00"] * 4 <= m["kmed"])
    r["jpeg_like"] = int(jpeg_like)
    if not noisy:
        r["v"] = 1
        r["reason"] = f"正常: 金额周围噪点 {cn} 个 = 千分之 {pm}(门槛 {NOISE_PERMILLE})"
    elif jpeg_like:
        r["reason"] = f"金额周围有噪点 千分之 {pm}, 但是按 8x8 方块的(JPEG 压过的图本来就有), 判不了"
    elif not r["iphone"]:
        r["reason"] = f"金额周围有噪点 千分之 {pm}, 不是苹果原图尺寸(安卓页面有渐变, 缩放过的图满屏都有), 判不了"
    elif not file_is_png:
        r["reason"] = f"金额周围有噪点 千分之 {pm}, 上传的文件不是 PNG(JPEG 字边本来就有压缩噪点), 判不了"
    else:
        r["v"] = 2
        r["reason"] = (f"可疑: 金额周围有噪点 {cn} 个 = 千分之 {pm} >= {NOISE_PERMILLE}"
                       f"(苹果原图尺寸的 PNG 截图应该是 0; 不按 8x8 方块: 平块里 {m['k00']} / 挪开 {m['kmed']})")
    return r


def read_file(path):
    """读原图: 返回 (BGR 或 None, 文件是不是 PNG)"""
    import cv2
    data = np.fromfile(path, np.uint8)
    is_png = data[:8].tobytes() == PNG_MAGIC
    return cv2.imdecode(data, cv2.IMREAD_COLOR), is_png


# ---------------------------------------------------------------- 批量

COLS = ["path", "err", "ext", "png", "W", "H", "iphone", "ay_v", "v", "reason", "nm_a", "nm_b", "am_a", "am_b", "am_x0",
        "am_x1", "st_a", "st_b", "row_a", "row_b", "x0", "y0", "x1", "y1", "bg", "n", "c2", "cn", "permille", "j00", "jmin",
        "jmed", "k00", "kmin", "kmed", "jpeg_like", "sec"]

_CROPS = ""
_ORIG = ""
# 小图分档: SI 可疑 / IJ 苹果尺寸不是 PNG 有噪点 / AN 别的尺寸有噪点 / JG 按 8x8 的噪点 / LOW 苹果 PNG 有一点没到门槛 / CLEAN 干净
CAP = {"SI": 800, "IJ": 150, "AN": 150, "JG": 100, "LOW": 300, "CLEAN": 100}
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
        return "SI"
    noisy = r["cn"] * 1000 >= NOISE_PERMILLE * r["n"]
    if noisy and r["jpeg_like"]:
        return "JG" if hsh % 100 == 0 else None
    if noisy and r["iphone"]:
        return "IJ" if hsh % 5 == 0 else None
    if noisy:
        return "AN" if hsh % 20 == 0 else None
    if r["cn"] > 0 and r["iphone"] and r["png"]:
        return "LOW"
    return "CLEAN" if hsh % 3000 == 0 else None


def score_one(path):
    t0 = time.time()
    ext = os.path.splitext(path)[1].lower()
    try:
        img, is_png = read_file(path)
        if img is None:
            return {"path": path, "err": "unreadable", "ext": ext}
        r = check_bgr(img, is_png)
        out = {"path": path, "err": "", "ext": ext}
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
                h = r["am_b"] - r["am_a"]
                cy0 = max(0, r["nm_a"] - h) // 8 * 8          # 8 的倍数: 小图里 8x8 方块和原图对齐
                cy1 = min(img.shape[0], r["row_b"] + h // 2)
                stem = os.path.splitext(os.path.basename(path))[0]
                tag = f"{r['permille']:04d}_{'I' if r['iphone'] else 'A'}{ext[1:]}_y{cy0}_"
                cv2.imencode(".png", img[cy0:cy1])[1].tofile(os.path.join(d, tag + stem + ".png"))
                if b == "SI" and _ORIG:
                    try:
                        os.makedirs(_ORIG, exist_ok=True)
                        if len(os.listdir(_ORIG)) < ORIG_CAP:
                            shutil.copy2(path, os.path.join(_ORIG, tag + os.path.basename(path)))
                    except OSError:
                        pass
        return out
    except Exception as e:  # noqa: BLE001
        return {"path": path, "err": repr(e)[:200], "ext": ext, "sec": round(time.time() - t0, 3)}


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
                    k = ("iphone" if r["iphone"] == 1 else "other") + (".png" if r["png"] == 1 else ".notpng")
                    s = kinds.setdefault(k, {"measured": 0, "cn>0": 0, "noisy": 0, "jpeg_like": 0, "susp": 0, "pm": []})
                    s["measured"] += 1
                    s["cn>0"] += int(r["cn"] > 0)
                    noisy = r["cn"] * 1000 >= NOISE_PERMILLE * r["n"]
                    s["noisy"] += int(noisy)
                    s["jpeg_like"] += int(noisy and r["jpeg_like"] == 1)
                    s["susp"] += int(r["v"] == 2)
                    s["pm"].append(r["cn"] / r["n"] * 1000)
                    if r["v"] == 2:
                        susp.append((r["permille"], k, r["path"]))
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
        print(f"  {k:14s} measured {s['measured']:7d}  cn>0 {s['cn>0']:7d}  noisy {s['noisy']:7d}  "
              f"jpeg_like {s['jpeg_like']:7d}  suspicious {s['susp']:6d}  "
              f"permille p50/90/99/99.9/max " + " ".join(f"{x:.2f}" for x in q))
    susp.sort(reverse=True)
    print(f"suspicious list (permille, kind, file), top {min(80, len(susp))} of {len(susp)}:")
    for pm, k, p in susp[:80]:
        print(f"  {pm:4d}  {k:14s}  {os.path.basename(p)}")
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
    for p in AY._inputs(a.inputs):
        img, is_png = read_file(p)
        if img is None:
            print("UNREADABLE", p)
            continue
        r = check_bgr(img, is_png)
        print(r["W"], r["H"], r["png"], r["v"], r.get("permille", ""), r.get("cn", ""), r.get("j00", ""), r.get("jmed", ""),
              r["reason"], p)


if __name__ == "__main__":
    main()
