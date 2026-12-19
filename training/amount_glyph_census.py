r"""白图 账单详情 AmountGlyphCheck(金额字形 / 字体对比)普查(2026-12-19, 经理 字体对比)。

把 amount_glyph_check.py 的 check_bgr(和 AmountGlyphCheck.cs 一步一步对应)原样跑在服务器整个白图池上:
- 每张一行 csv(边跑边写): 判几、理由、logo、D、数字高、比过的数字个数、最差 / 第二差的数字分、每个数字的分、
  文件尾巴里有没有相册编辑记录;
- 判 2 的原图全部拷出来逐张看(FLAG);
- 看余量 / 看漏掉的东西, 各随机拷一部分: NEAR(最差分 0.90 ~ 0.93 没判)、LOW95(0.93 ~ 0.95)、
  STRUCT(金额不像一串数字不判的: 块太宽 / 高低不齐 / 没有小数点后两位 / 有块和哪个数字都不像)、
  LOGO(logo 太大不判的)、BIGL(大字版式 logo 13% ~ 16% 屏宽, 判 1 的)、SAMPLE(随便判 1 的)。
原图拷贝的文件名: 档_宽x高_s最差分_最像的数字_e有没有编辑记录_原文件名。
最后打印最差分的分布、按分辨率汇总判 2 的张数, 打印 AGC_CENSUS_DONE。

只读图片; 只写 --out 目录(csv、日志、原图拷贝)。

用法(服务器)
------------
    python -u training\amount_glyph_census.py F:\download2\OtherImages --workers 16 --max-minutes 240 --out E:\_move_logs\agc_1219
    python training/amount_glyph_census.py 目录或@清单 --workers 4 --out 结果目录      (本机试跑)
"""
from __future__ import annotations

import os
import sys

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")      # 必须在 import numpy 之前

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # 同目录的 amount_glyph_check(python -I 时也能找到)

import argparse  # noqa: E402
import csv  # noqa: E402
import random  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402

import numpy as np  # noqa: E402

import amount_glyph_check as agc  # noqa: E402

EXTS = (".jpg", ".jpeg", ".png")
EDIT_MARK = b'"hasContentEdit":true'
COLS = ["path", "err", "W", "H", "v", "reason", "found", "L", "D", "hmax", "nd", "smin", "s2", "wl", "wk",
        "scores", "edit", "sec"]
GROUPS = ("NEAR", "LOW95", "STRUCT", "LOGO", "BIGL", "SAMPLE")
STRUCT_WHY = ("块太宽", "高低不齐", "小数点后两位", "和哪个数字都不像")


def _init_worker():
    import cv2
    cv2.setNumThreads(1)
    agc.bank()


def one(path):
    t0 = time.time()
    try:
        import cv2
        buf = np.fromfile(path, np.uint8)
        edit = int(EDIT_MARK in buf[-16384:].tobytes())
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            return {"path": path, "err": "unreadable", "edit": edit, "sec": round(time.time() - t0, 3)}
        r = agc.check_bgr(img)
        out = {k: r.get(k, "") for k in COLS if k not in ("path", "err", "edit", "sec")}
        for k in ("smin", "s2"):
            if isinstance(out[k], float):
                out[k] = round(out[k], 4)
        out.update(path=path, err="", edit=edit, sec=round(time.time() - t0, 3))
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
                paths += [os.path.join(root, x) for x in files if x.lower().endswith(EXTS)]
        else:
            paths.append(a)
    return paths


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _i(x):
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def group_of(r):
    """不是 FLAG 的页归哪个抽样档(没有就 None)"""
    v = str(r.get("v"))
    s = _f(r.get("smin"))
    if v == "1":
        if s is not None and s < 0.93:
            return "NEAR"
        if s is not None and s < 0.95:
            return "LOW95"
        L, W = _i(r.get("L")), _i(r.get("W"))
        if L is not None and W and 13 * W <= L * 100 <= 16 * W:
            return "BIGL"
        return "SAMPLE"
    if v == "0" and r.get("found") == 1:
        why = str(r.get("reason", ""))
        if any(t in why for t in STRUCT_WHY):
            return "STRUCT"
        if "logo" in why:
            return "LOGO"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", help="目录(递归) / @清单 / 图")
    ap.add_argument("--out", required=True, help="结果目录: agc.csv、原图拷贝 orig\\")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-minutes", type=float, default=0, help="到时间就停(0 = 不限); 文件是打乱的, 停下来的也是随机样本")
    ap.add_argument("--seed", type=int, default=1219)
    ap.add_argument("--max-flag", type=int, default=1500, help="判 2 的原图最多拷几张")
    ap.add_argument("--max-near", type=int, default=150, help="NEAR 最多拷几张(别的档 60 ~ 100)")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    os.makedirs(a.out, exist_ok=True)
    paths = _inputs(a.inputs)
    random.Random(a.seed).shuffle(paths)
    print(f"images found {len(paths)}", flush=True)
    caps = {"NEAR": a.max_near, "LOW95": 100, "STRUCT": 150, "LOGO": 60, "BIGL": 60, "SAMPLE": 60}

    t0 = time.time()
    n = n_err = 0
    vc = Counter()
    flags = []
    keep = {g: [] for g in GROUPS}
    seen = Counter()
    hist = Counter()                 # 最差分(判了的页)按 0.01 一档
    n_found = 0
    rng = random.Random(a.seed + 1)
    stopped = False
    from multiprocessing import Pool
    with open(os.path.join(a.out, "agc.csv"), "w", encoding="utf-8-sig", newline="") as fo, \
            Pool(a.workers, initializer=_init_worker) as pool:
        w = csv.DictWriter(fo, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        for r in pool.imap_unordered(one, paths, chunksize=16):
            w.writerow(r)
            n += 1
            if r.get("err"):
                n_err += 1
            else:
                vc[str(r.get("v"))] += 1
                if r.get("found") == 1:
                    n_found += 1
                s = _f(r.get("smin"))
                if s is not None and str(r.get("v")) in ("1", "2"):
                    hist[min(99, int(s * 100))] += 1
                if str(r.get("v")) == "2":
                    flags.append(r)
                else:
                    g = group_of(r)
                    if g:
                        seen[g] += 1
                        _keep(keep[g], r, caps[g], seen[g], rng)
            if n % 2048 == 0:
                el = time.time() - t0
                print(f"{n} / {len(paths)}  {n / max(el, 1e-6):.1f} pages/s  flagged {len(flags)}  err {n_err}", flush=True)
                if a.max_minutes and el > a.max_minutes * 60:
                    print(f"time limit {a.max_minutes} min reached - stopping (random sample of {n} pages)", flush=True)
                    stopped = True
                    pool.terminate()
                    break
    minutes = (time.time() - t0) / 60

    print()
    print(f"pages {n}  errors {n_err}  stack found {n_found}  v=2 {vc['2']}  v=1 {vc['1']}  v=0 {vc['0']}"
          + ("  (STOPPED BY TIME LIMIT)" if stopped else ""))
    print("worst digit score on judged pages (bin: pages):")
    print("  " + " ".join(f"{b / 100:.2f}:{c}" for b, c in sorted(hist.items()) if b < 97))
    print(f"  >= 0.97: {sum(c for b, c in hist.items() if b >= 97)}")
    n2 = sum(1 for r in flags if (_f(r.get("s2")) or 1) < agc.FLAG_SCORE)
    print(f"flags {len(flags)}: second-worst digit also < {agc.FLAG_SCORE}: {n2}   with gallery edit record: "
          f"{sum(1 for r in flags if r.get('edit') == 1)}")
    byres = Counter((r["W"], r["H"]) for r in flags)
    for (W, H), c in sorted(byres.items(), key=lambda t: (-t[1], t[0]))[:40]:
        print(f"  {W}x{H:<6} {c}")
    print("samples seen:", dict(seen))

    # 拷原图
    od = os.path.join(a.out, "orig")
    copied = 0
    todo = [("FLAG", r) for r in flags[:a.max_flag]]
    for g in GROUPS:
        todo += [(g, r) for r in keep[g]]
    for g, r in todo:
        src = r["path"]
        s = _f(r.get("smin"))
        name = f"{g}_{r['W']}x{r['H']}_s{s:.3f}_{r.get('wl', '')}_e{r.get('edit', 0)}_{os.path.basename(src)}" if s is not None \
            else f"{g}_{r['W']}x{r['H']}_sx_e{r.get('edit', 0)}_{os.path.basename(src)}"
        dst = os.path.join(od, g, name)
        try:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
            copied += 1
        except OSError as e:
            print("copy failed", src, e)
    print(f"originals copied {copied}  (flags {min(len(flags), a.max_flag)} of {len(flags)}, samples "
          f"{sum(len(v) for v in keep.values())})")
    print(f"AGC_CENSUS_DONE pages={n} minutes={minutes:.1f}")


def _keep(lst, r, cap, seen, rng):
    """水塘抽样: 一路看下来, 每档留 cap 张随机的"""
    if len(lst) < cap:
        lst.append(r)
    else:
        j = rng.randrange(seen)
        if j < cap:
            lst[j] = r


if __name__ == "__main__":
    main()
