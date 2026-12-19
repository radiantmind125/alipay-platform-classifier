r"""白图 账单详情 AmountSizeCheck 定稿普查(2026-12-19, 经理 1221 / 1222 / 1223)。

把 amount_size_check.py 的 check_bgr(和 AmountSizeCheck.cs 一步一步对应, 同一张尺寸表)原样跑在服务器整个白图池上:
- 每张一行 csv(边跑边写): 判几、理由、0 高、表里的 Zlo / Zhi / Lm / Dm、logo、D、数字芯 / 负号芯、文件尾巴里有没有相册编辑记录;
- 判 2 的原图全部拷出来逐张看(FLAG_SMALL / FLAG_BIG / FLAG_MINUS);
- 看余量: 负号比数字深 8~11(差一点就判)的 NEAR_MINUS, 0 比表里小 2 像素 / 大 2 像素没判的 NEAR_SMALL / NEAR_BIG,
  文件里有一加 / OPPO / realme 相册编辑记录("hasContentEdit":true, 1223 假图就有)的 账单详情 SEE_EDIT, 各拷一部分。
原图拷贝的文件名: 档_宽x高_h0高_m负号减数字_e有没有编辑记录_原文件名。
最后按分辨率汇总判 2 的张数、负号 - 数字 灰度差的分布, 打印 AMTS_CENSUS_DONE。

只读图片; 只写 --out 目录(csv、日志、原图拷贝)。

用法(服务器)
------------
    python -u training\amount_size_census.py F:\download2\OtherImages --workers 16 --max-minutes 200 --out E:\_move_logs\amts_1219
    python training/amount_size_census.py 目录或@清单 --workers 4 --out 结果目录      (本机试跑)
"""
from __future__ import annotations

import os
import sys

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")      # 必须在 import numpy 之前

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # 同目录的 amount_size_check(python -I 时也能找到)

import argparse  # noqa: E402
import csv  # noqa: E402
import random  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402

import numpy as np  # noqa: E402

import amount_size_check as asc  # noqa: E402

EXTS = (".jpg", ".jpeg", ".png")
EDIT_MARK = b'"hasContentEdit":true'
COLS = ["path", "err", "W", "H", "v", "reason", "found", "Zlo", "Zhi", "Lm", "Dm", "L", "D", "n0", "h0",
        "dig_core", "mi_h", "mi_core", "edit", "sec"]


def _init_worker():
    import cv2
    cv2.setNumThreads(1)


def one(path):
    t0 = time.time()
    try:
        import cv2
        buf = np.fromfile(path, np.uint8)
        edit = int(EDIT_MARK in buf[-16384:].tobytes())
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            return {"path": path, "err": "unreadable", "edit": edit, "sec": round(time.time() - t0, 3)}
        r = asc.check_bgr(img)
        out = {k: r.get(k, "") for k in COLS if k not in ("path", "err", "edit", "sec")}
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


def kind_of(r):
    s = str(r.get("reason", ""))
    if str(r.get("v")) != "2":
        return ""
    if "负号" in s:
        return "MINUS"
    if "偏大" in s:
        return "BIG"
    if "偏小" in s:
        return "SMALL"
    return "OTHER"


def _i(x):
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", help="目录(递归) / @清单 / 图")
    ap.add_argument("--out", required=True, help="结果目录: amts.csv、原图拷贝 orig\\")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-minutes", type=float, default=0, help="到时间就停(0 = 不限); 文件是打乱的, 停下来的也是随机样本")
    ap.add_argument("--seed", type=int, default=1219)
    ap.add_argument("--max-flag", type=int, default=800, help="判 2 的原图最多拷几张")
    ap.add_argument("--max-near", type=int, default=100, help="NEAR_* / SEE_EDIT 每档最多拷几张")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    os.makedirs(a.out, exist_ok=True)
    paths = _inputs(a.inputs)
    random.Random(a.seed).shuffle(paths)
    print(f"images found {len(paths)}  table sizes {len(asc.TABLE)}", flush=True)

    t0 = time.time()
    n = n_err = 0
    vc = Counter()
    flags = []                       # (kind, row)
    near = {"NEAR_MINUS": [], "NEAR_SMALL": [], "NEAR_BIG": [], "SEE_EDIT": []}
    md = Counter()                   # 负号芯 - 数字芯(数字芯 38~64)
    n_minus = 0
    n_edit = n_edit_found = 0
    rng = random.Random(a.seed + 1)
    seen_near = Counter()
    stopped = False
    from multiprocessing import Pool
    with open(os.path.join(a.out, "amts.csv"), "w", encoding="utf-8-sig", newline="") as fo, \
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
                k = kind_of(r)
                if k:
                    flags.append((k, r))
                if r.get("edit") == 1:
                    n_edit += 1
                    if r.get("found") == 1:
                        n_edit_found += 1
                        seen_near["SEE_EDIT"] += 1
                        _keep(near["SEE_EDIT"], r, a.max_near, seen_near["SEE_EDIT"], rng)
                dc, mc = _i(r.get("dig_core")), _i(r.get("mi_core"))
                if dc is not None and mc is not None and asc.CORE_LO <= dc <= asc.CORE_HI:
                    n_minus += 1
                    d = mc - dc
                    md[max(-30, min(30, d))] += 1
                    if -asc.MINUS_DARKER < d <= -8 and str(r.get("v")) != "2":
                        seen_near["NEAR_MINUS"] += 1
                        _keep(near["NEAR_MINUS"], r, a.max_near, seen_near["NEAR_MINUS"], rng)
                h0, zlo, zhi, D, Dm = (_i(r.get(c)) for c in ("h0", "Zlo", "Zhi", "D", "Dm"))
                if str(r.get("v")) == "1" and None not in (h0, zlo, zhi, D, Dm):
                    if h0 == zlo - 2:
                        seen_near["NEAR_SMALL"] += 1
                        _keep(near["NEAR_SMALL"], r, a.max_near, seen_near["NEAR_SMALL"], rng)
                    if h0 == zhi + 2 and abs(D - Dm) * 100 <= asc.STACK_TOL_PCT * Dm:
                        seen_near["NEAR_BIG"] += 1
                        _keep(near["NEAR_BIG"], r, a.max_near, seen_near["NEAR_BIG"], rng)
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
    print(f"pages {n}  errors {n_err}  v=2 {vc['2']}  v=1 {vc['1']}  v=0 {vc['0']}" + ("  (STOPPED BY TIME LIMIT)" if stopped else ""))
    kc = Counter(k for k, _ in flags)
    print("flags:", " ".join(f"{k} {kc[k]}" for k in ("SMALL", "BIG", "MINUS", "OTHER")))
    byres = Counter((k, r["W"], r["H"]) for k, r in flags)
    for (k, W, H), c in sorted(byres.items(), key=lambda t: (-t[1], t[0])):
        print(f"  {k:5s} {W}x{H:<6} {c}")
    print(f"minus core - digit core on #333 amounts ({n_minus} pages with a measured minus):")
    print("  " + " ".join(f"{d}:{c}" for d, c in sorted(md.items())))
    print(f"  darker by >= 8: {sum(c for d, c in md.items() if d <= -8)}   >= 10: {sum(c for d, c in md.items() if d <= -10)}"
          f"   >= 12 (flag): {sum(c for d, c in md.items() if d <= -12)}")
    print(f"gallery edit record in file: {n_edit}   of them 账单详情 found: {n_edit_found}   of them flagged: "
          f"{sum(1 for _, r in flags if r.get('edit') == 1)}")
    print("near misses seen:", dict(seen_near))

    # 拷原图
    od = os.path.join(a.out, "orig")
    copied = 0
    todo = [(k, r) for k, r in flags][:a.max_flag]
    for g, lst in near.items():
        todo += [(g, r) for r in lst]
    for g, r in todo:
        src = r["path"]
        h0 = r.get("h0") or 0
        dc, mc = _i(r.get("dig_core")), _i(r.get("mi_core"))
        md_s = f"m{mc - dc}" if dc is not None and mc is not None else "mx"
        grp = g if g.startswith(("NEAR_", "SEE_")) else "FLAG_" + g
        name = f"{grp}_{r['W']}x{r['H']}_h{h0}_{md_s}_e{r.get('edit', 0)}_{os.path.basename(src)}"
        dst = os.path.join(od, grp, name)
        try:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
            copied += 1
        except OSError as e:
            print("copy failed", src, e)
    print(f"originals copied {copied}  (flags {min(len(flags), a.max_flag)} of {len(flags)}, near / edit "
          f"{sum(len(v) for v in near.values())})")
    print(f"AMTS_CENSUS_DONE pages={n} minutes={minutes:.1f}")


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
