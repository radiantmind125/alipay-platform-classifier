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

服务器普查(2026-12-04, F:/download2/OtherImages 11-04~11-20 白图, 随机 425,984 张, 量到 122,756 张)
---------------------------------------------------------------------------------------------------
  * 111 老造假工具的假图(> 箭头间距 / W < 0.0175)量到 374 张, 369 张字底到尖角 >= 0.0095 W: 尖角远是造假工具的老毛病。
  * ★ 111 正常、字底到尖角又大的, 多数是真图换了字体(毛笔字、手写体、粗体、小字号): 请选择 的墨迹底高低跟着字体变,
    比如 1264x2800 有 10 张 15 像素(0.0119 W), 都是同一种字体的真图。只按字底量, 门槛放哪儿都会误判。
  * 所以加第二个参照: 右边的 > 箭头(图标, 换字体不变)。箭头中心 = 箭头框里按墨迹深浅加权的行中心,
    d_ac = 尖角顶 - 箭头中心。换字体只动字底那一项; 字放大时字底到尖角变小、箭头到尖角变大(反方向);
    只有气泡整个往下挪(造假)两项一起变大。
        箭头中心到尖角 / 尖角高(dac_nh):  随机真图 1,812 张 最大 0.724, 换字体的 0.65~0.69,
                                          111 老假图 369 张全部 >= 0.741, 经理 12-03 新假图 0.764~0.803(各种压缩缩放)
  * 又一张 1228x2700 的真图(字号调小: 字高 27 对同尺寸 39, 尖角 33 对 39, 箭头一样 22): 尖角跟着字号变小, dac_nh 0.762 过线,
    但按页面宽算 d_ac / W 0.0205 正常 -> 第三条: 箭头中心到尖角 / 页面宽(dac_w) 也要大。
        随机真图 dac_w 最大 0.0243(p99.9 0.0227), 新假图 0.0246~0.0255, 111 老假图 0.0233 起。

判法(按这次普查定的, 三条同时过线才判可疑)
----------------------------------------
    (字底到尖角 - 1 像素) / W        >= 0.0105
    (箭头中心到尖角 - 0.5 像素) / 尖角高 >= 0.74
    (箭头中心到尖角 - 0.5 像素) / W  >= 0.0235
  减的 1 / 0.5 像素 = "再量短一点也还过线"(111 那样); 箭头那边只减半个: 减一个的话 600 宽的假图(TG 转发那种)量不到。
  这次普查 12.3 万张量到的页面里判可疑 101 张: 99 张 111 老假图, 2 张 111 正常的(851x1848、864x2016, 都是只出现一次的
  怪尺寸、缩放糊过, 尖角比真图远 1.5 倍以上)。新假图原图和 JPEG 95~40、缩 0.75 / 0.6 / 0.5、TG 6 张 18/18 判可疑;
  10-14 假图 f2 10/12; 苹果真图 true.png 和它的变体 0/16。
  判不了(0): 没有 标签 那一行的气泡(选过标签的页面没有气泡)、尖角高 < 14 像素(图被缩小过)、尖角大小不对、
            箭头量不到、三条都过线但差在半个到一个像素以内、拼音页(只在要判可疑时才查)、尖角形状变了(见下)。

复测(2026-12-05, 另一半没看过的白图 469,949 张, 量到 135,727 张) + 形状守卫
-----------------------------------------------------------------------------
  判可疑 125 张: 122 张 111 老假图(尖角每行加宽 1.997~2.001, 残差 <= 0.1, 同模板一模一样的数), 3 张 111 正常的,
  都是只出现一次的怪尺寸(1024x2048 两张、1280x2727 一张), 尖角形状歪了(每行加宽 2.11~2.23)。
  ★ 本机 665 张有气泡的真图做 缩小 0.4 + JPEG 50 + 放大 2.5: 1 张三条全过线、好些压线 —— 尖角和气泡只差 7~9 个灰度,
    狠压缩再放大会把最淡的尖角顶吃掉, 量出来的尖角顶偏低, 字底和箭头两个参照一起假变大(两个参照防不住这个)。
    这些处理过的真图, 过线的每一张尖角形状都歪了(每行加宽 >= 2.046, 残差 >= 1.1); 轻的处理(缩放、模糊、JPEG 40、
    放大 1.185)只动 <= 0.0025 W, 形状还是 2.00。
  -> 形状守卫: 要判可疑时 每行加宽在 1.93~2.03 且 残差 <= 1.5, 不然判不了(0)。只会把 2 改成 0, 不会多判。
     两半普查: 101 -> 100(99 老假图 + 851x1848), 125 -> 122(全是老假图)。

第二种判法(2026-12-14, 经理 1218: 国王支付 苹果 1320x2868 假图, 商户 "正常的没有这么大空间")
------------------------------------------------------------------------------------------
  这张假图第一种判法判 1: 字底到尖角 13 像素 = 0.0098 W, 差一点。服务器普查: 苹果的尖角间距不跟页面宽等比例,
  1320 宽真图本来就 10~12.5 像素(1170 宽 5 像素), 假图只比同尺寸真图远 1 个像素左右, 第一种的线不能降。
  ★ 这个造假工具把整个 账单管理 那块重画了(本机 84 张 1320 宽真图这一块一模一样): 行距变小(真图 138~141 像素,
    假图 126), 气泡没跟着往上收。所以再量:
        气泡顶到 标签 > 箭头中心 / 行距     行距 = 上一行(账单分类)> 箭头中心到 标签 > 箭头中心
    行距和气泡都跟着字号、页面宽一起变, 比值换手机换字号都不变(本机小字号 1080x2400 行距 0.085 W 的真图也是 0.50)。
  本机真图 2,762 张(去掉拼音页、去掉 111 老假图): 最大 0.521(1284x2778); 1218 假图 0.586, 老造假工具苹果假图
  0.58~0.61(1179 / 1320, 111 已经抓到)。进财安卓假图 0.515(第一种判法抓)。
  判法: (气泡顶到箭头中心 - 1 像素) / 行距 >= 0.55 判可疑; 不减 1 像素过线、减了不过线判不了(0);
        行距 / W 不在 0.075~0.13(上一行不是紧挨着的 账单分类)这条不用。形状守卫、拼音页照样管。
  两种判法有一种判可疑就判可疑。
  实验室复测(12-14): 本机 4,358 张 x 19 种(JPEG 95~40、缩 0.75~0.5、放大 1.185、TG、模糊、锐化)第二种判法 0 张判可疑
  (处理后最大 0.536); 696 张 x 140 种狠处理(缩 0.33~0.6 + JPEG 35~80 + 放大)0 张(最大 0.556, 差在 1 像素以内 + 形状守卫, 判 0)。
  1218 假图 19 种 18 种判可疑(JPEG 40 判 0)。

第一种判法放宽字底那条(2026-12-16)
--------------------------------
  1080x2388 安卓假图 CH2132916850881904640(进财那一类, 商户截图量): 尖角形状正常(每行加宽 1.994, 残差 0.13),
  箭头中心到尖角 0.79 个尖角高 / 0.025 W(1080x2388 真图普查最多 0.70 / 0.023, 箭头到尖角 22.2~23.6 像素, 假图约 27),
  字底到尖角 0.0098 W 差一点没到 0.0105 -> 三条不全过 -> 过线差在误差以内 -> 判 0, 自动审核过了。
  字底那条跟字体变, 是三条里最弱的; 箭头两条才是稳的。复查(12-04 半的 HI 小图 1,402 张重新量箭头 + 12-05 半 13.5 万张):
      字底那条降到 0.009: 真图多判 0 张, 111 老假图 221 -> 536 张;
      本机真图(4,989 张)各种压缩缩放 22 万种里多判 2 种(720 宽缩一半 JPEG 80 再放大), 尖角拟合残差 1.11 / 1.19;
      放宽这段里的假图原图残差 0~0.41。
  -> 字底那条: (字底到尖角 - 1) / W >= 0.0105, 或者 >= 0.009 且尖角拟合残差 <= 0.6(图没压坏才放宽); 箭头两条不变。
     不减 1 像素过线(字底那条按 0.009)但不算数的 -> 判不了(0)。

服务器普查 v3(2026-12-18, 白图 895,933 张里看了 753,664 张, 量到 217,632 张)以后加的两条
--------------------------------------------------------------------------------
  判可疑 473 张: 469 张 111 老假图; 放宽那段多抓的 266 张全是老假图。111 正常的 4 张都是第二种判法(行距)判的:
  1280x2772 安卓, 同一个人 11-08 一小时里 4 单, 数一模一样(行距 / W 0.0996, 同尺寸其他 1,688 张 0.1062; 按行距 0.564,
  其他最大 0.510)。原图上有个浮窗 "Pay" 小球(半透明灰圆)盖住了 账单分类 和 标签 两个 > 箭头, 灰底比白底暗 13,
  也算进箭头墨迹, 两个箭头中心都被拉偏, 行距 136 量成 127.5。字底到尖角 8 像素, 和同尺寸真图一样 -> 是真图, 误判。
  1. 箭头旁边有东西盖着就不量: 箭头左右两条本该是白底的空白(字和 > 之间、> 右边半个行高, 行带上下各多 3 行),
     比底色暗 ARROW_INK 以上的像素占比 > ARROW_DIRT_MAX(0.10)。标签 那个箭头脏 -> 这一行不量(判不了);
     上一行那个脏 -> 不用行距。普查小图 5,758 张(真图 + 469 张老假图)最大 0.011, 本机整页 4,450 张 0.004, 那 4 张 0.70。
  2. 放宽那段要尖角是支付宝原样画的: 残差 <= CLEAN_RESID_MAX(0.3, 原来 0.6)并且 |每行加宽 - 2| <= CLEAN_SLOPE_TOL(0.01)。
     1408x3104 安卓(5 张, 怪尺寸)字底到尖角 0.0090~0.0098 W, 箭头两条也差一点过线, 最近一张(残差 0.43, 每行加宽 2.02)
     离判可疑只差 0.1 像素。它们残差 0.40~0.88、每行加宽 2.020 / 1.994 / 2.085 / 2.031 / 2.035;
     放宽那段的老假图 266 张残差 0~0.07、每行加宽 1.997~2.002(一张不少); 12-16 假图截图(缩放过)0.13 / 1.994。
     (试过按行距要求气泡偏低: 12-07 进财假图连行距一起拉大(1200 宽 132.5, 真图 128), 按行距只有 0.515, 会再漏, 不用。)

和 demo/NotchGapCheck.cs 逐步对应, 改一边要同步改另一边。
★ 为了和 C# 逐位一样: 灰度用 float64, 3x3 模糊自己算([1 2 1] / 4, 边上镜像 = OpenCV 默认), 直线拟合用顺序求和的公式,
  去残差最大的 20% 用稳定排序(残差一样按行号)。

用法
----
    单张:   python training/notch_scan.py 图1 图2 ...
    普查:   python -u training/notch_scan.py --scan F:/download2/OtherImages --seed 1204 --workers 16 --max-minutes 90 ^
                --out E:/_move_logs/notch_1204/notch.csv --crops E:/_move_logs/notch_1204/crops --originals E:/_move_logs/notch_1204/orig
    只看上次没看过的: 再加 --exclude-csv 上次的 notch.csv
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
from arrow_scan import IOS_RES, _is_pinyin_page, find_rows, read_image  # noqa: E402

cv2.setNumThreads(1)
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
UPLOAD_DAY = re.compile(r"_(20\d{6})\d{6}\.")

# 判法(2026-12-04 服务器普查定的, 见上面说明): 三条同时过线才判可疑
GAP_W_MIN = 0.0105          # (字底到尖角 - GAP_FIRM) / W
DAC_NH_MIN = 0.74           # (箭头中心到尖角 - DAC_FIRM) / 尖角高
DAC_W_MIN = 0.0235          # (箭头中心到尖角 - DAC_FIRM) / W
GAP_FIRM = 1.0              # 再量短这么多像素也还过线才算
# 2026-12-16(1080x2388 安卓假图 CH2132916850881904640 漏了: 字底到尖角 0.0098 W, 差一点没到 0.0105, 判 0):
# 尖角边很直(拟合残差 <= CLEAN_RESID_MAX, 图没被压坏)时, 字底到尖角这条放宽到 GAP_W_MIN_CLEAN, 箭头那两条不变。
# 两半普查(26 万张量到的)真图多判 0 张, 111 老假图 221 -> 500 多张; 本机真图 22 万种压缩缩放 0 张(压坏的残差都 >= 0.83)。
GAP_W_MIN_CLEAN = 0.009
# 2026-12-18 普查: 1408x3104 安卓真图(5 张, 怪尺寸)字底到尖角 0.0090~0.0098 W、箭头两条也差一点过线(最近一张差 0.1 像素),
# 原来的 "残差 <= 0.6" 拦不住。它们的尖角不是支付宝原样画的: 残差 0.40~0.88, 每行加宽 2.020 / 1.994 / 2.085 / 2.031 / 2.035。
# 造假工具贴的是原样气泡: 普查里放宽那段的老假图 266 张残差 0~0.07、每行加宽 1.997~2.002; 12-16 假图截图(还缩放过)0.13 / 1.994。
# -> 放宽那段要尖角是原样画的: 残差 <= CLEAN_RESID_MAX 并且 |每行加宽 - 2| <= CLEAN_SLOPE_TOL。老假图 266 张一张不少。
# (试过按行距再要求气泡偏低: 12-07 进财假图把行距也拉大了(1200 宽 132.5, 真图 128), 按行距只到 0.515, 会再漏, 不用。)
CLEAN_RESID_MAX = 0.3
CLEAN_SLOPE_TOL = 0.01
DAC_FIRM = 0.5
MIN_NOTCH_H = 14            # 尖角高小于这个像素数不判: 图被缩小过
NH_W_RANGE = (0.026, 0.040)  # 尖角高 / W 要在这个范围(真图 0.0258~0.0357, 假图 0.030~0.034), 不然不像 为您推荐 气泡
# 形状守卫(2026-12-05 复测后加的): 要判可疑时尖角形状必须还是支付宝画的那个, 不然不判
SLOPE_RANGE = (1.93, 2.03)  # 每行加宽: 支付宝 2.000; 假图(气泡原样往下挪)1.997~2.002, 压缩缩放后 1.94~2.01
SHAPE_RESID_MAX = 1.5       # 直线拟合最大残差; 假图压到 JPEG 40 也 <= 1.2
# 第二种判法(2026-12-14, 经理 1218 苹果假图): 气泡顶离 标签 的 > 箭头中心多远, 按行距(上一行 账单分类 的 > 箭头中心到
# 标签 的 > 箭头中心)算。行距和气泡都跟着字号、页面宽一起变, 比值换手机换字号都不变。
PITCH_TOP_MIN = 0.55        # (气泡顶 - 箭头中心 - PITCH_FIRM) / 行距 >= 它判可疑; 本机真图最大 0.521, 1218 假图 0.586
PITCH_FIRM = 1.0            # 再量短这么多像素也还过线才算
PITCH_W_RANGE = (0.075, 0.13)   # 行距 / W 要在这个范围(真图 0.081~0.116), 不然上一行不是紧挨着的 账单分类, 这条不用
ARROW_INK = 12            # 算箭头中心时, 比底色暗这么多以上的才算墨迹
# 箭头旁边有东西盖着(2026-12-18 普查: 1280x2772 安卓真图上有个浮窗 "Pay" 小球, 半透明灰圆盖住 账单分类 和 标签 两个 > 箭头,
# 灰底比白底暗 13 也算进墨迹, 两个箭头中心都被拉偏, 行距 136 量成 127.5, 第二种判法误判 4 张):
# 箭头左右两条空白(字和 > 之间、> 右边)里比底色暗 ARROW_INK 以上的像素占比 > ARROW_DIRT_MAX 就当箭头量不准。
# 普查小图 5,758 张(真图 + 469 张老假图)最大 0.011, 本机整页 4,450 张 0.004, 那 4 张 0.70。
ARROW_DIRT_MAX = 0.10
VERDICT = {0: "CannotDetermine", 1: "Ok", 2: "Suspicious"}

# 普查报表里数一数各条线以上有多少页
GAP_W_LINES = (0.0090, 0.0095, 0.0100, 0.0105, 0.0110, 0.0115, 0.0120)
CROP_GAP_W = 0.0095         # gap / 页面宽 >= 这个的全部存小图(判可疑的也存)
CROP_TOP_P = 0.53           # 第二种判法: 气泡顶到箭头中心 / 行距 >= 这个的也存小图(PHI)
TOP_P_LINES = (0.50, 0.51, 0.52, 0.53, 0.54, 0.55, 0.56, 0.58)
ORIG_GAP_W = 0.0105         # (老普查用的)


def _blur3(a):
    """3x3 高斯模糊([1 2 1] / 4 两个方向), 边上镜像不重复边上那个像素(= OpenCV 默认 BORDER_REFLECT_101)。
    值都是整数 / 16, float64 算没有舍入, C# 照写逐位一样。"""
    p = np.pad(a, ((1, 1), (0, 0)), mode="reflect") if a.shape[0] > 1 else np.repeat(a, 3, axis=0)
    v = p[:-2] + 2 * p[1:-1] + p[2:]
    p = np.pad(v, ((0, 0), (1, 1)), mode="reflect") if a.shape[1] > 1 else np.repeat(v, 3, axis=1)
    return (p[:, :-2] + 2 * p[:, 1:-1] + p[:, 2:]) / 16.0


def _fit(xs, ys):
    """最小二乘直线 y = s * x + a, 顺序求和(C# 照写逐位一样)。"""
    n = len(xs)
    sx = sy = sxx = sxy = 0.0
    for x, y in zip(xs, ys):
        sx += x
        sy += y
        sxx += x * x
        sxy += x * y
    den = n * sxx - sx * sx
    s = (n * sxy - sx * sy) / den
    return s, (sy - s * sx) / n


def _arrow_centre(g, r, bg, H):
    """> 箭头的中心(竖直方向, 连续坐标): 箭头框(行带上下各多 3 行)里, 比 bg 暗 ARROW_INK 以上的像素按暗多少加权, 行中心 y + 0.5 的平均。
    箭头是图标, 换字体不变, 拿它当参照不受 请选择 字体影响。量不到返回 None。"""
    ya, yb = max(0, r["y"] - 3), min(H, r["y"] + r["h"] + 3)
    xa = r["arrow_left"]
    w = bg - g[ya:yb, xa:xa + r["arrow_w"]]
    w[w < ARROW_INK] = 0.0
    srow = w.sum(axis=1)
    tot = float(srow.sum())
    if tot <= 0:
        return None
    return ya + float((srow * (np.arange(len(srow)) + 0.5)).sum()) / tot


def _arrow_dirt(g, r, bg, W, H):
    """> 箭头左右两条本该是白底的空白(行带上下各多 3 行; 字和 > 之间、> 右边半个行高), 离字和箭头各留 h // 8(至少 2)像素,
    比 bg 暗 ARROW_INK 以上的像素占比, 两条取大的。条窄于 3 像素不算。浮窗之类盖在箭头上时这里也是灰的。"""
    h = r["h"]
    m = max(2, h // 8)
    ya, yb = max(0, r["y"] - 3), min(H, r["y"] + h + 3)
    xr = r["arrow_left"] + r["arrow_w"] - 1
    worst = 0.0
    for x0, x1 in ((r["text_right"] + 1 + m, r["arrow_left"] - m), (xr + 1 + m, min(W, xr + 1 + m + max(4, h // 2)))):
        if x1 - x0 < 3 or yb <= ya:
            continue
        w = bg - g[ya:yb, x0:x1]
        worst = max(worst, float((w >= ARROW_INK).sum()) / w.size)
    return worst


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
    sm = _blur3(g[y_a:y_b, tx0:tx1])[tb_run + 1 - y_a:last + 1 - y_a]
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
    ys = [y + 0.5 for y in ys]                         # 行中心
    s, a = _fit(ys, ws)
    # 去掉残差最大的 20% 再拟合一次(个别行被噪点多算一两个像素); 残差一样的按先后(稳定排序), 留下的按原来顺序求和
    res0 = [abs(w - (s * y + a)) for y, w in zip(ys, ws)]
    keep = sorted(sorted(range(len(ys)), key=lambda k: res0[k])[:max(4, -(-4 * len(ys) // 5))])
    s, a = _fit([ys[k] for k in keep], [ws[k] for k in keep])
    if not (1.4 <= s <= 2.8):
        return None, f"不像 45 度尖角(每行加宽 {s:.2f})"
    resid = max(abs(ws[k] - (s * ys[k] + a)) for k in keep)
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
    # 第二个参照: > 箭头的中心(图标, 换字体不变)
    ac = _arrow_centre(g, r, bg, H)
    if ac is None:
        return None, "箭头量不到"
    # 12-18: 箭头旁边有东西盖着(浮窗之类), 箭头中心量不准 -> 这一行不量
    dirt = _arrow_dirt(g, r, bg, W, H)
    if dirt > ARROW_DIRT_MAX:
        return None, "箭头旁边有东西盖着(浮窗之类), 箭头量不准"
    # 这里的数都不取整(判的时候用); 写 CSV 时在 measure_img 里取整
    return {"y": y0, "h": h, "text_left": xl, "text_right": xr, "arrow_right": xa, "tb": tb, "apex": apex,
            "body": body, "gap": gap, "notch_h": notch_h, "slope": s, "resid": resid, "bg": bg, "bubble": bl,
            "cx_rel": (cx - xl) / max(1, xr - xl), "ac": ac, "d_ac": apex - ac,
            "ar_gap": r["gap"], "ar_h": r["arrow_h"], "ar_dirt": dirt}, ""


def decide(m, W):
    """m = _bubble_below 量到的一行(不取整的数)。返回 (v, 理由): 2 可疑 / 1 正常 / 0 判不了。
    拼音页要另外查, 只在要判 2 的时候(见 measure_img)。"""
    gap, d_ac, nh = m["gap"], m["d_ac"], m["notch_h"]
    if nh < MIN_NOTCH_H:
        return 0, f"尖角只有 {nh:.1f} 像素高, 图被缩小过, 不判"
    if not (NH_W_RANGE[0] <= nh / W <= NH_W_RANGE[1]):
        return 0, f"尖角高是页面宽的 {nh / W:.4f}, 不像 为您推荐 气泡, 不判"
    txt = (f"字底到尖角 {gap:.1f} 像素 = 页面宽的 {gap / W:.4f}, 箭头中心到尖角 {d_ac:.1f} 像素 = 尖角高的 {d_ac / nh:.2f} 倍"
           f" = 页面宽的 {d_ac / W:.4f}")
    g1 = (gap - GAP_FIRM) / W
    # 放宽那段(12-16 / 12-18): 尖角是支付宝原样画的(边很直、每行加宽 2)才放宽
    clean = g1 >= GAP_W_MIN_CLEAN and m["resid"] <= CLEAN_RESID_MAX and abs(m["slope"] - 2.0) <= CLEAN_SLOPE_TOL
    firm = ((g1 >= GAP_W_MIN or clean)
            and (d_ac - DAC_FIRM) / nh >= DAC_NH_MIN and (d_ac - DAC_FIRM) / W >= DAC_W_MIN)
    # 过线但不算数(差在测量误差以内, 或者在放宽的那段但尖角不是原样的) -> 判不了
    near = gap / W >= GAP_W_MIN_CLEAN and d_ac / nh >= DAC_NH_MIN and d_ac / W >= DAC_W_MIN
    # 第二种(12-14): 气泡顶到 标签 箭头中心 / 行距。上一行量不到、或者不是紧挨着的(行距不在范围里)就只用第一种
    pitch = m.get("pitch")
    pfirm = pnear = False
    if pitch is not None and PITCH_W_RANGE[0] <= pitch / W <= PITCH_W_RANGE[1]:
        top = m["body"] - m["ac"]
        txt += f", 气泡顶到箭头中心 {top:.1f} 像素 = 行距 {pitch:.1f} 像素的 {top / pitch:.3f} 倍"
        pfirm = (top - PITCH_FIRM) / pitch >= PITCH_TOP_MIN
        pnear = top / pitch >= PITCH_TOP_MIN
    else:
        txt += ", 行距量不到"
    if firm or pfirm:
        # 形状守卫(12-05): 尖角形状不是支付宝画的那个(每行加宽 2.00、边直), 说明图被狠压缩再放大过,
        # 尖角最淡的顶被吃掉, 量出来的尖角顶偏低, 三条会一起假变大 -> 不判
        if not (SLOPE_RANGE[0] <= m["slope"] <= SLOPE_RANGE[1]) or m["resid"] > SHAPE_RESID_MAX:
            return 0, (txt + f", 但是尖角形状变了(每行加宽 {m['slope']:.2f}, 残差 {m['resid']:.1f}),"
                       " 图被压缩放大过, 量不准, 不判")
        if firm:
            return 2, "尖角离 请选择 太远(气泡整个往下挪了): " + txt
        return 2, "气泡离 标签 那一行太远(按行距算, 气泡整个往下挪了): " + txt
    if near or pnear:
        return 0, txt + ", 过线但差在测量误差以内, 不判"
    return 1, "正常: " + txt


def measure_img(bgr, path=""):
    """返回一行结果: found 1 = 量到了; 0 = 没量(why 写原因)。v / verdict / reason = 判的结果(2 可疑 1 正常 0 判不了)。"""
    H, W = bgr.shape[:2]
    out = {"path": path, "W": W, "H": H, "ios": int((W, H) in IOS_RES), "found": 0, "why": "", "v": 0,
           "verdict": VERDICT[0], "reason": ""}
    if W < 500 or H < 1.5 * W:
        out["why"] = out["reason"] = "不是手机竖屏图"
        return out
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    rows = find_rows(bgr)
    if not rows:
        out["why"] = out["reason"] = "没有 灰字 + > 的行"
        return out
    got, whys = [], []
    for i, r in enumerate(rows):
        res, why = _bubble_below(g, r, W, H)
        if res:
            res["row_i"] = i
            got.append(res)
        else:
            whys.append(why)
    if not got:
        # 有气泡但没量成的原因优先报(比 "下面没有气泡" 有用)
        pri = [w for w in whys if w not in ("下面没有气泡", "字下面不是白底", "下面没有地方")]
        out["why"] = out["reason"] = (pri or whys or ["?"])[-1]
        return out
    # 好几行都量到了(很少): 拟合残差最小的那行; 一样的取先找到的
    res = got[0]
    for x in got[1:]:
        if x["resid"] < res["resid"]:
            res = x
    # 行距(12-14): 上一行(find_rows 从上往下排, 就是 rows[i - 1], 一般是 账单分类)的 > 箭头中心到这一行的 > 箭头中心。
    # 底色用这一行量到的(都在同一张白卡片上)。量不到就是 None, 只用第一种判法
    # 上一行箭头旁边有东西盖着(12-18, 浮窗之类)也不用行距
    res["pitch"] = None
    res["arp_dirt"] = None
    i = res["row_i"]
    if i > 0:
        acp = _arrow_centre(g, rows[i - 1], res["bg"], H)
        if acp is not None:
            res["arp_dirt"] = _arrow_dirt(g, rows[i - 1], res["bg"], W, H)
            if res["arp_dirt"] <= ARROW_DIRT_MAX:
                res["pitch"] = res["ac"] - acp
    v, reason = decide(res, W)
    if v == 2 and _is_pinyin_page(bgr):
        # 拼音模式整个版面大一号, 没量过几张, 不判(和 111 一样只在要判可疑时才查)
        v, reason = 0, reason.split(": ", 1)[-1] + ", 但是拼音页, 不判"
    out.update(res)
    for k, nd in (("apex", 2), ("body", 2), ("gap", 2), ("notch_h", 2), ("slope", 3), ("resid", 2), ("bg", 1), ("bubble", 1),
                  ("cx_rel", 3), ("ac", 2), ("d_ac", 2)):
        out[k] = round(res[k], nd)
    out["n_cand"] = len(got)
    out["found"] = 1
    out["v"], out["verdict"], out["reason"] = v, VERDICT[v], reason
    out["_raw"] = res                    # 不取整的数(和 C# 逐位对比用, 不写 CSV)
    out["gap_w"] = round(res["gap"] / W, 5)
    out["gap_nh"] = round(res["gap"] / res["notch_h"], 4) if res["notch_h"] > 0 else ""
    out["gap_h"] = round(res["gap"] / res["h"], 4)
    out["body_w"] = round((res["body"] - (res["tb"] + 1)) / W, 5)
    out["nh_w"] = round(res["notch_h"] / W, 5)
    out["dac_nh"] = round(res["d_ac"] / res["notch_h"], 4) if res["notch_h"] > 0 else ""
    out["dac_w"] = round(res["d_ac"] / W, 5)
    out["ar_gw"] = round(res["ar_gap"] / W, 5)
    out["ar_r"] = round(res["ar_gap"] / res["ar_h"], 4) if res["ar_h"] else ""
    out["ar_dirt"] = round(res["ar_dirt"], 4)
    out["arp_dirt"] = round(res["arp_dirt"], 4) if res["arp_dirt"] is not None else ""
    p = res["pitch"]
    out["pitch"] = round(p, 3) if p is not None else ""
    out["pitch_w"] = round(p / W, 5) if p else ""
    out["top_p"] = round((res["body"] - res["ac"]) / p, 4) if p else ""
    return out


COLS = ["path", "W", "H", "ios", "found", "why", "v", "verdict", "gap_w", "dac_nh", "dac_w", "top_p", "pitch_w", "pitch",
        "gap", "d_ac", "ac", "gap_nh", "gap_h",
        "body_w", "nh_w", "notch_h", "slope", "resid", "bg", "bubble", "cx_rel", "tb", "apex", "body", "y", "h", "text_left", "text_right",
        "arrow_right", "ar_gap", "ar_h", "ar_gw", "ar_r", "ar_dirt", "arp_dirt", "n_cand", "reason"]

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
        if r["v"] == 2:
            tag = "SUSP"
        elif r["gap_w"] >= CROP_GAP_W:
            tag = "HI"
        elif r["top_p"] != "" and r["top_p"] >= CROP_TOP_P:
            tag = "PHI"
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
    # 判的结果: 2 / 1 / 0, 和 111 交叉(111 第二条 gap/W < 0.0175 = 老造假工具)
    old = lambda r: r.get("ar_gw") not in ("", None) and float(r["ar_gw"]) < 0.0175  # noqa: E731
    vc = collections.Counter(int(r["v"]) for r in ok)
    print(f"\n  verdict (measured pages):  2 Suspicious {vc[2]:,}   1 Ok {vc[1]:,}   0 CannotDetermine {vc[0]:,}")
    for v in (2, 1, 0):
        sel = [r for r in ok if int(r["v"]) == v]
        print(f"    v={v}  pages {len(sel):8,}   of which 111 old-tool (> gap / W < 0.0175) {sum(1 for r in sel if old(r)):6,}")
    zr = collections.Counter(re.sub(r"[\d.]+", "#", r["reason"]).split(", ")[-2 if "不判" in r["reason"] else -1]
                             for r in ok if int(r["v"]) == 0)
    for k, n in zr.most_common(8):
        print(f"    v=0 reason  {n:6,}  {k}")
    sus = sorted([r for r in ok if int(r["v"]) == 2], key=lambda r: -float(r["gap_w"]))
    def route(r):
        """R1 = 第一种(三条), R1c = 第一种但字底那条只过了放宽线(12-16 尖角边很直那段), R2 = 第二种(行距)。"""
        if not r["reason"].startswith("尖角离"):
            return "R2"
        return "R1c" if (float(r["gap"]) - GAP_FIRM) / int(r["W"]) < GAP_W_MIN else "R1"
    print(f"\n  ALL v=2 ({len(sus)}): route (R1 notch 3 lines / R1c clean band / R2 pitch), gap_w, dac_nh, dac_w, top_p, gap px,"
          " notch_h, 111 gap/W, OLD111, size, file")
    for r in sus:
        print(f"    {route(r)}  {float(r['gap_w']):.4f}  {float(r['dac_nh']):.3f}  {float(r['dac_w']):.4f}  {r['top_p']}  "
              f"{float(r['gap']):6.2f}  {float(r['notch_h']):5.1f}  {r['ar_gw']}  {'OLD111' if old(r) else 'normal'}  {r['W']}x{r['H']}  "
              f"{os.path.basename(r['path'])}")
    rc = collections.Counter(route(r) for r in sus)
    print(f"  v=2 by route: R1 {rc['R1']:,}  R1c clean band {rc['R1c']:,}  R2 only {rc['R2']:,};  R2-only and 111 normal: "
          f"{sum(1 for r in sus if route(r) == 'R2' and not old(r)):,};  R1c and 111 normal: "
          f"{sum(1 for r in sus if route(r) == 'R1c' and not old(r)):,}")
    # 第二种判法(12-14): 气泡顶到箭头中心 / 行距 的分布
    tp = [r for r in ok if r.get("top_p") not in ("", None) and PITCH_W_RANGE[0] <= float(r["pitch_w"]) <= PITCH_W_RANGE[1]]
    print(f"\n  pitch route measured (pitch / W in range): {len(tp):,} of {len(ok):,}")
    for kind, sel in (("iphone", lambda r: r["ios"] == 1), ("other", lambda r: r["ios"] != 1)):
        for o_name, o_sel in (("111 normal", lambda r: not old(r)), ("OLD111", old)):
            v = [float(r["top_p"]) for r in tp if sel(r) and o_sel(r)]
            if v:
                print(f"    {kind:6s} {o_name:10s} {len(v):8,}  top_p min/p1/p50/p99/p99.9/p99.99/max  "
                      + _pct(v, [0, 1, 50, 99, 99.9, 99.99, 100]))
    v = np.array([float(r["top_p"]) for r in tp if not old(r)])
    if len(v):
        print("    111 normal top_p >= " + "  ".join(f"{t:.2f}: {int((v >= t).sum())}" for t in TOP_P_LINES))
    hi_p = sorted([r for r in tp if float(r["top_p"]) >= 0.53], key=lambda r: -float(r["top_p"]))
    print(f"\n  ALL top_p >= 0.53 ({len(hi_p)}): top_p, pitch_w, v, gap_w, dac_nh, slope, resid, 111 gap/W, OLD111, size, file")
    for r in hi_p[:400]:
        print(f"    {float(r['top_p']):.4f}  {float(r['pitch_w']):.4f}  v={r['v']}  {float(r['gap_w']):.4f}  {float(r['dac_nh']):.3f}  "
              f"{float(r['slope']):.3f}  {float(r['resid']):.2f}  {r['ar_gw']}  {'OLD111' if old(r) else 'normal'}  {r['W']}x{r['H']}  "
              f"{os.path.basename(r['path'])}")
    by = collections.defaultdict(list)
    for r in tp:
        if not old(r):
            by[f"{r['W']}x{r['H']}"].append(float(r["top_p"]))
    print("\n  top_p by resolution, 111 normal (pages, p50 / p99 / max):")
    for k, vv in sorted(by.items(), key=lambda kv: -len(kv[1]))[:30]:
        x = np.array(vv)
        print(f"    {k:<12}{len(x):>7,}   {np.median(x):.4f} / {np.percentile(x, 99):.4f} / {x.max():.4f}")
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
    # 111 正常、但字底到尖角大的(换字体的真图多在这里): 三条里过了几条
    nb = [r for r in ok if not old(r) and float(r["gap_w"]) >= 0.0105]
    print(f"\n  111 normal and gap_w >= 0.0105: {len(nb):,}   of which dac_nh >= {DAC_NH_MIN}: "
          f"{sum(1 for r in nb if float(r['dac_nh']) >= DAC_NH_MIN):,}   dac_w >= {DAC_W_MIN}: "
          f"{sum(1 for r in nb if float(r['dac_w']) >= DAC_W_MIN):,}   v=2: {sum(1 for r in nb if int(r['v']) == 2):,}")
    if a.originals:
        os.makedirs(a.originals, exist_ok=True)
        n = 0
        # 111 正常的(新的, 要人看)排前面, 再按 gap_w 大的先
        for i, r in enumerate(sorted(sus, key=lambda r: old(r))[:a.max_originals], 1):
            tag = ("OLD111" if old(r) else "NEW") + "_" + route(r)
            try:
                shutil.copy2(r["path"], os.path.join(a.originals, f"{tag}_{i:03d}_{float(r['gap_w']):.4f}_" + os.path.basename(r["path"])))
                n += 1
            except OSError:
                pass
        print(f"\n  originals copied {n} (all v=2, 111 normal first, at most {a.max_originals}) -> {a.originals}")
        # 第二种判法: 111 正常、top_p >= 0.53 但没判可疑的, 也拿原图(看离线多近的真图长什么样)
        d2 = os.path.join(a.originals, "PHI")
        n = 0
        for i, r in enumerate([r for r in hi_p if not old(r) and int(r["v"]) != 2][:a.max_originals], 1):
            os.makedirs(d2, exist_ok=True)
            try:
                shutil.copy2(r["path"], os.path.join(d2, f"PHI_{i:03d}_{float(r['top_p']):.4f}_" + os.path.basename(r["path"])))
                n += 1
            except OSError:
                pass
        print(f"  originals copied {n} (111 normal, top_p >= 0.53, not v=2, at most {a.max_originals}) -> {d2}")


def scan(a):
    paths = _inputs(a.inputs)
    n_all = len(paths)
    if a.since:
        paths = [p for p in paths if (UPLOAD_DAY.search(os.path.basename(p)) or [None, ""])[1] >= a.since]
    n_ex = 0
    if a.exclude_csv:
        # 上次普查看过的不再看(这次是没用来定门槛的新图)
        with open(a.exclude_csv, encoding="utf-8-sig", newline="") as fi:
            seen = {os.path.normcase(os.path.abspath(row["path"])) for row in csv.DictReader(fi) if row.get("path")}
        before = len(paths)
        paths = [p for p in paths if os.path.normcase(os.path.abspath(p)) not in seen]
        n_ex = before - len(paths)
        print(f"excluded (already in {a.exclude_csv}): {n_ex:,} of {len(seen):,} listed", flush=True)
    rng = random.Random(a.seed)
    rng.shuffle(paths)
    if a.sample:
        paths = paths[:a.sample]
    print(f"images found {n_all:,}, since {a.since or '-'}, excluded {n_ex:,}: {len(paths):,} to check (random order, seed {a.seed})",
          flush=True)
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
                    rows.append({k: r.get(k) for k in ("path", "W", "H", "ios", "found", "v", "gap_w", "dac_nh", "dac_w", "gap",
                                                       "gap_nh", "gap_h", "body_w", "nh_w", "notch_h", "slope", "resid", "ar_gw",
                                                       "ar_r", "top_p", "pitch_w", "reason")})
                    hi += r["v"] == 2
                else:
                    whys[r.get("why") or "?"] += 1
            fo.flush()
            el = time.time() - t0
            print(f"{n:,} / {len(paths):,}  {n / max(el, 1e-9):.1f} pages/s  measured {len(rows):,}  v=2 {hi:,}", flush=True)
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
    ap.add_argument("--exclude-csv", default="", help="上次普查的 notch.csv: 里面有的图不再看")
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
            print(f"{os.path.basename(p)}  {r['W']}x{r['H']}  v={r['v']} {r['verdict']}  gap/W {r['gap_w']:.4f}  dac_nh {r['dac_nh']}  "
                  f"dac_w {r['dac_w']}  top_p {r['top_p']}  尖角高 {r['notch_h']:.1f}  111 gap/W {r['ar_gw']}  | {r['reason']}")
        else:
            print(f"{os.path.basename(p)}  {r['W']}x{r['H']}  v=0  没量: {r['why']}")


if __name__ == "__main__":
    main()
