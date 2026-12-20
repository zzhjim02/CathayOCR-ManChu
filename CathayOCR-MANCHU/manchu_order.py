# -*- coding: utf-8 -*-
"""满文阅读顺序（reorder_slots 算法的 Python 移植）。

来源：Manchu OCR Lite 前端 order.js（SBB pipeline reorder_slots.py 的 JS 移植版，
2026-10-03：slot 网格分栏、主正文与小字夹注、栏内从上到下、栏序从左到右）。
坐标一律归一化到页宽/页高。此模块只做几何重排，不跑模型。
"""
import math

PITCH_SEARCH = 0.12
N_PHASE = 36
AMBIG_FRAC = 0.25
SMALL_F_DEFAULT = 0.0004
MIN_OVERLAP_FRAC = 0.3


def _median(a):
    s = sorted(a)
    n = len(s)
    if not n:
        return float("nan")
    return s[(n - 1) // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def _mean(a):
    return sum(a) / float(len(a)) if a else 0.0


def _round_half_even(v):
    f = math.floor(v)
    d = v - f
    if d < 0.5:
        return f
    if d > 0.5:
        return f + 1
    return f if f % 2 == 0 else f + 1


def _linspace(a, b, n):
    if n == 1:
        return [a]
    return [a + (b - a) * i / (n - 1) for i in range(n)]


def tight_clusters(xc, widths, thresh_frac=0.6):
    """按 x 中心做紧致聚类；簇内元素与簇均值的距离 <= median(width)*thresh_frac。"""
    if not xc:
        return []
    thresh = max(1e-6, _median(widths) * thresh_frac)
    order = sorted(range(len(xc)), key=lambda i: (xc[i], i))
    clusters = []
    cur = [order[0]]
    for t in range(1, len(order)):
        i = order[t]
        if abs(xc[i] - _mean([xc[j] for j in cur])) <= thresh:
            cur.append(i)
        else:
            clusters.append(cur)
            cur = [i]
    clusters.append(cur)
    return clusters


def fit_grid(xs, ws, P0):
    best = None
    for P in _linspace(P0 * (1 - PITCH_SEARCH), P0 * (1 + PITCH_SEARCH), 13):
        for j in range(N_PHASE):
            phi = P * j / N_PHASE
            cost = 0.0
            k = [0] * len(xs)
            for i in range(len(xs)):
                k[i] = _round_half_even((xs[i] - phi) / P)
                cost += ws[i] * abs(xs[i] - (phi + k[i] * P))
            if best is None or cost < best["cost"]:
                best = {"cost": cost, "P": P, "phi": phi, "k": k}
    return best


def estimate_pitch(xs, ws, med_w, step=0.001):
    """每页栏距估计：在 [1.2*median(width), 0.2] 内找归一化网格代价最小的 P。"""
    W = sum(ws)
    best = None
    P = 1.2 * med_w
    while P < 0.2:
        bc = float("inf")
        for j in range(N_PHASE):
            phi = P * j / N_PHASE
            c = 0.0
            for i in range(len(xs)):
                c += ws[i] * abs(xs[i] - (phi + _round_half_even((xs[i] - phi) / P) * P))
            if c < bc:
                bc = c
        nc = bc / (W * P) if (W * P) else float("inf")
        if best is None or nc < best["cost"]:
            best = {"P": P, "cost": nc}
        P += step
    return best["P"] if best else 2 * med_w


def estimate_small_f(feats):
    """log(每个字母面积) 的 Otsu 分割，返回 (阈值, 分离比, 小字占比)。"""
    s = sorted(math.log(max(v, 1e-12)) for v in feats)
    n = len(s)
    if n < 4:
        return {"thr": SMALL_F_DEFAULT, "ratio": 1.0, "frac_small": 0.0}
    pre = [0.0]
    for v in s:
        pre.append(pre[-1] + v)
    best = {"v": -1.0, "k": 1}
    for k in range(1, n):
        ma = pre[k] / k
        mb = (pre[n] - pre[k]) / (n - k)
        v = k * (n - k) * (ma - mb) ** 2
        if v > best["v"]:
            best = {"v": v, "k": k}
    k = best["k"]
    thr = math.exp((s[k - 1] + s[k]) / 2)
    ratio = math.exp((pre[n] - pre[k]) / (n - k) - pre[k] / k)
    return {"thr": thr, "ratio": ratio, "frac_small": k / float(n)}


def reading_order(xc, yc, w, h, nch, pitch, small_f):
    """逐字归入 (col_id, row_id, word_index, size_class, note_id, note_half)。"""
    n = len(xc)
    res = {
        "col_id": [0] * n, "row_id": [0] * n, "word_index": [0] * n,
        "size_class": ["normal"] * n, "note_id": [0] * n, "note_half": [""] * n,
        "debug": {},
    }
    if not n:
        return res
    feat = [w[i] * h[i] / max(2, nch[i]) for i in range(n)]
    for i in range(n):
        if feat[i] < small_f:
            res["size_class"][i] = "small"

    clusters = tight_clusters(xc, w)
    S = sorted(({"ids": ids, "x": _mean([xc[i] for i in ids])} for ids in clusters), key=lambda s: s["x"])
    if len(S) == 1:
        slots = {0: list(S[0]["ids"])}
        P, phi, cost = pitch, S[0]["x"], 0.0
    else:
        g = fit_grid([s["x"] for s in S], [len(s["ids"]) for s in S], pitch)
        P, phi, cost = g["P"], g["phi"], g["cost"]
        slots = {}
        for t, s in enumerate(S):
            kk = g["k"][t]
            slots.setdefault(kk, []).extend(s["ids"])
    res["debug"] = {"pitch": P, "phase": phi, "fit_cost": cost, "subcols": len(S),
                    "slots": len(slots), "merged": len(S) - len(slots)}

    cols = sorted(slots.values(), key=lambda ids: _mean([xc[i] for i in ids]))  # 从左到右
    widx = 0
    note_counter = 0
    for c, ids_in in enumerate(cols):
        ids = sorted(ids_in, key=lambda a: yc[a])
        n_ids = len(ids)
        short = [nch[i] <= 2 for i in ids]
        cls = [res["size_class"][i] for i in ids]
        # 1) 短词跟随相邻且一致的（非短）词
        for t in range(n_ids):
            if not short[t]:
                continue
            up = None
            dn = None
            for u in range(t - 1, -1, -1):
                if not short[u]:
                    up = cls[u]
                    break
            for u in range(t + 1, n_ids):
                if not short[u]:
                    dn = cls[u]
                    break
            if up is not None and dn is not None and up == dn:
                cls[t] = up
            elif up is None and dn is not None:
                cls[t] = dn
            elif dn is None and up is not None:
                cls[t] = up
        # 2) 阈值附近、两侧邻居一致的词
        for t in range(1, n_ids - 1):
            if cls[t - 1] == cls[t + 1] and cls[t + 1] != cls[t] and abs(feat[ids[t]] - small_f) < AMBIG_FRAC * small_f:
                cls[t] = cls[t - 1]
        for t in range(n_ids):
            res["size_class"][ids[t]] = cls[t]
        # 3) 输出：正文从上到下；连续小字段拆成左半行/右半行，先左后右
        r = 0
        t = 0
        while t < n_ids:
            i = ids[t]
            if res["size_class"][i] != "small":
                res["col_id"][i] = c + 1
                r += 1
                res["row_id"][i] = r
                res["word_index"][i] = widx
                widx += 1
                t += 1
                continue
            u = t
            while u < n_ids and res["size_class"][ids[u]] == "small":
                u += 1
            run = ids[t:u]
            note_counter += 1
            halves = split_halves(run, xc, yc, w, h)
            for half, lst in halves:
                for j in lst:
                    res["note_id"][j] = note_counter
                    res["note_half"][j] = half
                    res["col_id"][j] = c + 1
                    r += 1
                    res["row_id"][j] = r
                    res["word_index"][j] = widx
                    widx += 1
            t = u
    return res


def split_halves(run, xc, yc, w, h):
    """一段小字若是并排两半行（左右半行夹注），拆成 [('L', ids), ('R', ids)]；否则 [('', ids)]。"""
    by_y = sorted(run, key=lambda a: yc[a])
    if len(run) < 2:
        return [("", by_y)]
    cl = [[run[k] for k in ids] for ids in tight_clusters([xc[i] for i in run], [w[i] for i in run])]
    if len(cl) < 2:
        return [("", by_y)]
    cx = [_mean([xc[i] for i in ids]) for ids in cl]
    order = sorted(range(len(cx)), key=lambda k: cx[k])
    cut = 1
    best = -1.0
    for k in range(1, len(order)):
        g = cx[order[k]] - cx[order[k - 1]]
        if g > best:
            best = g
            cut = k
    L = sorted([i for k in order[:cut] for i in cl[k]], key=lambda a: yc[a])
    R = sorted([i for k in order[cut:] for i in cl[k]], key=lambda a: yc[a])

    def yt(ids):
        return min(yc[i] - h[i] / 2.0 for i in ids)

    def yb(ids):
        return max(yc[i] + h[i] / 2.0 for i in ids)

    ov = min(yb(L), yb(R)) - max(yt(L), yt(R))
    if ov <= MIN_OVERLAP_FRAC * _median([h[i] for i in run]):
        return [("", by_y)]
    return [("L", L), ("R", R)]


def order_words(ws, W, H, pitch=None, small_f=None, sizes=False):
    """words（含 box=xyxy 页面像素、roman）→ 带 col/pos/idx/size/note/half 的按序副本 + info。

    opts 语义与 order.js 的 orderWords 一致：
      pitch:  None=自动估计；否则为页宽比例
      small_f: None=自动；sizes=False 时不做小字分类（全为 normal）
    """
    if not ws:
        return {"words": [], "info": {}}
    xc = [(x["box"][0] + x["box"][2]) / 2.0 / W for x in ws]
    yc = [(x["box"][1] + x["box"][3]) / 2.0 / H for x in ws]
    w = [(x["box"][2] - x["box"][0]) / W for x in ws]
    h = [(x["box"][3] - x["box"][1]) / H for x in ws]
    nch = [len(x.get("roman", "")) for x in ws]
    feats = [w[i] * h[i] / max(2, nch[i]) for i in range(len(ws))]
    est = estimate_small_f(feats)
    sf = (small_f or est["thr"]) if sizes else 0.0

    def pitch_from(keep):
        cl = tight_clusters([xc[i] for i in keep], [w[i] for i in keep])
        return estimate_pitch([_mean([xc[keep[j]] for j in ids]) for ids in cl],
                              [len(ids) for ids in cl],
                              _median([w[i] for i in keep]))

    keep_all = [i for i in range(len(ws)) if nch[i] >= 3]
    if len(keep_all) < 5:
        keep_all = list(range(len(ws)))
    med_w = _median([w[i] for i in keep_all])
    pitch_est = pitch_from(keep_all)
    pitch_main = None
    if sf > 0:
        keep_main = [i for i in keep_all if feats[i] >= sf]
        if len(keep_main) >= 5:
            pitch_main = pitch_from(keep_main)
            main_cl = tight_clusters([xc[i] for i in keep_main], [w[i] for i in keep_main])
            cl_of = {}
            for k, ids in enumerate(main_cl):
                for j in ids:
                    cl_of[keep_main[j]] = k

            def valid_splits(P, order):
                runs = {}
                for i in range(len(ws)):
                    if order["note_half"][i]:
                        runs.setdefault(order["note_id"][i], {"L": [], "R": []})[order["note_half"][i]].append(xc[i])
                v = 0
                for r in runs.values():
                    if not r["L"] or not r["R"]:
                        continue
                    D = _mean(r["R"]) - _mean(r["L"])
                    if 0.3 * P < D < 0.7 * P:
                        v += 1
                return v

            trial = reading_order(xc, yc, w, h, nch, pitch_main, sf)
            per_col = {}
            for i in keep_main:
                c = trial["col_id"][i]
                k = cl_of.get(i)
                if main_cl[k].__len__() < 3:
                    continue
                per_col.setdefault(c, set()).add(k)
            no_merge = all(len(s) <= 1 for s in per_col.values())
            if no_merge and valid_splits(pitch_main, trial) > valid_splits(pitch_est, reading_order(xc, yc, w, h, nch, pitch_est, sf)):
                pitch_est = pitch_main
    P = pitch or pitch_est
    r = reading_order(xc, yc, w, h, nch, P, sf)
    out = []
    for i, x in enumerate(ws):
        y = dict(x)
        y.update({"col": r["col_id"][i], "pos": r["row_id"][i], "idx": r["word_index"][i],
                  "size": r["size_class"][i], "note": r["note_id"][i], "half": r["note_half"][i]})
        out.append(y)
    out.sort(key=lambda z: z["idx"])
    info = dict(r["debug"])
    info.update({"pitch_used": P, "pitch_estimate": pitch_est, "pitch_main_estimate": pitch_main,
                 "pitch_auto": pitch is None, "smallF_used": sf, "smallF_auto": est["thr"],
                 "size_ratio": est["ratio"], "small_words": sum(1 for x in out if x["size"] == "small"),
                 "note_runs": max([0] + [x["note"] for x in out]),
                 "split_runs": len(set(x["note"] for x in out if x["half"])), "medW": med_w})
    return {"words": out, "info": info}
