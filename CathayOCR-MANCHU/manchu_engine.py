# -*- coding: utf-8 -*-
"""满文 OCR 引擎：Manchu OCR Lite 的 ONNX 模型（YOLOv8m 词框检测 + CRNN 识别）本地推理。

模型：manchu-ocr-lite-v4a_yolo-bqtz_crnn-aocha441940.onnx（151,757,601 字节）
  - 输入 image: uint8 [H, W, 3] RGB 整页图
  - 输入 extra_boxes: float32 [M, 4] xyxy 页面像素（人工补框；空列表传 [0,4]）
  - 输出 boxes [N,4] / scores [N] / char_ids [N,T] / char_probs [N,T]

后处理与 Manchu OCR Lite 前端 decode.js 一致：
  CTC 折叠 → 字符表 → 罗马转写（w→f，a/e 前除外）→ 置信度（保留 ≥0.50，标黄 <0.60）
  → 非满文过滤判据（rec < 0.85，或近似方框且 rec < 0.98）
  → 阅读顺序交给 manchu_order.order_words（可选小字夹注分栏）
"""
import json
import os
import re
import time
import unicodedata

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

# —— 与 decode.js 一致的常量 ——
CONF_KEEP = 0.50
CONF_FLAG = 0.60
REC_HIDE = 0.85
SQUARE_HW = 1.2
REC_HIDE_SQUARE = 0.98
MIN_PAGE_W = 1800
MAX_PAGE_W = 4000

ROMAN = {
    "ᠠ": "a", "ᡝ": "e", "ᡳ": "i", "ᠣ": "o", "ᡠ": "u", "ᡡ": "ū", "ᠨ": "n", "ᠩ": "ng",
    "ᡴ": "k", "ᡤ": "g", "ᡥ": "h", "ᠪ": "b", "ᡦ": "p", "ᠰ": "s", "ᡧ": "š", "ᡨ": "t",
    "ᡩ": "d", "ᠯ": "l", "ᠮ": "m", "ᠴ": "c", "ᠵ": "j", "ᠶ": "y", "ᡵ": "r", "ᠷ": "r",
    "ᡶ": "f", "ᠸ": "w", "ᠺ": "k'", "ᡬ": "g'", "ᡭ": "h'", "ᡮ": "ts", "ᡯ": "dz", "ᡰ": "ž",
    "ᡱ": "c'", "ᡷ": "j'", "ᠲ": "t", "ᠳ": "d", "Ž": "ž",
}
DROP = {"᠋", "᠌", "᠍", "᠎", "\u200c", "\u200d", "\ufeff"}
_EDGE_CATS = ("Z", "C", "P", "S")


def _is_edge_junk(ch):
    return unicodedata.category(ch)[0] in _EDGE_CATS


def strip_edge_junk(s):
    i, j = 0, len(s)
    while i < j and _is_edge_junk(s[i]):
        i += 1
    while j > i and _is_edge_junk(s[j - 1]):
        j -= 1
    return s[i:j]


def romanize(script):
    """满文 → 穆麟德（Möllendorff）转写。规则同 decode.js roman()。"""
    r = []
    for ch in script:
        if ch in DROP:
            continue
        r.append(ROMAN.get(ch, ch))
    r = strip_edge_junk("".join(r)).lower()
    return re.sub(r"w(?![ae])", "f", r)


def ctc_decode(ids_row):
    """单行 CTC argmax 序列（0=blank）→ 满文字符串。"""
    out = []
    last = -1
    for c in ids_row:
        c = int(c)
        if c != 0 and c != last:
            out.append(c)
        last = c
    return out


def decode_words(boxes, scores, char_ids, idx2char, probs=None):
    """模型输出 → 词列表（未过滤阅读顺序）。字段与 decode.js words() 对齐。"""
    out = []
    T = char_ids.shape[1]
    for i in range(len(scores)):
        conf = float(scores[i])
        if conf < CONF_KEEP:
            continue
        chars = ctc_decode(char_ids[i])
        script = "".join(idx2char.get(str(c), "") for c in chars)
        b = [float(boxes[i, 0]), float(boxes[i, 1]), float(boxes[i, 2]), float(boxes[i, 3])]
        w = {"i": i, "box": b, "conf": conf, "script": script, "roman": romanize(script),
             "flag": conf < CONF_FLAG}
        if w["roman"] == "e":
            w["roman"] = "i"
            w["readAs"] = "e"
        if probs is not None:
            s, n = 0.0, 0
            for t in range(T):
                if int(char_ids[i, t]) != 0:
                    s += float(probs[i, t])
                    n += 1
            rec = s / n if n else 0.0
            w["rec"] = rec
            hw = (b[3] - b[1]) / max(b[2] - b[0], 1e-6)
            w["screened"] = bool(rec < REC_HIDE or (hw < SQUARE_HW and rec < REC_HIDE_SQUARE))
        out.append(w)
    return out


def to_txt_lines(words):
    """按 (col, note, half) 分组成行，行内以空格连接转写词。同 decode.js toTXT()。"""
    lines = []
    key = None
    cur = []
    for x in words:
        k = (x.get("col", 0), x.get("note", 0) or 0, x.get("half", "") or "")
        if k != key:
            if cur:
                lines.append(" ".join(cur))
            cur = []
            key = k
        cur.append(x.get("roman", ""))
    if cur:
        lines.append(" ".join(cur))
    return lines


def to_script_lines(words):
    """同 to_txt_lines，但输出满文原文（Unicode）。"""
    lines = []
    key = None
    cur = []
    for x in words:
        k = (x.get("col", 0), x.get("note", 0) or 0, x.get("half", "") or "")
        if k != key:
            if cur:
                lines.append(" ".join(cur))
            cur = []
            key = k
        cur.append(x.get("script", ""))
    if cur:
        lines.append(" ".join(cur))
    return lines


def load_alphabet(path):
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    return {str(k): v for k, v in d.items()}


def _to_page_array(pil_img):
    """按 Manchu OCR Lite 的规则缩放页面（窄于 1800 放大、宽于 4000 缩小），返回 RGB uint8 数组与缩放系数。"""
    w, h = pil_img.size
    f = (MIN_PAGE_W / w) if w < MIN_PAGE_W else ((MAX_PAGE_W / w) if w > MAX_PAGE_W else 1.0)
    if f != 1.0:
        nw, nh = int(round(w * f)), int(round(h * f))
        pil_img = pil_img.resize((nw, nh), Image.LANCZOS)
    arr = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
    return np.ascontiguousarray(arr), f


# ────────────────────────────────────────────────────────────
# 显卡枚举（DXGI）与自动选择
# ────────────────────────────────────────────────────────────
_VENDOR_NAMES = {0x10DE: "NVIDIA", 0x1002: "AMD", 0x8086: "Intel", 0x5143: "Qualcomm"}
AUTO_MIN_VRAM_MB = 1024   # 「自动」只选独立显存 >= 1GB 的显卡（核显实测可能比 CPU 还慢）


def list_gpu_adapters():
    """用 DXGI 枚举显示适配器（序号与 DirectML 的 device_id 一致）。

    返回 [{"device_id", "name", "vendor", "vendor_name", "dedicated_mb", "shared_mb", "software"}]；
    非 Windows 或枚举失败返回 []。
    """
    if os.name != "nt":
        return []
    try:
        import ctypes
        import uuid
        from ctypes import wintypes

        class _GUID(ctypes.Structure):
            _fields_ = [("Data1", wintypes.DWORD), ("Data2", wintypes.WORD), ("Data3", wintypes.WORD),
                        ("Data4", ctypes.c_ubyte * 8)]

        class _LUID(ctypes.Structure):
            _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]

        class _DESC1(ctypes.Structure):
            _fields_ = [("Description", wintypes.WCHAR * 128), ("VendorId", wintypes.UINT),
                        ("DeviceId", wintypes.UINT), ("SubSysId", wintypes.UINT), ("Revision", wintypes.UINT),
                        ("DedicatedVideoMemory", ctypes.c_size_t), ("DedicatedSystemMemory", ctypes.c_size_t),
                        ("SharedSystemMemory", ctypes.c_size_t), ("AdapterLuid", _LUID), ("Flags", wintypes.UINT)]

        u = uuid.UUID("770aae78-f26f-4dba-a829-253c83d1b387")
        g = _GUID(u.fields[0], u.fields[1], u.fields[2], (ctypes.c_ubyte * 8)(*u.bytes[8:]))
        dxgi = ctypes.WinDLL("dxgi")
        factory = ctypes.c_void_p()
        hr = dxgi.CreateDXGIFactory1(ctypes.byref(g), ctypes.byref(factory))
        if hr != 0 or not factory:
            return []
        vt = ctypes.cast(ctypes.cast(factory, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
        enum_adapters1 = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, wintypes.UINT,
                                            ctypes.POINTER(ctypes.c_void_p))(vt[12])
        out = []
        i = 0
        while i < 16:
            adapter = ctypes.c_void_p()
            hr = enum_adapters1(factory, i, ctypes.byref(adapter))
            if hr != 0 or not adapter:
                break
            avt = ctypes.cast(ctypes.cast(adapter, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
            get_desc1 = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(_DESC1))(avt[10])
            d = _DESC1()
            if get_desc1(adapter, ctypes.byref(d)) == 0:
                vid = int(d.VendorId)
                out.append({
                    "device_id": i, "name": d.Description.strip(), "vendor": vid,
                    "vendor_name": _VENDOR_NAMES.get(vid, "Other"),
                    "dedicated_mb": int(d.DedicatedVideoMemory / 1048576),
                    "shared_mb": int(d.SharedSystemMemory / 1048576),
                    "software": bool(d.Flags & 2),          # DXGI_ADAPTER_FLAG_SOFTWARE
                })
            i += 1
        return out
    except Exception:
        return []


def pick_auto_adapter(adapters=None):
    """「自动」策略：排除软件/虚拟渲染卡，同名同显存去重，只取独立显存 >= 1GB 的显卡（显存最大者优先）。
    没有合格独显时返回 None（走 CPU）——实测部分核显走 DirectML 反而比 CPU 慢。"""
    ads = list_gpu_adapters() if adapters is None else adapters
    seen = set()
    cand = []
    for a in ads:
        if a.get("software") or a.get("vendor") == 0x1414:      # 0x1414 = Microsoft Basic Render Driver
            continue
        key = (a.get("name"), a.get("dedicated_mb"))
        if key in seen:
            continue
        seen.add(key)
        if a.get("dedicated_mb", 0) >= AUTO_MIN_VRAM_MB:
            cand.append(a)
    if not cand:
        return None
    return max(cand, key=lambda a: (a.get("dedicated_mb", 0), a.get("shared_mb", 0)))


# 每处理这么多页重建一次显卡会话（归还 DirectML 内存池里长期驻留的缓冲，尤其是重页溢出的共享显存）。
# 实测：重建一次约 0.4 秒（≈ 每页 +0.015 秒，约 2%）；间隔取 12 页时周期内共享显存峰值 1.6 GB，
# 取 30 页时重页（如档案第 56 页）溢出的约 9.8 GB 共享显存会在池里留到下次重建（≤30 页）。
GPU_RECYCLE_PAGES = 30


class ManchuEngine:
    """单个 ONNX 会话；线程安全由调用方保证（一次一页串行调用即可）。

    device:
      "auto" — 有合格的独立显卡（DirectML）就用 GPU，否则 CPU（默认）
      "cpu"  — 强制 CPU
      "gpu"  — 强制 GPU（可用 device_id 指定适配器；未指定则挑显存最大的非软件适配器）

    显存策略（DirectML）：
      · 默认保留 DML 内存池 → 速度快（0.15~0.5 秒/页）；但内存池「只增不减」，
        且满文模型每页词数不同 → 张量形状不同 → 每页都扩一块内存，
        长跑时专用显存 ~7.4 GB 之后还会往共享显存/主机内存里涨
        （实测 808 页档案跑到 130 页：专用 7.3 GB + 共享 10.3 GB + 提交 18.9 GB）。
      · 对策：每 GPU_RECYCLE_PAGES 页调用 note_page() 重建会话，把内存池归还；
        批次结束后 close() 彻底释放（空闲时不占显存）。
      · 万一 GPU 推理抛异常（内存吃紧等）：先用「关内存池」的 GPU 会话重试
        （约 300 MB，稳但慢 2~3 倍），仍失败才退回 CPU。不会一次异常就掉到 CPU 拖慢整批。
    """

    def __init__(self, model_path, alphabet_path, num_threads=0, device="auto", device_id=None, log=None):
        self.model_path = model_path
        self.idx2char = load_alphabet(alphabet_path)
        self._num_threads = int(num_threads or 0)
        self._log = log
        self._req_device = device or "auto"
        self._req_device_id = device_id
        self.backend = "cpu"
        self.device_id = None
        self.device_name = "CPU"
        self.adapter = None
        self.fallback_reason = ""
        self._arena_off = False          # 当前 GPU 会话是否关闭了 DML 内存池
        self._pages_done = 0             # 距上次重建会话已处理的页数
        self._recycle_count = 0
        self.session = None
        t0 = time.time()
        self._create_session()
        self.load_seconds = time.time() - t0
        self.in_names = [i.name for i in self.session.get_inputs()]
        self.has_extra = "extra_boxes" in self.in_names
        self.empty_extra = np.zeros((0, 4), dtype=np.float32)

    def _emit(self, msg):
        if callable(self._log):
            try:
                self._log(msg)
            except Exception:
                pass

    def _session_options(self, ort, arena_off=False):
        so = ort.SessionOptions()
        if self._num_threads > 0:
            so.intra_op_num_threads = self._num_threads
            so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if arena_off:
            # 仅作为 GPU 异常后的安全兜底：按需分配、用完即还（约 300 MB，速度慢 2~3 倍）
            try:
                so.add_session_config_entry("ep.dml.disable_memory_arena", "1")
            except Exception:
                pass
        return so

    def _cpu_session(self, ort):
        return ort.InferenceSession(self.model_path, self._session_options(ort), providers=["CPUExecutionProvider"])

    def _pick_adapter(self):
        """按 device 设置选适配器；返回 adapter 或 None（None = 用 CPU / 自动模式无合格独显）。"""
        mode = self._req_device
        if mode == "cpu":
            return None
        if mode == "gpu":
            ads = list_gpu_adapters()
            if self._req_device_id is not None:
                did = int(self._req_device_id)
                adapter = next((a for a in ads if a.get("device_id") == did), None)
                if adapter is None:
                    adapter = {"device_id": did, "name": "GPU %d" % did, "dedicated_mb": 0, "vendor_name": ""}
                return adapter
            cand = sorted([a for a in ads if not a.get("software")],
                          key=lambda a: a.get("dedicated_mb", 0), reverse=True)
            if not cand:
                self.fallback_reason = "未找到可用显卡"
                return None
            return cand[0]
        return pick_auto_adapter()   # auto

    def _create_session(self, force_arena_off=False):
        import onnxruntime as ort
        adapter = self._pick_adapter()
        if adapter is not None:
            if "DmlExecutionProvider" not in ort.get_available_providers():
                self.fallback_reason = "当前 onnxruntime 不含 DirectML 后端（%s）" % ", ".join(ort.get_available_providers())
            else:
                arena_off = bool(force_arena_off)
                try:
                    prov = [("DmlExecutionProvider", {"device_id": int(adapter["device_id"])}), "CPUExecutionProvider"]
                    s = ort.InferenceSession(self.model_path, self._session_options(ort, arena_off), providers=prov)
                    if "DmlExecutionProvider" in s.get_providers():
                        self.session = s
                        self.backend = "gpu"
                        self.adapter = adapter
                        self.device_id = int(adapter["device_id"])
                        self.device_name = adapter.get("name") or ("GPU %d" % self.device_id)
                        self._arena_off = arena_off
                        self._pages_done = 0
                        if arena_off:
                            self._emit("[GPU] 已切换为「关内存池」的 DirectML 会话（约 300 MB，较慢但稳）")
                        return True
                    self.fallback_reason = "DirectML 未被启用（当前会话仅：%s）" % ", ".join(s.get_providers())
                except Exception as e:
                    self.fallback_reason = "GPU 初始化失败：%s" % e
        self.session = self._cpu_session(ort)
        self.backend = "cpu"
        self.adapter = None
        self.device_id = None
        self.device_name = "CPU"
        self._arena_off = False
        return False

    def recycle_session(self, force_arena_off=False):
        """重建显卡会话（归还 DirectML 内存池/共享显存的累积）。仅 GPU 后端有效。"""
        if self.backend != "gpu":
            return False
        old_id = self.device_id
        self.session = None
        self._req_device, saved_mode = "gpu", self._req_device
        self._req_device_id = old_id
        try:
            ok = self._create_session(force_arena_off=force_arena_off)
        finally:
            self._req_device = saved_mode
        if ok:
            self._recycle_count += 1
        else:
            self._emit("[GPU] 重建显卡会话失败（%s），当前后端：%s" % (self.fallback_reason or "未知原因", self.backend_desc()))
        return ok

    def note_page(self):
        """每识别完一页调用；到阈值后重建一次显卡会话以释放内存池累积。"""
        if self.backend != "gpu":
            return False
        self._pages_done += 1
        if self._pages_done < GPU_RECYCLE_PAGES:
            return False
        was_arena_off = self._arena_off
        ok = self.recycle_session(force_arena_off=was_arena_off)
        if ok:
            self._emit("[GPU] 每 %d 页重建显卡会话，释放 DirectML 内存池（第 %d 次）"
                       % (GPU_RECYCLE_PAGES, self._recycle_count))
        return ok

    def close(self):
        """批次结束后调用：释放会话（显存归还，空闲时不再占用）。"""
        try:
            self.session = None
        except Exception:
            pass
        if self.backend == "gpu":
            self._emit("[GPU] 已释放显卡会话（DirectML 显存归还）")

    def backend_desc(self):
        if self.backend == "gpu":
            vram = ""
            if self.adapter and self.adapter.get("dedicated_mb"):
                vram = "，显存 %d MB" % self.adapter["dedicated_mb"]
            tail = "，内存池关" if self._arena_off else ""
            return "GPU 加速（DirectML%s）· %s（device_id=%d%s）" % (tail, self.device_name, self.device_id, vram)
        return "CPU（%d 线程）" % (self._num_threads or (os.cpu_count() or 0))

    def _fallback_to_cpu(self, ort, reason):
        self.session = self._cpu_session(ort)
        self.backend = "cpu"
        self.adapter = None
        self.device_id = None
        self.device_name = "CPU"
        self._arena_off = False
        self.fallback_reason = reason

    def recognize_array(self, rgb, extra_boxes=None, order=True, sizes=False, hide_non_manchu=False):
        """整页 RGB uint8 [H,W,3] → {width, height, factor, words, raw_words, info}。"""
        image = np.ascontiguousarray(rgb, dtype=np.uint8)
        feeds = {"image": image}
        if self.has_extra:
            if extra_boxes:
                feeds["extra_boxes"] = np.asarray(extra_boxes, dtype=np.float32).reshape(-1, 4)
            else:
                feeds["extra_boxes"] = self.empty_extra
        t0 = time.time()
        try:
            out = self.session.run(None, feeds)
        except Exception as e:
            if self.backend != "gpu":
                raise
            import onnxruntime as ort
            if not self._arena_off:
                # 第一次 GPU 异常：先换「关内存池」的 GPU 会话重试（保住 GPU 速度，约 300 MB）
                self._emit("[GPU] 推理异常，改用「关内存池」的 GPU 会话重试：%s" % e)
                try:
                    if self.recycle_session(force_arena_off=True):
                        t0 = time.time()
                        out = self.session.run(None, feeds)
                    else:
                        raise RuntimeError(self.fallback_reason or "重建 GPU 会话失败")
                except Exception as e2:
                    self._emit("[GPU] 关内存池会话仍失败，切回 CPU：%s" % e2)
                    self._fallback_to_cpu(ort, "运行中 GPU 出错，已切回 CPU：%s" % e)
                    t0 = time.time()
                    out = self.session.run(None, feeds)
            else:
                self._emit("[GPU] 推理异常，自动切回 CPU 重试：%s" % e)
                self._fallback_to_cpu(ort, "运行中 GPU 出错，已切回 CPU：%s" % e)
                t0 = time.time()
                out = self.session.run(None, feeds)
        infer_s = time.time() - t0
        boxes, scores, char_ids, char_probs = out[0], out[1], out[2], out[3]
        raw = decode_words(boxes, scores, char_ids, self.idx2char, char_probs)
        active = [w for w in raw if not (hide_non_manchu and w.get("screened"))]
        result = {"width": int(image.shape[1]), "height": int(image.shape[0]), "factor": 1.0,
                  "raw_words": raw, "infer_seconds": infer_s, "info": {}}
        if order:
            from manchu_order import order_words
            ow = order_words(active, image.shape[1], image.shape[0], pitch=None, small_f=None, sizes=sizes)
            result["words"] = ow["words"]
            result["info"] = ow["info"]
        else:
            result["words"] = active
        return result

    def recognize_pil(self, pil_img, extra_boxes=None, order=True, sizes=False, hide_non_manchu=False):
        arr, f = _to_page_array(pil_img)
        res = self.recognize_array(arr, extra_boxes=extra_boxes, order=order, sizes=sizes,
                                   hide_non_manchu=hide_non_manchu)
        res["factor"] = f
        res["orig_width"], res["orig_height"] = pil_img.size
        if f != 1.0:
            for w in res.get("raw_words", []):
                w["box"] = [v / f for v in w["box"]]
            for w in res.get("words", []):
                w["box"] = [v / f for v in w["box"]]
        return res

    def recognize_path(self, path, **kw):
        with Image.open(path) as im:
            return self.recognize_pil(im, **kw)
