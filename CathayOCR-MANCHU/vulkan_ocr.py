# -*- coding: utf-8 -*-
"""第二语言 OCR 引擎：Vulkan + PP-OCRv6（ncnn，与 CathayOCR Lite 1.3.5 同款）。

用途：满文专版「混合处理模式」——满文引擎识别并导出后，再用本引擎识别与满文混排的
其它文字（汉、英、日、拉丁字母语言、希腊文等），把结果追加到每页 TXT 与双层 PDF
的透明文字层（不覆盖满文原文）。

引擎：ncnn/PPOCR-ncnn-Vulkan/ppocr_ocr_vulkan.exe（PaddleOCR-ncnn-CPP 的 Vulkan 版）
  · GPU 模式：TCP 常驻服务  exe -m tcp -c <config> -p <port>
  · CPU 回退：pipe 单次进程  exe -m pipe -c <config>   （每页启动一次，慢但不需要显卡）
  · 返回：{"code": 200, "data": [{"box": [[x,y]x4], "score": 0.99, "text": "..."}]}

两个实测要点（决定本模块的写法）：
  1. 引擎按 **config 文件所在目录** 解析 `models/...` 相对路径，且对含中文的绝对路径
     `fopen` 失败 —— 所以临时 config 必须写在引擎目录里（`config.cathay_manchu.json`），
     并保持相对模型路径；图片路径走的是另一条读取链路，中文路径可用（仍优先用 %TEMP% 下的临时 PNG）。
  2. `gpu_device_index = -1`（自动）在本机选中的是 AMD 核显（约 2.6 秒/页、启动 8 秒），
     不是 RTX 5060 —— 所以必须自己探测设备并按 r-score / 独显优先挑一张。

语言选择：v6 字典本身是多语言通用的（CJK + 假名 + 拉丁 + 希腊），语言下拉的作用是
**按文字系过滤**识别行（例如选「英文」时丢掉汉字行），让追加结果更干净。
竖排：引擎（PaddleOCR-ncnn-CPP）对检测出的竖长框会自动旋转裁剪再识别，实测竖排汉字可正确读出；
是否保留竖排行由 allow_vertical（界面「中文竖排识别」）决定。置信度不作为过滤条件。
"""
import atexit
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

_ROOT_DIR = Path(__file__).resolve().parent.parent
VULKAN_DIR = _ROOT_DIR / "ncnn" / "PPOCR-ncnn-Vulkan"
EXE_NAME = "ppocr_ocr_vulkan.exe"

# 随包只带 PP-OCRv6 medium（Lite 默认，精度/速度平衡）
MODEL_PRESETS = {
    "PP_OCRv6_medium": {
        "label": "PP-OCRv6 标准（medium）",
        "det": "PP_OCRv6_medium_det",
        "rec": "PP_OCRv6_medium_rec",
        "keys": "ppocr_keys_v6.txt",
    },
}
DEFAULT_MODEL = "PP_OCRv6_medium"
CLS_MODEL = "PP_LCNet_x0_25_textline_ori"
CONFIG_NAME = "config.cathay_manchu.json"

# 第二语言下拉（显示名, 代码）。拉丁语系各语言共用同一份过滤判据（拉丁字母）。
MIX_LANGUAGES = [
    ("中文（简体 / 繁体）", "ch"),
    ("日文（含假名）", "japan"),
    ("英文 English", "en"),
    ("法文 Français", "fr"),
    ("德文 Deutsch", "de"),
    ("西班牙文 Español", "es"),
    ("意大利文 Italiano", "it"),
    ("葡萄牙文 Português", "pt"),
    ("希腊文 Ελληνικά", "el"),
    ("中·英·日·拉丁 混排（不过滤语言）", "any"),
]
_LATIN_CODES = {"en", "fr", "de", "es", "it", "pt", "nl", "pl", "hu", "cs", "vi"}
_LANG_LABELS = {c: l for l, c in MIX_LANGUAGES}

# 过滤参数（不按置信度丢弃——低置信度的行也保留，由用户在结果里自行判断）
MANCHU_COVER_DROP = 0.40  # 框内被「满文词」覆盖面积 ≥ 40% 视为满文区域，丢弃
MAX_BOX_ASPECT = 2.0      # 框高/宽 > 2.0 视为竖排/竖长框（满文竖栏被 PP-OCR 误检的典型形态），丢弃
_VK_MIN_SCORE = 30        # Vulkan 设备 r-score 低于此值不用（参考 Lite 的判据）
_DEDICATED_KW = ("geforce", "rtx", "gtx", "quadro", "tesla", "radeon rx", "radeon pro",
                 "arc a", "arc b", "arc pro")
_INTEGRATED_KW = ("radeon(tm) graphics", "intel", "uhd", "iris", "hd graphics", "vega", "radeon graphics")


# ────────────────────────────────────────────────────────────
# 文字系判据（用于按语言过滤识别行）
# ────────────────────────────────────────────────────────────
def _has_cjk(t):
    for c in t:
        o = ord(c)
        if 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF or 0xF900 <= o <= 0xFAFF:
            return True
    return False


def _has_kana(t):
    for c in t:
        o = ord(c)
        if 0x3040 <= o <= 0x30FF or 0x31F0 <= o <= 0x31FF or 0xFF66 <= o <= 0xFF9F:
            return True
    return False


def _has_greek(t):
    for c in t:
        o = ord(c)
        if 0x0370 <= o <= 0x03FF or 0x1F00 <= o <= 0x1FFF:
            return True
    return False


def _has_latin(t):
    for c in t:
        o = ord(c)
        if ("a" <= c <= "z") or ("A" <= c <= "Z"):
            return True
        if 0x00C0 <= o <= 0x024F and c.isalpha():      # 带变音字母的拉丁扩展
            return True
        if c.isdigit():
            return True
    return False


def line_matches_language(text, lang):
    """按所选第二语言判断这一行是否保留。"""
    if not text or not text.strip():
        return False
    if lang in ("any", "", None):
        return True
    if lang == "ch":
        return _has_cjk(text)
    if lang == "japan":
        return _has_kana(text) or _has_cjk(text)
    if lang == "el":
        return _has_greek(text)
    if lang in _LATIN_CODES:
        return _has_latin(text)
    return True


def language_label(code):
    return _LANG_LABELS.get(code, code or "")


# ────────────────────────────────────────────────────────────
# 过滤：语言 + 排除满文区域
# ────────────────────────────────────────────────────────────
def _inter_area(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return (w * h) if (w > 0 and h > 0) else 0.0


def manchu_cover_ratio(box, manchu_boxes):
    """Vulkan 框被「真实满文词框」（非 screened）覆盖的面积占比。"""
    area = max((box[2] - box[0]) * (box[3] - box[1]), 1.0)
    s = 0.0
    for mb in manchu_boxes:
        s += _inter_area(box, mb)
    return min(s / area, 1.0)


def filter_second_lines(lines, lang="ch", manchu_words=None, exclude_manchu=True, allow_vertical=False):
    """对 Vulkan 返回的行做过滤（不按置信度丢行）。

    lines: [{"box":[x1,y1,x2,y2], "quad":..., "text":..., "score":...}]
    manchu_words: 同一页满文引擎的词列表（含 box / screened）；None 表示不做排除。
    allow_vertical: 竖排识别开关。False 时竖长框（高/宽 > MAX_BOX_ASPECT）丢弃；
                    True 时保留（PP-OCRv6 引擎自带竖排裁剪，竖排汉字能正确读出），
                    并按「横向行在前（引擎顺序）、竖排行在后（列从右到左）」排序。
    返回 (kept, stats)；kept 里每项多了 "vertical": bool。
    """
    manchu_boxes = []
    if exclude_manchu and manchu_words:
        for w in manchu_words:
            if w.get("screened"):
                continue
            b = w.get("box")
            if b and (b[2] > b[0]) and (b[3] > b[1]):
                manchu_boxes.append(b)
    kept = []
    dropped_lang = dropped_manchu = dropped_tall = 0
    for ln in lines:
        text = (ln.get("text") or "").strip()
        if not text:
            continue
        if not line_matches_language(text, lang):
            dropped_lang += 1
            continue
        b = ln.get("box") or [0, 0, 0, 0]
        bw = max(b[2] - b[0], 1e-6)
        bh = max(b[3] - b[1], 0.0)
        is_vert = (bh / bw) > MAX_BOX_ASPECT
        if is_vert and not allow_vertical:
            # 竖长框：未开启竖排识别时丢弃（PP-OCR 只擅长横排；满文竖栏被误检的典型形态）
            dropped_tall += 1
            continue
        if manchu_boxes:
            cov = manchu_cover_ratio(ln["box"], manchu_boxes)
            if cov >= MANCHU_COVER_DROP:
                dropped_manchu += 1
                continue
        item = dict(ln)
        item["vertical"] = bool(is_vert)
        kept.append(item)
    n_vert = sum(1 for x in kept if x.get("vertical"))
    if n_vert:
        horiz = [x for x in kept if not x.get("vertical")]
        vert = sorted([x for x in kept if x.get("vertical")],
                      key=lambda x: -((x["box"][0] + x["box"][2]) / 2.0))   # 竖排：列从右到左
        kept = horiz + vert
    return kept, {"total": len(lines), "kept": len(kept), "lang": dropped_lang,
                  "manchu": dropped_manchu, "tall": dropped_tall, "vertical": n_vert}


# ────────────────────────────────────────────────────────────
# 引擎文件检查
# ────────────────────────────────────────────────────────────
def engine_files_missing(engine_dir=None, model=DEFAULT_MODEL):
    """返回引擎缺失的文件列表（空列表 = 完整可用）。"""
    d = Path(engine_dir or VULKAN_DIR)
    pre = MODEL_PRESETS.get(model, MODEL_PRESETS[DEFAULT_MODEL])
    need = [d / EXE_NAME, d / "opencv_world4110.dll",
            d / "models" / (pre["det"] + ".param"), d / "models" / (pre["det"] + ".bin"),
            d / "models" / (pre["rec"] + ".param"), d / "models" / (pre["rec"] + ".bin"),
            d / "models" / "ppocr_keys_v6.txt"]
    return [str(p.relative_to(d)) for p in need if not p.is_file()]


def _creationflags():
    return getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


def _hidden_startupinfo():
    if os.name != "nt":
        return None
    si = subprocess.STARTUPINFO()
    si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    si.wShowWindow = subprocess.SW_HIDE
    return si


def _read_text(path, limit=4000):
    try:
        with open(path, "rb") as f:
            data = f.read()
        return data[-limit:].decode("utf-8", "ignore")
    except Exception:
        return ""


def _free_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
    finally:
        s.close()


# ────────────────────────────────────────────────────────────
# 引擎
# ────────────────────────────────────────────────────────────
_ACTIVE = []
_ACTIVE_LOCK = threading.Lock()


def _stop_all():
    with _ACTIVE_LOCK:
        items = list(_ACTIVE)
        _ACTIVE.clear()
    for e in items:
        try:
            e.stop()
        except Exception:
            pass


atexit.register(_stop_all)


class VulkanOcrEngine:
    """PP-OCRv6（Vulkan / ncnn）封装。一次启动、串行调用 recognize_pil()，用完 stop()。"""

    def __init__(self, engine_dir=None, model=DEFAULT_MODEL, log=None, num_threads=0,
                 max_side_len=2240, det_thres=0.5, unclip_ratio=1.58, enable_cls=False,
                 prefer_gpu=True):
        self.engine_dir = os.path.abspath(str(engine_dir or VULKAN_DIR))
        self.exe = os.path.join(self.engine_dir, EXE_NAME)
        self.model = model if model in MODEL_PRESETS else DEFAULT_MODEL
        self._log = log
        self._num_threads = int(num_threads or 0)
        self._max_side_len = int(max_side_len)
        self._det_thres = float(det_thres)
        self._unclip_ratio = float(unclip_ratio)
        self._enable_cls = bool(enable_cls)
        self._prefer_gpu = bool(prefer_gpu)

        missing = engine_files_missing(self.engine_dir, self.model)
        if missing:
            raise FileNotFoundError("Vulkan 引擎文件不完整：缺少 " + "、".join(missing))

        self.mode = None            # "gpu" | "cpu"
        self.device_index = None
        self.device_name = ""
        self.device_score = 0
        self.fallback_reason = ""
        self._proc = None
        self._port = None
        self._log_fh = None
        self._started = False
        self._lock = threading.Lock()
        self._cfg_path = os.path.join(self.engine_dir, CONFIG_NAME)
        self._tmpdir = tempfile.mkdtemp(prefix="cathay_vulkan_")
        self._log_path = os.path.join(self._tmpdir, "engine.log")
        self._png_path = os.path.join(self._tmpdir, "page.png")
        self._requests = 0

    # ---------- 日志 ----------
    def _emit(self, msg):
        if callable(self._log):
            try:
                self._log(msg)
            except Exception:
                pass

    # ---------- 配置 ----------
    def _config(self, use_vulkan, dev_index):
        pre = MODEL_PRESETS[self.model]
        n = self._num_threads
        if n <= 0:
            n = min(os.cpu_count() or 4, 6)
        det = {
            "infer_threads": n,
            "model_path": "models/" + pre["det"],
            "padding": 50,
            "max_side_len": self._max_side_len,
            "box_thres": self._det_thres,
            "bitmap_thres": round(self._det_thres * 0.6, 4),
            "unclip_ratio": self._unclip_ratio,
            "fp16": False,
        }
        cls = {
            "infer_threads": min(2, n),
            "reco_threads": n,
            "model_path": "models/" + CLS_MODEL,
            "enable": self._enable_cls,
            "most_angle": True,
            "fp16": False,
        }
        rec = {
            "infer_threads": min(4, n),
            "reco_threads": n,
            "model_path": "models/" + pre["rec"],
            "keys_path": "models/" + pre["keys"],
            "fp16": False,
        }
        if use_vulkan:
            for sec in (det, cls, rec):
                sec["use_vulkan"] = True
                sec["gpu_device_index"] = int(dev_index)
        return {"save": False, "det": det, "cls": cls, "rec": rec}

    def _write_config(self, use_vulkan, dev_index):
        with open(self._cfg_path, "w", encoding="utf-8") as f:
            json.dump(self._config(use_vulkan, dev_index), f, ensure_ascii=False)

    # ---------- 启动 ----------
    def start(self):
        """启动引擎：优先 Vulkan GPU（自动挑独显），失败/无卡时退回 CPU（pipe）。"""
        if self._started:
            return self
        if self._prefer_gpu:
            try:
                devs = self.probe_devices()
                best = self.pick_device(devs)
                if best is None:
                    self.fallback_reason = ("未发现可用的 Vulkan 独立显卡（探测到：%s）"
                                            % ("；".join("%s r=%s" % (d["name"], d["score"]) for d in devs) or "无"))
                else:
                    self._start_server(best["index"], best["name"], best.get("score", 0))
                    self._started = True
                    with _ACTIVE_LOCK:
                        _ACTIVE.append(self)
                    return self
            except Exception as e:
                self.fallback_reason = "Vulkan GPU 启动失败：%s" % e
        self.fallback_reason = self.fallback_reason or "按设置使用 CPU"
        self._write_config(False, -1)
        self.mode = "cpu"
        self.device_index = None
        self.device_name = "CPU（ncnn）"
        self._started = True
        with _ACTIVE_LOCK:
            _ACTIVE.append(self)
        return self

    def probe_devices(self, timeout=25):
        """用 pipe + --vulkan 探针列出 Vulkan 设备（[序号 名称] … r-score）。"""
        self._write_config(True, -1)
        p = subprocess.run(
            [self.exe, "-m", "pipe", "--vulkan", "-c", self._cfg_path],
            input=b'{"img_path":""}\n', stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            cwd=self.engine_dir, timeout=timeout, creationflags=_creationflags(),
            startupinfo=_hidden_startupinfo())
        text = (p.stdout or b"").decode("utf-8", "ignore") + "\n" + (p.stderr or b"").decode("utf-8", "ignore")
        devs = []
        seen = set()
        for m in re.finditer(r"\[(\d+) (.+?)\]\s+.*r-score=(\d+)", text):
            idx, name, score = int(m.group(1)), m.group(2).strip(), int(m.group(3))
            if (idx, name) in seen:
                continue
            seen.add((idx, name))
            low = name.lower()
            dedicated = any(k in low for k in _DEDICATED_KW)
            if not dedicated and any(k in low for k in _INTEGRATED_KW):
                dedicated = False
            elif not dedicated:
                dedicated = True
            devs.append({"index": idx, "name": name, "score": score, "dedicated": dedicated})
        self._emit("[混排] Vulkan 设备探测：" + ("；".join("[%d] %s（%s，r-score=%d）" % (
            d["index"], d["name"], "独显" if d["dedicated"] else "核显/其它", d["score"]) for d in devs) or "无"))
        return devs

    @staticmethod
    def pick_device(devs):
        """挑显卡：独显优先、r-score 高者优先；核显仅在 r-score ≥ 30 且没有独显时兜底。"""
        if not devs:
            return None
        ok = [d for d in devs if d.get("score", 0) >= _VK_MIN_SCORE]
        if not ok:
            return None
        ded = [d for d in ok if d.get("dedicated")]
        pool = ded or ok
        return max(pool, key=lambda d: d.get("score", 0))

    def _start_server(self, dev_index, dev_name, score):
        if self._proc is not None:
            self._terminate_proc()
        self._write_config(True, dev_index)
        self._port = _free_port()
        try:
            self._log_fh = open(self._log_path, "wb")
            out = self._log_fh
        except Exception:
            out = subprocess.DEVNULL
            self._log_fh = None
        cmd = [self.exe, "-m", "tcp", "-c", self._cfg_path, "-p", str(self._port)]
        self._proc = subprocess.Popen(
            cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=out, cwd=self.engine_dir,
            creationflags=_creationflags(), startupinfo=_hidden_startupinfo())
        t0 = time.time()
        while time.time() - t0 < 30:
            if self._server_alive():
                self.mode = "gpu"
                self.device_index = int(dev_index)
                self.device_score = int(score or 0)
                name = dev_name or ""
                logtxt = _read_text(self._log_path)
                m = re.search(r"using Vulkan device (\d+): (.+)", logtxt)
                if m:
                    name = m.group(2).strip()
                self.device_name = name
                self._emit("[混排] Vulkan 服务已就绪（%.2fs）：device %d · %s"
                           % (time.time() - t0, self.device_index, self.device_name))
                return
            if self._proc.poll() is not None:
                tail = _read_text(self._log_path, 600).strip().splitlines()
                self._terminate_proc()
                raise RuntimeError("引擎进程提前退出（code=%s）%s"
                                   % (self._proc.returncode if self._proc else "?",
                                      ("：" + tail[-1][:200]) if tail else ""))
            time.sleep(0.1)
        self._terminate_proc()
        raise RuntimeError("等待服务就绪超时（30s）")

    def _server_alive(self):
        if not self._port:
            return False
        try:
            with socket.create_connection(("127.0.0.1", self._port), timeout=0.5):
                return True
        except Exception:
            return False

    def _terminate_proc(self):
        p = self._proc
        self._proc = None
        if p is not None:
            try:
                if p.poll() is None:
                    p.terminate()
                    try:
                        p.wait(timeout=5)
                    except Exception:
                        p.kill()
            except Exception:
                pass
        try:
            if self._log_fh is not None:
                self._log_fh.close()
        except Exception:
            pass
        self._log_fh = None

    def stop(self):
        self._terminate_proc()
        self._started = False
        self.mode = None
        with _ACTIVE_LOCK:
            if self in _ACTIVE:
                _ACTIVE.remove(self)
        try:
            if os.path.exists(self._cfg_path):
                os.remove(self._cfg_path)
        except Exception:
            pass
        try:
            for n in os.listdir(self._tmpdir):
                try:
                    os.remove(os.path.join(self._tmpdir, n))
                except Exception:
                    pass
            os.rmdir(self._tmpdir)
        except Exception:
            pass

    def backend_desc(self):
        if self.mode == "gpu":
            return "Vulkan GPU · %s（device %s）· PP-OCRv6 medium" % (self.device_name, self.device_index)
        return "CPU · ncnn（未用 Vulkan）· PP-OCRv6 medium"

    # ---------- 请求 ----------
    def _parse_response(self, text):
        i = text.find("{")
        if i < 0:
            raise RuntimeError("引擎返回内容无法解析：%r" % text[:120])
        # 取第一个完整 JSON 对象
        depth = 0
        end = -1
        for k in range(i, len(text)):
            ch = text[k]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = k + 1
                    break
        raw = text[i:end] if end > 0 else text[i:]
        r = json.loads(raw)
        code = r.get("code")
        if code == 200:
            return r.get("data", []) or []
        if code in (300, 400):
            return []
        raise RuntimeError("引擎返回错误 code=%s：%s" % (code, str(r.get("error") or r.get("data"))[:200]))

    def _tcp_request(self, img_path, timeout=180):
        with socket.create_connection(("127.0.0.1", self._port), timeout=timeout) as sock:
            sock.settimeout(timeout)
            sock.sendall(json.dumps({"img_path": img_path}).encode("utf-8"))
            chunks = []
            while True:
                try:
                    ch = sock.recv(65536)
                except socket.timeout:
                    raise RuntimeError("识别超时（%ss）" % timeout)
                if not ch:
                    break
                chunks.append(ch)
        return self._parse_response(b"".join(chunks).decode("utf-8", "ignore"))

    def _pipe_request(self, img_path, timeout=180):
        self._write_config(False, -1)
        p = subprocess.Popen(
            [self.exe, "-m", "pipe", "-c", self._cfg_path],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            cwd=self.engine_dir, creationflags=_creationflags(), startupinfo=_hidden_startupinfo())
        try:
            out, err = p.communicate((json.dumps({"img_path": img_path}) + "\n").encode("utf-8"), timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                p.kill()
            except Exception:
                pass
            raise RuntimeError("识别超时（%ss）" % timeout)
        if p.returncode != 0:
            raise RuntimeError("CPU 引擎退出码 %s：%s" % (p.returncode, (err or b"").decode("utf-8", "ignore")[:200]))
        return self._parse_response((out or b"").decode("utf-8", "ignore"))

    def _request(self, img_path, timeout=180):
        if self.mode == "gpu":
            try:
                return self._tcp_request(img_path, timeout)
            except Exception as e:
                # 服务可能已崩溃：重拉一次；仍失败则抛出
                self._emit("[混排] Vulkan 服务异常，尝试重启：%s" % e)
                try:
                    if self._proc is None or self._proc.poll() is not None:
                        self._start_server(self.device_index, self.device_name, self.device_score)
                    return self._tcp_request(img_path, timeout)
                except Exception as e2:
                    raise RuntimeError("Vulkan 识别失败：%s" % e2)
        return self._pipe_request(img_path, timeout)

    # ---------- 识别 ----------
    def recognize_pil(self, pil_img, timeout=180):
        """识别一整页（PIL RGB 图）。返回 {width, height, lines, seconds, backend}。

        lines: [{"box": [x1,y1,x2,y2], "quad": [[x,y]x4], "text": str, "score": float}]
        """
        if not self._started:
            self.start()
        w, h = pil_img.size
        with self._lock:
            try:
                pil_img.convert("RGB").save(self._png_path, "PNG")
            except Exception:
                # 临时目录不可写时的兜底：放到系统临时目录
                self._png_path = os.path.join(tempfile.gettempdir(), "cathay_vulkan_page_%d.png" % os.getpid())
                pil_img.convert("RGB").save(self._png_path, "PNG")
            img_path = self._png_path.replace("\\", "/")
            t0 = time.time()
            data = self._request(img_path, timeout)
            secs = time.time() - t0
            self._requests += 1
            self._cleanup_stale_cfg = False
        lines = []
        for it in data:
            text = (it.get("text") or "").strip()
            if not text:
                continue
            quad = it.get("box") or []
            if len(quad) >= 4:
                xs = [float(p[0]) for p in quad[:4]]
                ys = [float(p[1]) for p in quad[:4]]
                box = [min(xs), min(ys), max(xs), max(ys)]
            elif len(quad) == 4 and not isinstance(quad[0], (list, tuple)):
                box = [float(v) for v in quad]
            else:
                continue
            lines.append({"box": box, "quad": quad, "text": text,
                          "score": float(it.get("score", 0.0) or 0.0)})
        return {"width": int(w), "height": int(h), "lines": lines, "seconds": secs,
                "backend": self.mode}
