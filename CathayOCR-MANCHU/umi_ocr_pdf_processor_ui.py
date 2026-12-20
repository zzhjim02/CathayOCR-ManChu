# -*- coding: utf-8 -*-
"""
CathayOCR 满文专版 (Manchu Edition) v0.3.0
==========================================
基于 CathayOCR Lite v1.3.5 的界面与 PDF 处理链路改造：
  · 只内置一个满文模型：Manchu OCR Lite 的 ONNX 模型（YOLOv8m 词框检测 + CRNN 识别）
  · 本地推理（ONNX Runtime）：CPU 多线程，或 DirectML GPU 加速（NVIDIA / AMD / Intel）
  · 混合处理模式（开关，默认关）：满文识别并导出后，再用 Vulkan + PP-OCRv6（ncnn，与 Lite 同款）
    识别与满文混排的第二语言（中 / 日 / 英 / 拉丁语系 / 希腊文等），把结果追加到每页 TXT 与
    双层 PDF 的透明文字层——不覆盖满文原文
  · 输入：PDF、PNG、JPG、TIFF、BMP、WEBP（可拖放文件夹）
  · 输出：<名称>_result.txt（转写 / 满文原文 [+ 第二语言]）、<名称>_layered.pdf（双层可搜索 PDF）、
          可选 <名称>_words.csv（逐词坐标与置信度，仅在勾选「导出逐词 CSV」时生成）

模型来源：HKUST manchu.ai 的 Manchu OCR Lite（ocr.manchu.ai）浏览器端模型，
文件 manchu-ocr-lite-v4a_yolo-bqtz_crnn-aocha441940.onnx（151,757,601 字节）。
"""

import os
import sys
import io
import time
import json
import traceback
import threading
from pathlib import Path

# 便携 Python 带 python310._pth（隔离模式），不会自动把脚本所在目录加入 sys.path。
# 由启动器以子进程直接运行本文件时，必须显式加入，否则同目录的 manchu_engine 等模块无法导入。
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

# ── 关键：先加载 onnxruntime，再往 PATH 里加 Qt5\bin ──
# Qt5\bin 里有若干与 ONNX Runtime 依赖同名的 DLL（zlib/ssl 等），先加 Qt 路径会导致
# onnxruntime_pybind11_state 报「DLL 初始化例程失败」。这里在进程最早期把 ONNX Runtime
# 载入内存，之后 Qt 路径怎么改都不影响它。
try:
    import onnxruntime as _ORT_PRELOADED  # noqa: F401
    _ORT_IMPORT_ERROR = None
except Exception as _e:  # pragma: no cover
    _ORT_PRELOADED = None
    _ORT_IMPORT_ERROR = _e

# ── Qt 平台插件路径：必须在导入 PyQt5.QtWidgets 之前设置（路径含中文时离屏/打包运行都需要）──
try:
    import PyQt5
    _pyqt_dir = os.path.dirname(PyQt5.__file__)
    _qt_bin = os.path.join(_pyqt_dir, "Qt5", "bin")
    _qt_plugins = os.path.join(_pyqt_dir, "Qt5", "plugins", "platforms")
    if os.path.isdir(_qt_bin):
        os.environ["PATH"] = _qt_bin + os.pathsep + os.environ.get("PATH", "")
    if os.path.isdir(_qt_plugins):
        os.environ.setdefault("QT_QPA_PLATFORM_PLUGIN_PATH", _qt_plugins)
except Exception:
    pass

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QPushButton, QLabel, QLineEdit, QTextEdit, QFileDialog, QProgressBar,
    QGroupBox, QMessageBox, QComboBox, QCheckBox, QRadioButton, QButtonGroup,
    QListWidget, QListWidgetItem, QShortcut, QAbstractItemView, QFrame, QSplitter,
)
from PyQt5.QtCore import QThread, pyqtSignal, Qt, QTimer, QSettings, QObject
from PyQt5.QtGui import QFont, QColor, QIcon, QKeySequence, QBrush

import fitz  # PyMuPDF
from PIL import Image

APP_NAME = "CathayOCR 满文专版"
APP_VERSION = "v0.3.0"
APP_TITLE = f"{APP_NAME} {APP_VERSION}"

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
MODEL_PATH = ROOT_DIR / "models" / "manchu-ocr-lite-v4a.onnx"
ALPHABET_PATH = ROOT_DIR / "models" / "idx2char.json"
VULKAN_DIR = ROOT_DIR / "ncnn" / "PPOCR-ncnn-Vulkan"
FONT_PATH = SCRIPT_DIR / "fonts" / "NotoSansMongolian-Regular.ttf"
LOG_DIR = ROOT_DIR / "logs"

SUPPORTED_EXTS = (".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp")
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp")

_RESULT_OK_CODES = (100, 101)

# 渲染宽度档位（页面渲染成多少像素宽的图像再送进模型；模型内部还会归一到 1800~4000）
RENDER_PRESETS = [
    ("快速（2000 px 宽）", 2000),
    ("标准（2600 px 宽）", 2600),
    ("精细（3400 px 宽）", 3400),
]

# ────────────────────────────────────────────────────────────
# 全局日志：stdout + 日志文件 + 界面信号
# ────────────────────────────────────────────────────────────
class _LogBus(QObject):
    """把日志从任意线程安全地送到界面（队列连接）。"""
    line = pyqtSignal(str)


_LOG_BUS = None
_LOG_FILE = None
_LOG_LOCK = threading.Lock()


def _open_log_file():
    global _LOG_FILE
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        p = LOG_DIR / ("CathayOCR-Manchu-%s.log" % time.strftime("%Y-%m-%d"))
        _LOG_FILE = open(p, "a", encoding="utf-8")
    except Exception:
        _LOG_FILE = None


def log(msg):
    text = str(msg)
    with _LOG_LOCK:
        try:
            print(text, flush=True)
        except Exception:
            pass
        if _LOG_FILE is not None:
            try:
                _LOG_FILE.write("[%s] %s\n" % (time.strftime("%H:%M:%S"), text))
                _LOG_FILE.flush()
            except Exception:
                pass
    if _LOG_BUS is not None:
        try:
            _LOG_BUS.line.emit(text)
        except Exception:
            pass


import contextlib


@contextlib.contextmanager
def _suppress_mupdf_warnings():
    """临时压制 MuPDF 的 PDF 结构语法警告（不影响识别结果）"""
    devnull = os.open(os.devnull, os.O_WRONLY)
    old_stderr = os.dup(2)
    os.dup2(devnull, 2)
    os.close(devnull)
    try:
        yield
    finally:
        os.dup2(old_stderr, 2)
        os.close(old_stderr)


if hasattr(fitz, "TOOLS") and hasattr(fitz.TOOLS, "set_log_level"):
    try:
        fitz.TOOLS.set_log_level(40)
    except Exception:
        pass


def _fmt_size(n):
    try:
        n = float(n)
        if n < 1024:
            return "%d B" % n
        if n < 1024 * 1024:
            return "%.1f KB" % (n / 1024.0)
        return "%.1f MB" % (n / 1048576.0)
    except Exception:
        return "?"


# ────────────────────────────────────────────────────────────
# 满文结果 → TXT / CSV / 双层 PDF
# ────────────────────────────────────────────────────────────
def _page_txt_lines(words, mode):
    """按 (col, note, half) 分组成行。mode: roman / script / both。"""
    if mode == "roman":
        return _grouped_lines(words, "roman")
    if mode == "script":
        return _grouped_lines(words, "script")
    out = []
    r = _grouped_lines(words, "roman")
    s = _grouped_lines(words, "script")
    if r:
        out.append("【穆麟德转写】")
        out.extend(r)
    if s:
        if out:
            out.append("")
        out.append("【满文原文】")
        out.extend(s)
    return out


def _grouped_lines(words, field):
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
        cur.append(x.get(field, ""))
    if cur:
        lines.append(" ".join(cur))
    return [ln for ln in lines if ln.strip()]


def _csv_escape(v):
    v = str(v)
    if any(c in v for c in '",\n'):
        return '"' + v.replace('"', '""') + '"'
    return v


def write_csv(path, page_results):
    """逐词 CSV（与 Manchu OCR Lite 的 toCSV 列基本对齐）。"""
    header = ["page", "word_index", "col_id", "row_id", "size_class", "note_id", "note_half",
              "x1", "y1", "x2", "y2", "conf", "flag", "script", "roman", "read_as",
              "rec_conf", "screened"]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        f.write(",".join(header) + "\n")
        for pn in sorted(page_results.keys()):
            pr = page_results[pn]
            for w in pr.get("words", []):
                b = w["box"]
                row = [pn + 1, w.get("idx", 0), w.get("col", 0), w.get("pos", 0),
                       w.get("size", "normal"), w.get("note", 0), w.get("half", ""),
                       "%.1f" % b[0], "%.1f" % b[1], "%.1f" % b[2], "%.1f" % b[3],
                       "%.4f" % w.get("conf", 0.0), "1" if w.get("flag") else "",
                       w.get("script", ""), w.get("roman", ""), w.get("readAs", ""),
                       ("%.4f" % w["rec"]) if w.get("rec") is not None else "",
                       "non-manchu?" if w.get("screened") else ""]
                f.write(",".join(_csv_escape(v) for v in row) + "\n")


def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _insert_word_layer(page, text, box, layer, fonts, fitz_mod):
    """在 PDF 页面写入一个不可见词（透明文字层）。

    layer='roman'  → 横排（内置 CJK 字体），文本可被搜索/提取
    layer='script' → 竖排 rotate=270（Noto Sans Mongolian，覆盖满文字符）
    """
    if not text or not text.strip():
        return
    rect = page.rect
    x0 = _clamp(float(box[0]), rect.x0, rect.x1)
    x1 = _clamp(float(box[2]), rect.x0, rect.x1)
    y0 = _clamp(float(box[1]), rect.y0, rect.y1)
    y1 = _clamp(float(box[3]), rect.y0, rect.y1)
    bw = max(x1 - x0, 1.0)
    bh = max(y1 - y0, 1.0)
    try:
        if layer == "script":
            font = fonts["manchu"]
            fs_raw = font.text_length(text, fontsize=1.0) or 1.0
            fs = _clamp(min(bw * 0.95, (bh / fs_raw) * 0.95), 3.0, 48.0)
            tw = fs_raw * fs                      # 竖排时文字沿 y 方向延伸
            py = y0
            if py + tw > rect.y1:                 # 超出页底 → 上移回页内（否则会被裁剪、无法检索）
                py = max(rect.y0, min(y1, rect.y1) - tw)
            pt = fitz_mod.Point(x0, py) * page.derotation_matrix
            page.insert_text(pt, text, fontsize=fs, fontname="FManchu",
                             rotate=270, render_mode=3)
        else:
            font = fonts["cjk"]
            fs = _clamp(min(bh * 0.9, bw * 1.2), 3.0, 36.0)
            fs_raw = font.text_length(text, fontsize=1.0) or 1.0
            tw = fs_raw * fs                      # 横排时文字沿 x 方向延伸
            px = x0
            if px + tw > rect.x1:                 # 超出页右边界 → 左移回页内
                px = max(rect.x0, min(x1, rect.x1) - tw)
            pt = fitz_mod.Point(px, y1) * page.derotation_matrix
            page.insert_text(pt, text, fontsize=fs, fontname="FCJK",
                             rotate=page.rotation, render_mode=3)
    except Exception:
        pass


def _insert_page_fonts(page, fonts):
    """给页面挂上需要的字体（同一页只挂一次）。"""
    if fonts.get("manchu") is not None:
        page.insert_font(fontname="FManchu", fontbuffer=fonts["manchu"].buffer)
    page.insert_font(fontname="FCJK", fontbuffer=fonts["cjk"].buffer)


def write_layered_pdf(input_path, output_path, page_results, total_pages, layer,
                      overwrite_ocr, et, fonts, fitz_mod):
    """把识别结果写回原 PDF（透明文字层），得到可搜索的双层 PDF。输入也可以是图片。"""
    with _suppress_mupdf_warnings():
        doc = fitz_mod.open(input_path)
    input_name = Path(input_path).stem
    try:
        # 图片文件被 PyMuPDF 当作文档打开时不是 PDF（不能加字）；先转成 PDF
        if not doc.is_pdf:
            _pdf_bytes = doc.convert_to_pdf()
            doc.close()
            doc = fitz_mod.open("pdf", _pdf_bytes)
        if overwrite_ocr:
            for pg in doc:
                try:
                    pg.add_redact_annot(pg.rect)
                    pg.apply_redactions(images=fitz_mod.PDF_REDACT_IMAGE_NONE,
                                        graphics=fitz_mod.PDF_REDACT_LINE_ART_NONE)
                except Exception:
                    pass
        for pn in sorted(page_results.keys()):
            if pn < 0 or pn >= len(doc):
                continue
            pr = page_results[pn]
            page = doc[pn]
            # 识别坐标空间（PDF 页面 pt 或 图片原始像素）→ 输出 PDF 页面坐标
            src_w = float(pr.get("width") or page.rect.width) or 1.0
            src_h = float(pr.get("height") or page.rect.height) or 1.0
            sx = page.rect.width / src_w
            sy = page.rect.height / src_h
            try:
                page.clean_contents()
            except Exception:
                pass
            wrote_font = False
            for w in pr.get("words", []):
                text = w.get("script", "") if layer == "script" else w.get("roman", "")
                if not text.strip():
                    continue
                if not wrote_font:
                    _insert_page_fonts(page, fonts)
                    wrote_font = True
                b = w["box"]
                pts = [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy]
                _insert_word_layer(page, text, pts, layer, fonts, fitz_mod)
        doc.set_metadata({
            "title": f"{input_name} - Manchu OCR Layered PDF",
            "author": f"{APP_NAME} {APP_VERSION}",
            "subject": f"Manchu OCR extracted on {et}",
            "creator": f"{APP_NAME} - ManchuOCR Lite v4a (YOLOv8m + CRNN, ONNX Runtime CPU/DirectML)",
        })
        try:
            if len(doc) <= 2000:
                doc.save(output_path, deflate=True, garbage=3)
            else:
                doc.save(output_path, deflate=True, garbage=1)
        except Exception as e:
            log("[双层PDF] 保存失败（%s），改用普通保存重试…" % e)
            try:
                doc.save(output_path)
            except Exception as e2:
                log("[双层PDF] 重试仍失败：%s" % e2)
    finally:
        try:
            doc.close()
        except Exception:
            pass


# ────────────────────────────────────────────────────────────
# 单文件处理
# ────────────────────────────────────────────────────────────
def _render_page_pil(doc, pn, is_image, target_w):
    """把文档第 pn 页渲染成 PIL RGB 图（满文识别与第二语言识别共用，保证坐标空间一致）。"""
    page = doc[pn]
    pw, ph = page.rect.width, page.rect.height
    if is_image:
        # PyMuPDF 把图片文档按 96dpi 记尺寸（1 像素 = 0.75 pt）；×4/3 还原原始像素分辨率。
        # 多帧 TIFF 在这里天然按页展开。
        scale = 4.0 / 3.0
    else:
        scale = target_w / max(pw, 1.0)
    # 超高/超大页面保护：总像素不超过 60MP
    max_px = 60_000_000.0
    if pw * ph * scale * scale > max_px:
        scale = (max_px / max(pw * ph, 1.0)) ** 0.5
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def _build_txt(input_name, total_pages, page_results, mode, opts, et,
               second=None, mix_label="", engine_name=""):
    """生成 TXT 内容。second 为 None 时只是满文结果；给出 dict(pn → lines|None) 时，
    在每页满文块之后追加「第二语言」块（满文原文一字不改）。"""
    out = []
    out.append("OCR文本提取结果（满文）\n")
    out.append("=" * 60 + "\n")
    out.append(f"源文件: {input_name}\n")
    out.append(f"总页数: {total_pages}\n")
    out.append(f"识别模型: Manchu OCR Lite v4a（YOLOv8m 检测 + Aocha-CRNN 识别）\n")
    out.append(f"渲染宽度: {opts.get('target_width', 2600)} px\n")
    out.append(f"提取时间: {et}\n")
    if second is not None:
        out.append(f"第二语言: {mix_label}（{engine_name or 'Vulkan · PP-OCRv6'}）"
                   f"—— 结果追加在各页满文之后，不覆盖满文原文\n")
    out.append("=" * 60 + "\n\n")
    for pn in sorted(page_results.keys()):
        words = page_results[pn]["words"]
        out.append("\n" + "=" * 60 + "\n")
        out.append(f"第 {pn + 1} 页\n")
        out.append("=" * 60 + "\n\n")
        if not words:
            out.append("（本页未识别到满文）\n")
        else:
            out.append("\n".join(_page_txt_lines(words, mode)) + "\n")
        if second is not None and pn in second:
            out.append("\n")
            out.append(f"【第二语言 · {mix_label}】\n")
            lines = second[pn]
            if lines is None:
                out.append("（本页第二语言识别失败，详见日志）\n")
            elif not lines:
                out.append("（本页未识别到第二语言文字）\n")
            else:
                out.append("\n".join(x["text"] for x in lines) + "\n")
    return "".join(out)


def append_second_language_pdf(pdf_path, second, page_results, lang_label, et, fonts, fitz_mod):
    """把第二语言识别结果作为**额外**的透明文字层追加进已有的双层 PDF（不删除、不改动满文文字层）。

    返回 (追加页数, 追加行数)。
    """
    with _suppress_mupdf_warnings():
        doc = fitz_mod.open(pdf_path)
    try:
        pages_added = 0
        lines_added = 0
        for pn in sorted(second.keys()):
            lines = second.get(pn)
            if not lines or pn < 0 or pn >= len(doc):
                continue
            pr = page_results.get(pn, {})
            page = doc[pn]
            src_w = float(pr.get("width") or page.rect.width) or 1.0
            src_h = float(pr.get("height") or page.rect.height) or 1.0
            sx = page.rect.width / src_w
            sy = page.rect.height / src_h
            try:
                page.clean_contents()
            except Exception:
                pass
            # insert_font 同名重复插入是幂等的：满文页已有 FCJK，无满文词的页在这里补上
            _insert_page_fonts(page, fonts)
            n = 0
            for ln in lines:
                b = ln["box"]
                pts = [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy]
                _insert_word_layer(page, ln["text"], pts, "roman", fonts, fitz_mod)
                n += 1
            if n:
                pages_added += 1
                lines_added += n
        md = doc.metadata or {}
        subj = md.get("subject") or ""
        md["subject"] = (subj + " + second language (%s)" % lang_label).strip()
        kw = (md.get("keywords") or "").strip()
        add_kw = "second-language: %s (Vulkan PP-OCRv6)" % lang_label
        md["keywords"] = (kw + "; " + add_kw) if kw else add_kw
        doc.set_metadata(md)
        tmp = pdf_path + ".mix.tmp"
        try:
            doc.save(tmp, deflate=True, garbage=3)
        except Exception:
            doc.save(tmp)
        try:
            doc.close()
        except Exception:
            pass
        os.replace(tmp, pdf_path)
        return pages_added, lines_added
    finally:
        try:
            doc.close()
        except Exception:
            pass


def _run_mixed_pass(mix_engine, doc, is_image, target_w, page_results, total_pages, opts,
                    cancel_cb, pause_cb, status_cb, name=""):
    """第二语言识别（Vulkan · PP-OCRv6）：逐页重新渲染 → 识别 → 语言过滤 + 排除满文区域。

    返回 dict(pn → [line,...] | None)；取消时返回 None。
    """
    from vulkan_ocr import filter_second_lines, language_label
    lang = opts.get("mix_lang", "ch")
    excl = bool(opts.get("mix_exclude", False))
    vert = bool(opts.get("mix_vertical", False))
    second = {}
    t0 = time.time()
    total_kept = 0
    for pn in range(total_pages):
        if cancel_cb():
            return None
        pause_cb()
        if cancel_cb():
            return None
        if status_cb:
            status_cb("混合处理：第二语言识别 %s 第 %d/%d 页…" % (name, pn + 1, total_pages))
        try:
            t1 = time.time()
            pil = _render_page_pil(doc, pn, is_image, target_w)
            res = mix_engine.recognize_pil(pil)
            kept, st = filter_second_lines(res.get("lines", []), lang,
                                           manchu_words=page_results[pn].get("words", []),
                                           exclude_manchu=excl, allow_vertical=vert)
            second[pn] = kept
            total_kept += len(kept)
            log("[混排] 第 %d/%d 页 · 第二语言 %d 行（原始 %d 行；语言过滤 %d · 竖框丢弃 %d · 排除满文区 %d%s）· 引擎 %.2fs · 合计 %.1fs"
                % (pn + 1, total_pages, len(kept), st["total"], st["lang"], st.get("tall", 0),
                   st["manchu"], (" · 竖排保留 %d" % st["vertical"]) if vert else "",
                   res.get("seconds", 0.0), time.time() - t1))
        except Exception as e:
            second[pn] = None
            log("[混排] 第 %d/%d 页识别失败：%s" % (pn + 1, total_pages, e))
            traceback.print_exc()
    second["_total"] = total_kept
    second["_seconds"] = time.time() - t0
    return second


def _is_image_file(path):
    return Path(path).suffix.lower() in IMAGE_EXTS


def process_one_file(engine, input_path, output_dir, opts, progress_cb, cancel_cb, pause_cb,
                     mix_engine=None, status_cb=None):
    """处理一个 PDF / 图片文件。返回 (pdf_path, txt_path, csv_path)。取消返回 None。"""
    from manchu_engine import to_txt_lines  # noqa: F401  （兼容留用）

    input_name = Path(input_path).stem
    is_image = _is_image_file(input_path)
    et = time.strftime("%Y-%m-%d %H:%M:%S")
    log("\n" + "=" * 66)
    log("[文件] %s" % input_path)
    t_file = time.time()
    page_results = {}
    with _suppress_mupdf_warnings():
        doc = fitz.open(input_path)
    total_pages = len(doc)
    log("[文件] %d页 · %s" % (total_pages, "图片" if is_image else "PDF"))
    target_w = int(opts.get("target_width", 2600))
    for pn in range(total_pages):
        if cancel_cb():
            log("[取消] 已停止：%s" % os.path.basename(input_path))
            return None
        pause_cb()
        if cancel_cb():
            log("[取消] 已停止：%s" % os.path.basename(input_path))
            return None
        t0 = time.time()
        pil = _render_page_pil(doc, pn, is_image, target_w)
        res = engine.recognize_pil(pil, order=True,
                                   sizes=bool(opts.get("small_script")),
                                   hide_non_manchu=bool(opts.get("hide_non_manchu")))
        words = res.get("words", [])
        infer_s = res.get("infer_seconds", 0.0)
        # 注意：words 的 box 坐标在「渲染后的图像像素」空间，所以这里记 pil 的宽高
        # （写回 PDF 时 页面pt = 像素 × 页宽pt / 图像宽px）
        page_results[pn] = {"words": words, "width": pil.width, "height": pil.height}
        log("[识别] 第 %d/%d 页 · %d 词 · 推理 %.2fs · 合计 %.1fs"
            % (pn + 1, total_pages, len(words), infer_s, time.time() - t0))
        progress_cb(pn + 1, total_pages)
        # DirectML 内存池只增不减：每 N 页重建一次显卡会话把它归还（阈值与说明见 manchu_engine.GPU_RECYCLE_PAGES）
        try:
            engine.note_page()
        except Exception:
            pass
    if cancel_cb():
        return None

    try:
        # ── 第一步：满文结果导出（TXT / CSV / 双层 PDF）──
        txt_path = os.path.join(output_dir, f"{input_name}_result.txt")
        mode = opts.get("text_mode", "both")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(_build_txt(input_name, total_pages, page_results, mode, opts, et))

        # ── CSV（默认不导出；勾选「导出逐词 CSV」时才写）──
        csv_path = ""
        if opts.get("write_csv", False):
            csv_path = os.path.join(output_dir, f"{input_name}_words.csv")
            try:
                write_csv(csv_path, page_results)
                log("[CSV] 逐词表 → %s" % csv_path)
            except Exception as e:
                log("[CSV] 写入失败（忽略）：%s" % e)
                csv_path = ""

        # ── 双层 PDF ──
        layer = opts.get("pdf_layer", "script")
        pdf_path = ""
        fonts = {"cjk": engine_cjk_font(), "manchu": engine_manchu_font()}
        if layer != "none":
            pdf_path = os.path.join(output_dir, f"{input_name}_layered.pdf")
            import fitz as _fitz_mod
            try:
                write_layered_pdf(input_path, pdf_path, page_results, total_pages, layer,
                                  bool(opts.get("overwrite_ocr")), et, fonts, _fitz_mod)
                log("[双层PDF] 文字层=%s → %s" % ("满文原文" if layer == "script" else "穆麟德转写", pdf_path))
            except Exception as e:
                log("[双层PDF] 生成失败：%r" % (e,))
                pdf_path = ""

        total_words = sum(len(pr["words"]) for pr in page_results.values())

        # ── 第二步（开关）：混合处理模式 —— Vulkan · PP-OCRv6 识别第二语言并追加 ──
        if opts.get("mix_mode") and mix_engine is not None:
            from vulkan_ocr import language_label
            mix_label = language_label(opts.get("mix_lang", "ch"))
            log("[混排] 第二语言：%s · 引擎：%s" % (mix_label, mix_engine.backend_desc()))
            second = _run_mixed_pass(mix_engine, doc, is_image, target_w, page_results, total_pages,
                                     opts, cancel_cb, pause_cb, status_cb, name=os.path.basename(input_path))
            if second is None:
                log("[取消] 已停止：%s" % os.path.basename(input_path))
                return None
            mix_lines = second.pop("_total", 0)
            mix_secs = second.pop("_seconds", 0.0)
            # 1) TXT：满文部分原样保留，每页之后追加第二语言块
            try:
                with open(txt_path, "w", encoding="utf-8") as f:
                    f.write(_build_txt(input_name, total_pages, page_results, mode, opts, et,
                                       second=second, mix_label=mix_label,
                                       engine_name="Vulkan · PP-OCRv6"))
                log("[混排] 已追加到 TXT（每页满文之后，不覆盖原文）")
            except Exception as e:
                log("[混排] 追加到 TXT 失败：%r" % (e,))
            # 2) PDF：追加额外的透明文字层（保留原满文文字层）
            if pdf_path:
                import fitz as _fitz_mod
                try:
                    npg, nwd = append_second_language_pdf(pdf_path, second, page_results, mix_label,
                                                          et, fonts, _fitz_mod)
                    log("[混排] 已追加到双层 PDF：%d 页 / %d 行透明文字层（满文文字层未改动）" % (npg, nwd))
                except Exception as e:
                    log("[混排] 追加到 PDF 失败（TXT 已含第二语言结果）：%r" % (e,))
            else:
                log("[混排] 未生成双层 PDF，第二语言结果仅写入 TXT")
            log("[混排] 完成：第二语言 %d 行 · 混排阶段耗时 %.1fs" % (mix_lines, mix_secs))

        log("[完成] %s · %d 页 · %d 词 · 耗时 %.1fs" % (os.path.basename(input_path), total_pages, total_words, time.time() - t_file))
        log("[输出] TXT: %s" % txt_path)
        if pdf_path:
            log("[输出] PDF: %s" % pdf_path)
        if csv_path:
            log("[输出] CSV: %s" % csv_path)
        return pdf_path, txt_path, csv_path
    finally:
        if doc is not None:
            try:
                doc.close()
            except Exception:
                pass


_FONT_CACHE = {}


def engine_cjk_font():
    import fitz as _f
    if "cjk" not in _FONT_CACHE:
        with _suppress_mupdf_warnings():
            _FONT_CACHE["cjk"] = _f.Font("cjk")
    return _FONT_CACHE["cjk"]


def engine_manchu_font():
    import fitz as _f
    if "manchu" not in _FONT_CACHE:
        if FONT_PATH.is_file():
            with _suppress_mupdf_warnings():
                _FONT_CACHE["manchu"] = _f.Font(fontfile=str(FONT_PATH))
        else:
            _FONT_CACHE["manchu"] = None
    return _FONT_CACHE["manchu"]


# ────────────────────────────────────────────────────────────
# 批处理线程
# ────────────────────────────────────────────────────────────
class BatchWorkerThread(QThread):
    file_started = pyqtSignal(str, int)            # filename, index
    file_progress = pyqtSignal(str, int, int)      # filename, done pages, total pages
    file_finished = pyqtSignal(str, str, str)      # filename, txt, pdf
    file_error = pyqtSignal(str, str)              # filename, message
    file_cancelled = pyqtSignal(str)
    all_finished = pyqtSignal(int, int, int)       # ok, failed, cancelled
    status = pyqtSignal(str)

    def __init__(self, files, output_dir, opts):
        super().__init__()
        self.files = list(files)
        self.output_dir = output_dir
        self.opts = dict(opts)
        self._cancel = False
        self._pause = False
        self._pause_cond = threading.Condition()

    # 外部控制
    def cancel(self):
        self._cancel = True
        with self._pause_cond:
            self._pause = False
            self._pause_cond.notify_all()

    def pause(self):
        with self._pause_cond:
            self._pause = True

    def resume(self):
        with self._pause_cond:
            self._pause = False
            self._pause_cond.notify_all()

    def _pause_cb(self):
        with self._pause_cond:
            while self._pause and not self._cancel:
                self.status.emit("已暂停（点「继续」恢复）")
                self._pause_cond.wait(0.2)
            if not self._cancel and self._pause is False:
                self.status.emit("正在识别…")

    def run(self):
        ok = failed = cancelled = 0
        engine = None
        mix_engine = None
        try:
            self.status.emit("正在加载满文模型…")
            from manchu_engine import ManchuEngine
            threads = min(8, os.cpu_count() or 4)
            dev = self.opts.get("device") or {"mode": "auto"}
            t0 = time.time()
            engine = ManchuEngine(str(MODEL_PATH), str(ALPHABET_PATH), num_threads=threads,
                                  device=dev.get("mode", "auto"), device_id=dev.get("device_id"),
                                  log=lambda m: log(m))
            log("[模型] 已加载：%s（%.1f MB，用时 %.2fs）· 推理设备：%s"
                % (MODEL_PATH.name, MODEL_PATH.stat().st_size / 1048576.0, time.time() - t0,
                   engine.backend_desc()))
            if engine.fallback_reason:
                log("[模型] 注意：%s —— 已改用 CPU（%d 线程）" % (engine.fallback_reason, threads))
            elif dev.get("mode", "auto") == "auto" and engine.backend == "cpu":
                log("[模型] 自动：未发现符合条件的独立显卡（≥1 GB 独立显存），使用 CPU")
            elif engine.backend == "gpu":
                from manchu_engine import GPU_RECYCLE_PAGES
                log("[模型] 显存策略：保留 DirectML 内存池以保持速度，每 %d 页自动重建一次显卡会话释放累积，批次结束即归还显存"
                    % GPU_RECYCLE_PAGES)
        except Exception as e:
            msg = "满文模型加载失败：%s" % e
            log("[错误] " + msg)
            traceback.print_exc()
            for i, f in enumerate(self.files):
                self.file_error.emit(os.path.basename(f), msg)
            self.all_finished.emit(0, len(self.files), 0)
            return

        # 混合处理模式：启动 Vulkan + PP-OCRv6 第二语言引擎（只在开关开启时才启动）
        if self.opts.get("mix_mode"):
            self.status.emit("正在启动 Vulkan 第二语言引擎（PP-OCRv6）…")
            t1 = time.time()
            try:
                from vulkan_ocr import VulkanOcrEngine
                mix_engine = VulkanOcrEngine(str(VULKAN_DIR), log=lambda m: log(m))
                mix_engine.start()
                log("[混排] Vulkan PP-OCRv6 已就绪（%.2fs）：%s" % (time.time() - t1, mix_engine.backend_desc()))
                if mix_engine.fallback_reason and mix_engine.mode == "cpu":
                    log("[混排] 注意：%s —— 已改用 CPU（ncnn pipe，逐页启动，较慢但可用）" % mix_engine.fallback_reason)
            except Exception as e:
                log("[混排] ✗ Vulkan 第二语言引擎不可用：%s —— 本批将只输出满文结果" % e)
                traceback.print_exc()
                if mix_engine is not None:
                    try:
                        mix_engine.stop()
                    except Exception:
                        pass
                mix_engine = None

        try:
            for i, path in enumerate(self.files):
                if self._cancel:
                    cancelled += 1
                    continue
                name = os.path.basename(path)
                self.file_started.emit(name, i)
                out_dir = self.output_dir or os.path.dirname(path)
                try:
                    os.makedirs(out_dir, exist_ok=True)
                except Exception as e:
                    failed += 1
                    self.file_error.emit(name, "输出目录不可写：%s" % e)
                    continue
                try:
                    ret = process_one_file(
                        engine, path, out_dir, self.opts,
                        progress_cb=lambda d, t, n=name: self.file_progress.emit(n, d, t),
                        cancel_cb=lambda: self._cancel,
                        pause_cb=self._pause_cb,
                        mix_engine=mix_engine,
                        status_cb=lambda s: self.status.emit(s),
                    )
                    if ret is None:
                        cancelled += 1
                        self.file_cancelled.emit(name)
                    else:
                        ok += 1
                        self.file_finished.emit(name, ret[1] or "", ret[0] or "")
                except Exception as e:
                    failed += 1
                    log("[错误] %s：%s" % (name, e))
                    traceback.print_exc()
                    self.file_error.emit(name, str(e))
        finally:
            if mix_engine is not None:
                try:
                    mix_engine.stop()
                except Exception:
                    pass
            if engine is not None:
                try:
                    engine.close()
                except Exception:
                    pass
        log("\n" + "=" * 66)
        log("[汇总] 本批共 %d 个文件：成功 %d · 失败 %d · 取消 %d" % (len(self.files), ok, failed, cancelled))
        self.all_finished.emit(ok, failed, cancelled)


# ────────────────────────────────────────────────────────────
# 样式
# ────────────────────────────────────────────────────────────
QSS = """
QMainWindow, QWidget#central { background: #f3f5f9; }
QGroupBox {
    background: #ffffff; border: 1px solid #dfe5ee; border-radius: 8px;
    margin-top: 12px; padding: 12px 12px 10px 12px;
    font: bold 10.5pt "Microsoft YaHei UI"; color: #1f2d3d;
}
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 6px; }
QLabel { color: #334155; font: 9.5pt "Microsoft YaHei UI"; }
QLabel#hint { color: #7b8794; font: 9pt "Microsoft YaHei UI"; }
QLabel#title { color: #10233f; font: bold 15pt "Microsoft YaHei UI"; }
QLabel#subtitle { color: #5b6b7c; font: 9.5pt "Microsoft YaHei UI"; }
QLabel#big { color: #1f2d3d; font: bold 10.5pt "Microsoft YaHei UI"; }
QLabel#pageinfo { color: #1565c0; font: bold 10.5pt "Microsoft YaHei UI"; }
QPushButton {
    background: #ffffff; border: 1px solid #cfd8e3; border-radius: 6px;
    padding: 6px 14px; color: #1f2d3d; font: 9.5pt "Microsoft YaHei UI";
    min-height: 18px;
}
QPushButton:hover { background: #eef3fa; border-color: #9fb6d1; }
QPushButton:pressed { background: #e2eaf4; }
QPushButton:disabled { color: #9aa5b1; background: #f2f4f7; border-color: #e3e8ee; }
QPushButton#primary {
    background: #1a73e8; border: 1px solid #1a73e8; color: #ffffff;
    font: bold 10.5pt "Microsoft YaHei UI"; padding: 8px 26px;
}
QPushButton#primary:hover { background: #1765cc; }
QPushButton#primary:disabled { background: #a9c4ea; border-color: #a9c4ea; color: #ffffff; }
QPushButton#danger { color: #b3261e; }
QPushButton#danger:disabled { color: #d9b8b5; }
QPushButton#soft { background: #f7f9fc; }
QListWidget {
    background: #ffffff; border: 1px solid #dfe5ee; border-radius: 6px;
    font: 9.5pt "Microsoft YaHei UI"; color: #1f2937; outline: 0;
}
QListWidget::item { padding: 5px 6px; border-bottom: 1px solid #f0f3f7; }
QListWidget::item:selected { background: #dcebfd; color: #0b3d7a; }
QComboBox, QLineEdit {
    background: #ffffff; border: 1px solid #cfd8e3; border-radius: 6px;
    padding: 5px 8px; color: #1f2d3d; font: 9.5pt "Microsoft YaHei UI";
    min-height: 18px;
}
QComboBox:disabled, QLineEdit:disabled { background: #f4f6f9; color: #9aa5b1; }
QComboBox::drop-down { border: none; width: 22px; }
QCheckBox, QRadioButton { color: #1f2d3d; font: 9.5pt "Microsoft YaHei UI"; spacing: 6px; }
QCheckBox:disabled, QRadioButton:disabled { color: #9aa5b1; }
QProgressBar {
    border: 1px solid #d5dde8; border-radius: 6px; background: #ffffff;
    text-align: center; color: #1f2d3d; font: 9pt "Microsoft YaHei UI"; height: 20px;
}
QProgressBar::chunk { background: #1a73e8; border-radius: 5px; }
QTextEdit#logview {
    background: #fbfcfe; border: 1px solid #e2e8f0; border-radius: 6px;
    color: #334155; font: 9pt "Consolas";
}
QFrame#line { background: #e3e7ec; max-height: 1px; min-height: 1px; }
"""


# ────────────────────────────────────────────────────────────
# 主窗口
# ────────────────────────────────────────────────────────────
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("%s — 满文历史文献 OCR" % APP_TITLE)
        ico = SCRIPT_DIR / "CathayOCR.ico"
        if ico.is_file():
            self.setWindowIcon(QIcon(str(ico)))
        self.setAcceptDrops(True)
        self.cfg = QSettings("CathayOCR", "CathayOCR-Manchu")

        self.worker = None
        self._processing = False
        self._paused = False
        self._file_done = 0
        self._file_total = 0
        self._overall_done = 0
        self._overall_total = 0
        self._current_output_dir = ""
        self._finished_paths = []

        self._build_ui()
        self._load_settings()
        self._update_controls()

        global _LOG_BUS
        _LOG_BUS = _LogBus(self)
        _LOG_BUS.line.connect(self._append_log)

        self._check_environment()

    # ---------- 界面 ----------
    def _build_ui(self):
        central = QWidget()
        central.setObjectName("central")
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(14, 10, 14, 10)
        root.setSpacing(8)

        # 顶部标题
        head = QHBoxLayout()
        col = QVBoxLayout()
        col.setSpacing(1)
        t = QLabel("%s" % APP_TITLE)
        t.setObjectName("title")
        sub = QLabel("满文历史文献 OCR · Manchu OCR Lite 模型（YOLOv8m 检测 + Aocha-CRNN 识别）· CPU / DirectML GPU 加速"
                     " · 可选混合处理（Vulkan · PP-OCRv6 第二语言）")
        sub.setObjectName("subtitle")
        col.addWidget(t)
        col.addWidget(sub)
        head.addLayout(col, 1)
        self.badge = QLabel(" 模型：满文 v4a + PP-OCRv6 混排  ")
        self.badge.setStyleSheet("background:#e8f0fe;color:#1a56b0;border-radius:10px;padding:5px 10px;font:bold 9pt 'Microsoft YaHei UI';")
        head.addWidget(self.badge, 0, Qt.AlignTop)
        root.addLayout(head)

        # 1 文件列表
        g1 = QGroupBox("1. 文件列表（拖入 PDF / 图片或文件夹；Delete 移除选中）")
        v1 = QVBoxLayout(g1)
        v1.setSpacing(6)
        self.file_list = QListWidget()
        self.file_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.file_list.setAcceptDrops(True)
        self.file_list.setMinimumHeight(120)
        v1.addWidget(self.file_list)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.btn_add = QPushButton("添加文件…")
        self.btn_add_dir = QPushButton("添加文件夹…")
        self.btn_remove = QPushButton("移除选中")
        self.btn_clear = QPushButton("清空列表")
        self.btn_prune = QPushButton("剔除已完成")
        for b in (self.btn_add, self.btn_add_dir, self.btn_remove, self.btn_clear, self.btn_prune):
            row.addWidget(b)
        row.addStretch(1)
        self.count_label = QLabel("共 0 个文件")
        self.count_label.setObjectName("hint")
        row.addWidget(self.count_label)
        v1.addLayout(row)
        root.addWidget(g1)

        # 2 识别选项
        g2 = QGroupBox("2. 识别选项")
        grid = QGridLayout(g2)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(6)
        grid.addWidget(QLabel("输出内容"), 0, 0)
        self.text_mode = QComboBox()
        self.text_mode.addItem("穆麟德转写 + 满文原文", "both")
        self.text_mode.addItem("仅穆麟德转写（罗马字）", "roman")
        self.text_mode.addItem("仅满文原文（Unicode）", "script")
        self.text_mode.setMinimumWidth(210)
        grid.addWidget(self.text_mode, 0, 1)
        grid.addWidget(QLabel("双层 PDF 文字层"), 0, 2)
        self.pdf_layer = QComboBox()
        self.pdf_layer.addItem("满文原文（竖排）", "script")
        self.pdf_layer.addItem("穆麟德转写", "roman")
        self.pdf_layer.addItem("不生成双层 PDF（仅 TXT）", "none")
        self.pdf_layer.setMinimumWidth(240)
        grid.addWidget(self.pdf_layer, 0, 3)
        grid.addWidget(QLabel("渲染精度"), 0, 4)
        self.render_combo = QComboBox()
        for label, val in RENDER_PRESETS:
            self.render_combo.addItem(label, val)
        self.render_combo.setMinimumWidth(170)
        grid.addWidget(self.render_combo, 0, 5)
        grid.setColumnStretch(6, 1)

        # 推理设备（GPU 加速）
        grid.addWidget(QLabel("推理设备"), 1, 0)
        self.device_combo = QComboBox()
        self.device_combo.setMinimumWidth(300)
        self._populate_device_combo()
        grid.addWidget(self.device_combo, 1, 1, 1, 2)
        self.device_hint = QLabel("")
        self.device_hint.setObjectName("hint")
        self.device_hint.setWordWrap(True)
        grid.addWidget(self.device_hint, 1, 3, 1, 3)
        self.device_combo.currentIndexChanged.connect(self._on_device_changed)

        opts_row = QHBoxLayout()
        opts_row.setSpacing(18)
        self.chk_small = QCheckBox("小字旁注分栏（双行夹注先左半行后右半行）")
        self.chk_hide = QCheckBox("过滤非满文框（汉字、印章等）")
        self.chk_overwrite = QCheckBox("覆盖旧文字层（写回前删除原 PDF 文字层）")
        self.chk_csv = QCheckBox("导出逐词 CSV")
        self.chk_csv.setToolTip("默认不导出。勾选后额外生成 <名称>_words.csv：\n每词一行的页码、列/行/旁注标记、坐标、置信度、满文原文与转写")
        opts_row.addWidget(self.chk_small)
        opts_row.addWidget(self.chk_hide)
        opts_row.addWidget(self.chk_overwrite)
        opts_row.addWidget(self.chk_csv)
        opts_row.addStretch(1)
        grid.addLayout(opts_row, 2, 0, 1, 6)

        # 混合处理模式（满文 + 第二语言）
        mix_row = QHBoxLayout()
        mix_row.setSpacing(10)
        self.chk_mix = QCheckBox("混合处理模式（满文 + 第二语言）")
        self.chk_mix.setStyleSheet("font: bold 9.5pt 'Microsoft YaHei UI';")
        self.mix_lang = QComboBox()
        try:
            from vulkan_ocr import MIX_LANGUAGES
        except Exception:
            MIX_LANGUAGES = [("中文（简体 / 繁体）", "ch")]
        for _label, _code in MIX_LANGUAGES:
            self.mix_lang.addItem(_label, _code)
        self.mix_lang.setMinimumWidth(250)
        self.chk_mix_excl = QCheckBox("排除满文区域")
        self.chk_mix_excl.setChecked(False)
        self.chk_mix_excl.setToolTip("默认不勾选（第二语言结果全部保留）。\n勾选：与满文词框（未被标为疑似非满文的词）重叠面积 ≥ 40% 的识别行丢弃，\n不重复输出满文区域，也挡掉 PP-OCR 在满文竖栏上硬读出的乱码")
        self.chk_mix_vert = QCheckBox("中文竖排识别")
        self.chk_mix_vert.setToolTip("默认关：框高/宽 > 2 的竖长框丢弃（PP-OCR 只按横排处理）。\n开启：竖排中文栏也识别（引擎自带竖排裁剪，实测可正确读出），\n竖排行按「列从右到左」排在横向行之后追加")
        mix_row.addWidget(self.chk_mix)
        mix_row.addWidget(QLabel("第二语言"))
        mix_row.addWidget(self.mix_lang)
        mix_row.addSpacing(6)
        mix_row.addWidget(self.chk_mix_excl)
        mix_row.addSpacing(6)
        mix_row.addWidget(self.chk_mix_vert)
        mix_row.addStretch(1)
        grid.addLayout(mix_row, 3, 0, 1, 6)

        self.mix_hint = QLabel("关闭（默认）时只做满文识别。开启后：先用满文引擎识别并导出文件，再用 Vulkan · PP-OCRv6 引擎"
                               "（与 CathayOCR Lite 同款）识别所选第二语言（不按置信度丢弃；横排照常，竖排中文需勾「中文竖排识别」），"
                               "把结果追加到每页 TXT（满文之后）和双层 PDF 的透明文字层 —— 不覆盖满文原文。")
        self.mix_hint.setObjectName("hint")
        self.mix_hint.setWordWrap(True)
        grid.addWidget(self.mix_hint, 4, 0, 1, 6)

        hint = QLabel("输出：<名称>_result.txt（识别文本）· <名称>_layered.pdf（可搜索双层 PDF）；勾选「导出逐词 CSV」时另生成 <名称>_words.csv（逐词坐标 / 置信度）。"
                      "「小字旁注分栏」默认关闭，与 ocr.manchu.ai 一致；印刷本出现双行小字夹注时再勾选。")
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        grid.addWidget(hint, 5, 0, 1, 6)
        root.addWidget(g2)

        # 3 输出目录 + 4 进度（并排两列）
        row34 = QHBoxLayout()
        row34.setSpacing(8)

        g3 = QGroupBox("3. 输出目录")
        v3 = QVBoxLayout(g3)
        v3.setSpacing(6)
        self.rb_same = QRadioButton("输出到每个文件自己所在的文件夹（默认）")
        self.rb_custom = QRadioButton("统一输出到指定目录：")
        self.rb_group = QButtonGroup(self)
        self.rb_group.addButton(self.rb_same, 0)
        self.rb_group.addButton(self.rb_custom, 1)
        v3.addWidget(self.rb_same)
        v3.addWidget(self.rb_custom)
        r = QHBoxLayout()
        self.out_edit = QLineEdit()
        self.out_edit.setPlaceholderText("选择一个统一的输出文件夹…")
        self.btn_browse = QPushButton("浏览…")
        r.addWidget(self.out_edit, 1)
        r.addWidget(self.btn_browse)
        v3.addLayout(r)
        row34.addWidget(g3, 1)

        g4 = QGroupBox("4. 进度")
        v4 = QVBoxLayout(g4)
        v4.setSpacing(6)
        self.current_file_label = QLabel("尚未开始")
        self.current_file_label.setObjectName("big")
        self.page_info_label = QLabel("")
        self.page_info_label.setObjectName("pageinfo")
        r2 = QHBoxLayout()
        r2.addWidget(self.current_file_label, 1)
        r2.addWidget(self.page_info_label, 0)
        v4.addLayout(r2)
        self.page_bar = QProgressBar()
        self.page_bar.setTextVisible(True)
        self.page_bar.setFormat("当前文件：%v / %m 页")
        v4.addWidget(self.page_bar)
        self.total_bar = QProgressBar()
        self.total_bar.setTextVisible(True)
        self.total_bar.setFormat("本批文件：%v / %m")
        self.total_bar.setStyleSheet("QProgressBar::chunk{background:#12a35a;border-radius:5px;}")
        v4.addWidget(self.total_bar)
        self.status_label = QLabel("就绪")
        self.status_label.setObjectName("hint")
        v4.addWidget(self.status_label)
        row34.addWidget(g4, 1)
        root.addLayout(row34)

        # 操作按钮
        btns = QHBoxLayout()
        btns.setSpacing(8)
        self.btn_start = QPushButton("▶  开始识别")
        self.btn_start.setObjectName("primary")
        self.btn_pause = QPushButton("⏸  暂停")
        self.btn_cancel = QPushButton("⏹  取消")
        self.btn_cancel.setObjectName("danger")
        self.btn_open = QPushButton("📂 打开输出目录")
        self.btn_open.setObjectName("soft")
        btns.addWidget(self.btn_start)
        btns.addWidget(self.btn_pause)
        btns.addWidget(self.btn_cancel)
        btns.addStretch(1)
        btns.addWidget(self.btn_open)
        root.addLayout(btns)

        # 日志
        self.logview = QTextEdit()
        self.logview.setObjectName("logview")
        self.logview.setReadOnly(True)
        self.logview.setMaximumHeight(118)
        self.logview.setMinimumHeight(70)
        root.addWidget(self.logview, 1)

        # 信号
        self.btn_add.clicked.connect(self._on_add_files)
        self.btn_add_dir.clicked.connect(self._on_add_folder)
        self.btn_remove.clicked.connect(self._on_remove_selected)
        self.btn_clear.clicked.connect(self._on_clear_list)
        self.btn_prune.clicked.connect(self._on_prune_done)
        self.btn_browse.clicked.connect(self._on_browse_out)
        self.rb_custom.toggled.connect(self._on_out_mode)
        self.btn_start.clicked.connect(self._on_start)
        self.btn_pause.clicked.connect(self._on_pause)
        self.btn_cancel.clicked.connect(self._on_cancel)
        self.btn_open.clicked.connect(self._on_open_out)
        self.chk_mix.toggled.connect(self._on_mix_toggled)
        self.file_list.itemSelectionChanged.connect(self._update_controls)
        QShortcut(QKeySequence.Delete, self.file_list, activated=self._on_remove_selected)

        self.resize(1100, 840)
        self.setMinimumSize(960, 760)

    # ---------- 设置 ----------
    def _load_settings(self):
        c = self.cfg
        tm = c.value("text_mode", "both")
        i = self.text_mode.findData(tm)
        self.text_mode.setCurrentIndex(i if i >= 0 else 0)
        pl = c.value("pdf_layer", "script")
        i = self.pdf_layer.findData(pl)
        self.pdf_layer.setCurrentIndex(i if i >= 0 else 0)
        rw = c.value("render_width", 2600, type=int)
        i = self.render_combo.findData(rw)
        self.render_combo.setCurrentIndex(i if i >= 0 else 1)
        self.chk_small.setChecked(c.value("small_script", False, type=bool))
        self.chk_hide.setChecked(c.value("hide_non_manchu", False, type=bool))
        self.chk_overwrite.setChecked(c.value("overwrite_ocr", False, type=bool))
        self.chk_csv.setChecked(c.value("write_csv", False, type=bool))
        # 混合处理模式（默认关闭）
        ml = c.value("mix_lang", "ch", type=str)
        i = self.mix_lang.findData(ml)
        self.mix_lang.setCurrentIndex(i if i >= 0 else 0)
        self.chk_mix_excl.setChecked(c.value("mix_exclude", False, type=bool))
        self.chk_mix_vert.setChecked(c.value("mix_vertical", False, type=bool))
        self.chk_mix.setChecked(c.value("mix_mode", False, type=bool))
        self._on_mix_toggled(self.chk_mix.isChecked())
        custom = c.value("custom_output", False, type=bool)
        self.out_edit.setText(c.value("output_dir", "", type=str))
        self.rb_custom.setChecked(custom and bool(self.out_edit.text().strip()))
        self.rb_same.setChecked(not self.rb_custom.isChecked())
        # 推理设备：按保存的模式/显卡名恢复
        mode = c.value("device_mode", "auto", type=str)
        did = c.value("device_id", -1, type=int)
        name = c.value("device_name", "", type=str)
        idx = 0
        if mode == "cpu":
            for i in range(self.device_combo.count()):
                if (self.device_combo.itemData(i) or {}).get("mode") == "cpu":
                    idx = i
                    break
        elif mode == "gpu":
            found = False
            for i in range(self.device_combo.count()):
                d = self.device_combo.itemData(i) or {}
                if d.get("mode") == "gpu" and ((name and d.get("name") == name) or d.get("device_id") == did):
                    idx = i
                    found = True
                    break
            if not found:
                idx = 0
        self.device_combo.setCurrentIndex(idx)

    def _save_settings(self):
        c = self.cfg
        c.setValue("text_mode", self.text_mode.currentData())
        c.setValue("pdf_layer", self.pdf_layer.currentData())
        c.setValue("render_width", self.render_combo.currentData())
        dev = self.device_combo.currentData() or {"mode": "auto"}
        c.setValue("device_mode", dev.get("mode", "auto"))
        c.setValue("device_id", int(dev.get("device_id", -1)))
        c.setValue("device_name", dev.get("name", ""))
        c.setValue("small_script", self.chk_small.isChecked())
        c.setValue("hide_non_manchu", self.chk_hide.isChecked())
        c.setValue("overwrite_ocr", self.chk_overwrite.isChecked())
        c.setValue("write_csv", self.chk_csv.isChecked())
        c.setValue("mix_mode", self.chk_mix.isChecked())
        c.setValue("mix_lang", self.mix_lang.currentData())
        c.setValue("mix_exclude", self.chk_mix_excl.isChecked())
        c.setValue("mix_vertical", self.chk_mix_vert.isChecked())
        c.setValue("custom_output", self.rb_custom.isChecked())
        c.setValue("output_dir", self.out_edit.text().strip())

    # ---------- 混合处理模式 ----------
    def _on_mix_toggled(self, checked):
        idle = not self._processing
        self.mix_lang.setEnabled(bool(checked) and idle)
        self.chk_mix_excl.setEnabled(bool(checked) and idle)
        self.chk_mix_vert.setEnabled(bool(checked) and idle)
        try:
            self.mix_hint.setStyleSheet("" if checked else "color:#7b8794;")
        except Exception:
            pass

    # ---------- 推理设备（GPU / CPU）----------
    def _populate_device_combo(self):
        """填充「推理设备」下拉：自动 / 仅 CPU / 各张显卡（DirectML）。"""
        self.device_combo.blockSignals(True)
        self.device_combo.clear()
        self._gpu_adapters = []
        auto_ad = None
        try:
            from manchu_engine import list_gpu_adapters, pick_auto_adapter
            ads = [a for a in list_gpu_adapters() if not a.get("software") and a.get("vendor") != 0x1414]
            self._gpu_adapters = ads
            auto_ad = pick_auto_adapter(ads)
        except Exception:
            ads = []
        auto_label = "自动（推荐）"
        if auto_ad is not None:
            auto_label = "自动（推荐）— 当前：%s 加速" % auto_ad["name"].replace("(TM)", "").replace("  ", " ")
        self.device_combo.addItem(auto_label, {"mode": "auto"})
        self.device_combo.addItem("仅 CPU（不使用显卡）", {"mode": "cpu"})
        seen = set()
        for a in ads:
            key = (a.get("name"), a.get("dedicated_mb"))
            if key in seen:
                continue
            seen.add(key)
            vram = int(a.get("dedicated_mb", 0))
            vram_txt = ("%.1f GB 显存" % (vram / 1024.0)) if vram >= 1024 else ("%d MB 显存" % vram)
            vn = a.get("vendor_name") or ""
            suffix = (" · " + vn) if vn and vn != "Other" else ""
            self.device_combo.addItem("GPU · %s（%s%s）" % (a["name"], vram_txt, suffix),
                                      {"mode": "gpu", "device_id": a["device_id"], "name": a["name"]})
        self.device_combo.blockSignals(False)
        self._auto_adapter = auto_ad

    def _on_device_changed(self, *a):
        d = self.device_combo.currentData() or {"mode": "auto"}
        mode = d.get("mode", "auto")
        if mode == "auto":
            if getattr(self, "_auto_adapter", None) is not None:
                self.device_hint.setText("已检测到独立显卡 %s：「自动」将用 GPU（DirectML）加速；GPU 不可用时自动退回 CPU。首册第一页会有 1–2 秒 GPU 编译。"
                                         % self._auto_adapter["name"])
            else:
                self.device_hint.setText("未检测到合格的独立显卡（需 ≥1 GB 独立显存），「自动」将使用 CPU。也可在列表里手动指定某张显卡试跑（核显可能不如 CPU）。")
        elif mode == "cpu":
            self.device_hint.setText("始终使用 CPU 多线程推理（速度与之前版本相同，最稳）。")
        else:
            self.device_hint.setText("将尝试用 DirectML 在此显卡上推理；初始化或运行失败会自动退回 CPU。核显可能比 CPU 慢，建议先拿 1 页试。")

    def _output_dir(self):
        if self.rb_custom.isChecked():
            d = self.out_edit.text().strip()
            return d or None
        return None

    # ---------- 环境检查 ----------
    def _check_environment(self):
        ok = True
        if not MODEL_PATH.is_file():
            ok = False
            log("[环境] ✗ 找不到满文模型：%s" % MODEL_PATH)
            log("        请确认 models 目录与程序一起拷贝（模型约 145 MB）。")
        else:
            log("[环境] ✓ 满文模型：%s（%s）" % (MODEL_PATH.name, _fmt_size(MODEL_PATH.stat().st_size)))
        if not ALPHABET_PATH.is_file():
            ok = False
            log("[环境] ✗ 找不到字符表：%s" % ALPHABET_PATH)
        try:
            import onnxruntime
            log("[环境] ✓ ONNX Runtime %s（%s）" % (onnxruntime.__version__, ", ".join(onnxruntime.get_available_providers())))
        except Exception as e:
            ok = False
            log("[环境] ✗ ONNX Runtime 不可用：%s" % e)
        # 显卡（GPU 加速 = DirectML）
        try:
            from manchu_engine import list_gpu_adapters, pick_auto_adapter
            _ads = [a for a in list_gpu_adapters() if not a.get("software") and a.get("vendor") != 0x1414]
            _auto_ad = pick_auto_adapter(_ads)
            if _ads:
                _seen, _disp = set(), []
                for a in _ads:
                    k = (a.get("name"), a.get("dedicated_mb"))
                    if k in _seen:
                        continue
                    _seen.add(k)
                    _disp.append(a)
                log("[环境] 显卡：" + "；".join("%s（%s，%s MB 显存）" % (a["name"], a.get("vendor_name", "?"), a.get("dedicated_mb", 0)) for a in _disp))
            if _auto_ad is not None and "DmlExecutionProvider" in onnxruntime.get_available_providers():
                log("[环境] ✓ GPU 加速可用（DirectML）：「自动」将优先使用 %s；不可用时自动退回 CPU" % _auto_ad["name"])
            elif not _ads:
                log("[环境] 未检测到显卡，将使用 CPU 多线程推理")
            else:
                log("[环境] 「自动」将使用 CPU（未发现 ≥1 GB 独立显存的独立显卡，或 DirectML 后端不可用）")
        except Exception as e:
            log("[环境] 显卡检测失败（不影响使用）：%s" % e)
        if FONT_PATH.is_file():
            log("[环境] ✓ 满文字体：%s（用于双层 PDF 的满文文字层）" % FONT_PATH.name)
        else:
            log("[环境] ! 未找到满文字体，满文原文文字层将跳过（TXT 不受影响）")
        # 混合处理模式用的第二语言引擎（Vulkan · PP-OCRv6，与 CathayOCR Lite 同款）
        try:
            from vulkan_ocr import engine_files_missing
            _miss = engine_files_missing(VULKAN_DIR)
            if not _miss:
                log("[环境] ✓ Vulkan 第二语言引擎：PP-OCRv6 medium（ncnn Vulkan，与 CathayOCR Lite 同款）—— 混合处理模式可用（开关在下方「识别选项」）")
            else:
                log("[环境] ! Vulkan 第二语言引擎不完整（缺 %s）—— 混合处理模式不可用，其余功能不受影响" % "、".join(_miss))
        except Exception as e:
            log("[环境] ! Vulkan 第二语言引擎检查失败（不影响满文识别）：%s" % e)
        log(f"[环境] {APP_NAME} {APP_VERSION} 就绪 · 满文模型（CPU / DirectML GPU）· 可选混合处理（Vulkan PP-OCRv6 第二语言）")
        if not ok:
            self.status_label.setText("环境不完整：请查看日志")

    # ---------- 日志 ----------
    def _append_log(self, text):
        try:
            self.logview.append(text)
            self.logview.moveCursor(self.logview.textCursor().End)
            self.logview.ensureCursorVisible()
        except Exception:
            pass

    # ---------- 文件列表 ----------
    def _add_file(self, path):
        if self._processing:
            return
        path = os.path.normpath(os.path.abspath(path))
        if not path.lower().endswith(SUPPORTED_EXTS):
            return
        for i in range(self.file_list.count()):
            if self.file_list.item(i).data(Qt.UserRole) == path:
                return
        item = QListWidgetItem(os.path.basename(path))
        item.setData(Qt.UserRole, path)
        item.setToolTip(path)
        self.file_list.addItem(item)

    def _on_add_files(self):
        last = self.cfg.value("last_dir", "", type=str)
        exts = " ".join("*" + e for e in SUPPORTED_EXTS)
        paths, _ = QFileDialog.getOpenFileNames(self, "选择 PDF 或图片", last,
                                                "支持的文件 (%s);;PDF (*.pdf);;图片 (*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp)" % exts)
        for p in paths:
            self._add_file(p)
            self.cfg.setValue("last_dir", os.path.dirname(p))
        self._update_count()

    def _on_add_folder(self):
        last = self.cfg.value("last_dir", "", type=str)
        folder = QFileDialog.getExistingDirectory(self, "选择包含 PDF / 图片的文件夹", last)
        if not folder:
            return
        self.cfg.setValue("last_dir", folder)
        added = 0
        for rt, dirs, files in os.walk(folder):
            dirs.sort()
            for f in sorted(files):
                if f.lower().endswith(SUPPORTED_EXTS):
                    before = self.file_list.count()
                    self._add_file(os.path.join(rt, f))
                    added += (self.file_list.count() > before)
        log("[列表] 从文件夹加入 %d 个文件：%s" % (added, folder))
        self._update_count()

    def _on_remove_selected(self):
        if self._processing:
            return
        for it in self.file_list.selectedItems():
            self.file_list.takeItem(self.file_list.row(it))
        self._update_count()

    def _on_clear_list(self):
        if self._processing:
            return
        self.file_list.clear()
        self._update_count()

    def _on_prune_done(self):
        if self._processing:
            return
        for i in range(self.file_list.count() - 1, -1, -1):
            it = self.file_list.item(i)
            if it.data(Qt.UserRole + 1) == "done":
                self.file_list.takeItem(i)
        self._update_count()

    def _all_files(self):
        out = []
        for i in range(self.file_list.count()):
            out.append(self.file_list.item(i).data(Qt.UserRole))
        return out

    def _update_count(self):
        n = self.file_list.count()
        self.count_label.setText("共 %d 个文件" % n)
        self._update_controls()

    def _mark_item(self, name, status):
        for i in range(self.file_list.count()):
            it = self.file_list.item(i)
            base = os.path.basename(it.data(Qt.UserRole))
            if base == name:
                it.setData(Qt.UserRole + 1, status)
                if status == "done":
                    it.setText("✔  " + base)
                    it.setForeground(QBrush(QColor("#1a7f37")))
                elif status == "error":
                    it.setText("✗  " + base)
                    it.setForeground(QBrush(QColor("#c62828")))
                elif status == "running":
                    it.setText("▶  " + base)
                    it.setForeground(QBrush(QColor("#1565c0")))
                else:
                    it.setText(base)
                    it.setForeground(QBrush(QColor("#1f2937")))
                break

    def _reset_marks(self):
        for i in range(self.file_list.count()):
            it = self.file_list.item(i)
            it.setData(Qt.UserRole + 1, "")
            it.setText(os.path.basename(it.data(Qt.UserRole)))
            it.setForeground(QBrush(QColor("#1f2937")))

    # ---------- 拖放 ----------
    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        if self._processing:
            log("⚠ 处理中：不接受拖入文件（等本批跑完或先取消）")
            return
        for url in event.mimeData().urls():
            p = url.toLocalFile()
            if not p:
                continue
            if os.path.isdir(p):
                for rt, dirs, files in os.walk(p):
                    dirs.sort()
                    for f in sorted(files):
                        if f.lower().endswith(SUPPORTED_EXTS):
                            self._add_file(os.path.join(rt, f))
            else:
                self._add_file(p)
        self._update_count()

    # ---------- 输出目录 ----------
    def _on_browse_out(self):
        start = self.out_edit.text().strip() or self.cfg.value("last_dir", "", type=str)
        d = QFileDialog.getExistingDirectory(self, "选择统一输出目录", start)
        if d:
            self.out_edit.setText(d)
            self.rb_custom.setChecked(True)
            self._update_controls()

    def _on_out_mode(self, _checked):
        self.out_edit.setEnabled(self.rb_custom.isChecked() and not self._processing)
        self.btn_browse.setEnabled(self.rb_custom.isChecked() and not self._processing)
        self._update_controls()

    def _on_open_out(self):
        d = self._current_output_dir
        if self._processing:
            # 处理中：打开本次任务的输出目录（若为源目录模式，则打开第一个文件的目录）
            d = self._output_dir() or (os.path.dirname(self._all_files()[0]) if self._all_files() else "")
        if not d:
            d = self._output_dir() or ""
        if d and os.path.isdir(d):
            try:
                os.startfile(d)  # noqa: S606
            except Exception:
                pass
        else:
            QMessageBox.information(self, "打开输出目录", "还没有可打开的输出目录。")

    # ---------- 启动 / 暂停 / 取消 ----------
    def _opts(self):
        return {
            "target_width": int(self.render_combo.currentData()),
            "text_mode": self.text_mode.currentData(),
            "pdf_layer": self.pdf_layer.currentData(),
            "small_script": self.chk_small.isChecked(),
            "hide_non_manchu": self.chk_hide.isChecked(),
            "overwrite_ocr": self.chk_overwrite.isChecked(),
            "write_csv": self.chk_csv.isChecked(),
            "device": self.device_combo.currentData() or {"mode": "auto"},
            "mix_mode": self.chk_mix.isChecked(),
            "mix_lang": self.mix_lang.currentData() or "ch",
            "mix_exclude": self.chk_mix_excl.isChecked(),
            "mix_vertical": self.chk_mix_vert.isChecked(),
        }

    def _on_start(self):
        if self._processing:
            return
        files = self._all_files()
        if not files:
            QMessageBox.information(self, "没有文件", "请先添加要识别的 PDF 或图片文件（可直接拖入窗口）。")
            return
        if not MODEL_PATH.is_file():
            QMessageBox.critical(self, "缺少模型", "找不到满文模型文件：\n%s\n\n请确认 models 目录完整。" % MODEL_PATH)
            return
        out_dir = self._output_dir()
        if self.rb_custom.isChecked():
            if not out_dir:
                QMessageBox.information(self, "输出目录", "已选择「统一输出到指定目录」，请先选择一个文件夹。")
                return
            try:
                os.makedirs(out_dir, exist_ok=True)
            except Exception as e:
                QMessageBox.critical(self, "输出目录", "无法创建输出目录：\n%s" % e)
                return
        self._save_settings()
        self._processing = True
        self._paused = False
        self._file_done = 0
        self._file_total = len(files)
        self._overall_done = 0
        self._overall_total = 0
        self._files_done = 0
        self._finished_paths = []
        self._current_output_dir = out_dir or os.path.dirname(files[0])
        self._reset_marks()
        self.page_bar.setValue(0)
        self.page_bar.setMaximum(1)
        self.total_bar.setValue(0)
        self.total_bar.setMaximum(max(self._file_total, 1))
        self.current_file_label.setText("准备中…")
        self.page_info_label.setText("")
        self.status_label.setText("正在启动…")
        self.btn_pause.setText("⏸  暂停")

        self.worker = BatchWorkerThread(files, out_dir, self._opts())
        self.worker.file_started.connect(self._on_file_started)
        self.worker.file_progress.connect(self._on_file_progress)
        self.worker.file_finished.connect(self._on_file_finished)
        self.worker.file_error.connect(self._on_file_error)
        self.worker.file_cancelled.connect(self._on_file_cancelled)
        self.worker.all_finished.connect(self._on_all_finished)
        self.worker.status.connect(self._on_status)
        self.worker.start()
        self._update_controls()

    def _on_pause(self):
        if not self._processing or self.worker is None:
            return
        if not self._paused:
            self._paused = True
            self.worker.pause()
            self.btn_pause.setText("▶  继续")
            self.status_label.setText("已暂停（点「继续」恢复）")
        else:
            self._paused = False
            self.worker.resume()
            self.btn_pause.setText("⏸  暂停")
            self.status_label.setText("正在识别…")

    def _on_cancel(self):
        if not self._processing or self.worker is None:
            return
        self.worker.cancel()
        self.status_label.setText("正在取消（等待当前页算完）…")
        self.btn_cancel.setEnabled(False)

    def _on_file_started(self, name, idx):
        self.current_file_label.setText("(%d/%d) %s" % (idx + 1, self._file_total, name))
        self.page_info_label.setText("")
        self.page_bar.setValue(0)
        self.page_bar.setMaximum(1)
        self._mark_item(name, "running")

    def _on_file_progress(self, name, done, total):
        self.page_bar.setMaximum(max(total, 1))
        self.page_bar.setValue(done)
        self.page_info_label.setText("第 %d / %d 页" % (done, total))
        self.status_label.setText("正在识别：%s" % name)

    def _bump_total(self):
        self._files_done = getattr(self, "_files_done", 0) + 1
        self.total_bar.setValue(min(self._files_done, self.total_bar.maximum()))

    def _on_file_finished(self, name, txt, pdf):
        self._file_done += 1
        self._mark_item(name, "done")
        self._finished_paths.append(pdf or txt)
        self._bump_total()

    def _on_file_error(self, name, msg):
        self._file_done += 1
        self._mark_item(name, "error")
        self.status_label.setText("失败：%s" % name)
        self._bump_total()

    def _on_file_cancelled(self, name):
        self._mark_item(name, "")
        self._bump_total()

    def _on_status(self, text):
        self.status_label.setText(text)

    def _on_all_finished(self, ok, failed, cancelled):
        self._processing = False
        self._paused = False
        self.worker = None
        self.current_file_label.setText("本批已结束")
        self.status_label.setText("完成：成功 %d · 失败 %d · 取消 %d" % (ok, failed, cancelled))
        self.btn_pause.setText("⏸  暂停")
        self._update_controls()
        if cancelled and not ok and not failed:
            log("[结束] 已取消")
        elif ok or failed:
            log("[结束] 成功 %d · 失败 %d · 取消 %d" % (ok, failed, cancelled))

    # ---------- 控件状态 ----------
    def _update_controls(self):
        busy = self._processing
        for w in (self.btn_add, self.btn_add_dir, self.btn_remove, self.btn_clear, self.btn_prune,
                  self.file_list, self.text_mode, self.pdf_layer, self.render_combo, self.device_combo,
                  self.chk_small, self.chk_hide, self.chk_overwrite, self.chk_csv, self.chk_mix,
                  self.rb_same, self.rb_custom):
            w.setEnabled(not busy)
        mix_on = (not busy) and self.chk_mix.isChecked()
        self.mix_lang.setEnabled(mix_on)
        self.chk_mix_excl.setEnabled(mix_on)
        self.chk_mix_vert.setEnabled(mix_on)
        self.out_edit.setEnabled((not busy) and self.rb_custom.isChecked())
        self.btn_browse.setEnabled((not busy) and self.rb_custom.isChecked())
        self.btn_start.setEnabled((not busy) and self.file_list.count() > 0)
        self.btn_pause.setEnabled(busy)
        self.btn_cancel.setEnabled(busy)
        self.btn_open.setEnabled(True)

    def closeEvent(self, event):
        if self._processing and self.worker is not None:
            r = QMessageBox.question(self, "正在识别", "当前正在识别文件，确定要退出吗？\n未完成的文件不会生成结果。",
                                     QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if r != QMessageBox.Yes:
                event.ignore()
                return
            self.worker.cancel()
            self.worker.wait(4000)
        try:
            self._save_settings()
        except Exception:
            pass
        event.accept()


def main():
    global _LOG_BUS
    _open_log_file()
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(QSS)
    try:
        app.setFont(QFont("Microsoft YaHei UI", 9))
    except Exception:
        pass
    w = MainWindow()
    w.show()
    rc = app.exec_()
    try:
        if _LOG_FILE is not None:
            _LOG_FILE.flush()
    except Exception:
        pass
    return rc


if __name__ == "__main__":
    sys.exit(main())
