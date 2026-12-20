# 致谢与引用 · Credits

> **本项目的满文识别能力，全部来自香港科技大学 manchu.ai 团队的原作者。**
> 我们只做了「把官方浏览器端模型搬到 Windows 桌面离线运行 + 批量 PDF 处理界面 + 阅读顺序/输出整理」，没有训练模型，也没有改进模型权重。若这个工具有用，请把功劳、引用与反馈给到原作者。

## 一、满文 OCR 引擎（核心）

| | |
|---|---|
| 项目 | **manchu.ai / Manchu OCR Lite**（<https://manchu.ai>；在线 OCR <https://ocr.manchu.ai>） |
| 单位 | 香港科技大学 The Hong Kong University of Science and Technology (HKUST)，**Digital Humanities Initiative (DHI)**（人文学部 Division of Humanities 与李兆基图书馆共同发起） |
| 负责人 | **Prof. Michael Yan Hon Chung（Yan Hon Michael Chung）**，HKUST Division of Humanities, Assistant Professor in Digital Humanities — hmichung@ust.hk |
| 论文合作者 | **Donghyeok Choi**，Hong Kong Baptist University, History, Religious and Philosophy Academy — dhchoi@hkbu.edu.hk |
| 联系方式 | dhi@ust.hk · 项目报道 <https://digitalhumanities.hkust.edu.hk/news/hkust-research-team-develops-ai-infrastructure-for-manchu-historical-sources> |
| 本专版使用的成果 | 网页端 **Manchu OCR Lite** 合并 ONNX 模型（`manchu-ocr-lite-v4a_yolo-bqtz_crnn-aocha441940.onnx`，151,757,601 bytes）：`BQTZ YOLOv8m` 词框检测 + `Aocha-CRNN checkpoint-441940` 识别；`idx2char.json`（32 项）；网页端 CTC 折叠解码、穆麟德（Möllendorff）转写、置信度、非满文过滤与阅读顺序 `order.js` |
| 本专版的移植 | `manchu_engine.py`（ONNX Runtime 推理 + 后处理）、`manchu_order.py`（`order.js` 阅读顺序的 Python 移植） |

**论文 / 引用**

> Yan Hon Michael Chung and Donghyeok Choi, "Finetuning Vision-Language Models as OCR Systems for Low-Resource Languages: A Case Study of Manchu", arXiv:2507.06761 (9 July 2025); *Computational Humanities Research* (2026), doi:10.1017/chr.2026.10042.

```bibtex
@article{chung2025manchuocr,
  title   = {Finetuning Vision-Language Models as OCR Systems for Low-Resource Languages: A Case Study of Manchu},
  author  = {Chung, Yan Hon Michael and Choi, Donghyeok},
  journal = {arXiv preprint arXiv:2507.06761},
  year    = {2025},
  url     = {https://arxiv.org/abs/2507.06761}
}
```

代码与模型权重（论文中开源的部分）：<https://github.com/mic7ch1/ManchuAI-OCR> · Hugging Face `mic7ch1`。
研究还涉及「Playing Heaven: Remapping Early Modern Neo-Confucian Worlds with AI」与柏林国家图书馆（Staatsbibliothek zu Berlin）的合作，详见 HKUST DHI 的项目报道。

## 二、第二语言（混排）引擎与开源组件

- **PaddleOCR / PP-OCRv6 medium 检测与识别模型、ppocr_keys_v6.txt**（Apache-2.0）
- **PPOCR-ncnn-Vulkan / `ppocr_ocr_vulkan.exe`**、**ncnn**（BSD-3-Clause）、**OpenCV**（Apache-2.0）——取自 [CathayOCR](https://github.com/zzhjim02/CathayOCR) Lite v1.3.5 随附的 PPOCR-ncnn-Vulkan 插件
- **ONNX Runtime / onnxruntime-directml 1.23.0**、**PyQt5**、**PyMuPDF**、**Pillow**、**numpy**
- **Noto Sans Mongolian**（Google Noto，SIL Open Font License 1.1，见 `CathayOCR-MANCHU/fonts/OFL.txt`）——用于双层 PDF 的满文文字层
- **CathayOCR Lite v1.3.5**：启动器、便携 Python 环境、批量处理 / 进度 / 日志 / 设置持久化，以及 PDF 渲染与双层 PDF 写出思路；本专版程序代码由此改编

## 三、授权与边界

1. 满文 ONNX 模型版权归上述原作者 / HKUST 团队所有。截至 2026-12-20，官方前端仓库 `github.com/mic7ch1/manchu-ocr-lite` 未开放访问，**模型文件本身没有附带许可证声明**；本专版仅供个人研究 / 教学 / 内部整理试用，商用或再分发前请先联系 dhi@ust.hk 确认授权。
2. 本仓库只放程序源码与文档；模型、Vulkan 引擎、便携 Python 均随 Release 成品包分发，如原作者提出异议，将按要求调整或下架。
3. 本项目与 HKUST / manchu.ai 官方无关，不是其官方发行版；名称 "CathayOCR" 为本软件家族系列名。
4. 第二语言引擎与字体各自的许可证以各自上游为准；再分发时请遵守署名与同协议要求。

---

**再次感谢原作者把满文 OCR 做成可用的工具、并公开模型与研究成果。** 没有他们的工作，就没有这个专版。
