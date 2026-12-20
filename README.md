<div align="center">

# 🏛️ CathayOCR 满文专版

**CathayOCR-ManChu · Manchu Edition**

*满文历史文献 OCR · 离线桌面版 · 满文原文 + 穆麟德转写 + 可搜索双层 PDF*

![status](https://img.shields.io/badge/状态-测试版%20v0.3.0-orange?style=for-the-badge)
![platform](https://img.shields.io/badge/平台-Windows%2010%2F11%2064bit-blue?style=for-the-badge)
![gpu](https://img.shields.io/badge/GPU-DirectML%20%2F%20Vulkan-brightgreen?style=for-the-badge)
![offline](https://img.shields.io/badge/运行-纯本地%20·%20不联网-success?style=for-the-badge)

</div>

> 🧪 **当前为测试版（v0.3.0），不是稳定版。**
> 功能、识别精度、显存策略与授权状态都还在验证与调整中，仅供**个人研究 / 教学 / 内部整理试用**；请勿直接用于生产环境或商业用途，也请务必备份原件。
> 遇到问题欢迎开 Issue 反馈；模型与引擎的授权问题请先阅读下方 [⚠️ 授权与许可](#️-授权与许可)。

---

## 🙏 首先，致谢 OCR 引擎的原作者

**这个软件最核心的能力——「把满文手稿认成字」——完全不属于本仓库。**
它来自香港科技大学（HKUST）**数字人文倡议（Digital Humanities Initiative, DHI）** 的 **manchu.ai / ocr.manchu.ai** 项目，以及论文作者们公开的模型与研究成果。本专版所做的，只是把原作者提供的**浏览器端 Manchu OCR Lite 模型**搬到 Windows 桌面做离线调用，外面套一层批量处理界面、PDF 处理与阅读顺序整理。**模型、权重、训练数据、识别方法的一切功劳归原作者。**

| 致谢对象 | 具体内容 |
|---|---|
| **Prof. Michael Yan Hon Chung（Yan Hon Michael Chung）** | HKUST 人文学部数字人文学助理教授，该 Manchu OCR 研究团队的负责人（hmichung@ust.hk） |
| **Donghyeok Choi** | 论文合作者，香港浸会大学 History, Religious and Philosophy Academy（dhchoi@hkbu.edu.hk） |
| **HKUST Digital Humanities Initiative（DHI）** | 项目支持方，由人文学部与李兆基图书馆共同发起；平台 manchu.ai 已软发布，免费提供在线满文 OCR 与数字档案（联系：dhi@ust.hk） |
| **Manchu OCR Lite 的作者与工程实现** | `ocr.manchu.ai` 网页端所用的合并 ONNX 模型（`manchu-ocr-lite-v4a`）：BQTZ YOLOv8m 词框检测 + Aocha-CRNN（checkpoint-441940）识别，以及网页端的 CTC 解码、穆麟德转写、阅读顺序（`order.js`）等后处理逻辑。本专版的 `manchu_order.py` 即其阅读顺序算法的 Python 移植 |

**论文（请优先引用原作者的工作）**

> Yan Hon Michael Chung & Donghyeok Choi, *Finetuning Vision-Language Models as OCR Systems for Low-Resource Languages: A Case Study of Manchu*, arXiv:2507.06761 (2025); Computational Humanities Research (2026), doi:10.1017/chr.2026.10042.
> 代码与权重：<https://github.com/mic7ch1/ManchuAI-OCR> · 平台：<https://manchu.ai> · 项目报道：<https://digitalhumanities.hkust.edu.hk/news/hkust-research-team-develops-ai-infrastructure-for-manchu-historical-sources>

**同样感谢**：开源的 [PaddleOCR / PP-OCRv6](https://github.com/PaddlePaddle/PaddleOCR)、[ncnn](https://github.com/Tencent/ncnn)、PPOCR-ncnn-Vulkan、ONNX Runtime / DirectML、PyMuPDF、PyQt、Noto Sans Mongolian（SIL OFL 1.1），以及 [CathayOCR](https://github.com/zzhjim02/CathayOCR) Lite v1.3.5 的界面与 PDF 处理链路（本专版由此改编，第二语言引擎直接复用其随附插件）。

> 完整的致谢、引用格式与授权说明见 **[CREDITS.md](CREDITS.md)**。

---

## 📥 下载（v0.3.0 测试版）

> 🔙 **文献里没有满文？** 更推荐 [CathayOCR 主仓库](https://github.com/zzhjim02/CathayOCR)（[Releases](https://github.com/zzhjim02/CathayOCR/releases/latest)）；本专版以满文为主，除满汉合璧外也支持中 / 日 / 英等**其他语言与满文混排**（开「混合处理模式」）。

到 **[Releases / v0.3.0](https://github.com/zzhjim02/CathayOCR-ManChu/releases/tag/v0.3.0)** 下载，二选一即可（内容完全一致，均免安装运行环境、支持中文路径、纯本地不联网）：

| 文件 | 大小 | 说明 |
|---|---|---|
| `CathayOCR 满文专版0.3.0_安装包.exe` | ≈ 388 MB | 图形安装向导（青墨绿 + 暖金，同 Cathay 全家桶安装程序外观），默认装到用户目录，无需管理员权限；自动建开始菜单 / 桌面快捷方式，可在「应用和功能」卸载 |
| `CathayOCR 满文专版0.3.0_便携版.zip` | ≈ 354 MB | 解压到任意文件夹（U 盘 / 网盘目录均可），双击 `CathayOCR 满文版.exe` 即用，不写注册表 |
| 📦 百度网盘（备用下载） | — | 👉 [https://pan.baidu.com/s/1XDGer1m68hu3I7qHtLeRHA?pwd=9kzm](https://pan.baidu.com/s/1XDGer1m68hu3I7qHtLeRHA?pwd=9kzm)（提取码 `9kzm`），GitHub 下载慢时可用 |

> ℹ️ GitHub 的附件名不能带中文（会被自动去掉），所以从 Releases 下载下来的文件名是 `CathayOCR.0.3.0_.exe` / `CathayOCR.0.3.0_.zip`，**内容完全一样**（Release 页面上显示的是中文名）；想保留中文文件名可用上方百度网盘，或下载后自行重命名。

> ⚠️ **GitHub 仓库里没有可执行程序与模型**：ONNX 模型 145 MB、Vulkan 引擎 142 MB、便携 Python 1.1 GB 都超过 GitHub 单文件 100 MB 限制，全部随上面两个成品包分发。**只想要软件就下 Release，不用 clone 仓库。**

---

## 🔍 它能做什么

- **只用一个满文模型**：HKUST manchu.ai 的 Manchu OCR Lite（单个 ONNX 文件，YOLOv8m 检测 + CRNN/CTC 识别），本地 ONNX Runtime 推理，不联网、不上传。
- **输出**：`<名称>_result.txt`（穆麟德转写 + 满文 Unicode 原文，按满文竖栏从左到右整理）、`<名称>_layered.pdf`（可搜索双层 PDF，满文原文竖排文字层）；**默认不导出 `_words.csv`**，勾选「导出逐词 CSV」才生成逐词坐标与置信度。
- **GPU 加速（多品牌通用）**：`onnxruntime-directml` 的 DirectML 后端，NVIDIA / AMD / Intel 同一份包无需转模型；「自动」优先独显并自动回退 CPU。RTX 5060 实测约 **0.15–0.5 秒/页**（CPU 1.7–4.5 秒/页）。为兼顾全速与显存：保留 DML 内存池、每 30 页重建会话、批次结束释放、异常页先「低显存 GPU」重试再退 CPU。
- **混合处理模式（v0.3.0，默认关）**：满文识别并导出后，再用 **Vulkan + PP-OCRv6 medium**（ncnn，与 CathayOCR Lite 同款引擎）识别与满文混排的第二语言（中 / 日 / 英 / 拉丁语系 / 希腊文），把结果**追加**到每页 TXT 的 `【第二语言】` 块与双层 PDF 的新透明文字层，**不覆盖满文原文**；支持「中文竖排识别」「排除满文区域」「导出逐词 CSV」等开关，**不按置信度丢弃低分行**。
- **批量**：PDF / PNG / JPG / TIFF（多帧按页展开）/ BMP / WEBP，可拖放文件与文件夹，支持暂停 / 取消 / 统一输出目录 / 日志落盘。

详细使用说明、选项释义、显存策略实测与验证记录见 [`docs/详细使用说明.md`](docs/详细使用说明.md)；功能亮点见 [`docs/软件介绍.md`](docs/软件介绍.md)；版本变化见 [`docs/更新说明.md`](docs/更新说明.md)。

---

## 🚀 三步上手

1. 解压 / 安装 → 双击 **`CathayOCR 满文版.exe`**（先出「运行日志」窗口，随后主界面出现）。
2. 把 PDF 或图片拖进「文件列表」；要识别混排汉字 / 英文就勾选「混合处理模式」并选第二语言（竖排中文另勾「中文竖排识别」）。
3. 点 **▶ 开始识别** → 输出文件写到源文件旁（或你指定的目录）→ 点「📂 打开输出目录」。

系统要求：Windows 10/11 64 位；满文识别无独显也能跑。混合处理模式的第二语言识别另需 Vulkan 显卡（无独显时自动退回 ncnn CPU，较慢但可用）。

> 📦 备用下载：[百度网盘](https://pan.baidu.com/s/1XDGer1m68hu3I7qHtLeRHA?pwd=9kzm)（提取码 `9kzm`）。

---

## 📂 这个仓库里有什么

```
CathayOCR-ManChu/
├── README.md / CREDITS.md        # 说明与致谢、授权
├── docs/                          # 详细使用说明 / 软件介绍 / 更新说明
├── CathayOCR-MANCHU/               # 主程序 Python 源码
│   ├── umi_ocr_pdf_processor_ui.py  # 界面 + 批量处理 + TXT/双层 PDF/CSV + 混排追加
│   ├── manchu_engine.py             # 满文 ONNX 推理（CPU / DirectML、会话重建与降级）
│   ├── vulkan_ocr.py                # 第二语言引擎封装（Vulkan PP-OCRv6、设备选择、语言/竖排过滤）
│   ├── manchu_order.py              # 阅读顺序（官方 order.js 的 Python 移植）
│   ├── launcher.py                  # 启动器（日志窗口、环境自检）
│   ├── fonts/                       # Noto Sans Mongolian + OFL.txt（双层 PDF 文字层）
│   └── CathayOCR 满文版.bat / CathayOCR.ico
└── 启动.bat                       # 后备入口
```

**不包含**：`models/manchu-ocr-lite-v4a.onnx`（145 MB，原作者模型）、`ncnn/PPOCR-ncnn-Vulkan/`（142 MB）、`portapython/`（1.1 GB）、打包好的 exe / zip、运行日志与测试样例。它们都在 Release 成品包里。

想从源码直接运行，需要自备 Python 3.10 + `PyQt5 / PyMuPDF / Pillow / numpy / onnxruntime-directml==1.23.0`，以及上面提到的模型与第二语言引擎文件，目录结构参照 `docs/详细使用说明.md` 的「文件结构」一节。

---

## ⚠️ 授权与许可

- **满文模型版权归 HKUST manchu.ai 团队 / 原作者所有**。截至 2026-12-20，官方前端仓库 `github.com/mic7ch1/manchu-ocr-lite` 仍未公开访问，**模型文件本身没有附带许可证声明**。本专版把它作为满文模型离线调用，**仅建议用于个人研究 / 教学 / 内部整理**；商用、再分发或对外提供服务前，请先联系原作者（dhi@ust.hk / hmichung@ust.hk）确认授权。
- 本仓库**只提供程序源码**，不提供该模型；Release 成品包为方便试用而内置，若原作者提出异议将按要求调整或下架。
- 第二语言引擎（PP-OCRv6 模型 Apache-2.0、ncnn BSD-3-Clause、OpenCV Apache-2.0）与 Noto Sans Mongolian（SIL OFL 1.1）各有自己的许可与署名要求。
- 本专版程序代码改编自 CathayOCR Lite v1.3.5（Cathay 系列），并移植了原项目 `order.js` 的阅读顺序算法；名称里的 "CathayOCR" 是软件家族系列名，**本专版与 HKUST / manchu.ai 官方无关**，也不是原作者的官方发行版。

---

## 🔗 相关链接

- 原作者平台：[manchu.ai](https://manchu.ai) · [HKUST DHI 项目报道](https://digitalhumanities.hkust.edu.hk/news/hkust-research-team-develops-ai-infrastructure-for-manchu-historical-sources) · [论文 arXiv:2507.06761](https://arxiv.org/abs/2507.06761) · [ManchuAI-OCR 代码与权重](https://github.com/mic7ch1/ManchuAI-OCR)
- Cathay 系列：[总览](https://github.com/zzhjim02/Cathay) · [CathayOCR](https://github.com/zzhjim02/CathayOCR) · [CathayFinder](https://github.com/zzhjim02/CathayFinder) · [CathayHub](https://github.com/zzhjim02/CathayHub)

<div align="center">

**🧪 测试版 · 请备份原件 · 识别能力归功于 HKUST manchu.ai 团队 🙏**

</div>
