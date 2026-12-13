<div align="center">

# FilmDesk Studio

### 开源胶片多图拼接翻拍 · 对数密度域反相 · 实测色卡标定与 HDR 桌面工作台

**Open-Source Tethered Multi-Tile Camera Film Scanning, 32-bit Linear HDR Stitching, Optical-Density C-41 Inversion, ColorChecker CIEDE2000 Calibration, and Rec.2020 PQ Mastering (macOS).**

[![License: MIT](https://img.shields.io/badge/License-MIT-2ea043.svg)](LICENSE)
[![Platform: macOS](https://img.shields.io/badge/Platform-macOS%20(Tauri%202%20%2B%20Python%203.12)-1f6feb.svg)](#-环境准备与快速开始)
[![Tests: 119 Passing](https://img.shields.io/badge/Tests-119%20Passed-2ea043.svg)](#架构与核心模块)
[![HDR: 32-bit Float & XDR PQ](https://img.shields.io/badge/HDR-32--bit%20Float%20%26%20Rec.2020%20PQ-d29922.svg)](#核心能力)
[![PRs Welcome](https://img.shields.io/badge/PRs-Welcome%20(Calibrations%20%26%20Cameras)-8957e5.svg)](CONTRIBUTING.md)

<br/>

<img src="docs/assets/hero-c400-result.jpg" alt="FilmDesk Studio — Canon EOS 5D Mark II 6-Tile 32-bit HDR Scan of Fujifilm C400" width="94%" />

*实拍样片：Nikon 35Ti · Fujifilm C400 负片 → Canon EOS 5D Mark II 微距 6 格 × 3 档包围（±2.0 EV）手推翻拍 → FilmDesk 32-bit 刚体拼接 + 诺日士参考风格预设 + 自动裁切直出（6,000 万+ 像素线性母版）*

</div>

---

## 这是什么，解决什么实际问题？

FilmDesk Studio 是一套面向 macOS 的本地桌面翻拍工作台，目标是用**一台支持 `libgphoto2` 的数码相机 + 微距镜头 + 平底手推片夹 + 普通高显指灯板**，低成本完成高质量、可复现的胶片数字化：

- **免电控滑台的多图拼接**：通过实时取景特征追踪与缺口雷达引导手推片夹，停稳后自动触发快门，用 135 机身拍出覆盖 135/120 画幅的高分辨率无缝拼接图；
- **干净的线性归档母版**：原生 14-bit Bayer RAW 等增益解码、多档快门包围 `float32` HDR 融合、融合后浮电平场消除暗角与灯板不均，留下可长期重算的 16/32-bit 线性负片 TIFF 与原始 RAW；
- **可重复的整卷流程与防漂移保护**：把「拍灯板平场 → 拍空白片头锁片基与基准快门 → 固定条件翻拍整卷」固化进 App，并内置拍摄期防漂移拦截（防止误碰机身快门/ISO/光圈或更换平场文件）；
- **三层解耦的色彩渲染路径**：同时提供「经验风格预设」「基于 52 款公开相机 SSF 的理论光谱先验」与「基于实拍 ColorChecker 24 色卡的 CIEDE2000 回归标定」，并支持 16-bit SDR TIFF/JPEG 与 Rec.2020 PQ HDR 输出。

---

## 实拍样片与科学边界说明

### 1. 32-bit 线性负片母版 → 对数密度域反相直出（经验风格预设）
<img src="docs/assets/pipeline-comparison.jpg" alt="Raw 32-bit Linear C-41 Negative vs FilmDesk Optical-Density Inversion" width="100%" />

### 2. 三种扫描仪参考风格预设对比（同底片 · 经验参数起点）
<img src="docs/assets/scanner-profiles-compare.jpg" alt="Noritsu HS-1800 vs Fujifilm Frontier SP-3000 vs Hasselblad Flextight X5 Style Presets" width="100%" />

> **务实的科学边界说明**
> - **线性归档母版**（原始 CR2 + 未反相的 16/32-bit 线性拼接 TIFF）才是底片信息的真实留底；
> - 内置的 3 款扫描仪参考风格（`Noritsu HS-1800` / `Frontier SP-3000` / `Flextight X5`）与 16 款胶卷预设属于**对数光密度域的经验参数起点**，方便没有色卡时快速出片，**不是**经过仪器标定的商业扫描仪硬件复刻；
> - 内置的 52 款相机 SSF 光谱先验属于**理论物理先验（`theoretical_prior`）**，反映传感器与标准灯板的光谱特性，同样**不等同于**某卷具体胶片的实拍标定；
> - 若追求可量化的客观色差（$\Delta E_{00}$），请用同一卷胶片实拍空白片基 + ColorChecker Classic 24 色卡，通过 App 内置的 4 角点选向导或 `main.py calibrate` 生成实测 `.filmdesk_calib.json` 配置。

---

## 标准翻拍工作流（如何稳定扫完一整卷）

```mermaid
flowchart LR
  S1["① 拍空白灯板<br/>不放底片，生成平场<br/>（倍率不变可长期复用）"] --> S2["② 拍本卷空白片头<br/>定本卷快门/ISO/光圈<br/>点击「仅锁片基 B」"]
  S2 --> S3["③ 防漂移护栏开拍<br/>手推缺口雷达 + HDR 包围<br/>拨盘漂移自动急停拦截"]
  S3 --> S4["④ 线性融合与刚体拼接<br/>先 HDR 融合再浮电平场<br/>输出 16/32-bit 线性母版"]
  S4 --> S5["⑤ 三模式出片 & 配方留底<br/>经验风格 / 光谱先验 / 实测标定<br/>每张成片独立 .recipe.json"]
```

1. **先拍光源（平场）**：不放底片，固定光圈与微距倍率，对空白灯板拍 1 张校准 RAW 并生成平场（不换镜头和倍率可一直复用）。
2. **再拍片基（每卷 1 次）**：移至冲洗好的未曝光透明橙色片头，测光定好本卷固定快门/ISO/光圈，点击锁定本卷真实片基 $B_c$，默认开启**拍摄期防漂移硬拦截**（锁卷状态原子保存至工作区 `roll_state.json`，连扫下一格与重启 App 均不丢失）。
3. **固定条件翻拍画格**：正常推片采集与拼接；若未做色卡标定，挑 1 张曝光正常的代表格点「全参数锁整卷」（保留已测片基 $B_c$，固定黑位/白点/斜率/XDR 锚点），随后整卷零漂移批量出片；若已用同款胶卷拍过 ColorChecker，直接加载或通过 App 4 角向导拟合 `.filmdesk_calib.json` 启用 `calibrated` 引擎。

---

## 核心能力

1. **自由边拍边拼 & 缺口雷达（Free-Scan & Gap Radar）**
   首张拍摄后手推片夹，实时 ORB 追踪并拼接缩略全景、标出未覆盖缺口，停稳达标自动触发快门（亦保留传统固定网格模式）。
2. **14-bit Bayer RAW / EXIF 测光与 Deferred-CR2 可靠联机**
   直读 14-bit RAW 通道分位数与文件头硬件 EXIF 快门时长，支持单张 ETTR 与 `3×/5×` 多档快门包围；默认开启 **Deferred-CR2**（拍时仅回传 `0 EV` 预览 JPG 降低 USB 堵塞风险，拼接前自动 USB 批量回传或从读卡器目录秒拷导入）。
3. **融合后浮点平场校正 & SIFT+Kabsch 刚体拼接**
   HDR 包围先按原始 `uint16` 读数完成饱和剔除与加权融合，再在 `float32` 域乘算平场增益（避免 `< 1.0` 平场增益掩盖高光削波）；随后通过 SIFT + Kabsch 全局刚体平差校正手推微旋角并流式输出 16/32-bit 线性 TIFF 母版。
4. **拍摄期防漂移护栏 & 全参数整卷锁定**
   - 绑定快门、ISO、光圈与平场文件 **SHA-256**（直接解析 `libgphoto2` 真实嵌套相机字段）；锁卷期间拦截软件误改曝光参数，每格首拍前核对机身当前读数，拨盘被误碰或平场文件被替换即自动急停告警；
   - 全参数锁整卷保留此前实测的空白片基，禁止误用纯空白格定全卷阶调；提供「关闭高光自动中和」开关（固定斜率为 `1.0`）。
5. **三套解耦的色彩渲染模式 + 独立可复算配方**
   - **① 经验风格（`density`）**：对数光密度域反相，内置 3 种扫描仪参考风格 × 16 款胶卷风格起点（Fuji / Kodak / 电影卷 / 黑白），支持 46ms 实时曝光/色温/色调微调、自动紧贴画框裁切与药膜面水平镜像；
   - **② 相机光谱先验（`theoretical_prior`）**：内置 **52 款实测相机光谱灵敏度（Apache-2.0，来自 `rawtoaces-data`）** 与 **8 种 CIE 015:2018 标准光源（BSD-3-Clause，来自 `colour-science`）**，提供蓝通道衰减诊断与可调阻尼强度（`0–100%`）的理论解串扰矩阵；
   - **③ 实测色卡标定（`calibrated`）**：内置官方 **ColorChecker24（2014 年 11 月前/后两版 D50 Lab + Bradford 色适应）** 与纯 NumPy **ISO/CIE 11664-6 CIEDE2000** 评测内核；桌面端内置**可视化 4 角点选向导**（带凸四边形/越界/同图 SHA-256 校验与跨曝光截断前 EV 归一评测），一键生成并启用 `.filmdesk_calib.json`（预览与 SDR 导出与 Python 逐像素一致，损坏配置直接报错不静默降级）；
   - 每份输出自动写入独立的 `<output_filename>.recipe.json`（含输入与配置 SHA-256、引擎版本与完整权重，同名 TIFF 与 JPEG 互不覆盖），同时保留 Darktable GUI 手动精修出口。
6. **Rec.2020 PQ HDR 输出（Apple XDR 显示支持）**
   在经验密度引擎下可导出注入 W3C PNGv3 `cICP (9/16/0/1)` + `cLLI` + `mDCV` 元数据的 16-bit Rec.2020 PQ PNG（及可选 10-bit AVIF）；启用 SDR 色卡标定配置时明确阻止静默降级导出 XDR。

---

## 相机兼容性与内置光谱库

- **USB 联机采集**基于 `libgphoto2`：目前 **Canon EOS 5D Mark II** 已完成全链路实机验证；其余 Canon EOS、Sony、Nikon、Fujifilm 机身欢迎按 [CONTRIBUTING.md](CONTRIBUTING.md) 提交 `main.py probe` 脱敏报告协助适配。
- **相机光谱灵敏度先验库（Apache-2.0）**已内置 **52 款主流机身**（涵盖 Canon 5D/5D2/5D3/5D4/5DS/R/R5/R6/1DX2、Nikon D700/D800E/D810/D850/Z f、Sony A7 III/IV/C II/R II–IV/S II–III/A9/A6400、Fujifilm X-T3/X-T4/GFX 100 等，运行 `python main.py list-priors` 查看完整清单）。

---

## 架构与核心模块

```text
filmdesk/
├── README.md                        # 项目说明、工作流与科学边界
├── CONTRIBUTING.md                  # 实测标定征集、新机型适配与 PR 指南
├── THIRD_PARTY_LICENSES.md          # Apache-2.0 / BSD-3-Clause 上游数据许可与署名
├── llms.txt                         # 面向 AI Agent 的结构化项目索引
├── docs/
│   ├── PRD.md                       # 产品需求规格书
│   ├── REFERENCES.md                # 学术论文、SMPTE/CIE 标准与开源项目引用
│   ├── CALIBRATION_GUIDE.md         # 36 张实拍标定测试卷清单与 CLI/App 操作说明
│   └── assets/                      # 实拍样片与对比图
├── engine/                          # Python 3.12 本地相机 / 视觉 / HDR 拼接 / 色彩 Sidecar 引擎
│   ├── main.py                      # CLI（serve / probe / linear / join / calibrate / evaluate / list-priors / spectral-prior）
│   ├── filmdesk_engine/
│   │   ├── config.py                # 机身配置白名单、画幅定义与视觉阈值
│   │   ├── data/                    # 52 款相机 SSF（Apache-2.0）、8 种 CIE 光源与官方双版次 ColorChecker24（BSD-3-Clause）
│   │   ├── camera/                  # libgphoto2 联机驱动、Deferred-CR2 与多档快门包围
│   │   ├── vision/                  # 齿孔倍率定标、Bayer RAW/EXIF 测光、ORB 追踪与缺口雷达
│   │   ├── stitch/                  # 线性 RAW 解码、HDR 融合、浮电平场与 SIFT+Kabsch 刚体拼接
│   │   ├── color/                   # density_engine / colorimetry (CIEDE2000) / calibration / spectral_prior / xdr / darktable
│   │   ├── runtime.py               # 单持有者状态机、roll_state.json 持久化与防漂移护栏
│   │   └── server.py                # 本地回环 FastAPI + WebSocket 服务
│   └── tests/                       # 119 项无硬件单元测试与端到端回归测试
└── app/                             # Tauri 2 (Rust) + React 19 + TypeScript 桌面应用
    ├── src/                         # 三步定标面板、实时取景、4 角色卡标定向导与三模式后期灯箱
    └── src-tauri/                   # Rust Sidecar 进程守护、优雅释放 USB 与原生文件对话框
```

---

## 环境准备与快速开始

### 1. 系统依赖（macOS）

```bash
# USB 相机联机驱动（必需）
brew install libgphoto2

# 10-bit PQ AVIF 编码器（可选，未安装时仍输出 16-bit Rec.2020 PQ PNG）
brew install libavif

# Darktable 手动精修出口（可选，日常出片不依赖 Darktable）
brew install --cask darktable
```

### 2. 初始化 Python Sidecar 引擎并运行测试

```bash
cd engine
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 运行 119 项无硬件自动化测试
PYTHONPATH=. .venv/bin/pytest -q
```

### 3. 启动桌面工作台

```bash
cd app
npm install
npm run tauri dev
```

构建独立桌面安装包（`.app` / `.dmg`）：

```bash
cd app
npm run tauri build
```

---

## 实拍机位建议与快捷键

### 推荐机位设置（以 Canon EOS 5D Mark II 为例）
1. 机身模式拨至 **`M`（手动曝光）**，驱动设为 **`Single`（单张）**，镜头切至 **`MF` 手动对焦**；
2. 机身画质设为 **`RAW + M`** 或 **`RAW + L`**，存储目标设为 **`Memory card`**（存储卡始终保留完整硬件原片）；
3. 开启 **「实时显示拍摄」+「曝光模拟」**，关闭 **「自动关闭电源」**；
4. 底片建议**药膜面（哑光面）朝上**放置以防牛顿环并获最佳锐度，在步骤 ③ 勾选 **「药膜面水平镜像回正」**。

### 全局快捷键

| 快捷键 | 功能 |
| :---: | :--- |
| `Space` / `Esc` | **最高优先级紧急急停**（立即解除自动快门待命） |
| `Enter` | 手动触发首张或当前到位区域快门 |
| `A` | 开启 / 暂停推片自动快门 |
| `I` | 切换实时取景与雷达缩略图的视觉反相预览 |
| `G` | 显示 / 隐藏中心十字与起拍留边标线 |
| `M` | 开启 / 关闭提示音 |
| `1` / `2` / `3` | 切换「① 定标测光 / ② 推片采集 / ③ 后期与 XDR」阶段 |

---

## 数据安全铁律

1. **绝不自动重拍快门**：一旦下发快门指令，若遇 USB 超时或双文件未收齐立即停机告警，绝不静默重发快门。
2. **绝不删除相机存储卡文件**：全程不调用 `file_delete`，相机存储卡始终保留完整备份。
3. **原子写盘与无损留底**：所有原片与配置经临时文件 + 原子替换写入；退回补拍、中断残缺包围与删除历史组（移入废纸篓）均不直接粉碎字节。
4. **纯本地回环零遥测**：Sidecar 仅绑定 `127.0.0.1` 随机端口与一次性鉴权 Token；只读体检报告自动剥离序列号、机主与版权信息。

---

## 科学参考、实测标定与社区共建

坦诚地说，FilmDesk 目前已经把线性采集、平场、HDR 融合、拼接、防漂移锁卷、公开相机光谱先验与 `CIEDE2000` 色卡标定工具链做好了，但**单靠个人手头有限的机身、灯板与胶卷，远不足以建立覆盖常见卷种的实测色彩标定库**。目前项目尚未发布某款具体胶卷的实拍 $\Delta E_{00}$ 精度声明。

如果你恰好也在用相机翻拍胶片，手头有 ColorChecker 色卡或同底片的冲印店实扫对照，非常诚恳地欢迎参与共建——哪怕只是一卷胶片的实测数据或一份 `main.py probe` 机身报告，都会直接帮助到其他玩家：

- **[参与贡献与实测标定征集（CONTRIBUTING.md）](CONTRIBUTING.md)**
- **[实测色卡标定指南（docs/CALIBRATION_GUIDE.md）](docs/CALIBRATION_GUIDE.md)**
- **[科学参考、行业标准与开源致谢（docs/REFERENCES.md）](docs/REFERENCES.md)**
- **[第三方内置数据许可说明（THIRD_PARTY_LICENSES.md）](THIRD_PARTY_LICENSES.md)**

---

## License

Released under the [MIT License](LICENSE). Third-party bundled spectral/colorimetric datasets are redistributed under Apache-2.0 and BSD-3-Clause; see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
