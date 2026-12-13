<div align="center">

# FilmDesk Studio

### 开源超亿像素胶片多图拼接翻拍 · 物理密度域去色罩 · Apple XDR 真 HDR 桌面工作台

**Open-Source Tethered Multi-Tile Camera Film Scanning, 32-bit Linear HDR Stitching, Beer-Lambert C-41 Negative Inversion (Noritsu HS-1800 / Frontier SP-3000 / Flextight X5), and Apple XDR Rec.2020 PQ Mastering Studio.**

[![License: MIT](https://img.shields.io/badge/License-MIT-2ea043.svg)](LICENSE)
[![Platform: macOS](https://img.shields.io/badge/Platform-macOS%20(Tauri%202%20%2B%20Python%203.12)-1f6feb.svg)](#-环境准备与快速开始)
[![Tests: 104 Passing](https://img.shields.io/badge/Tests-104%20Passed-2ea043.svg)](#架构与核心模块)
[![HDR: 32-bit Float & XDR PQ](https://img.shields.io/badge/HDR-32--bit%20Float%20%26%20Apple%20XDR%201000nit-d29922.svg)](#-apple-xdr-真-hdr-交付rec2020--pq-st-2084)
[![PRs Welcome](https://img.shields.io/badge/PRs-Welcome%20(Cameras%20%26%20Film%20Stocks)-8957e5.svg)](CONTRIBUTING.md)

<br/>

<img src="docs/assets/hero-c400-result.jpg" alt="FilmDesk Studio — Canon EOS 5D Mark II 6-Tile 32-bit HDR Scan of Fujifilm C400 rendered with Noritsu HS-1800 Engine" width="94%" />

*实拍样片：Nikon 35Ti · Fujifilm C400 负片 → Canon EOS 5D Mark II 微距 6 格 × 3 档包围（±2.0 EV）手推翻拍 → FilmDesk 32-bit 刚体拼接 + 诺日士 HS-1800 物理密度引擎 + 一键自动裁切直出（6,000 万+ 像素无损母版）*

</div>

---

## 为什么做 FilmDesk Studio？

翻拍胶片长期存在一个「不可能三角」：
- **花上万元买电控 XY 滑台 / 哈苏 Flextight / 诺日士 HS-1800**？成本极高、维护困难、老旧接口难以接入现代 macOS；
- **单张相机翻拍**？135 尚可，一旦拍 120 中画幅或追求高倍微距解析力，单张像素与镜头边缘锐度捉襟见肘，且传统单曝光容易在高密度云层/暗部片基之间顾此失彼；
- **普通去色罩插件**？把相机原生 RAW 当作 sRGB 直接反相，不仅无法分离 C-41 三层染料的光谱串扰（画面发灰、低饱和或云层偏黄），也无法真正发挥 MacBook Pro / Pro Display XDR 屏幕的 1000–1600 nit 硬件动态范围。

**FilmDesk Studio 用纯软件计算光学与辐射度管线打破这个三角**：
你只需要一台支持 `libgphoto2` 的数码相机 + 微距镜头 + 普通高显指灯板 + **平底手推片夹**，就能获得：
1. **免电控滑台的亿级像素多图拼接**（屏幕实时缺口雷达引导手推，停稳即自动拍）；
2. **媲美商用冲印机（Noritsu HS-1800 / Frontier SP-3000 / Flextight X5）的对数密度域去色罩色彩**；
3. **16-bit 归档 TIFF + Apple XDR 1000 nit 真 HDR（Rec.2020 PQ）同步交付**。

---

## 实拍效果对比

### 1. 32-bit 线性橙罩负片母版 → 比尔-朗伯物理密度域直出正片
<img src="docs/assets/pipeline-comparison.jpg" alt="Raw 32-bit Linear C-41 Negative vs FilmDesk Beer-Lambert Physical Density Engine" width="100%" />

### 2. 三大商用扫描仪风格预设实时切换（同底片 · 零手动调色）
<img src="docs/assets/scanner-profiles-compare.jpg" alt="Noritsu HS-1800 vs Fujifilm Frontier SP-3000 vs Hasselblad Flextight X5 Scanner Style Presets" width="100%" />

> **科学边界说明**：FilmDesk 明确区分 **「线性数字化归档母版」**（未反相的原始 RAW + 32-bit 浮点线性拼接 TIFF，真正用于长期留底与后续标定重算）与 **「经验密度域风格渲染」**（以下扫描仪与胶卷预设基于对数光密度域的 3×3 经验解串扰矩阵与特征曲线，参考商用机扫视觉审美调校，**尚非经过标准色卡 ΔE00 实测标定的仪器级逆向还原**）。

- **Noritsu HS-1800 风格（默认）**：参考冲印店 HS-1800 视觉风格调校，宽动态、清透中性白点与干净颗粒；
- **Frontier SP-3000 风格**：中高反差经验特征曲线、暖阳高光与微青暗部，并附带 **Oklab 仅色度颗粒平滑**（保留亮度锐度与胶片颗粒感）；
- **Flextight X5 风格**：平直宽容度预设，留出更多高暗部调色余量（若追求无损长期归档，请以拼接输出的 32-bit 线性负片 TIFF 与原始 CR2 为准）。

---

## 核心技术管线

```mermaid
flowchart LR
  A["① 定标与测光<br/>齿孔倍率 + 14-bit RAW 包围测光<br/>+ 空白灯板平场暗角校准"] --> B["② 自由推片采集<br/>ORB 实时追踪 + 缺口雷达<br/>+ Deferred-CR2 3×±2EV 包围"]
  B --> C["③ 线性 HDR 融合拼接<br/>平场除暗角 + 32-bit Float HDR<br/>+ SIFT+Kabsch 刚体流式融合"]
  C --> D["比尔-朗伯密度域引擎<br/>积分密度 → 3×3 解串扰 → RA-4 S曲线<br/>HS-1800 / SP-3000 / X5 × 16 款胶卷"]
  D --> E["16-bit TIFF / 95% JPG<br/>46ms 三滑块微调 · 自动画框裁切<br/>整卷片基锁定 · 水平镜像"]
  D --> F["Apple XDR 真 HDR<br/>16-bit Rec.2020 PQ PNG (cICP)<br/>+ 10-bit PQ AVIF (600-1600 nit)"]
```

### 七大核心能力

1. **自由边拍边拼 & 实时缺口雷达（Free-Scan & Gap Radar）**
   无需死板对齐坐标网格。拍下首张后双手随手平移片夹，屏幕实时拼出缩略全景并用红色缺口雷达标出未覆盖区域，停稳防抖达标即自动触发快门（亦保留传统蛇形固定网格模式）。
2. **14-bit Bayer RAW + 硬件 EXIF 包围感知测光**
   实时 64-bin RGB 直方图监控；拍摄 1 张不占格校准 RAW 即可直读 14-bit 拜耳通道分位数（`P50 / P92 / P99.9`）与文件头硬件 EXIF 快门时长，区分「单张零削波 ETTR」与「多档 HDR 包围测光」，内置单调收敛防摇摆锁。
3. **Deferred-CR2 可靠 USB 联机 & 32-bit 浮点线性 HDR 融合**
   自动驱动相机在静止机位完成 `3 张 (±1.5 / ±2.0 EV)` 或 `5 张 (±1.5 EV)` 多档快门连拍；默认开启 **Deferred-CR2** 模式（拍摄时仅回传 `0 EV` 预览 JPG 提速防 USB 拥塞，拼接前自动 USB 批量回传或读卡器一键导入 CR2），逐通道剔除暗电流与饱和削波，融合为 `IEEE float32` 线性辐射度图块。
4. **空白灯板平场暗角校准（Flat-Field Calibration）& SIFT+Kabsch 刚体拼接**
   拍摄 1 张空白灯板即可生成高斯平滑归一化平场增益图，在解码阶段逐通道消除微距镜头暗角与灯板亮度不均；随后通过 SIFT + Kabsch 全局刚体平差校正手推微旋角（`±5°`），流式 `Lanczos4` 羽化输出 6,000 万至数亿像素无损线性 TIFF 母版。
5. **对数密度域去色罩与风格引擎（3 大扫描仪风格 × 16 款胶卷风格预设）**
   直接在对数光密度空间执行 3×3 经验解串扰矩阵（行和为 1 保持中性灰稳定）与经验肩部/趾部特征曲线反相，全尺寸 6,000 万像素 16-bit 出片仅需约 **7.5 秒**（零外部依赖，同时支持加载实测 `.filmdesk_calib.json` 标定配置，完整保留一键「打开 Darktable GUI 精修」出口，且每次出片自动保存独立 `<output_filename>.recipe.json` 以便 100% 复算）。
   - **内置 16 款胶卷风格预设（按品牌筛选，参数化审美曲线，非逐卷实测光谱模型）**：
     - **富士 Fuji**：`Fuji C400`、`Superia X-TRA 400`、`Fuji C200`、`Pro 400H`、`Natura 1600`
     - **柯达 Kodak**：`Portra 160/400`、`Portra 800`、`Gold 200`、`UltraMax 400`、`ColorPlus 200`、`Ektar 100`
     - **电影卷 Cine**：`CineStill 400D / Vision3 250D`、`CineStill 800T / Vision3 500T`
     - **黑白 B&W**：`Ilford HP5 / FP4`、`Kodak Tri-X 400 / Acros`
     - **默认基准**：`诺日士标准中性`
6. **暗房 46ms 实时微调 · 自动画框裁切 · 全参数整卷锁定 · 关闭高光中和 · 药膜面镜像**
   - **暗房三滑块**：`曝光 (±1.5 EV)`、`色温 (冷↔暖)`、`色调 (绿↔品红)`，拖动后 **46 毫秒** 实时刷新预览，正式出片 TIFF 与 XDR 自动同步；
   - **一键自动紧贴画框裁切（Auto Frame Crop）**：单调栈最大有效内接矩形算法自动裁掉四边片夹黑框与齿孔毛刺；
   - **全参数整卷锁定（Roll-Lock Full Recipe）**：支持「先单独测空白片基，再以代表画格全参数锁整卷（固定片基 `Dmin` + 黑位 + 通道斜率 + 白点 + XDR 锚点，并绑定翻拍快门/ISO/平场文件 SHA-256，变更时自动告警）」与「仅锁片基」，确保同卷相同灰块零漂移；同时提供 **「关闭自动高光中和」** 开关（固定通道斜率为 1，配合独立实测片基或全参数锁卷时可避免夕阳、暖光室内与蓝调雪地被逐帧中和）；
   - **药膜面水平镜像回正**：药膜面朝上翻拍获最佳锐度、防牛顿环，导出自动水平镜像回正。
7. **Apple XDR 真 HDR 交付（Rec.2020 · PQ ST 2084）**
   共享同一套物理密度域引擎、扫描仪内核、自动裁切与暗房微调，直出注入 W3C PNGv3 `cICP (9/16/0/1)` + `cLLI` + `mDCV` 元数据的 16-bit Rec.2020 PQ PNG 及可选 10-bit PQ AVIF，在 MacBook Pro / Pro Display XDR / iPhone 上直接激发 600–1600 nit 硬件高光。

---

## 相机兼容性与社区共建列表

FilmDesk 底层基于 `libgphoto2`，理论上支持绝大多数具备实时取景与 M 档快门控制的单反/微单相机：

| 机型 | 状态 | 说明 |
| :--- | :---: | :--- |
| **Canon EOS 5D Mark II** | ✅ 实机完全认证 | 已完成实时取景、Deferred-CR2、3×±2EV HDR 包围与 60MP+ 拼接全链路实机验证 |
| **Canon EOS R / R5 / R6 / 5D3 / 5D4 / 6D** | 🟡 欢迎实机验证 | 同属 Canon EOS PTP 协议家族，欢迎跑 `main.py probe` 提交适配 PR |
| **Sony A7R IV / A7R V / A7 IV / A7C II** | 🟡 急需社区适配 | 欢迎提交传感器参数与 `libgphoto2` 快门/PC Remote 实测配置 |
| **Nikon Z7 / Z8 / Z6 II / D850** | 🟡 急需社区适配 | 欢迎提交 `probe` 报告与包围快门命名映射 |
| **Fujifilm X-T5 / X-H2 / GFX 50S / 100S** | 🟡 急需社区适配 | 欢迎补充中画幅 GFX 实机配置与胶卷对标 |

👉 详见 **[CONTRIBUTING.md](CONTRIBUTING.md)**：哪怕只提交一份 `main.py probe` 脱敏报告或一组「翻拍 RAW + 冲印店扫描」对照样片，都能直接帮助所有同机型/同胶卷玩家！

---

## 架构与核心模块

```text
filmdesk/
├── README.md                    # 项目总览与实拍对比
├── CONTRIBUTING.md              # 新机型 / 新胶卷 / 扫描仪标定贡献指南
├── llms.txt                     # 面向 AI Agent 与搜索引擎的结构化项目索引
├── docs/
│   ├── PRD.md                   # 完整产品需求规格书
│   └── assets/                  # 实拍样片与三大扫描仪内核对比图
├── engine/                      # Python 3.12 本地相机 / 视觉 / HDR 拼接 / 物理调色 Sidecar 引擎
│   ├── main.py                  # Sidecar CLI（serve / probe / linear / join / jpeg-qa / debug-capture）
│   ├── filmdesk_engine/
│   │   ├── config.py            # 机身配置白名单、画幅定义与视觉阈值预设
│   │   ├── camera/              # libgphoto2 联机后端、Deferred-CR2 队列、多档快门包围控制
│   │   ├── vision/              # 齿孔倍率定标、Bayer RAW/EXIF 测光、ORB 追踪、缺口覆盖雷达
│   │   ├── stitch/              # 线性 RAW 解码、平场暗角校准、HDR 辐射融合、SIFT+Kabsch 流式拼接
│   │   ├── color/               # 比尔-朗伯物理密度域引擎、3大扫描仪内核、16款预设、XDR PQ、Darktable 桥接
│   │   ├── runtime.py           # 单持有者状态机、安全门禁、整卷片基锁与会话生命周期
│   │   └── server.py            # 本地回环 FastAPI + WebSocket 实时推流与 REST API
│   └── tests/                   # 104 项无硬件单元测试与端到端回归测试
└── app/                         # Tauri 2 (Rust) + React 19 + TypeScript 独立桌面应用
    ├── src/                     # 三阶段暗房工作台、实时取景 HUD、缺口雷达与正片检视灯箱
    └── src-tauri/               # Rust Sidecar 进程守护、stdin/SIGTERM 优雅释放 USB、原生文件管理
```

---

## 环境准备与快速开始

### 1. 系统依赖（macOS）

```bash
# USB 相机联机驱动（必需）
brew install libgphoto2

# 10-bit XDR AVIF 编码器（可选，未安装时仍原生输出 16-bit XDR PQ PNG）
brew install libavif

# Darktable 手动精修出口（可选，日常自动去色罩已内置物理密度引擎，不强依赖 Darktable）
brew install --cask darktable
```

### 2. 初始化 Python Sidecar 引擎并运行测试

```bash
cd engine
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 运行 111 项无硬件自动化测试
PYTHONPATH=. .venv/bin/pytest -q
```

### 3. 启动 Tauri 桌面工作台（自动拉起并守护本地引擎）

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
2. 机身画质设为 **`RAW + M`** 或 **`RAW + L`**，存储目标在软件内设为 **`Memory card`**（CF/SD 卡始终保留完整硬件原片）；
3. 开启 **「实时显示拍摄」+「曝光模拟」**，将 **「自动关闭电源」设为「关」**；
4. 底片建议**药膜面（哑光面）朝上**放置以防牛顿环并获最佳锐度，在步骤 ③ 勾选 **「药膜面水平镜像回正」** 即可。

### 暗房全局快捷键

| 快捷键 | 功能 |
| :---: | :--- |
| `Space` / `Esc` | **最高优先级紧急急停**（立即解除自动快门待命） |
| `Enter` | 手动触发首张或当前到位区域快门 |
| `A` | 开启 / 暂停推片自动快门 |
| `I` | 切换实时取景与雷达缩略图的视觉反相预览 |
| `G` | 显示 / 隐藏中心十字与起拍留边标线 |
| `M` | 开启 / 关闭到位与快门完成提示音 |
| `1` / `2` / `3` | 快速切换「① 定标测光 / ② 推片采集 / ③ 后期与 XDR」阶段 |

---

## 数据安全设计铁律

1. **绝不自动重拍快门**：一旦下发快门指令，若遇 USB 超时或双文件未收齐立即停机告警，绝不静默补发第二次快门。
2. **绝不删除相机存储卡文件**：全程不调用 `file_delete`，相机 CF/SD 卡始终保留完整硬件备份。
3. **原子写盘与无损留底**：所有原片经临时 `.part` + `fsync` + 魔数校验后原子发布；退回补拍、中断残缺包围与删除历史组（移入系统废纸篓）均不直接抹除字节。
4. **零遥测纯本地回环**：Sidecar 仅绑定 `127.0.0.1` 随机端口与一次性鉴权 Token；只读体检报告自动剥离机身序列号、机主与版权信息。

---

## 科学参考、实测标定与诚挚求助（References & Community Calibration）

坦诚地说，FilmDesk 目前已经把线性采集、平场、HDR 融合、拼接、全参数锁整卷与 `CIEDE2000` 标定工具链做好了，但**单靠个人手头有限的机身、灯板与胶卷，远不足以建立起覆盖常见卷种的实测色彩标定库**。仓库中内置的 16 款胶卷与 3 款扫描仪预设目前仍是经验风格起点，距离严谨的实测还原还有很长的路要走。

如果你恰好也在用相机翻拍胶片、手头有 ColorChecker 色卡或同底片的冲印店实扫对照，非常诚恳地邀请你加入一起完善这份开源标定数据——哪怕只是一卷胶片的实测数据或一条算法改进建议，都非常宝贵：

- **[参与贡献与实测标定征集（CONTRIBUTING.md）](CONTRIBUTING.md)**：如何提交 `.filmdesk_calib.json` 标定文件、分享翻拍/机扫配对样片或适配新机身；
- **[实测色卡标定指南（docs/CALIBRATION_GUIDE.md）](docs/CALIBRATION_GUIDE.md)**：完整的 36 张测试卷拍摄清单，以及 `main.py calibrate` / `main.py evaluate` 一键拟合与 $\Delta E_{00}$ 评测方法；
- **[科学参考、行业标准与开源致谢（docs/REFERENCES.md）](docs/REFERENCES.md)**：列出支撑本项目物理模型的学术论文（Berns & Shyu 1994/1995、Trumpy & Flueckiger 2015、Luo et al. 2001 / Sharma et al. 2005 CIEDE2000）、SMPTE APD/ADX 标准与开源先驱项目（`agx-emulsion` / `spektrafilm`、`jackw01/scanlight`、`NegPy`、`colour-science`、`Darktable negadoctor` 等），并清晰标明当前已实现与待验证的能力边界。

---

## License

Released under the [MIT License](LICENSE).
