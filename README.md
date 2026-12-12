# FilmDesk Studio

**开源胶片多图拼接翻拍桌面工作台** —— 固定机位、平底手推片夹、屏幕实时缺口雷达引导、14-bit RAW 包围感知防摇摆测光、多档快门 HDR 融合、Darktable `negadoctor` 全自动去色罩出片与 Apple XDR 真 HDR 显示交付。

> 用纯软件计算机视觉与辐射度管线替代昂贵的电控 XY 滑台，让 135 与 120 中画幅底片以微距多图拼接获得超亿像素线性母版。

完整产品需求规格详见 [docs/PRD.md](docs/PRD.md)。

---

## 核心特性

- **自由边拍边拼 & 实时缺口雷达（Free-Scan & Gap Radar）**
  无需死板对齐网格，拍下首张后双手随手推片，实时缩略拼图与未覆盖红色缺口雷达自动引导，停稳即触发快门（亦保留传统蛇形固定网格模式）。
- **14-bit Bayer RAW + 硬件 EXIF 包围感知测光**
  实时 64-bin RGB 直方图监控；拍摄 1 张不占格校准 RAW 即可直读 14-bit 拜耳通道分位数（`P50 / P92 / P99.9`）与文件头硬件 EXIF 快门时长，区分「单张零削波 ETTR」与「多档 HDR 包围测光」，内置 `0 EV` 纹理保护约束与单调收敛防摇摆锁。
- **多档软件包围曝光、拍时仅传预览 JPG 与 32-bit 浮点线性 HDR 融合**
  原生驱动 USB 相机（首发实机认证 **Canon EOS 5D Mark II**）在静止机位自动完成 `3 张 (±1.5 / ±2.0 EV)` 或 `5 张 (±1.5 EV)` 多档快门连拍；默认开启 **Deferred-CR2** 模式（拍摄阶段仅回传 `0 EV` 预览 JPG 提速防掉线，拼接前自动 USB 批量回传或读卡器一键导入 CR2），并融合为 `IEEE float32` 32-bit 线性辐射度图块。
- **平场暗角校准 & SIFT + Kabsch 全局刚体旋正无缝拼接**
  支持单张空白灯板平场校准（自动拉平镜头暗角与灯板亮度不均）；自动校正手推片夹产生的面内微旋转（`±5°`）与平移，基于全局最小二乘平差与流式 `Lanczos4` 羽化融合，低内存直出亿级像素 `16-bit uint16` 或 `32-bit float32` 无损线性 TIFF 母版（超大画幅自动切换 BigTIFF）。
- **比尔-朗伯物理密度域反相引擎 · 三大商用扫描仪内核 & 16 款胶卷预设**
  直接在对数光密度域执行 3×3 染料去串扰与 RA-4 S 型特征曲线反相，内置 **诺日士 Noritsu HS-1800**、**富士 Frontier SP-3000**（附色度颗粒平滑）与 **哈苏 Flextight X5 归档** 三大扫描仪内核，叠加 **16 款胶卷预设**（Fuji C400 / Superia 400 / C200 / Pro 400H / Natura 1600、Kodak Portra 400/800 / Gold 200 / UltraMax 400 / ColorPlus / Ektar 100、CineStill 400D/800T、Ilford HP5 / Tri-X 等）；支持**整卷片基锁定（Roll-Lock Dmin）**、**药膜面水平镜像回正**、**一键自动紧贴画框裁切**与 **46ms 暗房三滑块（曝光 / 色温 / 色调）实时微调**，同时保留 Darktable GUI 手动精修入口。
- **Apple XDR 真 HDR 显示交付（Rec.2020 · PQ ST 2084）**
  共享同一套物理密度域反相、扫描仪内核、自动裁切与暗房微调参数，直出注入标准 W3C PNGv3 `cICP (9/16/0/1)` + `cLLI` + `mDCV` 元数据的 16-bit Rec.2020 PQ PNG（以及可选 10-bit PQ AVIF），在 MacBook Pro / Pro Display XDR / iPhone 上直接激发 600–1600 nit 硬件高光动态。
- **三阶段暗房工作台与原片安全铁律**
  `① 定标与测光` → `② 推片采集` → `③ 拼接 · 调色 · XDR` 引导式界面；支持「拍完首张自动开启推片快门」「同卷下一格一键连扫」「断点续拍」以及「安全移入系统废纸篓」。

---

## 架构概览

```text
filmdesk/
├── docs/PRD.md                  # 产品需求规格书
├── engine/                      # Python 3.11+ 本地相机 / 视觉 / HDR 拼接 / 调色 Sidecar 引擎
│   ├── main.py                  # Sidecar CLI（serve / probe / linear / join / jpeg-qa / debug-capture）
│   ├── filmdesk_engine/
│   │   ├── camera/              # libgphoto2 联机后端、双格式原子配对下载、多档快门包围控制
│   │   ├── vision/              # 齿孔倍率定标、Bayer RAW/EXIF 测光、ORB 追踪、缺口覆盖雷达
│   │   ├── stitch/              # 线性 RAW 解码、多曝光线性辐射融合、SIFT+Kabsch 刚体流式拼接
│   │   ├── color/               # 比尔-朗伯物理密度域反相、三大扫描仪内核、Darktable 精修与 Rec.2020 PQ XDR
│   │   ├── runtime.py           # 单持有者状态机、安全门禁与会话生命周期管理
│   │   └── server.py            # 本地回环 FastAPI + WebSocket 实时推流服务
│   └── tests/                   # 104 项无硬件单元测试与端到端回归测试
└── app/                         # Tauri 2 (Rust) + React 19 + TypeScript 独立桌面应用
    ├── src/                     # 三阶段暗房工作台、实时取景防抖 HUD、缺口雷达与正片检视灯箱
    └── src-tauri/               # Rust Sidecar 进程守护、stdin/SIGTERM 优雅释放 USB、原生文件管理
```

---

## 环境准备与快速开始

### 1. 系统依赖（macOS）

```bash
# USB 相机联机驱动（必需）
brew install libgphoto2

# 后台全自动胶片去色罩引擎（强烈推荐）
brew install --cask darktable

# 10-bit XDR AVIF 编码器（可选，未安装时仍原生输出 16-bit XDR PQ PNG）
brew install libavif
```

### 2. 初始化 Python Sidecar 引擎并运行测试

```bash
cd engine
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 运行全量无硬件自动化测试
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

## Canon EOS 5D Mark II 实拍机位建议

1. 机身模式转盘拨至 **`M`（手动曝光）**，驱动模式设为 **`Single`（单张拍摄）**，镜头切至 **`MF` 手动对焦**；
2. 机身画质建议设为 **`RAW + L`**（存储目标在软件内一键切为 **`Memory card` CF 卡**）或纯 **`RAW`**；
3. 机身菜单开启 **「实时显示拍摄」+「曝光模拟（Exposure Simulation）」**，并将 **「自动关闭电源（Auto Power Off）」设为「关」**；
4. 尽量使用可靠 USB 数据线**直连电脑**（避免供电不稳的多级扩展坞）。

### 暗房全局快捷键

| 快捷键 | 功能 |
|---|---|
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
3. **原子写盘与无损留底**：所有原片经临时 `.part` + `fsync` + 魔数校验后原子发布；退回补拍（`retake-*`）、中断残缺包围（`incomplete-*`）与删除历史组（移入系统废纸篓）均不直接抹除字节。
4. **零遥测纯本地回环**：Sidecar 仅绑定 `127.0.0.1` 随机端口与一次性鉴权 Token；只读体检报告通过白名单自动剥离机身序列号、机主与版权信息。

---

## 🤝 参与贡献（欢迎共建更多机型、胶卷与扫描仪标定）

FilmDesk Studio 目前已完成 **Canon EOS 5D Mark II** 与主流 C-41 / 黑白卷的端到端实机验证。**非常欢迎各位胶片玩家与开发者提交 PR 或 Issue，一起扩展以下方向：**

1. **适配更多翻拍机身（Sony A7 / Nikon Z / Canon EOS R / Fujifilm X / M43 等）**
   - 传感器尺寸与机身白名单配置：[engine/filmdesk_engine/config.py](engine/filmdesk_engine/config.py)
   - `libgphoto2` 实时取景 / 快门包围 / Deferred-RAW 适配：[engine/filmdesk_engine/camera/gphoto.py](engine/filmdesk_engine/camera/gphoto.py)
   - 提交新机型时，附带一份 `PYTHONPATH=. .venv/bin/python main.py probe` 的脱敏体检输出即可快速定位差异。
2. **补充更多胶卷预设与商用扫描仪色彩标定**
   - 胶卷乳剂预设表（`FILM_STOCK_PRESETS`）：[engine/filmdesk_engine/color/darktable.py](engine/filmdesk_engine/color/darktable.py)
   - 扫描仪密度域解串扰矩阵与 RA-4 曲线（`SCANNER_PROFILES`）：[engine/filmdesk_engine/color/density_engine.py](engine/filmdesk_engine/color/density_engine.py)
   - 特别欢迎提供「**翻拍线性 RAW + 诺日士 HS-1800 / 富士 SP-3000 / 哈苏 Flextight X5 实扫同图配对**」样本，用于继续打磨各卷种的物理密度域解串扰精度（如 Kodak Vision3 50D/250D/500T、Ektachrome E100、Lomo、Phoenix 200 等）。
3. **提交 PR 前请确认**
   - 运行 `cd engine && PYTHONPATH=. .venv/bin/pytest -q` 与 `cd app && npm run build` 全部通过；
   - 严守上方「数据安全设计铁律」（绝不自动重拍、绝不删除相机卡文件）。

---

## License

Released under the [MIT License](LICENSE).
