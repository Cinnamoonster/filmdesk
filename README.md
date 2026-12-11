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
- **多档软件包围曝光 & 32-bit 浮点线性 HDR 融合**
  原生驱动 USB 相机（首发认证 **Canon EOS 5D Mark II**）在静止机位自动完成 `3 张 (±1.5 / ±2.0 EV)` 或 `5 张 (±1.5 EV)` 多档快门连拍，针对 DIGIC 缓存写入与 PTP 事件队列专门加固，逐通道剔除暗电流与饱和削波，融合为 `IEEE float32` 32-bit 线性辐射度图块。
- **SIFT + Kabsch 全局刚体旋正无缝拼接**
  自动校正手推片夹产生的面内微旋转（`±5°`）与平移，基于全局最小二乘平差与 128 行流式 `Lanczos4` 羽化融合，低内存直出亿级像素 `16-bit uint16` 或 `32-bit float32` 无损线性 TIFF 母版（超大画幅自动切换 BigTIFF）。
- **Darktable `negadoctor` 零手动后台去色罩与胶卷预设**
  自动估算胶片橙色片基 `Dmin`、`D_max` 与高暗部白平衡，内置 7 款胶卷预设（自动中性彩负、Kodak Portra、Kodak Gold、Kodak Ektar、Fuji C200/Superia、CineStill 800T、黑白负片），后台静默调用 `darktable-cli` 输出 16-bit 正片 TIFF 与高清预览。
- **Apple XDR 真 HDR 显示交付（Rec.2020 · PQ ST 2084）**
  直出注入标准 W3C PNGv3 `cICP (9/16/0/1)` + `cLLI` + `mDCV` 元数据的 16-bit Rec.2020 PQ PNG（以及可选 10-bit PQ AVIF），在 MacBook Pro / Pro Display XDR / iPhone 上直接激发 600–1600 nit 硬件高光动态。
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
│   │   ├── color/               # Darktable negadoctor XMP 自动生成与 CLI 出片、Rec.2020 PQ XDR 编码
│   │   ├── runtime.py           # 单持有者状态机、安全门禁与会话生命周期管理
│   │   └── server.py            # 本地回环 FastAPI + WebSocket 实时推流服务
│   └── tests/                   # 60+ 项无硬件单元测试与端到端回归测试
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

## License

Released under the [MIT License](LICENSE).
