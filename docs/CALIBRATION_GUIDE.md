# FilmDesk 实测色彩标定指南（以 Canon 5D2 + Fuji C400 为例）

要将翻拍系统从「经验调色」升级为「可量化误差（CIEDE2000 $\Delta E_{00}$）的实测扫描仪」，需要用**胶片相机亲自拍摄标准色卡并正常冲洗**，再在固定翻拍条件下数字化拟合。

> **为什么不能直接用 5D2 拍反射色卡？**
> 直接用数码相机拍色卡只能标定 5D2 自身，无法覆盖胶片乳剂感光、C-41 显影、三层染料形成与透射光谱积分的完整物理过程。

---

## 1. 一卷 36 张 Fuji C400 极简标定拍摄清单

用你的胶片相机在**稳定日光（或固定标准光源）**下拍摄一卷用于标定，并**明确记录两种光源**：
1. **拍摄色卡的现场照明光源（`--scene-light`）**：决定胶片记录的场景光谱；
2. **5D2 翻拍负片时的透射灯板光源（`--scan-light`）**：决定数码传感器如何读取胶片染料。

| 数量 | 拍摄内容 | 用途 |
| :---: | :--- | :--- |
| 2 张 | 盖镜头盖（完全未曝光的空白画格） | 实测同卷真实片基与底雾 $B_c$，检查均匀性 |
| 9 张 | 18% 标准灰卡，$-4\text{ EV}$ 到 $+4\text{ EV}$（步进 $1\text{ EV}$） | 检查三通道感光特性曲线与动态范围 |
| 2 张 | **ColorChecker Classic 24 色卡（正常 0 EV）** | **1 张用于训练，1 张用于独立同曝光重复性验证** |
| 2 张 | ColorChecker $\pm 1\text{ EV}$ | 检查跨曝光响应（配合 `--val-ev` 分开评估曝光与色差） |
| 2 张 | ColorChecker $\pm 2\text{ EV}$ | 检查趾部、肩部与极端曝光色彩漂移 |
| 5 张 | 日光肤色、植物、高饱和物体 | 验证日常场景还原 |
| 4 张 | 暖色灯光、晚霞、蓝调时刻 | 验证环境光色彩还原 |
| 10 张 | 自由实拍 | 实际摄影体验 |

---

## 2. 固定翻拍条件（至关重要）

翻拍同一卷时，请全程锁定以下条件并在必要时先拍空白灯板平场：
- 同一块灯板、固定亮度与色温；
- 5D2 固定 **ISO 100**、同一光圈（如 f/8）、固定基准快门；
- 同一支微距镜头与相同放大倍率；
- 若启用平场校正，整卷保持平场状态一致（系统已绑定平场文件 SHA-256，替换平场文件会自动告警）。

先用 FilmDesk 正常翻拍并生成各画格的 **16-bit / 32-bit 线性母版 TIFF**（`mosaic.tif` 或 `mosaic_hdr_linear.tif`）。空白片基也可直接用单张线性解码 TIFF 采样，无需拼接。

---

## 3. 运行标定拟合与独立评测 CLI

### 3.1 拟合标定配置文件（`.filmdesk_calib.json`）

记录色卡在线性母版中的 4 个角点像素坐标（顺时针：**左上、右上、右下、左下**，对应 ColorChecker 第 1 块深肤色左上角到第 24 块纯黑右下角），运行（注意 `--chart` 与 `--val-chart` 必须是独立画格，CLI 会校验 SHA-256 拒绝同图自测）：

```bash
cd engine
PYTHONPATH=. .venv/bin/python main.py calibrate \
  --base /path/to/blank_frame.tif \
  --chart /path/to/chart_0ev_train/mosaic.tif \
  --corners "120,80;1480,82;1475,980;118,976" \
  --val-chart /path/to/chart_0ev_val/mosaic.tif \
  --val-corners "125,84;1485,86;1480,984;122,980" \
  --ref cc24_after2014 \
  --model poly2 \
  --film "Fujifilm C400" \
  --camera "Canon EOS 5D Mark II" \
  --scene-light "Daylight D55" \
  --scan-light "CRI95 White LED Backlight" \
  --out ./c400_5d2.filmdesk_calib.json
```

> 已内置 `cc24_after2014`（2014 年 11 月后现售 X-Rite / Calibrite 官方 D50 Lab）与 `cc24_before2014`（旧版 Macbeth / X-Rite D50 Lab，来自 `colour-science` BSD-3-Clause，自动执行 Bradford D50→D65 色适应），也支持传本地 CGATS 测量文件或自定义 Lab JSON 路径。另可运行 `main.py list-priors` 与 `main.py spectral-prior --camera "Canon EOS 5D Mark II" --backlight LED-B5 --compare LED-RGB1` 查看内置 52 款相机的理论光谱先验与白光/窄带串扰对比。

命令会自动输出：
- `c400_5d2.filmdesk_calib.json`：包含实测片基 $B_c$、拟合模型权重、交叉验证正则项、参考色表哈希、两种光源记录以及训练/验证 $\Delta E_{00}$ 指标；
- `c400_5d2_report.md`：包含 24 块色块逐一 $\Delta E_{00}$、越界色块数、中性灰 6 块均差、肤色 2 块均差与 P95/最大值报告。

### 3.2 在独立或跨曝光色卡帧上复核误差

```bash
cd engine
PYTHONPATH=. .venv/bin/python main.py evaluate \
  --calib ./c400_5d2.filmdesk_calib.json \
  --chart /path/to/chart_plus1ev/mosaic.tif \
  --corners "120,80;1480,82;1475,980;118,976" \
  --ev 1.0
```

传入 `--ev 1.0` 时，评测器会同时输出「固定输出原始 $\Delta E_{00}$」以及「在截断到 `[0, 1]` 之前按 $2^{1.0}$ 曝光差归一后的 $\Delta E_{00}$」和越界色块数，避免将刻意改变的曝光量误判为模型色差。省略 `--ref` 时会自动恢复训练时保存在 `.filmdesk_calib.json` 中的参考表；如评测文件与训练文件 SHA-256 相同，结果会显式标注 `evaluation_scope: "train_replay"`。

> **跨卷复用标定的片基边界**：跨卷加载已有 `.filmdesk_calib.json` 并测得本卷实测片基时，引擎会对比三通道比值离散度：仅当离散度 $\le 3\%$（确认属于纯线性翻拍光强/快门缩放）时才按本卷片基归一；若通道比偏移超过 $3\%$（灯板光谱、乳剂批次或冲洗条件变化），将保留原标定片基并给出告警，建议先用色卡验证或重新标定。

### 3.3 在桌面端与 Python 中使用实测标定配置

- **桌面端**：在步骤「③ 后期与 XDR」中点击 **「加载 `.filmdesk_calib.json`」** 或使用「4角色卡标定」向导（支持训练帧与独立验证帧分开标注 4 角、3×3 透视单应网格与水平镜像/旋转对齐），实时预览会立即重算，SDR 16-bit TIFF / JPEG 导出自动切换为 `calibrated` 引擎；启用 SDR 实测标定时，自动 HDR 拼接会保留 32-bit 线性 HDR 母版并跳过未标定的经验 PQ 导出。
- **Python**：调用 `density_engine.grade_with_density_engine(..., calibration_profile="c400_5d2.filmdesk_calib.json", locked_dmin=...)`；
- 每次出片会在旁自动写入独立配方 `<output_filename>.recipe.json`（含输入文件 SHA-256、标定文件 SHA-256、`calibration_dmin`/`current_roll_dmin`/`effective_dmin` 与翻拍绑定记录，同名 TIFF 与 JPEG 互不覆盖）。

---

## 4. 欢迎把你的实测标定分享给社区

个人力量有限，很难买齐并实拍市面上所有机身、灯板与胶卷组合。如果你按上述步骤跑出了一份真实胶卷的 `.filmdesk_calib.json` 与 `*_report.md`，非常诚恳地欢迎你提交 PR 或开 Issue 分享出来（只需提交几 KB 的 JSON 与 Markdown 报告，无需上传大体积原片），并顺手附上：

- 胶卷型号、感光度与冲洗工艺（如 Fujifilm C400 / Kodak Portra 400 / Vision3 250D，C-41 或 ECN-2）；
- 翻拍相机、微距镜头与灯板光源型号（若启用了平场校正或窄带 RGB 光源也请一并注明）；
- 独立验证色卡的 $\Delta E_{00}$ 摘要结果。

具体提交方式见 [CONTRIBUTING.md](../CONTRIBUTING.md)，每一份实测数据都会在项目中完整署名致谢！
